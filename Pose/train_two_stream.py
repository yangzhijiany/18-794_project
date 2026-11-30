# Train / evaluate task B (and C) on Gym99 giant circles, plus the single-stream baselines.
#
#   arch b       state + motion (+ RGB if --rgb-dir): group B with --lambda-motion 0,
#                group C with --lambda-motion > 0 (same code, same architecture)
#   arch state   first-frame state stream only
#   arch motion  motion stream only
#   arch rgb     the same fusion head on the cached RGB feature alone
#   arch ref     midterm-style single ST-GCN on positions
#
#   python -m Pose.train_two_stream prepare
#   python -m Pose.train_two_stream train --arch b --name b_s0 --seed 0 [--rgb-dir DIR]
#   python -m Pose.train_two_stream eval --run runs/two_stream/b_s0 --split test
#   python -m Pose.train_two_stream features --run runs/two_stream/b_s0
#
# Conventions follow Pose/train_pose.py: one random ratio per video per epoch,
# all seven ratios on val/test, AdamW + OneCycle, label smoothing 0.1, model
# selection on val (balanced accuracy by default; see --select).

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import cross_entropy

from data_process.gym_data import Gym99Dataset
from .gym_pose import coco17_to_penn13
from .pose_model import PoseModel
from .pose_transform import augment_pose, calibrate_fallback_k
from .two_stream import TwoStreamModel

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data/Gym99"
SPLITS = ROOT / "splits/gym99"
RUNS = ROOT / "runs/two_stream"
RATIOS = (0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0)
DEVICE = "auto"   # set by main(); used by eval / features


# ---------------------------------------------------------------- device
def pick_device(name="auto"):
    """auto: Apple GPU (mps) if available, then CUDA, else CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------- data
def class_names():
    return pd.read_csv(SPLITS / "classes.csv").sort_values("label_id")["action"].tolist()


def build_split(split, data_root=DATA_ROOT, head="nose"):
    """All (video, ratio) inputs of a split as tensors, joints already in Penn-13 order."""
    ds = Gym99Dataset(data_root, SPLITS / f"{split}.txt", SPLITS / "classes.csv",
                      option="pose", training=False, ratios=RATIOS, num_frames=16)
    n, r = len(ds.samples), len(RATIOS)
    pose = torch.zeros(n, r, 16, 13, 2)
    vis = torch.zeros(n, r, 16, 13)
    score = torch.zeros(n, r, 16, 13)
    idx = torch.zeros(n, r, 16, dtype=torch.long)
    prefix = torch.zeros(n, r, dtype=torch.long)
    face = torch.zeros(n, r, 16, 3)       # nose - ear midpoint (pixels) and its validity
    for i in range(n * r):
        item = ds[i]
        v, k = divmod(i, r)
        p13, v13, s13 = coco17_to_penn13(item["pose"].float(), item["joint_visibility"],
                                         item["keypoint_score"].float(), head=head)
        pose[v, k], vis[v, k], score[v, k] = p13, v13, s13
        idx[v, k] = item["frame_indices"]
        cp, cv = item["pose"].float(), item["joint_visibility"] > 0.5
        ok = cv[:, 0] & cv[:, 3] & cv[:, 4]
        face[v, k, :, :2] = (cp[:, 0] - cp[:, [3, 4]].mean(1)) * ok[:, None]
        face[v, k, :, 2] = ok.float()
        prefix[v, k] = item["prefix_length"]
    labels = torch.tensor([s["label"] for s in ds.samples])
    ids = [s["video_id"] for s in ds.samples]
    full = []   # full-length mapped poses for calibrating the normalization constant
    if split == "train":
        for s in ds.samples:
            p13, v13, _ = coco17_to_penn13(s["pose"], s["visibility"], head=head)
            full.append({"pose": p13, "visibility": v13})
    lengths = torch.tensor([s["total_frames"] for s in ds.samples])
    return {"ids": ids, "label": labels, "pose": pose, "vis": vis, "score": score,
            "idx": idx, "prefix": prefix, "length": lengths, "full": full, "face": face}


def load_split(split, head="nose", cache_dir=RUNS / "_cache"):
    path = Path(cache_dir) / f"{split}_{head}.pt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        data = build_split(split, head=head)
        if split == "train":
            data["fallback_k"] = calibrate_fallback_k(data.pop("full"))
        else:
            data.pop("full")
        torch.save(data, path)
    return torch.load(path, weights_only=False)


def load_rgb(rgb_dir, split, data):
    """Cached RGB features in the Penn format (sample_id, ratio, label, features [n, D])
    -> [N, 7, D] aligned with `data`. Every (video, ratio) must be present."""
    cache = torch.load(Path(rgb_dir) / f"features_{split}.pt", map_location="cpu",
                       weights_only=True)
    keys = {(str(s), round(float(r), 1)): i for i, (s, r) in
            enumerate(zip(cache["sample_id"], cache["ratio"]))}
    if len(keys) != len(cache["sample_id"]):
        raise ValueError(f"{split}: duplicate (sample_id, ratio) rows in the RGB cache")
    feats = cache["features"].float()
    out = torch.zeros(len(data["ids"]), len(RATIOS), feats.shape[1])
    for v, sid in enumerate(data["ids"]):
        for k, ratio in enumerate(RATIOS):
            row = keys.get((sid, ratio))
            if row is None:
                raise KeyError(f"{split}: RGB cache has no row for ({sid}, {ratio})")
            if int(cache["label"][row]) != int(data["label"][v]):
                raise ValueError(f"{split}: RGB/pose labels differ for {sid}")
            out[v, k] = feats[row]
    if not torch.isfinite(out).all():
        raise ValueError(f"{split}: non-finite RGB features")
    return out


# ---------------------------------------------------------------- models
class RefModel(PoseModel):
    """Midterm ST-GCN on positions, horizontal flip off to match the B runs."""

    def prepare(self, pose, visibility):
        x = self.preprocess(pose, visibility)
        if self.training and self.augment:
            x = augment_pose(x, flip_prob=0.0)
        return self._select_channels(x)


def build_model(args, fallback_k, rgb_dim):
    if args["arch"] == "ref":
        return RefModel(num_classes=6, norm_mode=args["norm"], fallback_k=fallback_k,
                        base_channels=args["width"])
    streams = {"b": ("state", "motion"), "state": ("state",), "motion": ("motion",), "rgb": ()}[args["arch"]]
    if args["arch"] == "rgb" and not rgb_dim:
        raise ValueError("--arch rgb needs --rgb-dir")
    return TwoStreamModel(num_classes=6, streams=streams, rgb_dim=rgb_dim,
                          base_channels=args["width"], fallback_k=fallback_k,
                          norm_mode=args["norm"], duplicates=args["duplicates"],
                          frame=args.get("frame", "clip"), facing=args.get("facing", False),
                          rel_rotation=args.get("rel_rotation", False))


def run_model(model, pose, vis, idx, rgb=None, face=None):
    dev = next(model.parameters()).device
    to = lambda x: None if x is None else x.to(dev, non_blocking=True)
    if isinstance(model, PoseModel):
        return {"logits": model(to(pose), to(vis))}
    return model(to(pose), to(vis), to(idx), to(rgb), to(face))


# ---------------------------------------------------------------- metrics
def metrics(logits, labels, ratio_index):
    """Accuracy and balanced accuracy per ratio. logits [M, C], labels [M], ratio_index [M]."""
    pred = logits.argmax(1)
    out = {"acc": {}, "bacc": {}}
    for k, ratio in enumerate(RATIOS):
        m = ratio_index == k
        y, p = labels[m], pred[m]
        out["acc"][str(ratio)] = (p == y).float().mean().item()
        recalls = [(p[y == c] == c).float().mean().item() for c in y.unique().tolist()]
        out["bacc"][str(ratio)] = float(np.mean(recalls))
    out["mean_acc"] = float(np.mean(list(out["acc"].values())))
    out["mean_bacc"] = float(np.mean(list(out["bacc"].values())))
    return out


def flat(data, rgb=None):
    n, r = data["pose"].shape[:2]
    out = {"pose": data["pose"].reshape(n * r, 16, 13, 2), "vis": data["vis"].reshape(n * r, 16, 13),
           "idx": data["idx"].reshape(n * r, 16), "label": data["label"].repeat_interleave(r),
           "ratio_index": torch.arange(r).repeat(n), "video": torch.arange(n).repeat_interleave(r),
           "face": data["face"].reshape(n * r, 16, 3)}
    if rgb is not None:
        out["rgb"] = rgb.reshape(n * r, -1)
    return out


@torch.no_grad()
def predict(model, data, rgb=None, batch_size=512, keep_features=False):
    model.eval()
    f = flat(data, rgb)
    logits, aux, feats = [], [], {}
    for i in range(0, len(f["label"]), batch_size):
        sl = slice(i, i + batch_size)
        out = run_model(model, f["pose"][sl], f["vis"][sl], f["idx"][sl],
                        f["rgb"][sl] if rgb is not None else None, f["face"][sl])
        logits.append(out["logits"].float().cpu())
        if "motion_logits" in out:
            aux.append(out["motion_logits"].float().cpu())
        if keep_features:
            for k, v in out.get("features", {}).items():
                if k != "rgb":
                    feats.setdefault(k, []).append(v.float().cpu())
    result = {"logits": torch.cat(logits), "label": f["label"], "ratio_index": f["ratio_index"]}
    if aux:
        result["motion_logits"] = torch.cat(aux)
    if keep_features:
        result["features"] = {k: torch.cat(v) for k, v in feats.items()}
    return result


# ---------------------------------------------------------------- train
def load_init(model, path):
    """Load pretrained encoder weights (state/motion encoders); heads stay new."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    own = model.state_dict()
    keep = {k: v for k, v in ck["model"].items()
            if k.split(".")[0] in ("state_encoder", "motion_encoder") and k in own
            and own[k].shape == v.shape}
    model.load_state_dict(keep, strict=False)
    return len(keep)


def train(args):
    out = RUNS / args["name"]
    last = out / "last.pt"
    resuming = out.exists() and last.exists()
    if out.exists() and not resuming:
        raise FileExistsError(f"Run already exists without last.pt: {out}")
    torch.manual_seed(args["seed"])
    np.random.seed(args["seed"])
    device = pick_device(args.get("device", "auto"))
    tr, va = load_split("train", args["head"]), load_split("val", args["head"])
    rgb_tr = load_rgb(args["rgb_dir"], "train", tr) if args["rgb_dir"] else None
    rgb_va = load_rgb(args["rgb_dir"], "val", va) if args["rgb_dir"] else None
    rgb_dim = rgb_tr.shape[-1] if rgb_tr is not None else 0
    model = build_model(args, tr["fallback_k"], rgb_dim)
    n_init = load_init(model, args["init"]) if args.get("init") else 0
    model.augment = args["augment"]
    model.to(device)
    n = len(tr["ids"])
    steps = args["epochs"] * ((n + args["batch_size"] - 1) // args["batch_size"])
    opt = torch.optim.AdamW(model.parameters(), lr=args["lr"], weight_decay=args["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args["lr"], total_steps=steps,
                                                pct_start=0.1)
    keys_ignored = ("device", "max_seconds", "threads")
    config = {**args, "fallback_k": tr["fallback_k"], "rgb_dim": rgb_dim, "init_tensors": n_init,
              "num_parameters": sum(p.numel() for p in model.parameters())}
    sel, best, history, start, first = args["select"], -1.0, [], time.time(), 1
    if resuming:
        saved = json.loads((out / "config.json").read_text())
        strip = lambda c: {k: v for k, v in c.items() if k not in keys_ignored}
        if strip(saved) != strip(json.loads(json.dumps(config))):
            raise ValueError(f"Config differs from the interrupted run in {out}")
        st = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        torch.set_rng_state(st["rng"])
        np.random.set_state(st["np_rng"])
        best, history, first = st["best"], st["history"], st["epoch"] + 1
        print(f"{args['name']}: resuming at epoch {first}", flush=True)
    else:
        out.mkdir(parents=True)
        (out / "config.json").write_text(json.dumps(config, indent=2))
    weight = None
    if args.get("class_weight") == "balanced":       # inverse class frequency on the training split
        counts = torch.bincount(tr["label"], minlength=6).float()
        weight = (counts.sum() / (len(counts) * counts)).to(device)

    for epoch in range(first, args["epochs"] + 1):
        model.train()
        ratio_k = torch.randint(len(RATIOS), (n,))          # one random ratio per video
        order = torch.randperm(n)
        total = 0.0
        for i in range(0, n, args["batch_size"]):
            v = order[i:i + args["batch_size"]]
            k = ratio_k[v]
            rgb_b = rgb_tr[v, k] if rgb_tr is not None else None
            if rgb_b is not None and args.get("rgb_dropout", 0) > 0:   # zero the RGB input of some samples
                rgb_b = rgb_b * (torch.rand(len(v)) >= args["rgb_dropout"]).float()[:, None]
            res = run_model(model, tr["pose"][v, k], tr["vis"][v, k], tr["idx"][v, k],
                            rgb_b, tr["face"][v, k])
            y = tr["label"][v].to(device)
            loss = cross_entropy(res["logits"], y, weight=weight,
                                 label_smoothing=args["label_smoothing"])
            if args["lambda_motion"] > 0:
                loss = loss + args["lambda_motion"] * cross_entropy(
                    res["motion_logits"], y, weight=weight, label_smoothing=args["label_smoothing"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(v)
        entry = {"epoch": epoch, "train_loss": total / n}
        if epoch % args["val_every"] == 0 or epoch == args["epochs"]:
            pv = predict(model, va, rgb_va)
            m = metrics(pv["logits"], pv["label"], pv["ratio_index"])
            score = m["mean_bacc"] if sel == "bacc" else m["mean_acc"]
            if score > best:
                best = score
                torch.save({"model": model.state_dict(), "model_args": model.model_args,
                            "epoch": epoch, "config": config, "arch": args["arch"]}, out / "best.pt")
                (out / "val_select.json").write_text(json.dumps({**m, "epoch": epoch}, indent=2))
            entry.update({"val_mean_acc": m["mean_acc"], "val_mean_bacc": m["mean_bacc"]})
            print(f"{args['name']} ep {epoch}/{args['epochs']} loss {entry['train_loss']:.3f} "
                  f"val acc {m['mean_acc']:.3f} bacc {m['mean_bacc']:.3f} best {best:.3f} "
                  f"{time.time() - start:.0f}s", flush=True)
        history.append(entry)
        (out / "history.json").write_text(json.dumps(history, indent=2))
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "rng": torch.get_rng_state(),
                    "np_rng": np.random.get_state(), "epoch": epoch, "best": best,
                    "history": history}, last.with_suffix(".tmp"))
        last.with_suffix(".tmp").replace(last)
        if args.get("max_seconds") and epoch < args["epochs"] and time.time() - start > args["max_seconds"]:
            print(f"{args['name']}: stopping after epoch {epoch} (time budget); rerun to resume", flush=True)
            return None
    (out / "DONE").write_text("done")
    return out


# ---------------------------------------------------------------- pretraining
# Pretrain the state and motion encoders on Gym99 clips outside the six target classes'
# val/test source videos (all 99 classes), with the same prefix protocol as fine-tuning:
# one random observation ratio per clip per epoch, 16 indices inside the prefix.
def build_pretrain(out_path, data_root=DATA_ROOT):
    import pickle
    from data_process.gym_data import video_key
    from data_process.sampling import sample_frame  # noqa: F401  (same sampler at train time)
    held = set()
    for split in ("val", "test"):
        held |= {vid[:11] for vid in (SPLITS / f"{split}.txt").read_text().split()}
    with open(Path(data_root) / "Gym99-skeleton-V2.pkl", "rb") as f:
        pkl = pickle.load(f)
    keep = [a for a in pkl["annotations"] if video_key(a["frame_dir"])[:11] not in held]
    ids = sorted(video_key(a["frame_dir"]) for a in keep)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate clip ids in the pretraining set")
    tmp = Path(out_path).with_suffix(".ids.txt")
    tmp.write_text("\n".join(ids) + "\n")
    classes = Path(out_path).with_suffix(".classes.csv")
    classes.write_text("label_id,action,original_label_id\n" +
                       "".join(f"{i},gym99_{i},{i}\n" for i in range(99)))
    ds = Gym99Dataset(data_root, tmp, classes, option="pose")
    pose, vis, face, offsets, labels = [], [], [], [0], []
    for s in ds.samples:
        p13, v13, _ = coco17_to_penn13(s["pose"], s["visibility"], head="nose")
        cv = s["visibility"] > 0.5
        ok = cv[:, 0] & cv[:, 3] & cv[:, 4]
        fv = (s["pose"][:, 0] - s["pose"][:, [3, 4]].mean(1)) * ok[:, None]
        pose.append(p13.astype(np.float16)); vis.append(v13.astype(np.uint8))
        face.append(np.concatenate([fv, ok[:, None]], 1).astype(np.float16))
        offsets.append(offsets[-1] + len(p13)); labels.append(s["label"])
    out = {"ids": [s["video_id"] for s in ds.samples], "label": torch.tensor(labels),
           "pose": torch.from_numpy(np.concatenate(pose)), "vis": torch.from_numpy(np.concatenate(vis)),
           "face": torch.from_numpy(np.concatenate(face)), "offsets": torch.tensor(offsets),
           "held_out_sources": sorted(held)}
    torch.save(out, out_path)
    print(f"pretraining clips: {len(labels)} (excluded {len(pkl['annotations']) - len(keep)} clips from "
          f"{len(held)} val/test source videos), frames: {offsets[-1]}, classes present: "
          f"{len(set(labels))}")


def _pretrain_batch(d, clips, ratios):
    """Sample 16 indices inside each clip's prefix (same rule as data_process.sampling)."""
    poses, viss, faces, idxs = [], [], [], []
    for c, r in zip(clips.tolist(), ratios.tolist()):
        a, b = int(d["offsets"][c]), int(d["offsets"][c + 1])
        prefix = max(1, int((b - a) * r))
        idx = np.linspace(0, prefix - 1, 16).astype(np.int64)
        poses.append(d["pose"][a + idx]); viss.append(d["vis"][a + idx]); faces.append(d["face"][a + idx])
        idxs.append(torch.from_numpy(idx))
    return (torch.stack(poses).float(), torch.stack(viss).float(), torch.stack(idxs),
            torch.stack(faces).float())


def pretrain(args):
    out = RUNS / args["name"]
    last = out / "last.pt"
    resuming = out.exists() and last.exists()
    if out.exists() and not resuming:
        raise FileExistsError(f"Run already exists without last.pt: {out}")
    torch.manual_seed(args["seed"])
    np.random.seed(args["seed"])
    device = pick_device(args.get("device", "auto"))
    d = torch.load(args["data"], weights_only=False)
    fallback_k = load_split("train", "nose")["fallback_k"]    # same constant as fine-tuning
    n = len(d["label"])
    g = torch.Generator().manual_seed(1234)
    perm = torch.randperm(n, generator=g)
    mon, trn = perm[: max(200, n // 50)], perm[max(200, n // 50):]   # small monitor split
    model = TwoStreamModel(num_classes=99, streams=("state", "motion"), base_channels=args["width"],
                           fallback_k=fallback_k, norm_mode="torso", duplicates="mask")
    model.augment = True
    model.to(device)
    bs = args["batch_size"]
    steps = args["epochs"] * ((len(trn) + bs - 1) // bs)
    opt = torch.optim.AdamW(model.parameters(), lr=args["lr"], weight_decay=args["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args["lr"], total_steps=steps, pct_start=0.1)
    config = {**{k: v for k, v in args.items() if k not in ("device", "max_seconds", "threads")},
              "fallback_k": fallback_k, "clips": n, "monitor_clips": len(mon)}
    if Path(config["data"]).resolve().is_relative_to(ROOT):    # record paths relative to the project root
        config["data"] = str(Path(config["data"]).resolve().relative_to(ROOT))
    history, first, start = [], 1, time.time()
    if resuming:
        st = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"]); torch.set_rng_state(st["rng"])
        history, first = st["history"], st["epoch"] + 1
        print(f"{args['name']}: resuming at epoch {first}", flush=True)
    else:
        out.mkdir(parents=True)
        (out / "config.json").write_text(json.dumps(config, indent=2))
    for epoch in range(first, args["epochs"] + 1):
        model.train()
        order = trn[torch.randperm(len(trn))]
        ratios = torch.tensor(RATIOS)[torch.randint(len(RATIOS), (len(order),))]
        total = 0.0
        for i in range(0, len(order), bs):
            c, r = order[i:i + bs], ratios[i:i + bs]
            pose, vis, idx, face = _pretrain_batch(d, c, r)
            res = run_model(model, pose, vis, idx, None, face)
            y = d["label"][c].to(device)
            loss = cross_entropy(res["logits"], y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(c)
        model.eval()
        accs = {}
        with torch.no_grad():
            for r in (0.3, 1.0):
                correct = 0
                for i in range(0, len(mon), 256):
                    c = mon[i:i + 256]
                    pose, vis, idx, face = _pretrain_batch(d, c, torch.full((len(c),), r))
                    pred = run_model(model, pose, vis, idx, None, face)["logits"].argmax(1).cpu()
                    correct += (pred == d["label"][c]).sum().item()
                accs[str(r)] = correct / len(mon)
        history.append({"epoch": epoch, "train_loss": total / len(order), "monitor_acc": accs})
        print(f"{args['name']} ep {epoch}/{args['epochs']} loss {total / len(order):.3f} "
              f"monitor acc 30% {accs['0.3']:.3f} 100% {accs['1.0']:.3f} {time.time() - start:.0f}s",
              flush=True)
        (out / "history.json").write_text(json.dumps(history, indent=2))
        state = {"model": model.state_dict(), "model_args": model.model_args, "epoch": epoch}
        torch.save({**state, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "rng": torch.get_rng_state(), "history": history}, last.with_suffix(".tmp"))
        last.with_suffix(".tmp").replace(last)
        if epoch == args["epochs"]:
            torch.save(state, out / "pretrained.pt")
            (out / "DONE").write_text("done")
        elif args.get("max_seconds") and time.time() - start > args["max_seconds"]:
            print(f"{args['name']}: stopping after epoch {epoch} (time budget); rerun to resume", flush=True)
            return None
    return out


def load_run(run):
    run = Path(run)
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    if ck["arch"] == "ref":
        model = RefModel(**ck["model_args"])
    else:
        model = TwoStreamModel(**ck["model_args"])
    model.load_state_dict(ck["model"])
    return model.to(pick_device(DEVICE)).eval(), cfg


def evaluate(run, split):
    """Writes {split}_metrics.json, predictions_{split}.csv and logits_{split}.pt in the run folder."""
    model, cfg = load_run(run)
    data = load_split(split, cfg.get("head", "face_mean"))
    rgb = load_rgb(cfg["rgb_dir"], split, data) if cfg.get("rgb_dir") else None
    p = predict(model, data, rgb)
    m = metrics(p["logits"], p["label"], p["ratio_index"])
    if "motion_logits" in p:
        m["motion_head"] = metrics(p["motion_logits"], p["label"], p["ratio_index"])
    run = Path(run)
    (run / f"{split}_metrics.json").write_text(json.dumps(m, indent=2))
    names = class_names()
    probs = p["logits"].softmax(1)
    r = len(RATIOS)
    rows = []
    for i in range(len(p["label"])):
        row = {"sample_id": data["ids"][i // r], "ratio": RATIOS[i % r], "label": int(p["label"][i]),
               "pred": int(probs[i].argmax())}
        row.update({f"score_{c}": float(probs[i, j]) for j, c in enumerate(names)})
        rows.append(row)
    pd.DataFrame(rows).to_csv(run / f"predictions_{split}.csv", index=False)
    torch.save({"sample_id": [data["ids"][i // r] for i in range(len(p["label"]))],
                "ratio": torch.tensor([RATIOS[i % r] for i in range(len(p["label"]))]),
                "label": p["label"], "logits": p["logits"],
                "motion_logits": p.get("motion_logits")}, run / f"logits_{split}.pt")
    return m


def export_features(run):
    """state / motion features for every (video, ratio) of train, val and test -> features_{split}.pt"""
    model, cfg = load_run(run)
    for split in ("train", "val", "test"):
        data = load_split(split, cfg.get("head", "face_mean"))
        rgb = load_rgb(cfg["rgb_dir"], split, data) if cfg.get("rgb_dir") else None
        p = predict(model, data, rgb, keep_features=True)
        r = len(RATIOS)
        torch.save({"sample_id": [data["ids"][i // r] for i in range(len(p["label"]))],
                    "ratio": torch.tensor([RATIOS[i % r] for i in range(len(p["label"]))]),
                    "label": p["label"], **{k: v for k, v in p["features"].items()},
                    "run": str(run)}, Path(run) / f"features_{split}.pt")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    pr = sub.add_parser("prepare")
    pr.add_argument("--head", default="nose", choices=["nose", "face_mean"])
    t = sub.add_parser("train")
    t.add_argument("--arch", default="b", choices=["b", "state", "motion", "ref", "rgb"],
                   help="rgb = the same fusion head on the cached RGB feature alone (RGB-only control)")
    t.add_argument("--name", required=True)
    t.add_argument("--rgb-dir", default=None, help="folder with features_{train,val,test}.pt")
    t.add_argument("--rgb-dropout", type=float, default=0.0,
                   help="training only: probability of zeroing a sample's RGB feature, so that the fused "
                        "head also learns from pose when the RGB features fit the training split")
    t.add_argument("--lambda-motion", type=float, default=0.0, help="0 = group B, > 0 = group C")
    t.add_argument("--norm", default="torso", choices=["torso", "bbox"])
    t.add_argument("--head", default="nose", choices=["nose", "face_mean"],
                   help="Penn head joint from COCO (nose: chosen on val)")
    t.add_argument("--duplicates", default="mask", choices=["mask", "keep"])
    t.add_argument("--frame", default="clip", choices=["clip", "body"],
                   help="body: rotate every frame so the torso points up; torso rotation as its own channel")
    t.add_argument("--facing", action="store_true",
                   help="add the facing vector (nose - ear midpoint, body frame) to both streams")
    t.add_argument("--rel-rotation", action="store_true",
                   help="add sign(facing) x torso angular velocity to the motion stream (needs --facing)")
    t.add_argument("--width", type=int, default=64)
    t.add_argument("--epochs", type=int, default=120)
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--weight-decay", type=float, default=1e-2)
    t.add_argument("--label-smoothing", type=float, default=0.1)
    t.add_argument("--no-augment", action="store_true")
    t.add_argument("--select", default="bacc", choices=["bacc", "acc"])
    t.add_argument("--class-weight", default="none", choices=["none", "balanced"],
                   help="balanced: inverse-frequency class weights in the loss (team-wide choice)")
    t.add_argument("--val-every", type=int, default=2)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--threads", type=int, default=0)
    t.add_argument("--device", default="auto", help="auto = mps, then cuda, then cpu")
    t.add_argument("--init", default=None, help="pretrained.pt from the pretrain command")
    t.add_argument("--max-seconds", type=float, default=None,
                   help="stop after the epoch that passes this budget; rerun the same command to resume")
    bp = sub.add_parser("build-pretrain")
    bp.add_argument("--out", default=str(RUNS / "_cache" / "pretrain_gym99.pt"))
    pt = sub.add_parser("pretrain")
    pt.add_argument("--name", required=True)
    pt.add_argument("--data", default=str(RUNS / "_cache" / "pretrain_gym99.pt"))
    pt.add_argument("--width", type=int, default=64)
    pt.add_argument("--epochs", type=int, default=30)
    pt.add_argument("--batch-size", type=int, default=64)
    pt.add_argument("--lr", type=float, default=2e-3)
    pt.add_argument("--weight-decay", type=float, default=1e-2)
    pt.add_argument("--seed", type=int, default=0)
    pt.add_argument("--threads", type=int, default=0)
    pt.add_argument("--device", default="auto")
    pt.add_argument("--max-seconds", type=float, default=None)
    e = sub.add_parser("eval")
    e.add_argument("--run", required=True)
    e.add_argument("--split", default="test", choices=["val", "test"])
    e.add_argument("--device", default="auto")
    f = sub.add_parser("features")
    f.add_argument("--run", required=True)
    f.add_argument("--device", default="auto")
    a = ap.parse_args()
    if getattr(a, "threads", 0):
        torch.set_num_threads(a.threads)
    global DEVICE
    DEVICE = getattr(a, "device", "auto")
    if a.command == "prepare":
        for s in ("train", "val", "test"):
            d = load_split(s, a.head)
            print(s, len(d["ids"]), "videos", "fallback_k" in d and f"k={d['fallback_k']:.3f}" or "")
    elif a.command == "train":
        args = {k: v for k, v in vars(a).items() if k not in ("command", "no_augment", "threads")}
        args["augment"] = not a.no_augment
        train(args)
    elif a.command == "build-pretrain":
        build_pretrain(a.out)
    elif a.command == "pretrain":
        pretrain({k: v for k, v in vars(a).items() if k != "command"})
    elif a.command == "eval":
        print(json.dumps(evaluate(a.run, a.split), indent=2))
    else:
        export_features(a.run)


if __name__ == "__main__":
    main()
