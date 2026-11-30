import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from Fusion.fusion_model import FusionModel
from Fusion.train_fusion import predict

RATIOS = (0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0)
RUNS = Path("runs/expA/fusion")
CLASSES = pd.read_csv("splits/gym99/classes.csv").sort_values("label_id")["action"].tolist()
EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4


def load_split(split, rgb_dir, pose_dir):
    rgb = torch.load(Path(rgb_dir) / f"features_{split}.pt")
    pose = torch.load(Path(pose_dir) / f"features_{split}.pt")
    rgb_row = {(s, round(float(r), 1)): i for i, (s, r) in enumerate(zip(rgb["sample_id"], rgb["ratio"]))}
    pose_row = {(s, round(float(r), 1)): i for i, (s, r) in enumerate(zip(pose["sample_id"], pose["ratio"]))}
    if len(rgb_row) != len(rgb["sample_id"]) or set(rgb_row) != set(pose_row):
        raise ValueError(f"{split}: RGB and pose caches have different (video, ratio) rows")
    keys = sorted(rgb_row)
    r = torch.tensor([rgb_row[k] for k in keys])
    p = torch.tensor([pose_row[k] for k in keys])
    if not torch.equal(rgb["label"][r], pose["label"][p]):
        raise ValueError(f"{split}: RGB and pose labels differ")
    return {"ids": [k[0] for k in keys], "ratio": torch.tensor([k[1] for k in keys]),
            "label": rgb["label"][r], "rgb": rgb["features"][r].float(), "pose": pose["features"][p].float()}


def evaluate(logits, data):
    pred = logits.argmax(1)
    acc, balanced = {}, {}
    for ratio in RATIOS:
        mask = torch.isclose(data["ratio"], torch.tensor(ratio))
        y, p = data["label"][mask], pred[mask]
        acc[str(ratio)] = (p == y).float().mean().item()
        balanced[str(ratio)] = torch.stack([(p[y == c] == c).float().mean() for c in y.unique()]).mean().item()
    return {"mean_accuracy": sum(acc.values()) / len(RATIOS),
            "mean_balanced_accuracy": sum(balanced.values()) / len(RATIOS),
            "accuracy_by_ratio": acc, "balanced_accuracy_by_ratio": balanced}


def train(run_dir, args):
    run_dir.mkdir(parents=True)
    train_set = load_split("train", args.rgb_dir, args.pose_dir)
    val_set = load_split("val", args.rgb_dir, args.pose_dir)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)

    groups = torch.arange(len(train_set["ids"])).reshape(-1, len(RATIOS))

    weight = None
    if args.class_weight == "balanced":
        counts = torch.bincount(train_set["label"][groups[:, 0]], minlength=len(CLASSES)).float()
        weight = counts.sum() / (len(CLASSES) * counts)

    model = FusionModel(num_classes=len(CLASSES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    key = "mean_balanced_accuracy" if args.select == "balanced" else "mean_accuracy"
    config = {**{k: str(v) for k, v in vars(args).items()}, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY}
    best, history = -1.0, []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        chosen = groups[torch.arange(len(groups)), torch.randint(len(RATIOS), (len(groups),), generator=generator)]
        chosen = chosen[torch.randperm(len(chosen), generator=generator)]
        total_loss = 0.0
        for rows in chosen.split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            logits = model(train_set["rgb"][rows], train_set["pose"][rows])
            loss = F.cross_entropy(logits, train_set["label"][rows], weight=weight)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(rows)

        val = evaluate(predict(model, val_set, "cpu"), val_set)
        if val[key] > best:
            best = val[key]
            torch.save({"model": model.state_dict(), "model_args": model.model_args,
                        "config": config, "epoch": epoch}, run_dir / "best.pt")
        history.append({"epoch": epoch, "train_loss": total_loss / len(groups), **val})
        (run_dir / "history.json").write_text(json.dumps(history, indent=2))
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch}/{EPOCHS} | train loss {total_loss / len(groups):.4f} | "
                  f"val accuracy {val['mean_accuracy']:.2%} | "
                  f"val balanced {val['mean_balanced_accuracy']:.2%} | best {best:.2%}", flush=True)


def test(run_dir, args):
    checkpoint = torch.load(run_dir / "best.pt")
    model = FusionModel(**checkpoint["model_args"])
    model.load_state_dict(checkpoint["model"])
    data = load_split(args.split, args.rgb_dir, args.pose_dir)
    logits = predict(model, data, "cpu")
    result = {"epoch": checkpoint["epoch"], **evaluate(logits, data)}

    probs = logits.softmax(1)
    rows = []
    for i, sample_id in enumerate(data["ids"]):
        row = {"sample_id": sample_id, "ratio": round(float(data["ratio"][i]), 1), "label": int(data["label"][i]), "pred": int(logits[i].argmax())}
        row.update({f"score_{name}": float(probs[i, j]) for j, name in enumerate(CLASSES)})
        rows.append(row)
    pd.DataFrame(rows).to_csv(run_dir / f"predictions_{args.split}.csv", index=False)
    (run_dir / f"{args.split}_metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "test"])
    parser.add_argument("--name", default="s0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rgb-dir", default="runs/expA/rgb_cache/finetuned")
    parser.add_argument("--pose-dir", default="runs/expA/stgcn/s0")
    parser.add_argument("--class-weight", default="none", choices=["none", "balanced"])
    parser.add_argument("--select", default="accuracy", choices=["accuracy", "balanced"])
    parser.add_argument("--split", default="val", choices=["val", "test"])
    args = parser.parse_args()

    run_dir = RUNS / args.name
    if args.command == "train":
        train(run_dir, args)
    else:
        test(run_dir, args)


if __name__ == "__main__":
    main()