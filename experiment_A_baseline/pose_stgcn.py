# Experiment A: the midterm ST-GCN (Pose/, unchanged) on Gym99 13-joint pose,
# then its features for the fusion head.

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader

from data_process.gym_pose import make_dataset
from Pose.pose_model import PoseModel
from Pose.pose_transform import calibrate_fallback_k
from Pose.train_pose import validate

RUNS = Path("runs/expA/stgcn")
EPOCHS = 120
BATCH_SIZE = 32
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-2
LABEL_SMOOTHING = 0.1


def evaluate(model, dataset, device):
    result = validate(model, DataLoader(dataset, batch_size=256), device, keep_predictions=True)
    rows = pd.DataFrame(result["rows"], columns=["sample_id", "ratio", "label", "pred", "probs"])
    balanced = {str(r): float((g.pred == g.label).groupby(g.label).mean().mean()) for r, g in rows.groupby("ratio")}
    result["balanced_accuracy_by_ratio"] = balanced
    result["mean_balanced_accuracy"] = sum(balanced.values()) / len(balanced)
    return result


def train(run_dir, device, args):
    torch.manual_seed(args.seed)
    train_set = make_dataset("train", head=args.head)
    val_set = make_dataset("val", head=args.head)
    fallback_k = calibrate_fallback_k(train_set.samples)

    model = PoseModel(num_classes=train_set.num_classes, fallback_k=fallback_k).to(device)
    model.augment = True
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=LEARNING_RATE, total_steps=args.epochs * len(train_loader), pct_start=0.1)

    weight = None
    if args.class_weight == "balanced":
        labels = torch.tensor([s["label"] for s in train_set.samples])
        counts = torch.bincount(labels, minlength=train_set.num_classes).float()
        weight = (counts.sum() / (len(counts) * counts)).to(device)
    key = "mean_balanced_accuracy" if args.select == "balanced" else "mean_accuracy"

    config = {"dataset": "gym99", "seed": args.seed, "epochs": args.epochs, "head": args.head,
              "class_weight": args.class_weight, "select": args.select,
              "label_smoothing": LABEL_SMOOTHING, "fallback_k": fallback_k}
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    best, history, start = -1.0, [], time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            pose = batch["pose"].to(device)
            visibility = batch["joint_visibility"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = cross_entropy(model(pose, visibility), labels, weight=weight, label_smoothing=LABEL_SMOOTHING)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * len(labels)

        entry = {"epoch": epoch, "train_loss": total_loss / len(train_set)}
        if epoch % 2 == 0 or epoch == args.epochs:
            val = evaluate(model, val_set, device)
            val.pop("rows")
            if val[key] > best:
                best = val[key]
                torch.save({"model": model.state_dict(), "model_args": model.model_args,
                            "epoch": epoch, "config": config}, run_dir / "best.pt")
            entry.update(val)
            print(f"Epoch {epoch}/{args.epochs} | train loss {entry['train_loss']:.4f} | "
                  f"val accuracy {val['mean_accuracy']:.2%} | "
                  f"val balanced {val['mean_balanced_accuracy']:.2%} | best {best:.2%} | "
                  f"{time.time() - start:.0f}s", flush=True)
        history.append(entry)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2))


def load(run_dir, device):
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model = PoseModel.from_checkpoint(run_dir / "best.pt").to(device).eval()
    return model, checkpoint["config"].get("head", "face_mean")


def test(run_dir, device, split):
    model, head = load(run_dir, device)
    dataset = make_dataset(split, head=head)
    result = evaluate(model, dataset, device)

    names = sorted(dataset.class_to_idx, key=dataset.class_to_idx.get)
    rows = []
    for sample_id, ratio, label, pred, probs in result.pop("rows"):
        row = {"sample_id": sample_id, "ratio": ratio, "label": label, "pred": pred}
        row.update({f"score_{name}": p for name, p in zip(names, probs)})
        rows.append(row)

    pd.DataFrame(rows).to_csv(run_dir / f"predictions_{split}.csv", index=False)
    (run_dir / f"{split}_metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


@torch.no_grad()
def features(run_dir, device):
    model, head = load(run_dir, device)

    for split in ("train", "val", "test"):
        dataset = make_dataset(split, training=False, head=head)
        ids, ratios, labels, feats = [], [], [], []
        for batch in DataLoader(dataset, batch_size=256):
            pose = batch["pose"].to(device)
            visibility = batch["joint_visibility"].to(device)
            feats.append(model.extract_features(pose, visibility).cpu())
            ids += batch["sample_id"]
            ratios.append(batch["ratio"])
            labels.append(batch["label"])

        cache = {"sample_id": ids, "ratio": torch.cat(ratios), "label": torch.cat(labels),
                 "features": torch.cat(feats), "checkpoint": str(run_dir / "best.pt")}
        torch.save(cache, run_dir / f"features_{split}.pt")
        print(split, tuple(cache["features"].shape))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "test", "features"])
    parser.add_argument("--name", default="s0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--head", default="face_mean", choices=["face_mean", "nose"])
    parser.add_argument("--class-weight", default="none", choices=["none", "balanced"])
    parser.add_argument("--select", default="accuracy", choices=["accuracy", "balanced"])
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()

    run_dir, device = RUNS / args.name, torch.device(args.device)
    if args.command == "train":
        train(run_dir, device, args)
    elif args.command == "test":
        test(run_dir, device, args.split)
    else:
        features(run_dir, device)


if __name__ == "__main__":
    main()