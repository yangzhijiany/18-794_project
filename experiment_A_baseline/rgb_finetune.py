# Experiment A: fine-tune the midterm RGB model (RGB/, unchanged) on Gym99,
# in the same two stages as the midterm: train the new head, then the whole network.
import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader

from data_process.gym_data import Gym99Dataset
from RGB.RGB_model import RGBModel, load_pretrained
from RGB.train_RGB_classifier import validate

DATA = Path("data/Gym99")
SPLITS = Path("splits/gym99")
PRETRAINED = Path("something-v1_resnet50_16frames.pth.tar")
RUNS = Path("runs/expA/rgb")
NUM_CLASSES = 6
BATCH_SIZE = 4
WEIGHT_DECAY = 1e-4
SEED = 666


def make_loader(split, workers, device):
    dataset = Gym99Dataset(DATA, SPLITS / f"{split}.txt", SPLITS / "classes.csv", option="rgb", training=(split == "train"))
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=(split == "train"), num_workers=workers, pin_memory=(device.type == "cuda"))


def fit(model, optimizer, epochs, run_dir, device, workers):
    run_dir.mkdir(parents=True)
    train_loader = make_loader("train", workers, device)
    val_loader = make_loader("val", workers, device)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, history = -1.0, []
    start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            rgb, labels = batch["rgb"].to(device), batch["label"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp):
                loss = cross_entropy(model(rgb), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(labels)
            if step % 50 == 0:
                print(f"  epoch {epoch} | batch {step}/{len(train_loader)} | "
                      f"{time.time() - start:.0f}s", flush=True)

        val = validate(model, val_loader, device)
        if val["mean_accuracy"] > best:
            best = val["mean_accuracy"]
            torch.save({"model": model.state_dict(), "epoch": epoch}, run_dir / "best.pt")

        train_loss = total_loss / len(train_loader.dataset)
        history.append({"epoch": epoch, "train_loss": train_loss, **val})
        (run_dir / "history.json").write_text(json.dumps(history, indent=2))
        print(f"Epoch {epoch}/{epochs} | train loss {train_loss:.4f} | "
              f"val accuracy {val['mean_accuracy']:.2%} | best {best:.2%} | "
              f"{time.time() - start:.0f}s", flush=True)


def train_head(device, workers):
    model = RGBModel(num_classes=NUM_CLASSES)
    load_pretrained(model, PRETRAINED)
    model.freeze_backbone(True)
    optimizer = torch.optim.AdamW(model.new_fc.parameters(), lr=1e-3, weight_decay=WEIGHT_DECAY)
    fit(model.to(device), optimizer, 8, RUNS / "head", device, workers)


def train_finetune(device, workers):
    model = RGBModel(num_classes=NUM_CLASSES)
    model.load_state_dict(torch.load(RUNS / "head/best.pt", map_location="cpu")["model"])
    model.freeze_backbone(False)
    optimizer = torch.optim.AdamW([{"params": model.base_model.parameters(), "lr": 1e-5}, {"params": model.new_fc.parameters(), "lr": 1e-4},], weight_decay=WEIGHT_DECAY)
    fit(model.to(device), optimizer, 12, RUNS / "finetune", device, workers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["head", "finetune"])
    parser.add_argument("--workers", type=int, default=2)
    if torch.cuda.is_available():
        default_device = "cuda"
    elif torch.backends.mps.is_available():
        default_device = "mps"
    else:
        default_device = "cpu"
    parser.add_argument("--device", default=default_device)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    stages = {"head": train_head, "finetune": train_finetune}
    stages[args.stage](torch.device(args.device), args.workers)


if __name__ == "__main__":
    main()