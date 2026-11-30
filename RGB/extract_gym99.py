import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data_process.gym_data import Gym99Dataset
from .RGB_model import RGBModel, load_pretrained

SPLITS = Path("splits/gym99")


def load_model(weights):
    model = RGBModel(num_classes=6)
    checkpoint = torch.load(weights, map_location="cpu")
    if "model_state_dict" in checkpoint:
        load_pretrained(model, weights)
    else:
        model.load_state_dict(checkpoint["model"])
    return model.eval()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = load_model(args.weights).to(device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        dataset = Gym99Dataset("data/Gym99", SPLITS / f"{split}.txt", SPLITS / "classes.csv", option="rgb", training=False)
        loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers)
        ids, ratios, labels, feats = [], [], [], []
        for step, batch in enumerate(loader, 1):
            feats.append(model.extract_features(batch["rgb"].to(device)).float().cpu())
            ids += batch["sample_id"]
            ratios.append(batch["ratio"])
            labels.append(batch["label"])
            if step % 200 == 0:
                print(f"  {split}: batch {step}/{len(loader)}", flush=True)

        cache = {"sample_id": ids, "ratio": torch.cat(ratios), "label": torch.cat(labels), "features": torch.cat(feats), "checkpoint": str(Path(args.weights).resolve())}
        torch.save(cache, output / f"features_{split}.pt")
        print(split, tuple(cache["features"].shape), flush=True)


if __name__ == "__main__":
    main()