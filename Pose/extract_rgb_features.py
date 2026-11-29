# Frozen GSF (ResNet-50, Something-Something V1 weights) features for Gym99 giant circles.
# One 2048-d feature per (video, observation ratio), same prefix sampling as the pose models
# (data_process.sampling.sample_frame, 16 frames), Penn cache format:
#   features_{split}.pt = {sample_id, ratio, label, features [n, 2048], checkpoint}
#
#   python -m Pose.extract_rgb_features --out runs/rgb_frozen [--split train val test] [--device auto]
# Each video is decoded once; the seven prefixes reuse the decoded frames. Progress is saved every
# 100 videos (features_{split}.partial.pt) and a rerun continues from there.

import argparse
import time
from pathlib import Path

import torch

from data_process.gym_data import Gym99Dataset
from data_process.sampling import sample_frame
from data_process.transform import rgb_transform
from RGB.RGB_model import RGBModel, load_pretrained

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data/Gym99"
SPLITS = ROOT / "splits/gym99"
PRETRAINED = ROOT / "something-v1_resnet50_16frames.pth.tar"
RATIOS = (0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0)


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def decode(path, needed, total):
    import av
    frames = {}
    last = max(needed)
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        if stream.frames and stream.frames != total:
            raise ValueError(f"RGB and pose frame counts differ: {path.name}")
        for i, frame in enumerate(video.decode(stream)):
            if i in needed:
                frames[i] = frame.to_image()
            if i == last:
                break
    if len(frames) != len(needed):
        raise ValueError(f"Could not decode the sampled frames: {path.name}")
    return frames


def clip_tensor(s):
    """[7, 16, 3, 224, 224] for one video: the seven prefixes, decoded once."""
    idx = [sample_frame(s["total_frames"], r, 16)[1] for r in RATIOS]
    needed = sorted({int(i) for ix in idx for i in ix})
    frames = decode(s["video_path"], set(needed), s["total_frames"])
    size = frames[needed[0]].size
    if (size[1], size[0]) != tuple(s["original_size"]):
        raise ValueError(f"RGB and pose image sizes differ: {s['video_id']}")
    tensors = dict(zip(needed, rgb_transform([frames[i] for i in needed])))
    return torch.stack([torch.stack([tensors[int(i)] for i in ix]) for ix in idx])


class Clips(torch.utils.data.Dataset):
    """Decoding and resizing run in DataLoader workers, the GPU only does the forward pass."""

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        return s["video_id"], s["label"], clip_tensor(s)


def first(batch):
    return batch[0]


@torch.no_grad()
def extract(split, out_dir, device, pretrained=True, limit=None, workers=0):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"features_{split}.pt"
    if final.exists():
        print(f"{split}: already done")
        return
    ds = Gym99Dataset(DATA_ROOT, SPLITS / f"{split}.txt", SPLITS / "classes.csv", option="rgb")
    torch.manual_seed(0)    # only matters for --no-pretrained tests
    model = RGBModel(num_classes=len(ds.class_to_idx))
    if pretrained:
        load_pretrained(model, PRETRAINED)
    model.to(device).eval()
    partial = out_dir / f"features_{split}.partial.pt"
    done = torch.load(partial, weights_only=False) if partial.exists() else \
        {"sample_id": [], "ratio": [], "label": [], "features": []}
    seen = set(done["sample_id"])
    samples = ds.samples[:limit] if limit else ds.samples
    todo = [s for s in samples if s["video_id"] not in seen]
    loader = torch.utils.data.DataLoader(Clips(todo), batch_size=1, num_workers=workers,
                                         collate_fn=first, prefetch_factor=2 if workers else None)
    start = time.time()
    for n, (vid, label, clip) in enumerate(loader, 1):
        feats = model.extract_features(clip.to(device)).float().cpu()
        for k, r in enumerate(RATIOS):
            done["sample_id"].append(vid); done["ratio"].append(r)
            done["label"].append(label); done["features"].append(feats[k])
        if n % 100 == 0:
            torch.save(done, partial)
            print(f"{split}: {len(seen) // len(RATIOS) + n}/{len(samples)} videos, "
                  f"{(time.time() - start) / n:.2f} s/video", flush=True)
    # keep the split order of the samples (workers return in order; resumed runs append)
    order = {s["video_id"]: i for i, s in enumerate(samples)}
    rows = sorted(range(len(done["sample_id"])), key=lambda j: (order[done["sample_id"][j]], done["ratio"][j]))
    done = {k: [done[k][j] for j in rows] for k in ("sample_id", "ratio", "label", "features")}
    out = {"sample_id": done["sample_id"], "ratio": torch.tensor(done["ratio"]),
           "label": torch.tensor(done["label"], dtype=torch.long),
           "features": torch.stack(done["features"]),
           "checkpoint": PRETRAINED.name + (" (frozen SS-v1)" if pretrained else " (random init, test only)")}
    if not torch.isfinite(out["features"]).all():
        raise ValueError("non-finite features")
    torch.save(out, final)
    if partial.exists():
        partial.unlink()
    print(f"{split}: wrote {final} {tuple(out['features'].shape)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs/rgb_frozen"))
    ap.add_argument("--split", nargs="+", default=["val", "test", "train"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-pretrained", action="store_true", help="random weights, pipeline test only")
    ap.add_argument("--limit", type=int, default=None, help="first N videos only, pipeline test only")
    ap.add_argument("--workers", type=int, default=6, help="decoding workers (0 = main process)")
    a = ap.parse_args()
    device = pick_device(a.device)
    print("device:", device)
    for split in a.split:
        extract(split, a.out, device, pretrained=not a.no_pretrained, limit=a.limit, workers=a.workers)


if __name__ == "__main__":
    main()
