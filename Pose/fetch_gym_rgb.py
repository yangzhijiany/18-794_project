# Download only the RGB clips of the six giant-circle classes (train/val/test splits) from
# huggingface.co/datasets/Lozumi/FineGym-skeleton (FineGym-RGB-subactions/part1-4), about 850 MB.
#   python -m Pose.fetch_gym_rgb [--workers 8]
# Existing files are kept; a rerun downloads only what is missing.
import argparse
import csv
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://huggingface.co/datasets/Lozumi/FineGym-skeleton/resolve/main/FineGym-RGB-subactions/"
OUT = ROOT / "data/Gym99/FineGym-RGB-subactions"


def needed():
    ids = set()
    for split in ("train", "val", "test"):
        ids |= set((ROOT / "splits/gym99" / f"{split}.txt").read_text().split())
    with open(ROOT / "data_process/gym_ub_validation.csv", newline="") as f:
        rows = [r["rgb_path"] for r in csv.DictReader(f) if r["video_id"] in ids]
    if len(rows) != len(ids):
        raise ValueError(f"expected {len(ids)} clips in the manifest, found {len(rows)}")
    return rows


def fetch(rel):
    dst = OUT / rel
    if dst.exists() and dst.stat().st_size > 0:
        return "kept"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(BASE + rel, timeout=60) as r, open(tmp, "wb") as f:
                f.write(r.read())
            tmp.replace(dst)
            return "new"
        except Exception as e:          # retry transient network errors
            err = e
    raise RuntimeError(f"{rel}: {err}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    rels = needed()
    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(fetch, rels))
    print(f"{len(rels)} clips: {results.count('new')} downloaded, {results.count('kept')} already present")


if __name__ == "__main__":
    main()
