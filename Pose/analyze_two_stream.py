# Analyses for group B on Gym99 (all read run folders under runs/two_stream/)
#
#   python -m Pose.analyze_two_stream probe   --b b_s0 b_s1 --alone motion_s0 motion_s1 --split val
#   python -m Pose.analyze_two_stream length
#   python -m Pose.analyze_two_stream summary
#   python -m Pose.analyze_two_stream attributes --runs b_s0 state_s0 ...
#
# probe: linear probe (standardized multinomial logistic regression) fitted on the
# frozen TRAIN-split motion features at all seven ratios, scored per ratio on val
# or test. It measures how much class information the motion encoder carries,
# independently of the head it was trained with.

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .train_two_stream import RATIOS, RUNS, load_split

LATE = ("0.4", "0.6", "0.8", "1.0")
# label ids: 0 backward 1 turn, 1 backward half, 2 backward none, 3 forward 1 turn, 4 forward half, 5 forward none
DIRECTION = np.array([0, 0, 0, 1, 1, 1])
TURN = np.array([2, 1, 0, 2, 1, 0])          # 0 none, 1 half, 2 full


def bacc(y, p):
    return float(np.mean([(p[y == c] == c).mean() for c in np.unique(y)]))


def per_ratio(y, p, ratio):
    return {str(r): bacc(y[np.isclose(ratio, r)], p[np.isclose(ratio, r)]) for r in RATIOS}




def probe_run(run, split, key="motion"):
    tr = torch.load(RUNS / run / "features_train.pt", weights_only=False)
    te = torch.load(RUNS / run / f"features_{split}.pt", weights_only=False)
    xtr = torch.nn.functional.normalize(tr[key], dim=1).numpy()
    xte = torch.nn.functional.normalize(te[key], dim=1).numpy()
    scaler = StandardScaler().fit(xtr)
    clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
    clf.fit(scaler.transform(xtr), tr["label"].numpy())
    p = clf.predict(scaler.transform(xte))
    y, ratio = te["label"].numpy(), te["ratio"].numpy()
    return per_ratio(y, p, ratio), (y, p, ratio, te["sample_id"])


def head_metrics(run, split):
    return json.loads((RUNS / run / f"{split}_metrics.json").read_text())


def cmd_probe(a):
    out = {"split": a.split, "b": {}, "alone": {}, "alone_head": {}}
    paired = []
    for b, alone in zip(a.b, a.alone):
        pb, db = probe_run(b, a.split)
        pa, da = probe_run(alone, a.split)
        out["b"][b], out["alone"][alone] = pb, pa
        out["alone_head"][alone] = head_metrics(alone, a.split)["bacc"]
        paired.append((db, da))
    mean = lambda d: float(np.mean([d[r] for r in LATE]))
    gaps = [mean(out["alone"][al]) - mean(out["b"][b]) for b, al in zip(a.b, a.alone)]
    controls = [abs(float(np.mean(list(out["alone"][al].values())))
                    - float(np.mean(list(out["alone_head"][al].values())))) for al in a.alone]
    # paired bootstrap over videos of the late-ratio gap (pooled over seeds)
    rng = np.random.default_rng(0)
    vids = sorted(set(paired[0][0][3]))
    boot = []
    for _ in range(1000):
        counts = np.bincount(rng.choice(len(vids), len(vids), replace=True), minlength=len(vids))
        w = {vids[i]: counts[i] for i in range(len(vids))}
        g = []
        for (yb, pb_, rb, sb), (ya, pa_, ra, sa) in paired:
            for r in LATE:
                m = np.isclose(rb, float(r))
                ww = np.array([w[s] for s, keep in zip(sb, m) if keep])
                yy, b_, a_ = yb[m], pb_[m], pa_[m]
                rec = lambda pred: np.mean([np.sum(ww[(yy == c)] * (pred[yy == c] == c)) /
                                            max(np.sum(ww[yy == c]), 1) for c in np.unique(yy)])
                g.append(rec(a_) - rec(b_))
        boot.append(np.mean(g))
    out.update({"late_gap_points_per_seed": [100 * g for g in gaps],
                "late_gap_points_mean": 100 * float(np.mean(gaps)),
                "late_gap_points_ci95": [100 * float(np.percentile(boot, 2.5)),
                                         100 * float(np.percentile(boot, 97.5))],
                "probe_vs_head_abs_diff_points": [100 * c for c in controls]})
    print(json.dumps(out, indent=2))
    Path(a.out).write_text(json.dumps(out, indent=2)) if a.out else None


def cmd_length(a):
    """Length / duplicate-pattern control: what the number of distinct sampled frames alone predicts."""
    tr, res = load_split("train", "nose"), {}
    def distinct(d):
        return torch.tensor([[len(set(d["idx"][v, k].tolist())) for k in range(len(RATIOS))]
                             for v in range(len(d["ids"]))])
    dtr = distinct(tr)
    for split in ("val", "test"):
        d = load_split(split, "nose")
        dd = distinct(d)
        y = d["label"].numpy()
        out = {}
        for k, r in enumerate(RATIOS):
            table = pd.Series(tr["label"].numpy()).groupby(dtr[:, k].numpy()).agg(lambda s: s.value_counts().index[0])
            p = np.array([table.get(x, 2) for x in dd[:, k].numpy()])
            out[str(r)] = {"acc": float((p == y).mean()), "bacc": bacc(y, p)}
        res[split] = out
    print(json.dumps(res, indent=2))


def cmd_summary(a):
    rows = []
    for run in sorted(p.name for p in RUNS.iterdir()
                      if (p / "val_metrics.json").exists() and (p / "test_metrics.json").exists()):
        cfg = json.loads((RUNS / run / "config.json").read_text())
        for split in ("val", "test"):
            m = head_metrics(run, split)
            rows.append({"run": run, "arch": cfg["arch"], "seed": cfg["seed"], "norm": cfg["norm"],
                         "dup": cfg["duplicates"], "split": split, "mean_bacc": m["mean_bacc"],
                         "mean_acc": m["mean_acc"], **{f"bacc_{r}": m["bacc"][str(r)] for r in RATIOS}})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(df.round(3).to_string(index=False))
    if a.out:
        df.to_csv(a.out, index=False)


def cmd_attributes(a):
    rows = []
    for run in a.runs:
        lg = torch.load(RUNS / run / f"logits_{a.split}.pt", weights_only=False)
        y, p, ratio = lg["label"].numpy(), lg["logits"].argmax(1).numpy(), lg["ratio"].numpy()
        for r in RATIOS:
            m = np.isclose(ratio, r)
            rows.append({"run": run, "ratio": r, "class_bacc": bacc(y[m], p[m]),
                         "direction_bacc": bacc(DIRECTION[y[m]], DIRECTION[p[m]]),
                         "turn_bacc": bacc(TURN[y[m]], TURN[p[m]])})
    df = pd.DataFrame(rows)
    print(df.round(3).to_string(index=False))
    if a.out:
        df.to_csv(a.out, index=False)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--b", nargs="+", required=True)
    p.add_argument("--alone", nargs="+", required=True)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--out", default=None)
    sub.add_parser("length")
    s = sub.add_parser("summary")
    s.add_argument("--out", default=None)
    t = sub.add_parser("attributes")
    t.add_argument("--runs", nargs="+", required=True)
    t.add_argument("--split", default="val", choices=["val", "test"])
    t.add_argument("--out", default=None)
    a = ap.parse_args()
    {"probe": cmd_probe, "length": cmd_length, "summary": cmd_summary,
     "attributes": cmd_attributes}[a.command](a)


if __name__ == "__main__":
    main()
