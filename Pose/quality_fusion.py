# Quality-aware late fusion for task B.
#
# The fine-tuned RGB features almost separate the training split, so a fusion head trained on train learns to
# ignore pose. Pose is still complementary (it is right on many samples where RGB is wrong), but its own
# confidence does not show when. This fusion therefore
#   - is trained on the validation split, whose RGB features come from videos the RGB model never saw, and
#   - sees, besides the RGB and pose log-probabilities, four skeleton-quality measures of the observed prefix
#     (mean keypoint score, valid-joint fraction, left/right swap rate between consecutive frames, limb-length
#     variation) and their products with the log-probabilities, so it can trust pose more when the skeleton is good.
# Model: standardized multinomial logistic regression (class-balanced), C chosen by 5-fold cross-validation
# grouped by video inside the validation split, refit on the whole validation split, applied to test.
#
#   python -m Pose.quality_fusion --rgb-run runs/two_stream/rgb_only_ft_s0 --pose-run runs/two_stream/b_w64_s0 \
#       --name b_qfusion_ft_s0
# --pose-csv-dir uses a folder with predictions_{val,test}.csv (columns sample_id, ratio, label, score_*)
# instead of --pose-run, e.g. task A's ST-GCN, to compare pose models under the same fusion.
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from Pose.train_two_stream import RATIOS, RUNS, load_split

PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)]   # Penn-13 right/left pairs
LIMBS = [(1, 3), (2, 4), (7, 9), (8, 10)]                      # upper arms, thighs
C_GRID = [0.01, 0.1, 1.0, 10.0]


def quality_features(split, head="nose"):
    """(sample_id, ratio) -> [mean keypoint score, valid fraction, left/right swap rate, limb-length CV],
    computed over the distinct sampled frames of each observed prefix."""
    d = load_split(split, head)
    pose, vis, score, idx = d["pose"].numpy(), d["vis"].numpy() > 0.5, d["score"].numpy(), d["idx"].numpy()
    out = {}
    for v, sid in enumerate(d["ids"]):
        for k, ratio in enumerate(RATIOS):
            _, first = np.unique(idx[v, k], return_index=True)
            keep = np.sort(first)
            p, ok, sc = pose[v, k, keep], vis[v, k, keep], score[v, k, keep]
            mean_score = float(sc[ok].mean()) if ok.any() else 0.0
            swaps = []
            for t in range(1, len(keep)):
                pairs = [(a, b) for a, b in PAIRS if ok[t, a] and ok[t, b] and ok[t - 1, a] and ok[t - 1, b]]
                if not pairs:
                    continue
                same = sum(np.linalg.norm(p[t, a] - p[t - 1, a]) + np.linalg.norm(p[t, b] - p[t - 1, b]) for a, b in pairs)
                swap = sum(np.linalg.norm(p[t, a] - p[t - 1, b]) + np.linalg.norm(p[t, b] - p[t - 1, a]) for a, b in pairs)
                swaps.append(float(swap < same))
            cvs = []
            for a, b in LIMBS:
                m = ok[:, a] & ok[:, b]
                if m.sum() >= 3:
                    length = np.linalg.norm(p[m, a] - p[m, b], axis=1)
                    cvs.append(length.std() / (length.mean() + 1e-6))
            out[(sid, round(float(ratio), 1))] = [mean_score, float(ok.mean()),
                                                  float(np.mean(swaps)) if swaps else 0.0,
                                                  float(np.mean(cvs)) if cvs else 1.0]
    return out


def run_logprobs(run_dir, split):
    lg = torch.load(Path(run_dir) / f"logits_{split}.pt", map_location="cpu", weights_only=True)
    return ([str(s) for s in lg["sample_id"]], lg["ratio"].numpy().astype(float), lg["label"].numpy(),
            torch.log_softmax(lg["logits"].float(), 1).numpy())


def csv_logprobs(folder, split, order):
    with open(Path(folder) / f"predictions_{split}.csv") as f:
        rows = list(csv.DictReader(f))
    cols = [c for c in rows[0] if c.startswith("score_")]
    table = {(r["sample_id"], round(float(r["ratio"]), 1)): r for r in rows}
    picked = [table[(s, round(float(r), 1))] for s, r in order]
    scores = np.array([[float(r[c]) for c in cols] for r in picked])
    return np.array([int(r["label"]) for r in picked]), np.log(np.clip(scores, 1e-8, 1.0))


def balanced_acc(y, p):
    return float(np.mean([(p[y == c] == c).mean() for c in np.unique(y)]))


def per_ratio(y, r, p):
    return {str(k): balanced_acc(y[np.isclose(r, k)], p[np.isclose(r, k)]) for k in RATIOS}


def design(split, args, quality):
    ids, ratio, label, rgb = run_logprobs(args.rgb_run, split)
    if args.pose_run:
        ids2, ratio2, label2, pose = run_logprobs(args.pose_run, split)
        if ids2 != ids or not np.allclose(ratio2, ratio) or not (label2 == label).all():
            raise ValueError(f"{split}: RGB and pose runs list different samples")
    else:
        label2, pose = csv_logprobs(args.pose_csv_dir, split, list(zip(ids, ratio)))
        if not (label2 == label).all():
            raise ValueError(f"{split}: RGB and pose predictions have different labels")
    q = np.array([quality[(s, round(float(r), 1))] for s, r in zip(ids, ratio)])
    onehot = np.stack([np.isclose(ratio, k) for k in RATIOS], 1).astype(float)
    x = np.concatenate([rgb, pose, q, (pose[:, :, None] * q[:, None, :]).reshape(len(q), -1),
                        (rgb[:, :, None] * q[:, None, :]).reshape(len(q), -1), onehot], 1)
    return x, label, ratio, np.array(ids)


def fit(x, y, c):
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=c, max_iter=5000, class_weight="balanced").fit(scaler.transform(x), y)
    return scaler, model


def main():
    ap = argparse.ArgumentParser(description="Quality-aware late fusion of an RGB run and a pose run (task B)")
    ap.add_argument("--rgb-run", required=True, help="run folder with logits_{val,test}.pt (e.g. --arch rgb)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pose-run", help="pose-only run folder with logits_{val,test}.pt")
    src.add_argument("--pose-csv-dir", help="folder with predictions_{val,test}.csv of a pose model")
    ap.add_argument("--name", required=True)
    ap.add_argument("--head", default="nose")
    args = ap.parse_args()

    xv, yv, rv, gv = design("val", args, quality_features("val", args.head))
    xt, yt, rt, _ = design("test", args, quality_features("test", args.head))
    cv = {}
    for c in C_GRID:
        scores = []
        for tr, te in GroupKFold(5).split(xv, yv, gv):
            scaler, model = fit(xv[tr], yv[tr], c)
            pred = model.predict(scaler.transform(xv[te]))
            scores.append(np.mean(list(per_ratio(yv[te], rv[te], pred).values())))
        cv[str(c)] = float(np.mean(scores))
    best_c = float(max(cv, key=cv.get))
    scaler, model = fit(xv, yv, best_c)
    prob = model.predict_proba(scaler.transform(xt))
    pred = prob.argmax(1)

    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    bacc = per_ratio(yt, rt, pred)
    acc = {str(k): float((pred[np.isclose(rt, k)] == yt[np.isclose(rt, k)]).mean()) for k in RATIOS}
    metrics = {"acc": acc, "bacc": bacc, "mean_acc": float(np.mean(list(acc.values()))),
               "mean_bacc": float(np.mean(list(bacc.values())))}
    (out / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "config.json").write_text(json.dumps({"rgb_run": args.rgb_run, "pose_run": args.pose_run,
                                                 "pose_csv_dir": args.pose_csv_dir, "C": best_c,
                                                 "val_cv_mean_bacc": cv, "trained_on": "val"}, indent=2))
    ids, ratio, label, _ = run_logprobs(args.rgb_run, "test")
    with open(out / "predictions_test.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "ratio", "label", "pred"] + [f"score_{c}" for c in range(prob.shape[1])])
        for s, r, y, p, pr in zip(ids, ratio, label, pred, prob):
            w.writerow([s, f"{r:.1f}", int(y), int(p)] + [f"{v:.6f}" for v in pr])
    print(f"{args.name}: C={best_c} val-CV mean bacc {cv[str(best_c)]:.4f} | test mean bacc {metrics['mean_bacc']:.4f}")


if __name__ == "__main__":
    main()
