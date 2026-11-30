"""Select hard Gym99 action pairs on B validation, then compare A/B/C on test."""

import argparse
import csv
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev


RATIOS = (0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0)
EARLY_RATIOS = (0.1, 0.2, 0.3)
SEEDS = (0, 1, 2)


def read_predictions(path, labels):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"sample_id", "ratio", "label", "pred"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: expected columns {', '.join(sorted(required))}")
        for row in reader:
            key = row["sample_id"], round(float(row["ratio"]), 4)
            label, pred = int(row["label"]), int(row["pred"])
            if not key[0] or key[1] not in RATIOS or label not in labels or pred not in labels:
                raise ValueError(f"{path}:{reader.line_num}: invalid sample, ratio, or class ID")
            if key in rows:
                raise ValueError(f"{path}:{reader.line_num}: repeated sample and ratio {key}")
            rows[key] = label, pred

    videos = {}
    for (video, ratio), (label, _) in rows.items():
        videos.setdefault(video, {})[ratio] = label
    if not videos or any(set(parts) != set(RATIOS) or len(set(parts.values())) != 1
                         for parts in videos.values()):
        raise ValueError(f"{path}: each video must have all seven ratios and one true label")
    return rows


def read_split(templates, split, labels):
    runs = {}
    reference = None
    for model, template in templates.items():
        runs[model] = []
        for seed in SEEDS:
            path = Path(template.format(seed=seed)) / f"predictions_{split}.csv"
            rows = read_predictions(path, labels)
            truth = {key: label for key, (label, _) in rows.items()}
            if reference is None:
                reference = truth
            elif truth != reference:
                raise ValueError(f"{path}: sample IDs, ratios, or true labels disagree with the first {split} CSV")
            runs[model].append(rows)
    return runs


def confusion_score(runs, pair):
    left, right = pair
    rates = []
    for rows in runs:
        for ratio in EARLY_RATIOS:
            for label, other in ((left, right), (right, left)):
                predictions = [pred for (_, r), (true, pred) in rows.items()
                               if r == ratio and true == label]
                if not predictions:
                    raise ValueError(f"No validation samples for class {label} at ratio {ratio}")
                rates.append(mean(pred == other for pred in predictions))
    return mean(rates)


def select_pairs(validation, labels):
    groups = {"all_classes": tuple(sorted(labels))}
    candidates = []
    for direction in ("backward", "forward"):
        ids = sorted(label for label, name in labels.items() if name.startswith(direction + "_"))
        if len(ids) != 3:
            raise ValueError(f"Expected three Gym99 {direction} classes in classes.csv")
        scores = [(pair, confusion_score(validation, pair)) for pair in combinations(ids, 2)]
        winner, _ = max(scores, key=lambda item: item[1])
        groups[direction] = winner
        for pair, score in scores:
            candidates.append({"direction": direction, "first_class": labels[pair[0]],
                               "second_class": labels[pair[1]], "val_confusion_pct": 100 * score,
                               "selected": pair == winner})
    return groups, candidates


def balanced_accuracy(rows, classes, ratio):
    recalls = []
    for label in classes:
        predictions = [pred for (_, r), (true, pred) in rows.items() if r == ratio and true == label]
        if not predictions:
            raise ValueError(f"No test samples for class {label} at ratio {ratio}")
        recalls.append(mean(pred == label for pred in predictions))
    return 100 * mean(recalls)


def summarize(test, groups):
    summary = []
    for group, classes in groups.items():
        curves = {
            model: [[balanced_accuracy(rows, classes, ratio) for ratio in RATIOS] for rows in runs]
            for model, runs in test.items()
        }
        for index, ratio in enumerate((*RATIOS, "mean")):
            row = {"group": group, "observation_ratio": ratio}
            for model, seed_curves in curves.items():
                values = [mean(curve) if ratio == "mean" else curve[index] for curve in seed_curves]
                row[f"{model}_mean_pct"] = mean(values)
                row[f"{model}_sd_pp"] = stdev(values)
            row["C_minus_B_pp"] = row["C_mean_pct"] - row["B_mean_pct"]
            summary.append(row)
    return summary


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_curves(path, summary, groups, labels):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, layout="constrained")
    short_names = {"1_turn": "full turn", "half_turn": "half turn", "": "no turn"}
    for axis, direction in zip(axes, ("backward", "forward")):
        rows = [row for row in summary if row["group"] == direction and row["observation_ratio"] != "mean"]
        for model in ("A", "B", "C"):
            axis.plot([100 * ratio for ratio in RATIOS], [row[f"{model}_mean_pct"] for row in rows],
                      marker="o", label=model)
        names = [short_names[labels[label].removeprefix(f"{direction}_giant_circle").lstrip("_")]
                 for label in groups[direction]]
        axis.set_title(f"{direction.title()} giant circle\n{names[0]} vs. {names[1]}")
        axis.set_xlabel("Video observed (%)")
        axis.set_xticks([100 * ratio for ratio in RATIOS])
        axis.set_ylim(0, 100)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Balanced accuracy (%)")
    axes[1].legend(title="Model")
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", default="runs/expA/fusion/aligned_s{seed}", help="A run directory template")
    parser.add_argument("--b", default="runs/two_stream/b_rgb_ft_s{seed}", help="B run directory template")
    parser.add_argument("--c", default="runs/two_stream/c_finetuned_scratch_l01_s{seed}", help="C run directory template")
    parser.add_argument("--classes", type=Path, default=Path("splits/gym99/classes.csv"))
    parser.add_argument("--out", type=Path, default=Path("runs/gym99_early_comparison"))
    args = parser.parse_args()
    templates = {"A": args.a, "B": args.b, "C": args.c}
    for template in templates.values():
        if "{seed}" not in template:
            parser.error("Each run directory template must contain {seed}")

    try:
        with args.classes.open(encoding="utf-8-sig", newline="") as stream:
            labels = {int(row["label_id"]): row["action"] for row in csv.DictReader(stream)}
        if set(labels) != set(range(6)):
            raise ValueError("Expected the six Gym99 label IDs 0–5")
        validation = read_split({"B": args.b}, "val", labels)
        groups, candidates = select_pairs(validation["B"], labels)
        test = read_split(templates, "test", labels)
        summary = summarize(test, groups)
        args.out.mkdir(parents=True, exist_ok=True)
        write_csv(args.out / "validation_pairs.csv", candidates)
        write_csv(args.out / "test_balanced_accuracy.csv", summary)
        plot_curves(args.out / "hard_pairs.png", summary, groups, labels)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")

    print(f"Saved validation_pairs.csv, test_balanced_accuracy.csv, and hard_pairs.png to {args.out}")


if __name__ == "__main__":
    main()
