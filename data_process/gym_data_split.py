from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


# https://sdolivia.github.io/FineGym/resources/dataset/gym99_categories.txt
classes = {
    77: "backward_giant_circle_1_turn",
    78: "backward_giant_circle_half_turn",
    79: "backward_giant_circle",
    80: "forward_giant_circle_1_turn",
    81: "forward_giant_circle_half_turn",
    82: "forward_giant_circle",
}


def main():
    project_path = Path(__file__).resolve().parents[1]
    manifest_path = project_path / "data_process" / "gym_ub_validation.csv"
    split_path = project_path / "splits" / "gym99"

    df = pd.read_csv(manifest_path)
    df = df.loc[df["label_id"].isin(classes)].sort_values("video_id").reset_index(drop=True)
    if df["video_id"].duplicated().any() or set(df["label_id"]) != set(classes):
        raise ValueError("Expected unique videos from all six Gym99 giant-circle classes")

    checks = ["has_rgb", "has_pose", "frames_match", "size_match", "pose_shape_valid"]
    if not df[checks].all().all():
        raise ValueError("The Gym99 manifest contains unmatched videos or invalid pose records")

    class_to_idx = {label: index for index, label in enumerate(classes)}
    labels = df["label_id"].map(class_to_idx).to_numpy()
    groups = df["video_id"].str[:11].to_numpy()
    class_counts = np.bincount(labels, minlength=len(classes))

    # Keep source videos together and aim for 15% of each class in val and test.
    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=233)
    folds = [indices for _, indices in splitter.split(df, labels, groups)]
    fold_counts = [np.bincount(labels[indices], minlength=len(classes)) for indices in folds]
    pairs = []

    for val_fold, test_fold in combinations(range(len(folds)), 2):
        val_counts = fold_counts[val_fold]
        test_counts = fold_counts[test_fold]
        train_counts = class_counts - val_counts - test_counts
        if min(val_counts.min(), test_counts.min(), train_counts.min()) == 0:
            continue

        fractions = np.stack([val_counts, test_counts]) / class_counts
        error = float(np.mean((fractions - 0.15) ** 2))
        pairs.append((error, val_fold, test_fold))

    if not pairs:
        raise ValueError("Could not keep all classes in three source-disjoint splits")

    _, val_fold, test_fold = min(pairs)
    val = folds[val_fold]
    test = folds[test_fold]
    train = np.setdiff1d(np.arange(len(df)), np.concatenate([val, test]))
    splits = {"train": train, "val": val, "test": test}

    split_path.mkdir(parents=True, exist_ok=True)
    for split, indices in splits.items():
        ids = df.iloc[indices]["video_id"].sort_values()
        (split_path / f"{split}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        print(f"{split}: {len(ids)} clips, {len(set(groups[indices]))} source videos")

    pd.DataFrame({
        "label_id": list(class_to_idx.values()),
        "action": list(classes.values()),
        "original_label_id": list(classes),
    }).to_csv(split_path / "classes.csv", index=False)


if __name__ == "__main__":
    main()
