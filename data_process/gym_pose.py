# Map Gym99 COCO-17 keypoints to the 13 joints used by Pose/.
# References:
# COCO-17 joint order: https://github.com/open-mmlab/mmpose/blob/main/configs/_base_/datasets/coco.py
# Target 13-joint order: https://github.com/yangzhijiany/18-794_project/blob/82ef017dd89eee079bb9666383e6ba03692258be/Pose/pose_transform.py

from pathlib import Path
import numpy as np
from .gym_data import Gym99Dataset

COCO_TO_13 = [0, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
FACE = [0, 1, 2, 3, 4]


def coco_to_13(pose, visibility, score, head="face"):
    # pose [T, 17, 2], visibility [T, 17], score [T, 17] -> 13-joint versions
    pose13 = pose[:, COCO_TO_13].copy()
    vis13 = visibility[:, COCO_TO_13].copy()
    score13 = score[:, COCO_TO_13].copy()

    if head == "face":
        face = visibility[:, FACE] > 0.5
        count = face.sum(axis=1)
        pose13[:, 0] = (pose[:, FACE] * face[..., None]).sum(axis=1) / np.maximum(count, 1)[:, None]
        vis13[:, 0] = count > 0
        score13[:, 0] = np.where(face, score[:, FACE], 0).max(axis=1)
    elif head != "nose":
        raise ValueError("head must be 'face' or 'nose'")

    return pose13, vis13, score13


class Gym99Pose13(Gym99Dataset):

    def __init__(self, *args, head="face", **kwargs):
        kwargs.setdefault("option", "pose")
        super().__init__(*args, **kwargs)
        if self.option == "rgb":
            raise ValueError("Gym99Pose13 needs option='pose' or 'fusion'")
        self.head = head

        for s in self.samples:
            s["pose"], s["visibility"], s["keypoint_score"] = coco_to_13(
                s["pose"], s["visibility"], s["keypoint_score"], head)


def make_dataset(split, data_root="data/Gym99", splits_dir="splits/gym99", **kwargs):
    splits_dir = Path(splits_dir)
    kwargs.setdefault("training", split == "train")
    return Gym99Pose13(data_root, splits_dir / f"{split}.txt", splits_dir / "classes.csv", **kwargs)