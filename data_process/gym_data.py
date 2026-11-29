from collections import Counter
from numbers import Integral
from pathlib import Path
import csv
import pickle
import re

import numpy as np
import torch
from torch.utils.data import Dataset

from .sampling import sample_frame


def video_key(name):
    pattern = r"(.{11})_(?:E_)?(\d{6})_(\d{6})_(?:A_)?(\d{4})_(\d{4})"
    match = re.fullmatch(pattern, name)
    if match is None:
        raise ValueError(f"Unexpected Gym99 video ID: {name}")
    return "_".join(match.groups())


class Gym99Dataset(Dataset):
    """Load RGB and/or COCO-17 pose from the same Gym99 video prefix."""

    def __init__(
        self,
        data_path,
        split_file,
        classes_file,
        option="fusion",
        training=False,
        ratios=(0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0),
        num_frames=16,
        min_score=0.30,
        min_joints=5,
    ):
        self.data_path = Path(data_path)
        self.option = option
        self.training = training
        self.ratios = tuple(float(ratio) for ratio in ratios)
        self.num_frames = num_frames
        self.min_joints = min_joints

        if option not in ("rgb", "pose", "fusion"):
            raise ValueError("option must be rgb, pose, or fusion")
        if not self.ratios or any(not 0 < ratio <= 1 for ratio in self.ratios):
            raise ValueError("Ratios must be in (0, 1]")
        if len(set(self.ratios)) != len(self.ratios):
            raise ValueError("Ratios must be unique")
        if not isinstance(num_frames, Integral) or num_frames < 1:
            raise ValueError("num_frames must be a positive integer")
        if not 0 <= min_score <= 1:
            raise ValueError("min_score must be in [0, 1]")
        if not isinstance(min_joints, Integral) or not 1 <= min_joints <= 17:
            raise ValueError("min_joints must be an integer in [1, 17]")

        names = Path(split_file).read_text(encoding="utf-8-sig").split()
        self.video_ids = [video_key(name) for name in names]
        selected_ids = set(self.video_ids)
        if not selected_ids or len(selected_ids) != len(self.video_ids):
            raise ValueError(f"Expected a nonempty list of unique video IDs in {split_file}")

        with Path(classes_file).open(newline="", encoding="utf-8-sig") as f:
            classes = list(csv.DictReader(f))
        self.class_to_idx = {row["action"]: int(row["label_id"]) for row in classes}
        self.original_label_to_idx = {
            int(row["original_label_id"]): int(row["label_id"]) for row in classes
        }
        self.num_classes = len(classes)
        if (
            not self.num_classes
            or len(self.class_to_idx) != self.num_classes
            or len(self.original_label_to_idx) != self.num_classes
            or sorted(self.original_label_to_idx.values()) != list(range(self.num_classes))
        ):
            raise ValueError(f"Expected unique classes with consecutive label IDs in {classes_file}")

        annotations = {}
        pose_path = self.data_path / "Gym99-skeleton-V2.pkl"
        with pose_path.open("rb") as f:
            pose_data = pickle.load(f)

        for pose in pose_data["annotations"]:
            video_id = video_key(pose["frame_dir"])
            if video_id not in selected_ids:
                continue
            if video_id in annotations:
                raise ValueError(f"Duplicate Gym99 pose record: {video_id}")
            annotations[video_id] = pose

        rgb_files = {}
        if self.option in ("rgb", "fusion"):
            rgb_root = self.data_path / "FineGym-RGB-subactions"
            for path in rgb_root.glob("part*/*.mp4"):
                video_id = video_key(path.stem)
                if video_id not in selected_ids:
                    continue
                if video_id in rgb_files:
                    raise ValueError(f"Duplicate Gym99 RGB video: {video_id}")
                rgb_files[video_id] = path

        self.samples = []
        for video_id in self.video_ids:
            if video_id not in annotations:
                raise ValueError(f"Missing Gym99 pose record: {video_id}")
            annotation = annotations[video_id]
            original_label = annotation["label"]
            if original_label not in self.original_label_to_idx:
                raise ValueError(f"Unmapped Gym99 class {original_label}: {video_id}")

            total_frames = int(annotation["total_frames"])
            original_size = tuple(annotation["original_shape"])
            if total_frames < 1 or len(original_size) != 2 or min(original_size) < 1:
                raise ValueError(f"Invalid Gym99 frame metadata: {video_id}")

            sample = {
                "video_id": video_id,
                "label": self.original_label_to_idx[original_label],
                "total_frames": total_frames,
                "original_size": original_size,
            }

            if self.option in ("rgb", "fusion"):
                if video_id not in rgb_files:
                    raise FileNotFoundError(f"Missing Gym99 RGB video: {video_id}")
                sample["video_path"] = rgb_files[video_id]

            if self.option in ("pose", "fusion"):
                keypoints = np.asarray(annotation["keypoint"], dtype=np.float32)
                scores = np.asarray(annotation["keypoint_score"], dtype=np.float32)
                if keypoints.shape != (1, total_frames, 17, 2) or scores.shape != (1, total_frames, 17):
                    raise ValueError(f"Unexpected Gym99 pose shape: {video_id}")

                height, width = annotation["img_shape"]
                x, y = keypoints[0].transpose(2, 0, 1)
                valid = (
                    np.isfinite(scores[0])
                    & (scores[0] > 0)
                    & (scores[0] >= min_score)
                    & (x >= 0) & (x < width)
                    & (y >= 0) & (y < height)
                )
                sample["pose"] = np.where(valid[..., None], keypoints[0], 0)
                sample["visibility"] = valid.astype(np.float32)
                sample["keypoint_score"] = np.where(np.isfinite(scores[0]), scores[0], 0)
                sample["pose_size"] = (height, width)

            self.samples.append(sample)

    def __len__(self):
        if self.training:
            return len(self.samples)
        return len(self.samples) * len(self.ratios)

    def __getitem__(self, index):
        if self.training:
            video_index = index
            ratio_index = torch.randint(len(self.ratios), ()).item()
        else:
            video_index = index // len(self.ratios)
            ratio_index = index % len(self.ratios)

        sample = self.samples[video_index]
        ratio = self.ratios[ratio_index]
        prefix_length, indices = sample_frame(sample["total_frames"], ratio, self.num_frames)

        output = {
            "sample_id": sample["video_id"],
            "label": torch.tensor(sample["label"], dtype=torch.long),
            "ratio": torch.tensor(ratio, dtype=torch.float32),
            "original_length": sample["total_frames"],
            "prefix_length": prefix_length,
            "frame_indices": torch.from_numpy(indices),
            "original_size": torch.tensor(sample["original_size"]),
        }

        if self.option in ("rgb", "fusion"):
            output["rgb"] = self.read_rgb(sample, indices)

        if self.option in ("pose", "fusion"):
            visibility = sample["visibility"][indices]
            output["pose"] = torch.from_numpy(sample["pose"][indices])
            output["joint_visibility"] = torch.from_numpy(visibility)
            output["keypoint_score"] = torch.from_numpy(sample["keypoint_score"][indices])
            output["pose_valid_mask"] = torch.from_numpy(visibility.sum(axis=1) >= self.min_joints)
            output["pose_size"] = torch.tensor(sample["pose_size"])

        return output

    def read_rgb(self, sample, indices):
        import av

        from .transform import rgb_transform

        frames = {}
        needed = set(indices.tolist())
        last_frame = int(indices[-1])
        video_id = sample["video_id"]
        with av.open(str(sample["video_path"])) as video:
            if not video.streams.video:
                raise ValueError(f"No RGB stream: {video_id}")
            stream = video.streams.video[0]
            if stream.frames and stream.frames != sample["total_frames"]:
                raise ValueError(f"RGB and pose frame counts differ: {video_id}")

            for frame_index, frame in enumerate(video.decode(stream)):
                if frame_index in needed:
                    frames[frame_index] = frame.to_image()
                if frame_index == last_frame:
                    break

        if len(frames) != len(needed):
            raise ValueError(f"Could not decode the sampled RGB prefix: {video_id}")
        width, height = frames[int(indices[0])].size
        if (height, width) != sample["original_size"]:
            raise ValueError(f"RGB and pose image sizes differ: {video_id}")

        return rgb_transform([frames[int(index)] for index in indices])
