# Gym99 dataset with pose mapped to the 13 joints used by Pose/.
# The mapping itself is Pose/gym_pose.py (shared with groups B and C).

from pathlib import Path
from Pose.gym_pose import coco17_to_penn13
from .gym_data import Gym99Dataset


class Gym99Pose13(Gym99Dataset):
    def __init__(self, *args, head="nose", **kwargs):
        kwargs.setdefault("option", "pose")
        super().__init__(*args, **kwargs)
        if self.option == "rgb":
            raise ValueError("Gym99Pose13 needs option='pose' or 'fusion'")
        self.head = head

        for s in self.samples:
            s["pose"], s["visibility"], s["keypoint_score"] = coco17_to_penn13(
                s["pose"], s["visibility"], s["keypoint_score"], head=head)


def make_dataset(split, data_root="data/Gym99", splits_dir="splits/gym99", **kwargs):
    splits_dir = Path(splits_dir)
    kwargs.setdefault("training", split == "train")
    return Gym99Pose13(data_root, splits_dir / f"{split}.txt", splits_dir / "classes.csv", **kwargs)