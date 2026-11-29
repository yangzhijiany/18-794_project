# Gym99 (COCO-17) -> Penn-13 joints, used by groups B and C
#
# Same joint order as data_process/gym_pose.py (coco_to_13). Checked on all 169,060 frames of the
# six-class train/val/test splits: the 12 body joints and the face-mean head are identical; with
# head="nose" the two differ only in the 158 frames whose nose is invalid (here: face-mean fallback).
#
# Penn order (see Pose/pose_transform.py): 0 head, then (right, left) pairs:
# 1/2 shoulder, 3/4 elbow, 5/6 wrist, 7/8 hip, 9/10 knee, 11/12 ankle.
# COCO order: 0 nose, 1/2 l/r eye, 3/4 l/r ear, 5/6 l/r shoulder, 7/8 l/r elbow,
# 9/10 l/r wrist, 11/12 l/r hip, 13/14 l/r knee, 15/16 l/r ankle.
# COCO lists LEFT first, Penn lists RIGHT first, so every pair is swapped.
#
# head = the nose by default (face mean if the nose is invalid); valid if any face
# point is valid. head="face_mean" averages nose, eyes and ears instead. The nose was
# chosen on val (B, seed 0: mean balanced accuracy 0.267 vs 0.247 with the face mean).
# The facing direction that forward vs. backward circles depend on in 2D sits in nose
# vs. ear midpoint, which no single head point keeps (see --facing in train_two_stream).
#
# Validity comes from data_process.gym_data.Gym99Dataset (score >= min_score and
# inside the image). Note: Gym99-skeleton-V2 scores are NOT probabilities
# (train range about -1.6 to 16, median 4.3), so the loader default
# min_score = 0.3 keeps about 99.9% of joints. Lower scores go with larger
# frame-to-frame jitter. The threshold is the shared validity rule (owner: A).

import numpy as np
import torch

COCO_FACE = [0, 1, 2, 3, 4]
# Penn index -> COCO index (head handled separately)
PENN_FROM_COCO = [None, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
COCO_FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


HEAD_MODES = ("nose", "face_mean")


def coco17_to_penn13(pose, visibility, score=None, head="nose"):
    """pose [..., 17, 2], visibility [..., 17] (0/1), score [..., 17] or None.

    head = "nose": the nose (face mean if the nose is invalid). Default.
    head = "face_mean": mean of nose, eyes and ears.
    Works on numpy arrays or torch tensors. Returns (pose13, vis13, score13).
    Invalid joints keep coordinate 0, as in the loader.
    """
    if head not in HEAD_MODES:
        raise ValueError(f"head must be one of {HEAD_MODES}")
    is_torch = isinstance(pose, torch.Tensor)
    lib = torch if is_torch else np
    vis = visibility > 0.5
    face_vis = vis[..., COCO_FACE]
    face_w = face_vis.float() if is_torch else face_vis.astype(np.float32)
    count = face_w.sum(-1, keepdims=True) if not is_torch else face_w.sum(-1, keepdim=True)
    denom = count.clamp(min=1) if is_torch else np.maximum(count, 1)
    face_mean = (pose[..., COCO_FACE, :] * face_w[..., None]).sum(-2) / denom
    head_vis = face_vis.any(-1)
    if head == "nose":
        nose_ok = vis[..., 0:1]
        head_xy = lib.where(nose_ok, pose[..., 0, :], face_mean)
    else:
        head_xy = face_mean

    body = [c for c in PENN_FROM_COCO[1:]]
    pose13 = lib.cat([head_xy[..., None, :], pose[..., body, :]], -2) if is_torch else \
        np.concatenate([head_xy[..., None, :], pose[..., body, :]], -2)
    vis13 = lib.cat([head_vis[..., None], vis[..., body]], -1) if is_torch else \
        np.concatenate([head_vis[..., None], vis[..., body]], -1)
    vis13 = vis13.float() if is_torch else vis13.astype(np.float32)

    score13 = None
    if score is not None:
        face_score = (score[..., COCO_FACE] * face_w).sum(-1) / denom[..., 0]
        if head == "nose":
            face_score = lib.where(vis[..., 0], score[..., 0], face_score)
        score13 = lib.cat([face_score[..., None], score[..., body]], -1) if is_torch else \
            np.concatenate([face_score[..., None], score[..., body]], -1)
    pose13 = pose13 * (vis13[..., None])
    return pose13, vis13, score13


def flip_coco(pose, visibility, width):
    """Horizontal flip in pixel space with left/right swap (COCO order)."""
    flipped = pose[..., COCO_FLIP, :].copy()
    vis = visibility[..., COCO_FLIP].copy()
    flipped[..., 0] = np.where(vis > 0.5, width - 1 - flipped[..., 0], 0)
    return flipped, vis
