# Group B / C model: first-frame state stream + joint-displacement motion stream,
# optionally fused with a cached (frozen) RGB feature.
#
#   state  : the first observed frame only, normalized by itself
#            -> spatial graph conv (no time) -> pooled feature
#   motion : all 16 sampled frames normalized with ONE clip-level transform
#            (computed from the sampled frames, all inside the observed prefix),
#            then velocity between consecutive sampled frames:
#            (x[t+1] - x[t]) / (real frame gap); a pair whose two indices are the
#            same frame (duplicates of short prefixes) is invalid, not "no motion".
#            -> ST-GCN on [B, 3, 15, 13] with channels (vx, vy, pair_valid)
#   fusion : L2-normalize each stream (and RGB if given), concatenate,
#            FC(256) -> ReLU -> FC(num_classes). Same head as the midterm fusion.
#   aux    : a classifier on the motion feature alone. Group B trains with
#            lambda_motion = 0 (the head exists but gets no gradient), group C
#            with lambda_motion > 0. Architecture is identical in B and C.

import torch
from torch import nn
from torch.nn import functional as F

from .pose_model import STGCN, GraphConv, penn_spatial_adjacency
from .pose_transform import DEFAULT_FALLBACK_K, NUM_JOINTS, normalize_pose

STREAMS = ("state", "motion")


def state_input(pose, visibility, fallback_k=DEFAULT_FALLBACK_K, norm_mode="torso"):
    """First sampled frame only (frame 0 of the video), normalized by itself -> [B, 3, 1, 13]."""
    return normalize_pose(pose[:, :1], visibility[:, :1], norm_mode, fallback_k)


def motion_input(pose, visibility, frame_indices, fallback_k=DEFAULT_FALLBACK_K,
                 norm_mode="torso", duplicates="mask"):
    """Velocity between consecutive sampled frames -> [B, 3, T-1, 13]."""
    x = normalize_pose(pose, visibility, norm_mode, fallback_k)     # [B, 3, T, V]
    coords, vis = x[:, :2], x[:, 2] > 0.5
    gap = (frame_indices[:, 1:] - frame_indices[:, :-1]).to(coords.dtype)   # [B, T-1]
    pair = vis[:, 1:] & vis[:, :-1]
    delta = coords[:, :, 1:] - coords[:, :, :-1]
    if duplicates == "mask":
        pair = pair & (gap > 0)[..., None]
        delta = delta / gap.clamp(min=1)[:, None, :, None]
    elif duplicates != "keep":
        raise ValueError("duplicates must be 'mask' or 'keep'")
    delta = delta * pair[:, None].to(delta.dtype)
    return torch.cat([delta, pair[:, None].to(delta.dtype)], dim=1)


# ---------------------------------------------------------------- body frame
# frame = "body": every frame is rotated about its hip centre so that the torso
# (hip -> shoulder) points up, and scaled by the clip's median torso length.
# The body's rotation in the image is kept as one explicit signal (angle phi,
# unwrapped over time). Giant circles turn the whole body 360 degrees, so in
# image coordinates the class-relevant cues (which way the athlete faces, twists)
# are mixed with the rotation; in the body frame they are stable.
HIP_IDX, SHOULDER_IDX = [7, 8], [1, 2]


def _masked_mean(p, m, joints):
    w = m[..., joints].to(p.dtype)
    return (p[..., joints, :] * w[..., None]).sum(-2) / w.sum(-1, keepdim=True).clamp(min=1), \
        m[..., joints].any(-1)


def _unwrap(phi):
    d = torch.diff(phi, dim=1)
    d = torch.remainder(d + torch.pi, 2 * torch.pi) - torch.pi
    return torch.cat([phi[:, :1], phi[:, :1] + torch.cumsum(d, dim=1)], dim=1)


def body_frame(pose, visibility, fallback_k=DEFAULT_FALLBACK_K):
    """pose [B, T, 13, 2] pixels -> q [B, T, 13, 2] body-frame coords, vis [B, T, 13] bool,
    phi [B, T] unwrapped torso angle, ok [B, T] frames with both hips and shoulders."""
    m = visibility > 0.5
    hip, has_hip = _masked_mean(pose, m, HIP_IDX)
    sho, has_sho = _masked_mean(pose, m, SHOULDER_IDX)
    ok = has_hip & has_sho
    axis = sho - hip
    phi = torch.atan2(axis[..., 1], axis[..., 0])
    # frames without a torso borrow the nearest earlier valid angle (else the first valid one)
    phi = torch.where(ok, phi, torch.zeros_like(phi))
    for t in range(1, phi.shape[1]):
        phi[:, t] = torch.where(ok[:, t], phi[:, t], phi[:, t - 1])
    torso = axis.norm(dim=-1)
    tor = torch.where(ok, torso, torch.full_like(torso, float("nan")))
    scale = torch.nanmedian(tor, dim=1).values
    box_centre, box_diag = None, None
    if (~torch.isfinite(scale)).any() or (scale <= 1e-3).any():
        from .pose_transform import _visible_box
        _, box_diag = _visible_box(pose, m)
        scale = torch.where(torch.isfinite(scale) & (scale > 1e-3), scale, box_diag * float(fallback_k))
    scale = torch.where(scale > 1e-3, scale, torch.ones_like(scale))
    centre = torch.where(has_hip[..., None], hip, _masked_mean(pose, m, list(range(13)))[0])
    alpha = -torch.pi / 2 - phi                    # rotate the torso onto (0, -1): "up" in image coords
    c, s_ = torch.cos(alpha), torch.sin(alpha)
    d = pose - centre[:, :, None]
    q = torch.stack([c[..., None] * d[..., 0] - s_[..., None] * d[..., 1],
                     s_[..., None] * d[..., 0] + c[..., None] * d[..., 1]], -1) / scale[:, None, None, None]
    q = q * m[..., None]
    return q, m, _unwrap(phi), ok, alpha, scale


def facing_body(face, alpha, scale):
    """face [B, T, 3] = (nose - ear midpoint in pixels, valid) -> [B, T, 2] rotated into the body
    frame and divided by the torso scale; 0 where invalid. Sign of x = which way the athlete faces."""
    c, s_ = torch.cos(alpha), torch.sin(alpha)
    fx = c * face[..., 0] - s_ * face[..., 1]
    fy = s_ * face[..., 0] + c * face[..., 1]
    return torch.stack([fx, fy], -1) / scale[:, None, None] * face[..., 2:3]


def state_input_body(pose, visibility, fallback_k=DEFAULT_FALLBACK_K, face=None):
    """First frame in the body frame + its torso angle [+ facing] ->
    [B, 5 (+2), 1, 13] (x, y, v, cos phi0, sin phi0 [, face_x, face_y])."""
    q, m, phi, _, alpha, scale = body_frame(pose[:, :1], visibility[:, :1], fallback_k)
    v = m.to(q.dtype)
    ang = torch.stack([torch.cos(phi), torch.sin(phi)], 1)[..., None].expand(-1, -1, 1, q.shape[2])
    parts = [q.permute(0, 3, 1, 2), v[:, None], ang]
    if face is not None:
        f = facing_body(face[:, :1], alpha, scale)                       # [B, 1, 2]
        parts.append(f.permute(0, 2, 1)[..., None].expand(-1, -1, 1, q.shape[2]))
    return torch.cat(parts, dim=1)


def motion_input_body(pose, visibility, frame_indices, fallback_k=DEFAULT_FALLBACK_K, face=None,
                      rel_rotation=False):
    """Body-frame joint velocity + torso angular velocity [+ facing] ->
    [B, 4 (+2), T-1, 13] (vx, vy, omega, pair_valid [, face_x, face_y])."""
    q, m, phi, ok, alpha, scale = body_frame(pose, visibility, fallback_k)
    gap = (frame_indices[:, 1:] - frame_indices[:, :-1]).to(q.dtype)
    pair = m[:, 1:] & m[:, :-1] & (gap > 0)[..., None]
    g = gap.clamp(min=1)
    vel = (q[:, 1:] - q[:, :-1]) / g[..., None, None] * pair[..., None]
    pair_ok = ok[:, 1:] & ok[:, :-1] & (gap > 0)
    omega = (phi[:, 1:] - phi[:, :-1]) / g * pair_ok
    om = omega[..., None].expand(-1, -1, q.shape[2]) * pair
    chans = [vel[..., 0], vel[..., 1], om, pair.to(q.dtype)]
    if face is not None:
        f = facing_body(face, alpha, scale)                               # [B, T, 2]
        both = face[:, 1:, 2] * face[:, :-1, 2] * (gap > 0)
        fm = (f[:, 1:] + f[:, :-1]) / 2 * both[..., None]               # pair average
        chans += [fm[..., 0, None].expand(-1, -1, q.shape[2]), fm[..., 1, None].expand(-1, -1, q.shape[2])]
        if rel_rotation:
            # rotation relative to where the athlete faces: sign(facing_x) * omega. Forward and
            # backward circles have opposite signs whichever side the camera sees.
            rel = torch.sign(fm[..., 0]) * omega * pair_ok
            chans.append(rel[..., None].expand(-1, -1, q.shape[2]))
    return torch.stack(chans, 1)


class StateEncoder(nn.Module):
    """Spatial graph convolutions on a single frame [B, 3, 1, 13] -> [B, 4c]."""

    def __init__(self, in_channels=3, base_channels=64):
        super().__init__()
        self.register_buffer("adjacency", penn_spatial_adjacency())
        k = self.adjacency.shape[0]
        c = base_channels
        widths = [in_channels, c, 2 * c, 4 * c]
        self.data_bn = nn.BatchNorm1d(in_channels * NUM_JOINTS)
        self.gcns = nn.ModuleList(GraphConv(a, b, k) for a, b in zip(widths[:-1], widths[1:]))
        self.bns = nn.ModuleList(nn.BatchNorm2d(b) for b in widths[1:])
        self.importance = nn.ParameterList(nn.Parameter(torch.ones_like(self.adjacency))
                                           for _ in self.gcns)
        self.feature_dim = 4 * c

    def forward(self, x):
        n, c, t, v = x.shape
        x = x.permute(0, 3, 1, 2).reshape(n, v * c, t)
        x = self.data_bn(x).view(n, v, c, t).permute(0, 2, 3, 1).contiguous()
        for gcn, bn, imp in zip(self.gcns, self.bns, self.importance):
            x = F.relu(bn(gcn(x, self.adjacency * imp)))
        return x.mean(dim=(2, 3))


class TwoStreamModel(nn.Module):
    """streams: subset of ("state", "motion"); rgb_dim: size of the cached RGB feature or 0."""

    def __init__(self, num_classes=6, streams=STREAMS, rgb_dim=0, base_channels=64,
                 hidden_dim=256, fallback_k=DEFAULT_FALLBACK_K, norm_mode="torso",
                 duplicates="mask", temporal_kernel=9, block_dropout=0.1, aux_dropout=0.5,
                 frame="clip", facing=False, rel_rotation=False):
        super().__init__()
        streams = tuple(streams)
        if not streams and not rgb_dim:
            raise ValueError("Need at least one input")
        if any(s not in STREAMS for s in streams):
            raise ValueError(f"streams must be a subset of {STREAMS}")
        self.model_args = {
            "num_classes": num_classes, "streams": list(streams), "rgb_dim": rgb_dim,
            "base_channels": base_channels, "hidden_dim": hidden_dim,
            "fallback_k": float(fallback_k), "norm_mode": norm_mode, "duplicates": duplicates,
            "temporal_kernel": temporal_kernel, "block_dropout": block_dropout,
            "aux_dropout": aux_dropout, "frame": frame, "facing": facing,
            "rel_rotation": rel_rotation,
        }
        if rel_rotation and not facing:
            raise ValueError("rel_rotation needs facing")
        self.rel_rotation = rel_rotation
        if facing and frame != "body":
            raise ValueError("facing channels are implemented for frame='body'")
        self.facing = facing
        if frame not in ("clip", "body"):
            raise ValueError("frame must be 'clip' or 'body'")
        self.frame = frame
        self.streams, self.rgb_dim = streams, rgb_dim
        self.fallback_k, self.norm_mode, self.duplicates = float(fallback_k), norm_mode, duplicates
        self.augment = False      # rotation + scale; never active in eval()

        dims = [rgb_dim] if rgb_dim else []
        if "state" in streams:
            self.state_encoder = StateEncoder((5 if frame == "body" else 3) + 2 * facing,
                                              base_channels)
            dims.append(self.state_encoder.feature_dim)
        if "motion" in streams:
            # Reuse the midterm ST-GCN as the motion encoder (its own fc is unused)
            self.motion_encoder = STGCN((4 if frame == "body" else 3) + 2 * facing + rel_rotation,
                                        num_classes,
                                        base_channels,
                                        temporal_kernel,
                                        dropout=0.0, block_dropout=block_dropout)
            dims.append(self.motion_encoder.feature_dim)
            self.motion_head = nn.Sequential(nn.Dropout(aux_dropout),
                                             nn.Linear(self.motion_encoder.feature_dim, num_classes))
        self.head = nn.Sequential(nn.Linear(sum(dims), hidden_dim), nn.ReLU(),
                                  nn.Linear(hidden_dim, num_classes))

    def _augment(self, pose, visibility):
        # Same random rotation + scale for every frame of a clip, applied in pixel
        # space about the clip's visible centre; it reaches both streams identically.
        # No horizontal flip: the cached RGB feature cannot be flipped with it.
        b = pose.shape[0]
        angle = torch.deg2rad((torch.rand(b, device=pose.device) * 2 - 1) * 15.0)
        scale = torch.empty(b, device=pose.device).uniform_(0.9, 1.1)
        m = (visibility > 0.5).unsqueeze(-1)
        centre = (pose * m).sum(dim=(1, 2)) / m.sum(dim=(1, 2)).clamp(min=1)
        p = pose - centre[:, None, None]
        cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
        x = cos[:, None, None] * p[..., 0] - sin[:, None, None] * p[..., 1]
        y = sin[:, None, None] * p[..., 0] + cos[:, None, None] * p[..., 1]
        return (torch.stack([x, y], -1) + centre[:, None, None]) * m

    def encode(self, pose, visibility, frame_indices, rgb=None, face=None):
        pose = pose.float()
        if self.training and self.augment:
            pose = self._augment(pose, visibility)
        feats = {}
        body = self.frame == "body"
        if self.facing and face is None:
            raise ValueError("This model uses facing channels; pass face")
        face = face.float() if self.facing else None
        if "state" in self.streams:
            x = state_input_body(pose, visibility, self.fallback_k, face) if body else \
                state_input(pose, visibility, self.fallback_k, self.norm_mode)
            feats["state"] = self.state_encoder(x)
        if "motion" in self.streams:
            x = motion_input_body(pose, visibility, frame_indices, self.fallback_k, face,
                                  self.rel_rotation) if body else \
                motion_input(pose, visibility, frame_indices, self.fallback_k, self.norm_mode,
                             self.duplicates)
            feats["motion"] = self.motion_encoder.features(x)
        if self.rgb_dim:
            if rgb is None:
                raise ValueError("This model was built with RGB; pass the cached RGB feature")
            feats["rgb"] = rgb.float()
        return feats

    def forward(self, pose, visibility, frame_indices, rgb=None, face=None):
        feats = self.encode(pose, visibility, frame_indices, rgb, face)
        order = (["rgb"] if self.rgb_dim else []) + [s for s in STREAMS if s in self.streams]
        fused = self.head(torch.cat([F.normalize(feats[k], dim=1) for k in order], dim=1))
        out = {"logits": fused, "features": feats}
        if "motion" in self.streams:
            out["motion_logits"] = self.motion_head(feats["motion"])
        return out

    @classmethod
    def from_checkpoint(cls, path, map_location="cpu"):
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(**checkpoint["model_args"])
        model.load_state_dict(checkpoint["model"])
        return model
