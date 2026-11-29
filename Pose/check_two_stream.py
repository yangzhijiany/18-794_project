# Correctness checks for the task B/C pipeline; run them before training.
#   python -m Pose.check_two_stream
import sys

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from .gym_pose import COCO_FLIP, coco17_to_penn13, flip_coco
from .pose_transform import FLIP_INDEX
from .train_two_stream import RATIOS, load_split, build_model, metrics, predict
from .two_stream import TwoStreamModel, motion_input, state_input

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


def main():
    torch.manual_seed(0)
    va = load_split("val", "nose")
    tr = load_split("train", "nose")
    k = tr["fallback_k"]

    # 1 mapping: README convention and flip identity map(flip_coco(x)) == flip_penn(map(x))
    rng = np.random.default_rng(0)
    pose = rng.uniform(0, 1280, (50, 17, 2)).astype(np.float32)
    vis = (rng.uniform(size=(50, 17)) > 0.1).astype(np.float32)
    p13, v13, _ = coco17_to_penn13(pose, vis)
    expect = {1: 6, 2: 5, 3: 8, 4: 7, 5: 10, 6: 9, 7: 12, 8: 11, 9: 14, 10: 13, 11: 16, 12: 15}
    conv = all(np.allclose(p13[:, j] * v13[:, j, None], pose[:, c] * vis[:, c, None])
               for j, c in expect.items())
    fp, fv = flip_coco(pose, vis, 1280)
    a, av, _ = coco17_to_penn13(fp, fv)
    b = p13[:, FLIP_INDEX].copy()
    bv = v13[:, FLIP_INDEX]
    b[..., 0] = np.where(bv > 0.5, 1279 - b[..., 0], 0)
    check("1 mapping (README order, right first) and flip identity",
         conv and np.allclose(a, b, atol=1e-3) and np.array_equal(av, bv))

    # Model used by the input checks
    args = {"arch": "b", "norm": "torso", "duplicates": "mask", "width": 16}
    model = build_model(args, k, 0).eval()

    # 2 prefix causality: every sampled index lies inside the prefix, and random values after
    # the prefix change nothing
    check("2a every sampled index lies inside the observed prefix (all splits, all ratios)",
         all(((load_split(s, "nose")["idx"] < load_split(s, "nose")["prefix"][..., None]).all().item())
             for s in ("train", "val", "test")))
    # Rebuild one prefix from the raw loader with frames after the prefix randomized
    from data_process.gym_data import Gym99Dataset
    from .train_two_stream import DATA_ROOT, SPLITS
    ds = Gym99Dataset(DATA_ROOT, SPLITS / "val.txt", SPLITS / "classes.csv", option="pose")
    same = True
    for vi in range(30):
        for rk in range(len(RATIOS) - 1):
            item = ds[vi * len(RATIOS) + rk]
            s = ds.samples[vi]
            saved = s["pose"].copy()
            s["pose"][item["prefix_length"]:] = rng.uniform(0, 1000, s["pose"][item["prefix_length"]:].shape)
            item2 = ds[vi * len(RATIOS) + rk]
            s["pose"] = saved
            p1, vv1, _ = coco17_to_penn13(item["pose"], item["joint_visibility"])
            p2, vv2, _ = coco17_to_penn13(item2["pose"], item2["joint_visibility"])
            o1 = model(p1[None], vv1[None], item["frame_indices"][None])["logits"]
            o2 = model(p2[None], vv2[None], item2["frame_indices"][None])["logits"]
            same &= torch.equal(o1, o2)
    check("2b randomizing frames after the prefix leaves logits unchanged", same)

    # 3 state purity: changing sampled frames 1..15 leaves the state input and feature unchanged
    p = va["pose"][:64, 3].clone()
    vis_ = va["vis"][:64, 3]
    idx = va["idx"][:64, 3]
    q = p.clone()
    q[:, 1:] = q[:, 1:] + torch.randn_like(q[:, 1:]) * 50 * vis_[:, 1:, :, None]
    s1 = model.state_encoder(state_input(p, vis_, k))
    s2 = model.state_encoder(state_input(q, vis_, k))
    check("3 state stream depends on the first frame only", torch.equal(s1, s2))

    # 4 static clip: first frame repeated -> motion input all zero and all pairs invalid?
    # (frame indices are distinct here, so pairs are valid but velocity is exactly 0)
    st = p[:, :1].repeat(1, 16, 1, 1)
    sv = vis_[:, :1].repeat(1, 16, 1)
    mi = motion_input(st, sv, idx, k)
    check("4 static clip gives zero velocity", torch.count_nonzero(mi[:, :2]).item() == 0)
    dup = torch.zeros_like(idx)          # all 16 indices the same frame
    mi2 = motion_input(p, vis_, dup, k)
    check("4b duplicate-only indices give no valid motion pair", torch.count_nonzero(mi2).item() == 0)

    # 5 overfit 64 training videos at one ratio
    m = build_model({**args, "width": 32}, k, 0)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    v = torch.arange(64)
    rk = torch.full((64,), 4)
    y = tr["label"][v]
    for step in range(150):
        m.train()
        out = m(tr["pose"][v, rk], tr["vis"][v, rk], tr["idx"][v, rk])
        loss = cross_entropy(out["logits"], y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    acc = (m(tr["pose"][v, rk], tr["vis"][v, rk], tr["idx"][v, rk])["logits"].argmax(1) == y).float().mean().item()
    check("5 overfits 64 training videos", acc >= 0.95, f"train acc {acc:.3f}")

    # 6 gradients: lambda = 0 -> both encoders get gradient, motion head none;
    # aux loss alone -> motion encoder gets gradient, state encoder none
    m = build_model({**args, "width": 16}, k, 0).train()
    out = m(tr["pose"][v, rk], tr["vis"][v, rk], tr["idx"][v, rk])
    cross_entropy(out["logits"], y).backward()
    g = lambda mod: sum(p.grad.abs().sum().item() for p in mod.parameters() if p.grad is not None)
    ok0 = g(m.state_encoder) > 0 and g(m.motion_encoder) > 0 and g(m.motion_head) == 0
    m.zero_grad(set_to_none=True)
    out = m(tr["pose"][v, rk], tr["vis"][v, rk], tr["idx"][v, rk])
    cross_entropy(out["motion_logits"], y).backward()
    ok1 = g(m.motion_encoder) > 0 and g(m.motion_head) > 0 and g(m.state_encoder) == 0
    check("6 gradients: fused loss reaches both encoders, aux loss reaches only the motion path",
         ok0 and ok1)

    # 7 RGB pathway: an informative stub RGB feature must be learnable through the fused head
    d = 32
    centers = torch.randn(6, d) * 3
    rgb_tr = centers[tr["label"]][:, None].repeat(1, len(RATIOS), 1) + torch.randn(len(tr["ids"]), len(RATIOS), d)
    m = TwoStreamModel(num_classes=6, rgb_dim=d, base_channels=16, fallback_k=k)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    v = torch.arange(256)
    for step in range(100):
        m.train()
        out = m(tr["pose"][v, rk[:1].repeat(256)], tr["vis"][v, rk[:1].repeat(256)],
                tr["idx"][v, rk[:1].repeat(256)], rgb_tr[v, 4])
        loss = cross_entropy(out["logits"], tr["label"][v])
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    acc = (m(tr["pose"][v, 4], tr["vis"][v, 4], tr["idx"][v, 4], rgb_tr[v, 4])["logits"].argmax(1)
           == tr["label"][v]).float().mean().item()
    check("7 informative stub RGB is used by the fused head", acc >= 0.95, f"acc {acc:.3f}")

    failed = [n for n, ok in results if not ok]
    print("ALL CHECKS PASSED" if not failed else f"FAILED: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
