"""Deterministic synthetic clouds for lidar_transfusion (PointXYZIRCAEDT layout, 32 bytes/point).

Ground plane (one jittered point per 0.24 m pillar) over a frame-dependent extent plus
car-sized boxes sampled on their sides and roof. Every pillar is capped at 20 points
(the network's points_per_voxel), so the node's random in-pillar selection keeps every
point and the voxelization is deterministic up to order. Points near the origin are
removed so the pillar holding the node's zero-filled padding points has no real point.

usage: tf_gen_cloud.py <outdir> [n_total] [ground points per pillar: 1 or 2 (writes pad2_frame_<k>.npy)]
(n_total: also write pad_frame_<k>.npy padded with out-of-range points to n_total points)
writes frame_<k>.npy (structured array) and cars.json (ground-truth boxes).
"""
import json
import sys

import numpy as np

PT = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "u1"), ("return_type", "u1"),
    ("channel", "<u2"), ("azimuth", "<f4"), ("elevation", "<f4"), ("distance", "<f4"),
    ("time_stamp", "<u4")])
assert PT.itemsize == 32

VS = np.float32(0.24)
XMIN = np.float32(-92.16)
CARS = [  # x, y, yaw, length, width, height
    (10.0, 0.0, 0.0, 4.6, 1.9, 1.6),
    (18.0, 6.0, 0.3, 4.4, 1.8, 1.5),
    (-12.0, -6.0, 1.2, 4.8, 2.0, 1.7),
    (6.0, -8.0, -0.5, 4.5, 1.9, 1.5),
    (-8.0, 7.0, 3.0, 4.6, 1.9, 1.6),
]
GROUND_PER_PILLAR = 1
EXTENTS = {0: (24.0, 12.0), 1: (30.0, 15.0), 2: (36.0, 18.0)}  # half extents x, y


def car_points(rng, x, y, yaw, L, W, H):
    pts = []
    hs = np.arange(0.25, H + 1e-6, 0.15)
    for side in range(4):
        if side < 2:
            u = np.arange(-L / 2, L / 2 + 1e-6, 0.10)
            v = np.full_like(u, W / 2 if side == 0 else -W / 2)
            lx, ly = u, v
        else:
            u = np.arange(-W / 2, W / 2 + 1e-6, 0.10)
            v = np.full_like(u, L / 2 if side == 2 else -L / 2)
            lx, ly = v, u
        for h in hs:
            pts.append(np.stack([lx, ly, np.full_like(lx, h)], 1))
    gx, gy = np.meshgrid(np.arange(-L / 2, L / 2, 0.2), np.arange(-W / 2, W / 2, 0.2))
    pts.append(np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, H)], 1))
    p = np.concatenate(pts)
    p[:, :2] += rng.uniform(-0.01, 0.01, (len(p), 2))
    c, s = np.cos(yaw), np.sin(yaw)
    wx = c * p[:, 0] - s * p[:, 1] + x
    wy = s * p[:, 0] + c * p[:, 1] + y
    return np.stack([wx, wy, p[:, 2]], 1)


def pillar_ids(xyz):
    x = xyz[:, 0].astype(np.float32)
    y = xyz[:, 1].astype(np.float32)
    ix = np.floor((x - XMIN) / VS).astype(np.int64)
    iy = np.floor((y - XMIN) / VS).astype(np.int64)
    return iy * 768 + ix


def make_frame(k):
    rng = np.random.default_rng(1000 + k)
    hx, hy = EXTENTS[k]
    # one ground point per pillar, jittered inside the cell away from its edges
    ix0 = int(np.floor((-hx - XMIN) / VS))
    ix1 = int(np.floor((hx - XMIN) / VS))
    iy0 = int(np.floor((-hy - XMIN) / VS))
    iy1 = int(np.floor((hy - XMIN) / VS))
    gx, gy = np.meshgrid(np.arange(ix0, ix1), np.arange(iy0, iy1))
    gx = gx.ravel().astype(np.float64)
    gy = gy.ravel().astype(np.float64)
    px = -92.16 + (gx + rng.uniform(0.15, 0.85, gx.size)) * 0.24
    py = -92.16 + (gy + rng.uniform(0.15, 0.85, gy.size)) * 0.24
    pz = rng.normal(0.0, 0.02, gx.size)
    ground = np.stack([px, py, pz], 1)
    if GROUND_PER_PILLAR == 2:  # second point in every ground pillar
        px2 = -92.16 + (gx + rng.uniform(0.15, 0.85, gx.size)) * 0.24
        py2 = -92.16 + (gy + rng.uniform(0.15, 0.85, gy.size)) * 0.24
        ground = np.concatenate([ground, np.stack([px2, py2, rng.normal(0.0, 0.02, gx.size)], 1)])
    gi = np.full(len(ground), 8, np.uint8)
    cars = [car_points(rng, *c) for c in CARS]
    carp = np.concatenate(cars)
    ci = np.full(len(carp), 60, np.uint8)
    xyz = np.concatenate([carp, ground])
    inten = np.concatenate([ci, gi])
    # drop the ego area (keeps the origin pillar for the padding points only)
    keep = ~((np.abs(xyz[:, 0]) < 3.0) & (np.abs(xyz[:, 1]) < 3.0))
    xyz, inten = xyz[keep], inten[keep]
    # keep away from pillar edges in float32 (|frac - 0.5| < 0.45)
    fx = ((xyz[:, 0].astype(np.float32) - XMIN) / VS) % 1
    fy = ((xyz[:, 1].astype(np.float32) - XMIN) / VS) % 1
    keep = (np.abs(fx - 0.5) < 0.45) & (np.abs(fy - 0.5) < 0.45)
    xyz, inten = xyz[keep], inten[keep]
    # cap each pillar at 20 points (first 20 in array order: car points come first)
    pid = pillar_ids(xyz)
    order = np.argsort(pid, kind="stable")
    sp = pid[order]
    start = np.r_[0, np.flatnonzero(np.diff(sp)) + 1]
    rank = np.arange(len(sp)) - np.repeat(start, np.diff(np.r_[start, len(sp)]))
    sel = np.sort(order[rank < 20])
    xyz, inten = xyz[sel], inten[sel]
    if GROUND_PER_PILLAR == 2:  # no single-point pillars: dropping one point never removes a pillar
        pid = pillar_ids(xyz)
        u, inv, c = np.unique(pid, return_inverse=True, return_counts=True)
        keep = c[inv] >= 2
        xyz, inten = xyz[keep], inten[keep]
    out = np.zeros(len(xyz), PT)
    out["x"], out["y"], out["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    out["intensity"] = inten
    out["distance"] = np.linalg.norm(xyz, axis=1)
    return out


def pad(f, n_total):
    """Append points outside point_cloud_range (x = 150 m) up to n_total points."""
    extra = np.zeros(n_total - len(f), PT)
    extra["x"] = 150.0
    extra["distance"] = 150.0
    return np.concatenate([f, extra])


def main():
    outdir = sys.argv[1]
    global GROUND_PER_PILLAR
    n_total = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    GROUND_PER_PILLAR = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    tag = "pad2" if GROUND_PER_PILLAR == 2 else "pad"
    for k in EXTENTS:
        f = make_frame(k)
        if n_total:
            np.save(f"{outdir}/{tag}_frame_{k}.npy", pad(f, n_total))
        np.save(f"{outdir}/frame_{k}.npy", f)
        npil = len(np.unique(pillar_ids(np.stack([f["x"], f["y"], f["z"]], 1))))
        print(f"frame {k}: {len(f)} points, {npil} real pillars (+1 padding pillar)")
    json.dump([dict(x=c[0], y=c[1], yaw=c[2], length=c[3], width=c[4], height=c[5]) for c in CARS],
              open(f"{outdir}/cars.json", "w"), indent=1)


if __name__ == "__main__":
    main()
