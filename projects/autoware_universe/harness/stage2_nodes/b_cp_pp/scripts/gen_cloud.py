# Deterministic synthetic lidar scan: a 64-beam sensor at (0,0,1.8) in base_link ray-cast against a
# ground plane (z=0) and a few boxes. Output: cloud.npy (N,4) float32 x,y,z,intensity and boxes.json.
# Points are thinned so that no 0.32 m pillar holds more than MAXPP points (keeps the node's random
# point subsampling inactive, so voxelization is deterministic up to point order).
import json
import os
import sys

import numpy as np

out_dir = sys.argv[1]
MAXPP = int(sys.argv[2]) if len(sys.argv) > 2 else 32

# (cx, cy, cz_center, length, width, height, yaw, name)
boxes = [
    (10.0, 3.5, 0.80, 4.5, 1.9, 1.6, 0.0, "car_a"),
    (16.0, -5.0, 0.80, 4.6, 1.9, 1.6, 0.3, "car_b"),
    (-12.0, 2.0, 0.80, 4.5, 1.8, 1.5, 1.5708, "car_c"),
    (6.0, -12.0, 0.80, 4.4, 1.9, 1.6, -0.6, "car_d"),
    (-8.0, -6.0, 1.50, 10.0, 2.5, 3.0, 0.0, "truck_e"),
    (7.0, 9.0, 0.85, 0.6, 0.6, 1.7, 0.0, "ped_f"),
]
sensor = np.array([0.0, 0.0, float(os.environ.get("SENSOR_Z", "1.8"))])
vang = np.deg2rad(np.linspace(-25.0, 3.0, int(os.environ.get("BEAMS", "64"))))
hang = np.deg2rad(np.arange(0.0, 360.0, float(os.environ.get("HRES", "0.2"))))
V, H = np.meshgrid(vang, hang, indexing="ij")
dirs = np.stack([np.cos(V) * np.cos(H), np.cos(V) * np.sin(H), np.sin(V)], -1).reshape(-1, 3)
R = dirs.shape[0]
t_best = np.full(R, np.inf)
# ground
dz = dirs[:, 2]
tg = np.where(dz < -1e-6, -sensor[2] / np.where(dz < -1e-6, dz, -1), np.inf)
t_best = np.minimum(t_best, tg)
for cx, cy, cz, L, W, Hh, yaw, _ in boxes:
    c, s = np.cos(-yaw), np.sin(-yaw)
    o = sensor - np.array([cx, cy, cz])
    ol = np.array([c * o[0] - s * o[1], s * o[0] + c * o[1], o[2]])
    dl = np.stack([c * dirs[:, 0] - s * dirs[:, 1], s * dirs[:, 0] + c * dirs[:, 1], dirs[:, 2]], -1)
    half = np.array([L / 2, W / 2, Hh / 2])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-half - ol) / dl
        t2 = (half - ol) / dl
    tmin = np.nanmax(np.minimum(t1, t2), axis=1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=1)
    hit = (tmax >= tmin) & (tmin > 0)
    t_best = np.where(hit & (tmin < t_best), tmin, t_best)
valid = np.isfinite(t_best) & (t_best < 100.0)
pts = sensor + dirs[valid] * t_best[valid, None]
pts = pts.astype(np.float32)
# thin per pillar (same pillar indexing as the node: range -76.8, size 0.32)
ix = np.floor((pts[:, 0] + 76.8) / 0.32).astype(np.int64)
iy = np.floor((pts[:, 1] + 76.8) / 0.32).astype(np.int64)
key = ix * 100000 + iy
perm = np.random.default_rng(0).permutation(len(key))
order = perm[np.argsort(key[perm], kind="stable")]  # random (seeded) subset per pillar
ks = key[order]
start = np.r_[0, np.flatnonzero(np.diff(ks)) + 1]
rank = np.arange(len(ks)) - np.repeat(start, np.diff(np.r_[start, len(ks)]))
keep = np.zeros(len(pts), bool)
keep[order[rank < MAXPP]] = True
pts = pts[keep]
inten = np.full((len(pts), 1), 50.0, np.float32)
cloud = np.concatenate([pts, inten], 1)
np.save(f"{out_dir}/cloud.npy", cloud)
json.dump(
    [dict(zip(["x", "y", "z", "l", "w", "h", "yaw", "name"], b)) for b in boxes],
    open(f"{out_dir}/boxes.json", "w"),
    indent=1,
)
print("points", len(cloud), "dropped by thinning", int((~keep).sum()))
