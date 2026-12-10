# numpy replica of PointPaintingFusionNode::preprocess (strict x/y range filter) + fuse_on_single_image
# (lidar->camera transform, horizontal FOV check, rectified pinhole projection with P, inclusive ROI
# test, class bits CAR=1 BICYCLE=2 PEDESTRIAN=4 for paint_class_names [CAR, BICYCLE, PEDESTRIAN]) +
# VoxelGenerator::generateSweepPoints (x,y,z,time_lag=0, one-hot class bits) -> (N,7) float32.
# usage: paint_ref.py cloud.npy cam.json out.npy
import json
import sys

import numpy as np

cloud = np.load(sys.argv[1]).astype(np.float32)
cam = json.load(open(sys.argv[2]))
rng = [-121.6, -76.8, -3.0, 121.6, 76.8, 5.0]
x, y = cloud[:, 0], cloud[:, 1]
keep = (x > np.float32(rng[0])) & (x < np.float32(rng[3])) & (y > np.float32(rng[1])) & (y < np.float32(rng[4]))
p = cloud[keep, :3]
R = np.array(cam["R"])
T = np.array(cam["T"])
pc = (p.astype(np.float64) - T) @ R
W, H = cam["W"], cam["H"]
fx, fy, cx, cy = cam["FX"], cam["FY"], cam["CX"], cam["CY"]
fov_left = (0 - cx) / fx
fov_right = (W - 1 - cx) / fx
inview = (pc[:, 2] > 0) & (pc[:, 0] >= fov_left * pc[:, 2]) & (pc[:, 0] <= fov_right * pc[:, 2])
with np.errstate(divide="ignore", invalid="ignore"):
    u = fx * pc[:, 0] / pc[:, 2] + cx
    v = fy * pc[:, 1] / pc[:, 2] + cy
inimg = inview & (u >= 0) & (u < W) & (v >= 0) & (v < H)
cls = np.zeros(len(p), np.int64)
border = 0
for r in cam["rois"]:
    x0, y0, x1, y1 = r["x_offset"], r["y_offset"], r["x_offset"] + r["width"], r["y_offset"] + r["height"]
    ins = inimg & (u >= x0) & (u <= x1) & (v >= y0) & (v <= y1)
    cls += np.where(ins, 1, 0)  # CAR label -> isVehicle -> CAR bit (1)
    near = inimg & (np.minimum.reduce([np.abs(u - x0), np.abs(u - x1), np.abs(v - y0), np.abs(v - y1)]) < 1e-3)
    border += int(near.sum())
out = np.zeros((len(p), 7), np.float32)
out[:, :3] = p
cv = cls.copy()
for b in range(3):
    out[:, 4 + b] = cv % 2
    cv //= 2
np.save(sys.argv[3], out)
print(f"points={len(p)} in_image={int(inimg.sum())} painted_car={int((cls > 0).sum())} "
      f"double_painted={int((cls > 1).sum())} within_1e-3px_of_roi_border={border}")
