# CPU reference for autoware_lidar_centerpoint / pointpainting: numpy replica of upstream's
# voxelization + feature generation (preprocess_kernel.cu), CPU ONNX Runtime on the encoder and
# backbone/head, scatter, upstream postprocess (generateBoxes3D_kernel, circle NMS), ros_utils yaw
# conversion and perception_utils IouBevNms. Compares with GPU node output json.
# usage: ref_cp.py <cfg.json> <points.npy (N,F) already in point_feature layout> <encoder.onnx>
#                  <head.onnx> <gpu.json> <ref_out.json>
import json
import math
import sys

import numpy as np
import onnxruntime as ort

cfg = json.load(open(sys.argv[1]))
pts = np.load(sys.argv[2]).astype(np.float32)  # (N, point_feature_size)
enc_path, head_path, gpu_json, ref_out = sys.argv[3:7]

rmin = np.array(cfg["range"][:3], np.float32)
rmax = np.array(cfg["range"][3:], np.float32)
vs = np.array(cfg["voxel"], np.float32)
gx = int((rmax[0] - rmin[0]) / vs[0])
gy = int((rmax[1] - rmin[1]) / vs[1])
F = pts.shape[1]
E = cfg["encoder_in"]
MAXP = 32

x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
m = (x >= rmin[0]) & (x < rmax[0]) & (y >= rmin[1]) & (y < rmax[1]) & (z >= rmin[2]) & (z < rmax[2])
p = pts[m]
ix = np.clip(np.floor((p[:, 0] - rmin[0]) / vs[0]).astype(np.int64), 0, gx - 1)
iy = np.clip(np.floor((p[:, 1] - rmin[1]) / vs[1]).astype(np.int64), 0, gy - 1)
key = ix * gy + iy
order = np.argsort(key, kind="stable")
p, ix, iy, key = p[order], ix[order], iy[order], key[order]
uk, start, cnt = np.unique(key, return_index=True, return_counts=True)
assert cnt.max() <= MAXP, f"pillar with {cnt.max()} points: GPU would subsample randomly"
P = len(uk)
feat = np.zeros((P, MAXP, E), np.float32)
pid = np.repeat(np.arange(P), cnt)
slot = np.arange(len(p)) - np.repeat(start, cnt)
sums = np.zeros((P, 3), np.float32)
np.add.at(sums, pid, p[:, :3])
mean = sums / cnt[:, None].astype(np.float32)
pix = ix[start]
piy = iy[start]
xoff = vs[0] / 2 + pix * vs[0] + rmin[0]
yoff = vs[1] / 2 + piy * vs[1] + rmin[1]
zoff = vs[2] / 2 + 0 * vs[2] + rmin[2]
if E == 9 or E == 10:
    # x y z t | mean xyz | center x y (z)
    feat[pid, slot, 0:4] = p[:, 0:4]
    feat[pid, slot, 4:7] = p[:, :3] - mean[pid]
    feat[pid, slot, 7] = p[:, 0] - xoff[pid]
    feat[pid, slot, 8] = p[:, 1] - yoff[pid]
    if E == 10:
        feat[pid, slot, 9] = p[:, 2] - zoff
elif E == 12:
    # pointpainting: x y z t c1 c2 c3 | mean xyz | center x y  (point_feature_size 7)
    feat[pid, slot, 0:F] = p[:, 0:F]
    feat[pid, slot, F:F + 3] = p[:, :3] - mean[pid]
    feat[pid, slot, F + 3] = p[:, 0] - xoff[pid]
    feat[pid, slot, F + 4] = p[:, 1] - yoff[pid]
else:
    raise SystemExit(f"unsupported encoder_in {E}")

so = ort.SessionOptions()
so.intra_op_num_threads = 8
enc = ort.InferenceSession(enc_path, so, providers=["CPUExecutionProvider"])
pf = enc.run(None, {enc.get_inputs()[0].name: feat})[0].reshape(P, 32)
spatial = np.zeros((1, 32, gy, gx), np.float32)
spatial[0, :, piy, pix] = pf
head = ort.InferenceSession(head_path, so, providers=["CPUExecutionProvider"])
outs = dict(zip([o.name for o in head.get_outputs()], head.run(None, {"spatial_features": spatial})))
hm, reg, hgt, dim, rot = outs["heatmap"][0], outs["reg"][0], outs["height"][0], outs["dim"][0], outs["rot"][0]

score = 1 / (1 + np.exp(-hm))
label = score.argmax(0)
ms = score.max(0)
_top = np.argsort(ms.ravel())[::-1][:8]
print("top heatmap scores:", [(round(float(ms.ravel()[t]), 3), int(label.ravel()[t]), round(float(t % gx * vs[0] + rmin[0]), 1), round(float(t // gx * vs[1] + rmin[1]), 1)) for t in _top])
YI, XI = np.meshgrid(np.arange(gy), np.arange(gx), indexing="ij")
bx = vs[0] * (XI + reg[0]) + rmin[0]
by = vs[1] * (YI + reg[1]) + rmin[1]
rd = np.sqrt(bx * bx + by * by)
bins = np.array(cfg["dist_bins"], np.float32)
bidx = np.searchsorted(bins, rd, side="right")
thr = np.array(cfg["score_thr"], np.float32)  # [bin][class]
valid = bidx < len(bins)
cth = np.where(valid, thr[np.minimum(bidx, len(bins) - 1), label], 2.0)
yn = np.sqrt(rot[0] ** 2 + rot[1] ** 2)
ynt = np.array(cfg["yaw_norm"], np.float32)[label]
keep = valid & (ms >= cth) & (yn >= ynt)
idx = np.flatnonzero(keep.ravel())
boxes = []
for i in idx:
    yi, xi = divmod(i, gx)
    boxes.append(dict(label=int(label[yi, xi]), score=float(ms[yi, xi]), x=float(bx[yi, xi]),
                      y=float(by[yi, xi]), z=float(hgt[0, yi, xi]), l=float(np.exp(dim[1, yi, xi])),
                      w=float(np.exp(dim[0, yi, xi])), h=float(np.exp(dim[2, yi, xi])),
                      yaw_mm=float(math.atan2(rot[0, yi, xi], rot[1, yi, xi]))))
boxes.sort(key=lambda b: -b["score"])
# circle NMS
thr2 = cfg["circle_nms"] ** 2
kept = []
removed = [False] * len(boxes)
for i, b in enumerate(boxes):
    if removed[i]:
        continue
    kept.append(b)
    for j in range(i + 1, len(boxes)):
        if (b["x"] - boxes[j]["x"]) ** 2 + (b["y"] - boxes[j]["y"]) ** 2 < thr2:
            removed[j] = True
LABELS = {"CAR": 1, "TRUCK": 2, "BUS": 3, "TRAILER": 4, "MOTORBIKE": 5, "BICYCLE": 6, "PEDESTRIAN": 7}
objs = []
for b in kept:
    objs.append(dict(label=LABELS[cfg["classes"][b["label"]]], score=b["score"], x=b["x"], y=b["y"],
                     z=b["z"], l=b["l"], w=b["w"], h=b["h"], yaw=-b["yaw_mm"] - math.pi / 2))


def poly(o):
    c, s = math.cos(o["yaw"]), math.sin(o["yaw"])
    hl, hw = o["l"] / 2, o["w"] / 2
    return [(o["x"] + c * a - s * b_, o["y"] + s * a + c * b_)
            for a, b_ in [(hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw)]]


def area(pg):
    return 0.5 * abs(sum(pg[i][0] * pg[i - 1][1] - pg[i - 1][0] * pg[i][1] for i in range(len(pg))))


def clip(subj, clipp):
    def inside(pt, a, b):
        return (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0]) >= 0

    def inter(p1, p2, a, b):
        dc = (a[0] - b[0], a[1] - b[1])
        dp = (p1[0] - p2[0], p1[1] - p2[1])
        n1 = a[0] * b[1] - a[1] * b[0]
        n2 = p1[0] * p2[1] - p1[1] * p2[0]
        d = dc[0] * dp[1] - dc[1] * dp[0]
        return ((n1 * dp[0] - n2 * dc[0]) / d, (n1 * dp[1] - n2 * dc[1]) / d)

    out = subj
    for i in range(len(clipp)):
        a, b = clipp[i - 1], clipp[i]
        inp, out = out, []
        if not inp:
            break
        s = inp[-1]
        for e in inp:
            if inside(e, a, b):
                if not inside(s, a, b):
                    out.append(inter(s, e, a, b))
                out.append(e)
            elif inside(s, a, b):
                out.append(inter(s, e, a, b))
            s = e
    return out


def ccw(pg):
    s = sum(pg[i][0] * pg[i - 1][1] - pg[i - 1][0] * pg[i][1] for i in range(len(pg)))
    return pg if s < 0 else pg[::-1]


def iou(a, b):
    pa, pb = ccw(poly(a)), ccw(poly(b))
    ip = clip(pa, pb)
    ia = area(ip) if len(ip) >= 3 else 0.0
    u = area(pa) + area(pb) - ia
    return 0.0 if u < 0.01 or ia < 1e-6 else min(1.0, ia / u)


objs.sort(key=lambda o: -o["score"])
final = []
for t in range(len(objs)):
    mx = 0.0
    for s_ in range(t):
        a, b = objs[t], objs[s_]
        if a["label"] != b["label"] and 7 in (a["label"], b["label"]):
            continue
        if (a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2 > cfg["iou_search"] ** 2:
            continue
        v = iou(a, b)
        mx = max(mx, v)
        if v > cfg["iou_thr"]:
            break
    if mx <= cfg["iou_thr"]:
        final.append(objs[t])
json.dump(dict(num_pillars=P, pre_nms=len(boxes), after_circle=len(kept), final=final),
          open(ref_out, "w"), indent=1)
print(f"ref: points_in_range={len(p)} pillars={P} raw_boxes={len(boxes)} after_circle={len(kept)} "
      f"final={len(final)}")

gpu = json.load(open(gpu_json))["results"]


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


for k, r in enumerate(gpu):
    g = sorted(r["objects"], key=lambda o: -o["score"])
    used = set()
    errs = dict(dxy=0.0, dz=0.0, dsize=0.0, dyaw=0.0, dscore=0.0)
    lab_mis = 0
    unmatched = 0
    for o in final:
        best, bd = None, 1e9
        for j, q in enumerate(g):
            if j in used:
                continue
            d = math.hypot(o["x"] - q["x"], o["y"] - q["y"])
            if d < bd:
                best, bd = j, d
        if best is None or bd > 1.0:
            unmatched += 1
            continue
        used.add(best)
        q = g[best]
        lab_mis += int(q["label"] != o["label"])
        errs["dxy"] = max(errs["dxy"], bd)
        errs["dz"] = max(errs["dz"], abs(q["z"] - o["z"]))
        errs["dsize"] = max(errs["dsize"], abs(q["l"] - o["l"]), abs(q["w"] - o["w"]), abs(q["h"] - o["h"]))
        # SIGN_UNKNOWN orientation for car-like: compare yaw modulo pi
        dy = abs(wrap(q["yaw"] - o["yaw"]))
        errs["dyaw"] = max(errs["dyaw"], min(dy, abs(math.pi - dy)))
        errs["dscore"] = max(errs["dscore"], abs(q["score"] - o["score"]))
    print(f"gpu output {k}: gpu={len(g)} ref={len(final)} ref_unmatched={unmatched} "
          f"gpu_extra={len(g) - len(used)} label_mismatch={lab_mis} "
          + " ".join(f"max_{a}={b:.2e}" for a, b in errs.items()))
for o in final:
    print("  ref", {a: (round(b, 3) if isinstance(b, float) else b) for a, b in o.items()})
