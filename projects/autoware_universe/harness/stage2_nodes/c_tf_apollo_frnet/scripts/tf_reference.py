"""CPU reference for lidar_transfusion: upstream voxelization (numpy) + CPU ONNX Runtime +
upstream postprocess (generateBoxes3D, score filter, circle NMS, IoU BEV NMS, class remapper).

usage: tf_reference.py <onnx> <datadir> <out.json> [frame indices] [file prefix] [zero points in the origin pillar]
Mirrors autoware_lidar_transfusion: preprocess_kernel.cu, postprocess_kernel.cu,
circle_nms_kernel.cu, perception_utils iou_bev_nms.cpp, detection_class_remapper.cpp,
with transfusion.param.yaml / transfusion_ml_package.param.yaml values and
densification_num_past_frames 0 (single sweep, identity transform, time_lag 0).
"""
import json
import sys

import numpy as np
import onnxruntime as ort

F = np.float32
XMIN, YMIN, ZMIN, XMAX, YMAX, ZMAX = map(F, (-92.16, -92.16, -3.0, 92.16, 92.16, 7.0))
VX, VY = F(0.24), F(0.24)
GX = int((XMAX - XMIN) / VX)
GY = int((YMAX - YMIN) / VY)
PPV = 20
NUM_PROPOSALS = 500
SCORE_T = F(0.1)
CIRCLE_T = F(0.5)
YAW_T = [0.3, 0.3, 0.3, 0.3, 0.0]
IOU_SEARCH, IOU_T = 10.0, 0.1
CLASS_TO_LABEL = [1, 2, 3, 6, 7]  # CAR TRUCK BUS BICYCLE PEDESTRIAN -> autoware Label
REMAP_ALLOW = np.zeros((8, 8), bool)
REMAP_MIN = np.zeros((8, 8))
REMAP_MAX = np.zeros((8, 8))
for a, b, lo, hi in [(1, 2, 12.1, 36.0), (1, 4, 36.0, 999.999), (2, 4, 36.0, 999.999),
                     (3, 4, 36.0, 999.999)]:
    REMAP_ALLOW[a, b] = True
    REMAP_MIN[a, b] = lo
    REMAP_MAX[a, b] = hi


def voxelize(pts, origin_zeros=PPV):
    x, y, z = pts["x"].astype(F), pts["y"].astype(F), pts["z"].astype(F)
    inten = pts["intensity"].astype(F)
    ok = ~((x <= XMIN) | (x >= XMAX) | (y <= YMIN) | (y >= YMAX) | (z <= ZMIN) | (z >= ZMAX))
    x, y, z, inten = x[ok], y[ok], z[ok], inten[ok]
    ix = np.clip(np.floor((x - XMIN) / VX).astype(np.int64), 0, GX - 1)
    iy = np.clip(np.floor((y - YMIN) / VY).astype(np.int64), 0, GY - 1)
    pid = iy * GX + ix
    feats = np.stack([x, y, z, inten, np.zeros_like(x)], 1)
    if origin_zeros:
        # the node voxelizes cloud_capacity points; the unused tail is zero-filled, so >20
        # points (0,0,0,0,0) land in the pillar holding the origin
        zx = int(np.clip(np.floor((F(0) - XMIN) / VX), 0, GX - 1))
        zy = int(np.clip(np.floor((F(0) - YMIN) / VY), 0, GY - 1))
        zp = zy * GX + zx
        assert not np.any(pid == zp), "real point in the padding pillar"
        pid = np.r_[pid, np.full(origin_zeros, zp)]
        feats = np.r_[feats, np.zeros((origin_zeros, 5), F)]
    order = np.argsort(pid, kind="stable")
    pid, feats = pid[order], feats[order]
    uniq, start, counts = np.unique(pid, return_index=True, return_counts=True)
    assert counts.max() <= PPV, counts.max()
    n = len(uniq)
    voxels = np.zeros((n, PPV, 5), F)
    rank = np.arange(len(pid)) - np.repeat(start, counts)
    vidx = np.repeat(np.arange(n), counts)
    voxels[vidx, rank] = feats
    coors = np.zeros((n, 4), np.int32)
    coors[:, 2] = uniq // GX
    coors[:, 3] = uniq % GX
    return voxels, counts.astype(np.int32), coors


def decode(cls, box, dirc):
    cls, box, dirc = cls[0], box[0], dirc[0]
    out = []
    for p in range(NUM_PROPOSALS):
        cid, ms = 0, cls[0, p]
        for i in range(1, 5):
            if cls[i, p] > ms:
                ms, cid = cls[i, p], i
        ys, yc = dirc[0, p], dirc[1, p]
        yn = np.sqrt(ys * ys + yc * yc)
        score = ms if yn >= F(YAW_T[cid]) else F(0)
        out.append(dict(cls=cid, score=float(score),
                        x=float(box[0, p] * F(4) * VX + XMIN), y=float(box[1, p] * F(4) * VY + YMIN),
                        z=float(box[2, p]), length=float(np.exp(box[3, p])),
                        width=float(np.exp(box[4, p])), height=float(np.exp(box[5, p])),
                        yaw=float(np.arctan2(ys, yc))))
    return out


def circle_nms(boxes):
    keep, removed = [], np.zeros(len(boxes), bool)
    for i, b in enumerate(boxes):
        if removed[i]:
            continue
        keep.append(b)
        for j in range(i + 1, len(boxes)):
            d = F(boxes[j]["x"] - b["x"]) ** 2 + F(boxes[j]["y"] - b["y"]) ** 2
            if d < CIRCLE_T ** 2:
                removed[j] = True
    return keep


def poly(b):
    c, s = np.cos(b["yaw"]), np.sin(b["yaw"])
    hl, hw = b["length"] / 2, b["width"] / 2
    pts = [(hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw)]
    return [(b["x"] + c * u - s * v, b["y"] + s * u + c * v) for u, v in pts]


def area(p):
    return 0.5 * abs(sum(p[i][0] * p[i - 1][1] - p[i - 1][0] * p[i][1] for i in range(len(p))))


def clip(subject, clipper):
    def inside(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0

    def inter(p1, p2, a, b):
        dc = (a[0] - b[0], a[1] - b[1])
        dp = (p1[0] - p2[0], p1[1] - p2[1])
        n1 = a[0] * b[1] - a[1] * b[0]
        n2 = p1[0] * p2[1] - p1[1] * p2[0]
        den = dc[0] * dp[1] - dc[1] * dp[0]
        return ((n1 * dp[0] - n2 * dc[0]) / den, (n1 * dp[1] - n2 * dc[1]) / den)

    # orient clipper counter-clockwise
    if sum(clipper[i][0] * clipper[i - 1][1] - clipper[i - 1][0] * clipper[i][1]
           for i in range(len(clipper))) > 0:
        clipper = clipper[::-1]
    out = subject
    for i in range(len(clipper)):
        a, b = clipper[i - 1], clipper[i]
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


def iou(a, b):
    pa, pb = poly(a), poly(b)
    aa, ab = area(pa), area(pb)
    if aa < 1e-6 or ab < 1e-6:
        return 0.0
    ip = clip(pa, pb)
    ia = area(ip) if len(ip) >= 3 else 0.0
    if ia < 1e-6:
        return 0.0
    u = aa + ab - ia
    return 0.0 if u < 0.01 else min(1.0, ia / u)


def iou_nms(objs):
    objs = sorted(objs, key=lambda o: -o["score"])  # stable
    out = []
    for t in range(len(objs)):
        mx = 0.0
        for s in range(t):
            a, b = objs[t], objs[s]
            if a["label"] != b["label"] and 7 in (a["label"], b["label"]):
                continue
            if (a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2 > IOU_SEARCH ** 2:
                continue
            v = iou(a, b)
            mx = max(mx, v)
            if v > IOU_T:
                break
        if mx <= IOU_T:
            out.append(objs[t])
    return out


def remap(objs):
    for o in objs:
        a = F(o["length"]) * F(o["width"])
        lab = o["label"]
        for i in range(8):
            if REMAP_ALLOW[lab, i] and REMAP_MIN[lab, i] <= a <= REMAP_MAX[lab, i]:
                o["label"] = i
                break
    return objs


def main():
    onnx, datadir, out = sys.argv[1:4]
    idx = [int(i) for i in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0, 1, 2]
    prefix = sys.argv[5] if len(sys.argv) > 5 else "frame"  # "pad_frame" for padded clouds
    origin_zeros = int(sys.argv[6]) if len(sys.argv) > 6 else PPV
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    sess = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"])
    res = {}
    for k in idx:
        pts = np.load(f"{datadir}/{prefix}_{k}.npy")
        vox, num, coors = voxelize(pts, origin_zeros)
        cls, box, dirc = sess.run(["cls_score0", "bbox_pred0", "dir_cls_pred0"],
                                  dict(voxels=vox, num_points=num, coors=coors))
        np.savez_compressed(f"{datadir}/ref_raw_{k}.npz", cls=cls, box=box, dirc=dirc)
        boxes = [b for b in decode(cls, box, dirc) if F(b["score"]) > SCORE_T]
        boxes.sort(key=lambda b: -b["score"])
        nms = circle_nms(boxes)
        objs = [dict(label=CLASS_TO_LABEL[b["cls"]], score=b["score"], x=b["x"], y=b["y"], z=b["z"],
                     yaw=b["yaw"], length=b["length"], width=b["width"], height=b["height"])
                for b in nms]
        final = remap(iou_nms(objs))
        print(f"frame {k}: voxels {len(num)}, above-threshold {len(boxes)}, after circle NMS "
              f"{len(nms)}, final {len(final)}, max score {max([b['score'] for b in boxes] or [0]):.4f}")
        res[k] = final
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
