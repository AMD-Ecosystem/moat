"""numpy replica of autoware_tensorrt_yolox GPU preprocessing (preprocess.cu) + CPU ORT + upstream
decode/NMS (tensorrt_yolox.cpp). Run with $FLEET_VENV/bin/python -I.

usage:
  yolox_ref.py full <onnx> <bgr.npy> <labels> <roi_remap.csv> <node.json> [mask.npy]
  yolox_ref.py fd   <onnx> <bgr.npy> <tlr_labels> <rois.json> <margin> <node.json>
"""
import json
import sys

import numpy as np
import onnxruntime as ort

f32 = np.float32


def lroundf(x):
    x = np.asarray(x, np.float64)
    return np.where(x >= 0, np.floor(x + 0.5), np.ceil(x - 0.5)).astype(np.int64)


def fma32(a, b, c):
    return (np.asarray(a, np.float64) * np.asarray(b, np.float64) + np.asarray(c, np.float64)).astype(f32)


def lerp1d(a, b, w):
    # __device__ double lerp1d(int a, int b, float w): fma(w, b, fma(-w, a, a)) in float
    a = np.asarray(a).astype(np.int64).astype(f32)
    b = np.asarray(b).astype(np.int64).astype(f32)
    return fma32(w, b, fma32(-w, a, a))


def lerp2d(f00, f01, f10, f11, ch, cw):
    cw = ((f32(1) + lroundf(cw).astype(f32) - cw) / f32(2)).astype(f32)
    ch = ((f32(1) + lroundf(ch).astype(f32) - ch) / f32(2)).astype(f32)
    r0 = lerp1d(f00, f01, cw)  # float
    r1 = lerp1d(f10, f11, cw)
    # lerp1d(int a, int b, ...) truncates r0/r1 to int
    return lerp1d(np.trunc(r0), np.trunc(r1), ch)


def sample(src, H, W, inv_scale, crop, letter_bot, letter_right):
    """One batch item of the resize_bilinear_letterbox kernels. crop = (x, y, w, h) in src."""
    cx, cy, cw_, chh = crop
    hh, ww = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    ch = (f32(inv_scale) * (hh + 0.5).astype(f32)).astype(f32)
    cw = (f32(inv_scale) * (ww + 0.5).astype(f32)).astype(f32)
    sh = lroundf(ch) - 1
    sw = lroundf(cw) - 1
    sh = np.where(sh < 0, 0, sh)
    sh = np.where(sh >= chh - 1, chh - 2, sh)
    sw = np.where(sw < 0, 0, sw)
    sw = np.where(sw >= cw_ - 1, cw_ - 2, sw)
    sh = sh + cy
    sw = sw + cx
    out = np.zeros((3, H, W), f32)
    for c in range(3):
        f00 = src[sh, sw, c].astype(np.int64)
        f01 = src[sh, sw + 1, c].astype(np.int64)
        f10 = src[sh + 1, sw, c].astype(np.int64)
        f11 = src[sh + 1, sw + 1, c].astype(np.int64)
        rs = lroundf(lerp2d(f00, f01, f10, f11, ch, cw)).astype(f32)
        rs = np.where(hh >= letter_bot, f32(114), rs)
        rs = np.where(ww >= letter_right, f32(114), rs)
        out[c] = rs
    return out


def pre_full(bgr, D=960):
    s_h, s_w = bgr.shape[:2]
    scale = min(f32(D) / f32(s_w), f32(D) / f32(s_h))
    r_h = int(f32(scale) * f32(s_h))
    r_w = int(f32(scale) * f32(s_w))
    inv = f32(1.0 / float(scale))
    return sample(bgr, D, D, inv, (0, 0, s_w, s_h), r_h, r_w)[None], float(scale)


def pre_multi(bgr, rois, D):
    out = []
    scales = []
    for (x, y, w, h) in rois:
        scale = min(f32(D) / f32(w), f32(D) / f32(h))
        lb = int(f32(scale) * f32(h))
        lr = int(f32(scale) * f32(w))
        inv = f32(f32(1.0) / f32(scale))
        out.append(sample(bgr, D, D, inv, (x, y, w, h), lb, lr))
        scales.append(float(scale))
    return np.stack(out), scales


def decode(prob, num_class, D, score_th, nms_th, scale, img_w, img_h):
    strides = [8, 16, 32]
    grids = []
    for s in strides:
        n = D // s
        for g1 in range(n):
            for g0 in range(n):
                grids.append((g0, g1, s))
    props = []
    for i, (g0, g1, s) in enumerate(grids):
        p = prob[i]
        obj = f32(p[4])
        for c in range(num_class):
            sc = f32(obj * f32(p[5 + c]))
            if sc > f32(score_th):
                xc = f32((f32(p[0]) + f32(g0)) * f32(s))
                yc = f32((f32(p[1]) + f32(g1)) * f32(s))
                w = f32(np.exp(np.float64(p[2])) * s)
                h = f32(np.exp(np.float64(p[3])) * s)
                x0 = f32(xc - w * f32(0.5))
                y0 = f32(yc - h * f32(0.5))
                props.append([int(x0), int(y0), int(h), int(w), float(sc), c])
    props.sort(key=lambda o: -o[4])
    picked = []
    areas = [o[3] * o[2] for o in props]

    def inter(a, b):
        x0 = max(a[0], b[0]); y0 = max(a[1], b[1])
        x1 = min(a[0] + a[3], b[0] + b[3]); y1 = min(a[1] + a[2], b[1] + b[2])
        return max(0, x1 - x0) * max(0, y1 - y0)

    for i, a in enumerate(props):
        keep = True
        for j in picked:
            ia = inter(a, props[j])
            if ia / (areas[i] + areas[j] - ia) > nms_th:
                keep = False
        if keep:
            picked.append(i)
    res = []
    for i in picked:
        o = props[i]
        x0 = f32(o[0]) / f32(scale); y0 = f32(o[1]) / f32(scale)
        x1 = f32(o[0] + o[3]) / f32(scale); y1 = f32(o[1] + o[2]) / f32(scale)
        x0 = min(max(x0, 0), img_w - 1); x1 = min(max(x1, 0), img_w - 1)
        y0 = min(max(y0, 0), img_h - 1); y1 = min(max(y1, 0), img_h - 1)
        res.append({"x": int(x0), "y": int(y0), "w": int(x1 - x0),
                    "h": int(y1 - y0), "score": o[4], "cls": o[5]})
    return res


def load_remap(path):
    m = {}
    for line in open(path).read().splitlines()[1:]:
        if "," in line:
            a, b = [t.strip() for t in line.split("#")[0].split(",")[:2]]
            m[a] = int(b)
    return m


def match(node, ref, tol=2):
    """greedy match node vs ref boxes by label and IoU."""
    used = set(); pairs = []
    for n in node:
        best = None; bi = -1
        for k, r in enumerate(ref):
            if k in used or r["label"] != n["label"]:
                continue
            d = max(abs(n[q] - r[q]) for q in "xywh")
            if best is None or d < best:
                best, bi = d, k
        if bi >= 0:
            used.add(bi); pairs.append((n, ref[bi], best))
        else:
            pairs.append((n, None, None))
    return pairs, [r for k, r in enumerate(ref) if k not in used]


def main():
    mode = sys.argv[1]
    onnx = sys.argv[2]
    bgr = np.load(sys.argv[3])
    sess = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    B, _, D, _ = sess.get_inputs()[0].shape
    nout = sess.get_outputs()[0].shape[2]
    num_class = nout - 5
    H, W = bgr.shape[:2]
    if mode == "full":
        labels = [l.strip() for l in open(sys.argv[4]) if l.strip()]
        remap = load_remap(sys.argv[5])
        node = json.load(open(sys.argv[6]))["results"]
        X, scale = pre_full(bgr, D)
        outs = sess.run(None, {iname: X})
        dets = decode(outs[0][0], num_class, D, 0.35, 0.7, scale, W, H)
        ref = [dict(d, label=remap.get(labels[d["cls"]], -1)) for d in dets]
        print(f"input {W}x{H} scale {scale} num_class {num_class}; CPU ref detections {len(ref)}")
        for k, run in enumerate(node):
            nn = [dict(x, label=x["label"][0]) for x in run]
            pairs, unmatched = match(nn, ref)
            maxd = max([p[2] for p in pairs if p[2] is not None] or [0])
            maxs = max([abs(p[0]["score"] - p[1]["score"]) for p in pairs if p[1]] or [0])
            nm = sum(1 for p in pairs if p[1] is None)
            print(f"frame {k}: node {len(nn)} dets, matched {len(pairs) - nm}, node-only {nm}, ref-only {len(unmatched)}, max box diff {maxd} px, max score diff {maxs:.2e}")
            if k == 0:
                for n, r, d in pairs:
                    print("  node", {q: n[q] for q in ("x", "y", "w", "h", "label")}, round(n["score"], 5), "ref", r and {q: r[q] for q in ("x", "y", "w", "h", "label")}, r and round(r["score"], 5))
                for r in unmatched:
                    print("  ref-only", r)
        if len(sys.argv) > 7 and len(outs) > 1:
            seg = outs[1][0]
            sc = min(seg.shape[2] / W, seg.shape[1] / H)
            ow, oh = int(W * f32(sc)), int(H * f32(sc))
            sub = seg[:, :oh, :ow]
            mx = np.zeros((oh, ow), f32); idx = np.zeros((oh, ow), np.uint8)
            for c in range(sub.shape[0]):
                upd = mx < sub[c]
                idx[upd] = c; mx[upd] = sub[c][upd]
            m = np.load(sys.argv[7])
            print(f"semseg: ref mask {idx.shape}, node mask {m.shape}")
            if m.shape == idx.shape:
                diff = (m != idx)
                print(f"semseg pixels differing: {int(diff.sum())} / {diff.size} ({100 * diff.mean():.4f}%); classes present ref {sorted(set(np.unique(idx).tolist()))} node {sorted(set(np.unique(m).tolist()))}")
                if diff.any():
                    top2 = np.sort(sub, axis=0)[-2:]
                    margin = (top2[1] - top2[0])[diff]
                    print(f"  ref top1-top2 margin at differing pixels: max {margin.max():.3e}, median {np.median(margin):.3e}")
    else:
        tl_labels = [l.strip() for l in open(sys.argv[4]) if l.strip()]
        rois = json.load(open(sys.argv[5]))
        margin = int(sys.argv[6])
        node = json.load(open(sys.argv[7]))["results"]
        crops = []
        for r in rois:
            x0 = max(r["x"] - margin, 0); y0 = max(r["y"] - margin, 0)
            x1 = min(r["x"] + r["w"] + margin, W); y1 = min(r["y"] + r["h"] + margin, H)
            crops.append((x0, y0, x1 - x0, y1 - y0))
        while len(crops) % B:
            crops.append(crops[0])
        dets = {}
        allraw = []
        for i in range(0, len(crops), B):
            X, scales = pre_multi(bgr, crops[i:i + B], D)
            outs = sess.run(None, {iname: X})[0]
            for b in range(B):
                if i + b >= len(rois):
                    continue
                d = decode(outs[b], num_class, D, 0.3, 0.65, scales[b], W, H)
                lt = crops[i + b][:2]
                rid = rois[i + b]["id"]
                L = []
                for o in d:
                    if o["score"] < 0.3:
                        continue
                    x0 = lt[0] + o["x"]; y0 = lt[1] + o["y"]
                    x1 = x0 + o["w"]; y1 = y0 + o["h"]
                    # utils::fitInFrame
                    x0 = min(max(x0, 0), W - 2); y0 = min(max(y0, 0), H - 2)
                    x1 = min(max(x1, x0 + 1), W - 1); y1 = min(max(y1, y0 + 1), H - 1)
                    L.append({"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0, "score": o["score"], "cls": o["cls"]})
                dets[rid] = L
                allraw.append((rid, L))
        out = fd_match(rois, dets)
        print("CPU ref raw detections per roi:", {k: [(o["x"], o["y"], o["w"], o["h"], round(o["score"], 4), tl_labels[o["cls"]]) for o in v] for k, v in dets.items()})
        print("CPU ref output rois:", out)
        for k, run in enumerate(node):
            d = 0; same_ids = True
            for n in run:
                r = next((x for x in out if x["id"] == n["id"]), None)
                if r is None:
                    same_ids = False; continue
                d = max(d, *(abs(n[q] - r[q]) for q in "xywh"))
            print(f"frame {k}: node rois {[(n['id'], n['x'], n['y'], n['w'], n['h']) for n in run]} max coord diff vs ref {d}, ids match {same_ids}")


def fd_match(rois, id2det):
    """TrafficLightFineDetectorNode::detectionMatch + evalMatchScore with utils::calWeightedIou."""
    def wiou(er, det):
        x0 = max(er["x"], det["x"]); y0 = max(er["y"], det["y"])
        x1 = min(er["x"] + er["w"], det["x"] + det["w"]); y1 = min(er["y"] + er["h"], det["y"] + det["h"])
        inter = max(0, x1 - x0) * max(0, y1 - y0)
        union = er["w"] * er["h"] + det["w"] * det["h"] - inter
        return 0.0 if union == 0 else det["score"] * inter / union
    exp = {r["id"]: r for r in rois}
    best_score = 0.0; best = {}
    for tid, er in sorted(exp.items()):
        ecx = er["x"] + er["w"] // 2; ecy = er["y"] + er["h"] // 2
        for det in id2det.get(tid, []):
            dx = det["x"] + det["w"] // 2 - ecx; dy = det["y"] + det["h"] // 2 - ecy
            score_sum = 0.0; bd = {}
            for t2, e2 in sorted(exp.items()):
                e = dict(e2, x=e2["x"] + dx, y=e2["y"] + dy)
                ms = 0.0
                for d2 in id2det.get(t2, []):
                    s = wiou(e, d2)
                    if s >= ms:
                        ms = s; bd[t2] = d2
                score_sum += ms
            if score_sum > best_score:
                best_score = score_sum; best = bd
    out = []
    for tid in sorted(exp):
        if tid in best:
            d = best[tid]; out.append({"id": tid, "x": d["x"], "y": d["y"], "w": d["w"], "h": d["h"]})
    for tid in sorted(exp):
        if tid not in best:
            out.append({"id": tid, "x": 0, "y": 0, "w": 0, "h": 0})
    return out


if __name__ == "__main__":
    main()
