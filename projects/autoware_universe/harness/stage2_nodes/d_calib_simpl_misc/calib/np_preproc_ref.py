"""numpy replica of the calibration_status_classifier GPU preprocessing (undistort_image_kernel,
project_points_kernel, dilate_kernel in lib/preprocess/preprocess_cuda.cu, ego mask disabled),
then CPU ONNX Runtime on the result. Also compares the replica against the package's recorded
input_data_<which>.dat.gz.
usage: np_preproc_ref.py <onnx> <sample_dir> <out_json> [max_depth=128] [dilation=1]"""
import gzip
import json
import sys

import numpy as np
import onnxruntime as ort

W, H = 2880, 1860
onnx, d, out = sys.argv[1:4]
max_depth = float(sys.argv[4]) if len(sys.argv) > 4 else 128.0
dil = int(sys.argv[5]) if len(sys.argv) > 5 else 1


def load(name, dt):
    return np.frombuffer(gzip.open(f"{d}/{name}").read(), dt)


def lround(x):
    return np.where(x >= 0, np.floor(x + 0.5), np.ceil(x - 0.5)).astype(np.int64)


def preprocess(which):
    rgb = load("image.dat.gz", np.uint8).reshape(H, W, 3)
    K = load(f"camera_matrix_{which}.dat.gz", np.float64)
    Dc = load(f"distortion_coefficients_{which}.dat.gz", np.float64)
    P = load(f"projection_matrix_{which}.dat.gz", np.float64)
    T = load(f"lidar_to_camera_tf_{which}.dat.gz", np.float64)
    # undistort (double math up to u,v; float bilinear)
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    xp = (xs - P[2]) / P[0]
    yp = (ys - P[6]) / P[5]
    k1, k2, p1, p2, k3, k4, k5, k6 = Dc
    r2 = xp * xp + yp * yp
    r4 = r2 * r2
    r6 = r4 * r2
    rad = (1.0 + k1 * r2 + k2 * r4 + k3 * r6) / (1.0 + k4 * r2 + k5 * r4 + k6 * r6)
    dx = 2.0 * p1 * xp * yp + p2 * (r2 + 2.0 * xp * xp)
    dy = p1 * (r2 + 2.0 * yp * yp) + 2.0 * p2 * xp * yp
    u = K[0] * (xp * rad + dx) + K[2]
    v = K[4] * (yp * rad + dy) + K[5]
    inside = (u >= 0) & (v >= 0) & (u < W) & (v < H)
    uf = u.astype(np.float32)
    vf = v.astype(np.float32)
    inside &= (uf >= 0) & (uf < np.float32(W)) & (vf >= 0) & (vf < np.float32(H))
    uf = np.where(inside, uf, 0).astype(np.float32)
    vf = np.where(inside, vf, 0).astype(np.float32)
    x1 = np.floor(uf).astype(np.int64)
    y1 = np.floor(vf).astype(np.int64)
    x1 = np.minimum(x1, W - 2)
    y1 = np.minimum(y1, H - 2)
    ur = (uf - x1.astype(np.float32)).astype(np.float32)
    vr = (vf - y1.astype(np.float32)).astype(np.float32)
    uo = np.float32(1) - ur
    vo = np.float32(1) - vr
    img = rgb.astype(np.float32)
    p11 = img[y1, x1]
    p21 = img[y1, x1 + 1]
    p12 = img[y1 + 1, x1]
    p22 = img[y1 + 1, x1 + 1]
    val = (p11 * uo[..., None] + p21 * ur[..., None]) * vo[..., None] + (
        p12 * uo[..., None] + p22 * ur[..., None]) * vr[..., None]
    val = val.astype(np.float32)
    px = np.where(val >= 0, np.floor(val.astype(np.float64) + 0.5), 0).astype(np.uint8)
    px[~inside] = 0
    arr = np.zeros((5, H, W), np.float32)
    arr[0] = px[..., 0].astype(np.float32) / np.float32(255)
    arr[1] = px[..., 1].astype(np.float32) / np.float32(255)
    arr[2] = px[..., 2].astype(np.float32) / np.float32(255)
    # project points
    cloud = load("pointcloud.dat.gz", np.uint8)
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("i", "u1"), ("r", "u1"), ("c", "<u2")])
    pts = np.frombuffer(cloud.tobytes(), dt)
    X, Y, Z = pts["x"].astype(np.float64), pts["y"].astype(np.float64), pts["z"].astype(np.float64)
    cx = T[0] * X + T[1] * Y + T[2] * Z + T[3]
    cy = T[4] * X + T[5] * Y + T[6] * Z + T[7]
    cz = T[8] * X + T[9] * Y + T[10] * Z + T[11]
    ok = (cz >= 0.0) & (cz < max_depth) & (cz != 0.0)
    with np.errstate(all="ignore"):
        pu = lround((P[0] * cx + P[2] * cz) / cz)
        pv = lround((P[5] * cy + P[6] * cz) / cz)
    ok &= (pu >= 0) & (pu < W) & (pv >= 0) & (pv < H)
    depth_bits = cz[ok].astype(np.float32).view(np.uint32).astype(np.uint64)
    int_bits = pts["i"][ok].astype(np.float32).view(np.uint32).astype(np.uint64)
    packed = (depth_bits << np.uint64(32)) | int_bits
    lin = pv[ok] * W + pu[ok]
    buf = np.full(H * W, np.iinfo(np.uint64).max, np.uint64)
    np.minimum.at(buf, lin, packed)
    buf = buf.reshape(H, W)
    # dilation
    pad = np.full((H + 2 * dil, W + 2 * dil), np.iinfo(np.uint64).max, np.uint64)
    pad[dil:dil + H, dil:dil + W] = buf
    mn = np.full((H, W), np.iinfo(np.uint64).max, np.uint64)
    for oy in range(2 * dil + 1):
        for ox in range(2 * dil + 1):
            mn = np.minimum(mn, pad[oy:oy + H, ox:ox + W])
    valid = mn != np.iinfo(np.uint64).max
    dep = (mn >> np.uint64(32)).astype(np.uint32).view(np.float32)
    inten = (mn & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.float32)
    arr[3] = np.where(valid, (dep.astype(np.float64) / max_depth).astype(np.float32), 0)
    arr[4] = np.where(valid, inten / np.float32(255), 0)
    return arr, int(ok.sum()), int(np.unique(lin).size)


so = ort.SessionOptions()
so.intra_op_num_threads = 32
s = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"])
res = {}
for which in ("calibrated", "miscalibrated"):
    arr, nok, nuniq = preprocess(which)
    rec = load(f"input_data_{which}.dat.gz", np.float32).reshape(5, H, W)
    diff = np.abs(arr - rec)
    y = s.run(None, {"input": arr[None]})[0]
    res[which] = {
        "np_points_in_image": nok, "np_unique_pixels": nuniq,
        "vs_recorded_max_abs": [float(diff[c].max()) for c in range(5)],
        "vs_recorded_n_diff_gt_1e-6": [int((diff[c] > 1e-6).sum()) for c in range(5)],
        "cpu_ort_on_np_input": {"miscalibration_confidence": float(y[0, 0]), "calibration_confidence": float(y[0, 1])},
    }
    print(which, json.dumps(res[which]), flush=True)
json.dump(res, open(out, "w"), indent=1)
