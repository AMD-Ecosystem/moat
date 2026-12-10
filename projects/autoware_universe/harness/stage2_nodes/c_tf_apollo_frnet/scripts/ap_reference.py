"""CPU reference for lidar_apollo_instance_segmentation (vlp-16 params): upstream
FeatureGenerator (FeatureMapWithIntensity) in numpy float32 + CPU ONNX Runtime + upstream
Cluster2D (cluster, filter, classify, getObjects, obstacleToObject) in Python.

usage: ap_reference.py <onnx> <datadir> <out.npz> <frame indices>
"""
import sys

import numpy as np
import onnxruntime as ort

F = np.float32
W = H = 672
RANGE = 70
Z_OFFSET = F(-2.0)
SCORE_T = 0.1
OBJ_T = 0.5
HEIGHT_T = 0.5
MIN_PTS = 3
LABEL = {0: 0, 1: 1, 2: 3, 3: 5, 4: 7}  # meta type -> autoware label (UNKNOWN CAR BUS MOTORCYCLE PEDESTRIAN)
LOGT = np.log1p(np.arange(2560, dtype=F) * F(0.1)).astype(F)


def features(x, y, z, inten):
    inv = F(0.5 * W / RANGE)
    size = W * H
    maxh = np.full(size, F(-5.0), F)
    meanh = np.zeros(size, F)
    cnt = np.zeros(size, F)
    topi = np.zeros(size, F)
    meani = np.zeros(size, F)
    nonempty = np.zeros(size, F)
    ok = ~((z <= F(-5.0)) | (z >= F(5.0)))
    px = np.floor((F(RANGE) - y) * inv).astype(np.int64)
    py = np.floor((F(RANGE) - x) * inv).astype(np.int64)
    ok &= (px >= 0) & (px < W) & (py >= 0) & (py < H)
    ni = (inten / F(255.0)).astype(F)
    for i in np.flatnonzero(ok):  # sequential, as the C++ loop (order matters for ties/sums)
        idx = py[i] * W + px[i]
        if maxh[idx] < z[i]:
            maxh[idx] = z[i]
            topi[idx] = ni[i]
        meanh[idx] = F(meanh[idx] + z[i])
        meani[idx] = F(meani[idx] + ni[i])
        cnt[idx] = F(cnt[idx] + F(1))
    e = cnt < 1e-6
    maxh[e] = 0
    ne = ~e
    meanh[ne] = meanh[ne] / cnt[ne]
    meani[ne] = meani[ne] / cnt[ne]
    nonempty[ne] = 1
    ic = (cnt * 10.0).astype(np.int64)
    logc = np.where(ic < 2560, LOGT[np.minimum(ic, 2559)], np.log1p(cnt)).astype(F)
    return np.stack([maxh, meanh, logc, topi, meani, nonempty]).reshape(1, 6, H, W).astype(F)


def find(parent, a):
    r = a
    while parent[r] != r:
        r = parent[r]
    while parent[a] != r:
        parent[a], a = r, parent[a]
    return r


def cluster(out, x, y, z, inten):
    size = W * H
    out = out.reshape(12, size)
    cat, inx, iny = out[0], out[1], out[2]
    scale = F(0.5 * H / RANGE)
    inv = F(0.5 * W / RANGE)
    pos_x = np.floor((F(RANGE) - y) * inv).astype(np.int64)
    pos_y = np.floor((F(RANGE) - x) * inv).astype(np.int64)
    valid = (pos_x >= 0) & (pos_x < W) & (pos_y >= 0) & (pos_y < H)
    p2g = np.where(valid, pos_y * W + pos_x, -1)
    rows, cols = np.divmod(np.arange(size), W)
    is_object = cat >= F(OBJ_T)
    cr = np.clip(np.round(rows + inx * scale).astype(np.int64), 0, H - 1)  # std::round: half away
    cc = np.clip(np.round(cols + iny * scale).astype(np.int64), 0, W - 1)
    # std::round rounds half away from zero; np.round is half-to-even: fix exact halves
    for arr, base, d in ((cr, rows, inx), (cc, cols, iny)):
        v = (base + d * scale).astype(F)
        half = (v - np.floor(v)) == F(0.5)
        arr[half] = np.clip(np.where(v[half] >= 0, np.floor(v[half]) + 1, np.ceil(v[half]) - 1), 0,
                            (H if arr is cr else W) - 1).astype(np.int64)
    center = cr * W + cc
    parent = np.arange(size)
    rank = np.zeros(size, np.int64)
    trav = np.zeros(size, np.int8)
    is_center = np.zeros(size, bool)
    for n in np.flatnonzero(is_object):
        if trav[n] != 0:
            continue
        p, xx = [], n
        while trav[xx] == 0:
            p.append(xx)
            trav[xx] = 2
            xx = center[xx]
        if trav[xx] == 2:
            for i in range(len(p) - 1, -1, -1):
                if p[i] == xx:
                    break
                is_center[p[i]] = True
            is_center[xx] = True
        for yy in p:
            trav[yy] = 1
            parent[yy] = parent[xx]
    for n in np.flatnonzero(is_center):
        r, c = divmod(n, W)
        for r2, c2 in ((r - 1, c), (r, c - 1), (r, c), (r, c + 1), (r + 1, c)):
            if 0 <= r2 < H and 0 <= c2 < W and is_center[r2 * W + c2]:
                a, b = find(parent, n), find(parent, r2 * W + c2)
                if a == b:
                    continue
                if rank[a] < rank[b]:
                    parent[a] = b
                elif rank[b] < rank[a]:
                    parent[b] = a
                else:
                    parent[b] = a
                    rank[a] += 1
    obs_of_root = {}
    grids = []
    id_img = np.full(size, -1)
    for n in np.flatnonzero(is_object):
        r = find(parent, n)
        if r not in obs_of_root:
            obs_of_root[r] = len(grids)
            grids.append([])
        id_img[n] = obs_of_root[r]
        grids[obs_of_root[r]].append(n)
    conf, hx, hy, hgt = out[3], out[9], out[10], out[11]
    cls = out[4:9]
    obs = []
    for g in grids:
        g = np.array(g)
        sc = float(np.mean(1.0 / (1.0 + np.exp(-conf[g].astype(np.float64)))))
        hh = float(np.mean(hgt[g].astype(np.float64)))
        head = float(np.arctan2(np.sum(hy[g].astype(np.float64)), np.sum(hx[g].astype(np.float64))) * 0.5)
        probs = cls[:, g].astype(F).sum(1, dtype=F) / F(len(g))
        mt = 0
        for k in range(5):
            if probs[k] > probs[mt]:
                mt = k
        obs.append(dict(score=sc, height=hh, heading=head, meta=mt, pts=[]))
    for i in range(len(x)):
        g = p2g[i]
        if g < 0:
            continue
        oid = id_img[g]
        if oid >= 0 and obs[oid]["score"] >= SCORE_T and z[i] <= obs[oid]["height"] + HEIGHT_T:
            obs[oid]["pts"].append(i)
    res = []
    for o in obs:
        if len(o["pts"]) < MIN_PTS:
            continue
        idx = np.array(o["pts"])
        px, py, pz = x[idx], y[idx], z[idx]
        mn = np.minimum([px.min(), py.min(), pz.min()], 0).astype(F)  # pcl::PointXYZ zero-init
        mx = np.maximum([px.max(), py.max(), pz.max()], 0).astype(F)
        min_h = F(mn[2] + (mx[2] - mn[2]) * F(0.1))
        keep = pz > min_h
        cz = pz[keep]
        mnz = F(min(0.0, cz.min())) if len(cz) else F(0)
        mxz = F(max(0.0, cz.max())) if len(cz) else F(0)
        L, Wd, Hh = mx[0] - mn[0], mx[1] - mn[1], mxz - mnz
        res.append(dict(label=LABEL[o["meta"]], score=o["score"], x=float(mn[0] + L / 2),
                        y=float(mn[1] + Wd / 2), z=float(mnz + Hh / 2), yaw=o["heading"],
                        pts=np.stack([px[keep], py[keep], pz[keep] - Z_OFFSET], 1)))
    return res


def main():
    onnx, datadir, out = sys.argv[1:4]
    idx = [int(i) for i in sys.argv[4].split(",")]
    sess = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
    store = {}
    for k in idx:
        a = np.load(f"{datadir}/frame_{k}.npy")
        x, y = a["x"].astype(F), a["y"].astype(F)
        z = (a["z"].astype(F) + Z_OFFSET).astype(F)
        inten = a["intensity"].astype(F)
        feat = features(x, y, z, inten)
        o = sess.run(None, {"data_input": feat})[0]
        np.save(f"{datadir}/ap_ref_cnn_{k}.npy", o.astype(np.float16))
        res = cluster(o, x, y, z, inten)
        print(f"frame {k}: {len(res)} clusters; " + "; ".join(
            f"lab {r['label']} p {r['score']:.3f} ({r['x']:.2f},{r['y']:.2f}) n {len(r['pts'])}" for r in res))
        store[f"f{k}_meta"] = np.array([[r["label"], r["score"], r["x"], r["y"], r["z"], r["yaw"],
                                         len(r["pts"])] for r in res], np.float64).reshape(-1, 7)
        for j, r in enumerate(res):
            store[f"f{k}_pts{j}"] = r["pts"]
    np.savez_compressed(out, **store)


if __name__ == "__main__":
    main()
