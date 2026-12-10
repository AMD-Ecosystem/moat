"""Mode-matched comparison (for fp16): each node path is matched to the CPU-ORT mode (of all 6,
computed on the node's own dumped inputs) with the smallest max waypoint distance.
usage: matched_compare.py <simpl_dir> <onnx> <node_out.json> <dumpdir> <nf>"""
import json, math, sys
import numpy as np
import onnxruntime as ort
d, onnx, nj, td, nf = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
s = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
node = json.load(open(nj)); poses = json.load(open(f"{d}/in/poses.json"))
xs, cs, rank_swaps, near_thr, n = [], [], 0, 0, 0
for k in range(nf):
    t = f"{d}/{td}/frame_{k}"
    sc, tr = s.run(None, {"actor": np.fromfile(t + "_actor.bin", np.float32).reshape(50, 12, 8),
                          "lane": np.fromfile(t + "_lane.bin", np.float32).reshape(300, 10, 4),
                          "rpe": np.fromfile(t + "_rpe.bin", np.float32).reshape(350, 350, 5)})
    ids = open(f"{d}/tensors/frame_{k}_ids.txt").read().split()
    nobj = {o["id"]: o for o in node[k]["objects"]}
    for i, aid in enumerate(ids):
        x0, y0, yaw = poses[str(k)][aid]; c, si = math.cos(yaw), math.sin(yaw)
        tr64 = tr.astype(np.float64)
        g = np.stack([tr64[i, :, :, 0] * c - tr64[i, :, :, 1] * si + x0, tr64[i, :, :, 0] * si + tr64[i, :, :, 1] * c + y0], -1)
        order = sorted(range(6), key=lambda m: -sc[i, m])
        for r, p in enumerate(nobj[aid]["paths"]):
            nxy = np.array(p["xy"][1:]); dist = np.abs(g - nxy[None]).max(axis=(1, 2)); m = int(dist.argmin())
            xs.append(float(dist[m])); cs.append(abs(float(sc[i, m]) - p["confidence"])); n += 1
            if order[r] != m: rank_swaps += 1
        cpu_kept = int((sc[i] >= 0.15).sum())
        if cpu_kept != len(nobj[aid]["paths"]):
            near_thr += 1
            print("count mismatch frame", k, aid[:2], "node", len(nobj[aid]["paths"]), "cpu", cpu_kept, "cpu scores", np.round(np.sort(sc[i])[::-1], 4).tolist())
print(json.dumps({"paths": n, "matched_max_xy_m": max(xs), "matched_p99_xy_m": float(np.percentile(xs, 99)), "matched_median_xy_m": float(np.median(xs)),
                  "matched_max_conf": max(cs), "rank_swaps": rank_swaps, "count_mismatch_agents": near_thr}, indent=1))
