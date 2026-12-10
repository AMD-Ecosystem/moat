"""CPU ONNX Runtime on the harness-dumped SIMPL inputs (same preprocessing code as the node,
run offline from the installed library), then the PostProcessor logic in numpy
(sort modes by score, drop < 0.15, object-local -> map), compared with the node's
PredictedObjects. usage: cpu_compare.py <simpl_dir> <onnx> <node_out.json> <nframes>"""
import json
import math
import sys

import numpy as np
import onnxruntime as ort

d, onnx, node_json, nf = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
TD = sys.argv[5] if len(sys.argv) > 5 else "tensors"  # "dump" = the node's own input tensors (LD_PRELOAD shim)
s = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
node = json.load(open(node_json))
THR, M, TF = 0.15, 6, 80
summary = {"frames": 0, "objects": 0, "paths_node": 0, "paths_cpu": 0, "path_count_mismatch": 0,
           "mode_order_mismatch": 0, "max_conf_diff": 0.0, "max_xy_diff_m": 0.0,
           "max_raw_score_diff": None}
# object poses (map frame) from the generator: recompute from TrackedObjects isn't possible in the
# venv (no rclpy), so read them from a sidecar json written by poses.py
poses = json.load(open(f"{d}/in/poses.json"))
per_frame = []
for k in range(nf):
    actor = np.fromfile(f"{d}/{TD}/frame_{k}_actor.bin", np.float32).reshape(50, 12, 8)
    lane = np.fromfile(f"{d}/{TD}/frame_{k}_lane.bin", np.float32).reshape(300, 10, 4)
    rpe = np.fromfile(f"{d}/{TD}/frame_{k}_rpe.bin", np.float32).reshape(350, 350, 5)
    ids = open(f"{d}/{TD}/frame_{k}_ids.txt").read().split()
    sc, tr = s.run(None, {"actor": actor, "lane": lane, "rpe": rpe})
    nobjs = {o["id"]: o for o in (node[k]["objects"] or [])}
    fr = {"frame": k, "objects": []}
    for n, aid in enumerate(ids):
        x0, y0, yaw = poses[str(k)][aid]
        c, si = math.cos(yaw), math.sin(yaw)
        order = sorted(range(M), key=lambda m: -sc[n, m])
        cpu_paths = []
        for m in order:
            if sc[n, m] < THR:
                continue
            ox = tr[n, m, :, 0].astype(np.float64)
            oy = tr[n, m, :, 1].astype(np.float64)
            cpu_paths.append((float(sc[n, m]), np.stack([ox * c - oy * si + x0, ox * si + oy * c + y0], 1)))
        npaths = nobjs[aid]["paths"]
        summary["objects"] += 1
        summary["paths_node"] += len(npaths)
        summary["paths_cpu"] += len(cpu_paths)
        if len(npaths) != len(cpu_paths):
            summary["path_count_mismatch"] += 1
        od = {"id": aid[:2], "n_node": len(npaths), "n_cpu": len(cpu_paths), "conf_node": [], "conf_cpu": [], "max_xy": []}
        for (cconf, cxy), np_ in zip(cpu_paths, npaths):
            nxy = np.array(np_["xy"][1:])
            dconf = abs(cconf - np_["confidence"])
            dxy = float(np.abs(nxy - cxy).max())
            summary["max_conf_diff"] = max(summary["max_conf_diff"], dconf)
            summary["max_xy_diff_m"] = max(summary["max_xy_diff_m"], dxy)
            od["conf_node"].append(round(np_["confidence"], 5))
            od["conf_cpu"].append(round(cconf, 5))
            od["max_xy"].append(round(dxy, 5))
        fr["objects"].append(od)
    summary["frames"] += 1
    per_frame.append(fr)
print(json.dumps(summary, indent=1))
for fr in per_frame[-2:]:
    print(json.dumps(fr))
json.dump({"summary": summary, "per_frame": per_frame}, open(node_json.replace(".json", f"_vs_cpu_{TD}.json"), "w"), indent=1)
