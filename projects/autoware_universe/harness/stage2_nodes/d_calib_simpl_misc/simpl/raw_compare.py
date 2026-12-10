"""(1) GPU (TrtSimpl/MIGraphX, simpl_infer_bin) raw outputs vs CPU ORT on identical dumped tensors;
(2) GPU-direct outputs post-processed vs the node's published PredictedObjects (checks that the
node's inputs equal the offline replica's). usage: raw_compare.py <simpl_dir> <onnx> <prec> <node_out.json> <nf>"""
import json, math, sys
import numpy as np
import onnxruntime as ort
d, onnx, prec, nj, nf = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
s = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
node = json.load(open(nj)); poses = json.load(open(f"{d}/in/poses.json"))
r = {"max_score_abs": 0.0, "max_traj_abs_m": 0.0, "max_traj_abs_valid_agents_m": 0.0, "argmax_mode_agree": 0, "agents": 0,
     "node_vs_gpu_direct_max_conf": 0.0, "node_vs_gpu_direct_max_xy": 0.0, "node_vs_gpu_direct_path_count_mismatch": 0}
for k in range(nf):
    t = f"{d}/tensors/frame_{k}"
    a = np.fromfile(t + "_actor.bin", np.float32).reshape(50, 12, 8)
    l = np.fromfile(t + "_lane.bin", np.float32).reshape(300, 10, 4)
    p = np.fromfile(t + "_rpe.bin", np.float32).reshape(350, 350, 5)
    cs, ct = s.run(None, {"actor": a, "lane": l, "rpe": p})
    gs = np.fromfile(f"{t}_gpu_{prec}_scores.bin", np.float32).reshape(50, 6)
    gt = np.fromfile(f"{t}_gpu_{prec}_trajs.bin", np.float32).reshape(50, 6, 80, 4)
    ids = open(t + "_ids.txt").read().split(); n = len(ids)
    r["max_score_abs"] = max(r["max_score_abs"], float(np.abs(cs[:n] - gs[:n]).max()))
    r["max_traj_abs_valid_agents_m"] = max(r["max_traj_abs_valid_agents_m"], float(np.abs(ct[:n, :, :, :2] - gt[:n, :, :, :2]).max()))
    r["max_traj_abs_m"] = max(r["max_traj_abs_m"], float(np.abs(ct[..., :2] - gt[..., :2]).max()))
    r["argmax_mode_agree"] += int((cs[:n].argmax(1) == gs[:n].argmax(1)).sum()); r["agents"] += n
    nobj = {o["id"]: o for o in node[k]["objects"]}
    for i, aid in enumerate(ids):
        x0, y0, yaw = poses[str(k)][aid]; c, si = math.cos(yaw), math.sin(yaw)
        order = sorted(range(6), key=lambda m: -gs[i, m])
        paths = [(float(gs[i, m]), np.stack([gt[i, m, :, 0].astype(np.float64) * c - gt[i, m, :, 1] * si + x0,
                                               gt[i, m, :, 0].astype(np.float64) * si + gt[i, m, :, 1] * c + y0], 1))
                 for m in order if gs[i, m] >= 0.15]
        np_ = nobj[aid]["paths"]
        if len(np_) != len(paths): r["node_vs_gpu_direct_path_count_mismatch"] += 1
        for (cf, xy), q in zip(paths, np_):
            r["node_vs_gpu_direct_max_conf"] = max(r["node_vs_gpu_direct_max_conf"], abs(cf - q["confidence"]))
            r["node_vs_gpu_direct_max_xy"] = max(r["node_vs_gpu_direct_max_xy"], float(np.abs(np.array(q["xy"][1:]) - xy).max()))
print(json.dumps(r, indent=1))
