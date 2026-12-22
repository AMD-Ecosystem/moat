"""Compare the A/B fp16 programs (raw outputs) with CPU ORT fp32 on the same inputs, valid agent rows only,
(three programs: keepstats compiled twice, all once).
usage: ab_compare.py <simpl_dir> <ab_dir> <nf>"""
import json, sys
import numpy as np
d, ab, nf = sys.argv[1], sys.argv[2], int(sys.argv[3])
cpu = np.load(f"{ab}/cpu_raw.npz")
node = json.load(open(f"{d}/node_out_fp16.json"))
for label, od, mode in (("keepstats compile 1", "out", "keepstats"), ("keepstats compile 2", "out2", "keepstats"), ("all (no exclusion)", "out", "all")):
    ds, dt, kept_mism = [], [], 0
    for k in range(nf):
        ids = open(f"{d}/tensors/frame_{k}_ids.txt").read().split(); n = len(ids)
        sc_c, tr_c = cpu[f"sc{k}"], cpu[f"tr{k}"]
        sc = np.fromfile(f"{ab}/{od}/frame_{k}_{mode}_out0.bin", np.float32).reshape(sc_c.shape)
        tr = np.fromfile(f"{ab}/{od}/frame_{k}_{mode}_out1.bin", np.float32).reshape(tr_c.shape)
        ds.append(np.abs(sc[:n] - sc_c[:n]).ravel())
        dt.append(np.abs(tr[:n, :, :, :2] - tr_c[:n, :, :, :2]).max(axis=(2, 3)).ravel())
        kept_mism += int(((sc[:n] >= 0.15) != (sc_c[:n] >= 0.15)).any(axis=1).sum())
        if False:
            nobj = {o["id"]: o for o in node[k]["objects"]}
            for i, aid in enumerate(ids):
                conf = sorted([float(x) for x in sc[i] if x >= 0.15], reverse=True)
                nc = [p["confidence"] for p in nobj[aid]["paths"]]
                if len(conf) != len(nc) or max([abs(a - b) for a, b in zip(conf, nc)] + [0]) > 1e-3:
                    print("keepstats differs from node", k, aid[:2], conf, nc)
    ds, dt = np.concatenate(ds), np.concatenate(dt)
    print(json.dumps({"program": label, "score_max": float(ds.max()), "score_median": float(np.median(ds)),
                      "traj_max_m_all_modes": float(dt.max()), "traj_median_m": float(np.median(dt)),
                      "traj_p99_m": float(np.percentile(dt, 99)), "agents_with_threshold_flip": kept_mism}))
