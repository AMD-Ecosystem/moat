"""Compare apollo node clusters (ap_pubcap npz) with the CPU reference (ap_reference npz).
usage: ap_compare.py <ref.npz> <run.npz> <frame indices published, in order>"""
import sys

import numpy as np

ref = np.load(sys.argv[1])
run = np.load(sys.argv[2])
idx = [int(i) for i in sys.argv[3].split(",")]
for n, k in enumerate(idx):
    if f"s{n}_meta" not in run:
        print(f"seq{n} cloud{k}: NO OUTPUT")
        continue
    a, b = ref[f"f{k}_meta"], run[f"s{n}_meta"]
    print(f"seq{n} cloud{k}: node {len(b)} clusters, ref {len(a)}")
    if len(a) != len(b):
        continue
    for j in range(len(a)):
        pa, pb = ref[f"f{k}_pts{j}"], run[f"s{n}_pts{j}"]
        same_set = None
        if len(pa) == len(pb):
            same_set = np.abs(np.sort(pa.view(np.float32).reshape(-1, 3) if pa.dtype == np.float32 else
                                      pa.astype(np.float32), axis=0) -
                              np.sort(pb.astype(np.float32), axis=0)).max()
        print(f"  #{j} label ref {int(a[j,0])} node {int(b[j,0])} | score ref {a[j,1]:.6f} node {b[j,1]:.6f} "
              f"d {abs(a[j,1]-b[j,1]):.2e} | xyz d {np.abs(a[j,2:5]-b[j,2:5]).max():.2e} | yaw d "
              f"{abs(a[j,5]-b[j,5]):.2e} | pts ref {int(a[j,6])} node {int(b[j,6])}"
              + (f" max|pt d| {same_set:.2e}" if same_set is not None else ""))
