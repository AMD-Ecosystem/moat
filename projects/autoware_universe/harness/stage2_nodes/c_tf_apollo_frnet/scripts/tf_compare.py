"""Compare node DetectedObjects (tf_pubcap json) with the CPU reference (tf_reference json) and
with the synthetic ground truth. usage: tf_compare.py <ref.json> <cars.json> <run.json> [run2.json]"""
import json
import math
import sys


def yawdiff(a, b):
    d = (a - b) % math.pi  # boxes are symmetric under yaw+pi for BEV comparison
    return min(d, math.pi - d)


def match(A, B):
    out = []
    used = set()
    for a in A:
        best = min(((math.hypot(a["x"] - b["x"], a["y"] - b["y"]), j) for j, b in enumerate(B)
                    if j not in used), default=None)
        if best is None:
            out.append((a, None))
            continue
        used.add(best[1])
        out.append((a, B[best[1]]))
    return out, len(B) - len(used)


ref = {int(k): v for k, v in json.load(open(sys.argv[1])).items()}
cars = json.load(open(sys.argv[2]))
runs = [json.load(open(p)) for p in sys.argv[3:]]
for ri, run in enumerate(runs):
    for fr in run:
        objs = fr["objects"]
        if objs is None:
            print(f"run{ri} seq{fr['seq']} cloud{fr['cloud']}: NO OUTPUT")
            continue
        r = ref[fr["cloud"]]
        pairs, extra = match(r, objs)
        md = dict(score=0, pos=0, z=0, dim=0, yaw=0)
        lab_mis = 0
        missing = 0
        for a, b in pairs:
            if b is None:
                missing += 1
                continue
            lab_mis += a["label"] != b["label"]
            md["score"] = max(md["score"], abs(a["score"] - b["score"]))
            md["pos"] = max(md["pos"], math.hypot(a["x"] - b["x"], a["y"] - b["y"]))
            md["z"] = max(md["z"], abs(a["z"] - b["z"]))
            md["dim"] = max(md["dim"], *(abs(a[k] - b[k]) for k in ("length", "width", "height")))
            md["yaw"] = max(md["yaw"], yawdiff(a["yaw"], b["yaw"]))
        gt, _ = match(cars, objs)
        gtd = max((math.hypot(c["x"] - b["x"], c["y"] - b["y"]) for c, b in gt if b), default=-1)
        print(f"run{ri} seq{fr['seq']} cloud{fr['cloud']}: node {len(objs)} ref {len(r)} missing {missing} "
              f"extra {extra} label_mismatch {lab_mis} | max |d| score {md['score']:.2e} xy {md['pos']:.2e} m "
              f"z {md['z']:.2e} dims {md['dim']:.2e} yaw {md['yaw']:.2e} | max xy to synthetic car {gtd:.2f} m "
              f"| labels {sorted(o['label'] for o in objs)}")
