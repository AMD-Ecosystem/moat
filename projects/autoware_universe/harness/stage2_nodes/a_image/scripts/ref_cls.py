"""CPU ORT on pre_cls.py input + upstream argmax decode; compares with node JSON.
usage: ref_cls.py <onnx> <input.npy> <labels.txt> <node.json> <rois.json>"""
import json, sys
import numpy as np
import onnxruntime as ort
onnx, xin, lab, nj, rj = sys.argv[1:6]
X = np.load(xin)
s = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
B = s.get_inputs()[0].shape[0]
outs = np.concatenate([s.run(None, {s.get_inputs()[0].name: X[i:i + B]})[0] for i in range(0, len(X), B)])
labels = [l.strip() for l in open(lab)]
rois = json.load(open(rj))
node = json.load(open(nj))["results"]
COL = {"red": 1, "yellow": 2, "green": 3, "white": 4}
print("output row sums (softmax check):", np.round(outs.sum(1)[:len(rois)], 4))
maxerr = 0.0; agree = 0
for k, run in enumerate(node):
    for i, r in enumerate(rois):
        cls = int(np.argmax(outs[i])); conf = float(outs[i, cls])
        sig = run[i]; e0 = sig["elements"][0]
        ref_col = COL.get(labels[cls].split(",")[0].split("-")[0], None)
        d = abs(e0["confidence"] - conf); maxerr = max(maxerr, d)
        ok = (e0["color"] == ref_col or labels[cls] not in COL) and abs(d) < 1e-2
        agree += ok
        if k == 0:
            print(f"roi {r['id']} truth={r.get('truth')} ref={labels[cls]} conf={conf:.6f} node color={e0['color']} shape={e0['shape']} conf={e0['confidence']:.6f} n_elem={len(sig['elements'])} |dconf|={d:.2e}")
print(f"node outputs compared: {len(node)} x {len(rois)}; agree {agree}; max |conf diff| {maxerr:.3e}")
# run-to-run determinism
same = all(json.dumps(node[0]) == json.dumps(x) for x in node)
print("node outputs identical across runs:", same)
