"""CPU ONNX Runtime reference for calibration_status_classifier on the package's recorded
preprocessed input tensors (input_data_{calibrated,miscalibrated}.dat.gz, 1x5x1860x2880 fp32),
the tensors test_preprocessing checks the GPU preprocessing against.
usage: cpu_ref.py <onnx> <sample_dir> <out_json>"""
import gzip
import json
import sys

import numpy as np
import onnxruntime as ort

onnx, d, out = sys.argv[1:4]
so = ort.SessionOptions()
so.intra_op_num_threads = 32
s = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"])
print([(i.name, i.shape) for i in s.get_inputs()], [(o.name, o.shape) for o in s.get_outputs()])
res = {}
for which in ("calibrated", "miscalibrated"):
    x = np.frombuffer(gzip.open(f"{d}/input_data_{which}.dat.gz").read(), np.float32).reshape(1, 5, 1860, 2880)
    y = s.run(None, {"input": x})[0]
    res[which] = {"miscalibration_confidence": float(y[0, 0]), "calibration_confidence": float(y[0, 1])}
    print(which, res[which], flush=True)
json.dump(res, open(out, "w"), indent=1)
