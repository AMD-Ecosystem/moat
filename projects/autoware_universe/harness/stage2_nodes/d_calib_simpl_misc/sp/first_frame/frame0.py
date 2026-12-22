# First head runs of a StreamPETR dump: the state inputs the head read (non-finite and zero
# counts), and its outputs against CPU ONNX Runtime fp32 on the node's own inputs.
# usage: python -I frame0.py <dump dir> <model dir> [frames=2]
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort

dump, mdir = sys.argv[1], sys.argv[2]
nframes = int(sys.argv[3]) if len(sys.argv) > 3 else 2
TRT = {0: np.float32, 1: np.float16, 2: np.int8, 3: np.int32, 4: np.bool_, 5: np.uint8, 8: np.int64}
ONNX_NP = {1: np.float32, 10: np.float16, 11: np.float64, 7: np.int64, 6: np.int32}
MEM = ('pre_memory_embedding', 'pre_memory_reference_point', 'pre_memory_egopose',
       'pre_memory_velo')


def load(frame, phase, name):
    base = f'{dump}/{frame}_pts_head_{phase}_{name}'
    meta = open(base + '.txt').read().split()
    dtype, dims = int(meta[0]), [int(x) for x in meta[2:]]
    return np.fromfile(base + '.bin', TRT[dtype]).reshape(dims)


m = onnx.load(os.path.join(mdir, 'simplify_pts_head_memory.onnx'), load_external_data=False)
ins = {i.name: ONNX_NP[i.type.tensor_type.elem_type] for i in m.graph.input}
outs = [o.name for o in m.graph.output]
so = ort.SessionOptions()
so.intra_op_num_threads = 16
sess = ort.InferenceSession(os.path.join(mdir, 'simplify_pts_head_memory.onnx'), so,
                            providers=['CPUExecutionProvider'])


def rel(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return float('nan')
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


for f in range(nframes):
    feed = {n: load(f, 'pre', n).astype(t) for n, t in ins.items()}
    state = []
    for n in MEM + ('pre_memory_timestamp',):
        x = feed[n].astype(np.float64)
        fin = np.isfinite(x)
        mx = np.abs(x[fin]).max() if fin.any() else float('nan')
        state.append(f'{n} nonfinite {int((~fin).sum())}/{x.size} zero {int((x == 0).sum())} max|x| {mx:.3g}')
    ts = feed['pre_memory_timestamp'].astype(np.float64)
    state.append(f'timestamps distinct {len(np.unique(ts))}')
    print(f'frame {f} inputs: ' + '; '.join(state))
    got = {n: load(f, 'post', n) for n in outs}
    ref = dict(zip(outs, sess.run(outs, feed)))
    line = []
    for n in ('all_cls_scores', 'all_bbox_preds', 'outs_dec', 'post_memory_velo'):
        nonfin = int((~np.isfinite(got[n].astype(np.float64))).sum())
        s = f'{n} nonfinite {nonfin} vs-own-inputs {rel(got[n], ref[n]):.2e}'
        line.append(s)
    print(f'frame {f} outputs: ' + '; '.join(line))
