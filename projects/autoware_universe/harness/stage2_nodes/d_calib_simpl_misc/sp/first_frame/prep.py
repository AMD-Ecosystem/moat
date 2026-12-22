# Frame-0 head inputs of a dump -> <fx>/in/<name>.bin (float32), CPU ORT fp32 reference -> <fx>/ref
import os, sys, numpy as np, onnx, onnxruntime as ort
dump, model, fx = sys.argv[1:4]
m = onnx.load(model, load_external_data=False)
ins = [i.name for i in m.graph.input]; outs = [o.name for o in m.graph.output]
os.makedirs(fx + '/in', exist_ok=True); os.makedirs(fx + '/ref', exist_ok=True)
feed = {}
for n in ins:
    meta = open(f'{dump}/0_pts_head_pre_{n}.txt').read().split()
    assert meta[0] == '0', (n, meta)
    feed[n] = np.fromfile(f'{dump}/0_pts_head_pre_{n}.bin', np.float32).reshape([int(x) for x in meta[2:]])
    feed[n].tofile(f'{fx}/in/{n}.bin')
s = ort.InferenceSession(model, providers=['CPUExecutionProvider'])
for n, v in zip(outs, s.run(outs, feed)):
    np.save(f'{fx}/ref/{n}.npy', v)
print('inputs', len(ins), 'outputs', len(outs))
