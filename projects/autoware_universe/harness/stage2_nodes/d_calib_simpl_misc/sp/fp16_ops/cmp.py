import sys, numpy as np
O = sys.argv[1]
r = {}
for n in ('all_cls_scores', 'all_bbox_preds', 'outs_dec', 'post_memory_timestamp'):
    ref = np.load(f'/var/lib/jenkins/fleet/jobs/mi300c-20261216-165237-fix4-autoware-universe-prompt/w/fx/ref/{n}.npy').astype(np.float64)
    got = np.fromfile(f'{O}/{n}.f32', np.float32).astype(np.float64).reshape(ref.shape)
    r[n] = np.abs(got - ref).max() / np.abs(ref).max()
ref = np.load('/var/lib/jenkins/fleet/jobs/mi300c-20261216-165237-fix4-autoware-universe-prompt/w/fx/ref/all_cls_scores.npy').reshape(5, -1)
got = np.fromfile(f'{O}/all_cls_scores.f32', np.float32).reshape(5, -1)
sg = lambda x: 1 / (1 + np.exp(-x))
print('   ' + ', '.join(f'{k} {v:.2e}' for k, v in r.items()) +
      f'; frame-0 proposals over 0.03: gpu {(sg(got).max(0) > 0.03).sum()} cpu {(sg(ref).max(0) > 0.03).sum()}; same argmax class {(got.argmax(0) == ref.argmax(0)).mean():.3f}')
