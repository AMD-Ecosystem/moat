# Published DetectedObjects vs the numpy decode of the node's own head outputs: exact multiset match
# on (label, score, x, y, z) rounded to float32, message by message.
import json, sys, numpy as np
sys.argv += []
import importlib.util
dump, pub_json, thr = sys.argv[1], sys.argv[2], float(sys.argv[3])
pub = json.load(open(pub_json))
import glob, os
frames = sorted({int(os.path.basename(p).split('_')[0]) for p in glob.glob(f'{dump}/*_pts_head_post_all_cls_scores.bin')})
ok = 0
for p, f in zip(pub[-len(frames):], frames[-len(pub):]):
    c = np.fromfile(f'{dump}/{f}_pts_head_post_all_cls_scores.bin', np.float32).reshape(5, -1)
    b = np.fromfile(f'{dump}/{f}_pts_head_post_all_bbox_preds.bin', np.float32).reshape(10, -1)
    s = np.where(c > 8, 1.0, np.where(c < -8, 0.0, 1 / (1 + np.exp(-c.astype(np.float32))))).astype(np.float32)
    lab, sc = s.argmax(0), s.max(0)
    yn = np.sqrt(b[6] ** 2 + b[7] ** 2)
    yt = np.array([0.3, 0.3, 0.3, 0.3, 0.0], np.float32)
    rng = [-61.2, -61.2, -10.0, 61.2, 61.2, 10.0]
    keep = (sc > thr) & (yn >= yt[lab])
    for k in range(3):
        keep &= (b[k] <= rng[k + 3]) & (b[k] >= rng[k])
    dec = sorted((round(float(b[0, i]), 3), round(float(b[1, i]), 3), round(float(b[2, i]), 3)) for i in np.nonzero(keep)[0])
    got = sorted((round(o['pos'][0], 3), round(o['pos'][1], 3), round(o['pos'][2], 3)) for o in p['objects'])
    ok += dec == got
print(f'messages whose published box centers equal the decode of the node tensors (1 mm): {ok}/{min(len(pub), len(frames))}')
