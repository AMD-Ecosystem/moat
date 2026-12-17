# Compare the StreamPETR node's own model calls (tensors dumped by the scratch dump variant of
# lib/network/network.cpp) with CPU ONNX Runtime on the same inputs, frame by frame; then decode
# the node's head outputs and ONNX Runtime's with a numpy copy of generate_boxes3d_kernel and
# compare both with the DetectedObjects the node published.
# usage: python -I cmp_ort.py <dump dir> <model dir> <published.json> <params: thr,... yawthr,...>
import glob
import json
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort

dump, mdir, pub_json = sys.argv[1:4]
thr = np.array([float(x) for x in sys.argv[4].split(',')], np.float32)
yaw_thr = np.array([float(x) for x in sys.argv[5].split(',')], np.float32)
rng = np.array([-61.2, -61.2, -10.0, 61.2, 61.2, 10.0], np.float32)
TRT = {0: np.float32, 1: np.float16, 2: np.int8, 3: np.int32, 4: np.bool_, 5: np.uint8,
       8: np.int64}
ONNX_NP = {1: np.float32, 10: np.float16, 11: np.float64, 7: np.int64, 6: np.int32}
MODELS = {'pos_embed': 'simplify_position_embedding.onnx',
          'backbone': 'simplify_extract_img_feat.onnx',
          'pts_head': 'simplify_pts_head_memory.onnx'}


def load(frame, net, phase, name):
    base = f'{dump}/{frame}_{net}_{phase}_{name}'
    meta = open(base + '.txt').read().split()
    dtype, iomode, dims = int(meta[0]), int(meta[1]), [int(x) for x in meta[2:]]
    return np.fromfile(base + '.bin', TRT[dtype]).reshape(dims), iomode


sessions, io = {}, {}
for net, f in MODELS.items():
    m = onnx.load(os.path.join(mdir, f), load_external_data=False)
    io[net] = ({i.name: ONNX_NP[i.type.tensor_type.elem_type] for i in m.graph.input},
               {o.name: ONNX_NP[o.type.tensor_type.elem_type] for o in m.graph.output})
    so = ort.SessionOptions()
    so.intra_op_num_threads = 16
    sessions[net] = ort.InferenceSession(os.path.join(mdir, f), so,
                                         providers=['CPUExecutionProvider'])


def rel(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


def run(frame, net, in_phase, out_phase):
    ins, outs = io[net]
    feed = {n: load(frame, net, in_phase, n)[0].astype(t) for n, t in ins.items()}
    ref = dict(zip(outs, sessions[net].run(list(outs), feed)))
    got = {n: load(frame, net, out_phase, n)[0] for n in outs}
    return got, ref


def sig(x):
    return np.where(x > 8, 1.0, np.where(x < -8, 0.0, 1.0 / (1.0 + np.exp(-x)))).astype(np.float32)


def decode(cls, box):
    # cls: [num_classes, num_proposals] class-major as the kernel indexes it; box: [10, P]
    nc = len(thr)
    cls = cls.reshape(-1)[-nc * 5400:].reshape(nc, -1) if cls.size != nc * 5400 else \
        cls.reshape(nc, -1)
    box = box.reshape(-1)[-10 * cls.shape[1]:].reshape(10, -1) if box.size != 10 * cls.shape[1] \
        else box.reshape(10, -1)
    s = sig(cls)
    lab = s.argmax(0)
    sc = s.max(0)
    keep = sc > thr[lab]
    ys, yc = box[6], box[7]
    sc = np.where(np.sqrt(ys * ys + yc * yc) >= yaw_thr[lab], sc, 0.0)
    for k, row in enumerate((0, 1, 2)):
        sc = np.where((box[row] > rng[k + 3]) | (box[row] < rng[k]), 0.0, sc)
    keep &= sc > thr[lab]
    idx = np.nonzero(keep)[0]
    order = idx[np.argsort(-sc[idx], kind='stable')]
    return [dict(label=int(lab[i]), score=float(sc[i]), pos=box[:3, i].tolist(),
                 dims=np.exp(box[3:6, i]).tolist(), yaw=float(np.arctan2(ys[i], yc[i])))
            for i in order]


frames = sorted({int(os.path.basename(p).split('_')[0]) for p in glob.glob(f'{dump}/*_pts_head_post_*.bin')})
print(f'frames dumped: {len(frames)}')
worst = {}
dec_node, dec_ref = [], []
for f in frames:
    if os.path.exists(f'{dump}/{f}_pos_embed_post_pos_embed.bin'):
        got, ref = run(f, 'pos_embed', 'post', 'post')
        print(f'frame {f} pos_embed: ' + ', '.join(f'{n} {rel(got[n], ref[n]):.2e}' for n in ref))
    got, ref = run(f, 'backbone', 'post', 'post')
    worst['img_feats'] = max(worst.get('img_feats', 0), rel(got['img_feats'], ref['img_feats']))
    got, ref = run(f, 'pts_head', 'pre', 'post')
    for n in ref:
        worst[n] = max(worst.get(n, 0), rel(got[n], ref[n]))
    for n in ('post_memory_embedding', 'post_memory_reference_point', 'post_memory_velo'):
        a = got[n].reshape(got[n].shape[1], -1).astype(np.float64)
        b = ref[n].reshape(ref[n].shape[1], -1).astype(np.float64)
        same = int((np.abs(a - b).max(1) <= 1e-3 * max(np.abs(b).max(), 1e-30)).sum())
        d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
        near = float(np.sqrt(np.maximum(d2.min(1), 0)).max() / max(np.abs(b).max(), 1e-30))
        worst[n + ' rows in place'] = min(worst.get(n + ' rows in place', 1 << 30), same)
        worst[n + ' nearest-row'] = max(worst.get(n + ' nearest-row', 0), near)
    dec_node.append(decode(got['all_cls_scores'], got['all_bbox_preds']))
    dec_ref.append(decode(ref['all_cls_scores'], ref['all_bbox_preds']))
    print(f'frame {f}: cls {rel(got["all_cls_scores"], ref["all_cls_scores"]):.2e} '
          f'bbox {rel(got["all_bbox_preds"], ref["all_bbox_preds"]):.2e} '
          f'post_memory_timestamp {rel(got["post_memory_timestamp"], ref["post_memory_timestamp"]):.2e} '
          f'boxes node {len(dec_node[-1])} cpu {len(dec_ref[-1])}', flush=True)
print('worst over frames (relative error max|d|/max|ref|; rows in place = min count of 1280): ' +
      ', '.join(f'{n} {v:.2e}' if isinstance(v, float) else f'{n} {v}' for n, v in worst.items()))
print('head output shapes: ' + ', '.join(f'{n} {list(load(frames[0], "pts_head", "post", n)[0].shape)}'
                                         for n in io['pts_head'][1]))

pub = json.load(open(pub_json))
print(f'published messages: {len(pub)}, dumped frames: {len(frames)}')
# the node publishes one message per inference, in order; align from the end
n = min(len(pub), len(frames))
pub, dn, dr = pub[-n:], dec_node[-n:], dec_ref[-n:]
mx = {'node_pos': 0.0, 'node_score': 0.0, 'cpu_pos': 0.0, 'cpu_score': 0.0}
count_eq_node = count_eq_cpu = 0
for p, a, b in zip(pub, dn, dr):
    objs = sorted(p['objects'], key=lambda o: -o['score'])
    count_eq_node += len(objs) == len(a)
    count_eq_cpu += len(objs) == len(b)
    for tag, dec in (('node', a), ('cpu', b)):
        for o in objs:
            if not dec:
                break
            d = min(dec, key=lambda c: np.hypot(c['pos'][0] - o['pos'][0], c['pos'][1] - o['pos'][1]))
            mx[f'{tag}_pos'] = max(mx[f'{tag}_pos'], float(np.abs(np.array(d['pos']) - o['pos']).max()))
            mx[f'{tag}_score'] = max(mx[f'{tag}_score'], abs(d['score'] - o['score']))
print(f'messages whose object count equals the decode of the node tensors: {count_eq_node}/{n}; '
      f'of CPU ONNX Runtime: {count_eq_cpu}/{n}')
print('published objects vs nearest decoded box, max |d|: ' +
      ', '.join(f'{k} {v:.2e}' for k, v in mx.items()))
print('objects per message (published / node decode / CPU decode): ' +
      ' '.join(f'{len(p["objects"])}/{len(a)}/{len(b)}' for p, a, b in zip(pub, dn, dr)))
# detection-level agreement: a published object matches when the CPU decode has a box of the same
# label within 0.1 m (3D center distance); reported both ways
tot = hit = tot_c = hit_c = 0
for p, b in zip(pub, dr):
    P = [(o['label'], np.array(o['pos'])) for o in p['objects']]
    labmap = {1: 0, 2: 1, 3: 2, 6: 3, 7: 4}
    C = [(c['label'], np.array(c['pos'])) for c in b]
    for l, x in P:
        tot += 1
        hit += any(labmap.get(l, -1) == cl and np.linalg.norm(cx - x) < 0.1 for cl, cx in C)
    for cl, cx in C:
        tot_c += 1
        hit_c += any(labmap.get(l, -1) == cl and np.linalg.norm(cx - x) < 0.1 for l, x in P)
print(f'published objects with a same-class CPU box within 0.1 m: {hit}/{tot}; CPU boxes with a published one: {hit_c}/{tot_c}')
