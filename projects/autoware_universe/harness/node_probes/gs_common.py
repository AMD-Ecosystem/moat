"""Ground-segmentation scene loading and checking (scenes from `gs_fixed dump <seed>`)."""
import numpy as np
import probelib as pl

DT = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', 'u1'),
               ('return_type', 'u1'), ('channel', '<u2')])


def load_scene(seed):
    raw = open(f'out/gs/scene_{seed}.bin', 'rb').read()
    n = len(raw) // 17
    pts = np.frombuffer(raw[:16 * n], DT).copy()
    lab = np.frombuffer(raw[16 * n:], np.int8).copy()
    return pts, lab


def keyset(arr):
    v = np.ascontiguousarray(np.stack([arr['x'], arr['y'], arr['z']], 1).astype('<f4')).view(np.dtype((np.void, 12))).ravel()
    return [bytes(b) for b in v]


def check(seed, pts, lab, ground_msg, ng_msg):
    g, ng = pl.cloud_to_np(ground_msg), pl.cloud_to_np(ng_msg)
    kp = keyset(pts)
    ref_g = {k for k, l in zip(kp, lab) if l == 1}
    ref_ng = {k for k, l in zip(kp, lab) if l == 0}
    kg, kng = keyset(g), keyset(ng)
    sg, sng = set(kg), set(kng)
    dup = (len(kg) - len(sg)) + (len(kng) - len(sng))
    ok = sg == ref_g and sng == ref_ng and dup == 0
    line = (f'seed {seed}: input {len(pts)}; ref ground {len(ref_g)} non-ground {len(ref_ng)} '
            f'box-filtered {int((lab == -1).sum())}; node ground {len(g)} non-ground {len(ng)}; '
            f'ground-only-node {len(sg - ref_g)} ground-only-ref {len(ref_g - sg)} '
            f'ng-only-node {len(sng - ref_ng)} ng-only-ref {len(ref_ng - sng)} dup {dup} -> '
            f'{"EXACT" if ok else "MISMATCH"}')
    return ok, line
