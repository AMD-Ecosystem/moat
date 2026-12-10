"""Compare baseline (fc) and rework (s1) outputs of one probe: every array key, byte for byte.
usage: python3 compare.py out/<probe>_fc.npz out/<probe>_s1.npz"""
import sys
import numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
ka, kb = set(a.files), set(b.files)
bad = 0
if ka != kb:
    print('key sets differ:', sorted(ka ^ kb)); bad += 1
for k in sorted(ka & kb):
    x, y = a[k], b[k]
    same = x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
    if not same:
        bad += 1
        print(f'DIFF {k}: {x.shape} vs {y.shape}')
print(f'{len(ka & kb)} arrays compared, {bad} differ ->', 'BYTE-IDENTICAL' if bad == 0 else 'DIFFERENT')
sys.exit(1 if bad else 0)
