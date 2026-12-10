"""Partial self-check of probe 2 (no full kernel model): for vx 0 the output must be an ordered
subsequence of the input stably sorted by ring and transformed by the static TF (float32);
for vx 10 report the undistortion displacement against that, which should grow with time in
the scan (up to about vx * 0.1 s = 1 m) and be 0 for the first points.
usage: python3 check_p2.py out/p2_preproc_<v>.npz"""
import math
import sys
import numpy as np
d = np.load(sys.argv[1])
DT = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', 'u1'),
               ('return_type', 'u1'), ('channel', '<u2'), ('azimuth', '<f4'),
               ('elevation', '<f4'), ('distance', '<f4'), ('time_stamp', '<u4')])
ODT = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', 'u1'),
                ('return_type', 'u1'), ('channel', '<u2')])
inp = np.frombuffer(d['input'].tobytes(), DT)
order = np.argsort(inp['channel'], kind='stable')
s = inp[order]
c, sn = np.float32(math.cos(0.02)), np.float32(math.sin(0.02))
tx = (c * s['x'] - sn * s['y'] + np.float32(0.5)).astype(np.float32)
ty = (sn * s['x'] + c * s['y']).astype(np.float32)
tz = (s['z'] + np.float32(1.8)).astype(np.float32)
T = np.stack([tx, ty, tz], 1)
tsec = s['time_stamp'].astype(np.float64) * 1e-9
# kinematic bound for vx 10 m/s, yaw rate 0.1 rad/s: |shift| <= v t + w t r + 2 cm
tol = 10.0 * tsec + 0.1 * tsec * s['distance'].astype(np.float64) + 0.02
for case in ['vx0', 'vx10']:
    o = np.frombuffer(d[case + '_raw'].tobytes(), ODT)
    O = np.stack([o['x'], o['y'], o['z']], 1)
    # ordered subsequence match on (channel, intensity), then distance
    j = 0; idx = []
    for k in range(len(o)):
        while j < len(s) and not (s['channel'][j] == o['channel'][k] and s['intensity'][j] == o['intensity'][k]
                                  and (case != 'vx0' or np.abs(T[j] - O[k]).max() < 1e-3)
                                  and (case == 'vx0' or np.abs(T[j] - O[k]).max() < tol[j])):
            j += 1
        if j == len(s):
            break
        idx.append(j); j += 1
    idx = np.array(idx)
    if len(idx) != len(o):
        print(f'{case}: only {len(idx)} of {len(o)} outputs matched in order'); continue
    err = np.abs(T[idx] - O).max(1)
    ts = s['time_stamp'][idx]
    if case == 'vx0':
        print(f'{case}: all {len(o)} outputs are an ordered subsequence of the ring-sorted, transformed input; max abs error {err.max():.3g} m')
    else:
        early = err[ts < 5_000_000].max(); late = err[ts > 95_000_000].max()
        print(f'{case}: all {len(o)} outputs matched in order; displacement vs static transform: first 5 ms max {early:.3f} m, last 5 ms max {late:.3f} m, overall max {err.max():.3f} m')
