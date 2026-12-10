import numpy as np
DT = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', 'u1'),
               ('return_type', 'u1'), ('channel', '<u2'), ('azimuth', '<f4'),
               ('elevation', '<f4'), ('distance', '<f4'), ('time_stamp', '<u4')])
NR, NA = 32, 1800
SCAN_NS = 100_000_000
H = 1.8
CROP = dict(min_x=-1.5, min_y=-1.2, min_z=-0.5, max_x=4.5, max_y=1.2, max_z=2.5)


def scene(seed=7):
    rng = np.random.default_rng(seed)
    elev = np.deg2rad(np.linspace(-25.0, 5.0, NR))
    az = np.arange(NA) * (2 * np.pi / NA)
    A, E = np.meshgrid(az, elev, indexing='ij')  # scan order: azimuth major, rings inner
    ch = np.broadcast_to(np.arange(NR), A.shape)
    r = np.full(A.shape, 40.0)
    down = E < -1e-3
    rg = np.where(down, H / np.tan(-np.where(down, E, -1.0)), np.inf)
    r = np.minimum(r / np.cos(E), rg)  # wall at 40 m horizontal or ground
    # box obstacle: 8..10 m ahead-left, azimuth 20..35 deg, height up to 1.5 m above ground
    box = (A > np.deg2rad(20)) & (A < np.deg2rad(35))
    rb = 8.0 / np.cos(A - np.deg2rad(27.5))
    zb = H + rb * np.tan(E)
    hit = box & (zb > 0.0) & (zb < 1.5 + 0.0) & (rb < r)
    r = np.where(hit, rb / np.cos(E), r)
    r = r + rng.normal(0, 0.01, r.shape)
    # isolated outliers (0.5 %) and self-hits on the two lowest rings (2 %)
    out = rng.random(r.shape) < 0.005
    r = np.where(out, rng.uniform(1.0, 30.0, r.shape), r)
    selfhit = (ch <= 1) & (rng.random(r.shape) < 0.02)
    r = np.where(selfhit, rng.uniform(0.6, 1.4, r.shape), r)
    x = r * np.cos(E) * np.cos(A)
    y = r * np.cos(E) * np.sin(A)
    z = r * np.sin(E)
    arr = np.zeros(NA * NR, DT)
    arr['x'], arr['y'], arr['z'] = x.ravel(), y.ravel(), z.ravel()
    arr['intensity'] = rng.integers(0, 256, arr.size)
    arr['return_type'] = 1
    arr['channel'] = ch.ravel()
    arr['azimuth'] = A.ravel()
    arr['elevation'] = E.ravel()
    arr['distance'] = r.ravel()
    ts = (np.arange(NA) * (SCAN_NS // NA)).astype(np.uint32)
    arr['time_stamp'] = np.repeat(ts, NR)
    return arr


