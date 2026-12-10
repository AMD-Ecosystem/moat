import numpy as np
DT = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', 'u1'),
               ('return_type', 'u1'), ('channel', '<u2')])
SEEDS = [3, 11, 29]


def scene(seed):
    rng = np.random.default_rng(seed)
    nr, na, h = 64, 1200, 1.9
    elev = np.deg2rad(np.linspace(-24.0, 14.0, nr))
    az = np.arange(na) * (2 * np.pi / na) + rng.uniform(0, 2 * np.pi / na)
    A, E = np.meshgrid(az, elev, indexing='ij')
    ch = np.broadcast_to(np.arange(nr), A.shape)
    wall = 25.0 + 10.0 * np.sin(3 * A) + rng.uniform(-0.5, 0.5)
    r = wall / np.cos(E)
    down = E < -1e-3
    rg = np.where(down, h / np.tan(-np.where(down, E, -1.0)), np.inf)
    r = np.minimum(r, rg)
    r = r + rng.normal(0, 0.02, r.shape)
    keep = rng.random(r.shape) > 0.05  # dropouts
    x = (r * np.cos(E) * np.cos(A))[keep]
    y = (r * np.cos(E) * np.sin(A))[keep]
    z = (r * np.sin(E))[keep]
    c = ch[keep]
    n = x.size
    inten = rng.integers(10, 200, n)
    rt = np.where(rng.random(n) < 0.1, 2, 1)
    # scattered noise: rain/dust-like, low intensity, mixed return types
    m = 8000
    nr_ = rng.uniform(0.6, 30.0, m)
    naz = rng.uniform(0, 2 * np.pi, m)
    nel = rng.uniform(-0.3, 0.25, m)
    nx = nr_ * np.cos(nel) * np.cos(naz)
    ny = nr_ * np.cos(nel) * np.sin(naz)
    nz = nr_ * np.sin(nel)
    arr = np.zeros(n + m, DT)
    arr['x'] = np.concatenate([x, nx])
    arr['y'] = np.concatenate([y, ny])
    arr['z'] = np.concatenate([z, nz])
    arr['intensity'] = np.concatenate([inten, rng.integers(0, 6, m)])
    arr['return_type'] = np.concatenate([rt, rng.choice([1, 2, 3, 6], m)])
    arr['channel'] = np.concatenate([c, rng.integers(0, nr, m)])
    return arr[rng.permutation(arr.size)]


