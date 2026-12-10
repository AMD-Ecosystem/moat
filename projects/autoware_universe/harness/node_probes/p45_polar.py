"""Probes 4 and 5: cuda_polar_voxel_{noise,outlier}_filter_node vs the upstream CPU node.

--filter noise   -> cuda_polar_voxel_noise_filter_node   vs polar_voxel_noise_filter_node
--filter outlier -> cuda_polar_voxel_outlier_filter_node vs polar_voxel_outlier_filter_node
Both nodes run at once with the shipped parameter file of autoware_pointcloud_preprocessor (the
file the CUDA node's own launch file loads), on the same input. Scenes are XYZIRC, one frame per
seed (3, 11, 29): 64 rings x 1200 azimuths of ground/walls/box (intensity 10..200, 10 % secondary
returns), plus 8,000 scattered low-intensity noise points. Compared as point sets (exact bytes).
"""
import argparse
import os

import numpy as np
import rclpy
from sensor_msgs.msg import PointCloud2

import probelib as pl

ap = argparse.ArgumentParser()
ap.add_argument('--variant', required=True)
ap.add_argument('--domain', type=int, required=True)
ap.add_argument('--filter', choices=['noise', 'outlier'], required=True)
a = ap.parse_args()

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


def as_set(o):
    b = np.ascontiguousarray(o[['x', 'y', 'z', 'intensity', 'return_type', 'channel']]).view(
        np.dtype((np.void, 16))).ravel()
    return set(bytes(v) for v in b)


exe = {'noise': ('cuda_polar_voxel_noise_filter_node', 'polar_voxel_noise_filter_node',
                 'polar_voxel_noise_filter_node.param.yaml'),
       'outlier': ('cuda_polar_voxel_outlier_filter_node', 'polar_voxel_outlier_filter_node',
                   'polar_voxel_outlier_filter_node.param.yaml')}[a.filter]
tag = f'p{4 if a.filter == "noise" else 5}_{a.filter}'
pl.set_domain(a.domain)
pl.pidfile(f'logs/{tag}_{a.variant}.pids')
cfg = os.popen('ros2 pkg prefix autoware_pointcloud_preprocessor').read().strip() + \
    '/share/autoware_pointcloud_preprocessor/config/' + exe[2]
gremap = {'~/input/pointcloud': '/p45/in', '~/output/pointcloud': '/p45/gpu_out'}
if a.filter == 'noise':  # as in the package launch file
    gremap.update({'~/input/pointcloud/cuda': '/p45/in/cuda/dummy',
                   '~/output/pointcloud/cuda': '/p45/gpu_out/cuda/dummy'})
pl.launch(f'ros2 run autoware_cuda_pointcloud_preprocessor {exe[0]} --ros-args --params-file {cfg} '
          + pl.remaps(gremap), f'logs/{tag}_{a.variant}_gpu.log')
pl.launch(f'ros2 run autoware_pointcloud_preprocessor {exe[1]} --ros-args -r __node:=cpu_filter '
          f'--params-file {cfg} ' + pl.remaps({'input': '/p45/in', 'output': '/p45/cpu_out'}),
          f'logs/{tag}_{a.variant}_cpu.log')

rclpy.init()
node = rclpy.create_node('p45_probe')
pub = node.create_publisher(PointCloud2, '/p45/in', pl.sensor_qos())
gcol = pl.Collector(node, '/p45/gpu_out', PointCloud2, pl.sensor_qos(10))
ccol = pl.Collector(node, '/p45/cpu_out', PointCloud2, pl.sensor_qos(10))
if not pl.spin_until(node, lambda: pub.get_subscription_count() >= 2 and
                     node.count_publishers('/p45/gpu_out') > 0 and
                     node.count_publishers('/p45/cpu_out') > 0, 40):
    pl.die(f'discovery timed out: subs={pub.get_subscription_count()}')
pl.spin_until(node, lambda: False, 2.0)

res = {}
rc = 0
stamp = node.get_clock().now().nanoseconds
for seed in SEEDS:
    arr = scene(seed)
    stamp += 100_000_000
    gcol.msgs.clear()
    ccol.msgs.clear()
    pub.publish(pl.make_cloud(arr, 'base_link', stamp))
    if not pl.spin_until(node, lambda: gcol.msgs and ccol.msgs, 20):
        pl.die(f'seed {seed}: output missing gpu={len(gcol.msgs)} cpu={len(ccol.msgs)}')
    pl.spin_until(node, lambda: False, 0.3)
    g, c = gcol.msgs[-1], ccol.msgs[-1]
    go, co = pl.cloud_to_np(g), pl.cloud_to_np(c)
    res[f'seed{seed}_gpu_raw'] = pl.raw_bytes(g)
    res[f'seed{seed}_cpu_raw'] = pl.raw_bytes(c)
    gs, cs = as_set(go), as_set(co)
    only_g, only_c = gs - cs, cs - gs
    print(f'seed {seed}: input {arr.size}, gpu kept {len(go)} (unique {len(gs)}), cpu kept {len(co)} '
          f'(unique {len(cs)}), only-gpu {len(only_g)}, only-cpu {len(only_c)}, '
          f'gpu fields {[f.name for f in g.fields]} step {g.point_step}, cpu step {c.point_step}')
    for tagname, s in (('only-gpu', only_g), ('only-cpu', only_c)):
        for v in sorted(s)[:5]:
            p = np.frombuffer(v, DT)[0]
            rr = float(np.sqrt(p['x'] ** 2 + p['y'] ** 2 + p['z'] ** 2))
            azm = float(np.arctan2(p['y'], p['x']))
            print(f'   {tagname}: xyz ({p["x"]:.4f},{p["y"]:.4f},{p["z"]:.4f}) r {rr:.4f} az {azm:.5f} '
                  f'i {p["intensity"]} rt {p["return_type"]} ch {p["channel"]}')
    if only_g or only_c or len(go) != len(co):
        rc = 1

np.savez(f'out/{tag}_{a.variant}.npz', **res)
node.destroy_node()
rclpy.shutdown()
pl.kill_all()
print('rc', rc)
