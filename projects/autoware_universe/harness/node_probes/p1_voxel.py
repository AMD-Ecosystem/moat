"""Probe 1: cuda_voxel_grid_downsample_filter_node end to end.

Case a: 32x16x8 voxels, case b: 40x25x8 voxels, 4 points per voxel (seeded), voxel size from
the shipped param file (0.3, 0.3, 0.1). Self-check: numpy centroid per voxel.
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
ap.add_argument('--reps', type=int, default=2)
a = ap.parse_args()

VS = np.array([0.3, 0.3, 0.1], np.float32)
PPV = 4
DT = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', 'u1'),
               ('return_type', 'u1'), ('channel', '<u2')])


def scene(nx, ny, nz, seed):
    rng = np.random.default_rng(seed)
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing='ij')
    vox = np.stack([ix.ravel(), iy.ravel(), iz.ravel()], 1)  # (V,3)
    vox = np.repeat(vox, PPV, axis=0)
    # offset the grid so it has negative and positive coordinates (origin inside)
    base = np.array([-nx // 2, -ny // 2, -2])
    cen = (vox + base + 0.5) * VS
    jit = rng.uniform(-0.35, 0.35, size=cen.shape) * VS
    pts = (cen + jit).astype(np.float32)
    perm = rng.permutation(len(pts))
    pts = pts[perm]
    arr = np.zeros(len(pts), DT)
    arr['x'], arr['y'], arr['z'] = pts[:, 0], pts[:, 1], pts[:, 2]
    arr['intensity'] = rng.integers(0, 256, len(pts))
    arr['channel'] = rng.integers(0, 128, len(pts))
    return arr


def model(arr):
    xyz = np.stack([arr['x'], arr['y'], arr['z']], 1).astype(np.float32)
    key = np.floor(xyz / VS).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    cent = np.zeros((len(uniq), 3), np.float64)
    np.add.at(cent, inv, xyz.astype(np.float64))
    cnt = np.bincount(inv)
    return cent / cnt[:, None]


def bug_model_count(arr):
    # upstream radix sort uses end_bit = floor(log2(num_voxels)), which drops the top key bit
    # when num_voxels is not a power of two; a stable LSD sort on the masked key followed by
    # run-length encoding of the full key gives the node's output count.
    xyz = np.stack([arr['x'], arr['y'], arr['z']], 1).astype(np.float32)
    mn = np.floor(xyz.min(0) / VS).astype(np.int64)
    mx = np.floor(xyz.max(0) / VS).astype(np.int64)
    nv = mx - mn + 1
    v = (np.floor(xyz / VS).astype(np.int64) - mn)
    key = v[:, 0] + nv[0] * v[:, 1] + nv[0] * nv[1] * v[:, 2]
    msb = int(np.floor(np.log2(float(nv.prod()))))
    sk = key[np.argsort(key & ((1 << msb) - 1), kind='stable')]
    return int(1 + np.count_nonzero(sk[1:] != sk[:-1])), int(nv.prod()), msb


cases = {'a_32x16x8': (32, 16, 8, 101), 'b_40x25x8': (40, 25, 8, 202)}

pl.set_domain(a.domain)
pl.pidfile(f'logs/p1_{a.variant}.pids')
params = '--params-file ' + os.popen(
    'ros2 pkg prefix autoware_cuda_pointcloud_preprocessor').read().strip() + \
    '/share/autoware_cuda_pointcloud_preprocessor/config/cuda_voxel_grid_downsample_filter.param.yaml'
pl.launch(f'ros2 run autoware_cuda_pointcloud_preprocessor cuda_voxel_grid_downsample_filter_node '
          f'--ros-args {params} ' + pl.remaps({'~/input/pointcloud': '/p1/in', '~/output/pointcloud': '/p1/out'}),
          f'logs/p1_{a.variant}_node.log')

rclpy.init()
node = rclpy.create_node('p1_probe')
pub = node.create_publisher(PointCloud2, '/p1/in', pl.sensor_qos())
col = pl.Collector(node, '/p1/out', PointCloud2, pl.sensor_qos(10))
pl.wait_matched(node, [pub], [col])

res = {}
rc = 0
stamp = 1_700_000_000_000_000_000
for name, (nx, ny, nz, seed) in cases.items():
    arr = scene(nx, ny, nz, seed)
    ref = model(arr)
    bm, nvp, msb = bug_model_count(arr)
    print(f'{name}: num_voxels {nvp}, end_bit {msb}, upstream-radix model count {bm}')
    res[f'{name}_bugmodel_count'] = np.array(bm)
    for rep in range(a.reps):
        col.msgs.clear()
        stamp += 100_000_000
        pub.publish(pl.make_cloud(arr, 'base_link', stamp))
        if not pl.spin_until(node, lambda: len(col.msgs) > 0, 20):
            pl.die(f'{name}: no output')
        out = col.msgs[-1]
        o = pl.cloud_to_np(out)
        res[f'{name}_rep{rep}_raw'] = pl.raw_bytes(out)
        oxyz = np.stack([o['x'], o['y'], o['z']], 1).astype(np.float64)
        n_vox = nx * ny * nz
        line = f'{name} rep{rep}: input {len(arr)} pts, {n_vox} voxels, output {len(o)}'
        if len(o) == len(ref):
            # match each output to its model voxel by voxel key
            ok = np.floor(oxyz / VS.astype(np.float64)).astype(np.int64)
            order_o = np.lexsort(ok.T[::-1])
            rk = np.floor(ref / VS.astype(np.float64)).astype(np.int64)
            order_r = np.lexsort(rk.T[::-1])
            err = np.abs(oxyz[order_o] - ref[order_r]).max()
            line += f', max centroid error {err:.3g}'
            if err > 1e-5:
                rc = 1
        else:
            line += f' (true voxels {len(ref)}; equals radix end_bit model: {len(o) == bm})'
            rc = 1
        print(line)
        res[f'{name}_rep{rep}_count'] = np.array(len(o))
    res[f'{name}_model'] = ref

np.savez(f'out/p1_voxel_{a.variant}.npz', **res)
node.destroy_node()
rclpy.shutdown()
pl.kill_all()
print('rc', rc)
