"""Probe 6: cuda_scan_ground_segmentation_filter_node (shipped parameter file) on the harness
scenes for seeds 7, 11, 23; ground (~/output/ground_pointcloud) and non-ground
(~/output/pointcloud) sets vs the CPU reference labels written by `gs_fixed dump`."""
import argparse
import os
import numpy as np
import rclpy
from sensor_msgs.msg import PointCloud2
import probelib as pl
import gs_common as gc

ap = argparse.ArgumentParser()
ap.add_argument('--variant', required=True)
ap.add_argument('--domain', type=int, required=True)
a = ap.parse_args()
pl.set_domain(a.domain)
pl.pidfile(f'logs/p6_{a.variant}.pids')
cfg = os.popen('ros2 pkg prefix autoware_ground_segmentation_cuda').read().strip() + \
    '/share/autoware_ground_segmentation_cuda/config/cuda_scan_ground_segmentation_filter.param.yaml'
pl.launch(f'ros2 run autoware_ground_segmentation_cuda cuda_scan_ground_segmentation_filter_node '
          f'--ros-args --params-file {cfg} ' +
          pl.remaps({'~/input/pointcloud': '/p6/in', '~/output/pointcloud': '/p6/ng',
                     '~/output/ground_pointcloud': '/p6/g'}), f'logs/p6_{a.variant}_node.log')
rclpy.init()
node = rclpy.create_node('p6_probe')
pub = node.create_publisher(PointCloud2, '/p6/in', pl.sensor_qos())
gcol = pl.Collector(node, '/p6/g', PointCloud2, pl.sensor_qos(10))
ncol = pl.Collector(node, '/p6/ng', PointCloud2, pl.sensor_qos(10))
pl.wait_matched(node, [pub], [gcol, ncol])
res, rc = {}, 0
stamp = node.get_clock().now().nanoseconds
for seed in (7, 11, 23):
    pts, lab = gc.load_scene(seed)
    gcol.msgs.clear(); ncol.msgs.clear()
    stamp += 100_000_000
    pub.publish(pl.make_cloud(pts, 'base_link', stamp))
    if not pl.spin_until(node, lambda: gcol.msgs and ncol.msgs, 20):
        pl.die(f'seed {seed}: missing output g={len(gcol.msgs)} ng={len(ncol.msgs)}')
    ok, line = gc.check(seed, pts, lab, gcol.msgs[-1], ncol.msgs[-1])
    print(line)
    rc |= (not ok)
    res[f'seed{seed}_ground_raw'] = pl.raw_bytes(gcol.msgs[-1])
    res[f'seed{seed}_nonground_raw'] = pl.raw_bytes(ncol.msgs[-1])
np.savez(f'out/p6_groundseg_{a.variant}.npz', **res)
node.destroy_node(); rclpy.shutdown(); pl.kill_all()
print('rc', int(rc))
