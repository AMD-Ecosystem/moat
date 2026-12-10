"""Probe 8: pointcloud_based_occupancy_grid_map_node with OccupancyGridMapProjectiveBlindSpot.

Shipped pointcloud_based_occupancy_grid_map.param.yaml + binary_bayes_filter_updater.param.yaml,
with grid_map_type OccupancyGridMapProjectiveBlindSpot, scan_origin_frame `lidar_top`
(static TF base_link->lidar_top z 1.8 m), updater_type binary_bayes_filter (the launch file's
default), and downsample_input_pointcloud false (the downsampling is done by separate components in
the launch file, which this probe does not start). TF map->base_link identity.
Scene (base_link): wall at x = 10.1 m, y -3..3 m (0.1 m), z 0.2..2.0 m (0.1 m) as obstacle and raw;
raw also has ground points z = 0, x 1..10 m, y -3..3 m (0.25 m). 5 frames, 10 Hz stamps.
"""
import argparse
import os

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import PointCloud2
from tf2_ros import StaticTransformBroadcaster

import probelib as pl

ap = argparse.ArgumentParser()
ap.add_argument('--variant', required=True)
ap.add_argument('--domain', type=int, required=True)
ap.add_argument('--wall-top', type=float, default=2.0)
ap.add_argument('--tag', default='')
a = ap.parse_args()
pl.set_domain(a.domain)
pl.pidfile(f'logs/p8_{a.variant}.pids')
share = os.popen('ros2 pkg prefix autoware_probabilistic_occupancy_grid_map').read().strip() + \
    '/share/autoware_probabilistic_occupancy_grid_map/config/'
prm = pl.params_args({'grid_map_type': 'OccupancyGridMapProjectiveBlindSpot',
                      'scan_origin_frame': 'lidar_top', 'updater_type': 'binary_bayes_filter',
                      'downsample_input_pointcloud': False})
pl.launch('ros2 run autoware_probabilistic_occupancy_grid_map pointcloud_based_occupancy_grid_map_node '
          f'--ros-args --params-file {share}pointcloud_based_occupancy_grid_map.param.yaml '
          f'--params-file {share}binary_bayes_filter_updater.param.yaml {prm} ' +
          pl.remaps({'~/input/obstacle_pointcloud': '/p8/obstacle', '~/input/raw_pointcloud': '/p8/raw',
                     '~/output/occupancy_grid_map': '/p8/grid'}),
          f'logs/p8_{a.variant}_node.log')

DT = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4')])
wy, wz = np.meshgrid(np.round(np.arange(-3.0, 3.0001, 0.1), 3), np.round(np.arange(0.2, a.wall_top + 0.0001, 0.1), 3))
wall = np.zeros(wy.size, DT)
wall['x'], wall['y'], wall['z'] = 10.1, wy.ravel(), wz.ravel()
gx, gy = np.meshgrid(np.arange(1.0, 10.0001, 0.25), np.arange(-3.0, 3.0001, 0.25))
ground = np.zeros(gx.size, DT)
ground['x'], ground['y'] = gx.ravel(), gy.ravel()
raw = np.concatenate([wall, ground])

rclpy.init()
node = rclpy.create_node('p8_probe')
tfb = StaticTransformBroadcaster(node)
t1 = TransformStamped()
t1.header.frame_id, t1.child_frame_id = 'map', 'base_link'
t1.transform.rotation.w = 1.0
t2 = TransformStamped()
t2.header.frame_id, t2.child_frame_id = 'base_link', 'lidar_top'
t2.transform.translation.z = 1.8
t2.transform.rotation.w = 1.0
tfb.sendTransform([t1, t2])
praw = node.create_publisher(PointCloud2, '/p8/raw', pl.sensor_qos())
pobs = node.create_publisher(PointCloud2, '/p8/obstacle', pl.sensor_qos())
col = pl.Collector(node, '/p8/grid', OccupancyGrid, pl.reliable_qos(10))
pl.wait_matched(node, [praw, pobs], [col])
pl.spin_until(node, lambda: False, 2.0)

stamp = node.get_clock().now().nanoseconds
grids = []
for k in range(5):
    stamp += 100_000_000
    n0 = len(col.msgs)
    pobs.publish(pl.make_cloud(wall, 'base_link', stamp))
    praw.publish(pl.make_cloud(raw, 'base_link', stamp))
    if not pl.spin_until(node, lambda: len(col.msgs) > n0, 10):
        pl.die(f'frame {k}: no grid')
    pl.spin_until(node, lambda: False, 0.2)
    g = col.msgs[-1]
    grids.append(np.array(g.data, dtype=np.int8).reshape(g.info.height, g.info.width))
info = col.msgs[-1].info
res, ox, oy = info.resolution, info.origin.position.x, info.origin.position.y
G = grids[-1]


def cell(x, y):
    return int(G[int(np.floor((y - oy) / res)), int(np.floor((x - ox) / res))])


prof = [(round(x, 2), cell(x, 0.1)) for x in np.arange(0.25, 15.0, 0.5)]
print(f'wall top {a.wall_top} m; grid {info.width}x{info.height} res {res} origin ({ox:.2f},{oy:.2f}); {len(col.msgs)} grids received')
print('profile along y=+0.1 (x: value): ' + ' '.join(f'{x}:{v}' for x, v in prof))
for yy in (-6.0, -4.0, 4.0, 6.0):
    print(f'side y={yy}: ' + ' '.join(f'{x}:{cell(x, yy)}' for x in (2.25, 5.25, 8.25, 10.25, 12.25)))
checks = {
    'wall (10.25, y=-2.75..2.75) all 99': all(cell(10.25, y) == 99 for y in np.arange(-2.75, 2.76, 0.5)),
    'behind wall (11.25..14.75, y=0.1) all 50': all(cell(x, 0.1) == 50 for x in np.arange(11.25, 14.76, 0.5)),
    'side (x=2.25..12.25, y=+-6) all 50': all(cell(x, s * 6.0) == 50 for x in (2.25, 5.25, 8.25, 10.25, 12.25) for s in (1, -1)),
    'free (2.25..5.25, y=0.1) all 1': all(cell(x, 0.1) == 1 for x in np.arange(2.25, 5.26, 0.5)),
}
for k, v in checks.items():
    print(f'check {k}: {"PASS" if v else "FAIL"}')
free_to = max([x for x, v in prof if v == 1], default=None)
print(f'last free (1) cell centre along y=0.1: {free_to} m; frames identical to each other: '
      f'{[bool((grids[i] == grids[-1]).all()) for i in range(5)]}')
np.savez(f'out/p8_ogm{a.tag}_{a.variant}.npz', **{f'frame{i}': grids[i] for i in range(5)})
node.destroy_node()
rclpy.shutdown()
pl.kill_all()
