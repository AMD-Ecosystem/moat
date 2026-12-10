"""Probe 4 follow-up: does cuda_polar_voxel_noise_filter_node crash at shutdown (SIGINT)?
--frames N publishes N seeded frames first (0 = no input). Launch remaps as in the package launch
file unless --no-dummy-remap."""
import argparse, os, time, signal
import numpy as np
import rclpy
from sensor_msgs.msg import PointCloud2
import probelib as pl
import importlib.util
ap = argparse.ArgumentParser()
ap.add_argument('--variant', required=True); ap.add_argument('--domain', type=int, required=True)
ap.add_argument('--frames', type=int, default=0); ap.add_argument('--no-dummy-remap', action='store_true')
ap.add_argument('--tag', default='x'); ap.add_argument('--destroy-first', action='store_true')
a = ap.parse_args()
pl.set_domain(a.domain)
pl.pidfile(f'logs/p4x_{a.variant}.pids')
cfg = os.popen('ros2 pkg prefix autoware_pointcloud_preprocessor').read().strip() + \
    '/share/autoware_pointcloud_preprocessor/config/polar_voxel_noise_filter_node.param.yaml'
rm = {'~/input/pointcloud': '/p4x/in', '~/output/pointcloud': '/p4x/out'}
if not a.no_dummy_remap:
    rm.update({'~/input/pointcloud/cuda': '/p4x/in/cuda/dummy', '~/output/pointcloud/cuda': '/p4x/out/cuda/dummy'})
log = f'logs/p4x_{a.variant}_{a.tag}.log'
p = pl.launch(f'ros2 run autoware_cuda_pointcloud_preprocessor cuda_polar_voxel_noise_filter_node --ros-args --params-file {cfg} ' + pl.remaps(rm), log)
rclpy.init()
node = rclpy.create_node('p4x_probe')
pub = node.create_publisher(PointCloud2, '/p4x/in', pl.sensor_qos())
col = pl.Collector(node, '/p4x/out', PointCloud2, pl.sensor_qos(10))
pl.wait_matched(node, [pub], [col])
spec = importlib.util.spec_from_file_location('sc', 'p45_scene.py'); sc = importlib.util.module_from_spec(spec); spec.loader.exec_module(sc)
for k in range(a.frames):
    col.msgs.clear()
    pub.publish(pl.make_cloud(sc.scene(3 + k), 'base_link', node.get_clock().now().nanoseconds))
    if not pl.spin_until(node, lambda: col.msgs, 20): pl.die('no output')
pl.spin_until(node, lambda: False, 1.0)
if a.destroy_first:
    node.destroy_node(); rclpy.shutdown(); time.sleep(0.5)
os.killpg(p.pid, signal.SIGINT)
t0 = time.time()
while p.poll() is None and time.time() - t0 < 15: time.sleep(0.1)
rc = p.poll()
txt = open(log).read()
crash = [l for l in txt.splitlines() if any(s in l for s in ('Segmentation', 'Aborted', 'corrupted', 'free()', 'double'))]
print(f'{a.tag}: destroy-first {a.destroy_first}, frames {a.frames}, dummy-remap {not a.no_dummy_remap}, exit {rc}, crash lines {crash}')
(None if a.destroy_first else (node.destroy_node(), rclpy.shutdown())); pl.kill_all()
