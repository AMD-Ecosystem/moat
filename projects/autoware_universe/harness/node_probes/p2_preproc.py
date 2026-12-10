"""Probe 2: cuda_pointcloud_preprocessor_node end to end.

Synthetic 32-ring x 1800-azimuth scan (57,600 PointXYZIRCAEDT points, seed 7) in frame
`lidar` (static TF base_link->lidar: x 0.5, z 1.8, yaw 0.02), ground plane + 40 m cylinder wall +
a box obstacle, with injected isolated range outliers and self-hits inside the vehicle box.
Shipped param file, plus one vehicle crop box (the shipped file has a zero box and no
`crop_box.negative`, which the node requires). Twist (+IMU yaw rate) for vx 0 and vx 10 m/s.
Cases: vx0, vx10, vx0 again. Required check: baseline vs rework byte identity.
"""
import argparse
import math
import os

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped, TwistWithCovarianceStamped
from sensor_msgs.msg import Imu, PointCloud2
from tf2_ros import StaticTransformBroadcaster

import probelib as pl

ap = argparse.ArgumentParser()
ap.add_argument('--variant', required=True)
ap.add_argument('--domain', type=int, required=True)
a = ap.parse_args()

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


pl.set_domain(a.domain)
pl.pidfile(f'logs/p2_{a.variant}.pids')
share = os.popen('ros2 pkg prefix autoware_cuda_pointcloud_preprocessor').read().strip() + \
    '/share/autoware_cuda_pointcloud_preprocessor'
prm = pl.params_args({
    'crop_box.min_x': [CROP['min_x']], 'crop_box.min_y': [CROP['min_y']],
    'crop_box.min_z': [CROP['min_z']], 'crop_box.max_x': [CROP['max_x']],
    'crop_box.max_y': [CROP['max_y']], 'crop_box.max_z': [CROP['max_z']],
    'crop_box.negative': [True]})
pl.launch('ros2 run autoware_cuda_pointcloud_preprocessor cuda_pointcloud_preprocessor_node '
          f'--ros-args --params-file {share}/config/cuda_pointcloud_preprocessor.param.yaml {prm} ' +
          pl.remaps({'~/input/pointcloud': '/p2/in', '~/input/twist': '/p2/twist',
                     '~/input/imu': '/p2/imu', '~/output/pointcloud': '/p2/out'}),
          f'logs/p2_{a.variant}_node.log')

rclpy.init()
node = rclpy.create_node('p2_probe')
tfb = StaticTransformBroadcaster(node)
t = TransformStamped()
t.header.frame_id = 'base_link'
t.child_frame_id = 'lidar'
t.transform.translation.x = 0.5
t.transform.translation.z = H
t.transform.rotation.z = math.sin(0.01)
t.transform.rotation.w = math.cos(0.01)
tfb.sendTransform(t)
pub = node.create_publisher(PointCloud2, '/p2/in', pl.sensor_qos())
tpub = node.create_publisher(TwistWithCovarianceStamped, '/p2/twist', pl.reliable_qos(30))
ipub = node.create_publisher(Imu, '/p2/imu', pl.reliable_qos(30))
col = pl.Collector(node, '/p2/out', PointCloud2, pl.sensor_qos(10))
pl.wait_matched(node, [pub, tpub, ipub], [col])
pl.spin_until(node, lambda: False, 2.0)  # let the static TF arrive

arr = scene()
cy, sy = math.cos(0.02), math.sin(0.02)
bx = cy * arr['x'] - sy * arr['y'] + 0.5
by = sy * arr['x'] + cy * arr['y']
bz = arr['z'] + H
in_crop = ((bx >= CROP['min_x']) & (bx <= CROP['max_x']) & (by >= CROP['min_y']) &
           (by <= CROP['max_y']) & (bz >= CROP['min_z']) & (bz <= CROP['max_z']))
print(f'input {arr.size} points, {NR} rings x {NA}; {int(in_crop.sum())} inside the crop box '
      f'(static transform, before undistortion); {arr.size - int(in_crop.sum())} outside')
res = {'input': np.frombuffer(arr.tobytes(), np.uint8)}
stamp = 1_700_000_000_000_000_000
for case, vx, wz in [('vx0', 0.0, 0.0), ('vx10', 10.0, 0.1), ('vx0_again', 0.0, 0.0)]:
    stamp += 1_000_000_000
    for k in range(1, 12):  # 100 Hz, strictly after the cloud stamp, covering the scan
        ts = stamp + k * 10_000_000
        tw = TwistWithCovarianceStamped()
        tw.header.frame_id = 'base_link'
        tw.header.stamp.sec, tw.header.stamp.nanosec = divmod(ts, 1_000_000_000)
        tw.twist.twist.linear.x = vx
        tw.twist.twist.angular.z = wz
        tpub.publish(tw)
        im = Imu()
        im.header = tw.header
        im.angular_velocity.z = wz
        im.orientation.w = 1.0
        ipub.publish(im)
    pl.spin_until(node, lambda: False, 0.5)
    col.msgs.clear()
    pub.publish(pl.make_cloud(arr, 'lidar', stamp))
    if not pl.spin_until(node, lambda: len(col.msgs) > 0, 20):
        pl.die(f'{case}: no output')
    m = col.msgs[-1]
    o = pl.cloud_to_np(m)
    res[f'{case}_raw'] = pl.raw_bytes(m)
    res[f'{case}_fields'] = np.array([f'{f.name}:{f.offset}:{f.datatype}' for f in m.fields])
    xyz = np.stack([o['x'], o['y'], o['z']], 1)
    inbox = ((xyz[:, 0] >= CROP['min_x']) & (xyz[:, 0] <= CROP['max_x']) &
             (xyz[:, 1] >= CROP['min_y']) & (xyz[:, 1] <= CROP['max_y']) &
             (xyz[:, 2] >= CROP['min_z']) & (xyz[:, 2] <= CROP['max_z']))
    print(f'{case}: output {len(o)} of {arr.size} points, frame {m.header.frame_id}, '
          f'point_step {m.point_step}, fields {[f.name for f in m.fields]}, '
          f'outputs inside crop box {int(inbox.sum())}, '
          f'z range {xyz[:, 2].min():.3f}..{xyz[:, 2].max():.3f}')

np.savez(f'out/p2_preproc_{a.variant}.npz', **res)
node.destroy_node()
rclpy.shutdown()
pl.kill_all()
