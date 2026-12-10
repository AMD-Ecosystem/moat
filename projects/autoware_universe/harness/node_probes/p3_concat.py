"""Probe 3: cuda_concatenate_and_time_sync_node vs upstream CPU concatenate_and_time_sync_node.

Both nodes run at once with the same shipped parameter file
(autoware_pointcloud_preprocessor/config/concatenate_and_time_sync_node.param.yaml) except
input_topics (three probe topics), and the same inputs. Three lidars (left/top/right, static TFs),
20,000 XYZIRC points each (seed 5); `channel` carries a unique point id (lidar*20000 + i).
Cases: stationary (vx 0, all stamps equal), moving (vx 5 m/s, right lidar stamped 40 ms late),
stationary again. Self-check: numpy static transform (+ vx*dt shift for the late lidar).
"""
import argparse
import math
import os

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped, TwistWithCovarianceStamped
from sensor_msgs.msg import PointCloud2
from tf2_ros import StaticTransformBroadcaster

import probelib as pl

ap = argparse.ArgumentParser()
ap.add_argument('--variant', required=True)
ap.add_argument('--domain', type=int, required=True)
a = ap.parse_args()

DT = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', 'u1'),
               ('return_type', 'u1'), ('channel', '<u2')])
N = 20000
LIDARS = {  # name: (topic, frame, tx, ty, tz, yaw)
    'left': ('/p3/left/pointcloud_before_sync', 'lidar_left', 1.0, 0.8, 1.9, 0.5),
    'top': ('/p3/top/pointcloud_before_sync', 'lidar_top', 0.3, 0.0, 2.1, 0.0),
    'right': ('/p3/right/pointcloud_before_sync', 'lidar_right', 1.0, -0.8, 1.9, -0.5),
}
TOPICS = [v[0] for v in LIDARS.values()]


def clouds(seed=5):
    rng = np.random.default_rng(seed)
    out = {}
    for li, name in enumerate(LIDARS):
        az = rng.uniform(-np.pi, np.pi, N)
        r = rng.uniform(2.0, 50.0, N)
        el = rng.uniform(-0.4, 0.1, N)
        arr = np.zeros(N, DT)
        arr['x'] = r * np.cos(el) * np.cos(az)
        arr['y'] = r * np.cos(el) * np.sin(az)
        arr['z'] = r * np.sin(el)
        arr['intensity'] = rng.integers(0, 256, N)
        arr['return_type'] = 1
        arr['channel'] = li * N + np.arange(N)
        out[name] = arr
    return out


def expected(cl, shift_right):
    rows = []
    for name, arr in cl.items():
        _, _, tx, ty, tz, yaw = LIDARS[name]
        c, s = math.cos(yaw), math.sin(yaw)
        x = c * arr['x'].astype(np.float64) - s * arr['y'] + tx
        y = s * arr['x'].astype(np.float64) + c * arr['y'] + ty
        z = arr['z'].astype(np.float64) + tz
        if name == 'right':
            x = x + shift_right
        rows.append(np.stack([arr['channel'].astype(np.float64), x, y, z], 1))
    e = np.concatenate(rows)
    return e[np.argsort(e[:, 0])]


def by_id(o):
    m = np.stack([o['channel'].astype(np.float64), o['x'], o['y'], o['z']], 1)
    return m[np.argsort(m[:, 0], kind='stable')]


pl.set_domain(a.domain)
pl.pidfile(f'logs/p3_{a.variant}.pids')
cfg = os.popen('ros2 pkg prefix autoware_pointcloud_preprocessor').read().strip() + \
    '/share/autoware_pointcloud_preprocessor/config/concatenate_and_time_sync_node.param.yaml'
prm = pl.params_args({'input_topics': TOPICS})
pl.launch('ros2 run autoware_cuda_pointcloud_preprocessor cuda_concatenate_and_time_sync_node '
          f'--ros-args -r __node:=gpu_concat --params-file {cfg} {prm} ' +
          pl.remaps({'~/input/twist': '/p3/twist', 'output': '/p3/gpu_out',
                     'output_info': '/p3/gpu_out_info'}),
          f'logs/p3_{a.variant}_gpu.log')
pl.launch('ros2 run autoware_pointcloud_preprocessor concatenate_and_time_sync_node '
          f'--ros-args -r __node:=cpu_concat --params-file {cfg} {prm} ' +
          pl.remaps({'~/input/twist': '/p3/twist', 'output': '/p3/cpu_out',
                     'output_info': '/p3/cpu_out_info'}),
          f'logs/p3_{a.variant}_cpu.log')

rclpy.init()
node = rclpy.create_node('p3_probe')
tfb = StaticTransformBroadcaster(node)
tfs = []
for name, (_, frame, tx, ty, tz, yaw) in LIDARS.items():
    t = TransformStamped()
    t.header.frame_id = 'base_link'
    t.child_frame_id = frame
    t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = tx, ty, tz
    t.transform.rotation.z, t.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    tfs.append(t)
tfb.sendTransform(tfs)
pubs = {n: node.create_publisher(PointCloud2, LIDARS[n][0], pl.sensor_qos()) for n in LIDARS}
tpub = node.create_publisher(TwistWithCovarianceStamped, '/p3/twist', pl.reliable_qos(100))
gcol = pl.Collector(node, '/p3/gpu_out', PointCloud2, pl.sensor_qos(10))
ccol = pl.Collector(node, '/p3/cpu_out', PointCloud2, pl.sensor_qos(10))


def all_matched():
    # every input topic must have both nodes subscribed (2 subscriptions each)
    return (all(p.get_subscription_count() >= 2 for p in pubs.values()) and
            tpub.get_subscription_count() >= 2 and
            node.count_publishers('/p3/gpu_out') > 0 and node.count_publishers('/p3/cpu_out') > 0)


if not pl.spin_until(node, all_matched, 40):
    pl.die('discovery timed out: ' + str([p.get_subscription_count() for p in pubs.values()]))
pl.spin_until(node, lambda: False, 2.0)

cl = clouds()
res = {}
rc = 0
now_ns = node.get_clock().now().nanoseconds
base = now_ns - 2_000_000_000
for ci, (case, vx, late_ns) in enumerate([('stationary', 0.0, 0), ('moving_vx5_right_late40ms', 5.0, 40_000_000),
                                          ('stationary_again', 0.0, 0)]):
    T = base + ci * 2_000_000_000
    for k in range(-30, 11):
        ts = T + k * 10_000_000
        tw = TwistWithCovarianceStamped()
        tw.header.frame_id = 'base_link'
        tw.header.stamp.sec, tw.header.stamp.nanosec = divmod(ts, 1_000_000_000)
        tw.twist.twist.linear.x = vx
        tpub.publish(tw)
    pl.spin_until(node, lambda: False, 0.5)
    gcol.msgs.clear()
    ccol.msgs.clear()
    for name in LIDARS:
        st = T + (late_ns if name == 'right' else 0)
        pubs[name].publish(pl.make_cloud(cl[name], LIDARS[name][1], st))
    if not pl.spin_until(node, lambda: gcol.msgs and ccol.msgs, 10):
        pl.die(f'{case}: output missing gpu={len(gcol.msgs)} cpu={len(ccol.msgs)}')
    pl.spin_until(node, lambda: False, 0.5)
    g, c = gcol.msgs[-1], ccol.msgs[-1]
    go, co = pl.cloud_to_np(g), pl.cloud_to_np(c)
    res[f'{case}_gpu_raw'] = pl.raw_bytes(g)
    res[f'{case}_cpu_raw'] = pl.raw_bytes(c)
    # canonical form: points sorted by their unique id, so segment order (arrival order) drops out
    res[f'{case}_gpu_sorted'] = np.frombuffer(go[np.argsort(go['channel'], kind='stable')].tobytes(), np.uint8)
    res[f'{case}_gpu_segment_order'] = go['channel'][::N] // N
    gi, cid = by_id(go), by_id(co)
    exp = expected(cl, vx * late_ns * 1e-9)
    line = f'{case}: gpu {len(go)} pts ({len(gcol.msgs)} msg), cpu {len(co)} pts ({len(ccol.msgs)} msg)'
    if len(gi) == len(cid) == len(exp) and (gi[:, 0] == cid[:, 0]).all() and (gi[:, 0] == exp[:, 0]).all():
        d_gc = np.abs(gi[:, 1:] - cid[:, 1:]).max()
        d_ge = np.abs(gi[:, 1:] - exp[:, 1:]).max()
        rmask = gi[:, 0] >= 2 * N
        shift_g = np.median(gi[rmask, 1] - expected(cl, 0.0)[rmask, 1])
        shift_c = np.median(cid[rmask, 1] - expected(cl, 0.0)[rmask, 1])
        line += (f'; max |gpu-cpu| {d_gc:.3g} m; max |gpu-numpy| {d_ge:.3g} m; right-lidar x shift '
                 f'gpu {shift_g:+.4f} cpu {shift_c:+.4f} m; gpu==cpu bytes '
                 f'{go.tobytes() == co.tobytes()}; same order {(go["channel"] == co["channel"]).all()}')
        if d_gc > 1e-4 or d_ge > 1e-4:
            rc = 1
    else:
        line += '; point id sets differ'
        rc = 1
    print(line)

np.savez(f'out/p3_concat_{a.variant}.npz', **res)
node.destroy_node()
rclpy.shutdown()
pl.kill_all()
print('rc', rc)
