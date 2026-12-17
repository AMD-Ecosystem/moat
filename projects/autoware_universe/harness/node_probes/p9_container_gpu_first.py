"""Probe 9: one rclcpp_components component_container that loads the lidar_centerpoint node
first (it creates its CUDA/HIP stream and its MIGraphX programs in its constructor) and the
CudaPointcloudPreprocessorNode second, the order of a combined perception container.
On ROCm the preprocessor constructor's hipSetDeviceFlags(BlockingSync) arrives after the
centerpoint stream exists (rocm-systems issue 18141), unless the HIP build skips that call.
Then it sends the 219,659-point scan to centerpoint and the probe-2 scene to the preprocessor,
twice each, and reports what each published.
usage (environment and ONE install sourced, AMD_LOG_LEVEL=1 to count lost callbacks):
  python3 p9_container_gpu_first.py --variant <tag> --domain <id> --cp-dir <b_cp_pp dir>
     --cp-share <centerpoint share dir> [--ref out/p2_preproc_<v>.npz]
"""
import argparse
import json
import math
import os
import time

import numpy as np
import rclpy
import yaml
from autoware_perception_msgs.msg import DetectedObjects
from composition_interfaces.srv import LoadNode
from geometry_msgs.msg import TransformStamped, TwistWithCovarianceStamped
from rclpy.parameter import Parameter
from sensor_msgs.msg import Imu, PointCloud2
from tf2_ros import StaticTransformBroadcaster

import p2_scene as ps
import probelib as pl

ap = argparse.ArgumentParser()
ap.add_argument('--variant', required=True)
ap.add_argument('--domain', type=int, required=True)
ap.add_argument('--cp-dir', required=True)
ap.add_argument('--cp-share', required=True)
ap.add_argument('--ref', default='')
ap.add_argument('--msgs', type=int, default=2)
ap.add_argument('--wait', type=float, default=30.0)
a = ap.parse_args()
tag = f'p9_{a.variant}'
os.makedirs('logs', exist_ok=True)
os.makedirs('out', exist_ok=True)
pl.set_domain(a.domain)
pl.pidfile(f'logs/{tag}.pids')


def flat_params(paths, overrides=None):
    out = {}

    def flat(prefix, x):
        for k, v in x.items():
            key = f'{prefix}{k}'
            if isinstance(v, dict):
                flat(key + '.', v)
            else:
                out[key] = v
    for p in paths:
        d = yaml.safe_load(open(p))
        flat('', d['/**']['ros__parameters'])
    out.update(overrides or {})
    return [Parameter(k, value=v).to_parameter_msg() for k, v in out.items()]


pre_share = os.popen('ros2 pkg prefix autoware_cuda_pointcloud_preprocessor').read().strip() + \
    '/share/autoware_cuda_pointcloud_preprocessor/config/cuda_pointcloud_preprocessor.param.yaml'
C = ps.CROP
PRE = ('autoware_cuda_pointcloud_preprocessor',
       'autoware::cuda_pointcloud_preprocessor::CudaPointcloudPreprocessorNode',
       flat_params([pre_share], {'crop_box.min_x': [C['min_x']], 'crop_box.min_y': [C['min_y']],
                                 'crop_box.min_z': [C['min_z']], 'crop_box.max_x': [C['max_x']],
                                 'crop_box.max_y': [C['max_y']], 'crop_box.max_z': [C['max_z']],
                                 'crop_box.negative': [True]}),
       ['~/input/pointcloud:=/p9/pre_in', '~/input/twist:=/p9/twist', '~/input/imu:=/p9/imu',
        '~/output/pointcloud:=/p9/pre_out'])
CP = ('autoware_lidar_centerpoint', 'autoware::lidar_centerpoint::LidarCenterPointNode',
      flat_params([f'{a.cp_dir}/models/cp_base/ml_package.param.yaml',
                   f'{a.cp_share}/config/centerpoint_common.param.yaml',
                   f'{a.cp_dir}/scripts/cp_override.param.yaml'],
                  {'build_only': False, 'logger_name': 'lidar_centerpoint'}),
      ['~/input/pointcloud:=/p9/cp_in', '~/output/objects:=/p9/cp_out'])

pl.launch('ros2 run rclcpp_components component_container --ros-args -r __node:=p9_container',
          f'logs/{tag}_container.log', timeout_s=1500)
rclpy.init()
node = rclpy.create_node('p9_probe')
cli = node.create_client(LoadNode, '/p9_container/_container/load_node')
if not cli.wait_for_service(timeout_sec=30):
    pl.die('container load_node service not available')

loaded = {}
for name, (pkg, plugin, params, remaps) in [('cp', CP), ('pre', PRE)]:
    req = LoadNode.Request()
    req.package_name, req.plugin_name = pkg, plugin
    req.parameters, req.remap_rules = params, remaps
    t0 = time.time()
    fut = cli.call_async(req)
    rclpy.spin_until_future_complete(node, fut, timeout_sec=900)
    r = fut.result()
    ok = r is not None and r.success
    loaded[name] = ok
    print(f'load {name} ({plugin}): success={ok} in {time.time() - t0:.1f} s '
          f'{"" if r is None else (r.full_node_name or r.error_message)}', flush=True)

res = {'loaded': loaded}
rc = 0 if all(loaded.values()) else 1

# centerpoint: the scan, as pub_cp.py sends it
cloud = np.load(f'{a.cp_dir}/data/cloud.npy')
dt = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', 'u1'),
               ('return_type', 'u1'), ('channel', '<u2')])
cp_arr = np.zeros(len(cloud), dt)
cp_arr['x'], cp_arr['y'], cp_arr['z'] = cloud[:, 0], cloud[:, 1], cloud[:, 2]
cp_arr['intensity'] = cloud[:, 3].astype(np.uint8)
cp_arr['return_type'] = 1
cp_out = []


def cp_cb(msg):
    objs = []
    for o in msg.objects:
        p = o.kinematics.pose_with_covariance.pose
        objs.append(dict(label=int(o.classification[0].label), score=float(o.existence_probability),
                         x=p.position.x, y=p.position.y))
    cp_out.append(objs)


if loaded.get('cp'):
    cp_pub = node.create_publisher(PointCloud2, '/p9/cp_in', pl.sensor_qos())
    node.create_subscription(DetectedObjects, '/p9/cp_out', cp_cb, 10)
    t0 = time.time()
    while cp_pub.get_subscription_count() == 0 and time.time() - t0 < 30:
        rclpy.spin_once(node, timeout_sec=0.2)
    pl.spin_until(node, lambda: False, 2.0)
    stamp = 1_700_000_000_000_000_000
    for k in range(a.msgs):
        n0 = len(cp_out)
        cp_pub.publish(pl.make_cloud(cp_arr, 'base_link', stamp + k * 100_000_000))
        got = pl.spin_until(node, lambda: len(cp_out) > n0, a.wait)
        if got:
            print(f'centerpoint msg {k}: {len(cp_out[-1])} objects ' +
                  ', '.join(f"{o['label']}:{o['score']:.3f}@({o['x']:.2f},{o['y']:.2f})"
                            for o in sorted(cp_out[-1], key=lambda o: -o['score'])), flush=True)
        else:
            print(f'centerpoint msg {k}: NO OUTPUT in {a.wait:.0f} s', flush=True)
            rc = 1
    res['cp'] = cp_out

if loaded.get('pre'):
    tfb = StaticTransformBroadcaster(node)
    t = TransformStamped()
    t.header.frame_id, t.child_frame_id = 'base_link', 'lidar'
    t.transform.translation.x, t.transform.translation.z = 0.5, ps.H
    t.transform.rotation.z, t.transform.rotation.w = math.sin(0.01), math.cos(0.01)
    tfb.sendTransform(t)
    pub = node.create_publisher(PointCloud2, '/p9/pre_in', pl.sensor_qos())
    tpub = node.create_publisher(TwistWithCovarianceStamped, '/p9/twist', pl.reliable_qos(30))
    ipub = node.create_publisher(Imu, '/p9/imu', pl.reliable_qos(30))
    col = pl.Collector(node, '/p9/pre_out', PointCloud2, pl.sensor_qos(10))
    pl.wait_matched(node, [pub, tpub, ipub], [col])
    pl.spin_until(node, lambda: False, 2.0)
    arr = ps.scene()
    ref = np.load(a.ref) if a.ref else None
    stamp = 1_700_000_000_000_000_000
    for case, vx, wz in [('vx0', 0.0, 0.0), ('vx10', 10.0, 0.1)][:a.msgs]:
        stamp += 1_000_000_000
        for k in range(1, 12):
            ts = stamp + k * 10_000_000
            tw = TwistWithCovarianceStamped()
            tw.header.frame_id = 'base_link'
            tw.header.stamp.sec, tw.header.stamp.nanosec = divmod(ts, 1_000_000_000)
            tw.twist.twist.linear.x, tw.twist.twist.angular.z = vx, wz
            tpub.publish(tw)
            im = Imu()
            im.header = tw.header
            im.angular_velocity.z, im.orientation.w = wz, 1.0
            ipub.publish(im)
        pl.spin_until(node, lambda: False, 0.5)
        col.msgs.clear()
        pub.publish(pl.make_cloud(arr, 'lidar', stamp))
        if not pl.spin_until(node, lambda: len(col.msgs) > 0, a.wait):
            print(f'preprocessor {case}: NO OUTPUT in {a.wait:.0f} s', flush=True)
            rc = 1
            continue
        m = col.msgs[-1]
        line = f'preprocessor {case}: {m.width * m.height} points'
        if ref is not None:
            same = pl.raw_bytes(m).tobytes() == ref[f'{case}_raw'].tobytes()
            line += f'; identical to the standalone probe 2 output: {same}'
            rc |= (not same)
        print(line, flush=True)
        res[f'pre_{case}_points'] = int(m.width * m.height)

json.dump(res, open(f'out/{tag}.json', 'w'))
node.destroy_node()
rclpy.shutdown()
pl.kill_all()
print('rc', int(rc))
