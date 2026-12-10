"""Probe 7: one rclcpp_components component_container loading
CudaPointcloudPreprocessorNode and CudaScanGroundSegmentationFilterNode (through the
container's LoadNode service, parameters from the shipped files; preprocessor with the same crop
box override as probe 2).
--order pre_first (working order) or gs_first (known upstream plugin-loading issue).
Checks: preprocessor output for the probe-2 scene (vx 0 and vx 10) byte-identical to probe 2's
standalone output of the same install; ground segmentation exact vs the CPU reference (seeds 7,
11, 23).
"""
import argparse
import math
import os

import numpy as np
import rclpy
import yaml
from composition_interfaces.srv import LoadNode
from geometry_msgs.msg import TransformStamped, TwistWithCovarianceStamped
from rclpy.parameter import Parameter
from sensor_msgs.msg import Imu, PointCloud2
from tf2_ros import StaticTransformBroadcaster

import gs_common as gc
import p2_scene as ps
import probelib as pl

ap = argparse.ArgumentParser()
ap.add_argument('--variant', required=True)
ap.add_argument('--domain', type=int, required=True)
ap.add_argument('--order', choices=['pre_first', 'gs_first'], default='pre_first')
a = ap.parse_args()
tag = f'p7_{a.order}_{a.variant}'
pl.set_domain(a.domain)
pl.pidfile(f'logs/{tag}.pids')


def yaml_params(path, overrides=None):
    d = yaml.safe_load(open(path))['/**']['ros__parameters']

    def flat(prefix, x, out):
        for k, v in x.items():
            key = f'{prefix}{k}'
            if isinstance(v, dict):
                flat(key + '.', v, out)
            else:
                out[key] = v
    out = {}
    flat('', d, out)
    out.update(overrides or {})
    return [Parameter(k, value=v).to_parameter_msg() for k, v in out.items()]


pre_share = os.popen('ros2 pkg prefix autoware_cuda_pointcloud_preprocessor').read().strip() + \
    '/share/autoware_cuda_pointcloud_preprocessor/config/cuda_pointcloud_preprocessor.param.yaml'
gs_share = os.popen('ros2 pkg prefix autoware_ground_segmentation_cuda').read().strip() + \
    '/share/autoware_ground_segmentation_cuda/config/cuda_scan_ground_segmentation_filter.param.yaml'
C = ps.CROP
PRE = ('autoware_cuda_pointcloud_preprocessor',
       'autoware::cuda_pointcloud_preprocessor::CudaPointcloudPreprocessorNode',
       yaml_params(pre_share, {'crop_box.min_x': [C['min_x']], 'crop_box.min_y': [C['min_y']],
                               'crop_box.min_z': [C['min_z']], 'crop_box.max_x': [C['max_x']],
                               'crop_box.max_y': [C['max_y']], 'crop_box.max_z': [C['max_z']],
                               'crop_box.negative': [True]}),
       ['~/input/pointcloud:=/p7/pre_in', '~/input/twist:=/p7/twist', '~/input/imu:=/p7/imu',
        '~/output/pointcloud:=/p7/pre_out'])
GS = ('autoware_ground_segmentation_cuda',
      'autoware::cuda_ground_segmentation::CudaScanGroundSegmentationFilterNode',
      yaml_params(gs_share),
      ['~/input/pointcloud:=/p7/gs_in', '~/output/pointcloud:=/p7/ng',
       '~/output/ground_pointcloud:=/p7/g'])

pl.launch('ros2 run rclcpp_components component_container --ros-args -r __node:=p7_container',
          f'logs/{tag}_container.log')
rclpy.init()
node = rclpy.create_node('p7_probe')
cli = node.create_client(LoadNode, '/p7_container/_container/load_node')
if not cli.wait_for_service(timeout_sec=30):
    pl.die('container load_node service not available')

loaded = {}
for name, (pkg, plugin, params, remaps) in ([('pre', PRE), ('gs', GS)] if a.order == 'pre_first'
                                            else [('gs', GS), ('pre', PRE)]):
    req = LoadNode.Request()
    req.package_name, req.plugin_name = pkg, plugin
    req.parameters, req.remap_rules = params, remaps
    fut = cli.call_async(req)
    rclpy.spin_until_future_complete(node, fut, timeout_sec=60)
    r = fut.result()
    ok = r is not None and r.success
    loaded[name] = ok
    print(f'load {name} ({plugin}): success={ok} '
          f'{"" if r is None else (r.full_node_name or r.error_message)}')

res, rc = {}, 0
if loaded.get('pre'):
    tfb = StaticTransformBroadcaster(node)
    t = TransformStamped()
    t.header.frame_id, t.child_frame_id = 'base_link', 'lidar'
    t.transform.translation.x, t.transform.translation.z = 0.5, ps.H
    t.transform.rotation.z, t.transform.rotation.w = math.sin(0.01), math.cos(0.01)
    tfb.sendTransform(t)
    pub = node.create_publisher(PointCloud2, '/p7/pre_in', pl.sensor_qos())
    tpub = node.create_publisher(TwistWithCovarianceStamped, '/p7/twist', pl.reliable_qos(30))
    ipub = node.create_publisher(Imu, '/p7/imu', pl.reliable_qos(30))
    col = pl.Collector(node, '/p7/pre_out', PointCloud2, pl.sensor_qos(10))
    pl.wait_matched(node, [pub, tpub, ipub], [col])
    pl.spin_until(node, lambda: False, 2.0)
    arr = ps.scene()
    ref = np.load(f'out/p2_preproc_{a.variant}.npz')
    stamp = 1_700_000_000_000_000_000
    for case, vx, wz in [('vx0', 0.0, 0.0), ('vx10', 10.0, 0.1)]:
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
        if not pl.spin_until(node, lambda: len(col.msgs) > 0, 20):
            print(f'preprocessor {case}: NO OUTPUT')
            rc = 1
            continue
        m = col.msgs[-1]
        same = pl.raw_bytes(m).tobytes() == ref[f'{case}_raw'].tobytes()
        res[f'pre_{case}_raw'] = pl.raw_bytes(m)
        print(f'preprocessor {case}: {m.width * m.height} points; identical to standalone probe 2 '
              f'({a.variant}): {same}')
        rc |= (not same)

if loaded.get('gs'):
    pub = node.create_publisher(PointCloud2, '/p7/gs_in', pl.sensor_qos())
    gcol = pl.Collector(node, '/p7/g', PointCloud2, pl.sensor_qos(10))
    ncol = pl.Collector(node, '/p7/ng', PointCloud2, pl.sensor_qos(10))
    pl.wait_matched(node, [pub], [gcol, ncol])
    stamp = node.get_clock().now().nanoseconds
    for seed in (7, 11, 23):
        pts, lab = gc.load_scene(seed)
        gcol.msgs.clear(); ncol.msgs.clear()
        stamp += 100_000_000
        pub.publish(pl.make_cloud(pts, 'base_link', stamp))
        if not pl.spin_until(node, lambda: gcol.msgs and ncol.msgs, 20):
            print(f'ground segmentation seed {seed}: NO OUTPUT')
            rc = 1
            continue
        ok, line = gc.check(seed, pts, lab, gcol.msgs[-1], ncol.msgs[-1])
        print('ground segmentation ' + line)
        rc |= (not ok)
        res[f'gs_seed{seed}_ground_raw'] = pl.raw_bytes(gcol.msgs[-1])
        res[f'gs_seed{seed}_nonground_raw'] = pl.raw_bytes(ncol.msgs[-1])

if not all(loaded.values()):
    rc = 1
np.savez(f'out/{tag}.npz', **res)
node.destroy_node()
rclpy.shutdown()
pl.kill_all()
print('rc', int(rc))
