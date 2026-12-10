"""Publish synthetic PointCloud2 frames to lidar_transfusion and capture DetectedObjects.

usage: tf_pubcap.py <datadir> <out.json> <frame indices, comma separated> [frame_id]
"""
import json
import sys
import time

import numpy as np
import rclpy
from autoware_perception_msgs.msg import DetectedObjects
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import PointCloud2, PointField


def make_msg(arr, stamp, frame_id):
    m = PointCloud2()
    m.header.frame_id = frame_id
    m.header.stamp = stamp
    m.height = 1
    m.width = len(arr)
    F = PointField
    m.fields = [F(name="x", offset=0, datatype=F.FLOAT32, count=1),
                F(name="y", offset=4, datatype=F.FLOAT32, count=1),
                F(name="z", offset=8, datatype=F.FLOAT32, count=1),
                F(name="intensity", offset=12, datatype=F.UINT8, count=1),
                F(name="return_type", offset=13, datatype=F.UINT8, count=1),
                F(name="channel", offset=14, datatype=F.UINT16, count=1),
                F(name="azimuth", offset=16, datatype=F.FLOAT32, count=1),
                F(name="elevation", offset=20, datatype=F.FLOAT32, count=1),
                F(name="distance", offset=24, datatype=F.FLOAT32, count=1),
                F(name="time_stamp", offset=28, datatype=F.UINT32, count=1)]
    m.is_bigendian = False
    m.point_step = 32
    m.row_step = 32 * len(arr)
    m.is_dense = True
    m.data = arr.tobytes()
    return m


def quat_yaw(q):
    return float(np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))


def main():
    datadir, out, idx = sys.argv[1], sys.argv[2], [int(i) for i in sys.argv[3].split(",")]
    frame_id = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else "base_link"
    rclpy.init()
    node = Node("s83_tf_pubcap")
    pub = node.create_publisher(PointCloud2, "/s83/points", QoSProfile(
        depth=1, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST))
    got = {}

    def cb(msg):
        key = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        objs = []
        for o in msg.objects:
            p = o.kinematics.pose_with_covariance.pose
            objs.append(dict(label=int(o.classification[0].label), score=float(o.existence_probability),
                             x=p.position.x, y=p.position.y, z=p.position.z, yaw=quat_yaw(p.orientation),
                             length=o.shape.dimensions.x, width=o.shape.dimensions.y,
                             height=o.shape.dimensions.z))
        got[key] = objs

    node.create_subscription(DetectedObjects, "/s83/objects", cb, QoSProfile(depth=10))
    t0 = time.time()
    while pub.get_subscription_count() < 1 and time.time() - t0 < 900:
        rclpy.spin_once(node, timeout_sec=0.5)
    print("subscriber present after", round(time.time() - t0, 1), "s", flush=True)
    time.sleep(2.0)
    prefix = sys.argv[5] if len(sys.argv) > 5 else "frame"
    frames = {k: np.load(f"{datadir}/{prefix}_{k}.npy") for k in set(idx)}
    results = []
    for n, k in enumerate(idx):
        stamp = rclpy.time.Time(seconds=100 + n).to_msg()
        key = stamp.sec * 10**9 + stamp.nanosec
        msg = make_msg(frames[k], stamp, frame_id)
        t1 = time.time()
        last = 0.0
        while key not in got and time.time() - t1 < 900:
            if time.time() - last > 30.0:  # re-publish until the node answers (best-effort sub)
                pub.publish(msg)
                last = time.time()
            rclpy.spin_once(node, timeout_sec=0.2)
        dt = time.time() - t1
        res = got.get(key)
        print(f"frame #{n} (cloud {k}, {len(frames[k])} pts): "
              f"{'no output' if res is None else str(len(res)) + ' objects'} after {dt:.1f} s", flush=True)
        results.append(dict(seq=n, cloud=k, wait_s=dt, objects=res))
        # drain any duplicate answers from re-publishes
        t2 = time.time()
        while time.time() - t2 < 1.0:
            rclpy.spin_once(node, timeout_sec=0.1)
    json.dump(results, open(out, "w"), indent=1)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
