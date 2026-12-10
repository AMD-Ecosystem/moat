"""Publish synthetic clouds to lidar_apollo_instance_segmentation and capture the clusters.

usage: ap_pubcap.py <datadir> <out.npz> <frame indices>
Reuses the transfusion synthetic frames (PointXYZIRCAEDT; the node reads x, y, z and uint8 intensity).
"""
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from sensor_msgs.msg import PointCloud2
from tier4_perception_msgs.msg import DetectedObjectsWithFeature

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from tf_pubcap import make_msg, quat_yaw  # noqa: E402


def cloud_xyz(pc):
    off = {f.name: f.offset for f in pc.fields}
    raw = np.frombuffer(bytes(pc.data), np.uint8).reshape(-1, pc.point_step)
    cols = [raw[:, off[n]:off[n] + 4].copy().view("<f4")[:, 0] for n in ("x", "y", "z")]
    return np.stack(cols, 1)


def main():
    datadir, out, idx = sys.argv[1], sys.argv[2], [int(i) for i in sys.argv[3].split(",")]
    rclpy.init()
    node = Node("s83_ap_pubcap")
    pub = node.create_publisher(PointCloud2, "/s83/ap_points", QoSProfile(depth=1))
    got = {}

    def cb(msg):
        key = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        objs = []
        for fo in msg.feature_objects:
            o = fo.object
            p = o.kinematics.pose_with_covariance.pose
            objs.append(dict(label=int(o.classification[0].label), score=float(o.existence_probability),
                             x=p.position.x, y=p.position.y, z=p.position.z, yaw=quat_yaw(p.orientation),
                             pts=cloud_xyz(fo.feature.cluster)))
        got[key] = objs

    node.create_subscription(DetectedObjectsWithFeature, "/s83/ap_objects", cb, QoSProfile(depth=10))
    t0 = time.time()
    while pub.get_subscription_count() < 1 and time.time() - t0 < 900:
        rclpy.spin_once(node, timeout_sec=0.5)
    print("subscriber present after", round(time.time() - t0, 1), "s", flush=True)
    time.sleep(2.0)
    store = {}
    for n, k in enumerate(idx):
        arr = np.load(f"{datadir}/frame_{k}.npy")
        stamp = rclpy.time.Time(seconds=200 + n).to_msg()
        key = stamp.sec * 10**9 + stamp.nanosec
        msg = make_msg(arr, stamp, "base_link")
        t1, last = time.time(), 0.0
        while key not in got and time.time() - t1 < 900:
            if time.time() - last > 30.0:
                pub.publish(msg)
                last = time.time()
            rclpy.spin_once(node, timeout_sec=0.2)
        res = got.get(key)
        print(f"frame #{n} (cloud {k}): {'no output' if res is None else str(len(res)) + ' clusters'} "
              f"after {time.time() - t1:.1f} s", flush=True)
        if res is not None:
            store[f"s{n}_meta"] = np.array([[o["label"], o["score"], o["x"], o["y"], o["z"], o["yaw"],
                                             len(o["pts"])] for o in res], np.float64).reshape(-1, 7)
            for j, o in enumerate(res):
                store[f"s{n}_pts{j}"] = o["pts"]
        t2 = time.time()
        while time.time() - t2 < 1.0:
            rclpy.spin_once(node, timeout_sec=0.1)
    np.savez_compressed(out, **store)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
