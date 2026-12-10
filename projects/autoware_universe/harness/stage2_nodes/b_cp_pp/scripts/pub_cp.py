# Publish cloud.npy as PointCloud2 (PointXYZIRC layout, point_step 16) on <in_topic>, capture
# DetectedObjects on <out_topic>, write the first <n> outputs to <out.json>.
# usage: pub_cp.py cloud.npy in_topic out_topic out.json n [frame_id] [period_s]
import json
import sys
import time

import numpy as np
import rclpy
from autoware_perception_msgs.msg import DetectedObjects
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField

cloud_path, in_topic, out_topic, out_json, n = sys.argv[1:6]
n = int(n)
frame = sys.argv[6] if len(sys.argv) > 6 else "base_link"
period = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
cloud = np.load(cloud_path)

dt = np.dtype(
    [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "u1"), ("return_type", "u1"),
     ("channel", "<u2")]
)
arr = np.zeros(len(cloud), dt)
arr["x"], arr["y"], arr["z"] = cloud[:, 0], cloud[:, 1], cloud[:, 2]
arr["intensity"] = cloud[:, 3].astype(np.uint8)
arr["return_type"] = 1
arr["channel"] = 0

rclpy.init()
node = rclpy.create_node("b82_cp_pub")
pub = node.create_publisher(PointCloud2, in_topic, qos_profile_sensor_data)
results = []


def cb(msg):
    objs = []
    for o in msg.objects:
        p = o.kinematics.pose_with_covariance.pose
        q = p.orientation
        yaw = float(np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        objs.append(
            dict(label=int(o.classification[0].label), score=float(o.existence_probability),
                 x=p.position.x, y=p.position.y, z=p.position.z,
                 l=o.shape.dimensions.x, w=o.shape.dimensions.y, h=o.shape.dimensions.z, yaw=yaw)
        )
    results.append(dict(stamp=msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, objects=objs))
    node.get_logger().info(f"got output {len(results)} with {len(objs)} objects")


sub = node.create_subscription(DetectedObjects, out_topic, cb, 10)
t0 = time.time()
while pub.get_subscription_count() == 0 and time.time() - t0 < 60:
    rclpy.spin_once(node, timeout_sec=0.2)
for _ in range(15):  # let the node see our output subscription
    rclpy.spin_once(node, timeout_sec=0.2)
sent = 0
base = 1000
while len(results) < n and time.time() - t0 < 180:
    msg = PointCloud2()
    msg.header.frame_id = frame
    msg.header.stamp.sec = base + sent
    msg.height, msg.width = 1, len(arr)
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="intensity", offset=12, datatype=PointField.UINT8, count=1),
        PointField(name="return_type", offset=13, datatype=PointField.UINT8, count=1),
        PointField(name="channel", offset=14, datatype=PointField.UINT16, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 16
    msg.row_step = 16 * len(arr)
    msg.is_dense = True
    msg.data = arr.tobytes()
    pub.publish(msg)
    sent += 1
    t1 = time.time()
    while time.time() - t1 < period:
        rclpy.spin_once(node, timeout_sec=0.05)
json.dump(dict(sent=sent, results=results), open(out_json, "w"), indent=1)
print("sent", sent, "outputs", len(results))
node.destroy_node()
rclpy.shutdown()
