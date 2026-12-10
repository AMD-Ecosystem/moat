# Pointpainting input driver: static TF base_link->camera0_optical, CameraInfo, one camera's 2D ROIs
# (DetectedObjectsWithFeature) and the PointCloud2, all with the same stamp; captures DetectedObjects.
# Writes the camera model and ROIs to <out_prefix>_cam.json for the reference.
# usage: pub_pp.py cloud.npy boxes.json out_prefix n [period]
import json
import math
import sys
import time

import numpy as np
import rclpy
from autoware_perception_msgs.msg import DetectedObjects, ObjectClassification
from geometry_msgs.msg import TransformStamped
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, PointCloud2, PointField, RegionOfInterest
from tf2_ros import StaticTransformBroadcaster
from tier4_perception_msgs.msg import DetectedObjectsWithFeature, DetectedObjectWithFeature

cloud_path, boxes_path, out_prefix, n = sys.argv[1:5]
n = int(n)
period = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
cloud = np.load(cloud_path)
boxes = json.load(open(boxes_path))

W, H, FX, FY, CX, CY = 1920, 1080, 1000.0, 1000.0, 960.0, 540.0
CAM_T = np.array([0.5, 0.0, 2.0])
# columns: optical x,y,z axes expressed in base_link
R = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def quat_from_R(m):
    w = math.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = (m[2, 1] - m[1, 2]) / (4 * w)
    y = (m[0, 2] - m[2, 0]) / (4 * w)
    z = (m[1, 0] - m[0, 1]) / (4 * w)
    return x, y, z, w


def project(pts):
    pc = (pts - CAM_T) @ R  # base -> optical
    return np.stack([FX * pc[:, 0] / pc[:, 2] + CX, FY * pc[:, 1] / pc[:, 2] + CY], 1), pc[:, 2]


rois = []
for b in boxes:
    if not b["name"].startswith("car"):
        continue
    c, s = math.cos(b["yaw"]), math.sin(b["yaw"])
    corners = []
    for dx in (-b["l"] / 2, b["l"] / 2):
        for dy in (-b["w"] / 2, b["w"] / 2):
            for dz in (-b["h"] / 2, b["h"] / 2):
                corners.append([b["x"] + c * dx - s * dy, b["y"] + s * dx + c * dy, b["z"] + dz])
    uv, zc = project(np.array(corners))
    if (zc <= 0).any():
        continue
    u0, v0 = uv.min(0) - 5
    u1, v1 = uv.max(0) + 5
    if u1 < 0 or u0 >= W or v1 < 0 or v0 >= H:
        continue
    u0, v0 = max(0, int(u0)), max(0, int(v0))
    u1, v1 = min(W - 1, int(math.ceil(u1))), min(H - 1, int(math.ceil(v1)))
    rois.append(dict(name=b["name"], x_offset=u0, y_offset=v0, width=u1 - u0, height=v1 - v0,
                     label=int(ObjectClassification.CAR)))
json.dump(dict(W=W, H=H, FX=FX, FY=FY, CX=CX, CY=CY, T=CAM_T.tolist(), R=R.tolist(), rois=rois),
          open(out_prefix + "_cam.json", "w"), indent=1)
print("rois", rois)

dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "u1"), ("return_type", "u1"),
               ("channel", "<u2")])
arr = np.zeros(len(cloud), dt)
arr["x"], arr["y"], arr["z"] = cloud[:, 0], cloud[:, 1], cloud[:, 2]
arr["intensity"] = 50
arr["return_type"] = 1

rclpy.init()
node = rclpy.create_node("b82_pp_pub")
tfb = StaticTransformBroadcaster(node)
t = TransformStamped()
t.header.frame_id = "base_link"
t.child_frame_id = "camera0_optical"
t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = CAM_T.tolist()
qx, qy, qz, qw = quat_from_R(R)
t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = qx, qy, qz, qw
tfb.sendTransform(t)

pc_pub = node.create_publisher(PointCloud2, "/b82/pp_pointcloud", qos_profile_sensor_data)
ci_pub = node.create_publisher(CameraInfo, "/b82/camera_info0", qos_profile_sensor_data)
roi_pub = node.create_publisher(DetectedObjectsWithFeature, "/b82/rois0", QoSProfile(depth=1))
results = []


def cb(msg):
    objs = []
    for o in msg.objects:
        p = o.kinematics.pose_with_covariance.pose
        q = p.orientation
        yaw = float(np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        objs.append(dict(label=int(o.classification[0].label), score=float(o.existence_probability),
                         x=p.position.x, y=p.position.y, z=p.position.z, l=o.shape.dimensions.x,
                         w=o.shape.dimensions.y, h=o.shape.dimensions.z, yaw=yaw))
    results.append(dict(stamp=msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, objects=objs))
    node.get_logger().info(f"got output {len(results)} with {len(objs)} objects")


node.create_subscription(DetectedObjects, "/b82/pp_objects", cb, 10)


def camera_info(stamp):
    ci = CameraInfo()
    ci.header.stamp = stamp
    ci.header.frame_id = "camera0_optical"
    ci.width, ci.height = W, H
    ci.distortion_model = "plumb_bob"
    ci.d = [0.0] * 5
    ci.k = [FX, 0.0, CX, 0.0, FY, CY, 0.0, 0.0, 1.0]
    ci.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    ci.p = [FX, 0.0, CX, 0.0, 0.0, FY, CY, 0.0, 0.0, 0.0, 1.0, 0.0]
    return ci


t0 = time.time()
while pc_pub.get_subscription_count() == 0 and time.time() - t0 < 60:
    rclpy.spin_once(node, timeout_sec=0.2)
for _ in range(10):
    ci_pub.publish(camera_info(node.get_clock().now().to_msg()))
    rclpy.spin_once(node, timeout_sec=0.2)
sent = 0
while len(results) < n and time.time() - t0 < 150:
    now = node.get_clock().now().to_msg()
    ci_pub.publish(camera_info(now))
    rm = DetectedObjectsWithFeature()
    rm.header.stamp = now
    rm.header.frame_id = "camera0_optical"
    for r in rois:
        fo = DetectedObjectWithFeature()
        cl = ObjectClassification()
        cl.label = r["label"]
        cl.probability = 1.0
        fo.object.classification = [cl]
        fo.object.existence_probability = 1.0
        fo.feature.roi = RegionOfInterest(x_offset=r["x_offset"], y_offset=r["y_offset"],
                                          width=r["width"], height=r["height"])
        rm.feature_objects.append(fo)
    msg = PointCloud2()
    msg.header.frame_id = "base_link"
    msg.header.stamp = now
    msg.height, msg.width = 1, len(arr)
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="intensity", offset=12, datatype=PointField.UINT8, count=1),
        PointField(name="return_type", offset=13, datatype=PointField.UINT8, count=1),
        PointField(name="channel", offset=14, datatype=PointField.UINT16, count=1),
    ]
    msg.point_step = 16
    msg.row_step = 16 * len(arr)
    msg.is_dense = True
    msg.data = arr.tobytes()
    roi_pub.publish(rm)
    pc_pub.publish(msg)
    sent += 1
    t1 = time.time()
    while time.time() - t1 < period:
        rclpy.spin_once(node, timeout_sec=0.05)
json.dump(dict(sent=sent, results=results), open(out_prefix + "_gpu.json", "w"), indent=1)
print("sent", sent, "outputs", len(results))
node.destroy_node()
rclpy.shutdown()
