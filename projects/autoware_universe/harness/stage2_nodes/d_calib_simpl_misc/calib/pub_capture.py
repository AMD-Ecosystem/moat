#!/usr/bin/env python3
"""Publish the package test sample_102 (cloud + raw BGR image + camera_info + static TF)
to the calibration_status_classifier node and capture its /diagnostics result.
usage: pub_capture.py <data_dir> <calibrated|miscalibrated> <out_json> [timeout_s]"""
import gzip
import json
import sys
import time

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import TransformStamped
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster

W, H = 2880, 1860


def load(d, name, dt):
    with gzip.open(f"{d}/{name}", "rb") as f:
        return np.frombuffer(f.read(), dtype=dt)


def main():
    data_dir, which, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
    tmo = float(sys.argv[4]) if len(sys.argv) > 4 else 900.0
    rclpy.init()
    node = rclpy.create_node("calib_test_pub")
    cloud_raw = load(data_dir, "pointcloud.dat.gz", np.uint8)
    img = load(data_dir, "image.dat.gz", np.uint8).reshape(H, W, 3)[:, :, ::-1].copy()  # rgb->bgr
    K = load(data_dir, f"camera_matrix_{which}.dat.gz", np.float64)
    Dc = load(data_dir, f"distortion_coefficients_{which}.dat.gz", np.float64)
    P = load(data_dir, f"projection_matrix_{which}.dat.gz", np.float64)
    T = load(data_dir, f"lidar_to_camera_tf_{which}.dat.gz", np.float64).reshape(4, 4)

    npts = cloud_raw.size // 16
    cloud = PointCloud2()
    cloud.header.frame_id = "base_link"
    cloud.height = 1
    cloud.width = npts
    cloud.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="intensity", offset=12, datatype=PointField.UINT8, count=1),
        PointField(name="return_type", offset=13, datatype=PointField.UINT8, count=1),
        PointField(name="channel", offset=14, datatype=PointField.UINT16, count=1),
    ]
    cloud.is_bigendian = False
    cloud.point_step = 16
    cloud.row_step = 16 * npts
    cloud.is_dense = True
    cloud.data = cloud_raw.tobytes()

    image = Image()
    image.header.frame_id = "optical_camera_link"
    image.height, image.width, image.encoding, image.step = H, W, "bgr8", W * 3
    image.data = img.tobytes()

    ci = CameraInfo()
    ci.header.frame_id = "optical_camera_link"
    ci.height, ci.width = H, W
    ci.distortion_model = "rational_polynomial"
    ci.d = [float(x) for x in Dc]
    ci.k = [float(x) for x in K]
    ci.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    ci.p = [float(x) for x in P]

    # lookupTransform(camera, lidar) must return T (maps lidar points into the camera frame):
    # parent = camera frame, child = lidar frame.
    tfb = StaticTransformBroadcaster(node)
    ts = TransformStamped()
    ts.header.frame_id = "optical_camera_link"
    ts.child_frame_id = "base_link"
    ts.transform.translation.x, ts.transform.translation.y, ts.transform.translation.z = map(
        float, T[:3, 3])
    R = T[:3, :3]
    # rotation matrix -> quaternion (numpy, no scipy dependency at runtime)
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        qw, qx, qy, qz = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            qw, qx, qy, qz = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
        elif i == 1:
            s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            qw, qx, qy, qz = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
        else:
            s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            qw, qx, qy, qz = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    ts.transform.rotation.x, ts.transform.rotation.y, ts.transform.rotation.z, ts.transform.rotation.w = map(
        float, (qx, qy, qz, qw))
    ts.header.stamp = node.get_clock().now().to_msg()
    tfb.sendTransform(ts)

    pc = node.create_publisher(PointCloud2, "/sensing/lidar/concatenated/pointcloud", qos_profile_sensor_data)
    pi = node.create_publisher(Image, "/sensing/camera/camera8/image_raw", qos_profile_sensor_data)
    pci = node.create_publisher(CameraInfo, "/sensing/camera/camera8/camera_info", qos_profile_sensor_data)
    results = []

    def on_diag(msg):
        for st in msg.status:
            if "calibration_status_classifier" not in st.name:
                continue
            kv = {v.key: v.value for v in st.values}
            if "Calibration confidence" in kv:
                results.append({"level": int.from_bytes(st.level, "little") if isinstance(st.level, bytes) else int(st.level),
                                "message": st.message, "kv": kv})
                print("DIAG", st.message, kv.get("Calibration confidence"), kv.get("Miscalibration confidence"),
                      kv.get("Number of points projected"), flush=True)

    node.create_subscription(DiagnosticArray, "/diagnostics", on_diag, 10)
    t0 = time.time()
    last = 0.0
    while time.time() - t0 < tmo and len(results) < 3:
        rclpy.spin_once(node, timeout_sec=0.05)
        if time.time() - last > 1.0:
            last = time.time()
            stamp = node.get_clock().now().to_msg()
            ci.header.stamp = stamp
            cloud.header.stamp = stamp
            image.header.stamp = stamp
            pci.publish(ci)
            pc.publish(cloud)
            pi.publish(image)
    json.dump({"which": which, "npts": int(npts), "results": results}, open(out_json, "w"), indent=1)
    print("captured", len(results))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
