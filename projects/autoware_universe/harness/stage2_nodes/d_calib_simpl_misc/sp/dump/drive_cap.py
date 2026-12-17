# Drive autoware_camera_streampetr_node: static TFs base_link -> camera<i>_optical_link (5 cameras at
# 72 degree steps), map -> base_link moving 0.5 m per frame, and per frame 5 CameraInfo + rgb8 640x480
# images (seeded noise over a gradient), cameras 1-4 before the anchor camera 0. Counts published
# DetectedObjects and prints a summary line per output.
# usage: python3 drive_cap.py <frames> <period_s> <out.json>
import json, math, sys, time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import TransformStamped
from tf2_msgs.msg import TFMessage
from autoware_perception_msgs.msg import DetectedObjects

FRAMES, PERIOD = int(sys.argv[1]), float(sys.argv[2])
W, H = 640, 480

def quat_from_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r/2), math.sin(r/2), math.cos(p/2), math.sin(p/2), math.cos(y/2), math.sin(y/2)
    return (sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy, cr*cp*cy + sr*sp*sy)

class Driver(Node):
    def __init__(self):
        super().__init__('sp_driver')
        self.info_pubs = [self.create_publisher(CameraInfo, f'/sensing/camera/camera{i}/camera_info', qos_profile_sensor_data) for i in range(5)]
        self.img_pubs = [self.create_publisher(Image, f'/sensing/camera/camera{i}/image_rect_color', qos_profile_sensor_data) for i in range(5)]
        self.tf_pub = self.create_publisher(TFMessage, '/tf', 100)
        self.tf_static_pub = self.create_publisher(TFMessage, '/tf_static', QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.outputs = []
        self.rec = []
        self.create_subscription(DetectedObjects, '/stream_petr/output/objects', self.on_objects, 10)
        rng = np.random.default_rng(0)
        grad = np.linspace(0, 160, W, dtype=np.float32)[None, :, None] + np.linspace(0, 60, H, dtype=np.float32)[:, None, None]
        self.images = [np.clip(grad + rng.normal(0, 30, (H, W, 3)), 0, 255).astype(np.uint8) for _ in range(5)]

    def on_objects(self, msg):
        self.outputs.append(msg)
        self.rec.append({'stamp': [msg.header.stamp.sec, msg.header.stamp.nanosec], 'objects': [
            {'label': o.classification[0].label, 'score': o.existence_probability,
             'pos': [o.kinematics.pose_with_covariance.pose.position.x, o.kinematics.pose_with_covariance.pose.position.y, o.kinematics.pose_with_covariance.pose.position.z],
             'dims': [o.shape.dimensions.x, o.shape.dimensions.y, o.shape.dimensions.z],
             'qzw': [o.kinematics.pose_with_covariance.pose.orientation.z, o.kinematics.pose_with_covariance.pose.orientation.w]} for o in msg.objects]})
        labels = {}
        for o in msg.objects:
            c = max(o.classification, key=lambda c: c.probability)
            labels[c.label] = labels.get(c.label, 0) + 1
        print(f'OUTPUT {len(self.outputs)} stamp {msg.header.stamp.sec}.{msg.header.stamp.nanosec:09d} objects {len(msg.objects)} labels {labels}', flush=True)

    def static_tfs(self, stamp):
        msgs = []
        for i in range(5):
            t = TransformStamped(); t.header.stamp = stamp; t.header.frame_id = 'base_link'; t.child_frame_id = f'camera{i}/camera_optical_link'
            yaw = math.radians(72 * i)
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = 1.0 * math.cos(yaw), 1.0 * math.sin(yaw), 1.6
            # optical frame: z forward along yaw, x right, y down
            q = quat_from_rpy(-math.pi / 2, 0.0, yaw - math.pi / 2)
            t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = q
            msgs.append(t)
        self.tf_static_pub.publish(TFMessage(transforms=msgs))

    def frame(self, k):
        stamp = self.get_clock().now().to_msg()
        t = TransformStamped(); t.header.stamp = stamp; t.header.frame_id = 'map'; t.child_frame_id = 'base_link'
        t.transform.translation.x = 0.5 * k; t.transform.rotation.w = 1.0
        self.tf_pub.publish(TFMessage(transforms=[t]))
        for i in [1, 2, 3, 4, 0]:
            info = CameraInfo(); info.header.stamp = stamp; info.header.frame_id = f'camera{i}/camera_optical_link'
            info.width, info.height = W, H
            info.k = [500.0, 0.0, W / 2, 0.0, 500.0, H / 2, 0.0, 0.0, 1.0]
            info.p = [500.0, 0.0, W / 2, 0.0, 0.0, 500.0, H / 2, 0.0, 0.0, 0.0, 1.0, 0.0]
            info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            info.distortion_model = 'plumb_bob'; info.d = [0.0] * 5
            self.info_pubs[i].publish(info)
            img = Image(); img.header = info.header; img.width, img.height = W, H; img.encoding = 'rgb8'; img.step = W * 3
            img.data = np.roll(self.images[i], 4 * k, axis=1).tobytes()
            self.img_pubs[i].publish(img)
            time.sleep(0.005)

rclpy.init()
d = Driver()
d.static_tfs(d.get_clock().now().to_msg())
end = time.time() + 30
while time.time() < end and d.count_subscribers('/sensing/camera/camera0/image_rect_color') == 0:
    rclpy.spin_once(d, timeout_sec=0.1)
print('subscribers', d.count_subscribers('/sensing/camera/camera0/image_rect_color'), flush=True)
for _ in range(10):
    rclpy.spin_once(d, timeout_sec=0.1)
for k in range(FRAMES):
    d.frame(k)
    t0 = time.time()
    while time.time() - t0 < PERIOD:
        rclpy.spin_once(d, timeout_sec=0.02)
t0 = time.time()
while time.time() - t0 < 5:
    rclpy.spin_once(d, timeout_sec=0.05)
print(f'SUMMARY frames {FRAMES} outputs {len(d.outputs)}', flush=True)
json.dump(d.rec, open(sys.argv[3], 'w'))
d.destroy_node(); rclpy.shutdown()
