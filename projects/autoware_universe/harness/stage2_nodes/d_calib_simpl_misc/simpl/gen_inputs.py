#!/usr/bin/env python3
"""Generate the deterministic SIMPL scenario on the autoware_test_utils test_map: 12 frames
(dt 0.1 s) of TrackedObjects (5 agents moving at constant velocity on/near lanes) and a static
ego Odometry. Writes serialized messages to <outdir>.  usage: gen_inputs.py <outdir>"""
import math
import os
import sys

from autoware_perception_msgs.msg import (ObjectClassification, Shape, TrackedObject,
                                          TrackedObjectKinematics, TrackedObjects)
from nav_msgs.msg import Odometry
from rclpy.serialization import serialize_message

NF = 12
DT = 0.1
out = sys.argv[1]
os.makedirs(out, exist_ok=True)

C = ObjectClassification
# (label, x0, y0, z, yaw_deg, speed, size)
AGENTS = [
    (C.CAR, 3780.0, 73753.7, 19.3, 27.6, 8.0, (4.5, 1.9, 1.6)),
    (C.CAR, 3805.0, 73763.9, 19.4, 207.6, 6.0, (4.5, 1.9, 1.6)),
    (C.PEDESTRIAN, 3760.0, 73755.0, 19.3, 90.0, 1.2, (0.6, 0.6, 1.7)),
    (C.TRUCK, 3775.0, 73728.0, 19.4, -62.4, 5.0, (8.0, 2.5, 3.0)),
    (C.BICYCLE, 3758.0, 73742.0, 19.3, 27.7, 4.0, (1.8, 0.6, 1.6)),
]


def quat(yaw):
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)


def stamp(k):
    t = 1000.0 + k * DT
    return int(t), int(round((t - int(t)) * 1e9))


for k in range(NF):
    msg = TrackedObjects()
    msg.header.frame_id = "map"
    msg.header.stamp.sec, msg.header.stamp.nanosec = stamp(k)
    for i, (lab, x0, y0, z, yd, v, sz) in enumerate(AGENTS):
        yaw = math.radians(yd)
        o = TrackedObject()
        o.object_id.uuid = [i + 1] * 16
        o.existence_probability = 0.9
        c = ObjectClassification()
        c.label = lab
        c.probability = 1.0
        o.classification = [c]
        kin = o.kinematics
        kin.orientation_availability = TrackedObjectKinematics.AVAILABLE
        p = kin.pose_with_covariance.pose
        p.position.x = x0 + v * math.cos(yaw) * k * DT
        p.position.y = y0 + v * math.sin(yaw) * k * DT
        p.position.z = z
        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = quat(yaw)
        kin.twist_with_covariance.twist.linear.x = v  # object-local frame
        o.shape.type = Shape.BOUNDING_BOX
        o.shape.dimensions.x, o.shape.dimensions.y, o.shape.dimensions.z = sz
        msg.objects.append(o)
    open(f"{out}/objects_{k}.ser", "wb").write(serialize_message(msg))

od = Odometry()
od.header.frame_id = "map"
od.header.stamp.sec, od.header.stamp.nanosec = stamp(0)
od.child_frame_id = "base_link"
yaw = math.radians(27.7)
od.pose.pose.position.x, od.pose.pose.position.y, od.pose.pose.position.z = 3765.0, 73746.0, 19.3
q = quat(yaw)
od.pose.pose.orientation.x, od.pose.pose.orientation.y, od.pose.pose.orientation.z, od.pose.pose.orientation.w = q
od.twist.twist.linear.x = 0.0
open(f"{out}/odom.ser", "wb").write(serialize_message(od))
print("wrote", NF, "frames to", out)
