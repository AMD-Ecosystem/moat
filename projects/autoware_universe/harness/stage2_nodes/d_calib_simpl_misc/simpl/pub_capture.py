#!/usr/bin/env python3
"""Feed the SIMPL node: LaneletMapBin (transient_local), ego Odometry (10 Hz), then the 12
TrackedObjects frames one at a time (waiting for each PredictedObjects output). Saves outputs.
usage: pub_capture.py <simpl_dir> <out_json>"""
import json
import sys
import time

import rclpy
from autoware_map_msgs.msg import LaneletMapBin
from autoware_perception_msgs.msg import PredictedObjects, TrackedObjects
from nav_msgs.msg import Odometry
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.serialization import deserialize_message

d, out = sys.argv[1], sys.argv[2]
NF = 12
rclpy.init()
node = rclpy.create_node("simpl_test_pub")
mapmsg = deserialize_message(open(f"{d}/map_bin.ser", "rb").read(), LaneletMapBin)
odom = deserialize_message(open(f"{d}/in/odom.ser", "rb").read(), Odometry)
frames = [deserialize_message(open(f"{d}/in/objects_{k}.ser", "rb").read(), TrackedObjects) for k in range(NF)]

pm = node.create_publisher(LaneletMapBin, "/simpl/input/vector_map", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
po = node.create_publisher(Odometry, "/localization/kinematic_state", 1)
pobj = node.create_publisher(TrackedObjects, "/simpl/input/objects", 1)
got = {}


def on_out(msg):
    key = msg.header.stamp.sec * 1000000000 + msg.header.stamp.nanosec
    objs = []
    for o in msg.objects:
        paths = [{"confidence": p.confidence, "xy": [[q.position.x, q.position.y] for q in p.path]}
                 for p in o.kinematics.predicted_paths]
        objs.append({"id": "".join(f"{b:02x}" for b in o.object_id.uuid), "paths": paths})
    got[key] = objs


node.create_subscription(PredictedObjects, "/simpl/output/objects", on_out, 10)
pm.publish(mapmsg)


def spin_for(sec):
    t = time.time()
    last = 0
    while time.time() - t < sec:
        rclpy.spin_once(node, timeout_sec=0.02)
        if time.time() - last > 0.1:
            last = time.time()
            po.publish(odom)


# wait for node to come up (engine build) and subscribe
t0 = time.time()
while pobj.get_subscription_count() == 0 and time.time() - t0 < 900:
    spin_for(0.5)
# the node answers a parameter service only once its constructor (engine setup) returned and it spins
from rcl_interfaces.srv import ListParameters
cli = node.create_client(ListParameters, "/simpl/list_parameters")
while time.time() - t0 < 900:
    if cli.wait_for_service(timeout_sec=0.5):
        fut = cli.call_async(ListParameters.Request())
        t1 = time.time()
        while not fut.done() and time.time() - t1 < 5:
            spin_for(0.1)
        if fut.done():
            break
    spin_for(0.5)
print("node subscribed and spinning after", round(time.time() - t0, 1), "s", flush=True)
spin_for(3.0)
for k, f in enumerate(frames):
    key = f.header.stamp.sec * 1000000000 + f.header.stamp.nanosec
    pobj.publish(f)
    t = time.time()
    while key not in got and time.time() - t < 15:
        spin_for(0.05)
    print("frame", k, "output" if key in got else "NO OUTPUT",
          [len(o["paths"]) for o in got.get(key, [])], flush=True)
    spin_for(0.2)
res = [{"frame": k, "objects": got.get(f.header.stamp.sec * 1000000000 + f.header.stamp.nanosec)} for k, f in enumerate(frames)]
json.dump(res, open(out, "w"))
node.destroy_node()
rclpy.shutdown()
