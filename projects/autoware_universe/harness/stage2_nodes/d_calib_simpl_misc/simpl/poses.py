"""Write in/poses.json: per frame, agent hex id -> (x, y, yaw) of the TrackedObject pose (map frame)."""
import json, math, sys
from autoware_perception_msgs.msg import TrackedObjects
from rclpy.serialization import deserialize_message
d = sys.argv[1]; out = {}
for k in range(int(sys.argv[2])):
    m = deserialize_message(open(f"{d}/in/objects_{k}.ser", "rb").read(), TrackedObjects)
    out[k] = {}
    for o in m.objects:
        q = o.kinematics.pose_with_covariance.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        p = o.kinematics.pose_with_covariance.pose.position
        out[k]["".join(f"{b:02x}" for b in o.object_id.uuid)] = (p.x, p.y, yaw)
json.dump(out, open(f"{d}/in/poses.json", "w"))
