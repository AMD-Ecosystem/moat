"""Shared helpers for the stage-1 end-to-end node probes.

Run with the environment and ONE install already sourced (see run.sh).
Node processes are started in their own session under `ulimit -c 0` and `timeout`,
their process-group ids are appended to a pid file, and they are killed at exit.
"""
import atexit
import os
import signal
import subprocess
import sys
import time

import numpy as np

PROBES = os.path.dirname(os.path.abspath(__file__))

_DT = {1: np.int8, 2: np.uint8, 3: np.int16, 4: np.uint16, 5: np.int32, 6: np.uint32,
       7: np.float32, 8: np.float64}
_NP2PF = {np.dtype(v): k for k, v in _DT.items()}

_procs = []
_pidfile = None


def set_domain(domain):
    os.environ['ROS_DOMAIN_ID'] = str(domain)


def pidfile(path):
    global _pidfile
    _pidfile = path


def launch(cmd, log, timeout_s=300):
    """Start `cmd` (a shell string) in a new session; return the Popen."""
    full = f'ulimit -c 0; exec timeout {timeout_s} {cmd}'
    f = open(log, 'w')
    p = subprocess.Popen(['bash', '-c', full], stdout=f, stderr=subprocess.STDOUT,
                         start_new_session=True)
    _procs.append(p)
    if _pidfile:
        with open(_pidfile, 'a') as pf:
            pf.write(f'{p.pid}\n')
    return p


def kill_all():
    for p in _procs:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
    t0 = time.time()
    for p in _procs:
        while p.poll() is None and time.time() - t0 < 8:
            time.sleep(0.1)
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
    _procs.clear()


atexit.register(kill_all)


def make_cloud(arr, frame_id, stamp_ns):
    """Build a PointCloud2 from a numpy structured array (packed)."""
    from sensor_msgs.msg import PointCloud2, PointField
    msg = PointCloud2()
    msg.header.frame_id = frame_id
    msg.header.stamp.sec = int(stamp_ns // 1_000_000_000)
    msg.header.stamp.nanosec = int(stamp_ns % 1_000_000_000)
    msg.height = 1
    msg.width = len(arr)
    fields = []
    for name in arr.dtype.names:
        dt, off = arr.dtype.fields[name][:2]
        fields.append(PointField(name=name, offset=off, datatype=_NP2PF[np.dtype(dt)], count=1))
    msg.fields = fields
    msg.is_bigendian = False
    msg.point_step = arr.dtype.itemsize
    msg.row_step = msg.point_step * len(arr)
    msg.data = arr.tobytes()
    msg.is_dense = True
    return msg


def cloud_to_np(msg):
    names, formats, offsets = [], [], []
    for f in msg.fields:
        names.append(f.name)
        formats.append(_DT[f.datatype])
        offsets.append(f.offset)
    dt = np.dtype({'names': names, 'formats': formats, 'offsets': offsets,
                   'itemsize': msg.point_step})
    n = msg.width * msg.height
    return np.frombuffer(bytes(msg.data), dtype=dt, count=n).copy()


def raw_bytes(msg):
    return np.frombuffer(bytes(msg.data), dtype=np.uint8).copy()


def sensor_qos(depth=5):
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
    return QoSProfile(depth=depth, reliability=ReliabilityPolicy.BEST_EFFORT,
                      history=HistoryPolicy.KEEP_LAST, durability=DurabilityPolicy.VOLATILE)


def reliable_qos(depth=10, transient=False):
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
    return QoSProfile(depth=depth, reliability=ReliabilityPolicy.RELIABLE,
                      history=HistoryPolicy.KEEP_LAST,
                      durability=DurabilityPolicy.TRANSIENT_LOCAL if transient
                      else DurabilityPolicy.VOLATILE)


class Collector:
    def __init__(self, node, topic, msg_type, qos):
        self.msgs = []
        self.sub = node.create_subscription(msg_type, topic, self.msgs.append, qos)
        self.topic = topic


def spin_until(node, cond, timeout_s, period=0.02):
    import rclpy
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        rclpy.spin_once(node, timeout_sec=period)
        if cond():
            return True
    return False


def wait_matched(node, pubs, subs, timeout_s=30):
    """Wait until every publisher has a subscriber and every subscription a publisher."""
    def ok():
        return (all(p.get_subscription_count() > 0 for p in pubs) and
                all(node.count_publishers(s.topic) > 0 for s in subs))
    if not spin_until(node, ok, timeout_s):
        state = [(p.topic_name, p.get_subscription_count()) for p in pubs] + \
                [(s.topic, node.count_publishers(s.topic)) for s in subs]
        raise RuntimeError(f'discovery timed out: {state}')
    # settle a little so the negotiated/compatible paths finish setting up
    spin_until(node, lambda: False, 1.0)


def params_args(d):
    out = []
    for k, v in d.items():
        if isinstance(v, bool):
            s = 'true' if v else 'false'
        elif isinstance(v, (list, tuple)):
            items = []
            for x in v:
                if isinstance(x, bool):
                    items.append('true' if x else 'false')
                else:
                    items.append(repr(float(x)) if isinstance(x, float) else str(x))
            s = '[' + ','.join(items) + ']'
        else:
            s = str(v)
        out.append(f"-p '{k}:={s}'")
    return ' '.join(out)


def die(msg):
    print('PROBE-ERROR:', msg, file=sys.stderr)
    kill_all()
    sys.exit(2)


def remaps(d):
    """Quoted remap arguments (an unquoted ~/ would be tilde-expanded by bash)."""
    return ' '.join(f"-r '{k}:={v}'" for k, v in d.items())
