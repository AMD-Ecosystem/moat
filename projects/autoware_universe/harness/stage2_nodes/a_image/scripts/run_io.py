#!/usr/bin/env python3
"""Publish a deterministic image (+ ROIs) to a node and capture its outputs.

modes:
  cls   : /a_tlc/image + /a_tlc/rois -> /a_tlc/out (TrafficLightArray)
  fd    : /a_tlfd/image + /a_tlfd/rough + /a_tlfd/expect -> /a_tlfd/out (TrafficLightRoiArray)
  yolox : /a_yolox/image -> /a_yolox/objects (DetectedObjectsWithFeature) + /a_yolox/mask
Saves the first N outputs as JSON (mask RLE decoded into an .npy beside it).
"""
import argparse
import json
import struct
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from tier4_perception_msgs.msg import (DetectedObjectsWithFeature, TrafficLightArray, TrafficLightRoi,
                                       TrafficLightRoiArray)

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True)
ap.add_argument("--image", required=True)
ap.add_argument("--rois")
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=2)
ap.add_argument("--timeout", type=float, default=900)
ap.add_argument("--fd_margin", type=int, default=30)
a = ap.parse_args()

if a.image.endswith(".npy"):
    rgb = np.load(a.image)
else:
    rgb = cv2.cvtColor(cv2.imread(a.image), cv2.COLOR_BGR2RGB)
rgb = np.ascontiguousarray(rgb)
H, W = rgb.shape[:2]
rois = json.load(open(a.rois)) if a.rois else []


def mk_roi(r, margin=0, ttype=0):
    m = TrafficLightRoi()
    x0 = max(r["x"] - margin, 0)
    y0 = max(r["y"] - margin, 0)
    x1 = min(r["x"] + r["w"] + margin, W)
    y1 = min(r["y"] + r["h"] + margin, H)
    m.roi.x_offset, m.roi.y_offset = int(x0), int(y0)
    m.roi.width, m.roi.height = int(x1 - x0), int(y1 - y0)
    m.traffic_light_id = int(r["id"])
    m.traffic_light_type = int(r.get("type", ttype))
    return m


class IO(Node):
    def __init__(self):
        super().__init__("a_image_io")
        self.results = []
        self.mask = None
        p = {"cls": "/a_tlc", "fd": "/a_tlfd", "yolox": "/a_yolox"}[a.mode]
        self.img_pub = self.create_publisher(Image, p + "/image", 1)
        if a.mode == "cls":
            self.roi_pub = self.create_publisher(TrafficLightRoiArray, p + "/rois", 1)
            self.create_subscription(TrafficLightArray, p + "/out", self.on_cls, 1)
        elif a.mode == "fd":
            self.rough_pub = self.create_publisher(TrafficLightRoiArray, p + "/rough", 1)
            self.expect_pub = self.create_publisher(TrafficLightRoiArray, p + "/expect", 1)
            self.create_subscription(TrafficLightRoiArray, p + "/out", self.on_fd, 1)
        else:
            self.create_subscription(DetectedObjectsWithFeature, p + "/objects", self.on_yolox, 1)
            self.create_subscription(Image, p + "/mask", self.on_mask, 1)
        self.timer = self.create_timer(1.0, self.tick)

    def tick(self):
        stamp = self.get_clock().now().to_msg()
        im = Image()
        im.header.stamp = stamp
        im.header.frame_id = "camera"
        im.height, im.width = H, W
        im.encoding = "rgb8"
        im.step = W * 3
        im.data = rgb.tobytes()
        if a.mode == "cls":
            ra = TrafficLightRoiArray()
            ra.header = im.header
            ra.rois = [mk_roi(r) for r in rois]
            self.roi_pub.publish(ra)
        elif a.mode == "fd":
            rough = TrafficLightRoiArray()
            rough.header = im.header
            rough.rois = [mk_roi(r, a.fd_margin) for r in rois]
            exp = TrafficLightRoiArray()
            exp.header = im.header
            exp.rois = [mk_roi(r) for r in rois]
            self.rough_pub.publish(rough)
            self.expect_pub.publish(exp)
        self.img_pub.publish(im)

    def on_cls(self, m):
        self.results.append([{"id": s.traffic_light_id, "type": s.traffic_light_type,
                              "elements": [{"color": e.color, "shape": e.shape, "status": e.status,
                                            "confidence": e.confidence} for e in s.elements]}
                             for s in m.signals])

    def on_fd(self, m):
        self.results.append([{"id": r.traffic_light_id, "type": r.traffic_light_type,
                              "x": r.roi.x_offset, "y": r.roi.y_offset, "w": r.roi.width, "h": r.roi.height}
                             for r in m.rois])

    def on_yolox(self, m):
        self.results.append([{"x": o.feature.roi.x_offset, "y": o.feature.roi.y_offset,
                              "w": o.feature.roi.width, "h": o.feature.roi.height,
                              "score": o.object.existence_probability,
                              "label": [c.label for c in o.object.classification]}
                             for o in m.feature_objects])

    def on_mask(self, m):
        # RLE: repeated (uint8 value, int32 run)
        d = bytes(m.data)
        vals = []
        for i in range(0, len(d) - 4, 5):
            v = d[i]
            n = struct.unpack("<i", d[i + 1:i + 5])[0]
            vals.append(np.full(n, v, np.uint8))
        flat = np.concatenate(vals) if vals else np.zeros(0, np.uint8)
        self.mask = (m.height, m.width, flat)


rclpy.init()
n = IO()
t0 = time.time()
while rclpy.ok() and len(n.results) < a.n and time.time() - t0 < a.timeout:
    rclpy.spin_once(n, timeout_sec=0.2)
if a.mode == "yolox":
    t1 = time.time()
    while n.mask is None and time.time() - t1 < 10:
        rclpy.spin_once(n, timeout_sec=0.2)
json.dump({"results": n.results, "image_hw": [H, W]}, open(a.out, "w"), indent=1)
if n.mask is not None:
    h, w, flat = n.mask
    print("mask", h, w, flat.size)
    if flat.size == h * w:
        np.save(a.out.replace(".json", "_mask.npy"), flat.reshape(h, w))
print("captured", len(n.results), "outputs after", round(time.time() - t0, 1), "s")
print(json.dumps(n.results[:1])[:3000])
n.destroy_node()
rclpy.shutdown()
sys.exit(0 if n.results else 1)
