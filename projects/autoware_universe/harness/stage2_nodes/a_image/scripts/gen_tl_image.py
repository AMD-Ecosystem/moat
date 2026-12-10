#!/usr/bin/env python3
"""Deterministic synthetic traffic-light scene (RGB) plus ROI list.

Writes <out>/tl_scene.npy (HxWx3 uint8, RGB) and <out>/tl_rois.json.
"""
import json
import sys

import cv2
import numpy as np

out = sys.argv[1]
W, H = 1280, 960
img = np.zeros((H, W, 3), np.uint8)
# sky gradient top, gray road bottom
for y in range(H):
    t = y / H
    img[y, :] = (int(110 + 60 * (1 - t)), int(140 + 50 * (1 - t)), int(170 + 50 * (1 - t))) if y < 600 else (90, 90, 95)

LIT = {"green": (40, 230, 170), "yellow": (255, 190, 0), "red": (255, 40, 30)}
OFF = (45, 45, 45)
rois = []
# (x, y, lamp radius, lit color index 0=green 1=yellow 2=red (left to right: green, yellow, red))
lights = [(150, 200, 22, "red"), (500, 150, 26, "green"), (850, 250, 20, "yellow"), (980, 120, 30, "red"),
          (300, 420, 18, "green")]
for i, (x, y, r, lit) in enumerate(lights):
    pad = int(r * 0.5)
    w = 6 * r + 4 * pad
    h = 2 * r + 2 * pad
    cv2.rectangle(img, (x, y), (x + w, y + h), (25, 25, 28), -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (70, 70, 70), 2)
    for k, name in enumerate(["green", "yellow", "red"]):
        cx = x + pad + r + k * (2 * r + pad)
        cy = y + h // 2
        col = LIT[name] if name == lit else OFF
        cv2.circle(img, (cx, cy), r, col, -1, lineType=cv2.LINE_AA)
        if name == lit:
            cv2.circle(img, (cx - r // 3, cy - r // 3), max(r // 4, 2), (255, 255, 230), -1, lineType=cv2.LINE_AA)
    # ROI = housing with a small margin
    m = 4
    rois.append({"id": i + 1, "x": x - m, "y": y - m, "w": w + 2 * m, "h": h + 2 * m, "truth": lit})
# paste the package's real green traffic-light crop (BGR png) as ROI 6
crop = cv2.cvtColor(cv2.imread(sys.argv[2]), cv2.COLOR_BGR2RGB)
ch, cw = crop.shape[:2]
img[500:500 + ch, 600:600 + cw] = crop
rois.append({"id": 6, "x": 600, "y": 500, "w": cw, "h": ch, "truth": "green (package test crop)"})
np.save(f"{out}/tl_scene.npy", img)
cv2.imwrite(f"{out}/tl_scene.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
json.dump(rois, open(f"{out}/tl_rois.json", "w"), indent=1)
print(json.dumps(rois))
