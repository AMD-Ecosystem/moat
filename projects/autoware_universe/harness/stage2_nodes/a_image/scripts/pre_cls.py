#!/usr/bin/env python3
"""Replicates TrtClassifier::preprocess_opt (CPU path) for a list of ROIs; batch padded with ROI 0.
usage: pre_cls.py <image .npy RGB | image file> <rois.json> <out.npy> [batch=6]"""
import json, sys
import cv2
import numpy as np
src, rj, out = sys.argv[1:4]
B = int(sys.argv[4]) if len(sys.argv) > 4 else 6
rgb = np.load(src) if src.endswith(".npy") else cv2.cvtColor(cv2.imread(src), cv2.COLOR_BGR2RGB)
rois = json.load(open(rj))
mean = np.array([123.675, 116.28, 103.53], np.float32)
inv_std = (np.float32(1.0) / np.array([58.395, 57.12, 57.375], np.float32)).astype(np.float32)
IH = IW = np.float32(224)
crops = [rgb[r["y"]:r["y"] + r["h"], r["x"]:r["x"] + r["w"]] for r in rois]
while len(crops) % B:
    crops.append(crops[0])
X = np.zeros((len(crops), 3, 224, 224), np.float32)
for n, c in enumerate(crops):
    h, w = c.shape[:2]
    s = min(np.float32(IW / np.float32(w)), np.float32(IH / np.float32(h)))
    sz = (int(np.float32(w) * s), int(np.float32(h) * s))
    d = cv2.resize(np.ascontiguousarray(c), sz, 0, 0, cv2.INTER_LINEAR)
    d = cv2.copyMakeBorder(d, 0, 224 - d.shape[0], 0, 224 - d.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 0))
    X[n] = ((d.astype(np.float32) - mean) * inv_std).transpose(2, 0, 1)
np.save(out, X)
print(X.shape)
