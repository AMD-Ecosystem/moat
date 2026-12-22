# Stage-2 node runs: image nodes (a_img), val5 at c8e5850f

Host: MI300X gfx942, HIP_VISIBLE_DEVICES=6 (as set by the dispatcher), ROS_DOMAIN_ID=81, ws_h Release -DAUTOWARE_HIP=ON (fork moat-port c8e5850f, underlay autoware_cuda moat-fix-14 139e1970, cuda_blackboard 2a121244), ROCm 10.2 SDK, MIGraphX 2.19.0, CPU ORT 1.32 ($FLEET_VENV). Date 2026-12-22. AMD_SERIALIZE_KERNEL and HSA_ENABLE_INTERRUPT not set.

D = $J/w/s2nodes/a_img (J = /var/lib/jenkins/fleet/jobs/mi300b-20261221-204441-val5-autoware-universe-gfx942-prompt). Method and scripts are the 6dadb250 ones ($H/stage2_nodes/a_image), copied to D/scripts, D/params, D/data with paths rewritten. Changes vs the 6dadb250 harness:
- `scripts/env.sh` sources $J/env/env.sh, the underlay setup and ws_h (no /tmp alias in this run).
- In this ws_h the install is merged, so the yolox remap csv paths in params/yolox_*.yaml are `$J/w/ws_h/install/share/autoware_tensorrt_yolox/config/...` (was `install/autoware_tensorrt_yolox/share/...`). Same files.
- `scripts/run_node.sh` counts `failed to set the handler` over the full stream into logs/<tag>.handler via a tee process substitution.
- `scripts/job.sh` (rewritten from the missing 6dadb250 job.sh, same structure): three chains in parallel (classifier fp32 -> fp16; yolox seg fp32 -> seg fp16 -> tl fp32; fine detector fp32 -> fp16), each node under `ulimit -c 0` + `timeout 1600`, AMD_LOG_LEVEL=3 for all 7 runs, stopped by `pkill -f -- "--params-file $D/params/<tag>.yaml"`.
- ROI files: the committed `data/ti_rois.json` and `data/fd_rois.json` (same as 6dadb250), so ROI-level numbers are comparable. Inputs: `data/test_image.jpg` = `src_head/perception/autoware_tensorrt_yolox/test/test_image.jpg`; `data/tl_scene.npy` + `tl_rois.json` from `gen_tl_image.py data src_head/perception/autoware_traffic_light_classifier/test/test_data/traffic_light_normal.png` (deterministic). `data/test_image_bgr.npy` = cv2.imread(test_image.jpg); `data/tl_scene_bgr.npy` = tl_scene.npy[..., ::-1].
- Scratch model dir `models/{tlc,yolox,tlfd}`: symlinks to the HF onnx under $J/env/models/hf plus copies of the label/colormap files; no .mxr present before the first run (find: 0), so every program is compiled fresh in this run.

Command: `ulimit -c 0; timeout 5400 bash scripts/job.sh > logs/job.out 2>&1` (from D).

## Run overview

job.sh ran 05:20:19-05:25:27. Every node log shows `Starting to build engine` / `compiling the MIGraphX program` once, and 7 new programs were written in models/ (tlc fp32 05:20:50, tlc fp16 05:21:27, seg fp32 05:21:28, seg fp16 05:22:50, tlfd fp32 05:22:20, tlfd fp16 05:24:37, tl-detector fp32 05:24:59). All 7 .mxr (+ .mxr.key) were deleted after the runs. Every fresh-compile launch published output; first outputs after 32 s (tlc fp32), 31 s (tlc fp16), 77 s (seg fp32), 82 s (seg fp16), 123 s (tlfd fp32), 132 s (tlfd fp16), 146 s (tl fp32) (6dadb250: 32/31/67/61/119/127/131 s; this run had three compiles in parallel on a shared GPU, same as before).

Handler errors (`failed to set the handler`, full stream, logs/<tag>.handler): 0 in all 7 runs. `grep -ciE "error|exception|fail"` on the 7 filtered node logs: 0.

Reference outputs: logs/ref_<tag>.txt; io logs logs/io_<tag>.txt; kernel counts logs/<tag>.shaders.

## 1. autoware_traffic_light_classifier (classifier_type 1, CNN, mobilenetv2 batch 6)

Commands (job.sh function `cls`; fp16 identical with tlc_fp16.yaml and --n 2):
```
scripts/run_node.sh tlc_fp32 1600 ros2 run autoware_traffic_light_classifier traffic_light_classifier_node --ros-args -r __node:=a_tlc_node -r ~/input/image:=/a_tlc/image -r ~/input/rois:=/a_tlc/rois -r ~/output/traffic_signals:=/a_tlc/out --params-file $D/params/tlc_fp32.yaml
/usr/bin/python3 scripts/run_io.py --mode cls --image data/test_image.jpg --rois data/ti_rois.json --out data/tlc_fp32_ti.json --n 3 --timeout 1400
/usr/bin/python3 scripts/run_io.py --mode cls --image data/tl_scene.npy --rois data/tl_rois.json --out data/tlc_fp32_scene.json --n 3 --timeout 200
/usr/bin/python3 scripts/pre_cls.py data/test_image.jpg data/ti_rois.json data/cls_ti_in.npy   (and data/tl_scene.npy data/tl_rois.json data/cls_scene_in.npy)
$FLEET_VENV/bin/python -I scripts/ref_cls.py models/tlc/traffic_light_classifier_mobilenetv2_batch_6.onnx data/cls_ti_in.npy models/tlc/lamp_labels.txt data/tlc_fp32_ti.json data/ti_rois.json   (and cls_scene_in.npy / tlc_fp32_scene.json / tl_rois.json)
```
Parameters: as 6dadb250 (shipped car_traffic_light_classifier.param.yaml values + classifier_type 1, HF model/labels; precision fp32 tight run and fp16 shipped). Reference: numpy/OpenCV 4.6 replica of `TrtClassifier::preprocess_opt` + CPU ORT 1.32 + upstream argmax decode.

| run | input | outputs | class agreement | max abs conf diff vs CPU ORT (this run) | 6dadb250 |
|---|---|---|---|---|---|
| fp32 | test_image.jpg | 3 x 6 | 18/18 | 3.31e-06 (ROI 15, 0.412524 vs 0.412527); others <= 1.2e-07 | 18/18, 3.87e-06 (ROI 15) |
| fp32 | synthetic scene | 3 x 6 | 18/18 | 1.19e-07 | 18/18, 1.19e-07 |
| fp16 | test_image.jpg | 2 x 6 | 12/12 | 1.01e-02 (ROI 15, 0.4025 vs 0.4125, same class red,right, 2 elements red-circle + green-right as before); others <= 7.2e-07 | 12/12, 1.09e-02 (ROI 15) |
| fp16 | synthetic scene | 2 x 6 | 12/12 | 7.39e-06 | 12/12, 7.39e-06 |

(ref_cls.py prints "agree 10" for fp16 test_image only because its ok-test also requires |dconf| < 1e-2 and ROI 15 is at 1.0e-02; the class matches in both frames, as at 6dadb250.) Ground truth: 3 red car lights -> red (>= 0.99994), tree/road -> unknown, 6 scene lights correct (>= 0.9996).

Frame-to-frame: fp32 outputs identical across the 3 frames (both inputs). fp16: synthetic scene frames differ by at most 4.8e-07; test_image ROI 15 differs by 6.5e-05 between the two frames (0.402482 vs 0.402417), all other ROIs identical to 6 decimals. 6dadb250 reported identical frames for every run. Explanation: run-to-run drift of the freshly tuned fp16 program on a low-confidence (0.40) crop, the same class of effect 6dadb250 saw for yolox fp16 (1.5e-03 across frames); the classifier's preprocess is CPU code (below), so no port kernel is on this path. The classifier has no layer-normalization trigger node, so the underlay change 18726d6 -> 139e197 does not change this program; the CPU-reference numbers (1.01e-02 vs 1.09e-02 on ROI 15, 7.39e-06 identical on the scene) are within that drift. Not a defect.

Kernels (logs/tlc_fp32.shaders, tlc_fp16.shaders): MIGraphX kernels only; softmax `add_reduce_max_sub_exp_reduce_sum_div_kernel` x6 (fp32, 6 inferences) and `convert_convert_add_reduce_max_sub_exp_reduce_sum_div_kernel` x4 (fp16, 4 inferences), `layout_kernel` x6 / x4. No autoware_tensorrt_classifier kernel, as at 6dadb250: `TrtClassifier::doInference` still calls `preprocess_opt` (`src_head/perception/autoware_tensorrt_classifier/src/tensorrt_classifier.cpp:378`, CPU) and `preprocessGpu` (`:265`) has no caller.

Verdict: PASS (fp32 and fp16). Agrees with 6dadb250.

## 2. autoware_tensorrt_yolox, seg16cls (yolox.launch.xml default)

Commands (fp16 identical with yolox_seg_fp16.yaml); C = $J/w/ws_h/install/share/autoware_tensorrt_yolox/config:
```
scripts/run_node.sh yolox_seg_fp32 1600 ros2 run autoware_tensorrt_yolox autoware_tensorrt_yolox_node_exe --ros-args -r __node:=a_yolox_node -r ~/in/image:=/a_yolox/image -r ~/out/objects:=/a_yolox/objects -r ~/out/mask:=/a_yolox/mask --params-file $D/params/yolox_seg_fp32.yaml
/usr/bin/python3 scripts/run_io.py --mode yolox --image data/test_image.jpg --out data/yolox_seg_fp32.json --n 6 --timeout 1400
$FLEET_VENV/bin/python -I scripts/yolox_ref.py full models/yolox/yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls.onnx data/test_image_bgr.npy models/yolox/label.txt $C/roi_label_remap.csv data/yolox_seg_fp32.json data/yolox_seg_fp32_mask.npy
/usr/bin/python3 scripts/f2f_yolox.py data/yolox_seg_fp32.json   (new: frame-to-frame spread)
```
Parameters: as 6dadb250 (precision int8 -> fp32 / fp16; is_roi_overlap_segmentation false so the mask is the raw argmax). Reference: numpy replica of the GPU letterbox kernel + CPU ORT + upstream decode/NMS + roi_label_remap; semseg argmax rule over 960x620.

- fp32: 6 frames, 14/14 matched every frame, same labels, max box diff 0 px, max score diff 7.15e-07 (6dadb250: 14/14 x 6, 0 px, 8.94e-07); mask 0 / 595,200 px differ, same 14 classes (6dadb250: 0). Frame-to-frame score spread 7.15e-07, boxes identical (6dadb250: 5.4e-07).
- fp16: 6 frames, 14/14 matched, 0 px, max score diff 2.67e-03 (6dadb250: 3.58e-03); mask 482 / 595,200 px (0.081%) differ, all low-margin (CPU top1-top2 margin median 3.1e-03, max 4.1e-02), same class set (6dadb250: 466 px, 0.078%, median 3.0e-03, max 3.7e-02). Frame-to-frame score spread 1.19e-03, boxes identical (6dadb250: 1.5e-03).
- The differences vs 6dadb250 (fp16 max score diff 2.67e-03 vs 3.58e-03, mask 482 vs 466 px) are within the fresh-tuned program drift both runs see across frames of one process (1.2e-03 / 1.5e-03); the model has no layer-normalization trigger node, so the underlay rule does not apply to it.

Kernels: `autoware::tensorrt_yolox::resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel` x6 and `autoware::tensorrt_yolox::argmax_gpu_kernel` x6 in both the fp32 and fp16 runs (one per frame), plus MIGraphX/MIOpen kernels. Handler errors 0 / 0.

Verdict: PASS (fp32 and fp16). Agrees with 6dadb250.

## 3. autoware_tensorrt_yolox, yolox_s_car_ped_tl_detector_960_960_batch_1 (fp32)

Command: as section 2 with params/yolox_tl_fp32.yaml, run_io `--n 16` (captured 26 frames before the stop), reference `yolox_ref.py full models/yolox/yolox_s_car_ped_tl_detector_960_960_batch_1.onnx data/test_image_bgr.npy models/yolox/car_ped_tl_detector_labels.txt $C/traffic_light_roi_label_remap.csv data/yolox_tl_fp32.json`.

Result: 26 frames, 4/4 detections matched every frame (3 traffic_light on the red lights, 1 pedestrian_traffic_light on the green LED sign at (216,306,10,18) score 0.737), max box diff 0 px, max score diff 2.38e-07, frames identical (spread 0). 6dadb250: 4/4 x 16, 0 px, 1.79e-07, frames identical. The 1.8e-07 vs 2.4e-07 difference is one float32 ulp-level step at score ~0.9 between two independently tuned programs (49f57b12 also had 2.4e-07). Kernels: `resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel` x26 (one per frame). Handler errors 0.

Verdict: PASS. Agrees with 6dadb250.

## 4. autoware_traffic_light_fine_detector (tlr_car_ped_yolox_s_batch_6)

Commands (fp16 identical with tlfd_fp16.yaml and --n 2):
```
scripts/run_node.sh tlfd_fp32 1600 ros2 run autoware_traffic_light_fine_detector traffic_light_fine_detector_node --ros-args -r __node:=a_tlfd_node -r ~/input/image:=/a_tlfd/image -r ~/input/rois:=/a_tlfd/rough -r ~/expect/rois:=/a_tlfd/expect -r ~/output/rois:=/a_tlfd/out --params-file $D/params/tlfd_fp32.yaml
/usr/bin/python3 scripts/run_io.py --mode fd --image data/test_image.jpg --rois data/fd_rois.json --out data/tlfd_fp32_ti.json --n 3 --timeout 1400 --fd_margin 30
/usr/bin/python3 scripts/run_io.py --mode fd --image data/tl_scene.npy --rois data/tl_rois.json --out data/tlfd_fp32_scene.json --n 3 --timeout 200 --fd_margin 30
$FLEET_VENV/bin/python -I scripts/yolox_ref.py fd models/tlfd/tlr_car_ped_yolox_s_batch_6.onnx data/test_image_bgr.npy models/tlfd/tlr_labels.txt data/fd_rois.json 30 data/tlfd_fp32_ti.json   (and tl_scene_bgr.npy / tl_rois.json / tlfd_fp32_scene.json)
```
Parameters: shipped traffic_light_fine_detector.param.yaml (score 0.3, nms 0.65), precision fp32 and fp16 (shipped). Reference: numpy multi-scale letterbox replica + CPU ORT + decode + fitInFrame + detectionMatch.

- fp32: test_image 3 frames x 3 ROIs = 9, synthetic scene 3 x 6 = 18; all 27 node ROIs identical to the CPU reference (max coord diff 0): (605,130,72,55), (365,254,31,23), (734,261,30,21) on test_image, same values as 6dadb250. 6dadb250: 27 ROIs, 0 px.
- fp16: 2 x 3 + 2 x 6 = 18 ROIs, all identical to the CPU fp32 reference (0 px). 6dadb250: 18 ROIs, 0 px.

Kernels: `autoware::tensorrt_yolox::multi_scale_resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel` x6 (fp32, 6 batches) and x4 (fp16), plus MIGraphX kernels. Handler errors 0 / 0.

Verdict: PASS (fp32 and fp16). Agrees with 6dadb250.

## Summary

| node | model | precision | this run (c8e5850f) | 6dadb250 | handler errs | verdict |
|---|---|---|---|---|---|---|
| traffic_light_classifier | mobilenetv2 b6 | fp32 | 36/36 classes, max conf diff 3.3e-06 (ROI 15), scene 1.2e-07, frames identical | 36/36, 3.9e-06, scene 1.2e-07 | 0 | PASS |
| traffic_light_classifier | same | fp16 | 24/24 classes, 1.0e-02 on the 0.41-conf ROI 15, else <= 7.4e-06; ROI 15 frame drift 6.5e-05 | 24/24, 1.1e-02 on ROI 15, else <= 7.4e-06; frames identical | 0 | PASS |
| tensorrt_yolox | seg16cls | fp32 | 14/14 x 6, 0 px, score 7.2e-07, mask 0/595,200 | 14/14 x 6, 0 px, 8.9e-07, mask 0 | 0 | PASS |
| tensorrt_yolox | seg16cls | fp16 | 14/14 x 6, 0 px, score 2.7e-03, mask 482 px 0.081% (low margin) | 14/14 x 6, 0 px, 3.6e-03, mask 466 px 0.078% | 0 | PASS |
| tensorrt_yolox | car_ped_tl_detector b1 | fp32 | 4/4 x 26, 0 px, score 2.4e-07, frames identical | 4/4 x 16, 0 px, 1.8e-07 | 0 | PASS |
| traffic_light_fine_detector | tlr yolox b6 | fp32 | 27 ROIs, 0 px | 27 ROIs, 0 px | 0 | PASS |
| traffic_light_fine_detector | same | fp16 | 18 ROIs, 0 px | 18 ROIs, 0 px | 0 | PASS |

Port kernels seen: yolox `resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel` (seg fp32 x6, seg fp16 x6, tl fp32 x26), `argmax_gpu_kernel` (seg x6 each), `multi_scale_resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel` (tlfd x6 / x4); classifier preprocess kernels unreachable (unchanged). All differences vs 6dadb250 are at the level of fresh-tuned program drift; none of these models has a layer-normalization trigger node, so the underlay change 18726d6 -> 139e197 is not expected to change them and nothing indicates it did. No port defect found.

Cleanup: 7 .mxr (+ 7 .mxr.key) deleted from models/ (find: 0 left), .npy inputs/masks deleted (regenerable), no node, io or monitor process left (ps on D and the a_* node names: 0).
du -sh D = 1.1M
