# Stage-2 node runs: image nodes (a_image)

Host: MI300X gfx942, HIP_VISIBLE_DEVICES=3, ROS_DOMAIN_ID=81, ws_h Release -DAUTOWARE_HIP=ON (fork moat-port 49f57b12f). All scripts under `$J/w/s2nodes/a_image/scripts`, inputs/outputs under `data/`, node logs (AMD log lines filtered out) and kernel-name counts under `logs/`. Scratch model dir `models/` holds symlinks to the HF onnx files, copies of label/param files, and the new .mxr programs compiled for these runs.

Common harness:
- `scripts/env.sh`: sources env.sh + ws_h setup, ROS_DOMAIN_ID=81, HOME=$AW_HOME.
- `scripts/run_node.sh <tag> <secs> <cmd>`: runs the node under `ulimit -c 0`, `timeout`, AMD_LOG_LEVEL=3 (0 where noted); keeps `logs/<tag>.log` (non-AMD lines) and `logs/<tag>.shaders` (`grep -oE 'ShaderName : ...' | sort | uniq -c`).
- `scripts/run_io.py --mode cls|fd|yolox`: rclpy publisher (1 Hz, image as rgb8, ROI arrays with the same stamp for exact sync) + subscriber; stores the first N node outputs as JSON (yolox: RLE mask decoded to .npy).

Inputs:
- `data/tl_scene.npy/png` from `scripts/gen_tl_image.py`: 1280x960 deterministic synthetic scene, 5 drawn horizontal 3-lamp lights (red, green, yellow, red, green lit) plus the package's real crop `autoware_traffic_light_classifier/test/test_data/traffic_light_normal.png` (green) pasted at (600,500); ROIs in `data/tl_rois.json`.
- `data/test_image.jpg`: copy of `autoware_tensorrt_yolox/test/test_image.jpg` (1280x827 real street scene, Tokyo Big Sight, three red car traffic lights, trucks, car, pedestrians, cyclist). ROIs for the classifier in `data/ti_rois.json`: 3 hand-placed boxes on the real lights + 3 non-light boxes (trees, green sign, road).

## 1. autoware_traffic_light_classifier (classifier_type 1, CNN)

Command (fp32; fp16 identical with `params/tlc_fp16.yaml`):
```
scripts/run_node.sh tlc_fp32_run2 600 ros2 run autoware_traffic_light_classifier traffic_light_classifier_node --ros-args --params-file params/tlc_fp32.yaml -r __node:=a_tlc_node -r '~/input/image:=/a_tlc/image' -r '~/input/rois:=/a_tlc/rois' -r '~/output/traffic_signals:=/a_tlc/out'
python3 scripts/run_io.py --mode cls --image data/test_image.jpg --rois data/ti_rois.json --out data/tlc_fp32_ti.json --n 3
python3 scripts/pre_cls.py data/test_image.jpg data/ti_rois.json data/cls_ti_in.npy
$FLEET_VENV/bin/python -I scripts/ref_cls.py models/tlc/traffic_light_classifier_mobilenetv2_batch_6.onnx data/cls_ti_in.npy models/tlc/lamp_labels.txt data/tlc_fp32_ti.json data/ti_rois.json
```
Parameters: shipped `config/car_traffic_light_classifier.param.yaml` values (mean/std, exposure thresholds, traffic_light_type 0, approximate_sync false) plus the launch-file params classifier_type 1, model_path = HF `traffic_light_classifier_mobilenetv2_batch_6.onnx` (launch default for type 1; symlink in models/tlc), label_path = HF `lamp_labels.txt`, build_only false. Changed: precision fp16 -> fp32 for the tight run (fp16 run also done).

Reference: exact CPU replica. `pre_cls.py` replicates `TrtClassifier::preprocess_opt` (ROI crop of the RGB image, float32 scale = min(224/w, 224/h), truncating cv::Size, cv2 4.6 INTER_LINEAR resize (same OpenCV 4.6 as the node), zero pad bottom/right, (x - mean) * (1/std), NCHW, batch padded with ROI 0); `ref_cls.py` runs CPU ORT 1.32 on the same onnx and applies the upstream decode (argmax with max initialised to 0, labels split on ",", color/shape mapping). The model output is already softmax (row sums 1.0).

Results (6 ROIs per frame, batch 6 = one inference per frame):

| run | input | outputs compared | class agreement | max abs conf diff vs CPU ORT |
|---|---|---|---|---|
| fp32 | synthetic scene | 3 frames x 6 | 18/18 | 1.19e-07 |
| fp32 | test_image.jpg | 3 frames x 6 | 18/18 | 1.79e-07 |
| fp16 | test_image.jpg | 2 frames x 6 | 12/12 | 2.51e-03 (ROI 15, conf 0.8901 vs 0.8926) |
| fp16 | synthetic scene | 2 frames x 6 | 12/12 | 7.39e-06 |

Sanity vs ground truth: all 5 drawn lights and the package crop classified correctly (red/green/yellow/red/green/green, conf >= 0.9996); the 3 real red lights in test_image.jpg -> red circle (conf >= 0.99998); trees and road -> unknown; the green LED sign -> "red,right" (two elements red-circle + green-right, conf 0.8926 on both CPU and GPU; a meaningless ROI, same answer on both). fp32 run-to-run: identical except ROI 15 differing by 1.2e-07 between frames (last-ulp GPU reduction order).

Kernel-launch evidence (logs/tlc_fp32_run2.shaders, cached fp32 program, 3 inferences): MIGraphX kernels only -- mlir_convolution_broadcast_add_clip 102, mlir_convolution_add 30, mlir_convolution 24, mlir_reshape_dot 3, add_clip_mul_reduce_sum_kernel 3, add_reduce_max_sub_exp_reduce_sum_div_kernel (softmax) 3, layout_kernel 3, hip_fill_kernel 3, plus __amd_rocclr_copyBuffer 57. No autoware_tensorrt_classifier preprocess kernel launched.

Classifier GPU preprocess reachability (answer: NONE reaches it):
- `src_h/perception/autoware_tensorrt_classifier/src/tensorrt_classifier.cpp:374-380` `TrtClassifier::doInference` calls `preprocess_opt(images)` (CPU OpenCV resize + normalize, `:324-372`, ending in a host-to-device cudaMemcpy) then `feedforwardAndDecode`.
- `TrtClassifier::preprocessGpu` (`tensorrt_classifier.cpp:265`, the only caller of `resize_bilinear_letterbox_nhwc_to_nchw32_batch_gpu` at `:317`) has no caller: `grep -rn preprocessGpu` over `$J/w/src_h` (= ws_h/src, a symlink) and `$J/env/aw_ws/src` finds only its definition, its declaration (`include/autoware/tensorrt_classifier/tensorrt_classifier.hpp:102`) and a doc comment (`:79`); the other two hits are the unrelated `TrtYoloX::preprocessGpu` in autoware_tensorrt_yolox.
- `crop_resize_bilinear_letterbox_nhwc_to_nchw32_batch_gpu` and `multi_scale_resize_bilinear_letterbox_nhwc_to_nchw32_batch_gpu` of the classifier's `src/preprocess.cu:521,589` have no caller anywhere (grep hits only definitions/declarations in `preprocess.h:161,181`; the yolox hits are yolox's own copies).
- The only user of `TrtClassifier` is `autoware_traffic_light_classifier/src/classifier/cnn_classifier.cpp:43` (constructor) and `:68` (`classifier_->doInference`). The lamp recognizer (classifier_type 2, `cnn_lamp_recognizer.cpp`) does not use TrtClassifier.
- Consistent with the runtime log above: no classifier preprocess kernel appears.

Verdict: PASS (fp32 exact to 1.8e-07 against CPU ORT on 36 ROI classifications; fp16 12/12 + 12/12 same classes, max conf diff 2.5e-03).

## 2. autoware_tensorrt_yolox (autoware_tensorrt_yolox_node_exe)

Command (fp32, seg16cls model = yolox.launch.xml default):
```
scripts/run_node.sh yolox_seg_fp32_k 280 ros2 run autoware_tensorrt_yolox autoware_tensorrt_yolox_node_exe --ros-args -r __node:=a_yolox_node -r ~/in/image:=/a_yolox/image -r ~/out/objects:=/a_yolox/objects -r ~/out/mask:=/a_yolox/mask --params-file params/yolox_seg_fp32.yaml
python3 scripts/run_io.py --mode yolox --image data/test_image.jpg --out data/yolox_seg_fp32_k.json --n 3
$FLEET_VENV/bin/python -I scripts/yolox_ref.py full models/yolox/yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls.onnx data/test_image_bgr.npy models/yolox/label.txt <share>/config/roi_label_remap.csv data/yolox_seg_fp32_k.json data/yolox_seg_fp32_k_mask.npy
```
Parameters: shipped `config/yolox_s_plus_opt.param.yaml` + the yolox.launch.xml params (label.txt, semseg_color_map.csv, roi_label_remap.csv, roi_to_semseg_label_remap.csv from the package share). Changed: precision int8 -> fp32 (and fp16 for the second run); is_roi_overlap_segmentation true -> false so the published mask is the raw network argmax (the overlay is CPU code painting detection boxes into the mask); model_path/label paths -> scratch copies of the HF files. No preprocess parameter exists: the node always preprocesses on the GPU (`TrtYoloX::doInference` -> `preprocessGpu`, `src_h/perception/autoware_tensorrt_yolox/src/tensorrt_yolox.cpp:341`; there is no CPU preprocess path in this package and no `preprocess_on_gpu` parameter).

Reference: exact CPU replica (`scripts/yolox_ref.py`): numpy re-implementation of `resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel` (preprocess.cu: lroundf centroid indexing, the (1 + round(c) - c)/2 weights, the fma lerp with the intermediate truncation to int that `lerp1d(int, int, float)` performs, letterbox fill 114, BGR, norm 1.0), CPU ORT 1.32 on the same onnx, upstream `decodeOutputs` (grid/stride proposals, obj*cls > 0.35, sort, NMS 0.7 on int boxes, scale back, clamp, int truncation), roi_label_remap, and for semseg the `argmax_gpu_kernel` rule (strict `>` starting from 0.0) over the top-left 960x620 region.

Input: data/test_image.jpg (package test image, 1280x827; scale 0.75, letterbox to 960x620 + pad).

Results fp32 (3 frames each, two separate node launches): 14 detections per frame (cars, trucks, pedestrians, bicycle, one UNKNOWN), 14/14 matched to the CPU reference with identical labels and max box difference 0 px, max score diff 6.85e-07; semseg mask 620x960: 0 / 595200 pixels differ from CPU argmax, same 14 classes present. GPU frames identical to each other.

Kernel-launch evidence (logs/yolox_seg_fp32_k.shaders, cached fp32 program, 3 frames): `autoware::tensorrt_yolox::resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel` x3 and `autoware::tensorrt_yolox::argmax_gpu_kernel` x3 (the two port kernels on this path), plus 812 total launches of MIGraphX/MIOpen/rocBLAS (hipBLASLt Tensile Cijk_*) kernels (miopenSp3AsmConv, mlir_convolution*, igemm_fwd_gtcx3, add_relu*, softmax add_reduce_max_sub_exp_reduce_sum_div_kernel, etc.). `multi_scale_resize_bilinear_letterbox...` is exercised by the fine detector (section 3).

yolox-tiny.onnx: not run, as documented: it carries the EfficientNMS_TRT op, which the MIGraphX ONNX parser rejects ("Unknown operator: EfficientNMS_TRT"); recorded owed for stage 3 (notes.md, feature:yolox-efficientnms-trt-custom-op). The `feedforward`/`multiScaleFeedforward` (EfficientNMS) code paths are therefore not exercised.

First-launch anomaly (not reproduced): the very first fp32 launch (log tag yolox_seg_fp32_c) compiled and wrote the fp32 program (.mxr timestamp about 1.5 min after start) but published nothing for the next ~19 min until the harness killed it; its log was empty (stdout block-buffered into the pipe, so the reason is lost). Every later launch (cached program, RCUTILS_LOGGING_BUFFERED_STREAM=0) answered within 3-4 s. A fresh-compile launch is repeated below (tl-detector model, fp16) to see whether it recurs.

## 3. autoware_traffic_light_fine_detector (traffic_light_fine_detector_node)

Command (fp32):
```
scripts/run_node.sh tlfd_fp32_k 280 ros2 run autoware_traffic_light_fine_detector traffic_light_fine_detector_node --ros-args -r __node:=a_tlfd_node -r ~/input/image:=/a_tlfd/image -r ~/input/rois:=/a_tlfd/rough -r ~/expect/rois:=/a_tlfd/expect -r ~/output/rois:=/a_tlfd/out --params-file params/tlfd_fp32.yaml
python3 scripts/run_io.py --mode fd --image data/tl_scene.npy --rois data/tl_rois.json --out data/tlfd_fp32_scene.json --n 3 --fd_margin 30
$FLEET_VENV/bin/python -I scripts/yolox_ref.py fd models/tlfd/tlr_car_ped_yolox_s_batch_6.onnx data/tl_scene_bgr.npy models/tlfd/tlr_labels.txt data/tl_rois.json 30 data/tlfd_fp32_scene.json
```
Parameters: shipped `config/traffic_light_fine_detector.param.yaml` (score_thresh 0.3, nms_thresh 0.65, approximate_sync false, gpu_id 0) + launch defaults model `tlr_car_ped_yolox_s_batch_6.onnx`, `tlr_labels.txt` (HF files via scratch dir). Changed: precision fp16 -> fp32 (fp16 run below).

Input: image + rough ROIs (expected box expanded by 30 px, clamped) + expected ROIs (the tight box), same stamp. (a) data/test_image.jpg with the 3 real red lights (data/fd_rois.json); (b) data/tl_scene.npy with the 6 synthetic/pasted lights (data/tl_rois.json). Batch 6: (a) pads 3 ROIs to 6 with ROI 0, (b) is one full batch.

Reference: exact CPU replica (`yolox_ref.py fd`): numpy `multi_scale_resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel` per ROI (416x416, per-ROI scale, letterbox 114), CPU ORT, upstream decode with score 0.3 / NMS 0.65, offset by ROI top-left, `utils::fitInFrame`, then `detectionMatch`/`evalMatchScore` with `calWeightedIou`.

Results fp32: (a) 3 frames x 3 output ROIs, node == CPU reference exactly (max coord diff 0): (605,130,72,55), (365,254,31,23), (733,262,30,22) (each covering the 3-lamp head plus the arrow lamp below, CPU detection scores 0.93/0.81/0.71). (b) 3 frames x 6 output ROIs, exact (max coord diff 0), every synthetic light and the pasted package crop found (CPU detection scores 0.92-0.94). GPU frames identical.

Kernel-launch evidence (logs/tlfd_fp32_k.shaders, cached program, 3 frames): `autoware::tensorrt_yolox::multi_scale_resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel` x3 (the yolox package's GPU preprocess, reached through `TrtYoloX::doMultiScaleInference`, `traffic_light_fine_detector_node.cpp` callback), plus 425 total launches of MIGraphX kernels (mlir_convolution_broadcast_add_sigmoid_mul, pooling_kernel, concat_kernel, ...).

## Additional runs (fresh compiles, fp16)

- yolox, `yolox_s_car_ped_tl_detector_960_960_batch_1.onnx` (yolox_traffic_light_detector.launch.xml default model), fp32, params/yolox_tl_fp32.yaml (car_ped_tl_detector_labels.txt, traffic_light_roi_label_remap.csv, no semseg remap, is_roi_overlap_segmentation false as shipped in yolox_traffic_light_detector.param.yaml), test_image.jpg: 4 detections per frame (3 traffic_light = the three red lights, 1 pedestrian_traffic_light on the green LED sign), 13 frames, all 4/4 matched to CPU reference, max box diff 0 px, max score diff 2.38e-07. Fresh compile; answered after ~2 min.
- yolox seg16cls fp16 (params/yolox_seg_fp16.yaml): 14/14 detections, same labels, max box diff 0 px, max score diff 3.58e-03 vs CPU fp32 ORT; semseg 508 / 595200 pixels (0.085%) differ, all at pixels where the CPU top1-top2 margin is small (median 3.5e-03, max 5.0e-02); same class set. Fresh compile; answered after 33 s.
- fine detector fp16 (params/tlfd_fp16.yaml): test_image (2 frames x 3 ROIs) and synthetic scene (2 frames x 6 ROIs) both identical to the CPU fp32 reference (max coord diff 0). Fresh compile; answered after ~2 min.
- classifier fp16: see section 1.
- The first-launch no-output anomaly of section 2 did not recur on any of these three fresh-compile launches.

## Summary

| node | model | precision | reference | result | verdict |
|---|---|---|---|---|---|
| traffic_light_classifier (CNN) | traffic_light_classifier_mobilenetv2_batch_6 | fp32 | exact CPU replica + CPU ORT | 36/36 classes, max conf diff 1.8e-07 | PASS |
| traffic_light_classifier (CNN) | same | fp16 | same | 24/24 classes, max conf diff 2.5e-03 | PASS |
| tensorrt_yolox | yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls | fp32 | exact CPU replica (GPU preprocess replicated) + ORT + upstream decode/NMS | 14/14 dets x 6 frames, 0 px, score 6.9e-07; semseg 0 px differ | PASS |
| tensorrt_yolox | same | fp16 | same | 14/14 dets, 0 px, score 3.6e-03; semseg 0.085% px differ (low-margin) | PASS |
| tensorrt_yolox | yolox_s_car_ped_tl_detector_960_960_batch_1 | fp32 | same | 4/4 dets x 13 frames, 0 px, score 2.4e-07 | PASS |
| tensorrt_yolox | yolox-tiny.onnx (EfficientNMS_TRT) | - | - | not run (MIGraphX: Unknown operator EfficientNMS_TRT; stage 3) | BLOCKED (documented) |
| traffic_light_fine_detector | tlr_car_ped_yolox_s_batch_6 | fp32 | exact CPU replica (multi-scale GPU preprocess replicated) + ORT + decode + detectionMatch | 9 ROI outputs (3 frames x 3) + 18 (3 x 6), all 0 px | PASS |
| traffic_light_fine_detector | same | fp16 | same | 6 + 12 ROI outputs, all 0 px | PASS |

Port kernels seen launching: yolox `resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel`, `argmax_gpu_kernel`, `multi_scale_resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel`. Classifier preprocess kernels: unreachable from any node (file:line evidence in section 1), none launched. No port defect found.

Cleanup: new .mxr programs in models/ deleted after the runs; bulky .npy inputs/masks deleted (regenerable with the scripts). No node processes left.
