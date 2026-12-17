# Stage-2 node runs: image nodes (a_image), val4 at 6dadb250

Host: MI300X gfx942, HIP_VISIBLE_DEVICES=3, ROS_DOMAIN_ID=81, ws_h Release -DAUTOWARE_HIP=ON (fork moat-port 6dadb250, underlay autoware_cuda 18726d6, cuda_blackboard 2a121244), ROCm 10.2 SDK, MIGraphX 2.19.0, CPU ORT 1.32 ($FLEET_VENV). Date 2026-12-17, runs 05:19:56-05:24:44.

D = $J/w/s2nodes/a_image. Method and scripts are the 49f57b12 ones ($M/a_image), copied to D/scripts and D/params with paths rewritten (val3 job dir -> $J, awv3 alias -> $A). Changes vs 49f57b12 harness:
- `scripts/run_node.sh` also counts `failed to set the handler` over the full (unfiltered) node stream into `logs/<tag>.handler`, and exports RCUTILS_LOGGING_BUFFERED_STREAM=0.
- `scripts/job.sh` (new) drives all seven runs: three chains in parallel (classifier fp32->fp16; yolox seg fp32 -> seg fp16 -> tl fp32; fine detector fp32->fp16), each node under `ulimit -c 0` + `timeout 1600`, AMD_LOG_LEVEL=3, stopped by `pkill -f -- "--params-file $D/params/<file>"` (pattern contains D).
- `data/ti_rois.json` and `data/fd_rois.json` were not kept by 49f57b12 and were re-made by hand from the image: ROI 11 (605,131,74,28), 12 (365,254,34,13), 13 (734,262,33,11) = the three red car lights; 14 (930,300,70,30) tree, 15 (208,296,36,34) green LED sign, 16 (300,600,80,30) road. So ROI-level numbers on test_image.jpg are not byte-comparable with 49f57b12 (notably ROI 15 now sits at conf 0.41 instead of 0.89); the synthetic scene (`gen_tl_image.py`, deterministic) is the same input.
- Inputs: `data/test_image.jpg` = `src_head/perception/autoware_tensorrt_yolox/test/test_image.jpg`; `data/tl_scene.npy` from `gen_tl_image.py data <src_head>/perception/autoware_traffic_light_classifier/test/test_data/traffic_light_normal.png`.

Scratch model dir `models/{tlc,yolox,tlfd}`: symlinks to the HF onnx under $J/env/models/hf, copies of label/colormap files. No .mxr existed before; every node log shows `Starting to build engine` / `compiling the MIGraphX program`, and 7 new programs were written (tlc fp32 05:20:27, tlc fp16 05:21:16, seg fp32 05:21:00, seg fp16 05:22:09, tlfd fp32 05:21:53, tlfd fp16 05:24:16, tl-detector fp32 05:24:21). All were deleted afterwards, together with the .npy intermediates. Every fresh-compile launch published output (no repeat of the 49f57b12 first-launch hang): first outputs after 32 s (tlc fp32), 31 s (tlc fp16), 67 s (seg fp32), 61 s (seg fp16), 119 s (tlfd fp32), 127 s (tlfd fp16), 131 s (tl fp32).

Handler errors (`failed to set the handler`, full stream): 0 in all 7 runs. `grep -ciE "error|exception|fail"` on the 7 node logs: 0.

Kernel evidence note: these are fresh-compile runs, so the `.shaders` counts are dominated by MIGraphX/MIOpen tuning launches (tens of thousands of mlir_convolution*). The port-kernel counts are exact per inference.

## 1. autoware_traffic_light_classifier (classifier_type 1, CNN, mobilenetv2 batch 6)

Commands (job.sh; fp16 identical with tlc_fp16.yaml, --n 2):
```
scripts/run_node.sh tlc_fp32 1600 ros2 run autoware_traffic_light_classifier traffic_light_classifier_node --ros-args -r __node:=a_tlc_node -r ~/input/image:=/a_tlc/image -r ~/input/rois:=/a_tlc/rois -r ~/output/traffic_signals:=/a_tlc/out --params-file $D/params/tlc_fp32.yaml
/usr/bin/python3 scripts/run_io.py --mode cls --image data/test_image.jpg --rois data/ti_rois.json --out data/tlc_fp32_ti.json --n 3
/usr/bin/python3 scripts/run_io.py --mode cls --image data/tl_scene.npy --rois data/tl_rois.json --out data/tlc_fp32_scene.json --n 3
/usr/bin/python3 scripts/pre_cls.py data/test_image.jpg data/ti_rois.json data/cls_ti_in.npy   (and tl_scene.npy -> cls_scene_in.npy)
$FLEET_VENV/bin/python -I scripts/ref_cls.py models/tlc/traffic_light_classifier_mobilenetv2_batch_6.onnx data/cls_ti_in.npy models/tlc/lamp_labels.txt data/tlc_fp32_ti.json data/ti_rois.json
```
Parameters: shipped car_traffic_light_classifier.param.yaml values + classifier_type 1, HF model/labels; precision fp32 (tight) and fp16 (shipped). Reference: numpy/OpenCV 4.6 replica of `TrtClassifier::preprocess_opt` + CPU ORT + upstream argmax decode.

| run | input | outputs | class agreement | max abs conf diff vs CPU ORT |
|---|---|---|---|---|
| fp32 | test_image.jpg | 3 frames x 6 | 18/18 | 3.87e-06 (ROI 15, conf 0.4125, 2-element red,right); others <= 1.2e-07 |
| fp32 | synthetic scene | 3 frames x 6 | 18/18 | 1.19e-07 |
| fp16 | test_image.jpg | 2 frames x 6 | 12/12 | 1.09e-02 (ROI 15, 0.4016 vs 0.4125, same class red,right); others <= 1.2e-06 |
| fp16 | synthetic scene | 2 frames x 6 | 12/12 | 7.39e-06 |

(ref_cls.py prints "agree 10" for fp16 test_image because its ok-test also requires |dconf| < 1e-2; ROI 15's class matches in both frames: node elements red-circle + green-right, CPU top1 red,right 0.4125, top2 red,right,straight 0.2228.) Ground truth: 3 real red lights -> red (>= 0.99994), tree/road -> unknown, 6 scene lights correct (>= 0.9996). Node outputs identical across frames in every run.

Kernels (logs/tlc_fp32.shaders): MIGraphX kernels only (mlir_convolution*, mlir_reshape_dot, add_clip_mul_reduce_sum_kernel, softmax add_reduce_max_sub_exp_reduce_sum_div_kernel x6 = 6 inferences, layout_kernel x6, hip_fill_kernel, rocclr copy/fill). No autoware_tensorrt_classifier kernel, as expected: at 6dadb250 `TrtClassifier::doInference` still calls `preprocess_opt` (`src_head/perception/autoware_tensorrt_classifier/src/tensorrt_classifier.cpp:378`, CPU), and `TrtClassifier::preprocessGpu` (`:265`) has no caller (grep finds only its definition and the header declaration/comment `tensorrt_classifier.hpp:79,102`), same as 49f57b12.

Verdict: PASS. Agrees with 49f57b12 (36/36 and 24/24 classes; fp32 synthetic scene 1.19e-07 identical to before; fp16 ROI 15 diff larger only because the re-made ROI 15 is a low-confidence 0.41 crop).

## 2. autoware_tensorrt_yolox, seg16cls (yolox.launch.xml default)

Commands (fp16 identical with yolox_seg_fp16.yaml):
```
scripts/run_node.sh yolox_seg_fp32 1600 ros2 run autoware_tensorrt_yolox autoware_tensorrt_yolox_node_exe --ros-args -r __node:=a_yolox_node -r ~/in/image:=/a_yolox/image -r ~/out/objects:=/a_yolox/objects -r ~/out/mask:=/a_yolox/mask --params-file $D/params/yolox_seg_fp32.yaml
/usr/bin/python3 scripts/run_io.py --mode yolox --image data/test_image.jpg --out data/yolox_seg_fp32.json --n 6
$FLEET_VENV/bin/python -I scripts/yolox_ref.py full models/yolox/yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls.onnx data/test_image_bgr.npy models/yolox/label.txt $J/w/ws_h/install/autoware_tensorrt_yolox/share/autoware_tensorrt_yolox/config/roi_label_remap.csv data/yolox_seg_fp32.json data/yolox_seg_fp32_mask.npy
```
Parameters: as 49f57b12 (precision int8 -> fp32 / fp16; is_roi_overlap_segmentation false so the mask is the raw argmax; scratch model/label paths). Reference: numpy replica of the GPU letterbox kernel + CPU ORT + upstream decode/NMS + roi_label_remap; semseg argmax rule over 960x620.

- fp32: 6 frames, 14/14 detections matched every frame, same labels, max box diff 0 px, max score diff 8.94e-07; mask 0 / 595,200 px differ, same 14 classes.
- fp16: 6 frames, 14/14 matched, 0 px, max score diff 3.58e-03; mask 466 / 595,200 px (0.078%) differ, all low-margin (CPU top1-top2 margin median 3.0e-03, max 3.7e-02); same class set.
- Frame-to-frame (one process, same image): fp32 scores vary by up to 5.4e-07 and fp16 by up to 1.5e-03 between frames, boxes identical (49f57b12 reported identical fp32 frames from a cached program). The freshly tuned programs include MIOpen igemm `..._gkgs` (global k-split, atomic accumulation) solutions, the likely source; the port kernels on this path (letterbox resize, argmax) are per-pixel and deterministic. Not a port defect; noted.

Kernels (logs/yolox_seg_fp32.shaders): `autoware::tensorrt_yolox::resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel` x6 and `autoware::tensorrt_yolox::argmax_gpu_kernel` x6 (one per frame), plus MIGraphX/MIOpen/CK/hipBLASLt kernels; same two port kernels x6 in the fp16 run.

Verdict: PASS (fp32 and fp16). Agrees with 49f57b12 (14/14 x 6, 0 px, 6.9e-07 vs 8.9e-07 now; mask 0 px; fp16 3.6e-03 and 0.085% vs 0.078% now).

## 3. autoware_tensorrt_yolox, yolox_s_car_ped_tl_detector_960_960_batch_1 (fp32)

Command: as section 2 with `params/yolox_tl_fp32.yaml` (car_ped_tl_detector_labels.txt, traffic_light_roi_label_remap.csv, no semseg remap), run_io `--n 6` (captured 16), reference `yolox_ref.py full ... models/yolox/car_ped_tl_detector_labels.txt <share>/config/traffic_light_roi_label_remap.csv data/yolox_tl_fp32.json`.

Result: 16 frames, 4/4 detections matched every frame (3 traffic_light on the red lights, 1 pedestrian_traffic_light on the green LED sign), max box diff 0 px, max score diff 1.79e-07, frames identical. Kernels: `resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel` x16. Handler errors 0.

Verdict: PASS. Agrees with 49f57b12 (4/4 x 13 frames, 0 px, 2.4e-07).

## 4. autoware_traffic_light_fine_detector (tlr_car_ped_yolox_s_batch_6)

Commands (fp16 identical with tlfd_fp16.yaml, --n 2):
```
scripts/run_node.sh tlfd_fp32 1600 ros2 run autoware_traffic_light_fine_detector traffic_light_fine_detector_node --ros-args -r __node:=a_tlfd_node -r ~/input/image:=/a_tlfd/image -r ~/input/rois:=/a_tlfd/rough -r ~/expect/rois:=/a_tlfd/expect -r ~/output/rois:=/a_tlfd/out --params-file $D/params/tlfd_fp32.yaml
/usr/bin/python3 scripts/run_io.py --mode fd --image data/test_image.jpg --rois data/fd_rois.json --out data/tlfd_fp32_ti.json --n 3 --fd_margin 30
/usr/bin/python3 scripts/run_io.py --mode fd --image data/tl_scene.npy --rois data/tl_rois.json --out data/tlfd_fp32_scene.json --n 3 --fd_margin 30
$FLEET_VENV/bin/python -I scripts/yolox_ref.py fd models/tlfd/tlr_car_ped_yolox_s_batch_6.onnx data/test_image_bgr.npy models/tlfd/tlr_labels.txt data/fd_rois.json 30 data/tlfd_fp32_ti.json   (and tl_scene_bgr.npy / tl_rois.json)
```
Parameters: shipped traffic_light_fine_detector.param.yaml (score 0.3, nms 0.65), precision fp32 and fp16 (shipped). Reference: numpy multi-scale letterbox replica + CPU ORT + decode + fitInFrame + detectionMatch.

- fp32: test_image 3 frames x 3 ROIs = 9, synthetic scene 3 x 6 = 18; all 27 node ROIs identical to the CPU reference (max coord diff 0), e.g. (605,130,72,55), (365,254,31,23), (734,261,30,21).
- fp16: 2 x 3 + 2 x 6 = 18 ROIs, all identical to the CPU fp32 reference (0 px).

Kernels: `autoware::tensorrt_yolox::multi_scale_resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel` x6 (fp32, 6 batches) and x4 (fp16), plus MIGraphX kernels. Handler errors 0.

Verdict: PASS (fp32 and fp16). Agrees with 49f57b12 (27 ROIs 0 px fp32; 18 ROIs 0 px fp16). ROI 13 is (734,261,30,21) here vs (733,262,30,22) at 49f57b12 because the hand-made expected ROI differs by a pixel; the CPU reference moves identically.

## Summary

| node | model | precision | result | handler errs | verdict | vs 49f57b12 |
|---|---|---|---|---|---|---|
| traffic_light_classifier | mobilenetv2 b6 | fp32 | 36/36 classes, max conf diff 3.9e-06 (scene 1.2e-07) | 0 | PASS | agrees |
| traffic_light_classifier | same | fp16 | 24/24 classes, max 1.1e-02 on a 0.41-conf ROI, else <= 7.4e-06 | 0 | PASS | agrees |
| tensorrt_yolox | seg16cls | fp32 | 14/14 x 6, 0 px, score 8.9e-07, mask 0/595,200 | 0 | PASS | agrees |
| tensorrt_yolox | seg16cls | fp16 | 14/14 x 6, 0 px, score 3.6e-03, mask 0.078% (low margin) | 0 | PASS | agrees |
| tensorrt_yolox | car_ped_tl_detector b1 | fp32 | 4/4 x 16, 0 px, score 1.8e-07 | 0 | PASS | agrees |
| traffic_light_fine_detector | tlr yolox b6 | fp32 | 27 ROIs, 0 px | 0 | PASS | agrees |
| traffic_light_fine_detector | same | fp16 | 18 ROIs, 0 px | 0 | PASS | agrees |

Port kernels seen: yolox `resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel`, `argmax_gpu_kernel`, `multi_scale_resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel`; classifier preprocess kernels unreachable (unchanged). No port defect found.

Cleanup: 7 .mxr (+ .mxr.key) deleted from models/, .npy inputs/masks deleted (regenerable), no node or io process left (ps check on D and the a_* node names: 0). du -sh D = 1.2M.
