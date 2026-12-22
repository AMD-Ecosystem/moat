# Stage-2 node runs: image nodes (a_image), gfx1100, fork c8e5850f

Host: AMD Radeon Pro W7800 (gfx1100, wave32), HIP_VISIBLE_DEVICES=3 (shared with other agents), ROS_DOMAIN_ID=81. ws_h = Release `-DAUTOWARE_HIP=ON` build of fork moat-port c8e5850f, underlay autoware_cuda 139e197 (moat-fix-14), cuda_blackboard 2a121244, ROCm 10.2 SDK, MIGraphX 2.19.0. Method and inputs reproduce the previous gfx1100 run at 6dadb250 (`$J/moat/projects/autoware_universe/harness/stage2_nodes/gfx1100_6dadb250/a_image_SECTION.md`, "6dadb250" below). J = `/var/lib/jenkins/fleet/jobs/rx7900-20261221-204445-val5-autoware-universe-gfx1100-prompt`, D = `$J/au/a_image`.

## Harness (rebuilt here; the 6dadb250 job directory no longer exists)

- Copied unchanged from `$J/moat/projects/autoware_universe/harness/stage2_nodes/a_image/scripts/`: `run_io.py`, `gen_tl_image.py`, `pre_cls.py`, `ref_cls.py`.
- `scripts/yolox_ref.py`: the same file plus the `YOLOX_REF_CONTRACT=1` switch that 6dadb250 described (bilinear weight `(1 + lroundf(c) - c) / 2`, `c = scale * x`, evaluated as `fma(-scale, x, 1 + lroundf(c)) / 2` with one rounding, as in the gfx1100 code object). Default 0 is the original replica.
- `scripts/env.sh`: sources `$J/env/env.sh` + ws_h setup, ROS_DOMAIN_ID=81, HOME=$J/env, ROS_LOG_DIR=$D/roslog, RCUTILS_LOGGING_BUFFERED_STREAM=0, PYTHONUNBUFFERED=1.
- `scripts/run_node.sh <tag> <secs> <cmd>`: runs the node under `ulimit -c 0` and `timeout`; writes `logs/<tag>.log` (non-AMD lines, capped at 2 MB), `logs/<tag>.handler` (count of `failed to set the handler`), `logs/<tag>.amderr` (first 400 AMD `:1:` lines), `logs/<tag>.shaders` (kernel-name counts when AMD_LOG_LEVEL=3) and the node exit code. AMD_LOG_LEVEL defaults to 1.
- `scripts/runpair.sh <tag> <secs> yolox|tlfd|tlc <params> -- <run_io args> [';;' ...]`: as at 6dadb250 (start node, run captures in order, stop only this node, matched on our own params path).
- `params/*.yaml`: the gfx942 harness copies with model/label paths pointed at `$D/models/...` and remap paths at `$J/w/ws_h/install/...`; no other value changed.
- `models/{yolox,tlc,tlfd}`: symlinks to the HF onnx files in `$J/env/models/hf/...`, copies of label/color-map files. No `.mxr` existed before the first run, so every program compiled fresh under 139e197.
- Inputs regenerated the same way: `data/tl_scene.npy` + `tl_rois.json` by `gen_tl_image.py data <ws_h src>/perception/autoware_traffic_light_classifier/test/test_data/traffic_light_normal.png`; `data/test_image.jpg` copied from `autoware_tensorrt_yolox/test/` (md5 ca866f8858873ac01b3349d1e83dbdfd); `*_bgr.npy` with cv2 4.6.0. `data/ti_rois.json` / `data/fd_rois.json` written with the boxes recorded at 6dadb250: lights (605,131,74,26), (365,255,32,13), (734,262,32,12); trees (430,270,60,45), green LED sign (700,135,92,33), road (600,760,120,50).

## Underlay change and these models

139e197 keeps `reduce_mean`/`rsqrt`/`sqdiff` in fp32 under fp16 only when the ONNX model has a node in `kNormalizationOnnxOps` (GroupNormalization, InstanceNormalization, LayerNormalization, MeanVarianceNormalization, ReduceMean, (Skip)(Simplified)LayerNormalization); otherwise, with no package `fp16_excluded_ops`, the model is quantized whole as before. onnx 1.21 op census of the four models:

| model | nodes | op types | normalization ops |
|---|---|---|---|
| yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls | 296 | Add Concat Conv Relu Reshape Resize Sigmoid Softmax Transpose | none |
| yolox_s_car_ped_tl_detector_960_960_batch_1 | 277 | Add Concat Conv MaxPool Mul Reshape Resize Sigmoid Slice Transpose | none |
| tlr_car_ped_yolox_s_batch_6 | 277 | same as above | none |
| traffic_light_classifier_mobilenetv2_batch_6 | 171 | Add Clip Constant Conv Flatten Gemm GlobalAveragePool Softmax | none |

So the underlay change does not apply to any model in this group: the fp16 programs are compiled exactly as at 6dadb250, and no number here can move because of 139e197.

## Host load during these runs

The host was much busier than at 6dadb250 (load average 63-72 on 64 CPUs: other agents' colcon tests and node runs, a separate fleet job on the same GPU). MIGraphX compiles are CPU-heavy, so fresh-compile times below are much longer than at 6dadb250; cached launches answer as fast as before. Compile time is not a correctness signal; it is reported for the stall check only.

## 1. autoware_tensorrt_yolox, seg16cls (yolox.launch.xml default model)

Commands (from $D):
```
scripts/runpair.sh yolox_seg_fp32 1500 yolox $D/params/yolox_seg_fp32.yaml -- --mode yolox --image data/test_image.jpg --out data/yolox_seg_fp32.json --n 3 --timeout 1400
AMD_LOG_LEVEL=3 scripts/runpair.sh yolox_seg_fp32_k 600 yolox $D/params/yolox_seg_fp32.yaml -- --mode yolox --image data/test_image.jpg --out data/yolox_seg_fp32_k.json --n 3 --timeout 500
scripts/runpair.sh yolox_seg_fp16 1500 yolox $D/params/yolox_seg_fp16.yaml -- --mode yolox --image data/test_image.jpg --out data/yolox_seg_fp16.json --n 3 --timeout 1400
YOLOX_REF_CONTRACT=0|1 $FLEET_VENV/bin/python -I scripts/yolox_ref.py full models/yolox/yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls.onnx data/test_image_bgr.npy models/yolox/label.txt $J/w/ws_h/install/autoware_tensorrt_yolox/share/autoware_tensorrt_yolox/config/roi_label_remap.csv data/<run>.json data/<run>_mask.npy
```
Parameters: shipped yolox_s_plus_opt.param.yaml + launch params; precision int8 -> fp32 / fp16, is_roi_overlap_segmentation true -> false, model/label/color-map paths -> scratch dir (as at 6dadb250). Reference: numpy replica of the GPU letterbox preprocess + CPU ORT (onnxruntime 1.32) + upstream decode/NMS/argmax. Logs: `logs/yolox_seg_fp32{,_k}.log`, `logs/yolox_seg_fp16.log`, `logs/ref_yolox_seg_*_c{0,1}.txt`.

| run | reference | frames | detections | max box diff | max score diff | semseg pixels differing | 6dadb250 gfx1100 |
|---|---|---|---|---|---|---|---|
| fp32 (fresh compile, first output 83 s) + fp32 cached AMD_LOG_LEVEL=3 (4 s) | replica with the gfx1100 contraction (`YOLOX_REF_CONTRACT=1`) | 3 + 3 | 14/14 matched, same labels | 0 px | 2.68e-07 | 0 / 595200 | 14/14, 0 px, 2.38e-07, 0 px |
| same | unchanged replica (`YOLOX_REF_CONTRACT=0`) | 3 + 3 | 14/14 | 1 px | 5.12e-03 | 2960 / 595200 (0.497%), margin median 1.95e-02, max 0.372 | 14/14, 1 px, 5.12e-03, 2960 (0.50%), median 2.0e-02, max 0.37 |
| fp16 (fresh compile, first output 886 s under load) | contracted replica, CPU fp32 | 3 | 14/14 | 2 px | 1.44e-03 | 422 / 595200 (0.0709%), all low margin (median 3.6e-03, max 7.3e-02) | 14/14, 2 px, 1.44e-03, 416 (0.070%), median 3.7e-03, max 7.3e-02 |
| fp16 | unchanged replica | 3 | 14/14 | 2 px | 6.55e-03 | 3015 (0.507%) | 14/14, 2 px, 6.55e-03, 3017 (0.51%) |

All six fp32 GPU frames (two launches) are identical to each other, and the two fp32 masks are byte-identical; the three fp16 frames are identical. The contracted replica again reproduces the fp32 node exactly (0 px, 0 mask pixels), confirming the 6dadb250 finding (the gfx1100 build contracts upstream's bilinear weight into an fma; upstream code, not a port defect); the uncontracted-replica numbers are identical to 6dadb250 to the reported digits.

Handler errors (`failed to set the handler`): 0 / 0 / 0 (yolox_seg_fp32, yolox_seg_fp32_k, yolox_seg_fp16). Kernel evidence (`logs/yolox_seg_fp32_k.shaders`, 3 frames): `resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel` x3, `argmax_gpu_kernel` x3, 562 launches in total (6dadb250: 565) -- MIGraphX mlir_convolution* fusions, add_relu, contiguous, the sigmoid/concat fusion, softmax, hip_copy/hip_fill, copyBuffer.

Differences from 6dadb250, explained:
- fp32 score diff vs the contracted replica 2.68e-07 vs 2.38e-07: both are 2-3 ulp of a score near 1 (ulp 5.96e-08 below 1.0). The underlay change cannot cause it (the model has no normalization node, and fp32 is untouched by 139e197 anyway); it is the fresh MIGraphX compile picking its convolution kernels/solutions again, which changes the fp32 summation order at the last-bit level. Detections, boxes and the mask are exactly the same.
- fp16 mask 422 vs 416 differing pixels (0.0709% vs 0.070%), same box and score bounds: fp16 programs are compiled exactly as at 6dadb250 for this model (no normalization op, so the whole model is quantized, as before), so this too is a recompile choosing different fp16 kernels; the 6 extra pixels are all at CPU top1-top2 margins below 7.3e-02 (median 3.6e-03), the fp16-rounding regime.
- Compile time: fp32 83 s vs 68 s; fp16 886 s vs 63 s. Host load (see above), not a stall: the node printed its compile-progress line every 5 s throughout and answered at once after the program was written.

Verdict: PASS (fp32 exact against the replica of the emitted code; fp16 within fp16 tolerance), unchanged from 6dadb250.

## 2. autoware_tensorrt_yolox, car_ped_tl_detector (yolox_s_car_ped_tl_detector_960_960_batch_1, fp32)

```
scripts/runpair.sh yolox_tl_fp32 1500 yolox $D/params/yolox_tl_fp32.yaml -- --mode yolox --image data/test_image.jpg --out data/yolox_tl_fp32.json --n 5 --timeout 1400
YOLOX_REF_CONTRACT=0|1 $FLEET_VENV/bin/python -I scripts/yolox_ref.py full models/yolox/yolox_s_car_ped_tl_detector_960_960_batch_1.onnx data/test_image_bgr.npy models/yolox/car_ped_tl_detector_labels.txt $J/w/ws_h/install/autoware_tensorrt_yolox/share/autoware_tensorrt_yolox/config/traffic_light_roi_label_remap.csv data/yolox_tl_fp32.json
```
Parameters as at 6dadb250 (yolox_traffic_light_detector.param.yaml values, precision fp16 -> fp32, car_ped_tl_detector_labels.txt, traffic_light_roi_label_remap.csv, no semseg remap). Fresh compile, first output after about 849 s (under load; 6dadb250: 100 s); 15 frames captured.

Result: 4 detections per frame -- traffic_light (606,130,70,53) 0.91400, (364,254,30,22) 0.91493, (733,261,32,24) 0.90869; pedestrian_traffic_light (216,306,10,18) 0.73249 -- the same boxes and, to 5 digits, the same scores as 6dadb250. 15/15 frames 4/4 matched, identical labels, 0 px. Max score diff vs the contracted replica: 1.19e-07 (12 frames) / 1.79e-07 (3 frames); vs the uncontracted replica 4.33e-03, 0 px. GPU frames agree in boxes and labels; scores vary between frames by at most 1.19e-07 (1-2 ulp), which is what spreads the diff over 1.19e-07/1.79e-07 (6dadb250: 10 frames at 1.19e-07, 5 at 1.79e-07, the same pattern). Handler errors: 0. No stall.

Difference from 6dadb250: none in the numbers (only the 12/3 vs 10/5 split of which frames hit the 1-ulp variation); model has no normalization node and runs fp32, so 139e197 does not apply.

Verdict: PASS.

## 3. autoware_traffic_light_fine_detector (tlr_car_ped_yolox_s_batch_6)

```
scripts/runpair.sh tlfd_fp32 1800 tlfd $D/params/tlfd_fp32.yaml -- --mode fd --image data/test_image.jpg --rois data/fd_rois.json --out data/tlfd_fp32_ti.json --n 3 --timeout 1700 --fd_margin 30 ';;' --mode fd --image data/tl_scene.npy --rois data/tl_rois.json --out data/tlfd_fp32_scene.json --n 3 --timeout 200 --fd_margin 30   (fresh compile; logs renamed *_compile)
scripts/runpair.sh tlfd_fp32 900 tlfd $D/params/tlfd_fp32.yaml -- (same two captures, --timeout 800 / 200)   (cached program)
AMD_LOG_LEVEL=3 scripts/runpair.sh tlfd_fp32_k 600 tlfd $D/params/tlfd_fp32.yaml -- --mode fd --image data/tl_scene.npy --rois data/tl_rois.json --out data/tlfd_fp32_k_scene.json --n 3 --timeout 500 --fd_margin 30
scripts/runpair.sh tlfd_fp16 2400 tlfd $D/params/tlfd_fp16.yaml -- (same two captures, --n 2)
YOLOX_REF_CONTRACT=0|1 $FLEET_VENV/bin/python -I scripts/yolox_ref.py fd models/tlfd/tlr_car_ped_yolox_s_batch_6.onnx data/<test_image|tl_scene>_bgr.npy models/tlfd/tlr_labels.txt data/<fd|tl>_rois.json 30 data/<run>.json
```
Parameters: shipped traffic_light_fine_detector.param.yaml (score 0.3, NMS 0.65, approximate_sync false, gpu_id 0) + launch-default model/labels in the scratch dir; precision fp16 -> fp32 for the tight runs, shipped fp16 for the second. Inputs as at 6dadb250: (a) test_image.jpg with the 3 real red lights (batch padded 3 -> 6), rough ROI = expected + 30 px; (b) the synthetic scene, 6 ROIs (one full batch).

Fresh fp32 compile: the program was not written until about 1960 s after launch (host load), so both captures of that launch (1700 s + 200 s windows) got nothing, and `timeout 1800` had already sent SIGTERM; the node finished writing the program (`tlr_car_ped_yolox_s_batch_6.gfx1100.fp32.mxr`, key 2 s later) and then aborted in its constructor with `terminate called after throwing an instance of 'rclcpp::exceptions::RCLError' ... Couldn't initialize rcl timer handle: the given context is not valid` -- the expected result of a SIGTERM arriving while the node is still constructing (rcl context shut down), not a GPU fault. It printed the compile-progress line every 5 s throughout (397 lines), so a slow compile, not a stall. The next launch loaded that cached program (validated against its key) and answered; all comparisons below are from cached launches, as 6dadb250's kernel-trace run was.

| run | input | outputs compared | max coord diff vs CPU replica (uncontracted / contracted) | 6dadb250 gfx1100 |
|---|---|---|---|---|
| fp32 cached (first output 85 s after launch: program load under load) | (a) test_image | 3 frames x 3 ROIs | 0 / 0 | 3 x 3, 0 / 0 |
| fp32 cached | (b) scene | 3 x 6 | 0 / 0 | 3 x 6, 0 / 0 |
| fp32 cached, AMD_LOG_LEVEL=3 | (b) scene | 3 x 6 | - / 0 | 3 x 6, 0 / 0 |

Output ROIs: (a) (605,130,72,54), (365,254,30,23), (734,261,30,22) (CPU detection scores 0.9364/0.7887/0.8548); (b) (148,200,177,63), (499,149,207,76), (848,248,160,58), (981,120,238,86), (299,420,144,51), (600,498,59,43) -- identical to the 6dadb250 outputs and scores. Handler errors: 0 in tlfd_fp32_compile, tlfd_fp32, tlfd_fp32_k.

Kernel evidence (`logs/tlfd_fp32_k.shaders`): `multi_scale_resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel` x4, 530 launches in total (mlir_convolution_broadcast_add_sigmoid_mul 136, mlir_convolution 76, add_sigmoid_mul 32, ... copyBuffer 90). 6dadb250 had x3 / 440: here the node processed one more published frame (the publisher sends every 1 s and the capture stops at 3 outputs), so 4 inferences were traced.

fp16 (shipped precision; fresh compile, first output 106 s after launch -- the host load had dropped by then; 6dadb250: 82 s):

| run | input | outputs compared | max coord diff (uncontracted / contracted) | 6dadb250 gfx1100 |
|---|---|---|---|---|
| fp16 | (a) test_image | 2 x 3 | 0 / 0 | 2 x 3, 0 / 0 |
| fp16 | (b) scene | 2 x 6 | 0 / 0 | 2 x 6, 0 / 0 |

Same output ROIs as fp32 on both inputs. Handler errors: 0 (tlfd_fp16). No stall.

Differences from 6dadb250: none in the outputs (every ROI identical). The model has no normalization node, so 139e197 compiles its fp16 program as before. Only the fresh fp32 compile time differs (about 1960 s vs 102 s, host load) and the kernel-trace count (one extra inference traced). The total-launch count is not a correctness signal (copyBuffer counts depend on how many images and ROI messages the node took in during the trace).

Verdict: PASS (fp32 and fp16), unchanged from 6dadb250.

## 4. autoware_traffic_light_classifier, CNN (traffic_light_classifier_mobilenetv2_batch_6)

```
scripts/runpair.sh tlc_fp32 <1800|3600|7000> tlc $D/params/tlc_fp32.yaml -- --mode cls --image data/tl_scene.npy --rois data/tl_rois.json --out data/tlc_fp32_scene.json --n 3 --timeout <secs-50> ';;' --mode cls --image data/test_image.jpg --rois data/ti_rois.json --out data/tlc_fp32_ti.json --n 3 --timeout 120   (fresh-compile attempts; logs tlc_fp32_try1, tlc_fp32_try2, tlc_fp32_compile)
scripts/runpair.sh tlc_fp32 900 tlc $D/params/tlc_fp32.yaml -- (same two captures, --timeout 800 / 120)   (cached program)
AMD_LOG_LEVEL=3 scripts/runpair.sh tlc_fp32_k 600 tlc $D/params/tlc_fp32.yaml -- --mode cls --image data/test_image.jpg --rois data/ti_rois.json --out data/tlc_fp32_k_ti.json --n 3 --timeout 500
scripts/runpair.sh tlc_fp16 7000 tlc $D/params/tlc_fp16.yaml -- --mode cls --image data/test_image.jpg --rois data/ti_rois.json --out data/tlc_fp16_ti.json --n 2 --timeout 6900 ';;' --mode cls --image data/tl_scene.npy --rois data/tl_rois.json --out data/tlc_fp16_scene.json --n 2 --timeout 200
/usr/bin/python3 scripts/pre_cls.py data/tl_scene.npy data/tl_rois.json data/cls_scene_in.npy   (and data/test_image.jpg data/ti_rois.json data/cls_ti_in.npy)
$FLEET_VENV/bin/python -I scripts/ref_cls.py models/tlc/traffic_light_classifier_mobilenetv2_batch_6.onnx data/cls_<scene|ti>_in.npy models/tlc/lamp_labels.txt data/<run>.json data/<tl|ti>_rois.json
```
Parameters as at 6dadb250 (shipped car_traffic_light_classifier.param.yaml values, classifier_type 1, launch-default model and labels from the scratch dir; precision fp16 -> fp32 for the tight runs). Reference: exact CPU replica of `preprocess_opt` + CPU ORT + upstream argmax decode (the node preprocesses on the CPU, so no contraction question).

Fresh fp32 compile under host load:
- try 1 (`timeout 1800`, started together with the yolox compiles): no program after 1800 s (403 compile-progress lines, one every 5 s); timeout ended it (exit 124). Both captures empty.
- try 2 (`timeout 3600`, alongside the fine-detector compile): no program after 3600 s (766 progress lines); exit 124.
- try 3 (`timeout 7000`): program written 3500 s after launch (`.gfx1100.fp32.mxr`, 9.6 MB). The node's MIGraphX compile ran 50-80 threads but each got only about half a core (load average 40-87 on 64 CPUs), and individual compile threads accumulated 6+ CPU-minutes each. At 6dadb250 the same compile took 872 s with the GPU host less loaded. Not a stall: the progress line kept coming every 5 s and the node answered within seconds once the program was written; the cached program then loads in seconds.
- Harness slip during try 3: I started the fp16 launch (same node type, same `/a_tlc/*` topics) while try 3 was still compiling. Its publisher fed try 3's node, so the scene capture of try 3 got test_image outputs (ids 11-16), and the two fp16 captures received outputs from the fp32 node, after which runpair stopped the still-compiling fp16 node. All three captures were discarded (`data/discarded/`, `logs/io_tlc_fp16_try1_discarded.txt`); try 3's test_image capture is valid (both publishers sent the same image and ROIs) and is listed below. The fp32 node was then rerun from the cached program, and fp16 rerun alone from a fresh compile.

fp32 results (cached program unless stated):

| run | input | outputs | class agreement | max abs conf diff vs CPU ORT | 6dadb250 gfx1100 |
|---|---|---|---|---|---|
| fp32 | synthetic scene (5 drawn lights + package crop) | 3 frames x 6 | 18/18 | 1.19e-07 | 18/18, 1.19e-07 |
| fp32 | test_image.jpg (3 real red lights + trees, LED sign, road) | 3 x 6 | 18/18 | 1.19e-07 | 18/18, 1.19e-07 |
| fp32 cached, AMD_LOG_LEVEL=3 | test_image.jpg | 3 x 6 | 18/18 | 1.19e-07 | 18/18, 1.19e-07 |
| fp32 fresh-compile launch (try 3) | test_image.jpg | 3 x 6 | 18/18 | 1.19e-07 | - |

Ground truth: drawn lights and package crop red/green/yellow/red/green/green (conf >= 0.99962); the 3 real lights red circle (>= 0.99998); trees, LED sign, road -> unknown (>= 0.99999). The same classes and confidences (to 6 digits) as 6dadb250. Node outputs identical across frames. Handler errors: 0 in tlc_fp32_try1, tlc_fp32_try2, tlc_fp32_compile, tlc_fp32, tlc_fp32_k (and 0 in the killed fp16 try).

Kernel evidence (`logs/tlc_fp32_k.shaders`, 3 inferences): mlir_convolution_broadcast_add_clip 51, channelwise_conv_add_clip_kernel 51, mlir_convolution_add 30, mlir_convolution 24, hip_fill_kernel 12, mlir_reshape_dot 3, layout_kernel 3, add_reduce_max_sub_exp_reduce_sum_div_kernel 3, add_clip_mul_reduce_sum_kernel 3, __amd_rocclr_copyBuffer 57 (237 total) -- exactly the 6dadb250 census. No classifier preprocess kernel (CPU preprocess), as before.

fp16 (shipped precision; launched alone after the cached fp32 runs, fresh compile, program written 2681 s after launch; 6dadb250: 421 s):

| run | input | outputs | class agreement | max abs conf diff vs CPU fp32 ORT | 6dadb250 gfx1100 |
|---|---|---|---|---|---|
| fp16 | test_image.jpg | 2 x 6 | 12/12 | 4.77e-07 | 12/12, 4.77e-07 |
| fp16 | synthetic scene | 2 x 6 | 12/12 | 2.26e-06 | 12/12, 2.74e-06 |

Handler errors: 0 (tlc_fp16). No stall (progress line every 5 s, 536 lines; answered at once after the program was written).

Differences from 6dadb250, explained:
- fp32: none (same classes, same confidences, same 1.19e-07 bound, same kernel census).
- fp16 scene 2.26e-06 vs 2.74e-06 (largest at ROI 1, the drawn red light, conf 0.99992): the model has no normalization node (ops: Add Clip Constant Conv Flatten Gemm GlobalAveragePool Softmax), so 139e197 quantizes it whole exactly as 18726d6 did; the shift is the fresh fp16 compile choosing its kernels again, a difference of about 4 fp32 ulp at a confidence near 1 and far inside fp16 tolerance. The test_image bound is identical (4.77e-07).
- Compile times: fp32 3500 s (two earlier attempts timed out at 1800 s and 3600 s) vs 872 s; fp16 2681 s vs 421 s. Host load (load average 27-87 during these runs; other agents' builds, tests and node runs on the same host and GPU). During the fp16 compile with load around 27, the node ran mostly one compile thread at a time (about 1 core), so the classifier compile is dominated by a few long serial kernel compiles and is very sensitive to CPU contention; the program, once compiled, loads and runs in seconds. Not a correctness signal and not a port or underlay issue (139e197 does not change this model's compile path), but worth knowing for anyone budgeting a fresh classifier compile on a loaded gfx1100 host.

Verdict: PASS (fp32 54/54 classes + 18 more from the compile launch, all at 1.19e-07; fp16 24/24 at 2.3e-06), unchanged from 6dadb250.

## Log noise and exit codes (not failures)

Every node log's AMD error-level lines (`logs/<tag>.amderr`, AMD_LOG_LEVEL=1) hold exactly 108 `hip_fatbin.cpp:881 Failed to load device type specific kpack object for ISA amdgcn-amd-amdhsa--gfx1100, err: 5, host binary: .../libMIOpen.so.1` lines and, on each fresh MIGraphX compile, one `hiprtcInternal.cpp:215 Failing to compile to realloc` (none on cached launches) -- the same as 6dadb250. No other AMD error line in any log. Node exit codes: 143 (stopped by runpair's SIGTERM after the captures) for every launch, except 124 (`timeout` expired while compiling) for tlc_fp32_try1, tlc_fp32_try2 and tlfd_fp32_compile; tlfd_fp32_compile also printed the rclcpp `Couldn't initialize rcl timer handle` terminate described in section 3.

Handler-error counts (`failed to set the handler`), all 15 node logs: yolox_seg_fp32 0, yolox_seg_fp32_k 0, yolox_seg_fp16 0, yolox_tl_fp32 0, tlfd_fp32_compile 0, tlfd_fp32 0, tlfd_fp32_k 0, tlfd_fp16 0, tlc_fp32_try1 0, tlc_fp32_try2 0, tlc_fp32_compile 0, tlc_fp32 0, tlc_fp32_k 0, tlc_fp16_try1_killed 0, tlc_fp16 0.

## Summary (gfx1100, fork c8e5850f, underlay autoware_cuda 139e197, MIGraphX 2.19.0)

| node | model | precision | result here | handler errors | verdict | 6dadb250 gfx1100 |
|---|---|---|---|---|---|---|
| tensorrt_yolox | seg16cls | fp32 | 14/14 dets x 6 frames, 0 px, score 2.7e-07, mask 0/595200 px vs the contracted replica; vs the uncontracted replica 1 px, 5.1e-03, 0.50% px | 0 | PASS | 14/14 x 6, 0 px, 2.4e-07, 0 px; uncontracted 1 px, 5.1e-03, 0.50% |
| tensorrt_yolox | seg16cls | fp16 | 14/14 x 3, 2 px, score 1.4e-03, mask 422 px (0.071%, low margin) | 0 | PASS | 14/14 x 3, 2 px, 1.4e-03, 416 px (0.070%) |
| tensorrt_yolox | car_ped_tl_detector b1 | fp32 | 4/4 x 15 frames, 0 px, score 1.8e-07 | 0 | PASS | 4/4 x 15, 0 px, 1.8e-07 |
| traffic_light_fine_detector | tlr yolox b6 | fp32 | 9 + 18 + 18 ROI outputs, all 0 px (both replicas) | 0 | PASS | 9 + 18 + 18, 0 px |
| traffic_light_fine_detector | tlr yolox b6 | fp16 | 6 + 12 ROI outputs, 0 px | 0 | PASS | 6 + 12, 0 px |
| traffic_light_classifier CNN | mobilenetv2 b6 | fp32 | 54/54 classes (+18 from the compile launch), max conf diff 1.2e-07 | 0 | PASS | 54/54, 1.2e-07 |
| traffic_light_classifier CNN | mobilenetv2 b6 | fp16 | 24/24, 2.3e-06 | 0 | PASS | 24/24, 2.7e-06 |

None of the four models has a LayerNormalization/ReduceMean-type node, so the underlay change 18726d6 -> 139e197 does not apply to this group; every difference from 6dadb250 is at the last-bit (fp32) or fp16-rounding level and comes from MIGraphX recompiling the programs fresh. The letterbox FMA-contraction finding of 6dadb250 reproduces exactly (contracted replica bit-exact on the node output). Defects: none. Only notable change: fresh MIGraphX compiles took 4-14x longer than at 6dadb250 because the host was heavily loaded; the classifier fp32 compile needed about 3500 s (two attempts at 1800 s / 3600 s timed out while still compiling), so a 1800 s budget is not enough for it on a loaded host.

Cleanup: all `.mxr`/`.mxr.key` programs I created and the bulky intermediates (`*.npy` inputs, masks, preprocessed batches) were deleted at the end; kept: scripts, params, ROI files, node/CPU-comparison JSON and text logs, `data/tl_scene.png`.
