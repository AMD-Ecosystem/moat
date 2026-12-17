# Stage-2 node runs: image nodes (a_image), gfx1100

Host: AMD Radeon Pro W7800 (gfx1100, wave32), HIP_VISIBLE_DEVICES=3 (shared with other agents), ROS_DOMAIN_ID=81. ws_h = Release `-DAUTOWARE_HIP=ON` build of fork moat-port 6dadb250 (underlay autoware_cuda 18726d6, cuda_blackboard 2a121244), ROCm 10.2 SDK, MIGraphX 2.19.0. Method copied from the gfx942 run at 49f57b12 (`$J/moat/projects/autoware_universe/harness/stage2_nodes/a_image/SECTION.md`). J = `/var/lib/jenkins/fleet/jobs/rx7900-20261216-230514-val4-autoware-universe-gfx1100-prompt`, D = `$J/au/a_image`.

## Harness changes against the gfx942 copy

- `scripts/env.sh`: sources `$J/env/env.sh` + ws_h setup, ROS_DOMAIN_ID=81, HOME=$J/env, ROS_LOG_DIR=$D/roslog (so ROS logs do not land under $J/env), RCUTILS_LOGGING_BUFFERED_STREAM=0, PYTHONUNBUFFERED=1.
- `scripts/run_node.sh`: same as before plus `logs/<tag>.handler` (count of `failed to set the handler` lines in the raw node output), `logs/<tag>.amderr` (AMD `:1:` error lines), and the node exit code at the end of `logs/<tag>.log`. AMD_LOG_LEVEL defaults to 1 (error lines, enough for the handler count); 3 for the kernel-name runs. The output filters are SIGPIPE-safe (awk instead of head).
- `scripts/runpair.sh <tag> <secs> yolox|tlfd|tlc <params> -- <run_io args> [';;' <run_io args>...]`: starts the node through run_node.sh, runs the run_io.py captures in order, then stops only this node (pkill matched on our own params path). Replaces job2.sh, whose pkill patterns would match any agent's node.
- `params/*.yaml`: same values as the gfx942 copies; paths point at `$D/models/...` and `$J/w/ws_h/install/...`.
- `models/{yolox,tlc,tlfd}`: symlinks to the HF onnx files in `$J/env/models/hf/...`, copies of the label/color-map files. All compiled programs (`*.gfx1100.*.mxr`) land here.
- Inputs regenerated: `data/tl_scene.npy` (+ `tl_rois.json`) by `scripts/gen_tl_image.py data <ws_h src>/perception/autoware_traffic_light_classifier/test/test_data/traffic_light_normal.png` (same 6 ROIs as before); `data/test_image.jpg` copied from `autoware_tensorrt_yolox/test/`; `*_bgr.npy` derived with cv2 4.6.
- `data/ti_rois.json` and `data/fd_rois.json` were not kept by the gfx942 run, so they were re-placed by hand on the same objects: the 3 real red lights (ids 11-13 / 1-3: (605,131,74,26), (365,255,32,13), (734,262,32,12)), and for the classifier 3 non-light boxes: trees (430,270,60,45), the green LED sign (700,135,92,33), road (600,760,120,50). The boxes are close to, but not pixel-identical with, the earlier ones, so per-ROI confidences on test_image.jpg are not directly comparable with the gfx942 numbers; the GPU-vs-CPU comparison is on identical inputs either way.

## 1. autoware_tensorrt_yolox, seg16cls (yolox.launch.xml default model)

Commands (from $D):
```
scripts/runpair.sh yolox_seg_fp32 1500 yolox $D/params/yolox_seg_fp32.yaml -- --mode yolox --image data/test_image.jpg --out data/yolox_seg_fp32.json --n 3 --timeout 1400
AMD_LOG_LEVEL=3 scripts/runpair.sh yolox_seg_fp32_k 600 yolox $D/params/yolox_seg_fp32.yaml -- --mode yolox --image data/test_image.jpg --out data/yolox_seg_fp32_k.json --n 3 --timeout 500
YOLOX_REF_CONTRACT=0|1 $FLEET_VENV/bin/python -I scripts/yolox_ref.py full models/yolox/yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls.onnx data/test_image_bgr.npy models/yolox/label.txt $J/w/ws_h/install/autoware_tensorrt_yolox/share/autoware_tensorrt_yolox/config/roi_label_remap.csv data/<run>.json data/<run>_mask.npy
```
Parameters: as at gfx942 (shipped yolox_s_plus_opt.param.yaml + launch params; changed precision int8 -> fp32 / fp16, is_roi_overlap_segmentation true -> false, model/label paths -> scratch dir).

fp32 (fresh compile, program written about 70 s after start, first output after 68 s; then a cached AMD_LOG_LEVEL=3 run answering in 4 s):

| reference | frames | detections | max box diff | max score diff | semseg pixels differing |
|---|---|---|---|---|---|
| gfx942 replica, unchanged (`YOLOX_REF_CONTRACT=0`) | 3 | 14/14 matched, same labels | 1 px | 5.12e-03 | 2960 / 595200 (0.50%), margin median 2.0e-02, max 0.37 |
| replica with the gfx1100 weight contraction (`YOLOX_REF_CONTRACT=1`) | 3 + 3 (two launches) | 14/14 matched, same labels | 0 px | 2.38e-07 | 0 / 595200 |

GPU frames are identical to each other. Handler errors (`failed to set the handler`): 0 in both logs. Kernel evidence (logs/yolox_seg_fp32_k.shaders, 3 frames): `resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel` x3, `argmax_gpu_kernel` x3, 565 launches in total (MIGraphX mlir_convolution*, add_relu, contiguous, sigmoid/concat fusions, copyBuffer).

### Finding: the letterbox preprocess rounds differently on gfx1100 (compiler FP contraction, not a wave32 fault)

The unchanged replica, which matched the gfx942 node exactly at 49f57b12, disagreed here at fp32 level-of-fp16 (score 5e-3, 1 px, 0.5% mask pixels). Isolation:
1. MIGraphX alone is exact. `probe/mgx_run` (a 60-line C++ program on the MIGraphX C++ API: parse onnx, compile gpu fp32 with offload copy and `standardize_outputs`, feed a raw tensor) on the replica's input tensor vs CPU ORT: detection output max abs diff 2.2e-04 (rel 2.9e-05), candidate scores 2.6e-06; semseg output 1.6e-05.
2. The node's input tensor differs. `probe/capshim.so` (LD_PRELOAD on the node through `ros2 run --prefix`, wraps `hipLaunchKernel`, after the letterbox kernel syncs the stream and copies its `dst` and `src` buffers to files): the source image the kernel reads is byte-identical to `data/test_image_bgr.npy`, but its output differs from the replica in 224,444 of 2,764,800 values (220,666 by -1, 2,633 by -2, 1,145 by +1), only inside the 960x620 image area, concentrated where a bilinear weight is exactly 1/2 (h or w = 1 mod 3 at scale 4/3).
3. Cause: in `lerp2d`, `centroid_w = (1 + lroundf(centroid_w) - centroid_w) / 2` with `centroid_w = scale * (float)(w + 0.5)` is evaluated by the gfx1100 build as `fma(-scale, w + 0.5, 1 + lroundf(c)) / 2` (the multiply contracted into the subtraction; HIP's default `-ffp-contract=fast-honor-pragmas` permits it). The gfx1100 code object shows it: `llvm-objdump -d --mcpu=gfx1100` of the gfx1100 bundle of `libautoware_tensorrt_yolox_gpu_preprocess.so` has `v_fma_f32 v6, -s8, v7, v2` / `v_fma_f32 v7, -s8, v8, v4` (s8 = the scale argument). A weight of exactly 0.5 then becomes 0.49999973, `lerp1d(int, int, float)` truncates the intermediate 60.99999 to 60, and the pixel drops by 1. A replica with exactly that contraction (`YOLOX_REF_CONTRACT=1` in scripts/yolox_ref.py) reproduces the node tensor bit for bit (0 differing values) and the node's detections and mask exactly (table above).
4. Assessment: not a port defect and not wavefront-related. The kernel source is upstream's, unchanged by the port; the result depends on whether the compiler contracts that expression, which both nvcc (`--fmad=true` default) and HIP clang may do; the gfx942 build at 49f57b12 evidently did not. Effect on the model output is at fp16 level (score 5e-3, 1 px). Upstream's arithmetic (truncating near-integer intermediates) is what makes it visible. Not reported as a defect; noted for the record. (While extracting the code object, `llvm-objdump --offloading` wrote its two bundle files next to the .so in ws_h's install lib dir; they were moved out to probe/isa at once, so ws_h is as before.)

fp16 (the shipped precision for this model is int8; as at gfx942, an fp16 run was added; `params/yolox_seg_fp16.yaml`; fresh compile, first output after 63 s):

| reference | frames | detections | max box diff | max score diff | semseg pixels differing |
|---|---|---|---|---|---|
| CPU fp32, replica unchanged | 3 | 14/14 matched, same labels | 2 px | 6.55e-03 | 3017 (0.51%) |
| CPU fp32, replica with the contraction | 3 | 14/14 matched, same labels | 2 px | 1.44e-03 | 416 / 595200 (0.070%), all low-margin (CPU top1-top2 margin median 3.7e-03, max 7.3e-02) |

Same class set present in the mask. Handler errors: 0.

Comparison with gfx942 49f57b12: fp32 there 14/14, 0 px, score 6.9e-07, 0 mask pixels against the uncontracted replica; here the same against the contracted replica (2.4e-07), and 1 px / 5.1e-03 / 0.50% against the uncontracted one (the finding above). fp16 there 14/14, 0 px, 3.6e-03, 0.085% pixels; here 14/14, 2 px, 1.4e-03, 0.070%.

Verdict: PASS (fp32 exact against the replica of the code the gfx1100 compiler emitted; fp16 within fp16 tolerance). No stall: every launch answered (fresh compiles in 63-68 s, cached in 2-4 s).

## 2. autoware_tensorrt_yolox, car_ped_tl_detector (yolox_s_car_ped_tl_detector_960_960_batch_1, fp32)

```
scripts/runpair.sh yolox_tl_fp32 1500 yolox $D/params/yolox_tl_fp32.yaml -- --mode yolox --image data/test_image.jpg --out data/yolox_tl_fp32.json --n 5 --timeout 1400
YOLOX_REF_CONTRACT=0|1 $FLEET_VENV/bin/python -I scripts/yolox_ref.py full models/yolox/yolox_s_car_ped_tl_detector_960_960_batch_1.onnx data/test_image_bgr.npy models/yolox/car_ped_tl_detector_labels.txt $J/w/ws_h/install/autoware_tensorrt_yolox/share/autoware_tensorrt_yolox/config/traffic_light_roi_label_remap.csv data/yolox_tl_fp32.json
```
Parameters as at gfx942 (yolox_traffic_light_detector.param.yaml values, precision fp16 -> fp32, car_ped_tl_detector_labels.txt, traffic_light_roi_label_remap.csv, no semseg remap). Fresh compile, first output after about 100 s; 15 frames captured.

Result: 4 detections per frame (3 traffic_light on the three red lights, (606,130,70,53) 0.914, (364,254,30,22) 0.915, (733,261,32,24) 0.909; 1 pedestrian_traffic_light (216,306,10,18) 0.732), 15/15 frames 4/4 matched with identical labels and 0 px box difference. Max score diff: 1.19e-07 (10 frames) / 1.79e-07 (5 frames) against the contracted replica; 4.33e-03 (0 px) against the uncontracted one. Handler errors: 0. No stall.

Comparison with gfx942: 4/4 x 13 frames, 0 px, 2.4e-07 -- the same.

Verdict: PASS.

## 4. autoware_traffic_light_classifier, CNN (traffic_light_classifier_mobilenetv2_batch_6)

```
scripts/runpair.sh tlc_fp32 1800 tlc $D/params/tlc_fp32.yaml -- --mode cls --image data/tl_scene.npy --rois data/tl_rois.json --out data/tlc_fp32_scene.json --n 3 --timeout 1750 ';;' --mode cls --image data/test_image.jpg --rois data/ti_rois.json --out data/tlc_fp32_ti.json --n 3 --timeout 120
/usr/bin/python3 scripts/pre_cls.py data/tl_scene.npy data/tl_rois.json data/cls_scene_in.npy   (and data/test_image.jpg data/ti_rois.json data/cls_ti_in.npy)
$FLEET_VENV/bin/python -I scripts/ref_cls.py models/tlc/traffic_light_classifier_mobilenetv2_batch_6.onnx data/cls_<in>_in.npy models/tlc/lamp_labels.txt data/tlc_fp32_<in>.json data/<rois>.json
```
Parameters as at gfx942 (shipped car_traffic_light_classifier.param.yaml values, classifier_type 1, launch-default model and labels from the scratch dir; precision fp16 -> fp32 for the tight run). Reference: exact CPU replica of `preprocess_opt` + CPU ORT + upstream argmax decode (CPU preprocess in the node, so no compiler-contraction question here).

fp32: fresh MIGraphX compile, first output after 872 s (compile ran alongside the yolox runs); the second input answered in 5 s.

| input | outputs | class agreement | max abs conf diff vs CPU ORT |
|---|---|---|---|
| synthetic scene (5 drawn lights + package crop) | 3 frames x 6 | 18/18 | 1.19e-07 |
| test_image.jpg (3 real red lights + trees, LED sign, road) | 3 frames x 6 | 18/18 | 1.19e-07 |

Ground truth: the 5 drawn lights and the package crop red/green/yellow/red/green/green (conf >= 0.9996); the 3 real lights red circle (>= 0.99999); trees, LED sign, road -> unknown (my re-placed LED-sign box gives unknown where the gfx942 box gave "red,right"; CPU and GPU agree in both cases). Node outputs identical across frames. Handler errors: 0. No stall.

## 3. autoware_traffic_light_fine_detector (tlr_car_ped_yolox_s_batch_6)

```
scripts/runpair.sh tlfd_fp32 1500 tlfd $D/params/tlfd_fp32.yaml -- --mode fd --image data/test_image.jpg --rois data/fd_rois.json --out data/tlfd_fp32_ti.json --n 3 --timeout 1400 --fd_margin 30 ';;' --mode fd --image data/tl_scene.npy --rois data/tl_rois.json --out data/tlfd_fp32_scene.json --n 3 --timeout 200 --fd_margin 30
AMD_LOG_LEVEL=3 scripts/runpair.sh tlfd_fp32_k 600 tlfd $D/params/tlfd_fp32.yaml -- --mode fd --image data/tl_scene.npy --rois data/tl_rois.json --out data/tlfd_fp32_k_scene.json --n 3 --timeout 500 --fd_margin 30
scripts/runpair.sh tlfd_fp16 1500 tlfd $D/params/tlfd_fp16.yaml -- (same two captures, --n 2)
YOLOX_REF_CONTRACT=0|1 $FLEET_VENV/bin/python -I scripts/yolox_ref.py fd models/tlfd/tlr_car_ped_yolox_s_batch_6.onnx data/<test_image|tl_scene>_bgr.npy models/tlfd/tlr_labels.txt data/<fd|tl>_rois.json 30 data/<run>.json
```
Parameters: shipped traffic_light_fine_detector.param.yaml (score 0.3, NMS 0.65, approximate_sync false, gpu_id 0) + launch-default model/labels in the scratch dir; precision fp16 -> fp32 for the tight runs, shipped fp16 for the second. Inputs: image + rough ROIs (expected box + 30 px, clamped) + expected ROIs, same stamp; (a) test_image.jpg with the 3 real red lights (batch padded 3 -> 6), (b) the synthetic scene with 6 ROIs (one full batch).

| run | input | outputs compared | max coord diff vs CPU replica (uncontracted / contracted) |
|---|---|---|---|
| fp32 (fresh compile, first output 102 s) | (a) test_image | 3 frames x 3 ROIs | 0 / 0 |
| fp32 | (b) scene | 3 x 6 | 0 / 0 |
| fp32 cached, AMD_LOG_LEVEL=3 | (b) scene | 3 x 6 | 0 / 0 |
| fp16 shipped (fresh compile, first output 82 s) | (a) | 2 x 3 | 0 / 0 |
| fp16 shipped | (b) | 2 x 6 | 0 / 0 |

Output ROIs: (a) (605,130,72,54), (365,254,30,23), (734,261,30,22) (CPU detection scores 0.936/0.789/0.855); (b) all 6 found, e.g. (148,200,177,63) ... (600,498,59,43). The integer ROI outputs are insensitive to the 1-gray-level preprocessing difference, so both replicas agree exactly. The multi-scale kernel's gfx1100 code also contracts its weight (`v_fma_f32 v15, -v1, v13, v9` and similar in the disassembly). Handler errors: 0 in all three logs. No stall.

Kernel evidence (logs/tlfd_fp32_k.shaders, 3 frames): `multi_scale_resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel` x3, 440 launches in total (mlir_convolution_broadcast_add_sigmoid_mul and other MIGraphX kernels, copyBuffer).

Comparison with gfx942: 9 + 18 fp32 outputs and 6 + 12 fp16 outputs, all 0 px there; the same counts and 0 px here (plus 18 from the kernel-trace run). The ROI boxes for (a) were re-placed, so the coordinates differ by a pixel from the gfx942 ones ((605,130,72,55) etc.).

Verdict: PASS (fp32 and fp16).

## 4 (cont.). Classifier fp16 (shipped precision) and kernel evidence

```
AMD_LOG_LEVEL=3 scripts/runpair.sh tlc_fp32_k 600 tlc $D/params/tlc_fp32.yaml -- --mode cls --image data/test_image.jpg --rois data/ti_rois.json --out data/tlc_fp32_k_ti.json --n 3 --timeout 500
scripts/runpair.sh tlc_fp16 1800 tlc $D/params/tlc_fp16.yaml -- --mode cls --image data/test_image.jpg --rois data/ti_rois.json --out data/tlc_fp16_ti.json --n 2 --timeout 1750 ';;' --mode cls --image data/tl_scene.npy --rois data/tl_rois.json --out data/tlc_fp16_scene.json --n 2 --timeout 200
```
fp16: fresh compile, first output after 421 s (the GPU was less busy than during the fp32 compile, 872 s).

| run | input | outputs | class agreement | max abs conf diff vs CPU fp32 ORT |
|---|---|---|---|---|
| fp32 cached (AMD_LOG_LEVEL=3) | test_image.jpg | 3 x 6 | 18/18 | 1.19e-07 |
| fp16 | test_image.jpg | 2 x 6 | 12/12 | 4.77e-07 |
| fp16 | synthetic scene | 2 x 6 | 12/12 | 2.74e-06 |

(gfx942: fp16 12/12 + 12/12, max 2.5e-03, which came from its LED-sign ROI with conf 0.89; every ROI here is classified with conf >= 0.9996, where fp16 error is small.) Handler errors: 0 in tlc_fp32, tlc_fp32_k, tlc_fp16. No stall.

Kernel evidence (logs/tlc_fp32_k.shaders, 3 inferences): MIGraphX kernels only (mlir_convolution_broadcast_add_clip 51, channelwise_conv_add_clip_kernel 51, mlir_convolution_add 30, mlir_convolution 24, mlir_reshape_dot 3, softmax add_reduce_max_sub_exp_reduce_sum_div_kernel 3, add_clip_mul_reduce_sum_kernel 3, layout_kernel 3, hip_fill_kernel 12) plus __amd_rocclr_copyBuffer 57. No autoware_tensorrt_classifier preprocess kernel, as at gfx942 (the node preprocesses on the CPU).

Verdict: PASS (fp32 36/36 + 18 classes at 1.2e-07; fp16 24/24 at 2.7e-06).

## Log noise seen in every fresh compile (not failures)

Each node's AMD error-level lines (`logs/<tag>.amderr`, AMD_LOG_LEVEL=1) hold about 108 `hip_fatbin.cpp:881 Failed to load device type specific kpack object for ISA amdgcn-amd-amdhsa--gfx1100, err: 5, host binary: .../libMIOpen.so.1` lines and, on a fresh MIGraphX compile, one `hiprtcInternal.cpp:215 Failing to compile to realloc`. The programs compiled and ran correctly in every case; no `failed to set the handler` line in any of the 12 node logs (10 measurement runs + 2 capture-shim runs; one further shim launch of mine aborted in rcl argument parsing because the shell expanded `~` in a remap rule, rc 250, before any GPU work; its log was overwritten by the corrected rerun).

## Summary (gfx1100, fork 6dadb250, MIGraphX 2.19.0)

| node | model | precision | result | handler errors | verdict | gfx942 49f57b12 |
|---|---|---|---|---|---|---|
| tensorrt_yolox | seg16cls (yolox.launch.xml default) | fp32 | 14/14 dets x 6 frames, 0 px, score 2.4e-07, mask 0/595200 px vs the replica of the emitted code; vs the gfx942 replica 1 px, 5.1e-03, 0.50% px | 0 | PASS | 14/14, 0 px, 6.9e-07, 0 px |
| tensorrt_yolox | seg16cls | fp16 | 14/14 x 3, 2 px, score 1.4e-03, mask 0.070% px (low margin) | 0 | PASS | 14/14, 0 px, 3.6e-03, 0.085% |
| tensorrt_yolox | car_ped_tl_detector b1 | fp32 | 4/4 x 15 frames, 0 px, score 1.8e-07 | 0 | PASS | 4/4 x 13, 0 px, 2.4e-07 |
| traffic_light_fine_detector | tlr yolox b6 | fp32 | 9 + 18 + 18 ROI outputs, all 0 px | 0 | PASS | 9 + 18, 0 px |
| traffic_light_fine_detector | tlr yolox b6 | fp16 | 6 + 12 ROI outputs, 0 px | 0 | PASS | 6 + 12, 0 px |
| traffic_light_classifier CNN | mobilenetv2 b6 | fp32 | 54/54 classes, max conf diff 1.2e-07 | 0 | PASS | 36/36, 1.8e-07 |
| traffic_light_classifier CNN | mobilenetv2 b6 | fp16 | 24/24, 2.7e-06 | 0 | PASS | 24/24, 2.5e-03 |

No stall in any of the 12 node launches (fresh compiles: yolox seg 63-68 s, tl detector 100 s, fine detector 82-102 s, classifier 421-872 s; cached launches answered in 2-5 s). Port kernels seen launching: yolox `resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel`, `argmax_gpu_kernel`, `multi_scale_resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel`; no classifier preprocess kernel.

Defects: none in the port. One recorded difference: on gfx1100 the compiler contracts upstream's bilinear weight `(1 + lroundf(c) - c) / 2` into an fma, so the yolox letterbox preprocess differs from the gfx942 build by -1/-2/+1 gray levels in 8.1% of input values (bit-exact with a replica of the contracted arithmetic; confirmed in the gfx1100 ISA). Effect on outputs is at fp16 level (fp32 score 5e-3, 1 px, 0.5% of mask pixels). Upstream source, not changed by the port; recorded, not a defect.

Probes kept (small): `probe/mgx_run.cpp` (MIGraphX standalone runner), `probe/capshim.cpp` (kernel-output capture via LD_PRELOAD), `probe/variants*.py`, `probe/cmp_yolox.py`; built binaries, captured tensors, the extracted code object and all `.mxr` programs deleted at the end.
