# b_cp_pp (val5): lidar_centerpoint, pointpainting, lidar_apollo_instance_segmentation on MI300X gfx942 at c8e5850f

Fork moat-port c8e5850f (ws_h Release -DAUTOWARE_HIP=ON, gfx942), underlay autoware_cuda moat-fix-14 139e1970 + cuda_blackboard 2a121244, MIGraphX 2.19.0 (f0239c9), ROCm 10.2 SDK, HIP_VISIBLE_DEVICES=6 (dispatcher pin, kept), ROS_DOMAIN_ID 82. Directory D=$J/w/s2nodes/b_cp_pp. Scripts are copies of $H/stage2_nodes/b_cp_pp/scripts and $H/stage2_nodes/c_tf_apollo_frnet/scripts/ap_* (+ tf_pubcap.py, tf_gen_cloud.py) with paths rewritten to this job; topics /s83 -> /b82. Every node run WITHOUT AMD_SERIALIZE_KERNEL and without HSA_ENABLE_INTERRUPT (scripts/env.sh unsets both; neither was ever needed). Every GPU process under `ulimit -c 0` and `timeout`. Process kills only by the PID tree each driver started (no host-wide patterns).

Scratch model dirs (symlinks to the HF onnx files + copies of the yaml files), empty of .mxr before the first run, so every program was compiled fresh in this run: models/cp_base, models/pp, ap/models/lidar_apollo_instance_segmentation.

Inputs: `BEAMS=128 HRES=0.1 SENSOR_Z=2.5 $FLEET_VENV/bin/python -I scripts/gen_cloud.py data` -> "points 219659 dropped by thinning 175260" (data/cloud.npy (219659,4) float32, data/boxes.json), the same count as 6dadb250. Apollo: `$FLEET_VENV/bin/python -I scripts/tf_gen_cloud.py ap/tf_data` -> frame 0 24520 points, frame 1 35771 points (same as 6dadb250).

## Why the underlay change should not touch these programs

autoware_cuda 18726d6 -> 139e197 keeps reduce_mean/sqdiff/rsqrt in fp32 for fp16 programs only when the ONNX model has a node in `kNormalizationOnnxOps` (GroupNormalization, InstanceNormalization, LayerNormalization, MeanVarianceNormalization, ReduceMean, SimplifiedLayerNormalization, SkipLayerNormalization, SkipSimplifiedLayerNormalization; `$J/env/aw_ws/src/autoware_cuda/autoware_tensorrt_common/src/migraphx_common.cpp` lines 428-449, used at 1201-1216). Op types of the five models, read with onnx 1.21 (main graph and subgraphs): pts_voxel_encoder(_pointpainting).onnx: BatchNormalization, Concat, Constant, ConstantOfShape, Expand, Gather, MatMul, ReduceMax, Relu, Shape, Tile, Transpose, Unsqueeze; pts_backbone_neck_head(_pointpainting).onnx: BatchNormalization, Concat, Conv, ConvTranspose, Relu; vlp-16.onnx: Concat, Conv, ConvTranspose, Relu. No trigger op in any of them, so the fp16 programs are quantized whole as before; the fp16 .mxr.key files carry no fp16-exclusion line (only migraphx version, target, precision, model hash, profiles). fp32 programs are not affected by the rule at all. The results below confirm it: every number is within the run-to-run spread of 6dadb250.

## 1. autoware_lidar_centerpoint (base v4.1) -- PASS

Commands: `scripts/exp.sh fp32_r01` ... `fp32_r10` (each: `scripts/run_cp_node.sh scripts/cp_override.param.yaml logs/exp_<tag>.log` = `ros2 run autoware_lidar_centerpoint autoware_lidar_centerpoint_node` with models/cp_base/ml_package.param.yaml, installed config/centerpoint_common.param.yaml and the override; then `/usr/bin/python3 scripts/pub_cp.py data/cloud.npy /b82/pointcloud /b82/objects data/exp_<tag>.json 2 base_link 1.0`; then the node's PID tree is stopped). Parameters changed: model_path -> models/cp_base, trt_precision fp32 (shipped fp16), densification_params.num_past_frames 0 (shipped 1). fp16 run: `OVR=scripts/cp_override_fp16.param.yaml scripts/exp.sh fp16_r01` (only trt_precision fp16).

Reference (exact CPU reference): `$FLEET_VENV/bin/python -I scripts/ref_cp.py scripts/cp_cfg.json data/cloud_xyzt0.npy models/cp_base/pts_voxel_encoder.onnx models/cp_base/pts_backbone_neck_head.onnx data/exp_<tag>.json data/cp_ref_<tag>.json` (cloud_xyzt0 = cloud with column 3 = 0; deleted after). Reference: points_in_range 216927, pillars 24935, raw_boxes 12, after circle NMS 5, final 5: CAR 0.764 (-11.999, 2.050), CAR 0.699 (10.129, 3.419), CAR 0.446 (16.142, -4.976), CAR 0.389 (5.987, -12.046), TRUCK 0.357 (-8.151, -5.967). Identical to 6dadb250 / 49f57b12.

Compile: fresh fp32 programs (pts_voxel_encoder.gfx942.fp32.mxr 47 KB, pts_backbone_neck_head.gfx942.fp32.mxr 20.4 MB), subscriber ready 23 s after start in r01; r02-r10 loaded the cached programs (ready in 3 s). fp16 fresh compile, ready 28 s.

| run | published | boxes gpu/ref | unmatched/extra/label mismatch | max dxy (m) | max dz | max dsize | max dyaw | max dscore | handler errors |
|---|---|---|---|---|---|---|---|---|---|
| fp32 r01 (fresh compile) | 2/2 | 5/5, 5/5 | 0/0/0 | 4.02e-6 | 2.62e-6 | 8.58e-6 | 1.38e-5 | 5.16e-6 | 0 |
| fp32 r02 | 2/2 | 5/5, 5/5 | 0/0/0 | 4.02e-6 | 2.56e-6 | 8.58e-6 | 1.28e-5 | 5.96e-6 | 0 |
| fp32 r03 | 2/2 | 5/5, 5/5 | 0/0/0 | 4.02e-6 | 2.50e-6 | 5.72e-6 | 1.27e-5 | 5.51e-6 | 0 |
| fp32 r04 | 2/2 | 5/5, 5/5 | 0/0/0 | 4.02e-6 | 2.56e-6 | 8.58e-6 | 1.38e-5 | 5.22e-6 | 0 |
| fp32 r05 | 2/2 | 5/5, 5/5 | 0/0/0 | 4.02e-6 | 2.50e-6 | 8.58e-6 | 1.28e-5 | 6.02e-6 | 0 |
| fp32 r06 | 2/2 | 5/5, 5/5 | 0/0/0 | 4.02e-6 | 2.50e-6 | 5.72e-6 | 1.37e-5 | 5.04e-6 | 0 |
| fp32 r07 | 2/2 | 5/5, 5/5 | 0/0/0 | 4.02e-6 | 2.62e-6 | 8.58e-6 | 1.38e-5 | 5.22e-6 | 0 |
| fp32 r08 | 2/2 | 5/5, 5/5 | 0/0/0 | 4.02e-6 | 2.50e-6 | 8.58e-6 | 1.31e-5 | 5.96e-6 | 0 |
| fp32 r09 | 2/2 | 5/5, 5/5 | 0/0/0 | 4.02e-6 | 2.62e-6 | 5.72e-6 | 1.35e-5 | 5.13e-6 | 0 |
| fp32 r10 | 2/2 | 5/5, 5/5 | 0/0/0 | 4.02e-6 | 2.56e-6 | 5.72e-6 | 1.33e-5 | 6.02e-6 | 0 |
| fp16 r01 (fresh compile) | 2/2 | 5/5, 5/5 | 0/0/0 | 3.14e-4 | 1.65e-3 | 3.24e-3 | 7.05e-4 | 3.43e-3 | 0 |

Summary: 10 of 10 fp32 runs publish 2 of 2 (20 outputs), every output 5/5 boxes (4 CAR, 1 TRUCK), position 4.02e-6 m, z 2.62e-6, size 8.58e-6, yaw 1.38e-5, score 6.02e-6; 0 handler errors in all 11 node logs. 6dadb250: 10 of 10 runs 2 of 2, 5/5, position 4.0e-6, z 2.5e-6, size 5.7e-6, yaw 1.3e-5, score 5.1e-6, 0 handler errors. Difference: position identical; score/size/yaw maxima differ in the last digit because each message's per-pillar float sums (atomic order) and the 20 outputs here are all compared with the fresh reference (6dadb250 quoted the reference comparison of one run's two outputs; its 49f57b12 serialized runs showed size 8.58e-6 and score 5.39e-6, the same spread). fp16 vs fp32 CPU reference: 6dadb250 recorded no CenterPoint fp16 number; the 49f57b12 fp16 run gave position 2.6e-4 to 3.8e-4, z 1.65e-3 to 2.63e-3, size 3.24e-3, yaw 7.5e-4, score 3.1e-3 to 3.9e-3, the same magnitudes as here, as expected with no trigger op in the model.

Verdict: PASS (fp32 exact reference 20/20 outputs; fp16 shipped precision same 5 detections at fp16 error level; no hang without serialization; 0 handler errors).

## 2. pointpainting (autoware_image_projection_based_fusion pointpainting_fusion_node) -- PASS

Commands: `scripts/exp_pp.sh ship_r1` ... `ship_r5` (shipped thresholds, fp32, 2 messages each) and `OVR=scripts/pp_override_car027.param.yaml N=3 scripts/exp_pp.sh car027`. Each: `scripts/run_pp_node.sh <override> logs/pp_<tag>.log` = `ros2 run autoware_image_projection_based_fusion pointpainting_fusion_node` with installed config/pointpainting.param.yaml, models/pp/pointpainting_ml_package.param.yaml, installed fusion_common and pointpainting_common, models/pp/detection_class_remapper.param.yaml, and the override; inputs `/usr/bin/python3 scripts/pub_pp.py data/cloud.npy data/boxes.json data/pp_<tag> <N> 1.0` (cloud, static TF base_link -> camera0_optical, CameraInfo 1920x1080 f=1000, 2 CAR ROIs car_a (341,569,407,252) and car_b (1150,557,300,142), the same as 6dadb250). Parameters changed (as 6dadb250): onnx/engine paths -> models/pp, trt_precision fp32, num_past_frames 0, rois_number 1 with /b82 rois0/camera_info0, rois_timestamp_offsets [0.0], point_project_to_unrectified_image [false], approximate_camera_projection [true], matching_strategy naive 0.05; car027 additionally min_confidence_scores CAR [0.27]*4.

Compile: fresh fp32 programs in models/pp (encoder 47 KB, head 20.4 MB), ready 23 s in ship_r1; later runs loaded them (3 s).

Shipped thresholds: 5 of 5 runs publish 2 of 2; all 10 outputs are TRUCK 0.4897 at (-8.148, -5.912) (score 0.48971531 / 0.48971543); 0 handler errors in each of the 5 node logs. 6dadb250: 5 of 5 runs 2 of 2, each the TRUCK 0.4897 at (-8.148, -5.912), 0 handler errors. Identical.

Full painting reference (car027, 3 messages): published 3 of 3, 0 handler errors. `$FLEET_VENV/bin/python -I scripts/paint_ref.py data/cloud.npy data/pp_car027_cam.json data/pp_points.npy` -> points 218281, in_image 54026, painted_car 7607, double_painted 0, within 1e-3 px of an ROI border 0. `$FLEET_VENV/bin/python -I scripts/ref_cp.py scripts/pp_cfg_car027.json data/pp_points.npy models/pp/pts_voxel_encoder_pointpainting.onnx models/pp/pts_backbone_neck_head_pointpainting.onnx data/pp_car027_gpu.json data/ref_pp_points.json` -> ref points_in_range 218281, pillars 25619, raw 4, after circle 2, final 2 (TRUCK 0.490 at (-8.148, -5.912), CAR 0.286 at (10.130, 3.429)).

| output | gpu/ref | unmatched/extra/label | max dxy (m) | max dz | max dsize | max dyaw | max dscore |
|---|---|---|---|---|---|---|---|
| 0 | 2/2 | 0/0/0 | 2.92e-6 | 2.15e-6 | 1.81e-5 | 1.81e-6 | 3.67e-6 |
| 1 | 2/2 | 0/0/0 | 2.92e-6 | 2.62e-6 | 2.10e-5 | 1.69e-6 | 3.43e-6 |
| 2 | 2/2 | 0/0/0 | 2.92e-6 | 2.62e-6 | 1.81e-5 | 1.81e-6 | 3.55e-6 |

Painting sensitivity: the same reference with the three class bits zeroed gives only the TRUCK (raw 3, final 1), and the GPU output against it is `gpu=2 ref=1 gpu_extra=1`, so the GPU CAR exists only because the node painted car_a's points as the reference did. 6dadb250: 218,281 in range, 7,607 painted CAR, 0 painted twice, 0 near a border; 3/3 outputs 2/2 boxes incl. the painting-dependent CAR, position 2.9e-6, size 2.1e-5, yaw 1.9e-6, score 3.7e-6. Identical within the last digit (same atomic-order spread).

Verdict: PASS (no hang without serialization; 0 handler errors in all 6 runs).

## 3. lidar_apollo_instance_segmentation (vlp-16) -- PASS

Command (`scripts/ap_run.sh <tag> <prec> 0,1,0`): `ros2 launch autoware_lidar_apollo_instance_segmentation lidar_apollo_instance_segmentation.launch.xml model:=model_16 data_path:=$D/ap/models precision:=<fp32|fp16> input/pointcloud:=/b82/ap_points output/objects:=/b82/ap_objects` plus `/usr/bin/python3 scripts/ap_pubcap.py ap/tf_data ap/logs/ap_<tag>.npz 0,1,0`. Shipped vlp-16.param.yaml; nothing changed but data_path, precision and remaps. Reference: `$FLEET_VENV/bin/python -I scripts/ap_reference.py ap/models/lidar_apollo_instance_segmentation/vlp-16.onnx ap/tf_data ap/tf_data/ap_ref.npz 0,1` (numpy FeatureGenerator + CPU ORT 1.32 + Python Cluster2D), compared with `scripts/ap_compare.py ap/tf_data/ap_ref.npz ap/logs/ap_<tag>.npz 0,1,0`.

Compile: fp32 fresh, subscriber up 15.5 s after launch; fp16 fresh, 15.5 s.

| run | clusters node/ref (3 frames) | labels | point sets | xyz diff | score max diff | heading max diff | handler errors |
|---|---|---|---|---|---|---|---|
| fp32 | 5/5, 5/5, 5/5 | identical (CAR) | identical (counts equal, max pt diff 0) | 0 | 3.06e-8 | 9.95e-8 | 0 |
| fp16 | 5/5, 5/5, 5/5 | identical (CAR) | identical (counts equal, max pt diff 0) | 0 | 1.47e-4 | 5.54e-4 | 0 |

6dadb250: fp32 5/5 x 3, identical point sets, xyz 0, score 3.1e-8, heading 1.0e-7; fp16 same clusters, score 1.5e-4, heading 5.5e-4; 0 handler errors. Identical to the reported digits (vlp-16 has no trigger op, so the fp16 program is quantized whole as before).

Verdict: PASS.

## Per-node summary

| node | this run (c8e5850f, underlay 139e197) | 6dadb250 (underlay 18726d6) | verdict |
|---|---|---|---|
| lidar_centerpoint fp32 | 10/10 runs 2/2; 20/20 outputs 5/5 (4 CAR, 1 TRUCK); pos 4.02e-6, size 8.6e-6, yaw 1.4e-5, score 6.0e-6; 0 handler errors | 10/10 runs 2/2; 5/5; pos 4.0e-6, size 5.7e-6, yaw 1.3e-5, score 5.1e-6; 0 | PASS |
| lidar_centerpoint fp16 | 2/2; 5/5; pos 3.1e-4, size 3.2e-3, yaw 7.1e-4, score 3.4e-3; 0 | not recorded (49f57b12: pos 3.8e-4, size 3.2e-3, score 3.9e-3) | PASS |
| pointpainting shipped fp32 | 5/5 runs 2/2, each TRUCK 0.4897 (-8.148, -5.912); 0 | same | PASS |
| pointpainting car027 + painting ref | 3/3; 218,281 in range, 7,607 painted; 2/2 incl. painting-dependent CAR; pos 2.9e-6, score 3.7e-6; 0 | same (pos 2.9e-6, score 3.7e-6) | PASS |
| apollo vlp-16 fp32 | 5/5 x 3, identical sets, score 3.1e-8; 0 | same | PASS |
| apollo vlp-16 fp16 | 5/5 x 3, identical sets, score 1.5e-4; 0 | same | PASS |

Port defect: none found. No hang, no lost callback (0 `failed to set the handler` lines in all 19 node logs), no serialization env needed.

## Cleanup

Deleted: CenterPoint fp16 programs, all pointpainting and apollo programs, derived arrays (cloud_xyzt0.npy, pp_points*.npy, ap_ref_cnn_*.npy, apollo frame_2.npy). Kept: the CenterPoint base fp32 programs in $D/models/cp_base (pts_voxel_encoder.gfx942.fp32.mxr + .key, pts_backbone_neck_head.gfx942.fp32.mxr + .key, compiled fresh in this run at 05:20) for read-only reuse; inputs (data/cloud.npy, data/boxes.json, ap/tf_data frame_0/1), json/npz outputs and logs. No process left running. `du -sh $D`: 26M.
