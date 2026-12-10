# b_cp_pp: lidar_centerpoint and pointpainting on MI300X (gfx942), ROS_DOMAIN_ID 82

Fork moat-port 49f57b12f, ws_h Release -DAUTOWARE_HIP=ON, MIGraphX 2.19.0, ROCm 10.2 SDK, HIP_VISIBLE_DEVICES=3.
All scripts under `$J/w/s2nodes/b_cp_pp/scripts`, data under `data/`, logs under `logs/`.

## 4. autoware_lidar_centerpoint (autoware_lidar_centerpoint_node)

### Setup
- Model: `$J/env/models/hf/lidar_centerpoint/base` (v4.1, encoder_in_feature_size 9, point_feature_size 4 = x,y,z,time_lag, 480x480 grid). Scratch model dir `models/cp_base` holds symlinks to the two onnx files and copies of `ml_package.param.yaml` / `detection_class_remapper.param.yaml`, so the new `.gfx942.fp32.mxr` programs land there.
- Node launch (`scripts/run_cp_node.sh`): `ros2 run autoware_lidar_centerpoint autoware_lidar_centerpoint_node` with `-r ~/input/pointcloud:=/b82/pointcloud -r ~/output/objects:=/b82/objects`, param files `models/cp_base/ml_package.param.yaml`, the installed `config/centerpoint_common.param.yaml`, and `scripts/cp_override.param.yaml`.
- Parameters changed (cp_override.param.yaml): `model_path` -> scratch dir; `trt_precision: fp32` (shipped fp16); `densification_params.num_past_frames: 0` (shipped 1) so every message is an independent single sweep (no TF needed, time_lag 0, exact reference). Everything else shipped (score thresholds 0.35, circle NMS 0.5, IoU-BEV NMS 0.1/10 m, max_voxel_size 40000).
- Input (`scripts/gen_cloud.py`, env BEAMS=128 HRES=0.1 SENSOR_Z=2.5): deterministic ray-cast scan of a 128-beam sensor at (0,0,2.5) in `base_link` over a ground plane z=0 with 4 car-sized boxes, 1 truck-sized box and 1 pedestrian-sized box; PointXYZIRC layout (x,y,z f32, intensity u8, return_type u8, channel u16, point_step 16), 219659 points. Points are thinned (seeded random) to at most 32 per 0.32 m pillar so the node's random point subsampling (`shufflePoints` + `generateVoxels_random` drop beyond 32) never triggers and voxelization is deterministic up to point order. Published by `scripts/pub_cp.py` (rclpy, SensorDataQoS, frame base_link) once per second; outputs captured from `/b82/objects`.
- Reference (`scripts/ref_cp.py`, `scripts/cp_cfg.json`): numpy replica of upstream preprocess (range filter, pillar index, per-pillar mean, 9 features x,y,z,t,dx,dy,dz,cx,cy as in `generateFeatures_kernel`), CPU ONNX Runtime 1.32 on `pts_voxel_encoder.onnx` and `pts_backbone_neck_head.onnx`, numpy scatter, upstream `generateBoxes3D_kernel` decode (sigmoid, distance-binned thresholds, yaw-norm threshold), score sort, circle NMS, ros_utils yaw conversion (-yaw - pi/2), and perception_utils IouBevNms (rotated-polygon IoU). Comparison: greedy match by BEV distance (<1 m), label, |dz|, max size error, yaw error modulo pi (car-like objects are SIGN_UNKNOWN), score.

### Result fp32 (reference type: exact CPU reference, upstream pre/post replicated + CPU ORT on the same onnx)
`data/cloud_xyzt0.npy` is `data/cloud.npy` with column 3 set to 0 (time_lag of a single sweep; deleted after use, regenerate with numpy).
Run with `AMD_SERIALIZE_KERNEL=2` (see the hang below): `N=3 scripts/exp.sh fp32_ser2 AMD_SERIALIZE_KERNEL=2`, then
`$FLEET_VENV/bin/python -I scripts/ref_cp.py scripts/cp_cfg.json data/cloud_xyzt0.npy models/cp_base/pts_voxel_encoder.onnx models/cp_base/pts_backbone_neck_head.onnx data/exp_fp32_ser2.json data/cp_ref.json`

```
ref: points_in_range=216927 pillars=24935 raw_boxes=12 after_circle=5 final=5
gpu output 0: gpu=5 ref=5 ref_unmatched=0 gpu_extra=0 label_mismatch=0 max_dxy=4.02e-06 max_dz=2.38e-06 max_dsize=8.58e-06 max_dyaw=1.32e-05 max_dscore=5.39e-06
gpu output 1: gpu=5 ref=5 ref_unmatched=0 gpu_extra=0 label_mismatch=0 max_dxy=4.02e-06 max_dz=2.62e-06 max_dsize=8.58e-06 max_dyaw=1.29e-05 max_dscore=4.92e-06
gpu output 2: gpu=5 ref=5 ref_unmatched=0 gpu_extra=0 label_mismatch=0 max_dxy=4.02e-06 max_dz=2.44e-06 max_dsize=8.58e-06 max_dyaw=1.32e-05 max_dscore=4.59e-06
```
Detections (GPU = ref to 3 decimals): 4 CAR (scores 0.764, 0.699, 0.446, 0.389) at the 4 synthetic cars, 1 TRUCK (0.357) at the truck box; the pedestrian box is below threshold in both. Three repeated messages give the same detections (scores differ by <1e-6, from atomic-order float sums).

### fp16 (shipped precision) agreement
`OVR=scripts/cp_override_fp16.param.yaml N=3 scripts/exp.sh fp16_ser2 AMD_SERIALIZE_KERNEL=2` (only change vs fp32 run: trt_precision fp16; fp16 programs compiled into models/cp_base), compared with the same fp32 CPU reference:
```
gpu output 0: gpu=5 ref=5 ref_unmatched=0 gpu_extra=0 label_mismatch=0 max_dxy=3.39e-04 max_dz=1.65e-03 max_dsize=3.24e-03 max_dyaw=7.27e-04 max_dscore=3.88e-03
gpu output 1: gpu=5 ref=5 ref_unmatched=0 gpu_extra=0 label_mismatch=0 max_dxy=3.78e-04 max_dz=2.63e-03 max_dsize=3.24e-03 max_dyaw=6.45e-04 max_dscore=3.10e-03
gpu output 2: gpu=5 ref=5 ref_unmatched=0 gpu_extra=0 label_mismatch=0 max_dxy=2.62e-04 max_dz=1.65e-03 max_dsize=3.24e-03 max_dyaw=7.47e-04 max_dscore=3.10e-03
```
Same 5 detections and classes; errors at fp16 level (<4e-4 m position, <3.3e-3 m size, <7.5e-4 rad yaw, <4e-3 score).

### Kernel-launch evidence (AMD_LOG_LEVEL=3, serialized run, one message; `logs/cp_kernels_fp32.txt`)
```
1 autoware::lidar_centerpoint::generateSweepPoints_kernel
1 autoware::lidar_centerpoint::shufflePoints_kernel
1 autoware::lidar_centerpoint::generateVoxels_random_kernel
1 autoware::lidar_centerpoint::generateBaseFeatures_kernel
1 autoware::lidar_centerpoint::generateFeatures_kernel
1 autoware::lidar_centerpoint::scatterFeatures_kernel
1 autoware::lidar_centerpoint::generateBoxes3D_kernel
1 autoware::lidar_centerpoint::circleNMS_Kernel
7 rocprim trampoline_kernel, 5 thrust __parallel_for::kernel, 2 rocprim init_lookback_scan_state_kernel (thrust count_if/copy_if/sort)
+ MIGraphX: mlir_convolution_*, mlir_dot*, mul_add_relu_reduce_max_kernel, reduce_max_kernel, layout/contiguous kernels
```
The same preprocess/scatter/decode kernels also appear in the non-serialized (hanging) run's log (first 74476-point scene: generateSweepPoints grid {291}x256, generateFeatures {10000}x128, scatter {1250,1}x{32,32}, generateBoxes3D {15,15}x{32,32}), so they launch and complete normally; all of them ran on a GPU here for the first time and give reference-exact results.

### FINDING: node hangs on the first message without kernel serialization
Without `AMD_SERIALIZE_KERNEL=2` the node processes the first point cloud and never publishes: the callback blocks forever (process at 0% CPU, two threads in `kfd_wait_on_events`, i.e. a host wait on a GPU signal that never fires). Reproduced 5 of 5 times (default env, `AMD_DIRECT_DISPATCH=0`, `GPU_MAX_HW_QUEUES=1`, `AMD_SERIALIZE_KERNEL=1`, `AMD_SERIALIZE_COPY=3` all hang); `AMD_SERIALIZE_KERNEL=2` and `=3` (wait after every kernel) never hang (3 runs, 6 messages).
- The last API calls logged (AMD_LOG_LEVEL=3/4) are in `PostProcessCUDA::generateDetectedBoxes3D_launch` (`lib/postprocess/postprocess_kernel.cu`): `generateBoxes3D_kernel` on the node's `stream_` (created with `cudaStreamCreate`, a blocking stream), then `thrust::count_if(thrust::device, ...)` launching the rocprim reduce kernels on the legacy null stream. The log may be truncated by pipe buffering, so the exact blocking call after that is not certain.
- Each null-stream launch that must wait on `stream_` work logs `:1:rocvirtual.cpp:875 hsa_amd_signal_async_handler() failed to set the handler!` (2 per message in the hanging runs: before the thrust `uninitialized_fill` kernel and before the rocprim reduce; 0 in the serialized run, where `stream_` is already idle). A lost async handler for the cross-stream dependency marker would explain a wait that never completes.
- Also seen before the callback: cuda_blackboard's compatible callback calls `hipStreamWaitEvent(hipStreamLegacy (0x1), ready_event, 0)` (`$J/env/aw_ws/src/cuda_blackboard/src/cuda_blackboard_subscriber.cpp:121`, the node constructs the subscriber without a user stream, so `user_stream_ = cudaStreamLegacy`). The port already avoids `hipEventRecord` on hipStreamLegacy there (line 138 comment: it crashes), but the wait on 0x1 remains; whether it is involved is not established.
- Assessment: the CUDA code is unchanged upstream behavior (thrust on the legacy default stream after work on a blocking stream is legal CUDA and legal HIP), so this looks like a HIP runtime (ROCclr) cross-stream null-stream synchronization problem triggered by this pattern, not a kernel defect. It blocks real use of the node on this ROCm 10.2 build: needs a standalone reproducer and either a runtime fix or a port-side workaround (for example running the thrust calls on `stream_` with `thrust::cuda::par.on(stream_)`, or synchronizing `stream_` before the null-stream thrust calls). Not attempted here (no fork edits allowed).

### Verdict (centerpoint)
- Numerics and kernels: PASS (fp32, exact reference, 5/5 boxes, max errors 4e-6 m position, 9e-6 m size, 1.3e-5 rad yaw, 5e-6 score), obtained with `AMD_SERIALIZE_KERNEL=2`.
- As shipped (no serialization env): FAIL, the node hangs on the first message (see finding).

## 5. pointpainting (autoware_image_projection_based_fusion, pointpainting_fusion_node)

### Setup
- Model: `$J/env/models/hf/image_projection_based_fusion` (encoder_in_feature_size 12, point_feature_size 7 = x,y,z,time_lag + CAR/BICYCLE/PEDESTRIAN bits, range [-121.6,-76.8,-3,121.6,76.8,5], 760x480 grid). Scratch dir `models/pp`: symlinks to the two onnx files + copies of the yaml files; new `.gfx942.fp32/fp16.mxr` programs landed there.
- Node launch (`scripts/run_pp_node.sh`): `ros2 run autoware_image_projection_based_fusion pointpainting_fusion_node -r ~/input/pointcloud:=/b82/pp_pointcloud -r ~/output/objects:=/b82/pp_objects` with the installed `config/pointpainting.param.yaml`, `models/pp/pointpainting_ml_package.param.yaml`, installed `config/fusion_common.param.yaml`, `config/pointpainting_common.param.yaml`, `models/pp/detection_class_remapper.param.yaml`, then the override.
- Parameters changed (`scripts/pp_override.param.yaml`): onnx/engine paths -> scratch dir (replacing the `$(var model_path)` substitutions); `trt_precision: fp32` (shipped fp16); `densification_params.num_past_frames: 0` (shipped 1); `rois_number: 1` (launch default 6) with `input/rois0: /b82/rois0`, `input/camera_info0: /b82/camera_info0`, `rois_timestamp_offsets: [0.0]`, `point_project_to_unrectified_image: [false]`, `approximate_camera_projection: [true]`; `matching_strategy: {type: naive, threshold: 0.05}` (shipped advanced, which also wants a concatenation_info topic). For the decisive run (`scripts/pp_override_car027.param.yaml`) additionally `model_params.detection_score_thresholds.min_confidence_scores.CAR: [0.27]*4` (shipped 0.35), chosen so that one car is detected only if its points are painted (see below).
- Inputs (`scripts/pub_pp.py`): the same 219659-point PointXYZIRC cloud as centerpoint (frame base_link); a static TF base_link -> camera0_optical (camera at (0.5,0,2.0) looking along +x, standard optical axes); CameraInfo 1920x1080, fx=fy=1000, cx=960, cy=540, zero plumb_bob distortion, P = K; and one DetectedObjectsWithFeature with 2 CAR ROIs, computed by projecting the 3D corners of the two synthetic cars in the camera view (car_a: x 341, y 569, w 407, h 252; car_b: x 1150, y 557, w 300, h 142). ROIs, camera_info and cloud carry the same stamp; published once per second.
- Reference (`scripts/paint_ref.py` + `scripts/ref_cp.py` with `scripts/pp_cfg_car027.json`): numpy replica of the node's preprocess (strict x/y range filter), `fuse_on_single_image` (lidar->camera transform, horizontal FOV test, rectified pinhole projection with P, inclusive ROI test, CAR label -> CAR bit 1), `VoxelGenerator::generateSweepPoints` (x,y,z,0,bit0,bit1,bit2), then the pointpainting voxelization/feature layout (x,y,z,t,c1,c2,c3, xyz minus pillar mean, xy minus pillar center, as in `src/pointpainting_fusion/preprocess_kernel.cu`), CPU ORT on `pts_voxel_encoder_pointpainting.onnx` and `pts_backbone_neck_head_pointpainting.onnx`, and the shared centerpoint postprocess (circle NMS 0.3, IoU-BEV NMS). Painting reference: 218281 points in range, 54026 project into the image, 7607 painted CAR, 0 painted twice, 0 within 1e-3 px of an ROI border (no ambiguous points).

### Result fp32 (reference type: exact CPU reference incl. painting)
`OVR=scripts/pp_override_car027.param.yaml N=3 scripts/exp_pp.sh car027_ser2 AMD_SERIALIZE_KERNEL=2`, then `paint_ref.py data/cloud.npy data/pp_car027_ser2_cam.json data/pp_points.npy` and `ref_cp.py scripts/pp_cfg_car027.json data/pp_points.npy models/pp/pts_voxel_encoder_pointpainting.onnx models/pp/pts_backbone_neck_head_pointpainting.onnx data/pp_car027_ser2_gpu.json data/ref_pp_points.json`:
```
ref: points_in_range=218281 pillars=25619 raw_boxes=4 after_circle=2 final=2
gpu output 0: gpu=2 ref=2 ref_unmatched=0 gpu_extra=0 label_mismatch=0 max_dxy=2.92e-06 max_dz=2.38e-06 max_dsize=2.10e-05 max_dyaw=1.81e-06 max_dscore=3.55e-06
gpu output 1: (same, max_dz=2.86e-06 max_dscore=3.70e-06)
gpu output 2: (same as output 0)
  TRUCK 0.490 at (-8.148,-5.912)   CAR 0.286 at (10.130,3.429)
```
Painting sensitivity: the same reference with all class bits zeroed (unpainted) yields only the TRUCK (car_a scores 0.259 < 0.27), so the GPU's CAR detection at car_a exists only because the node painted car_a's points as the reference did (`gpu=2 ref=1 gpu_extra=1` against the unpainted reference). With shipped thresholds (0.35, `pp_override.param.yaml`, run `ser2`) GPU and reference both give only the TRUCK (max errors 2e-6 m, 2.4e-5 m size, 4e-6 score).

### fp16 (shipped precision) agreement
`OVR=scripts/pp_override_car027_fp16.param.yaml N=2 scripts/exp_pp.sh car027_fp16_ser2 AMD_SERIALIZE_KERNEL=2` vs the fp32 CPU reference:
```
gpu output 0: gpu=2 ref=2 ref_unmatched=0 gpu_extra=0 label_mismatch=0 max_dxy=4.98e-04 max_dz=5.66e-03 max_dsize=1.32e-02 max_dyaw=2.57e-04 max_dscore=1.65e-03
gpu output 1: gpu=2 ref=2 ref_unmatched=0 gpu_extra=0 label_mismatch=0 max_dxy=3.43e-04 max_dz=5.66e-03 max_dsize=1.01e-02 max_dyaw=3.18e-04 max_dscore=1.31e-03
```

### Kernel-launch evidence (AMD_LOG_LEVEL=3, serialized, one message; `logs/pp_kernels_fp32.txt`)
```
1 autoware::image_projection_based_fusion::generateVoxels_random_kernel
1 autoware::image_projection_based_fusion::generateBaseFeatures_kernel
1 autoware::image_projection_based_fusion::generateFeatures_kernel
1 autoware::lidar_centerpoint::scatterFeatures_kernel
1 autoware::lidar_centerpoint::generateBoxes3D_kernel
1 autoware::lidar_centerpoint::circleNMS_Kernel
7 rocprim trampoline_kernel, 5 thrust __parallel_for::kernel, 2 rocprim init_lookback_scan_state_kernel
+ MIGraphX kernels for the encoder and backbone/head
```

### Same hang as centerpoint
pointpainting shares `CenterPointTRT::inference/postProcess` (thrust on the legacy null stream after work on `stream_`). Without `AMD_SERIALIZE_KERNEL=2` it never publishes (2 of 2 runs: default env, after "Camera projector initialization for ROI 0 finished" and "Utilize naive matching strategy", 0 outputs in 100-120 s); with it every message produces output.

### Verdict (pointpainting)
- Numerics, painting and kernels: PASS (fp32 exact reference, 2/2 boxes incl. the painting-dependent CAR, max errors 3e-6 m position, 2.1e-5 m size, 1.8e-6 rad yaw, 3.7e-6 score; fp16 agrees at fp16 level), obtained with `AMD_SERIALIZE_KERNEL=2`.
- As shipped (no serialization env): FAIL, hangs on the first message (same finding as centerpoint).

## Standalone reproduction attempt for the hang
`repro/repro.hip` (built with `hipcc --offload-arch=gfx942 -O2`, ROCm 10.2 SDK; binary deleted afterwards) replays the node's stream pattern without MIGraphX or ROS: cuda_blackboard-style copy on a non-blocking stream + event + `hipStreamWaitEvent(hipStreamLegacy, ...)`, 40 to 1000 kernels on a `hipStreamCreate` stream, a decode kernel on that stream, then `thrust::count_if/copy_if/sort` with `thrust::device` on the null stream, and the consumer event recorded on the null stream for the free stream. Runs `repro 20 20000 1`, `20 20000 0`, `20 400000 1`, `10 200000 1 400`, `10 2000000 1 1000` all complete, with no `failed to set the handler` message at AMD_LOG_LEVEL=1. So the plain stream/thrust pattern is not enough; the node-only ingredients (MIGraphX program execution on `stream_` via hipExtModuleLaunchKernel and its internal synchronization, or the ROS process state) are needed. Root cause remains open; the other MIGraphX + thrust lidar nodes (lidar_transfusion etc.) are worth checking for the same symptom.

## Cleanup
New `.mxr` programs under `models/cp_base` and `models/pp` deleted after the runs, derived arrays deleted, the reproducer binary deleted; `data/cloud.npy` (input) and the json outputs kept. No node process left running.
