# Section c: lidar_transfusion, lidar_apollo_instance_segmentation, lidar_frnet (MI300X gfx942, ROS_DOMAIN_ID 83)

All work under $J/w/s2nodes/c_tf_apollo_frnet. Shared env: scripts/env.sh (sources env.sh + ws_h, ROS_DOMAIN_ID=83, HOME=$AW_HOME, ROS_LOG_DIR in this dir, ulimit -c 0). Scratch model dir: models/<pkg>/ with symlinks to the HF onnx files and copies of the HF yaml files, so every compiled program lands here.

## 10. autoware_lidar_frnet -- BLOCKED (model does not parse on MIGraphX 2.19)

Command (scripts/env.sh sourced):

    AMD_LOG_LEVEL=3 timeout 900 ros2 launch autoware_lidar_frnet lidar_frnet.launch.xml data_path:=$D/models sensor_model:=ot128

(shipped params: config/frnet.param.yaml trt_precision fp16, HF ml_package_frnet_ot128.param.yaml; nothing changed except data_path). Same for sensor_model:=qt128. Log without the AMD_LOG lines: logs/frnet_run.txt.

Exact failure (ot128; qt128 identical):

    [WARN] [.../AMDMIGraphX/src/onnx/onnx_parser.cpp:308] Model has unbound symbolic dimension(s): num_points, num_unique_coors. These default to 1 ...
    migraphx_parse_onnx: Error: .../AMDMIGraphX/src/include/migraphx/op/scatternd_op.hpp:101: compute_shape: ScatterND: incorrect update shape. Update dimensions must match indices and data.
    [I] [TRT] MIGraphX cannot parse .../frnet_ot128.onnx with dynamic dimensions of length 1 (it may have printed the error); trying length 64
    (same ScatterND error) ... trying length 256
    (same ScatterND error)
    [E] [TRT] Fail to parse .../frnet_ot128.onnx: Failed to call function
    terminate called after throwing an instance of 'std::runtime_error'
      what():  Failed to initialize MIGraphX
    process has died [exit code -6]

The throw is autoware_tensorrt_common/src/migraphx_common.cpp:597 (TrtCommon constructor), reached from lidar_frnet.cpp:71 (`network_ptr_ = std::make_unique<TrtCommon>(trt_config)`), which runs before PreprocessCuda/PostprocessCuda are constructed (lidar_frnet.cpp:77-78).

Kernel evidence: with AMD_LOG_LEVEL=3 the only HIP API calls in the whole process are hipSetDeviceFlags, hipGetDevice, hipGetDevicePropertiesR0600 (one each). Zero kernel launches (no ShaderName / hipLaunchKernel / hipModuleLaunchKernel lines). No frnet kernel (preprocess or postprocess) was reached; the frnet HIP kernels remain never-run on a GPU.

Verdict: BLOCKED by MIGraphX 2.19 ONNX parser (ScatterND shape check with the model's symbolic num_points / num_unique_coors dims), not a defect in the port's source.

## 6. autoware_lidar_transfusion -- PASS for detection accuracy (fp32 vs CPU reference); runtime stall found (see 6.4)

Model $J/env/models/hf/lidar_transfusion/transfusion.onnx (symlink in models/lidar_transfusion/, HF transfusion_ml_package.param.yaml and detection_class_remapper.param.yaml copied). Launch file lidar_transfusion.launch.xml with shipped config/transfusion.param.yaml plus these changes (scripts/*.param.yaml):

- trt_precision fp32 (tf_fp32_cap2.param.yaml) or the shipped fp16 (tf_fp16_cap2.param.yaml);
- densification_num_past_frames 1 -> 0 (single sweep, no TF needed; the cloud is in base_link);
- cloud_capacity 2000000 -> 100002 (reason in 6.1);
- ml_package voxels_num [5000, 30000, 60000] -> [5000, 19353, 60000] (tf_ml_opt19353.param.yaml) for the reference runs (reason in 6.4); [5000, 30597, 60000] and the shipped [5000, 30000, 60000] for the compile tests.

Commands (scripts/env.sh sourced; scripts/tf_run.sh wraps them):

    ros2 launch autoware_lidar_transfusion lidar_transfusion.launch.xml log_level:=debug data_path:=$D/models model_param_path:=$D/scripts/tf_fp32_cap2.param.yaml ml_package_param_path:=$D/scripts/tf_ml_opt19353.param.yaml input/pointcloud:=/s83/points output/objects:=/s83/objects
    /usr/bin/python3 scripts/tf_pubcap.py tf_data logs/tf_<tag>.json 0,0,1 - pad2_frame
    /usr/bin/python3 scripts/tf_gen_cloud.py tf_data 100001 2
    $FLEET_VENV/bin/python -I scripts/tf_reference.py <transfusion.onnx> tf_data tf_data/ref_pad2.json 0,1,2 pad2_frame 1
    /usr/bin/python3 scripts/tf_compare.py tf_data/ref_pad2.json tf_data/cars.json logs/tf_<tag>.json

Input (scripts/tf_gen_cloud.py, deterministic): PointCloud2 in the PointXYZIRCAEDT layout the node requires (x,y,z float32 at 0/4/8, intensity uint8 at 12, point_step 32), frame_id base_link, topic /s83/points (plain PointCloud2; the node's cuda_blackboard subscriber uses its compatible callback). Scene: ground plane z ~ 0 with 2 jittered points per 0.24 m pillar, 5 car-sized boxes (4.4-4.8 x 1.8-2.0 x 1.5-1.7 m, yaws 0, 0.3, 1.2, -0.5, 3.0) sampled on their sides and roof, at most 20 points per pillar and no single-point pillar, ego area removed. Three extents give 19352 / 30596 / 44348 real pillars (43644 / 66177 / 93653 points); each cloud padded to 100001 points with points at x = 150 m (outside point_cloud_range).

Reference type: full CPU reference. Upstream voxelization (generateVoxels_random + generateBaseFeatures) in numpy float32, CPU ONNX Runtime 1.32 on the same onnx, upstream postprocess in Python (generateBoxes3D decode, yaw-norm and score thresholds, score sort, circle NMS 0.5 m, perception_utils IouBevNms with rotated-box IoU, DetectionClassRemapper).

### 6.1 Upstream preprocessing behaviour that forced the cloud_capacity change (not a port defect)

With the shipped cloud_capacity 2000000, shufflePoints_kernel (lib/preprocess/preprocess_kernel.cu, unchanged from upstream merge-base 5f8fccaa) fills destination i < N from source indices[(i + offset) % capacity], a permutation of the whole capacity, so a source index >= N reads a zeroed slot. About N^2/capacity real points survive: a 24520-point cloud gave "Too few voxels (300) for actual optimization profile (5000)" (observed 294-311 over 10 frames; 24520^2/2e6 = 300.6), and the unused tail of the 2M buffer puts 20 zero points into the pillar holding the origin. Real sensors (hundreds of thousands of points) are therefore randomly subsampled; synthetic clouds under about 100k points cannot reach the 5000-voxel minimum. With cloud_capacity = N + 1 at most one real point is lost and the origin pillar gets at most one zero point, so the voxel count is deterministic (19353 = 19352 + origin pillar, matching the reference exactly).

### 6.2 Results, fp32 vs CPU reference

| run | clouds sent | node objects | ref objects | missing/extra | label mismatch | max abs diff score | xy (m) | z (m) | dims (m) | yaw (rad) |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32d | 0, 0, 1 | 4, 4, 5 | 4, 4, 5 | 0/0 | 0 | 3.6e-5 | 8.5e-5 | 3.1e-5 | 4.0e-5 | 1.1e-5 |
| fp32e (program from .mxr) | 0, 1 | 4, 5 | 4, 5 | 0/0 | 0 | 6.2e-5 | 2.9e-5 | 1.7e-5 | 4.2e-5 | 1.2e-5 |
| fp32h (opt 30597) | 1, 2, 0 | 5, 5, 4 | 5, 5, 4 | 0/0 | 0 | 4.6e-6 | 1.2e-5 | 3.7e-6 | 1.7e-5 | 1.1e-5 |

All labels match, including one CAR -> TRUCK remap on cloud 2 (area just above 12.1 m^2) that the node and the reference both make. Against the synthetic cars: clouds 1 and 2 detect all 5 cars, centres within 0.25 m. Cloud 0 detects 4 of 5 in both node and reference (the car at (6, -8) is not among the selected proposals). The same input twice (fp32d seq0/seq1) is not bit-identical: max diff 3.6e-5, from the random shuffle offset (std::rand seeded with time) changing which point is dropped and the in-pillar order.

fp16 (shipped precision, fp16a, clouds 0,1,2): cloud 0 gives 5 objects (the fifth car, at (6.00, -8.04), score 0.618, a true positive that fp32 and the reference miss); cloud 2 has one CAR/TRUCK flip at the remap area boundary. Matched objects: score diff up to 3.8e-2, xy up to 7.7e-2 m, dims up to 5.3e-2 m, yaw up to 0.11 rad. Consistent with fp16, no gross error.

### 6.3 MIGraphX programs per voxel count (from node logs, "Compiling the model for new input shapes ...")

- One program is compiled in setup() for the opt shape of voxels_num, then one more for every new voxel count; a repeated count reuses its program (fp32d: cloud 0 twice, the second frame answered in under 0.1 s).
- Setup compile (launch to subscriber up): fp32 opt 30000 66 s (first run) / 37.5 s; fp32 opt 19353 37.5 s; opt 30597 37 s; fp16 opt 19353 61 s. Loading the cached .mxr: 2.0-2.5 s.
- Runtime compiles inside the callback (frame wait time): fp32 30597 voxels 27.8 s and 30.2 s; fp32 44349 29.1 s; fp32 19353 22.3 s; fp16 30597 25.0 s; fp16 44349 25.1 s. In each process: 1 setup program + 1 per new count (fp32h compiled 3 programs: 30597 at setup, then 44349 and 19353).
- With the shipped capacity the voxel count changes every frame (random subsampling, 6.1), so a running node compiles on almost every frame, each taking about 25-30 s: a real-time node cannot keep up. This is what the README's ROCm note says.

### 6.4 Defect: the node stalls forever inside a HIP call (6 occurrences: 4 runtime compiles with the shipped profile, 2 of 2 runs with AMD_LOG_LEVEL=3)

Symptom: the node stops inside the callback and never publishes again. Every node thread is idle (main thread in futex_wait_queue, the HIP event thread in kfd_wait_on_events, no CPU used) for more than 10 minutes, and SIGINT does not stop it (launch escalates to SIGKILL).

- Runtime compile with the shipped opt 30000 profile: 4 of 4 runs stalled (fp32b: 19372 voxels, program from .mxr; fp32c: 19371, from .mxr, AMD log; fp32g1: 19353, fresh setup; fp32i: 30597, fresh setup, params copied to a new file). Each logged the same 4 "Skipped N configs for gpu::mlir_op" tuning lines as a good compile, then nothing. The same compiles with opt 19353 or 30597 succeeded 4 of 4 (22-30 s), and migraphx-driver compiles 19372 voxels standalone in 28 s. The opt 30000 dependence is an observation, not explained.
- fp16amd and fp16amd2 (AMD_LOG_LEVEL=3, cached program, no compile; 2 of 2 stalled; the same frame without the AMD log completes): preprocess, the whole MIGraphX graph and generateBoxes3D ran, then thrust::count_if's rocprim reduce, a hipMemcpyWithStream, then `hipFree(0x7f52ddba5000)` (thrust temporary storage) entered "Host active wait for Signal" and never returned (logs/tf_fp16amd.hang_tail.txt; full 2100-line HIP trace logs/tf_fp16amd.ring.txt). fp32c's trace also ends on a HIP entry line with no "Returned" (logs/tf_fp32c.ring_tail40.txt).

Candidate cause (unverified): the node uses the deprecated CudaBlackboardSubscriber constructor (src/lidar_transfusion_node.cpp:105-108, no stream argument), so user_stream_ = cudaStreamLegacy, which cuda_runtime_compat.hpp:22 maps to hipStreamLegacy ((hipStream_t)1). compatibleCallback then calls `cudaStreamWaitEvent(user_stream_, ...)` = `hipStreamWaitEvent(0x1, ...)`, which the trace shows (once per frame), before the callback (env/aw_ws/src/cuda_blackboard/src/cuda_blackboard_subscriber.cpp:122 in compatibleCallback; instanceIdCallback does the same at line 90). The underlay already avoids hipStreamLegacy for the event it records in addConsumerDependencyToFreeStream (same file, lines 137-140, comment: "waiting on an event recorded on hipStreamLegacy crashes in hipStreamWaitEvent") but not for the waiting stream here. Any later device-wide sync (hipFree, and MIGraphX's compile-time allocations) then waits forever. Untested fix: map user_stream_ == cudaStreamLegacy to nullptr on HIP in both callbacks, or give the transfusion node its own stream. This sits in the cuda_blackboard underlay, not in the transfusion package. The apollo node does not use cuda_blackboard and never stalled.

### 6.5 Kernel-launch evidence (AMD_LOG_LEVEL=3, ShaderName counts, logs/tf_fp16amd.ring.txt.kernels)

One frame (cached fp16 program, 19353 voxels):

    1 autoware::lidar_transfusion::generateSweepPoints_kernel
    1 autoware::lidar_transfusion::shufflePoints_kernel
    1 autoware::lidar_transfusion::generateVoxels_random_kernel
    1 autoware::lidar_transfusion::generateBaseFeatures_kernel
    ~70 MIGraphX graph kernels (mlir_convolution_*, mlir_dot*, topk_kernel, gather_kernel, scatter_elements_kernel, pooling_kernel, ...)
    1 thrust ... __uninitialized_fill (device_vector<Box3D>)
    1 autoware::lidar_transfusion::generateBoxes3D_kernel
    1 rocprim ... reduce (thrust::count_if)
    69 __amd_rocclr_copyBuffer, 12 __amd_rocclr_fillBufferUnAligned

All four preprocess kernels and generateBoxes3D_kernel ran on gfx942. circleNMS_Kernel, copy_if and sort were not reached in that traced run (the hipFree stall in 6.4 came first). They must have run in the untraced runs, whose published boxes went through circle NMS and match the reference. A second traced run (fp16amd2) gave the same kernel list and stopped at the same hipFree.

Verdict: PASS for numerics (fp32 boxes match the CPU reference to 1e-4 on 3 clouds; fp16 agrees within fp16 tolerance). FAIL for robustness: intermittent permanent stalls in HIP calls (6.4), always with the shipped voxels_num profile on runtime compiles.

## 9. autoware_lidar_apollo_instance_segmentation (vlp-16) -- PASS

Model: $J/env/models/hf/lidar_apollo_instance_segmentation/vlp-16.onnx (symlinked into models/lidar_apollo_instance_segmentation/). Shipped config/vlp-16.param.yaml (range 70, 672x672, use_intensity_feature true, use_constant_feature false, z_offset -2.0, score_threshold 0.1). Nothing changed except data_path, precision (launch arg; shipped default is fp32), and topic remaps.

Commands (scripts/ap_run.sh wraps them; env from scripts/env.sh):

    ros2 launch autoware_lidar_apollo_instance_segmentation lidar_apollo_instance_segmentation.launch.xml model:=model_16 data_path:=$D/models precision:=fp32 input/pointcloud:=/s83/ap_points output/objects:=/s83/ap_objects
    /usr/bin/python3 scripts/ap_pubcap.py tf_data logs/ap_<tag>.npz 0,1,0
    $FLEET_VENV/bin/python -I scripts/ap_reference.py <vlp-16.onnx> tf_data tf_data/ap_ref.npz 0,1
    $FLEET_VENV/bin/python -I scripts/ap_compare.py tf_data/ap_ref.npz logs/ap_<tag>.npz 0,1,0

Input: the synthetic clouds of the transfusion item (scripts/tf_gen_cloud.py; frame 0 = 24520 points, frame 1 = 35771 points; 5 car-sized boxes 4.4-4.8 m x 1.8-2.0 m x 1.5-1.7 m on a ground plane, frame_id base_link = target_frame, so no TF lookup).

Reference type: full CPU reference. Upstream FeatureGenerator (FeatureMapWithIntensity, 6 channels, log table, sequential float32 accumulation) replicated in numpy, CPU ONNX Runtime 1.32 on the same vlp-16.onnx, upstream Cluster2D (center traversal, 4-neighbour union of centers, filter/classify, getObjects with height_thresh 0.5 and min 3 points, obstacleToObject including the zero-initialised pcl::PointXYZ min/max quirk) replicated in Python.

Results (fp32, 3 frames 0,1,0): node 5 clusters per frame, reference 5; all labels identical (CAR); cluster point sets identical (same point count per cluster, max |point diff| 0); pose x/y/z diff 0; existence_probability max |diff| 3.2e-8; heading max |diff| 1.0e-7. Repeat run with the cached program (2 frames): identical result. All 5 synthetic cars found in each frame.

fp16 (precision:=fp16, new program compiled in the scratch dir): same 5 clusters, same labels, identical cluster point sets and positions; existence_probability max |diff| vs fp32 CPU reference 1.5e-4; heading max |diff| 5.5e-4.

Program compile: fp32 setup compile about 25 s (subscriber appeared 26 s after launch), fp16 about 20 s; static input shape, so one program, loaded from the .mxr on the next start ("Loading engine", "Program was compiled for: migraphx 2.19.0.f0239c9").

Kernel evidence (AMD_LOG_LEVEL=3, ShaderName counts). This node has no HIP kernels of its own (pre/post-processing are CPU code); only the MIGraphX program runs on the GPU. Cached-program run, 2 frames (logs/ap_fp32amd_cached.node.txt):

    40 mlir_convolution_broadcast_add_relu
    25 __amd_rocclr_copyBuffer
    10 mlir_convolution_reshape_transpose_reshape
     8 noop_add_relu_concat_noop_kernel
     2 layout_kernel
     2 add_kernel

(first run including compile-time tuning: logs/ap_fp32amd.kernels.txt, 46226 launches, mostly MIGraphX tuning benchmarks.)

Verdict: PASS (fp32 exact cluster match vs CPU reference; fp16 agrees).

## Housekeeping

Compiled programs created in models/ (transfusion fp32/fp16 .mxr, 107-212 MB; vlp-16 fp32/fp16) were deleted after the runs; the HF model directories under $J/env were not written. ROS logs were removed. No node process from this section is left running (checked with ps for lidar_transfusion, lidar_apollo_instance_segmentation, lidar_frnet). Scripts: scripts/ (tf_gen_cloud.py, tf_pubcap.py, tf_reference.py, tf_compare.py, tf_run.sh, tf_run_ring.sh, ring.py, logfilter.awk, ap_pubcap.py, ap_reference.py, ap_compare.py, ap_run.sh, cleanup.sh, env.sh and the param files). Outputs: logs/ (per-run node logs, capture json/npz, kernel counts, hang traces), tf_data/ (synthetic clouds, CPU reference outputs).
