# Stage-2 nodes: calibration_status_classifier, simpl_prediction, diffusion_planner, camera_streampetr, shape_estimation

Fork head 49f57b12f535f1a3597c9380d529c21407ca487e, ws_h (Release, -DAUTOWARE_HIP=ON), MI300X gfx942 (HIP_VISIBLE_DEVICES=3), ROS_DOMAIN_ID=84. Directory: $J/w/s2nodes/d_calib_simpl_misc (scripts under calib/, simpl/, sp/, dp/).

## 7. autoware_calibration_status_classifier -- PASS

Executable: `ros2 run autoware_calibration_status_classifier calibration_status_classifier_node --ros-args --params-file calib/params_<prec>.yaml` (driver: `calib/run.sh <fp32|fp16> <calibrated|miscalibrated> [amdlog]`).

Parameters: the package's config/calibration_status_classifier.param.yaml merged with the HF ml_package param (max_depth 128, dilation_size 1, height [1080,1860,2160], width [1920,2880,3840]). Changed: `onnx_path` -> scratch symlink `models/calib/calibration_status_classifier.onnx` (so new .mxr land in scratch); `trt_precision` fp32 (and fp16 = shipped default for a second run); `prerequisite.*.enabled` false (velocity/objects filters not under test; with them on the node only reports "check skipped"); `ego_box` all zeros (disables the ego mask, so the node's preprocessing matches the package test path, which passes no mask); node run with use_sim_time false (default).

Input (calib/pub_capture.py, rclpy): the package's own test sample `test/data/sample_102` -- raw distorted 2880x1860 image (RGB data swapped to bgr8, as the test does), 289523-point PointXYZIRC cloud in `base_link`, CameraInfo (rational_polynomial, 8 D coeffs, K, P from the sample) on `/sensing/camera/camera8/camera_info`, static TF optical_camera_link -> base_link from `lidar_to_camera_tf_<which>` (R orthonormal to 1e-15). Run twice per precision: calibrated and miscalibrated sample parameters. Cloud and image share a stamp, republished 1 Hz (SensorDataQoS); result captured from /diagnostics (3 identical results per run).

Reference: (a) `calib/np_preproc_ref.py` = numpy replica of undistort_image_kernel + project_points_kernel + dilate_kernel (lib/preprocess/preprocess_cuda.cu) on the same sample, then CPU ONNX Runtime 1.32 fp32 on that tensor (strong reference: same input pipeline, CPU model). (b) `calib/cpu_ref.py` = CPU ORT on the package's recorded `input_data_<which>.dat.gz` (secondary; see note).

Results (output[0] = miscalibration confidence, output[1] = calibration confidence; logits):

| run | node GPU calib / miscal | CPU ORT on numpy-replica input | max abs diff | points projected node / numpy | verdict |
|---|---|---|---|---|---|
| fp32 calibrated | 5.515583 / -5.524428 | 5.508576 / -5.517432 | 0.0070 | 86665 / 86665 | "Calibration is valid", match |
| fp32 miscalibrated | -5.167243 / 5.186143 | -5.191818 / 5.210764 | 0.0246 | 86589 / 86589 | "Calibration is invalid.", match |
| fp16 calibrated | 5.511719 / -5.519531 | 5.508576 / -5.517432 | 0.0031 | 86665 | valid, match |
| fp16 miscalibrated | -5.160156 / 5.183594 | -5.191818 / 5.210764 | 0.0317 | 86589 | invalid, match |

Same decision in all 4 runs, logits within 0.6 % relative of the CPU reference; fp16 vs fp32 GPU agree within 0.008. Projected-point counts equal the numpy count exactly (the node counts every point that lands in the image with z in [0,128)). Repeated runs give bit-identical GPU outputs.

Note on (b): the numpy replica reproduces the recorded RGB channels exactly (0 differing pixels in R, G, B) but differs from the recorded depth/intensity channels in about 340k / 275k pixels; the package's test_preprocessing compares those channels only through a 3x3 average with tolerance 0.1 and a 2 % pixel budget, so the recorded tensor is a looser upstream reference, not bit-exact to the kernel definition. CPU ORT on the recorded tensors gives 5.152686 / -5.158474 (calibrated) and -4.904051 / 4.920678 (miscalibrated): same decisions. Not a port defect (the numpy replica follows the kernel source, and the node matches it).

Kernel-launch evidence (AMD_LOG_LEVEL=3, grepped summary in calib/node_fp32_calibrated.amdlog.summary and node_fp16_miscalibrated.amdlog.summary; 3 inferences each): the package's own HIP kernels `autoware::calibration_status_classifier::undistort_image_kernel`, `project_points_kernel`, `dilate_kernel` (3 launches each), plus `hip_fill_kernel` (cuda_utils clear) and the MIGraphX program: `mlir_convolution_broadcast_add_relu` (27 fp32 / 24 fp16), `mlir_convolution_broadcast_add_add_relu` (21), `mlir_convolution` (12), `pooling_kernel`, `layout_kernel`, `add_add_relu_mul_reduce_sum_kernel`, `mlir_reshape_dot_add` (fp32) / `mlir_reshape_dot_add_convert` + `mlir_convert_convolution_broadcast_add_relu` (fp16), and rocclr copy/fill blits.

New scratch programs: models/calib/calibration_status_classifier.gfx942.fp32.mxr (45 MB) and .fp16.mxr (23 MB), compiled for the node profile (the .fp16.mxr under $J/env was compiled for the gtest profile 1859..1861 and was not reused).

## 8. autoware_simpl_prediction -- PASS

Executable: `ros2 run autoware_simpl_prediction autoware_simpl_prediction_exe --ros-args --params-file simpl/params_<prec>.yaml` (driver `simpl/run.sh <fp32|fp16>`; `simpl/run_dump.sh` = same plus an LD_PRELOAD shim, see below).

Parameters: the package's config/simpl.param.yaml with `detector.onnx_path` / `engine_path` -> scratch `models/simpl/simpl.onnx` (symlink) / `simpl.engine`, `build_only: false`; `detector.precision` fp32 (the shipped default) and fp16. Everything else unchanged (labels, 50 agents, 8 past, 300 polylines x 10 points, 6 modes x 80 steps, score threshold 0.15).

Input: map = autoware_test_utils `test_map/lanelet2_map.osm` converted with `autoware::test_utils::make_map_bin_msg` (what the planning tests use), published as LaneletMapBin (transient_local) on `/simpl/input/vector_map`; ego Odometry (static, x 3765 y 73746, yaw 27.7 deg) at 10 Hz on `/localization/kinematic_state`; 12 TrackedObjects frames (dt 0.1 s) with 5 agents moving at constant velocity on/near lanes 124/125/112 (CAR x2, PEDESTRIAN, TRUCK, BICYCLE), published one at a time on `/simpl/input/objects`, waiting for each PredictedObjects on `/simpl/output/objects`. Scripts: `simpl/gen_inputs.py` (serialized messages), `simpl/pub_capture.py` (waits until the node answers its parameter service, i.e. engine setup done, so no frame is lost), `simpl/poses.py`.

Reference: CPU ONNX Runtime fp32 on the node's own input tensors, then the PostProcessor logic in numpy (`simpl/cpu_compare.py`, `simpl/matched_compare.py`). The node's actual `actor` / `lane` / `rpe` tensors were captured with an LD_PRELOAD shim on hipMemcpyAsync (`simpl/shim/dumpshim.c`; no fork or workspace change). An offline replica of the preprocessing (`simpl/harness/simpl_harness.cpp`, linking the installed libautoware_simpl_prediction) gave identical actor tensors but a different lane/rpe tensor than the node (3024 lane values differ); see note.

Results (12 frames x 5 agents = 60 predicted objects):

| run | paths node / CPU | path-count mismatch | max |confidence diff| | max waypoint diff (m) | mode order |
|---|---|---|---|---|---|
| fp32 node vs CPU ORT on node inputs | 161 / 161 | 0 | 6.3e-6 | 1.2e-4 | identical |
| fp16 node vs CPU ORT (fp32) on node inputs | 160 / 161 | 1 (CPU score 0.1514 vs threshold 0.15) | 5.1e-3 | 0.27 (mode-matched; median 0.021, p99 0.16) | 2 swaps of near-tied modes |

Extra isolation: the node's own inference path (TrtSimpl -> MIGraphX backend), driven offline by `simpl/harness/simpl_infer.cpp` on the replica tensors, matches CPU ORT to 7.9e-6 in scores and 1.4e-4 m in raw trajectories over all 50x6x80 outputs, argmax mode 60/60, bit-identical over 3 runs.

Note (not a port defect, upstream CPU behavior): the lane/rpe tensors the node builds from the same LaneletMapBin differ from the offline replica, and two node runs earlier gave outputs differing by up to 0.036 in confidence (input-driven: the GPU path was bit-identical whenever inputs were identical). LaneletConverter::convert (src/conversion/lanelet.cpp) and break_polylines (src/processing/preprocessor.cpp) are order-dependent: break_polylines flattens all polylines and re-splits them where consecutive points are > 5 m apart, so the result depends on the lanelet-layer iteration order, which apparently varies between processes. Hypothesis only; not chased further. That is why the comparison uses the node's captured inputs.

Kernel-launch evidence (AMD_LOG_LEVEL=3, `simpl/node_fp32.kernels.summary`, 12 inferences, 2324 launches, 40 distinct): MIGraphX program kernels `mlir_squeeze_convolution` (288), `mlir_dot` (288), fused layernorm/relu kernels `mul_reduce_sum_..._rsqrt_..._relu_kernel` (276 and others), `mlir_reshape_transpose_slice_transpose_squeeze_dot_reshape_reduce_max_reshape_sub_exp_reshape_reduce_sum_reshape_div_dot` (fused attention, 48), `mlir_squeeze_dot_add_relu`, `concat_kernel`, `resize`, `reduce_max_kernel`, plus `hip_fill_kernel` (cuda_utils clear) and rocclr blits. All launches went to the one stream TrtSimpl creates (HIP API trace: hipMemcpyAsync H2D -> hipStreamSynchronize -> 175 hipExtModuleLaunchKernel -> hipStreamSynchronize -> hipMemcpy D2H per frame). The package has no custom HIP kernels; pre and post-processing are CPU.

## 11a. autoware_camera_streampetr -- BLOCKED at this head (exact failure recorded)

Command: `sp/run_sp.sh` = `ros2 run autoware_camera_streampetr autoware_camera_streampetr_node --ros-args --params-file sp/sp_params.yaml --params-file <ws_h share>/config/camera_streampetr.param.yaml -p build_only:=true`. sp/sp_params.yaml is a copy of $J/w/sp_params.yaml with the three onnx paths pointed at scratch symlinks `models/sp/*.onnx`; fp16 (as shipped). rc=250 after 199 s.

All three MIGraphX programs compiled (backbone, position embedding, pts_head: "Engine build completed" / "Engine setup completed"); the backbone and position-embedding bindings were set up. Then for pts_head:
```
[WARN] [camera_streampetr]: Warning: Could not get data type for tensor: post_memory_timestamp
terminate called after throwing an instance of 'std::runtime_error'
  what():  Failed to setup pts_head TRT bindings.
```
Root cause: output `post_memory_timestamp` of simplify_pts_head_memory.onnx is ONNX elem_type 11 (DOUBLE, shape [1,1280,1], produced by `/Concat_69` of a GatherElements and a Cast). The MIGraphX backend's `toDataType` ($J/env/aw_ws/src/autoware_cuda/autoware_tensorrt_common/src/migraphx_common.cpp:112-136) maps ONNX types 1,2,3,6,7,9,10,16,17 only, so `getTensorDataType()` (same file, line 1220) returns nullopt for the double output, and SubNetwork::set_bindings (perception/autoware_camera_streampetr/include/autoware/camera_streampetr/network/network.hpp:91-96) returns false. nvinfer1::DataType has no FP64 member, so the CUDA path must expose this tensor as some other type (not verified on CUDA here). This is a gap in the underlay MIGraphX backend (autoware_cuda), not in the fork tree; mapping DOUBLE needs either a float cast of that output or an FP64 binding in Tensor.

## 11b. autoware_diffusion_planner -- BLOCKED at this head (exact failure recorded)

Command: `dp/run_dp.sh` = `ros2 run autoware_diffusion_planner autoware_diffusion_planner_node --ros-args --params-file dp/dp_params.yaml --params-file <autoware_vehicle_info_utils>/config/vehicle_info.param.yaml -p build_only:=true`. dp/dp_params.yaml is the package's config/diffusion_planner.param.yaml with `$(var data_path)` -> scratch `models/dp_data` (symlinks to the HF v5.0 files) and `plugins_path` -> a nonexistent file. autoware_tensorrt_plugins is not built for HIP: the shipped launch file fails before starting the node with `package 'autoware_tensorrt_plugins' not found` (its `$(find-pkg-share ...)` substitution); the backend logs `Could not load plugin library ...` and continues. model.type multi_step, fp32 (shipped). rc=250 after 26 s:
```
[E] [TRT] MIGraphX has no TensorRT builder configuration; getBuilderConfig() returns null
[I] [TRT] Model declares all 15 offered IO tensors
... optimization profiles for the encoder inputs (ego_agent_past [1,31,4] ... turn_indicators [1,31]) ...
[I] [TRT] Applying optimizations and compiling the MIGraphX program. Please wait for a few minutes...
LLVM ERROR: Failed to infer result type(s):
"rock.transform"(...) {} : (tensor<64x40960xf32>) -> ( ??? )
[ros2run]: Aborted
```
So at this head the encoder (diffusion_planner_encoder.onnx) parses, and the process aborts inside MIGraphX's rocMLIR compile (rock.transform result-type inference). The earlier record called this a parse failure. Decoder and turn-indicator were not reached.

## 12. autoware_shape_estimation -- NOT RUN

Model pointnet.onnx is unavailable: the artifact URL returns 403 and it is not on the AutowareFoundation Hugging Face repositories. Not run, and no other source was searched (as instructed).

## Cleanup

Deleted after the runs: every .mxr created under models/ (calib fp32/fp16, simpl fp32/fp16, streampetr x3), the dumped node input tensors and replica tensors, and the harness CMake build tree. Kept: scripts, harness sources and binaries, param copies, result JSONs, kernel summaries. No node processes left running.
