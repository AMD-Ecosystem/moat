# Stage-2 nodes (val4): calibration_status_classifier, simpl_prediction, lidar_apollo_instance_segmentation, lidar_frnet, diffusion_planner

Fork head 6dadb250baf6bb21c5ecbf8dd247fc4cf3c03cc9 (ws_h, Release, -DAUTOWARE_HIP=ON), underlay autoware_cuda 18726d6, MIGraphX 2.19.0, MI300X gfx942, HIP_VISIBLE_DEVICES=3, ROS_DOMAIN_ID=84. Directory: $J/w/s2nodes/d_misc (calib/, simpl/, ap/, frnet/, dp/). Scripts are copies of the 49f57b12 ones ($M/d_calib_simpl_misc and $M/c_tf_apollo_frnet/scripts, apollo part) with paths rewritten (old job dir -> $J, /tmp/awv3... -> $A, src_h -> src_head, topic namespace /s83 -> /s84). Scratch model dir $J/w/s2nodes/d_misc/models/<pkg>/ with symlinks to the HF onnx files (and copies of the frnet ml_package yaml files); it held no .mxr before the runs, so every program was compiled fresh there. Every GPU process ran under `ulimit -c 0` and `timeout`.

## 1. autoware_calibration_status_classifier -- PASS

Command (driver `calib/run.sh <fp32|fp16> <calibrated|miscalibrated> [amdlog]`, chained by `calib/chain.sh`): `ros2 run autoware_calibration_status_classifier calibration_status_classifier_node --ros-args --params-file calib/params_<prec>.yaml`, input from `calib/pub_capture.py $J/w/src_head/sensing/autoware_calibration_status_classifier/test/data/sample_102 <which> result_<tag>.json 1150`.

Parameters: as 49f57b12 (package config merged with the HF ml_package param; head config is unchanged): onnx_path -> scratch symlink, trt_precision fp32 / fp16, prerequisite checks disabled, ego_box zeros. Input: package test sample_102 (2880x1860 image, 289523-point cloud, CameraInfo, static TF calibrated / miscalibrated), result read from /diagnostics (3 identical results per run).

Reference: `calib/np_preproc_ref.py` (numpy replica of undistort_image_kernel, project_points_kernel, dilate_kernel, then CPU ORT 1.32 fp32), run as `$FLEET_VENV/bin/python -I calib/np_preproc_ref.py models/calib/calibration_status_classifier.onnx <sample_102> calib/np_ref.json`.

| run | node GPU calib / miscal | CPU ORT on numpy-replica input | max abs diff | points projected node / numpy | decision |
|---|---|---|---|---|---|
| fp32 calibrated | 5.515583 / -5.524428 | 5.508576 / -5.517432 | 0.0070 | 86665 / 86665 | valid, match |
| fp32 miscalibrated | -5.167243 / 5.186143 | -5.191818 / 5.210764 | 0.0246 | 86589 / 86589 | invalid, match |
| fp16 calibrated | 5.511719 / -5.519531 | 5.508576 / -5.517432 | 0.0031 | 86665 | valid, match |
| fp16 miscalibrated | -5.160156 / 5.183594 | -5.191818 / 5.210764 | 0.0317 | 86589 | invalid, match |

All four GPU outputs are bit-identical to the 49f57b12 table; the numpy replica again matches the recorded RGB channels exactly and differs from the recorded depth/intensity channels (340012 / 274445 pixels calibrated), as 49f57b12 recorded. Agrees with the 49f57b12 row.

Compile: fp32 program built fresh in 46 s total run time (launch to 3 results), fp16 fresh in 27 s; the miscalibrated runs loaded the new .mxr ("Loading engine").

Handler errors (`failed to set the handler`): 0 in each of the 4 node logs.

Kernels (AMD_LOG_LEVEL=3, `calib/node_fp32_calibrated.amdlog.summary`, cached fp32 program, 3 inferences): `undistort_image_kernel`, `project_points_kernel`, `dilate_kernel` (3 each), `hip_fill_kernel` 3, `mlir_convolution_broadcast_add_relu` 27, `mlir_convolution_broadcast_add_add_relu` 21, `mlir_convolution` 12, `pooling_kernel` 3, `layout_kernel` 3, `mlir_reshape_dot_add` 3, `add_add_relu_mul_reduce_sum_kernel` 3, rocclr copyBuffer 37 / fillBufferUnAligned 33. Same set and counts as 49f57b12.

## 2. autoware_simpl_prediction -- PASS (fp32 and fp16)

Command: `simpl/run_dump.sh <fp32|fp16>` = `LD_PRELOAD=simpl/shim/libdumpshim.so DUMP_DIR=simpl/dump_<prec> ros2 run autoware_simpl_prediction autoware_simpl_prediction_exe --ros-args --params-file simpl/params_<prec>.yaml` plus `simpl/pub_capture.py`. Shim: `gcc -O2 -shared -fPIC -o simpl/shim/libdumpshim.so simpl/shim/dumpshim.c -ldl` (dumps the H2D hipMemcpyAsync sources of the actor/lane/rpe sizes). The 49f57b12 harness (`simpl/harness`) was rebuilt in simpl/harness/build to make the map and the agent id lists; this environment needs `-DCMAKE_PROJECT_INCLUDE=simpl/harness/mpi_fix.cmake` (`enable_language(C)` + `find_package(MPI COMPONENTS C)`, the VTK::mpi target), and the simpl_infer link hung in collect2 for 12 min and was killed (not needed; simpl_harness linked).

Input: `simpl_harness make_map <autoware_test_utils>/share/autoware_test_utils/test_map/lanelet2_map.osm simpl/map_bin.ser`, `simpl/gen_inputs.py simpl/in` (12 frames, 5 agents), `simpl/poses.py simpl 12`. Parameters: package simpl.param.yaml with onnx/engine paths -> scratch, precision fp32 / fp16.

Reference: CPU ORT 1.32 fp32 on the node's own dumped input tensors + numpy PostProcessor (`$FLEET_VENV/bin/python -I simpl/cpu_compare.py simpl models/simpl/simpl.onnx simpl/node_out_<prec>.json 12 dump[_fp16]`; fp16 also `simpl/matched_compare.py`). Agent id order from the harness tensors; the dumped actor tensors equal the harness actor tensors (0 differing values in all 12 frames), so the order is the node's.

| run | paths node / CPU | path-count mismatch | max conf diff | max waypoint diff (m) | mode order |
|---|---|---|---|---|---|
| fp32 | 161 / 161 | 0 | 6.3e-6 | 1.2e-4 | identical |
| fp16 (vs CPU fp32) | 161 / 161 | 2 agents (CPU scores 0.1498 and 0.1514 against threshold 0.15) | 6.4e-3 | 0.141 (mode-matched; median 0.022, p99 0.123) | 0 swaps |

fp32 numbers equal the 49f57b12 row (161/161, 6.3e-6, 1.2e-4). fp16 is within fp16 tolerance; the two count differences sit on the 0.15 score threshold (49f57b12: 1 such case, 0.27 m max, 2 near-tie swaps). The fp32 and fp16 runs received identical input tensors (0 differing values); the node's lane/rpe tensors differ from the offline replica's (3037 lane values), the order dependence 49f57b12 noted (3024 then).

Compile: fresh fp32 program, node ready 90 s after start; fp16 similar (run 104 s total). Handler errors: 0 (fp32), 0 (fp16), 0 (amdlog run).

Kernels (AMD_LOG_LEVEL=3, `simpl/node_fp32_amdlog.amdlog.summary`, cached program, 12 inferences): 2324 launches, 40 distinct, as 49f57b12: `mlir_squeeze_convolution` 288, `mlir_dot` 288, fused layernorm/relu `mul_reduce_sum_..._rsqrt_..._relu_kernel` 276 (and variants), fused attention `mlir_reshape_transpose_slice_transpose_squeeze_dot_reshape_reduce_max_..._dot` 48, `mlir_squeeze_dot_add_relu` 48, `concat_kernel` 72, `resize` 36, `reduce_max_kernel` 24, `hip_fill_kernel` 48, rocclr blits.

## 3. autoware_lidar_apollo_instance_segmentation (vlp-16) -- PASS (fp32 and fp16)

Command (`ap/ap_run.sh <tag> <prec> <frames> [amdlog]`, env `ap/env.sh`): `ros2 launch autoware_lidar_apollo_instance_segmentation lidar_apollo_instance_segmentation.launch.xml model:=model_16 data_path:=$J/w/s2nodes/d_misc/ap/models precision:=<prec> input/pointcloud:=/s84/ap_points output/objects:=/s84/ap_objects` plus `/usr/bin/python3 ap/ap_pubcap.py ap/tf_data logs/ap_<tag>.npz 0,1,0`. Shipped vlp-16.param.yaml, nothing changed but data_path, precision and remaps.

Input: `ap/tf_gen_cloud.py ap/tf_data` (deterministic synthetic clouds, frame 0 = 24520 points, frame 1 = 35771, same counts as 49f57b12; 5 car boxes on a ground plane, base_link).

Reference: `$FLEET_VENV/bin/python -I ap/ap_reference.py <vlp-16.onnx> ap/tf_data ap/tf_data/ap_ref.npz 0,1` (numpy FeatureGenerator + CPU ORT 1.32 + Python Cluster2D), compared with `ap/ap_compare.py`.

| run | clusters node / ref (3 frames) | labels | point sets | xyz diff | score max diff | heading max diff |
|---|---|---|---|---|---|---|
| fp32 | 5/5, 5/5, 5/5 | identical (CAR) | identical (max pt diff 0) | 0 | 3.1e-8 | 1.0e-7 |
| fp16 | 5/5, 5/5, 5/5 | identical | identical | 0 | 1.5e-4 | 5.5e-4 |

Agrees with the 49f57b12 row (fp32 3.2e-8 / 1.0e-7; fp16 1.5e-4 / 5.5e-4). Compile: fp32 fresh, subscriber up 30.5 s after launch; fp16 fresh 26 s. Handler errors: 0 (fp32, fp16, amdlog run).

Kernels (AMD_LOG_LEVEL=3, `ap/logs/ap_fp32amd.node.txt`, cached program, 2 frames): `mlir_convolution_broadcast_add_relu` 40, `__amd_rocclr_copyBuffer` 25, `mlir_convolution_reshape_transpose_reshape` 10, `noop_add_relu_concat_noop_kernel` 8, `layout_kernel` 2, `add_kernel` 2. Identical to 49f57b12. The package has no HIP kernels of its own.

## 4. autoware_lidar_frnet (ot128, qt128) -- BLOCKED (model does not parse on MIGraphX 2.19), same as 49f57b12

Command (`frnet/run_frnet.sh <ot128|qt128> [amdlog]`): `ros2 launch autoware_lidar_frnet lidar_frnet.launch.xml data_path:=$J/w/s2nodes/d_misc/models sensor_model:=<model> input/pointcloud:=/s84/frnet_in` (shipped frnet.param.yaml, trt_precision fp16). Logs: frnet/frnet_ot128.log, frnet_qt128.log, frnet_ot128_amdlog.log.

Exact failure (ot128; qt128 identical apart from the file name):

    [WARN] [$A//env/srcs/mgx/AMDMIGraphX/src/onnx/onnx_parser.cpp:308] Model has unbound symbolic dimension(s): num_points, num_unique_coors. These default to 1 and may cause unexpected behavior. ...
    migraphx_parse_onnx: Error: $A//env/srcs/mgx/AMDMIGraphX/src/include/migraphx/op/scatternd_op.hpp:101: compute_shape: ScatterND: incorrect update shape. Update dimensions must match indices and data.
    [I] [TRT] MIGraphX cannot parse .../frnet_ot128.onnx with dynamic dimensions of length 1 (it may have printed the error); trying length 64
    (same ScatterND error) ... trying length 256
    (same ScatterND error)
    [E] [TRT] Fail to parse .../frnet_ot128.onnx: Failed to call function
    terminate called after throwing an instance of 'std::runtime_error'
      what():  Failed to initialize MIGraphX
    [ERROR] [autoware_lidar_frnet_node-1]: process has died [pid ..., exit code -6, ...]

Node exit code -6 (SIGABRT) for both models, within 1 s; `ros2 launch` itself returned 0. The throw is now $J/env/aw_ws/src/autoware_cuda/autoware_tensorrt_common/src/migraphx_common.cpp:618 (was :597 at the older underlay), reached from perception/autoware_lidar_frnet/lib/lidar_frnet.cpp:71 (`std::make_unique<TrtCommon>`), before PreprocessCuda/PostprocessCuda are built (lines 77-78). AMD_LOG_LEVEL=3: the only HIP API calls are hipGetDevice and hipGetDevicePropertiesR0600 (one each); zero kernel launches. Handler errors: 0. Agrees with the 49f57b12 row except the line number.

## 5. autoware_diffusion_planner (v5.0) -- BLOCKED (build-only run aborts in rocMLIR), same as 49f57b12

Command (`dp/run_dp.sh`): `ros2 run autoware_diffusion_planner autoware_diffusion_planner_node --ros-args --params-file dp/dp_params.yaml --params-file $A/env/root/opt/ros/jazzy/share/autoware_vehicle_info_utils/config/vehicle_info.param.yaml -p build_only:=true`. dp/dp_params.yaml = package config/diffusion_planner.param.yaml (unchanged at head) with base_model_directory -> scratch symlinks to the HF v5.0 files and plugins_path -> a nonexistent file (autoware_tensorrt_plugins is not built for HIP). Run twice (logs dp/dp_node_run1.log, dp_node_run2.log); rc=250 after 26 s both times:

    [E] [TRT] Could not load plugin library .../dp/no_tensorrt_plugins_on_hip.so. error ...: cannot open shared object file: No such file or directory
    [WARN] [.../onnx_parser.cpp:308] Model has unbound symbolic dimension(s): batch. ...
    [E] [TRT] MIGraphX has no TensorRT builder configuration; getBuilderConfig() returns null
    [I] [TRT] Model declares all 15 offered IO tensors
    [I] [TRT] Starting to build engine
    ... optimization profiles for the 15 encoder inputs ...
    [I] [TRT] Applying optimizations and compiling the MIGraphX program. Please wait for a few minutes...
    LLVM ERROR: Failed to infer result type(s):
    "rock.transform"(...) {} : (tensor<64x7680xf32>) -> ( ??? )      (run 1)
    "rock.transform"(...) {} : (tensor<64x40960xf32>) -> ( ??? )     (run 2, = 49f57b12)
    [ros2run]: Aborted

The encoder parses and the process aborts inside MIGraphX's rocMLIR compile. The failing tensor shape differs between two identical runs (64x7680 vs 64x40960), so which fused op hits the rock.transform inference failure first is not deterministic (parallel compile); same failure class. Handler errors: 0. Agrees with the 49f57b12 row.

## Cleanup

Deleted: all 12 .mxr / .mxr.key files created under models/ (calib fp32/fp16, simpl fp32/fp16, vlp-16 fp32/fp16; frnet and diffusion_planner produced none), the dumped and replica simpl tensors, the harness build tree, and local ros_log dirs. Nothing was written under $J/env/models. Note: env.sh sets ROS_LOG_DIR=$J/env/ros_home/log, so the `ros2 run` nodes and rclpy scripts of this section (like every other runner) left their small rcl log files there; they were not removed because the directory is shared. No process started by this section is running (checked by PID and by patterns containing $J/w/s2nodes/d_misc and /s84/). Directory size 27M.
