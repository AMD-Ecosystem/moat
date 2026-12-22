# Stage-2 nodes (val5, c8e5850f, gfx942): lidar_transfusion, calibration_status_classifier, simpl_prediction, lidar_frnet, diffusion_planner

Fork head c8e5850f93f2c78db879957e09075cbca44aca60 (ws_h, Release, -DAUTOWARE_HIP=ON), underlay autoware_cuda moat-fix-14 139e1970, cuda_blackboard 2a121244, MIGraphX 2.19.0, MI300X gfx942, HIP_VISIBLE_DEVICES=6, ROS_DOMAIN_ID=83. Directory: $J/w/s2nodes/c_tf_calib (env.sh, scripts/, calib/, simpl/, dp/, models/, logs/, tf_data/). Scripts are copies of the harness ones ($H/stage2_nodes/c_tf_apollo_frnet/scripts and $H/stage2_nodes/d_calib_simpl_misc/{calib,simpl,dp}) with paths rewritten to this job and directory, domain 84 -> 83, and process kills narrowed to this directory's paths or process groups. Shared env: env.sh (env.sh + aw_ws + ws_h, ROS_DOMAIN_ID=83, HOME=$AW_HOME, ROS_LOG_DIR in this dir, ulimit -c 0). Scratch model dir models/<pkg>/ holds symlinks to the HF onnx files and copies of the HF yaml files; it held no .mxr before the runs, so every program was compiled fresh. AMD_SERIALIZE_KERNEL and HSA_ENABLE_INTERRUPT were never set.

## 1. autoware_lidar_transfusion -- PASS (fp32 4 of 4 runs vs CPU reference; fp16 agrees within fp16 tolerance)

Command (`scripts/tf_run.sh <tag> <param.yaml> 0,1`; deletes every .mxr/.mxr.key in models/lidar_transfusion first, launches in its own process group, kills only that group): `ros2 launch autoware_lidar_transfusion lidar_transfusion.launch.xml log_level:=info data_path:=$D/models model_param_path:=$D/scripts/tf_fp32_cap2.param.yaml ml_package_param_path:=$D/models/lidar_transfusion/transfusion_ml_package.param.yaml input/pointcloud:=/s83/points output/objects:=/s83/objects` plus `/usr/bin/python3 scripts/tf_pubcap.py tf_data logs/tf_<tag>.json 0,1 - pad2_frame`.

Parameters: tf_fp32_cap2.param.yaml / tf_fp16_cap2.param.yaml = shipped config/transfusion.param.yaml with trt_precision fp32 (or the shipped fp16), cloud_capacity 2000000 -> 100002, densification_num_past_frames 1 -> 0; ml_package = the shipped HF transfusion_ml_package.param.yaml copy (voxels_num [5000, 30000, 60000], opt 30000). Input: `scripts/tf_gen_cloud.py tf_data 100001 2` (deterministic; cloud 0 = 43644 real points / 19352 pillars, cloud 1 = 66177 / 30596, each padded to 100001 with points at x = 150 m). So every run compiles the opt-30000 setup program and then two new shapes at run time (19353 and 30597 voxels; 2 "Compiling the model for new input shapes" lines in every log).

Reference: `$FLEET_VENV/bin/python -I scripts/tf_reference.py models/lidar_transfusion/transfusion.onnx tf_data tf_data/ref_pad2.json 0,1 pad2_frame 1` (numpy voxelization + CPU ORT 1.32 + upstream decode, circle NMS, IoU-BEV NMS, class remapper): cloud 0 19353 voxels, 4 objects; cloud 1 30597 voxels, 5 objects (as 6dadb250). Compare: `/usr/bin/python3 scripts/tf_compare.py tf_data/ref_pad2.json tf_data/cars.json logs/tf_fp32r{1,2,3,4}.json`.

| run | subscriber up | cloud 0: objects, wait | cloud 1: objects, wait | max xy diff (m) | max score diff | labels | handler errors |
|---|---|---|---|---|---|---|---|
| fp32r1 | 61.5 s | 4/4, 26.7 s | 5/5, 25.1 s | 2.2e-5 | 7.2e-5 | all match | 0 |
| fp32r2 | 26.5 s | 4/4, 19.4 s | 5/5, 19.7 s | 2.7e-3 (cloud 0) | 3.8e-3 (cloud 0) | all match | 0 |
| fp32r3 | 26.5 s | 4/4, 20.1 s | 5/5, 20.4 s | 1.0e-4 | 7.6e-5 | all match | 0 |
| fp32r4 | 26.5 s | 4/4, 19.1 s | 5/5, 19.2 s | 9.2e-4 (cloud 1) | 8.1e-5 | all match | 0 |

4 of 4 runs answer both clouds; same counts and labels in all 8 outputs (4 then 5 objects), 0 missing, 0 extra, 0 label mismatches. Every node exited cleanly on SIGINT ("process has finished cleanly"). 6dadb250: 4 of 4, same counts and labels, xy within 7.9e-4 m, score 2.4e-4, 0 handler errors; first output after 22.2 to 27.0 s.

Difference vs 6dadb250 (fp32r2 cloud 0: xy 2.7e-3 m, score 3.8e-3, yaw 1.3e-2 rad; the other 7 outputs within 9.2e-4 m and 8.1e-5): input-driven, not the program. With cloud_capacity N+1 the node's shufflePoints (random offset from std::rand seeded by time) drops one of the 100001 source points each frame; most often a padding point, sometimes a real one. Checked on the CPU reference (`scripts/tf_drop.py`, then tf_reference.py on 12 copies of each cloud with one random above-ground real point moved out of range, tf_drop/): dropping one point moves the reference itself by up to 8.1e-3 m in xy and 5.3e-3 in score (cloud 0: 7.97e-5 to 8.08e-3 m; cloud 1: 2.4e-5 to 7.2e-3 m). The fp32r2 deviation sits inside that envelope; 6dadb250's 7.9e-4 m was the same mechanism with a less influential point. The fp32 program has no fp16 exclusion (key has no fp16-excluded line), so the underlay change cannot affect fp32.

Compile times: fresh setup compile 61.5 s in the first run, 26.5 s in the next three (MIGraphX/MIOpen tuning state warm on the host; the .mxr was deleted and rebuilt each time, 212 MB each, different sizes, no "Loading engine" line in any log). Runtime compiles 19 to 27 s per new shape. The 49f57b12 runtime-compile stall with the opt-30000 profile did not recur (0 of 4 runs, as at 6dadb250).

fp16 (shipped precision, `scripts/tf_run.sh fp16r1 scripts/tf_fp16_cap2.param.yaml 0,1`, fresh program): subscriber up 63.6 s, cloud 0 5 objects after 25.4 s, cloud 1 5 objects after 25.9 s, 0 handler errors. Program key line (logs/fp16.mxr.key): `fp16-excluded reduce_mean` (only reduce_mean: the MIGraphX program of this model has no sqdiff or rsqrt, so the normalization rule kept just its reduce_mean instructions in FP32). Vs the fp32 CPU reference: cloud 0 node 5 / ref 4, the extra object is the fifth synthetic car at (6.00, -8.04), CAR 0.620, a true positive (car at (6.0, -8.0)) that fp32 and the reference miss; cloud 1 5/5; all labels CAR, no remap flip; matched objects score diff up to 3.95e-2, xy up to 7.7e-2 m, z 2.7e-2, dims 5.3e-2, yaw 0.115 rad. 6dadb250 did not run transfusion fp16; the 49f57b12 fp16 run (whole program fp16, clouds 0,1,2) gave the same fifth-car true positive (0.618 at (6.00, -8.04)), score diffs up to 3.8e-2, xy 7.7e-2 m, dims 5.3e-2 m, yaw 0.11 rad. So keeping reduce_mean in FP32 changed nothing measurable for TransFusion; its fp16 error is dominated by the rest of the network.

## 2. autoware_calibration_status_classifier (sample_102) -- PASS

Command (`calib/run.sh <fp32|fp16> <calibrated|miscalibrated>`): `ros2 run autoware_calibration_status_classifier calibration_status_classifier_node --ros-args --params-file calib/params_<prec>.yaml` (own process group) plus `/usr/bin/python3 calib/pub_capture.py $J/w/src_head/sensing/autoware_calibration_status_classifier/test/data/sample_102 <which> calib/result_<tag>.json 1150`. Parameters as 6dadb250 (package config merged with the HF ml_package param, onnx_path -> models/calib symlink, trt_precision fp32 / fp16, prerequisite checks off, ego_box zeros). Programs compiled fresh by the calibrated run (fp32 34 s total, fp16 30 s), loaded by the miscalibrated run ("Loading engine").

Reference: `$FLEET_VENV/bin/python -I calib/np_preproc_ref.py models/calib/calibration_status_classifier.onnx <sample_102> calib/np_ref.json` (numpy replica of undistort_image_kernel, project_points_kernel, dilate_kernel + CPU ORT 1.32 fp32). Output identical to 6dadb250: CPU logits 5.508576 / -5.517432 (calibrated), -5.191818 / 5.210764 (miscalibrated), 86665 / 86589 points projected; replica equals the recorded RGB channels exactly and differs from the recorded depth/intensity channels as recorded before (340012 / 274445 pixels calibrated).

| run | node GPU calib / miscal (3 identical results) | max abs diff vs CPU | points | decision | 6dadb250 GPU | 6dadb250 diff | handler errors |
|---|---|---|---|---|---|---|---|
| fp32 calibrated | 5.515583 / -5.524428 | 0.0070 | 86665 / 86665 | valid, match | 5.515583 / -5.524428 | 0.0070 | 0 |
| fp32 miscalibrated | -5.167243 / 5.186142 | 0.0246 | 86589 / 86589 | invalid, match | -5.167243 / 5.186143 | 0.0246 | 0 |
| fp16 calibrated | 5.515625 / -5.523438 | 0.0070 | 86665 | valid, match | 5.511719 / -5.519531 | 0.0031 | 0 |
| fp16 miscalibrated | -5.164062 / 5.183594 | 0.0278 | 86589 | invalid, match | -5.160156 / 5.183594 | 0.0317 | 0 |

fp32: bit-identical to 6dadb250 except 1 ulp in one miscalibrated logit (5.186142 vs 5.186143; fresh-tuned program). The fp32 GPU-vs-CPU difference is the input difference already recorded (the numpy replica's depth/intensity channels differ from the GPU kernels' at the dilation/accumulation level), not the network.

fp16: key line (logs/calib_fp16.mxr.key) `fp16-excluded reduce_mean` (the program has no sqdiff/rsqrt; the model's normalization trigger is a ReduceMean). The fp16 program therefore changed with the new underlay, and its output moved toward the fp32 GPU output: calibrated fp16 vs fp32 GPU now 4.2e-5 / 9.9e-4 (6dadb250: 3.9e-3 / 4.9e-3), miscalibrated 3.2e-3 / 2.5e-3 (6dadb250: 7.1e-3 / 2.5e-3). Against the CPU reference the fp16 numbers therefore track the fp32 GPU ones (0.0070 / 0.0278) instead of 0.0031 / 0.0317: the 6dadb250 fp16 calibrated value was closer to CPU only because its fp16 error happened to cancel part of the input difference. Same decision in all 4 runs; 3 identical results per run.

## 3. autoware_simpl_prediction (test_map, 12 frames, 5 agents) -- PASS (fp32 and fp16)

Command (`simpl/run_dump.sh <fp32|fp16>`): `LD_PRELOAD=simpl/shim/libdumpshim.so DUMP_DIR=simpl/dump_<prec> ros2 run autoware_simpl_prediction autoware_simpl_prediction_exe --ros-args --params-file simpl/params_<prec>.yaml` (own process group) plus `/usr/bin/python3 simpl/pub_capture.py simpl simpl/node_out_<prec>.json`. Shim built with `gcc -O2 -shared -fPIC -o simpl/shim/libdumpshim.so simpl/shim/dumpshim.c -ldl`. Harness `simpl/harness` built in simpl/harness/build with `cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_PROJECT_INCLUDE=simpl/harness/mpi_fix.cmake` (`enable_language(C)` + `find_package(MPI COMPONENTS C)`), `make simpl_harness` only (simpl_infer not built). Input: `simpl_harness make_map <aw_ws>/share/autoware_test_utils/test_map/lanelet2_map.osm simpl/map_bin.ser`, `simpl/gen_inputs.py simpl/in`, `simpl/poses.py simpl 12`, `simpl_harness tensors map_bin.ser in/odom.ser in 12 tensors` (agent id order). Parameters: package simpl.param.yaml with onnx/engine paths -> models/simpl, precision fp32 / fp16. Programs compiled fresh (fp32 run 82 s total, fp16 98 s).

Reference: `$FLEET_VENV/bin/python -I simpl/cpu_compare.py simpl models/simpl/simpl.onnx simpl/node_out_<prec>.json 12 dump_<prec>` (CPU ORT 1.32 fp32 on the node's own dumped input tensors + numpy PostProcessor) and for fp16 `simpl/matched_compare.py simpl models/simpl/simpl.onnx simpl/node_out_fp16.json dump_fp16 12`. The fp32 and fp16 runs received identical input tensors (0 differing files). The node's lane/rpe tensors again differ from the offline replica's in all 12 frames (actor identical), the process-order dependence recorded at 49f57b12.

| run | paths node / CPU | path-count mismatch | max conf diff | max waypoint diff (m) | rank swaps | handler errors | 6dadb250 |
|---|---|---|---|---|---|---|---|
| fp32 | 161 / 161 | 0 | 6.7e-6 | 1.5e-4 | 0 | 0 | 161/161, 6.3e-6, 1.2e-4 m |
| fp16 run a (fresh program) | 161 / 161 | 2 agents (CPU scores 0.1498, 0.1514 at the 0.15 threshold) | 2.3e-2 | 0.350 mode-matched (median 0.027, p99 0.342) | 0 | 0 | 161/161, 6.4e-3, 0.141 m (median 0.022, p99 0.123), 2 threshold agents |
| fp16 run b (second fresh program, same inputs) | 160 / 161 | 1 agent | 2.4e-2 | 0.407 (median 0.032, p99 0.345) | 2 | 0 | |

fp32: equal to 6dadb250 within run-to-run input variation (the conf/waypoint maxima depend on the lane/rpe tensors the process builds, which vary between processes).

fp16 key line (logs/simpl_fp16.mxr.key): `fp16-excluded reduce_mean rsqrt sqdiff` (the model has 38 LayerNormalization and 26 InstanceNormalization nodes). The fp16 max errors are 2.5 to 3.7x the 6dadb250 numbers, so I isolated the cause with an A/B outside the node: `mgx_ab/mgx_ab.cpp` (MIGraphX C++ API, built with `g++ -O2 -std=c++17 -I$MGX/include mgx_ab.cpp -L$MGX/lib -lmigraphx_c`) compiles simpl.onnx three ways (fp32; fp16 with plain `quantize_fp16`, the old underlay; fp16 with the new underlay rule, the same op-name list built the same way, printing `excluded: reduce_mean rsqrt sqdiff`), runs them on the node's dumped fp16a inputs, and `mgx_ab/cmp.py` compares raw outputs of the 5 real agents with CPU ORT. Kept paths only (CPU score >= 0.15, 161 paths):

| program | max waypoint diff (m) | median | p99 | max conf diff |
|---|---|---|---|---|
| fp32 | 0.000 | 0.000 | 0.000 | 6.2e-6 |
| fp16 all (old rule), compile 1 | 0.314 | 0.039 | 0.236 | 1.4e-2 |
| fp16 all (old rule), compile 2 | 0.271 | 0.031 | 0.242 | 2.3e-2 |
| fp16 excl (new rule), compile 1 | 0.398 | 0.030 | 0.362 | 2.1e-2 |
| fp16 excl (new rule), compile 2 | 0.302 | 0.033 | 0.250 | 1.9e-2 |

Explanation of the difference vs 6dadb250: on this run's inputs the old whole-program fp16 also gives 0.27 to 0.31 m and 1.4e-2 to 2.3e-2, so most of the increase over 6dadb250's 0.141 m / 6.4e-3 comes from the input (the lane/rpe tensors the node builds differ from process to process, and 6dadb250's were different ones) plus compile-to-compile tuning variation of the fp16 program (0.27 vs 0.31 m for the same rule, 0.30 vs 0.40 m for the other). Keeping the normalization statistics in FP32 is neutral for SIMPL within that variation (median slightly lower, maxima overlapping). All errors remain fp16-sized; same mode order except 2 near-tie swaps in run b (49f57b12 also had 2), path-count changes only at the 0.15 threshold. Not a port defect.

## 4. autoware_lidar_frnet (ot128, qt128) -- BLOCKED (model does not parse on MIGraphX 2.19), same as 6dadb250

Command (env.sh sourced, logs frnet/frnet_<model>.log): `timeout 900 ros2 launch autoware_lidar_frnet lidar_frnet.launch.xml data_path:=$D/models sensor_model:=<ot128|qt128> input/pointcloud:=/s83/frnet_in` (shipped frnet.param.yaml, trt_precision fp16; models/lidar_frnet holds symlinks to the HF onnx files and copies of the HF ml_package yaml files). Exact messages (ot128; qt128 identical apart from the file name):

    [WARN] [.../migraphx/src/onnx/onnx_parser.cpp:308] Model has unbound symbolic dimension(s): num_points, num_unique_coors. These default to 1 and may cause unexpected behavior. ...
    migraphx_parse_onnx: Error: .../migraphx/src/include/migraphx/op/scatternd_op.hpp:101: compute_shape: ScatterND: incorrect update shape. Update dimensions must match indices and data.
    [I] [TRT] MIGraphX cannot parse .../models/lidar_frnet/frnet_ot128.onnx with dynamic dimensions of length 1 (it may have printed the error); trying length 64
    (same ScatterND error) ... trying length 256
    (same ScatterND error)
    [E] [TRT] Fail to parse .../models/lidar_frnet/frnet_ot128.onnx: Failed to call function
    terminate called after throwing an instance of 'std::runtime_error'
      what():  Failed to initialize MIGraphX
    [ERROR] [autoware_lidar_frnet_node-1]: process has died [pid ..., exit code -6, ...]

Node exit code -6 within 1 s for both models; `ros2 launch` returned 0. The throw is now $J/env/aw_ws/src/autoware_cuda/autoware_tensorrt_common/src/migraphx_common.cpp:653 (618 in 18726d6 at 6dadb250; the underlay grew), reached from perception/autoware_lidar_frnet/lib/lidar_frnet.cpp:71 (`std::make_unique<TrtCommon>`) before PreprocessCuda/PostprocessCuda (lines 77-78). No .mxr produced. Handler errors: 0 and 0. Same as 6dadb250 except the line number.

## 5. autoware_diffusion_planner (v5.0) -- BLOCKED (build-only run aborts in rocMLIR), same as 6dadb250

Command (`dp/run_dp.sh`): `timeout 1200 ros2 run autoware_diffusion_planner autoware_diffusion_planner_node --ros-args --params-file dp/dp_params.yaml --params-file $AW_ROOT/opt/ros/jazzy/share/autoware_vehicle_info_utils/config/vehicle_info.param.yaml -p build_only:=true`. dp/dp_params.yaml = the installed config/diffusion_planner.param.yaml (diffed: only plugins_path -> a nonexistent file, since autoware_tensorrt_plugins is not built for HIP, and base_model_directory -> models/dp_data/diffusion_planner/v5.0 symlinks to the HF files). One run, rc=250 after 28 s (log dp/dp_node.log):

    [E] [TRT] Could not load plugin library .../dp/no_tensorrt_plugins_on_hip.so. error ...: cannot open shared object file: No such file or directory
    [WARN] [.../onnx_parser.cpp:308] Model has unbound symbolic dimension(s): batch. ...
    [I] [TRT] Model declares all 15 offered IO tensors
    [I] [TRT] Starting to build engine
    [I] [TRT] Applying optimizations and compiling the MIGraphX program. Please wait for a few minutes...
    LLVM ERROR: Failed to infer result type(s):
    "rock.transform"(...) {} : (tensor<64x40960xf32>) -> ( ??? )

Same failure as 6dadb250 (rc 250 after 26 s; tensor 64x7680xf32 in one run, 64x40960xf32 in the other; this run hit the 64x40960 one). Handler errors: 0. No .mxr produced.

## Summary (this run c8e5850f vs 6dadb250, gfx942)

| node | this run | 6dadb250 | verdict |
|---|---|---|---|
| lidar_transfusion fp32 (opt 30000, cap 100002, fresh programs, 4 runs) | 4/4 runs answer both clouds, 4 then 5 objects, same labels in all 8 outputs; xy 2.7e-3 m, score 3.8e-3 (one output; the other 7 within 9.2e-4 m / 8.1e-5); explained by the one point the random shuffle drops (CPU reference moves up to 8.1e-3 m / 5.3e-3 when one real point is dropped) | 4/4, same counts and labels, xy 7.9e-4 m, score 2.4e-4 | PASS |
| lidar_transfusion fp16 | key `fp16-excluded reduce_mean`; 5 / 5 objects (extra = true-positive fifth car), score 3.95e-2, xy 7.7e-2 m, yaw 0.115 | not run (49f57b12: same fifth car, 3.8e-2, 7.7e-2 m, 0.11 rad) | PASS (fp16 tolerance) |
| calibration_status_classifier fp32 | 0.0070 / 0.0246, decisions match, 86,665 / 86,589 points | same (1 ulp in one logit) | PASS |
| calibration_status_classifier fp16 | key `fp16-excluded reduce_mean`; 0.0070 / 0.0278, decisions match; fp16 now within 4.2e-5 to 3.2e-3 of the fp32 GPU logits (was 3.9e-3 to 7.1e-3) | 0.0031 / 0.0317 | PASS |
| simpl_prediction fp32 | 161/161, conf 6.7e-6, waypoints 1.5e-4 m | 161/161, 6.3e-6, 1.2e-4 m | PASS |
| simpl_prediction fp16 | key `fp16-excluded reduce_mean rsqrt sqdiff`; 161/161 and 160/161 (threshold agents), conf 2.3e-2 / 2.4e-2, waypoints 0.350 / 0.407 m; offline A/B on the same inputs: old whole-fp16 rule 0.27 to 0.31 m, new rule 0.30 to 0.40 m (input- and tuning-dominated, rule neutral) | 161/161, 6.4e-3, 0.141 m | PASS (fp16 tolerance) |
| lidar_frnet ot128 / qt128 | ScatterND incorrect update shape, then Failed to initialize MIGraphX (migraphx_common.cpp:653), exit -6 | same (line 618) | BLOCKED (build-only per README) |
| diffusion_planner v5.0 | LLVM ERROR rock.transform (64x40960xf32), rc 250 after 28 s | same | BLOCKED (build-only per README) |

Handler errors (`failed to set the handler`): 0 in every node log (tf fp32r1-r4, tf fp16r1, calib x4, simpl fp32/fp16a/fp16b, frnet x2, dp x1). No port defect found. No stall in any transfusion run.

## Cleanup

Deleted: every .mxr / .mxr.key created under models/ (transfusion fp32 x4 and fp16, calib fp32/fp16, simpl fp32 and fp16 x2; frnet and diffusion_planner produced none; key files kept as logs/*.mxr.key), the simpl dumped and replica tensors, the one-point-drop clouds, the A/B raw outputs, the simpl harness build tree and ros_log. ROS_LOG_DIR pointed into this directory, so nothing was written to the shared $J/env/ros_home/log; no .mxr was written under $J/env. Kept: scripts, param copies, result JSONs, node logs, the mgx_ab source and binary. No process started by this section is running (checked by patterns containing this directory and by node executable names).
