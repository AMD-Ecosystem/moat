# Section d_misc: lidar_apollo_instance_segmentation, calibration_status_classifier, simpl_prediction (Radeon Pro W7800 gfx1100, ROS_DOMAIN_ID 85)

Fork moat-port c8e5850f, ws_h (Release, -DAUTOWARE_HIP=ON), underlay autoware_cuda moat-fix-14 139e197, cuda_blackboard 2a121244, MIGraphX 2.19.0, HIP_VISIBLE_DEVICES=3. D=$J/au/d_misc, J=/var/lib/jenkins/fleet/jobs/rx7900-20261221-204445-val5-autoware-universe-gfx1100-prompt. Scratch model dir $D/models/<pkg>/ holds symlinks to the HF onnx files (no .mxr present before the first run of each precision), so every program compiled fresh with this underlay and landed there. Method and scripts copied from harness/stage2_nodes/c_tf_apollo_frnet/scripts and d_calib_simpl_misc/ (the previous gfx1100 d_misc directory no longer exists on this host); only paths, the ROS domain (83/84 -> 85), topic prefix (/s83 -> /s85), timeouts and the env file ($D/env.sh) were changed, exactly the changes the 6dadb250 gfx1100 section describes. Comparison baseline: harness/stage2_nodes/gfx1100_6dadb250/d_misc_SECTION.md (underlay 18726d6).

## Which models the 139e197 underlay change can touch

139e197 keeps the MIGraphX `reduce_mean`/`rsqrt`/`sqdiff` operations in FP32 in fp16 programs, only when the ONNX model (main graph or subgraphs) has a GroupNormalization, InstanceNormalization, LayerNormalization, MeanVarianceNormalization, ReduceMean or (Skip)(Simplified)LayerNormalization node (autoware_tensorrt_common/src/migraphx_common.cpp, kNormalizationOnnxOps). Checked with onnx 1.21 ($D/tools/onnx_ops.py, walks subgraphs):

| model | normalization-type ONNX nodes | affected by 139e197 in fp16 |
|---|---|---|
| vlp-16.onnx (apollo) | none (Conv 20, ConvTranspose 5, Relu 24, Concat 4) | no |
| calibration_status_classifier.onnx | ReduceMean 1 (the global average pool before the Gemm head) | yes |
| simpl.onnx | LayerNormalization 38, InstanceNormalization 26 | yes |

fp32 programs are not affected by the change in any model.

## 9. autoware_lidar_apollo_instance_segmentation (vlp-16) -- PASS

Scripts: $D/ap/scripts/ (ap_run.sh, ap_pubcap.py, tf_pubcap.py (imported for make_msg), tf_gen_cloud.py, ap_reference.py, ap_compare.py); env $D/env.sh. ap_run.sh keeps the whole node log (22 lines), no log filter, as in 6dadb250.

Commands:

    ap/scripts/ap_run.sh <tag> <fp32|fp16> <frames>
      = ros2 launch autoware_lidar_apollo_instance_segmentation lidar_apollo_instance_segmentation.launch.xml model:=model_16 data_path:=$D/models precision:=<prec> input/pointcloud:=/s85/ap_points output/objects:=/s85/ap_objects
        + /usr/bin/python3 ap/scripts/ap_pubcap.py ap/tf_data logs/ap_<tag>.npz <frames>
    /usr/bin/python3 ap/scripts/tf_gen_cloud.py ap/tf_data          # frame 0 = 24520 points, frame 1 = 35771 (same as 6dadb250)
    $FLEET_VENV/bin/python -I ap/scripts/ap_reference.py models/lidar_apollo_instance_segmentation/vlp-16.onnx ap/tf_data ap/tf_data/ap_ref.npz 0,1
    $FLEET_VENV/bin/python -I ap/scripts/ap_compare.py ap/tf_data/ap_ref.npz logs/ap_<tag>.npz 0,1,0

Parameters: shipped config/vlp-16.param.yaml; changed only data_path, precision (launch arg, shipped default fp32) and topic remaps.

Reference: full CPU reference (numpy FeatureGenerator + CPU ONNX Runtime 1.32 + Python Cluster2D). It reproduces the 6dadb250 cluster list exactly (5 CARs per frame, point counts 1030/827/1105/1140/1174 and 1039/813/1101/1146/1184).

| run | frames | clusters node / ref | label mismatch | cluster point sets | pose xyz diff | existence_probability max diff | heading max diff | handler errors | 6dadb250 gfx1100 |
|---|---|---|---|---|---|---|---|---|---|
| fp32 (fresh compile) | 0,1,0 | 5/5 each | 0 | identical (max pt diff 0) | 0 | 3.19e-8 | 9.95e-8 | 0 | 3.2e-8 / 9.95e-8, identical sets |
| fp32 cached .mxr | 0,1 | 5/5 each | 0 | identical | 0 | 3.19e-8 | 9.95e-8 | 0 | 3.2e-8 / 9.95e-8 |
| fp16 (fresh compile) | 0,1,0 | 5/5 each | 0 | identical | 0 | 1.53e-4 | 6.55e-4 | 0 | 1.53e-4 / 6.55e-4 |

Fresh vs cached fp32 differ by at most 7.5e-9 (6dadb250: 6e-8; both sub-ulp, not bit-identical). Compile: subscriber present 35.6 s after launch for fp32 (6dadb250 31 s), 20.5 s for fp16 (31 s), cached load 3.5 s ("Loading engine", "Program was compiled for: migraphx 2.19.0.20250912-17-889-gf0239c965"). Every frame answered within 0.1 s; no stall. `failed to set the handler`: 0 in all 3 node logs (logs/ap_fp32.node.txt, ap_fp32cached.node.txt, ap_fp16.node.txt).

Program keys (models/.../vlp-16.gfx1100.<prec>.mxr.key): migraphx 2.19.0.20250912-17-889-gf0239c965, target gfx1100, model 11906335 8aad3ecbc2eb28d5; the fp16 key has no `fp16-excluded` line, as expected for a model without normalization nodes.

Comparison with 6dadb250 gfx1100: every number is the same to the printed precision (fp32 3.2e-8 / 9.95e-8, fp16 1.53e-4 / 6.55e-4, identical cluster point sets). Expected: vlp-16 has no normalization-type node, so 139e197 compiles the same fp16 program; the c8e5850f delta does not touch this package. Compile-time differences (35.6 vs 31 s fp32, 20.5 vs 31 s fp16) are load from other agents sharing the GPU/CPU, not a program change.

Verdict: PASS (fp32 exact cluster match vs CPU reference over 3 frames + 2 cached; fp16 within 1.5e-4 / 6.6e-4; unchanged from 6dadb250).

## 7. autoware_calibration_status_classifier (sample_102) -- PASS

Scripts: $D/calib/ (run.sh, params_fp32.yaml, params_fp16.yaml, pub_capture.py, np_preproc_ref.py, cpu_ref.py). Changes vs the harness copies: paths (onnx_path -> $D/models/calib/calibration_status_classifier.onnx symlink, sample dir $J/w/ws_h/src/sensing/autoware_calibration_status_classifier/test/data/sample_102), ROS_DOMAIN_ID 85 via $D/env.sh, ROS_LOG_DIR $D/ros_log, timeouts 1200 -> 2400 s, capture timeout 2250 s (same as 6dadb250). Parameters identical to 6dadb250 (package param + HF ml_package param; trt_precision fp32 / fp16 (shipped); prerequisite checks disabled; ego_box zeros).

Commands:

    calib/run.sh <fp32|fp16> <calibrated|miscalibrated> [amdlog]
      = ros2 run autoware_calibration_status_classifier calibration_status_classifier_node --ros-args --params-file calib/params_<prec>.yaml
        + /usr/bin/python3 calib/pub_capture.py <sample_102> <which> calib/result_<prec>_<which>.json 2250
    $FLEET_VENV/bin/python -I calib/np_preproc_ref.py models/calib/calibration_status_classifier.onnx <sample_102> calib/np_ref.json

Reference: numpy replica of undistort_image_kernel + project_points_kernel + dilate_kernel, then CPU ONNX Runtime fp32. It reproduces the 6dadb250 reference exactly: calibrated 5.508576 / -5.517432 (86665 points), miscalibrated -5.191818 / 5.210764 (86589 points); vs the recorded input_data tensors the same RGB-exact / depth-intensity differences (340012 / 274445 pixels calibrated).

| run | node GPU calib / miscal (c8e5850f, 139e197) | CPU ORT on numpy-replica input | max abs diff | points node / numpy | decision | 6dadb250 gfx1100 node |
|---|---|---|---|---|---|---|
| fp32 calibrated | 5.515586 / -5.524429 | 5.508576 / -5.517432 | 0.0070 | 86665 / 86665 | valid, match | 5.515584 / -5.524428 |
| fp32 miscalibrated | -5.167243 / 5.186143 | -5.191818 / 5.210764 | 0.0246 | 86589 / 86589 | invalid, match | -5.167243 / 5.186143 |
| fp16 calibrated | 5.515625 / -5.523438 | 5.508576 / -5.517432 | 0.0070 | 86665 | valid, match | 5.515625 / -5.523438 |
| fp16 miscalibrated | -5.164062 / 5.187500 | -5.191818 / 5.210764 | 0.0278 | 86589 | invalid, match | -5.164062 / 5.183594 |

fp16 differs from the fp32 GPU logits by at most 0.0032 (6dadb250: 0.0032). 3 identical /diagnostics results in every run; a second fp32 calibrated run on the cached program (the AMD-log run) gave 5.515586 / -5.524429 again, so this fp32 program is deterministic.

Programs (models/calib/*.mxr.key): fp32 key = migraphx 2.19.0.20250912-17-889-gf0239c965, target gfx1100, model 44825085 199997d9a80ac843, profile input min [1,5,1080,1920] opt [1,5,1860,2880] max [1,5,2160,3840]; the fp16 key adds `fp16-excluded reduce_mean`, i.e. 139e197 kept the global-average-pool reduce_mean in FP32 (the model's single ReduceMean node). Compile: fp32 run (compile + 3 inferences) 52 s; fp16 run 3 min 54 s (host load average about 80-110 from other agents at the time).

Comparison with 6dadb250 gfx1100:
- fp16 miscalibrated: the miscalibration logit moved from 5.183594 to 5.187500, exactly one fp16 ulp at this magnitude (2^-8 = 0.0039), towards the fp32 GPU value 5.186143; the other three fp16 logits are unchanged. Attributed to 139e197: the model has a ReduceMean node, and the fp16 program key shows `fp16-excluded reduce_mean`, so the pooled 512-channel mean that feeds the Gemm head is now accumulated and stored in FP32 instead of fp16. The max diff vs the CPU reference stays 0.0278 (it is set by the other logit, -5.164062, unchanged).
- fp32 calibrated: 5.515586 / -5.524429 vs 5.515584 / -5.524428 (2e-6 / 1e-6, about 4 fp32 ulp). Not from 139e197 (fp32 programs are not quantized). The program was compiled fresh and MIGraphX picks among benchmarked kernel configurations at compile time on a host shared with other jobs, so a different config (different summation order) can be chosen; repeated runs of this compiled program are bit-identical. fp32 miscalibrated is unchanged to the printed digits.
- Same decisions in all 4 runs, same numpy-replica reference.

Kernel evidence (AMD_LOG_LEVEL=3, fp32 calibrated, cached program, calib/node_fp32_calibrated.amdlog.summary): undistort_image_kernel, project_points_kernel, dilate_kernel, hip_fill_kernel, and the MIGraphX program (mlir_convolution_broadcast_add_relu, mlir_convolution_broadcast_add_add_relu, mlir_convolution, pooling_kernel, mlir_reshape_dot_add, layout_kernel, add_add_relu_mul_reduce_sum_kernel) plus rocclr copy/fill blits: the same kernel list and the same per-inference proportions as 6dadb250 (27:21:12:3:3:3:3 per 3 inferences there; 54:42:24:6:6:6:6 here, i.e. 6 inferences ran before the node was stopped in that slower, logged run; 3 results captured). The fp32 program contains add_add_relu_mul_reduce_sum_kernel (the reduce_mean lowered as mul + reduce_sum), unchanged.

Timing: per-frame preprocessing 2.6-11 ms and inference 25-59 ms in the fp32 miscalibrated run; the first runs show 380-900 ms preprocessing and up to 500 ms inference because other agents were loading the GPU and CPU (6dadb250: 4.5-7.6 ms / 31-34 ms). No stall: every run captured its 3 results.

`failed to set the handler`: 0 in all 4 node logs (calib/node_fp32_calibrated.log, node_fp32_miscalibrated.log, node_fp16_calibrated.log, node_fp16_miscalibrated.log) and 0 in the amdlog summary.

Verdict: PASS (same decisions in all 4 runs, logits within 0.6 % relative of the CPU reference; fp16 one ulp closer to fp32 on one logit, as expected from 139e197).

## 8. autoware_simpl_prediction -- PASS

Scripts: $D/simpl/ (run_dump.sh, params_fp32.yaml, params_fp16.yaml, gen_inputs.py, poses.py, pub_capture.py, cpu_compare.py, matched_compare.py, shim/dumpshim.c, harness/, ab/). Changes vs the harness copies: paths, ROS_DOMAIN_ID 85 via $D/env.sh, ROS_LOG_DIR $D/ros_log, node timeout 3600 s, run_dump.sh writes the dumps to dump_<prec> (the 6dadb250 section did the same by hand); harness/CMakeLists.txt gained `project(... C CXX)` + `find_package(MPI COMPONENTS C)` (same fix as 6dadb250); pub_capture.py waits up to 3300 s instead of 900 s for the node to subscribe (see "first fp32 attempt" below). Only the simpl_harness target was built (system g++ 13, make -j4); its binary is kept as simpl/harness/simpl_harness.bin.

Inputs (same as 6dadb250): map = autoware_test_utils test_map/lanelet2_map.osm through make_map_bin_msg (`simpl/build/simpl_harness make_map <osm> simpl/map_bin.ser`), static ego Odometry, 12 TrackedObjects frames with 5 agents (`gen_inputs.py simpl/in`, `poses.py simpl 12`). Offline replica tensors and agent id order: `simpl_harness tensors map_bin.ser in/odom.ser in 12 tensors`.

Shim: `/usr/bin/gcc -shared -fPIC -O2 -o simpl/shim/libdumpshim.so simpl/shim/dumpshim.c -ldl`; run_dump.sh runs the node with LD_PRELOAD=<shim> DUMP_DIR=simpl/dump_<prec>, which writes the host buffers of the actor / lane / rpe H2D copies per frame. The ids files from tensors/ are copied next to the dumps; the actor tensors of node and replica are identical, so the agent order is the same.

Commands:

    simpl/run_dump.sh <fp32|fp16> [amdlog]
      = [LD_PRELOAD=...] ros2 run autoware_simpl_prediction autoware_simpl_prediction_exe --ros-args --params-file simpl/params_<prec>.yaml
        + /usr/bin/python3 simpl/pub_capture.py simpl simpl/node_out_<prec>.json
    $FLEET_VENV/bin/python -I simpl/cpu_compare.py simpl models/simpl/simpl.onnx node_out_<prec>.json 12 dump_<prec>
    $FLEET_VENV/bin/python -I simpl/matched_compare.py simpl models/simpl/simpl.onnx node_out_fp16.json dump_fp16 12

Parameters: package config/simpl.param.yaml with onnx_path / engine_path -> $D/models/simpl/simpl.onnx (symlink) / simpl.engine, build_only false, precision fp32 (shipped default) and fp16. Nothing else changed.

Reference: CPU ONNX Runtime 1.32 fp32 on the node's own captured input tensors + the PostProcessor logic in numpy.

| run | paths node / CPU | path-count mismatch | max conf diff | max waypoint diff (m) | mode order | 6dadb250 gfx1100 |
|---|---|---|---|---|---|---|
| fp32 run 1 vs CPU ORT on node inputs | 161 / 161 | 0 | 4.8e-6 | 1.03e-4 | identical | 161/161, 0, 4.6e-6, 8.2e-5 |
| fp32 run 2 (same program, new process) | 161 / 161 | 0 | 4.9e-6 | 1.22e-4 | identical | (not run) |
| fp16 vs CPU ORT (fp32) on node inputs | 161 / 161 | 2 agents (frame 9 agent 05: CPU third score 0.1498 < 0.15, fp16 keeps it; frame 11 agent 03: CPU third score 0.1514, fp16 drops it) | 1.65e-2 (mode-matched) | 0.27 mode-matched (median 0.029, p99 0.26) | 2 swaps of near-tied modes | 162/161, 1 agent (the 0.1498 case), 9.8e-3, 0.21 (median 0.025, p99 0.18), 2 swaps |

All 12 frames answered in every valid run (60 PredictedObjects each), no stall. The unmatched positional compare for fp16 reports 14.3 m only because a threshold path / mode swap shifts the pairing; the mode-matched numbers are the meaningful ones, as in 6dadb250.

Input determinism: node lane/rpe tensors differ from the offline replica by 3024 lane values and 166343 rpe values in every frame, the same counts as 6dadb250 and gfx942 (upstream CPU order dependence in LaneletConverter / break_polylines; not a port defect). The node inputs were bit-identical between both fp32 processes and the fp16 process (actor, lane, rpe, all 12 frames).

Programs (models/simpl/*.mxr.key): model 10762674 e422991feb6b6e35, profiles actor [50,12,8], lane [300,10,4], rpe [350,350,5]; the fp16 key carries `fp16-excluded reduce_mean rsqrt sqdiff` (139e197 active: simpl.onnx has 38 LayerNormalization and 26 InstanceNormalization nodes).

### SIMPL: comparison with 6dadb250 gfx1100, every difference explained

1. fp16 agreement moved (conf 9.8e-3 -> 1.65e-2, waypoints 0.21 -> 0.27 m mode-matched, 1 -> 2 threshold agents). simpl.onnx has LayerNormalization/InstanceNormalization nodes and the fp16 key shows `fp16-excluded reduce_mean rsqrt sqdiff`, so 139e197 does compile a different fp16 program here. To separate that from compile-to-compile variation, an offline A/B driver (simpl/ab/mgx_ab.cpp, g++ against the MIGraphX 2.19 C++ API, no autoware code) compiled simpl.onnx for gfx1100 three times with the node's settings (fixed input shapes, standardize_outputs) and ran it on the node's own fp16-run input tensors: "keepstats" = the 139e197 rule (every operation fp16 except reduce_mean/rsqrt/sqdiff), compiled twice; "all" = plain quantize_fp16 (what an fp16 model without exclusions gets, i.e. the 18726d6 behavior). Raw outputs vs CPU ORT fp32 (simpl/ab/ab_compare.py, valid agent rows, all 6 modes):

| program | score max diff | score median | trajectory max (m) | median (m) | p99 (m) | agents with a 0.15-threshold flip | vs the node's fp16 output |
|---|---|---|---|---|---|---|---|
| keepstats, compile 1 (58 s) | 0.0261 | 4.9e-4 | 0.47 | 0.038 | 0.39 | 2 | differs by up to 0.0095 |
| keepstats, compile 2 (506 s) | 0.0165 | 5.3e-4 | 0.34 | 0.041 | 0.30 | 2 | identical (0 diff in every kept confidence) |
| all (no exclusion, 1123 s) | 0.0099 | 4.1e-4 | 0.23 | 0.044 | 0.19 | 2 | differs by up to 0.025 |

   Findings: (a) MIGraphX compiles of the same quantized model differ by up to 0.0095 in score / 0.23 m in waypoint between two compiles on this shared host (compile-time tuning picks among benchmarked kernel configurations; compile times of 58 s to 19 min show the contention), so the node's fp16 numbers carry that much compile-to-compile spread; the node's program is reproduced exactly by compile 2. (b) The no-exclusion program agrees with CPU at 9.9e-3 max score, the same magnitude as the 6dadb250 node (9.8e-3); both keepstats compiles have a larger max tail (0.017-0.026, 0.34-0.47 m) with medians unchanged (4-5e-4 score, about 0.04 m). So the fp16 shift from 6dadb250 comes from 139e197's different fp16 program, plus compile spread of about the same size, and keeping the normalization statistics in FP32 does not improve agreement with the fp32 reference on this model and input (the max tail is somewhat worse, medians equal). A plausible but unverified reason: MIGraphX's fused normalization kernels (the mul_reduce_sum_..._rsqrt_... kernels in the program) may already accumulate in float, so the exclusion mostly adds conversions. All three programs flip the same kind of borderline paths (CPU scores 0.1498 and 0.1514 against the 0.15 threshold); the second flip (frame 11 agent 03, CPU 0.1514) is the one gfx942 also saw in 6dadb250. Not a defect: every fp16 deviation is within fp16 tolerance and no frame or agent was lost.
2. fp32: conf 4.6e-6 -> 4.8e-6/4.9e-6, waypoints 8.2e-5 -> 1.03e-4/1.22e-4 m. Not from 139e197 (fp32 is not quantized). This fp32 program is not bit-reproducible run to run: two fp32 processes and the AMD-log process on bit-identical inputs differ from each other by up to 2.0e-5 m (6dadb250 recorded a bit-identical third run). The program also has 36 hip_fill_kernel launches (3 per inference) that the 6dadb250 gfx1100 program did not have (gfx942 did). The fp32 program was compiled while the host load average was about 110 and the compile took 27.5 min (6dadb250: 80 s), so compile-time tuning very likely chose different kernel configurations; a split-reduction variant that zero-fills its output and accumulates in an unspecified order would explain both the extra fills and the 2e-5 run-to-run spread (unverified hypothesis). Magnitude is at fp32 rounding level relative to 100 m coordinates; same picture vs CPU.
3. Kernel evidence (AMD_LOG_LEVEL=3, cached fp32 program, 12 inferences, simpl/node_fp32_amdlog.amdlog.summary): 2312 launches, 40 distinct: mlir_squeeze_convolution (288), mlir_dot (288), fused layernorm/relu kernels (276 and others), fused attention mlir_reshape_transpose_slice_transpose_squeeze_dot_..._exp_... (48), mlir_squeeze_dot_add_relu (48), concat_kernel (72), resize (36), reduce_max_kernel (24), hip_fill_kernel (36), rocclr copy (169) and fill (55) blits. 6dadb250 gfx1100: 2276 / 39, the same list without hip_fill_kernel (2312 - 2276 = 36 = the fills); gfx942 49f57b12 had 2324 / 40 including hip_fill_kernel.
4. Setup times: fp32 compile 27.5 min (see 2.), fp16 compile under 2 min, cached load 1-100 s depending on host load (6dadb250: 80 s / 105 s / 1.2 s).

### SIMPL: harness incidents (no effect on the results above)

- First fp32 attempt (logs/simpl_fp32_firstattempt.run.txt, logs/simpl_node_fp32_firstattempt.log): pub_capture.py's 900 s wait for the node expired while MIGraphX was still compiling (27.5 min under load), so all 12 frames were published before the node subscribed: "NO OUTPUT" for every frame, no node fault. The node finished compiling and wrote the fp32 program; the wait was raised to 3300 s and the run repeated (results above, from the cached program).
- One fp16 attempt overlapped an fp32 AMD-log run in the same ROS domain: its capture script took the other node's parameter service as its own and both captures received each other's frames (frame 11 answered [1,2,1,2,2]). Both outputs were discarded; the interrupted fp16 process still finished compiling the fp16 program (logs/simpl_node_fp16_compile_orphan.log), and fp16 and the AMD-log run were then repeated one after the other. Only sequential runs are reported.

`failed to set the handler`: 0 in simpl/node_fp32.log, node_fp32_run1.log, node_fp16.log, the amdlog summary, and both incident logs. No stall in any valid run: every frame answered within 1 s of publication.

Verdict: PASS (fp32 matches CPU ORT to 4.9e-6 / 1.2e-4 m over 60 objects in two runs, fp16 within fp16 tolerance with 2 borderline threshold agents; no defect).

## Housekeeping

Deleted: every .mxr / .mxr.key created under models/ (vlp-16 fp32/fp16, calibration_status_classifier fp32/fp16, simpl fp32/fp16), the dumped SIMPL node inputs (dump_fp32, dump_fp32_run1, dump_fp16), the replica tensors, the A/B raw outputs and CPU raw arrays, the CMake build tree (the simpl_harness binary kept as simpl/harness/simpl_harness.bin), the apollo reference CNN arrays and ros_log. Kept: scripts, param copies, synthetic clouds, capture npz/json, compare outputs, node logs, kernel summaries, the A/B driver source and binary (simpl/ab/). No node or capture process from this section is running (checked by pattern for d_misc, /s85/ and the three node executables). Nothing under $J/env, $J/w or $J/moat was written. Directory size after cleanup: 6.8M (du -sh).

## Summary

| node | verdict | key numbers (c8e5850f + 139e197, gfx1100) | 6dadb250 gfx1100 (18726d6) | handler errors | stall |
|---|---|---|---|---|---|
| lidar_apollo_instance_segmentation vlp-16 | PASS | fp32: 5/5 clusters x 3 frames (+2 cached), identical point sets, prob 3.2e-8, heading 9.95e-8; fp16 1.53e-4 / 6.55e-4 | identical numbers | 0 (3 logs) | none |
| calibration_status_classifier sample_102 | PASS | fp32 5.515586/-5.524429 and -5.167243/5.186143 (max diff vs CPU 0.025); fp16 5.515625/-5.523438 and -5.164062/5.187500 (max 0.028); same decisions | fp32 5.515584/-5.524428 (2e-6, fresh-compile config); fp16 miscal logit 5.183594 (one fp16 ulp; reduce_mean now FP32 per 139e197) | 0 (4 logs + amdlog) | none |
| simpl_prediction | PASS | fp32 161/161, conf 4.8e-6, 1.0e-4 m (run 2: 4.9e-6, 1.2e-4 m); fp16 161/161 with 2 borderline threshold agents, conf 1.65e-2, 0.27 m mode-matched | fp32 4.6e-6, 8.2e-5 m; fp16 162/161 (1 agent), 9.8e-3, 0.21 m | 0 (6 logs + amdlog) | none |

No defect found in these three nodes. Observations for the caller: (1) on SIMPL the 139e197 FP32 normalization statistics do not improve fp16 agreement with the fp32 reference (offline A/B: max score diff 0.0099 without the exclusion vs 0.017-0.026 with it, medians equal), and MIGraphX compile-to-compile spread on this shared host is of the same size (0.0095); (2) the SIMPL fp32 program compiled this time is not bit-reproducible run to run (2e-5 m) and has 36 extra hip_fill_kernel launches, likely a different compile-time kernel choice under heavy host load.
