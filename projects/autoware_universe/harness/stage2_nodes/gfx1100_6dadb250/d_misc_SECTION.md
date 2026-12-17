# Section d_misc: lidar_apollo_instance_segmentation, calibration_status_classifier, simpl_prediction (Radeon Pro W7800 gfx1100, ROS_DOMAIN_ID 85)

Fork moat-port 6dadb250, ws_h (Release, -DAUTOWARE_HIP=ON), underlay autoware_cuda 18726d6, cuda_blackboard 2a121244, MIGraphX 2.19.0, HIP_VISIBLE_DEVICES=3. Directory D=$J/au/d_misc (J = the real job path, no alias). Scratch model dir $D/models/<pkg>/ holds symlinks to the HF onnx files, so every compiled program (.gfx1100.<prec>.mxr) landed there. Method and scripts copied from the gfx942 run (harness/stage2_nodes/c_tf_apollo_frnet and d_calib_simpl_misc); only paths, the ROS domain (83/84 -> 85), topic prefix (/s83 -> /s85) and timeouts were changed.

## 9. autoware_lidar_apollo_instance_segmentation (vlp-16) -- PASS

Scripts: $D/ap/scripts/ (env.sh, ap_run.sh, ap_pubcap.py, tf_pubcap.py (imported for make_msg), tf_gen_cloud.py, ap_reference.py, ap_compare.py). ap_run.sh no longer pipes through logfilter.awk (not in the copied harness); the node log is kept whole (20 lines).

Commands (ap/scripts/env.sh sourced):

    ros2 launch autoware_lidar_apollo_instance_segmentation lidar_apollo_instance_segmentation.launch.xml model:=model_16 data_path:=$D/models precision:=<fp32|fp16> input/pointcloud:=/s85/ap_points output/objects:=/s85/ap_objects
    /usr/bin/python3 ap/scripts/tf_gen_cloud.py ap/tf_data          # ground 1 point/pillar: frame 0 = 24520 points, frame 1 = 35771 (same as gfx942)
    /usr/bin/python3 ap/scripts/ap_pubcap.py ap/tf_data logs/ap_<tag>.npz 0,1,0
    $FLEET_VENV/bin/python -I ap/scripts/ap_reference.py models/lidar_apollo_instance_segmentation/vlp-16.onnx ap/tf_data ap/tf_data/ap_ref.npz 0,1
    $FLEET_VENV/bin/python -I ap/scripts/ap_compare.py ap/tf_data/ap_ref.npz logs/ap_<tag>.npz 0,1,0

Parameters: shipped config/vlp-16.param.yaml; changed only data_path, precision (launch arg, shipped default fp32) and topic remaps.

Reference: full CPU reference (numpy FeatureGenerator + CPU ONNX Runtime 1.32 + Python Cluster2D), identical script to gfx942. The reference itself reproduces the gfx942 cluster list (5 CARs per frame, same point counts 1030/827/1105/1140/1174 and 1039/813/1101/1146/1184).

| run | frames | clusters node / ref | label mismatch | cluster point sets | pose xyz diff | existence_probability max diff | heading max diff | handler errors |
|---|---|---|---|---|---|---|---|---|
| fp32 (fresh compile) | 0,1,0 | 5/5 each | 0 | identical (max pt diff 0) | 0 | 3.2e-8 | 9.95e-8 | 0 |
| fp32 cached .mxr | 0,1 | 5/5 each | 0 | identical | 0 | 3.2e-8 | 9.95e-8 | 0 |
| fp16 (fresh compile) | 0,1,0 | 5/5 each | 0 | identical | 0 | 1.53e-4 | 6.55e-4 | 0 |

gfx942 (49f57b12): fp32 3.2e-8 / 1.0e-7, fp16 1.5e-4 / 5.5e-4, identical cluster sets. gfx1100 matches to the same order. The cached fp32 run differs from the fresh fp32 run by at most 6e-8 in score/heading (sub-ulp level, not bit-identical; the gfx942 record only says "identical result" against the reference).

Compile: fp32 setup compile, subscriber present 31 s after launch (gfx942 26 s); fp16 31 s (gfx942 20 s); cached load 1 s ("Loading engine", "Program was compiled for: migraphx 2.19.0..."). Every frame answered within 0.1 s; no stall. `failed to set the handler`: 0 in every node log.

Kernel evidence (AMD_LOG_LEVEL=3, cached fp32 program, 2 frames, logs/ap_fp32amd.amdlog.summary): 40 mlir_convolution_broadcast_add_relu, 25 __amd_rocclr_copyBuffer, 10 mlir_convolution_reshape_transpose_reshape, 8 noop_add_relu_concat_noop_kernel, 4 hip_fill_kernel, 2 layout_kernel, 2 add_kernel: the same MIGraphX kernel list and counts as gfx942 (plus 4 hip_fill_kernel). That run's clusters also match the reference (identical point sets).

Verdict: PASS on gfx1100 (fp32 exact cluster match vs CPU reference, 3 frames + 2 cached; fp16 agrees within 1.5e-4 / 6.6e-4). Same result as gfx942 49f57b12.

## 7. autoware_calibration_status_classifier (sample_102) -- PASS

Scripts: $D/calib/ (run.sh, params_fp32.yaml, params_fp16.yaml, pub_capture.py, np_preproc_ref.py, cpu_ref.py). Changes vs the gfx942 copies: paths (job, onnx_path -> $D/models/calib/calibration_status_classifier.onnx symlink, sample dir $J/w/ws_h/src/sensing/autoware_calibration_status_classifier/test/data/sample_102), ROS_DOMAIN_ID 85, ROS_LOG_DIR in $D, timeouts 1200 -> 2400 s. Parameters identical to gfx942 (package param + HF ml_package param; trt_precision fp32 / fp16 (shipped); prerequisite checks disabled; ego_box zeros).

Commands:

    calib/run.sh <fp32|fp16> <calibrated|miscalibrated> [amdlog]
      = ros2 run autoware_calibration_status_classifier calibration_status_classifier_node --ros-args --params-file calib/params_<prec>.yaml
        + /usr/bin/python3 calib/pub_capture.py <sample_102> <which> calib/result_<prec>_<which>.json 2250
    $FLEET_VENV/bin/python -I calib/np_preproc_ref.py models/calib/calibration_status_classifier.onnx <sample_102> calib/np_ref.json

Reference: numpy replica of undistort_image_kernel + project_points_kernel + dilate_kernel, then CPU ONNX Runtime fp32. It reproduces the gfx942 reference exactly: calibrated 5.508576 / -5.517432 (86665 points), miscalibrated -5.191818 / 5.210764 (86589 points); vs the recorded input_data tensors the same RGB-exact / depth-intensity differences (340012 / 274445 pixels) as recorded on gfx942.

| run | node GPU calib / miscal (gfx1100) | CPU ORT on numpy-replica input | max abs diff | points node / numpy | decision | gfx942 49f57b12 node |
|---|---|---|---|---|---|---|
| fp32 calibrated | 5.515584 / -5.524428 | 5.508576 / -5.517432 | 0.0070 | 86665 / 86665 | valid, match | 5.515583 / -5.524428 |
| fp32 miscalibrated | -5.167243 / 5.186143 | -5.191818 / 5.210764 | 0.0246 | 86589 / 86589 | invalid, match | -5.167243 / 5.186143 |
| fp16 calibrated | 5.515625 / -5.523438 | 5.508576 / -5.517432 | 0.0070 | 86665 | valid, match | 5.511719 / -5.519531 |
| fp16 miscalibrated | -5.164062 / 5.183594 | -5.191818 / 5.210764 | 0.0278 | 86589 | invalid, match | -5.160156 / 5.183594 |

fp32 GPU logits equal the gfx942 GPU logits to 1e-6. fp16 differs from fp32 GPU by at most 0.0032 (gfx942 0.008). 3 identical /diagnostics results per run (12 inferences + 3 in the amdlog run). Per-frame preprocessing 4.5-7.6 ms, inference about 31-34 ms (fp32).

Kernel evidence (AMD_LOG_LEVEL=3, fp32 calibrated, cached program, calib/node_fp32_calibrated.amdlog.summary): the package's HIP kernels undistort_image_kernel, project_points_kernel, dilate_kernel (3 launches each, one per inference), hip_fill_kernel (3), and the MIGraphX program (27 mlir_convolution_broadcast_add_relu, 21 mlir_convolution_broadcast_add_add_relu, 12 mlir_convolution, 3 each pooling_kernel / mlir_reshape_dot_add / layout_kernel / add_add_relu_mul_reduce_sum_kernel) plus rocclr copy/fill blits. Same list and counts as gfx942. Result of that run: 5.515584 / -5.524428, unchanged.

`failed to set the handler`: 0 in all 4 node logs (and 0 in the amdlog summary). No stall: every run captured its 3 results.

Programs compiled into the scratch dir: calibration_status_classifier.gfx1100.fp32.mxr (45 MB) and .fp16.mxr (23 MB).

Verdict: PASS (same decisions in all 4 runs, logits within 0.6 % relative of the CPU reference, fp32 identical to gfx942).

## 8. autoware_simpl_prediction -- PASS

Scripts: $D/simpl/ (run.sh, run_dump.sh, params_fp32.yaml, params_fp16.yaml, gen_inputs.py, poses.py, pub_capture.py, cpu_compare.py, matched_compare.py, raw_compare.py, shim/dumpshim.c, harness/). Changes vs the gfx942 copies: paths, ROS_DOMAIN_ID 85, ROS_LOG_DIR in $D, node timeout 2400 s; harness/CMakeLists.txt gained `project(... C CXX)` + `find_package(MPI COMPONENTS C)` because the PCL/VTK config pulled by autoware_test_utils otherwise fails at generate time on this host ("The link interface of target VTK::mpi contains: MPI::MPI_C but the target was not found"). Only the simpl_harness target was built (system g++ 13, make -j4); simpl_infer (the offline MIGraphX isolation driver) was not rebuilt or rerun.

Inputs (same as gfx942): map = autoware_test_utils test_map/lanelet2_map.osm through make_map_bin_msg (`simpl/build/simpl_harness make_map <osm> simpl/map_bin.ser`), static ego Odometry, 12 TrackedObjects frames with 5 agents (`gen_inputs.py simpl/in`, `poses.py simpl 12`). Offline replica tensors and the agent id order: `simpl_harness tensors map_bin.ser in/odom.ser in 12 tensors`.

Shim: `/usr/bin/gcc -shared -fPIC -O2 -o simpl/shim/libdumpshim.so simpl/shim/dumpshim.c -ldl`; run_dump.sh runs the node with LD_PRELOAD=<shim> DUMP_DIR=simpl/dump, which writes the host buffers of the 19200 / 48000 / 2450000-byte H2D hipMemcpyAsync calls (actor / lane / rpe) per frame. The ids files from tensors/ were copied next to the dumps (cpu_compare.py reads `<dumpdir>/frame_k_ids.txt`); the actor tensors of node and replica are identical, so the agent order is the same.

Commands:

    simpl/run_dump.sh <fp32|fp16>
      = LD_PRELOAD=... ros2 run autoware_simpl_prediction autoware_simpl_prediction_exe --ros-args --params-file simpl/params_<prec>.yaml
        + /usr/bin/python3 simpl/pub_capture.py simpl simpl/node_out_<prec>.json
    $FLEET_VENV/bin/python -I simpl/cpu_compare.py simpl models/simpl/simpl.onnx node_out_<prec>.json 12 dump_<prec>
    $FLEET_VENV/bin/python -I simpl/matched_compare.py simpl models/simpl/simpl.onnx node_out_fp16.json dump_fp16 12

Parameters: package config/simpl.param.yaml with onnx_path / engine_path -> $D/models/simpl/simpl.onnx (symlink) / simpl.engine, build_only false, precision fp32 (shipped default) and fp16. Nothing else changed.

Reference: CPU ONNX Runtime 1.32 fp32 on the node's own captured input tensors + the PostProcessor logic in numpy.

| run | paths node / CPU | path-count mismatch | max conf diff | max waypoint diff (m) | mode order | gfx942 49f57b12 |
|---|---|---|---|---|---|---|
| fp32 vs CPU ORT on node inputs | 161 / 161 | 0 | 4.6e-6 | 8.2e-5 | identical | 161/161, 0, 6.3e-6, 1.2e-4 |
| fp16 vs CPU ORT (fp32) on node inputs | 162 / 161 | 1 (CPU score 0.1498 vs threshold 0.15; fp16 keeps it) | 9.8e-3 (mode-matched) | 0.21 mode-matched (median 0.025, p99 0.18) | 2 swaps of near-tied modes | 160/161 (CPU 0.1514), 5.1e-3, 0.27 (median 0.021, p99 0.16), 2 swaps |

All 12 frames answered in both runs (60 PredictedObjects each), no stall. The unmatched positional compare for fp16 reports 14.3 m only because of the one extra low-score path / mode swap shifting the pairing; the mode-matched numbers are the meaningful ones, as on gfx942.

Input determinism: node lane/rpe tensors differ from the offline replica by 3024 lane values (and 166343 rpe values) in every frame, the same 3024 as on gfx942 (upstream CPU order dependence in LaneletConverter / break_polylines, noted there; not a port defect). On this host the node inputs were bit-identical between the fp32 and fp16 processes (actor, lane, rpe, all 12 frames), and a third fp32 process (AMD log run) gave output bit-identical to the first fp32 run (same path counts, max diff 0).

Kernel evidence (AMD_LOG_LEVEL=3, cached fp32 program, 12 inferences, simpl/node_fp32_amdlog.amdlog.summary): 2276 launches, 39 distinct: mlir_squeeze_convolution (288), mlir_dot (288), fused layernorm/relu kernels (276 and others), fused attention mlir_reshape_transpose_slice_transpose_squeeze_dot_..._exp_..._div_dot (48), mlir_squeeze_dot_add_relu (48), concat_kernel (72), resize (36), reduce_max_kernel (24), rocclr copy (169) and fill (55) blits. gfx942 recorded 2324 launches / 40 distinct including hip_fill_kernel; no hip_fill_kernel appears here (the clears show up as rocclr fill blits instead). The output of this run is unchanged, so this is not a defect.

`failed to set the handler`: 0 in node_fp32.log, node_fp16.log and the amdlog summary. Setup (compile) time to spinning node: fp32 80 s, fp16 105 s, cached 1.2 s.

Verdict: PASS (fp32 matches CPU ORT to 4.6e-6 / 8.2e-5 m over 60 objects, fp16 within fp16 tolerance; same picture as gfx942).

## Housekeeping

Deleted: every .mxr / .mxr.key created under models/ (vlp-16 fp32/fp16, calibration_status_classifier fp32/fp16, simpl fp32/fp16), the dumped SIMPL node inputs (dump_fp32, dump_fp16), the replica tensors, the CMake build tree (the simpl_harness binary kept as simpl/harness/simpl_harness.bin), the apollo reference CNN output arrays (ap_ref_cnn_*.npy, regenerable) and ros_log. Kept: scripts, param copies, synthetic clouds, capture npz/json, compare outputs, node logs, kernel summaries. No node process from this section is running (checked with pgrep for d_misc / s85 / the three node names). Nothing under $J/env, $J/w or $J/moat was written. Directory size after cleanup: 6.2M (du -sh).

## Summary

| node | verdict | key numbers (gfx1100) | gfx942 49f57b12 | handler errors | stall |
|---|---|---|---|---|---|
| lidar_apollo_instance_segmentation vlp-16 | PASS | fp32: 5/5 clusters x 3 frames, identical point sets, prob 3.2e-8, heading 1.0e-7; fp16 1.5e-4 / 6.6e-4 | 3.2e-8 / 1.0e-7; fp16 1.5e-4 / 5.5e-4 | 0 | none |
| calibration_status_classifier sample_102 | PASS | fp32 5.515584/-5.524428 and -5.167243/5.186143 (max diff vs CPU 0.025); fp16 max diff 0.028; same decisions | fp32 identical to 1e-6; fp16 0.032 | 0 | none |
| simpl_prediction | PASS | fp32 161/161 paths, conf 4.6e-6, 8.2e-5 m; fp16 162/161 (threshold case), conf 9.8e-3, 0.21 m mode-matched | 6.3e-6, 1.2e-4 m; fp16 160/161, 0.27 m | 0 | none |

No defect found in these three nodes on gfx1100.
