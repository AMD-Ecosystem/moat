# d_s1: stage 1 (lidar preprocessing) checks at c8e5850f on MI300X (gfx942), ROS_DOMAIN_ID 84

Fork `moat-port` c8e5850f, ws_h Release `-DAUTOWARE_HIP=ON` gfx942 (`$J/w/ws_h/install`), underlay autoware_cuda `moat-fix-14` 139e1970 + cuda_blackboard 2a121244, ROCm 10.2 SDK, MIGraphX 2.19.0, HIP_VISIBLE_DEVICES=6 (kept as set by the dispatcher). Every GPU process under `ulimit -c 0` and `timeout`. AMD_SERIALIZE_KERNEL and HSA_ENABLE_INTERRUPT were never set. Other agents shared the GPU concurrently. All paths below are relative to `$J/w/s2nodes/d_s1` (`$J` = the job directory). ROS logs went to `ros_log/` in this directory (ROS_LOG_DIR), not under `$J/env`.

Comparison column: the 6dadb250 gfx942 validation (notes.md "Validation 2026-12-17 ... val4", sections Tests, Stage 1 node references, Component container). None of the stage 1 sources changed in 6dadb250..c8e5850f (StreamPETR and a README only). The underlay move 18726d6 -> 139e197 touches `autoware_tensorrt_common`'s MIGraphX fp16 normalization rule only; the only MIGraphX model in this section (CenterPoint in p9) runs fp32, so no stage 1 result is expected to move.

## Setup

- Probes: `np/` = copy of `harness/node_probes` (probe scripts unchanged). `np/run.sh` is the copy of `run.sh` adapted to this run: it sources `env/env.sh`, the underlay `env/aw_ws/install` and `w/ws_h/install` (instead of `ws_fc`/`ws_s1`), sets ROS_DOMAIN_ID, HOME=$AW_HOME, ROS_LOG_DIR to this directory, and passes the first argument through as the probes' `--variant` label (which only names output and log files); timeout 1800 s (was 900). Usage: `np/run.sh <tag> <probe.py> 84 [probe args]`.
- Driver `probes_s1.sh` (tag `val5`, default AMD_LOG_LEVEL) ran p1..p8 and p4x x7; driver `probes_s1_l1.sh` (tag `val5L1`) repeated all of them with `AMD_LOG_LEVEL=1`, so a lost-callback line (`hsa_amd_signal_async_handler() failed to set the handler!`, a level-1 message) would actually be printed. Note: the first `probes_s1.sh` pass passed p45/p7's extra arguments before the domain id by mistake (argparse rc 2, no node started); those four were rerun by hand with the right order (`np/run.sh val5 p45_polar.py 84 --filter noise|outlier`, `np/run.sh val5 p7_container.py 84 --order pre_first|gs_first`).
- Ground-segmentation scenes for p6/p7: `gs_build/gs_fixed dump <seed> np/out/gs/scene_<seed>.bin` for seeds 7, 11, 23 (163,196 points each), from the harness build below.
- Probe results: summary lines in `logs/probe_*.log` (val5) and `logs/l1_*.log` (val5L1); node logs in `np/logs/`; captured outputs in `np/out/`.

## 1. Stage 1 node references (harness/node_probes p1..p8, p4x)

Two full passes, identical results: `val5` (default AMD_LOG_LEVEL) and `val5L1` (AMD_LOG_LEVEL=1). The val5L1 p2 output is byte-identical to the val5 one in every case (vx0, vx10, vx0_again). Handler errors (`failed to set the handler`): 0 in every node log of both passes (19 val5L1 logs, 20 val5 logs). The only level-1 lines in the val5L1 logs are 28 `rocdevice.cpp:2405 VMEM alloc: pool (selected)=...` lines (an informational memory-pool message, one or two per process).

- p1 voxel downsample (`np/run.sh val5 p1_voxel.py 84`): 32x16x8 grid 4096 of 4096 voxels, max centroid error 4.77e-7 (both reps); 40x25x8 grid 19,713 outputs = the upstream radix `end_bit` model count (true voxels 8000); probe prints rc 1 by design. 6dadb250: same (4096/4096, 4.77e-7, 19,713). PASS.
- p2 preprocessor (`p2_preproc.py`): 56,582 / 56,586 / 56,582 of 57,600 points (vx0 / vx10 / vx0 again), 0 outputs inside the crop box. 6dadb250: 56,582 / 56,586 / 56,582. PASS.
- p3 concatenate vs upstream's CPU node (`p3_concat.py`): max |GPU - CPU| 3.81e-6 m in all three cases (60,000 points each, same order); right lidar 40 ms late at vx 5: GPU +0.2000 m, CPU +0.2000 m. 6dadb250: 3.81e-6 m, +0.200 m both. PASS.
- p4 polar noise filter vs the CPU node (`p45_polar.py --filter noise`), seeds 3/11/29: identical sets 69,382 / 69,054 / 69,187, only-gpu 0, only-cpu 0. 6dadb250: same counts. PASS.
- p5 polar outlier filter (`p45_polar.py --filter outlier`): identical sets 68,676 / 68,580 / 68,501. 6dadb250: same. PASS.
- p6 ground-segmentation node on the harness scenes (`p6_groundseg.py`): EXACT for seeds 7 (150,516 / 4,848), 11 (150,519 / 4,850), 23 (150,519 / 4,847), 0 duplicates. 6dadb250: EXACT. PASS.
- p7 component container (`p7_container.py --order pre_first|gs_first`): preprocessor first: both loads succeed, preprocessor 56,582 / 56,586 byte-identical to standalone p2, ground segmentation EXACT for 7/11/23. Ground segmentation first: the preprocessor load fails with "Failed to find class with the requested plugin name." (registered upstream issue `autoware-gs-component-preloads-preprocessor-components`; probe rc 1), ground segmentation still EXACT. 6dadb250: same. PASS (with the recorded upstream issue).
- p8 occupancy grid projective blind spot (`p8_ogm_proj.py`): wall, behind-wall and side checks PASS; last free cell centre 4.75 m, so the stale "free (2.25..5.25) all 1" assertion prints FAIL as before. Final grid: 13 cells at 99, 144 at 1, 89,843 at 50 (frames 2-4 identical; frames 0-1 differ only because the map's temporal update converges: 94/20 then 99/5 on the same cells). 6dadb250: 4.75 m, same stale FAIL; 49f57b12 record: 13 at 99, 144 at 1. PASS.
- Noise-filter SIGINT (`p4x_noise_shutdown.py --frames 3`, 7 runs per pass): val5: exit 0 in 5, segfault (exit 245) in 1 (r6), not exited 15 s after SIGINT in 1 (r3; killed by the probe). val5L1: exit 0 in 5, segfault (exit 245) in 2 (r3, r6). 14 runs total: 10 clean, 3 segfault, 1 hang at shutdown. 6dadb250: 5 clean, 1 "corrupted double-linked list" (exit 250), 1 hang. Same registered upstream bug (`autoware-cuda-noise-filter-sigint-crash`, reproduced on H100), recorded, not gated; the crash flavour varies run to run (49f57b12 also saw exit 245). No process left behind.

## 2. Component container, CenterPoint first, then the preprocessor (p9)

- CenterPoint scratch dir `cp/`: `cp/scripts` = copy of `harness/stage2_nodes/b_cp_pp/scripts` with `cp_override.param.yaml`'s `model_path` pointed at `cp/models/cp_base` (fp32, num_past_frames 0, as in the harness); `cp/models/cp_base` holds symlinks to `$J/env/models/hf/lidar_centerpoint/base/{pts_voxel_encoder,pts_backbone_neck_head}.onnx` and copies of `ml_package.param.yaml`, `detection_class_remapper.param.yaml`; `cp/data/cloud.npy` regenerated with `BEAMS=128 HRES=0.1 SENSOR_Z=2.5 $FLEET_VENV/bin/python -I cp/scripts/gen_cloud.py cp/data` (219,659 points, as in b_cp_pp).
- Command (`p9_runs.sh`): every `.mxr` under `cp/models` deleted first, `AMD_LOG_LEVEL=1`, then 3x `np/run.sh val5c<r> p9_container_gpu_first.py 84 --cp-dir cp --cp-share $J/w/ws_h/install/share/autoware_lidar_centerpoint --ref out/p2_preproc_val5.npz`. Run 1 compiled both fp32 programs fresh (`pts_voxel_encoder.gfx942.fp32.mxr`, `pts_backbone_neck_head.gfx942.fp32.mxr`, about 14 s; load 15.5 s); runs 2 and 3 loaded them (1.0 s).
- Result, 3 of 3 runs: both loads succeed; CenterPoint 2 of 2 messages, 5 objects each: CAR 0.764 (-12.00, 2.05), CAR 0.699 (10.13, 3.42), CAR 0.446 (16.14, -4.98), CAR 0.389 (5.99, -12.05), TRUCK 0.357 (-8.15, -5.97), the 5 reference boxes; preprocessor 2 of 2 (56,582 / 56,586) byte-identical to standalone p2; handler errors 0 / 0 / 0. Level-1 lines: one `VMEM alloc` info per run, and in run 1 one `hiprtcInternal.cpp:215 Failing to compile to realloc` printed during the MIGraphX compile (the compile then completes and the program runs correctly). 6dadb250: 3 of 3, same 5 boxes, 2 of 2 identical, 0 handler errors. PASS.
- The underlay's new fp16 normalization rule does not apply here (CenterPoint runs fp32 in this probe), so the identical boxes are expected.

## 3. Ground segmentation vs the CPU reference (harness/ground_segmentation)

- Build: `gs_src` = copy of the harness; `bash gs_src/make_naive.sh <src_head>/perception/autoware_ground_segmentation_cuda/src/cuda_scan_ground_segmentation/cuda_scan_ground_segmentation_filter.cu gs_build/naive.cu` (7 edited `WARP_SIZE)` sites plus the ballot shift), then `cmake gs_src -DFORK=$J/w/src_head -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx942 "-DCMAKE_PREFIX_PATH=$ROCM_SDK;$MGX;..." -DCMAKE_LIBRARY_PATH=$J/w/ws_h/install/lib` and `make`: rc 0; `GS_LIB` = `$J/w/ws_h/install/lib/libcuda_ground_segmentation_lib.so` (ldd confirms).
- `./gs_fixed 20 <seed>`: seed 7: 20 of 20 runs 0 mismatches, 0 missing, identical to run 0, hash 04516cba11e18f95 (150,516 ground / 4,848 non-ground / 7,832 box-filtered); seed 11: 20/20, hash 7cd4bb48f4483e7f; seed 23: 20/20, hash 957f6d786c501316. 6dadb250: 60/60, same three hashes. PASS.
- `./gs_naive 3 7`: 66,910 mismatches in each of 3 runs, all in the 180 odd sectors, hash 53c7d5f9646c3315 (rc 1 as designed). 6dadb250: 66,910, same hash. As expected.

## 4. Occupancy grid (harness/occupancy_grid_map)

- Build (`ogm.sh build`): colcon workspace `ws_ogm` with `src/ogm_tests` -> `ogm_src` (copy of the harness), over ws_h, `-DOGM_SRC=$J/w/src_head/perception/autoware_probabilistic_occupancy_grid_map -DCMAKE_PROJECT_INCLUDE=ogm_mpi_include.cmake` (harness-only: `enable_language(C)` + `find_package(MPI COMPONENTS C)`), Release, `-DCMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES=$J/env/deps/gtest-inc` as build_ws.sh: rc 0 in 28 s.
- `ctest --repeat until-fail:20` (`ogm.sh`, domain 84, 449 s): "83% tests passed, 1 tests failed out of 6". test_utils, costmap_unit_tests, fusion_policy_unit_tests, test_pointcloud_based_method (GPU node) and test_ogm_geometry passed 20 of 20 each; test_synchronized_grid_map_fusion_node failed on its first repetition (`IndexError: list index out of range` at `self.msg_buffer[-1]` in test_same_ogm_fusion), which is the recorded upstream publish-before-discovery race on that CPU-only node (no HIP code in the fusion node or fusion_policy), not gated. 0 handler errors. 6dadb250: "100% of 6", the race did not fire in its 20 repetitions.
- Handler check at level 1: `AMD_LOG_LEVEL=1 ctest -R 'test_pointcloud_based_method|test_ogm_geometry|test_utils' --repeat until-fail:3`: 100% of 3, 0 handler lines.
- Fusion test rate here (`ogm_extra.sh`): the upstream file alone, 40 single ctest runs: 1 passed, 39 failed. Harness-only copies in `ogm_fusion/` (never the fork): (a) `test_fusion_matched.py`, waiting until both publishers and the output subscription match: 0 of 20 (test_unknown_fusion passes each time with 1 / 99 / 50; test_same_ogm_fusion gets no output for its first publish); (b) `test_fusion_spin.py`, also spinning up to 2 s for the output: 1 of 20; (c) `test_fusion_repub.py`, republishing the same grid every 0.5 s until an output arrives: **20 of 20 pass**, every run with the expected values (same-ogm 1.0 / 99.0 / 50.0, unknown 1 / 99 / 50), the first output always arriving after the second publish (0.51 s), later ones immediately. So the node drops the first input pair after startup and the upstream test only tolerates that when discovery happens to be slow; the fused values are exact. The difference from 6dadb250 (0 failures in 20) is timing on a shared, busier host (other agents' nodes on the same host and GPU), on a CPU-only node whose source and libraries this delta did not touch (the underlay change is in `autoware_tensorrt_common`, which OGM does not use). Same class of race as the 47cbc73 gfx942 (2/40) and the gfx1100 rounds (0-1 of 40 passing). Not a port defect.

## Summary table (this run vs 6dadb250 gfx942)

| check | c8e5850f (this run) | 6dadb250 | handler errors | verdict |
|---|---|---|---|---|
| p1 voxel | 4096/4096, 4.77e-7; 19,713 (rc 1 by design) | same | 0 | PASS |
| p2 preprocessor | 56,582 / 56,586 / 56,582, 0 in crop box | same | 0 | PASS |
| p3 concatenate | 3.81e-6 m, +0.200 m both | same | 0 | PASS |
| p4 noise / p5 outlier | identical sets, 69,382/69,054/69,187 and 68,676/68,580/68,501 | same | 0 | PASS |
| p6 ground seg node | EXACT 7/11/23 | same | 0 | PASS |
| p7 container | pre first: both correct, = p2; gs first: preprocessor load fails (recorded upstream) | same | 0 | PASS |
| p8 OGM projective | 4.75 m, stale 5.25 m assertion FAIL | same | 0 | PASS |
| p4x SIGINT (7 + 7 runs) | 5 clean, 1 segv, 1 hang; 5 clean, 2 segv | 5 clean, 1 double-free abort, 1 hang | 0 | recorded upstream bug |
| p9 CP first then preprocessor | 3/3: loads ok, CP 2/2 five boxes, pre 2/2 = p2 | 3/3 same | 0 | PASS |
| gs_fixed 20 x 7/11/23 | 60/60 0 mismatches, 04516cba11e18f95 / 7cd4bb48f4483e7f / 957f6d786c501316 | same | n/a | PASS |
| gs_naive 3 7 | 66,910, 53c7d5f9646c3315 | same | n/a | as expected |
| OGM tests x20 | 5 of 6 20/20; fusion-node test failed rep 1 (race; 1/40 alone; 20/20 with a republish copy, exact values) | 100% of 6 | 0 | PASS for the port; recorded upstream race fired |

Port defects: none. Every stage 1 GPU result is identical to 6dadb250; the only differences are the run-to-run flavour of the recorded noise-filter SIGINT crash and the recorded OGM fusion-test race firing on this host.

## Cleanup

Deleted: `gs_build` (including naive.cu and binaries), `ws_ogm` (build, install, log), the 4 CenterPoint `.mxr`/`.mxr.key` files under `cp/models/cp_base`, the `gs_fixed dump` scenes, every probe output npz over 5 MB except `np/out/p2_preproc_val5.npz` (the p9 reference), `__pycache__`. Kept: scripts, logs, `cp/data/cloud.npy`, small npz/json outputs. No process started here is still running. `du -sh` of this directory at the end: see the final line.

du -sh: 18M
