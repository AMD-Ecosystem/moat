# autoware_lidar_transfusion on gfx1100 (W7800), c8e5850f over autoware_cuda 139e197 (ROS_DOMAIN_ID 83)

Directory D = $J/au/tf. Scripts in D/scripts, copied from harness/stage2_nodes/c_tf_apollo_frnet/scripts (gfx942) with paths changed: env.sh (env.sh + ws_h, ROS_DOMAIN_ID=83, HOME=$J/env, ROS_LOG_DIR and ROS_HOME under D, ulimit -c 0), tf_run.sh (rewritten: no logfilter.awk, which the harness does not carry; mawk -W interactive for timestamps; a 30 s CPU sampler of the node; launch timeout 7000 s), tf_pubcap.py (only change: the per-frame wait is FRAME_WAIT from the environment instead of a fixed 900 s), tf_gen_cloud.py, tf_reference.py, tf_compare.py, tf_fp32_cap2.param.yaml, tf_fp16_cap2.param.yaml unchanged.

Scratch model dir D/models/lidar_transfusion: symlink to $J/env/models/hf/lidar_transfusion/transfusion.onnx, copies of the HF transfusion_ml_package.param.yaml (shipped voxels_num [5000, 30000, 60000], identical to tf_ml_opt30000.param.yaml) and detection_class_remapper.param.yaml. Every .mxr and .mxr.key deleted before each run.

Parameters vs the shipped config/transfusion.param.yaml (diff checked): trt_precision fp16 -> fp32 (fp32 runs; fp16 run keeps fp16), cloud_capacity 2000000 -> 100002, densification_num_past_frames 1 -> 0. Nothing else.

Commands (env from scripts/env.sh):

    /usr/bin/python3 scripts/tf_gen_cloud.py tf_data 100001 2
    $FLEET_VENV/bin/python -I scripts/tf_reference.py models/lidar_transfusion/transfusion.onnx tf_data tf_data/ref_pad2.json 0,1,2 pad2_frame 1
    rm -f models/lidar_transfusion/*.mxr models/lidar_transfusion/*.mxr.key
    FRAME_WAIT=2400 scripts/tf_run.sh <tag> $D/scripts/tf_fp32_cap2.param.yaml 0,1     # or tf_fp16_cap2.param.yaml
    /usr/bin/python3 scripts/tf_compare.py tf_data/ref_pad2.json tf_data/cars.json logs/tf_<tag>.json

which launches `ros2 launch autoware_lidar_transfusion lidar_transfusion.launch.xml log_level:=debug data_path:=$D/models model_param_path:=<param> ml_package_param_path:=$D/models/lidar_transfusion/transfusion_ml_package.param.yaml input/pointcloud:=/s83/points output/objects:=/s83/objects`.

Input: tf_gen_cloud.py regenerated deterministically here: cloud 0 43644 points / 19352 real pillars, cloud 1 66177 / 30596, cloud 2 93653 / 44348 (identical counts to gfx942 and 6dadb250), each padded to 100001 points at x = 150 m. Reference (CPU ORT 1.32): cloud 0 voxels 19353, 4 objects; cloud 1 30597, 5; cloud 2 44349, 5 (4/5/5, as on gfx942 and at 6dadb250).

## Host conditions

The W7800 and the CPU are shared with the other validation agents of this job (stage-2 colcon tests compiling MIGraphX programs, yolox, traffic light, StreamPETR, SIMPL nodes); load average 75-83 on 64 cores during the runs. MIGraphX compiles are CPU-heavy (tuning), so compile times here are not comparable to 6dadb250's, which ran on a quieter host.

## Results, fp32 (4 runs, every program deleted before each run, clouds 0 then 1)

Reference tf_data/ref_pad2.json (numpy voxelization + CPU ORT 1.32 + upstream postprocess and class remapper). tf_compare.py max |d| over matched objects, per cloud:

| run | objects (cloud 0 / 1) | missing / extra | label mismatch | score | xy (m) | z (m) | dims (m) | yaw (rad) | frame wait (s), cloud 0 / 1 | handler lines |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32_1 | 4 / 5 | 0 / 0 | 0 | 9.2e-4 / 1.8e-6 | 6.1e-4 / 1.2e-5 | 1.1e-3 / 3.9e-6 | 1.9e-3 / 7.2e-6 | 2.6e-3 / 9.6e-6 | 25.0 / 33.6 | 0 |
| fp32_2 | 4 / 5 | 0 / 0 | 0 | 3.7e-6 / 1.4e-6 | 1.1e-5 / 1.2e-5 | 2.7e-6 / 3.8e-6 | 8.1e-6 / 7.2e-6 | 6.4e-6 / 1.1e-5 | 1024.0 / 585.2 | 0 |
| fp32_3 | 4 / 5 | 0 / 0 | 0 | 4.1e-6 / 1.6e-6 | 1.1e-5 / 1.2e-5 | 2.5e-6 / 3.9e-6 | 9.5e-6 / 7.2e-6 | 6.7e-6 / 1.1e-5 | 29.3 / 29.0 | 0 |
| fp32_4 | 4 / 5 | 0 / 0 | 0 | 2.0e-4 / 5.8e-5 | 3.2e-4 / 7.1e-4 | 1.1e-4 / 1.2e-4 | 5.5e-4 / 5.8e-4 | 8.9e-4 / 1.5e-3 | 1098.8 / 1894.4 | 0 |
| **all 4** | **4 / 5 in all 8 outputs** | 0 / 0 | 0 | **9.2e-4** | **7.1e-4** | **1.1e-3** | **1.9e-3** | 2.6e-3 | | **0** |
| 6dadb250 (gfx1100) | 4 / 5, 4 of 4 runs | 0 / 0 | 0 | 2.4e-4 | 3.6e-4 | 7.8e-4 | 1.2e-3 | (not given) | 65.8 / 73.3 (run 1), then 23.6-28.6 | 0 |

All labels CAR, equal to the reference. Cloud 1 finds all 5 synthetic cars (centres within 0.25 m); cloud 0 4 of 5 (the car at (6, -8) is not selected, in node and reference alike), as on gfx942 and at 6dadb250. Logs: logs/tf_fp32_<n>.{node,cap,cpu}.txt and .json; ROS logs in ros_log/.

Voxel counts per frame (node debug log): 19353 then 30597 in every run, the reference's counts. Each run compiled 3 programs: the setup program (opt 30000) and one per runtime shape; the setup program was saved to transfusion.gfx1100.fp32.mxr (212 MB; key lists target gfx1100, precision fp32, the 5000/30000/60000 profile).

### Differences from 6dadb250, explained

- **Accuracy: max |d| is 9.2e-4 score / 1.9e-3 m dims here vs 2.4e-4 / 1.2e-3 at 6dadb250; same counts, labels and boxes.** Two of the four runs (fp32_2, fp32_3) match the reference to the 1e-5 level, two (fp32_1 cloud 0, fp32_4) to 1e-3. This is the known random shuffle offset (gfx942 SECTION 6.1/6.2): with cloud_capacity N+1 the node's shufflePoints_kernel drops one source slot chosen by a time-seeded std::rand offset; when that slot holds a real point (44% of the 100001-point cloud for cloud 0, 66% for cloud 1) that pillar's features change. Checked on the CPU reference alone (scripts/drop_variants.py + tf_reference.py + scripts/ref_vs_ref.py, tf_drop/ref.json): dropping one random point from cloud 0 moves the reference's own outputs by score 2.3e-5 to 1.0e-2, xy 1.1e-5 to 4.1e-3 m, dims 1.5e-5 to 6.7e-3 m (8 variants: 4 car points, 4 ground points; still 4 objects, same labels). Every node difference here lies inside that band, so the larger max is which point the offset dropped in these particular runs, not a numerical change. The fp32 path is untouched by 139e197 (its change applies to fp16 only) and c8e5850f does not touch transfusion.
- **Frame waits: 25-34 s in runs 1 and 3 (in line with 6dadb250's 23.6-28.6 s), but 585-1894 s in runs 2 and 4, and the setup compile took 15 min in run 2 (30-110 s in the other fp32 runs, 165 s for fp16).** The node was busy the whole time, not stalled: the 30 s CPU samples (logs/tf_fp32_<n>.cpu.txt) show it using 13-52 cores during these compiles, with idle stretches of a few minutes at 1 core, and every frame was eventually answered with correct boxes and 0 handler lines. The host was shared with the other agents of this job (load average 34-118 on 64 cores; 1.9% idle CPU and full swap seen at 06:32), and the slow compiles also did far more CPU work (run 2 ~ 40 cores x 8 min for the setup program vs ~ 13 cores x 30 s in run 3), so contention alone (oversubscription) does not account for it; the cause was not identified (no ptrace on this host, ptrace_scope 1, so no stacks). Not seen at 6dadb250, which ran without the other agents. It is a compile-time observation on a shared host, not a numerical or hang defect; it is the per-new-shape compile the README already describes, made longer.
- **An earlier attempt of run 1 (logs/old/tf_fp32_1a.*) is not counted.** It used the gfx942 harness's 900 s per-frame limit: cloud 0 answered (4 objects after 223.9 s); cloud 1 (30597 voxels) was still compiling when the 900 s limit expired (node log: "Generated input voxels: 30597" at 05:20:31, then nothing until SIGINT at 05:35:35; at 05:32, 12 min into that compile, the node's lifetime-average CPU was 10.4 cores, so it was working, not idle). Its stdout/stderr log was lost (mawk block-buffered the pipe and the wrapper was killed), so its handler count is known only from the ROS log (0). The pubcap per-frame limit was then raised to 2400 s (FRAME_WAIT) and run 1 repeated from a clean scratch dir.

## Result, fp16 (shipped precision, 1 run, program deleted before the run, clouds 0 then 1)

Same command with tf_fp16_cap2.param.yaml (trt_precision fp16, otherwise identical); same fp32 CPU reference.

- .mxr.key of the compiled program: `precision fp16` and **`fp16-excluded reduce_mean`**, i.e. the 139e197 underlay kept the normalization statistics in fp32. transfusion.onnx has 6 ReduceMean nodes (onnx check here), all in the 3 decomposed LayerNorms of the decoder (`/pts_bbox_head/decoder.0/norms.{0,1,2}/ReduceMean` = mean, `ReduceMean_1` = variance from a Pow); no LayerNormalization node. Only `reduce_mean` is excluded because the decomposition uses Pow/Sqrt/Div, not MIGraphX `sqdiff`/`rsqrt`, so the squared deviation and the sqrt stay fp16. The node log has no line naming the exclusion (the underlay does not log it at this level); the key is the evidence.
- Frames: cloud 0 5 objects after 609.8 s (runtime compile of 19353 voxels, same slow-compile pattern as above), cloud 1 5 objects after 32.1 s. Handler lines: 0.

| | cloud 0 | cloud 1 |
|---|---|---|
| objects node / ref | 5 / 4 (1 extra) | 5 / 5 |
| label mismatch | 0 | 0 |
| max \|d\| score (matched) | 3.3e-2 | 3.7e-2 |
| xy (m) | 7.7e-2 | 4.0e-2 |
| z (m) | 2.6e-2 | 2.2e-2 |
| dims (m) | 4.5e-2 | 5.3e-2 |
| yaw (rad) | 0.116 | 1.1e-2 |

The extra cloud 0 object is the fifth synthetic car at (6.00, -8.04), score 0.6196: a true positive that fp32 and the reference miss (score near the selection boundary), all labels CAR.

Earlier transfusion fp16 record (notes.md / gfx942 SECTION 6.2, MI300X at 49f57b12 over autoware_cuda 78e40fa, which quantized the whole model to fp16, statistics included; clouds 0, 1, 2): cloud 0 5 objects, the fifth car at (6.00, -8.04) score 0.618; cloud 2 one CAR/TRUCK flip at the remap-area boundary; matched within score 3.8e-2, xy 7.7e-2 m, dims 5.3e-2 m, yaw 0.11 rad. There is no fp16 transfusion record from the 6dadb250 gfx1100 validation (it ran fp32 only) or from any other platform. Comparison: the same extra true positive with nearly the same score (0.6196 vs 0.618), and the same max errors to two digits (score 3.7e-2 vs 3.8e-2, xy 7.7e-2 vs 7.7e-2, dims 5.3e-2 vs 5.3e-2, yaw 0.116 vs 0.11). Keeping the 6 ReduceMean in fp32 therefore made no visible difference to transfusion's fp16 output at this tolerance; the fp16 error is dominated by the rest of the network (backbone and head convolutions), not by the decoder LayerNorm statistics, whose inputs here are well inside fp16 range. Cloud 2 was not sent (the task asked for clouds 0 and 1), so the CAR/TRUCK flip is not re-tested.

## Verdict

**PASS**: 4 of 4 fp32 runs answer both clouds with the reference's counts and labels (max |d| score 9.2e-4, xy 7.1e-4 m, z 1.1e-3 m, dims 1.9e-3 m, all within the one-dropped-point band of the reference itself); fp16 agrees within fp16 tolerance, unchanged from the earlier fp16 record, with fp16-excluded reduce_mean in effect; 0 handler-error lines in all 5 node logs (and in the ROS log of the discarded attempt). Observation, not a defect verdict: runtime MIGraphX compiles took 10-31 min instead of ~30 s in 3 of the 5 counted runs on this shared host, node busy throughout.

## Housekeeping

Deleted: every .mxr/.mxr.key created (fp32 and fp16), the generated clouds (tf_data/*frame_*.npy, regenerable with tf_gen_cloud.py) and the drop-variant clouds and raw reference dumps in tf_drop. Kept: scripts/, logs/ (node, capture, CPU sample, json), ros_log/, tf_data/{ref_pad2.json,cars.json,ref_raw_*.npz}, tf_drop/ref.json. No process of this section left running (checked by pattern transfusion_node.*s83 / tf_pubcap / tf_run.sh). Side effect not of this section's making: HOME=$J/env (as COMMON.md prescribes) makes comgr write its code-object cache to $J/env/.cache/comgr (17 MB, shared by all agents, created 05:13 before this section started); left in place.
