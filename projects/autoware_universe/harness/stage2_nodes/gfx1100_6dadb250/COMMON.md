# Common rules for every stage-2 node runner on this host (read fully before starting)

Context: Jeff Daily asked for a validation of the Autoware ROCm port (fork AMD-Ecosystem/autoware_universe `moat-port` at 6dadb250baf6bb21c5ecbf8dd247fc4cf3c03cc9) on an AMD Radeon Pro W7800 (gfx1100, wave32), underlay autoware_cuda `moat-port` 18726d6 (MIGraphX TrtCommon, no hipSetDeviceFlags) and cuda_blackboard 2a121244. Goal: one end-to-end run on the GPU of each assigned ROS node whose model runs on MIGraphX, compared against a CPU reference, as the 49f57b12 validations did. You only collect evidence and write your section file; you never edit MOAT records, the fork tree, or the built workspace.

The previous validation's scripts and write-ups for your nodes are in `$J/moat/projects/autoware_universe/harness/stage2_nodes/<group>/` (SECTION.md and scripts/, params/, ...). They were written on a gfx942 host (job `mi300c-20261210-114246-val3-autoware-universe-gfx942-prompt`, alias `/tmp/awv3x...`). Copy what you need into your own directory, replace J, the alias and D with this job's paths, then rerun the same method. Do not modify the files under `$J/moat`.

## Environment (already built; never rebuild, delete or modify)
- J=/var/lib/jenkins/fleet/jobs/rx7900-20261216-230514-val4-autoware-universe-gfx1100-prompt (no alias needed; use the real path).
- In each bash call: `source $J/env/env.sh >/dev/null 2>&1; source $J/w/ws_h/install/setup.bash` (ROS 2 Jazzy, ROCm 10.2 SDK, MIGraphX 2.19.0, underlay). Then `export ROS_DOMAIN_ID=<your id>` (use only your assigned id) and `export HOME=$J/env` (models are read from $HOME/autoware_data/ml_models).
- ws_h = Release `-DAUTOWARE_HIP=ON` build of 6dadb250: $J/w/ws_h/install; its source tree $J/w/ws_h/src (read-only). Underlay source (read-only): $J/env/aw_ws/src.
- Do NOT delete/rebuild/modify ws_h, anything under $J/env, $J/deps, or $J/moat.
- rclpy scripts run under /usr/bin/python3 (3.12) after sourcing env.sh (`python3` on PATH is the job venv 3.11, which has no rclpy). ONNX Runtime / onnx / numpy offline work: `$FLEET_VENV/bin/python -I` (onnxruntime 1.32, onnx 1.21). Never pip install anything; never use the image's shared python.
- Models: $J/env/models/hf/<repo>/ (also $J/env/autoware_data/ml_models/<repo>). If you need another file from huggingface.co/AutowareFoundation that needs auth: `export HF_TOKEN=$(cat ~/.cache/huggingface/token)` only if that file exists -- never print, log or copy the token.
- MIGraphX caches compiled programs next to the engine path as `<stem>.gfx1100.<prec>.mxr` (+ `.mxr.key`). Never let a program land under $J/env: put SYMLINKS to the onnx (and copies of small yaml/param files) into a scratch model dir under your own directory and point the node there. Compiles on gfx1100 are slow (MobileNetV2 fp16 about 15 min, CenterPoint about 35 s, YOLOX seg about 70 s); give generous timeouts (up to 1800 s for the traffic light classifier).
- GPU: HIP_VISIBLE_DEVICES=3 is already set; keep it, never change it. Run every GPU process under `ulimit -c 0` and `timeout`. Other agents share this GPU concurrently; that is fine.
- Fast DDS SHM profile set by env.sh: keep FASTRTPS_DEFAULT_PROFILES_FILE as is.
- Keep everything you create under your own directory, under ~1 GB, and delete bulky intermediates (dumped tensors, logs over a few MB, the .mxr files you created) when done. Keep AMD_LOG_LEVEL logs short (grep them), never unbounded.
- MAX_JOBS is 8 on this host; do not run builds with more parallelism. Never use `cpp_extension.load` or any JIT build that includes a checkout path. No git pushes, no GitHub writes, no `gh` commands at all, no edits to the fork tree.
- Never run an identical failing command more than twice; a third try must test a different hypothesis. Partial results with exact failure messages are valuable; write them as you go.
- Make sure no node process you started is still running when you finish (`pgrep -af <node name>`; kill only your own leftovers, matched by your ROS domain or your paths).
- No em-dashes or other non-ASCII in what you write.

## Method per node
Same as the previous SECTION.md for that node: launch the real node from ws_h with the package's shipped parameter files (model paths pointed at your scratch dir; record exactly what you changed), publish the same deterministic input, capture the output, and compare with the CPU reference (upstream preprocessing in numpy + CPU ONNX Runtime + upstream postprocessing) the earlier run used. fp32 where the node has a precision parameter, plus the shipped fp16 where the earlier run did one. In each node's log count `failed to set the handler` lines (must be 0) and note any stall (a node that runs its model and then never publishes). No `AMD_SERIALIZE_KERNEL`, `HSA_ENABLE_INTERRUPT` or other runtime overrides.

## Output
Write your section file in your directory as you go (ASCII only): per node -- exact commands and script paths, parameters changed, input, reference type, counts, max errors, handler-error count, verdict (PASS / FAIL with exact message / BLOCKED with reason), fp16 agreement if measured, and the comparison with the earlier (gfx942 49f57b12) result. Your final report to the caller: a short per-node verdict table with the key numbers, any defect, and `du -sh` of your directory.
