# Common rules for every node runner in this validation (read fully before starting)

Context: Jeff Daily's validator for the Autoware ROCm port, fork AMD-Ecosystem/autoware_universe `moat-port` at c8e5850f93f2c78db879957e09075cbca44aca60, over the underlay AMD-Ecosystem/autoware_cuda `moat-fix-14` 139e1970 and cuda_blackboard 2a121244, on an AMD Instinct MI300X (gfx942). The delta since the previous gfx942 validation (6dadb250) touches only StreamPETR (fp16 list, first-frame memory zeroing) and a README; but the underlay moved from autoware_cuda 18726d6 to 139e197, which changes `autoware_tensorrt_common` (MIGraphX backend: fp16 models with a layer-normalization trigger node now keep reduce_mean/sqdiff/rsqrt in FP32), so every MIGraphX node is re-run and compared with its CPU reference and with the 6dadb250 gfx942 result. You only collect evidence and write your section file; you never edit MOAT records (nothing under the moat checkout), the fork tree, or the built workspace.

## Previous results to compare against
- The 6dadb250 gfx942 validation: `$M/notes.md` section "## Validation 2026-12-17 (validator, linux-gfx942 fleet job mi300c-20261216-230510-val4..." (read it; it has the per-node numbers), and the subagent write-ups `$H/stage2_nodes/a_image/SECTION_6dadb250_gfx942.md` and `$H/stage2_nodes/d_calib_simpl_misc/SECTION_6dadb250_gfx942.md`. The original method write-ups are `$H/stage2_nodes/<group>/SECTION.md` and `$H/stage2_nodes/COMMON.md` (older paths in them name other hosts/jobs; translate to the paths below).
- Where `$M` = /var/lib/jenkins/fleet/jobs/mi300b-20261221-204441-val5-autoware-universe-gfx942-prompt/moat/projects/autoware_universe and `$H` = `$M/harness`. These are READ-ONLY for you: copy any script you need into your own directory first and edit the copy.
- For every number you report, give the 6dadb250 number beside it, and explain any difference you see (e.g. fp16 programs that changed because of the underlay's normalization rule; fresh-tuned program nondeterminism; a different synthetic input).

## Environment (already built; never rebuild, delete or modify)
- J=/var/lib/jenkins/fleet/jobs/mi300b-20261221-204441-val5-autoware-universe-gfx942-prompt (no /tmp alias in this run).
- In each bash call: `source $J/env/env.sh >/dev/null 2>&1; source $J/env/aw_ws/install/setup.bash; source $J/w/ws_h/install/setup.bash` (ROS 2 Jazzy, ROCm 10.2 SDK, MIGraphX 2.19.0, underlay, workspace). Then `export ROS_DOMAIN_ID=<your id>` (only your assigned id) and `export HOME=$AW_HOME` for anything reading $HOME/autoware_data.
- ws_h = Release `-DAUTOWARE_HIP=ON` gfx942 build of c8e5850f: $J/w/ws_h/install. Fork source (read-only): $J/w/src_head (e.g. $J/w/src_head/perception/<pkg>). Underlay source (read-only): $J/env/aw_ws/src.
- Do NOT delete/rebuild/modify ws_h, anything under $J/env, or $J/w/src_head. You may build small harness programs (colcon or cmake) inside your own directory only, against ws_h/underlay installs.
- rclpy scripts run under /usr/bin/python3 (3.12, numpy) after sourcing env.sh. ONNX Runtime / onnx work: `$FLEET_VENV/bin/python -I` (onnxruntime 1.32, onnx 1.21, numpy 1.26). Never pip install anything; never use the image's shared python (/opt/python-3.11-venv).
- Models: $J/env/models/hf/<repo>/ (also under $J/env/autoware_data/ml_models). Do not download anything else unless a model is missing; if you must, `hf download` into your own directory, and never print a token.
- MIGraphX caches compiled programs next to the engine path as `<stem>.gfx942.<prec>.mxr` (+ `.mxr.key`). Never let a program land under $J/env: point the node at a scratch model dir under your own directory holding SYMLINKS to the onnx files plus copies of small yaml/param files. Every program must be compiled fresh in this run (delete any .mxr in your scratch dir before the first run). Compiles take minutes; generous timeouts.
- GPU: HIP_VISIBLE_DEVICES=6 is already set; keep it, never change it. Run every GPU process under `ulimit -c 0` and `timeout`. Other agents share this GPU concurrently; that is fine. Do not set AMD_SERIALIZE_KERNEL or HSA_ENABLE_INTERRUPT (the previous validation ran without them; say so if you ever had to).
- Never kill processes by a pattern that could match another job's processes on this host: kill only PIDs you started (or patterns that include your own directory path).
- Fast DDS SHM profile set by env.sh: keep FASTRTPS_DEFAULT_PROFILES_FILE as is.
- Disk: keep everything you create under your own directory $J/w/s2nodes/<yourdir>; delete bulky intermediates (dumps, bags, new .mxr files, logs over a few MB) when done.
- Never use `cpp_extension.load` or any JIT build that includes a checkout path. No git pushes, no GitHub writes, no `gh` commands at all, no edits to the fork tree or the moat checkout.
- Never run an identical failing command more than twice; a third try must test a different hypothesis. Partial results with exact failure messages are valuable; write them as you go.
- Budget: about 2 to 2.5 hours wall clock. Do not get stuck on one node.
- Every node log: count `failed to set the handler` lines (the lost-callback error; must be 0) and report it.
- Make sure no process you started is still running when you finish.

## Output
Write `$J/w/s2nodes/<yourdir>/SECTION_c8e5850f_gfx942.md` as you go (ASCII only, no em-dashes, no unicode, one line per paragraph): per node the exact commands and script paths, parameters changed, input, reference type, counts, max errors, handler-error count, verdict (PASS / FAIL with exact message / BLOCKED with reason), and the 6dadb250 number beside each with the explanation of any difference. Your final message to the caller: a short per-node table (this run vs 6dadb250), any port defect, and `du -sh` of your directory.
