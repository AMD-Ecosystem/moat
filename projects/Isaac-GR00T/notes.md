# Isaac-GR00T notes

## Intake screen (2026-11-12)

Validation project (lane `validate`, seed `amd-gap-matrix`, NVIDIA-owned upstream), taken up per jeff's 2026-11-12 ruling on the third-party "AMD AI software gap" list.

- Upstream: https://github.com/NVIDIA/Isaac-GR00T, default branch `main`, very active (pushed 2026-11-10), not archived. Current model GR00T N1.7 (Qwen3-VL backbone + flow-matching action head).
- Licence: code Apache-2.0 (tier 1). Model weights (Hugging Face `nvidia/GR00T-N1.7-*`) under the NVIDIA Open Model License; the README calls it commercially usable. The weights are a runtime download, not part of the tree, and validation only uses them, so this bears on use, not on contributing.
- `utils/licenses.py scan-nvidia` on a depth-1 clone: one hit, `ATTRIBUTIONS.md`. Read it: it is the third-party attribution file, and the hit is the reproduced NVIDIA TensorRT Software License Agreement (TensorRT is a pip dependency). It licenses TensorRT, not any file in this repo; no source file carries proprietary text. Still a scan hit, so it needs a person's sign-off before anything is offered upstream.
- Submodules (simulation benchmarks for eval only): `external_dependencies/LIBERO` (MIT), `SimplerEnv` (squarefk fork, MIT), `robocasa` (squarefk fork, MIT licence text; GitHub reports NOASSERTION), `robocasa-gr1-tabletop-tasks` (MIT licence text, NOASSERTION on GitHub). Not cloned; licence files read via the API.
- CUDA surface: none of its own (no `.cu`, no `CUDAExtension`). PyTorch 2.9 + transformers 4.57; `gr00t/model/modules/qwen3_backbone.py` picks `flash_attention_2` when `flash_attn` imports and falls back to `sdpa` otherwise. DeepSpeed for fine-tuning. TensorRT only in `scripts/deployment` (ONNX export + TRT engine for the DiT / action head).
- Packaging is the real gap: `pyproject.toml` hard-depends on `flash-attn==2.8.3` (Linux, pinned cu12 wheels via `[tool.uv.sources]`), `tensorrt-cu12` + `tensorrt-cu12-libs` on every x86_64 platform, `deepspeed==0.17.6`, and torch from a `pytorch-cu128` index; `[tool.uv] required-environments` lists Linux x86_64 / aarch64 only. A ROCm install today means bypassing the lock file.
- Tests: pytest with markers `gpu`, `multigpu`, `edge_device`. 15 files carry `gpu`, e.g. `tests/gr00t/policy/test_gr00t_policy_gpu.py`, `tests/gr00t/experiment/test_experiment_run.py`, `tests/getting_started/test_finetune_new_embodiment_md.py`, `tests/examples/test_libero.py` / `test_so100.py` / `test_droid.py`, and TensorRT-only `tests/scripts/deployment/test_build_tensorrt_engine.py`, `test_trt_pipeline.py`.

## Duplicate effort

- No open or closed upstream PR or issue about ROCm/AMD (searched 2026-11-12; the two "amd" hits are unrelated CUDA install issues). No fork under ROCm or AMD-Ecosystem.
- No AMD/ROCm mention in upstream docs.

## Dependencies

- Hard: `flash-attention` (MOAT project, intake recommends decline `already-supported`). Recorded with `set-deps`. The code falls back to SDPA, so this is a packaging dependency more than a runtime one.
- Optional: DeepSpeed (ROCm/DeepSpeed exists, AMD-maintained), TensorRT (no ROCm equivalent), torchcodec (needs a ROCm-compatible FFmpeg 4-7 build; CPU decode is fine).

## Validation scope

- **Delivery route:** fork-only by default. NVIDIA-owned upstream (the `nvidia-org` case: no upstream PR expected); the fork's `moat-port` carries a ROCm install path (a ROCm pyproject / uv source or requirements, TensorRT and flash-attn made optional) and any runtime fixes. A small upstream PR making TensorRT optional on non-deployment installs is conceivable, but that is jeff's call.
- **GPU gate:** `pytest -m gpu` minus the TensorRT deployment tests: `tests/gr00t/policy/test_gr00t_policy_gpu.py` (policy load + inference against the released N1.7 checkpoint), `tests/gr00t/experiment/test_experiment_run.py` and `tests/getting_started/test_finetune_new_embodiment_md.py` (short fine-tune on `demo_data`), `tests/scripts/deployment/test_standalone_inference.py` (PyTorch path), plus `pytest -m "not gpu"` must stay green. Simulator example tests (LIBERO, SimplerEnv, RoboCasa) are optional evidence: they need MuJoCo / ManiSkill rendering stacks, not ROCm compute.
- **CUDA-only dependencies:** TensorRT (deployment engine, `test_build_tensorrt_engine.py`, `test_trt_pipeline.py`): gap, no ROCm substitute in tree; MIGraphX would be new work; exclude. flash-attn 2.8.3 cu12 wheel: substitute upstream flash-attn ROCm (CK/Triton) build or SDPA fallback. DeepSpeed 0.17.6: ROCm builds exist. Jetson / Spark / Thor scripts: NVIDIA hardware only, out of scope.
- **Windows:** no upstream Windows story (`required-environments` is Linux only; deepspeed, flash-attn and torchcodec markers are Linux-only). Inference through SDPA might work on Windows ROCm torch, but fine-tuning (16 GB+ inference, 40 GB+ fine-tune) and the sim stacks do not. Suggest a `windows` gate waiver; only jeff approves it.
- **Risks:** packaging (TensorRT hard dep on x86_64 even for training users); Qwen3-VL in bf16 under SDPA vs flash-attn numerics against the checkpoint-based test tolerances; torchcodec/FFmpeg on ROCm images; 16 GB+ inference fits Radeon 24 GB parts, fine-tune wants Instinct.

## Ruling (2026-11-12, Jeff Daily)

- The one `scan-nvidia` hit, `ATTRIBUTIONS.md` (the reproduced NVIDIA TensorRT Software License Agreement for the TensorRT pip dependency), is classed benign: it licenses a dependency, not a file in this repo, the same class as the dependency licence docs in PhysX, warp and IsaacLab. No licence clearance is involved.
- Kept as a fork-only validation project (NVIDIA owns upstream; no upstream PR). The work is packaging (flash-attn cu12 wheel pins, `tensorrt-cu12` on every x86_64 install, cu128 torch index) plus validation; TensorRT deployment (`scripts/deployment`) stays out of scope.

## Decision 2026-11-23 (Jeff Daily): adopt, fork-only

Asked to adopt or decline, jeff answered "Option A": adopt Isaac-GR00T as a fork-only project and add it to the admin fork request. It is NVIDIA-owned, so nothing is sent upstream (no pull request, issue or comment); the AMD-Ecosystem fork is the deliverable and is kept in sync by us. The fork itself is an admin's act and is still outstanding. How the delivery is recorded once the fork exists (`set-delivery`, `set-maintained` or a release line) is jeff's ruling at that point.

## Planning 2026-12-02 (planner, linux-gfx942, headless fleet job)

### Decisions needed from Jeff before a porter starts

**Q1. Scope: the simulator example tests, and a ROCm Dockerfile.** Four GPU-marked tests drive simulators rather than only the GR00T model: `tests/examples/test_libero.py`, `test_robocasa.py`, `test_robocasa_gr1_tabletop.py` (MuJoCo over EGL) and `test_simplerenv.py` (SAPIEN/ManiSkill over Vulkan). Their GR00T side (finetune, policy server) is the same code the in-scope tests cover; what they add is a rendering stack. Two upstream test helpers are NVIDIA-only: `tests/test_support/runtime.py` `find_nvidia_egl_vendor_file()` raises on a host without an NVIDIA EGL vendor JSON (LIBERO fails outright), and `has_rt_core_gpu()` asks `nvidia-smi`, so on AMD the SimplerEnv rollout is silently skipped and only server start is tested. Upstream also ships `docker/Dockerfile` on an `nvidia/cuda` base; a ROCm Dockerfile is small but no fleet job can build or run it (no docker daemon in the job containers).
- Option A (planner's recommendation): sim example tests in scope as owed work. The porter fixes the two helpers (accept a Mesa EGL vendor file; an AMD branch of the RT check for RDNA ray accelerators), and validators run the four tests on a host with `/dev/dri` render nodes and Mesa EGL/Vulkan; a missing rendering stack on a host is recorded as an environment gap, not a port failure. Dockerfile scoped out (unverifiable here).
- Option B: sim example tests scoped out with the reason "rendering stack, not ROCm compute", as intake suggested; the helpers stay untouched. Dockerfile scoped out.
- Option C: A plus a `docker/Dockerfile.rocm` (rocm/dev-ubuntu-24.04 base), validated by Jeff or on a host with docker.
The surface accounting leaves these five components (`test:tests/examples/test_libero.py`, `test_robocasa.py`, `test_robocasa_gr1_tabletop.py`, `test_simplerenv.py`, `platform:docker`) unaccounted until this is ruled, so the surface gate will refuse a completed claim until then.

**Q2. Delivery shape now that the fork exists** (left open by the 2026-11-23 decision). It decides the port branch's base, so it blocks the porter. Upstream has a fast-moving `main` (last commit 2026-11-17), release tags `n1-release` .. `n1.7-release`, and a `release` branch; no per-version release branches.
- Option A (planner's recommendation): development line. `moat-port` cut from `main` (708617f), recorded with `set-maintained` on the GPUMD precedent (we keep the branch working, upstream gets nothing), evidence being NVIDIA ownership plus the 2026-11-23 decision. Upstream's advance is absorbed by sync rounds; `--merge-fix` tags `rocm-<date>`.
- Option B: release line, as for Warp/cuCIM. `set-delivery Isaac-GR00T fork-release`, a project per upstream release (`n1.7-release` first), port branch from that tag, pristine mirror branch via `mirror-branch`. Needs schema v4 tooling on every host. Fits "NVIDIA-owned, never upstream" but GR00T has no release branches to mirror, only tags and one `release` branch.
- Option C: decide after validation; port on `main` now. Equivalent to A for the porter, defers the record.

**Q3. Hugging Face access for the gated backbone.** Every GPU test (and any real use) downloads `nvidia/Cosmos-Reason2-2B`, which is gated (Hub API `"gated": "auto"`, 2026-12-02: access is granted on accepting NVIDIA's terms). The GR00T checkpoints themselves are not gated. No fleet job has an `HF_TOKEN` (checked on this host). Accepting the model terms and placing a token on validating hosts is a person's act.
- Option A: Jeff accepts the terms on his HF account and provides a read token to fleet jobs (how it reaches the job environment is his call; it must never be written into MOAT records).
- Option B: Jeff pre-stages the backbone files in a shared HF cache on each validating host (`HF_HOME`), no token in jobs; upstream's `GROOT_HF_LOCAL_FIRST=1` in `tests/conftest.py` already prefers a local copy.
- Without A or B the porter can install and run the non-GPU suite, but no GPU test can pass, so validation would block (as tiny-vllm did on a gated model).

### Planning record

- Dependency state checked live, not from the intake snapshot: `moatlib.py show flash-attention` reads `unclaimed` with no record, and `data/dispositions.json` has `dao-ailab/flash-attention` = skip/`already-supported` (Jeff Daily, 2026-11-10). `moatlib.py deps`: `Isaac-GR00T: depends_on=['flash-attention'] -> READY (deps complete)`.
- Fork `AMD-Ecosystem/Isaac-GR00T` exists; its `main` = upstream `main` = `708617f5716c63fc0a327391492ea2b91977ae90`. No `moat-port` branch yet.
- `ext_type` set to `python-pytorch` (same word as Wan2.2): no compiled code, `utils/surface.py generate` found 0 CUDA files.
- Real port defect found while planning: transformers 4.57.3 `TrainingArguments.__post_init__` raises `ValueError("--tf32 requires Ampere or a newer GPU arch, cuda>=11 and torch>=1.7")` when `tf32=True` and `is_torch_tf32_available()` is false; that function returns false whenever `torch.version.cuda is None` (`src/transformers/utils/import_utils.py:741`, `training_args.py:1853-1862`, read from the v4.57.3 tag). GR00T defaults `training.tf32 = True` and passes it straight through (`gr00t/experiment/experiment.py:289`), so every fine-tune on a ROCm torch fails at startup. Planned fix: pass `None` with a warning when tf32 is unavailable (plan item 6). Not yet reproduced on a GPU (planner role uses no GPU); the porter confirms with `test_experiment_run_single_gpu` before and after.
- ROCm torch availability (download.pytorch.org, 2026-12-02): `torch 2.9.0` only as `+rocm6.4` (no gfx950); `torch 2.10.0` as `+rocm7.0` and `+rocm7.1`, with `torchvision 0.25.0+rocm7.1` and `pytorch-triton-rocm 3.5.x`. Plan uses 2.10.0+rocm7.1, the triple upstream's Spark manifest already pairs with `transformers 4.57.3`. PyPI `torchcodec 0.10.0` has a cp312 manylinux x86_64 wheel; PyPI `flash-attn` latest is `2.8.3.post2`.
- Upstream's own per-platform manifest pattern (`scripts/deployment/{spark,thor,orin}/pyproject.toml` + `uv.lock`, `uv sync --project ... --no-install-project`) and its alignment gate (`tools/check_manifest_alignment.py`, `tests/tools/test_manifest_alignment.py`) are the vehicle for the ROCm install; the root `pyproject.toml`/`uv.lock` stay untouched.
- Default fine-tune freezes the backbone (`tune_llm=False`, `tune_visual=False`, `tune_top_llm_layers=0` in `gr00t/configs/model/gr00t_n1d7.py`), which is why the flash-attn Triton-backend backward bug (deferral `flash-attn-2.8.3-triton-amd-bwd-dout-strides`) does not bite the default path.
- DeepSpeed runs only for multi-GPU without `use_ddp` (`experiment.py:258-262`), ZeRO-2 with HF's own optimizer (`zero_allow_untested_optimizer: true`).
