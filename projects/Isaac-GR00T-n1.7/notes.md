# Isaac-GR00T-n1.7 notes

Release line of the `Isaac-GR00T` project, ruled by jeff 2026-12-04 (Decision 8, question 2: NVIDIA owns upstream and takes no AMD support, so deliver release lines starting from the latest release tag). Upstream cuts releases only as tags (`n1-release` .. `n1.7-release`), so the pristine mirror `mirror-n1.7` on https://github.com/AMD-Ecosystem/Isaac-GR00T copies tag `n1.7-release` (23ace64, 2026-04-18; `upstream_tag`), and the port lives on `release/n1.7.amd0`; approval tags it `n1.7-release+rocm.<rev>`. The tag is 43 commits behind upstream `main` 708617f (300 files differ), where the `Isaac-GR00T` project's 2026-12-02 plan was made, so this line needs its own plan at the tag; that plan is its starting point.

Rulings that carry over from the `Isaac-GR00T` planning questions:
- Q1 (jeff 2026-12-04, option c): the four simulator tests (LIBERO, RoboCasa, RoboCasa GR1 tabletop over MuJoCo/EGL; SimplerEnv over SAPIEN/Vulkan) are in scope. The porter fixes `find_nvidia_egl_vendor_file()` to accept a Mesa EGL vendor file and adds an AMD branch to `has_rt_core_gpu()`; validators run them on hosts with render nodes and Mesa, and a host without the rendering stack is an environment gap, not a port failure. Plus a `docker/Dockerfile.rocm`, which no fleet job can build: it is validated by jeff or a Docker-capable host and recorded as not validated until then.
- Q3 (Hugging Face access to the gated `nvidia/Cosmos-Reason2-2B`): pending jeff.
- The `Isaac-GR00T` project's Windows waiver (approved 2026-11-12: upstream supports Linux only) is not yet recorded on this line.

## Planning 2026-12-04 (planner, linux-gfx942, headless fleet job)

### Decisions needed from jeff

Neither question changes the plan's file list, so the porter may start. Q1 decides whether any GPU test can pass.

**Q1. Hugging Face access for the gated backbone (carried over from the `Isaac-GR00T` Q3, still unruled).** Every GPU test, and four non-GPU test files (`test_gr00t_processor.py`, `test_variable_image_size.py`, `test_gr00t_policy.py`, `getting_started/test_policy_md.py`), load `nvidia/Cosmos-Reason2-2B`, which is gated (Hub API `"gated": "auto"`, re-checked 2026-12-04: access on accepting NVIDIA's terms). The GR00T checkpoints (`nvidia/GR00T-N1.7-3B`, `-LIBERO`, `-SimplerEnv-*`) are not gated. The tag's test helpers (`tests/test_support/runtime.py:78`, `hf_hub_download_cmd`) assert `HF_TOKEN` whenever their shared model cache (`TEST_CACHE_PATH/models/<repo>`, default `~/.cache/g00t` or `CI_SHARED_DRIVE_PATH`) is empty, even for ungated repos. No fleet job has a token (checked on this host).
- Option A (recommended): jeff accepts the Cosmos-Reason2 terms on his HF account and makes a read token available to the validating jobs. Simplest, and it matches how the tag's own tests expect to run. How it reaches a job is his call; it is never written into MOAT records.
- Option B: jeff pre-stages the backbone and the GR00T checkpoints on each validating host (HF cache plus the tests' `~/.cache/g00t/models/` layout), no token in jobs. Works with `GROOT_HF_LOCAL_FIRST=1` (set by `tests/conftest.py`) but must be repeated per host and per new checkpoint.
- Without A or B: the porter can install and run the non-GPU suite minus the four files above, and nothing can validate (the tiny-vllm precedent).

**Q2. Record the windows waiver on this line.** The `Isaac-GR00T` project's windows waiver (approved 2026-11-12) is not on this record, and agents cannot record one. The reason still holds at the tag: root `pyproject.toml` `required-environments` lists Linux x86_64 and aarch64 only, the dGPU installer is apt-based, and the README names no Windows path. The status record carries a `windows-gfx1151` platform from intake.
- Option A (recommended): approve the same waiver for `Isaac-GR00T-n1.7` (`moatlib.py` waiver, by jeff). `surface.json` already scopes `platform:windows` out citing this question.
- Option B: no waiver; the line then cannot finish until a Windows validation passes, which needs a Windows port upstream never had.

### Planning record

- Re-derived at tag `n1.7-release` = `23ace64` (fork `mirror-n1.7` and `release/n1.7.amd0` both at it, `git ls-remote` 2026-12-04). Clone: `GIT_LFS_SKIP_SMUDGE=1 git clone --depth=1 --branch n1.7-release https://github.com/NVIDIA/Isaac-GR00T projects/Isaac-GR00T-n1.7/src`.
- Differences from the `Isaac-GR00T` plan (made at `main` 708617f), all checked in the tag's tree:
  - Packaging: Python `==3.10.*`, `torch==2.7.1`, `torchvision==0.22.1` (pytorch-cu128 index), `flash-attn==2.7.4.post1` (cu12torch2.7 GitHub wheels), `torchcodec==0.4.0` on x86_64, `tensorrt-cu12` on x86_64, `transformers==4.57.3` (same as main), `deepspeed==0.17.6`.
  - `scripts/deployment/{spark,thor,orin}/` manifests exist and are consumed in place (`uv sync --project`); `scripts/deployment/dgpu/` has only `install_deps.sh` (runs root `uv sync`, installs `cuda-toolkit-12-8`). There is no `tools/` directory, so no `check_manifest_alignment.py` and no alignment test; the ROCm manifest is a fourth platform directory with nothing to register.
  - Spark's manifest at the tag already pairs torch 2.10.0 + torchvision 0.25.0 + torchcodec 0.10.0 with transformers 4.57.3 (Thor: 4.57.6), which is why the plan uses torch 2.10.0+rocm7.1 rather than the root's 2.7.1.
  - Tests: only the `gpu` marker is registered (no `multigpu`, `edge_device`); no multi-GPU test; `test_experiment_run.py` has one test (`test_experiment_run_single_gpu`, `tf32=True`). 31 `test_*.py` files.
  - Simulator tests at the tag: `tests/examples/test_libero.py` and `tests/examples/test_simplerenv.py` (fractal and bridge cases). There is no RoboCasa or RoboCasa GR1 tabletop test or code at the tag (`git grep -i robocasa` outside `external_dependencies/` is empty; `external_dependencies/robocasa` is an unused submodule pointer). jeff's ruling on the four simulator tests therefore covers these two here.
  - The NVIDIA-only helpers are the same functions as on main, at `tests/test_support/runtime.py:487-507` (`has_rt_core_gpu`, `nvidia-smi` names matching rtx/l40/l4) and `:510-521` (`find_nvidia_egl_vendor_file`, glob `*nvidia*.json`).
  - tf32: `gr00t/experiment/experiment.py:226` passes `tf32=config.training.tf32` (default True, `training_config.py:51`). transformers v4.57.3 re-read 2026-12-04: `training_args.py:1862` raises when `is_torch_tf32_available()` is false, and `import_utils.py:741` returns false when `torch.version.cuda is None`. Same defect, same fix as planned on main. Not reproduced on a GPU (planner uses none); the porter confirms with `test_experiment_run_single_gpu` before and after.
  - Attention: `qwen3_backbone.py:66-76` (flash_attention_2 if `import flash_attn` works, else sdpa with a warning); `use_flash_attention=True` default at `configs/model/gr00t_n1d7.py:49`.
  - Backbone: `nvidia/Cosmos-Reason2-2B` (`qwen3_backbone.py:36`, `processing_gr00t_n1d7.py:155`, `launch_finetune.py:90`), same as main.
- ROCm torch on download.pytorch.org, checked live 2026-12-04 (cp310 x86_64): 2.7.1 as `+rocm6.2.4` and `+rocm6.3` (torchvision 0.22.1 on both); 2.8.0-2.9.1 on rocm6.3/6.4; 2.10.0 on rocm7.0 and rocm7.1 (torchvision 0.25.0); 2.11-2.13 on rocm7.1; 2.11-2.14.1 on rocm7.2. `pytorch-triton-rocm` 3.5.x on rocm7.1. Arch lists from PyTorch's `.ci/docker/manywheel/build.sh`: v2.7.1 has no gfx950/gfx1150/gfx1151; v2.10.0 has them. PyPI: torchcodec 0.4.0 and 0.10.0 both have cp310 manylinux_2_28 x86_64 wheels; flash-attn latest is 2.8.3.post2.
- Dependencies: `moatlib.py deps` -> `Isaac-GR00T-n1.7: depends_on=['flash-attention'] -> READY (deps complete)`; `moatlib.py show flash-attention` reads its trunk record, stage `unclaimed`; `data/dispositions.json` `dao-ailab/flash-attention` is `already-supported`. Open deferral that touches the opt-in path: `flash-attn-2.8.3-triton-amd-bwd-dout-strides` (ColossalAI, ruled defer).
- `docker/Dockerfile` at the tag: `nvidia/cuda:12.8.0-devel-ubuntu22.04`, root `uv sync --frozen`, writes NVIDIA EGL and Vulkan vendor JSONs. `docker/build.sh` picks a Dockerfile by `--profile=`; the plan adds a `rocm` profile. Owed in `surface.json` until a Docker host validates it (jeff ruling).
- `surface.json` regenerated at `23ace64` (scan floor: 0 CUDA files, 0 components) and filled in by hand; `python3 utils/surface.py check Isaac-GR00T-n1.7` -> fully accounted for.

## Porting 2026-12-04 (porter, linux-gfx942, headless fleet job)

Host: one CPX partition of an AMD Instinct MI300X (gfx942, 24 GiB; `HIP_VISIBLE_DEVICES=3` as dispatched), Ubuntu 24.04, no `/opt/rocm`, no root, no git-lfs/FFmpeg/Mesa installed. No Hugging Face token (jeff has not ruled Q1); none was sought.

### Fork commits on `release/n1.7.amd0` (base `mirror-n1.7` = 23ace64)

1. `826108c` Skip tf32 when the GPU does not support it -- `gr00t/experiment/experiment.py`: `tf32 = config.training.tf32`, dropped with one `warnings.warn` when `transformers.utils.is_torch_tf32_available()` is false. Shared code, no prefix.
2. `6643d1b` [ROCm] Add an install path for AMD GPUs -- `scripts/deployment/rocm/{pyproject.toml,install_deps.sh}`, `scripts/activate_rocm.sh`, `docker/Dockerfile.rocm`, `docker/build.sh` (`--profile=rocm`), `docker/README.md`, `README.md`, `scripts/deployment/README.md`, `CLAUDE.md` (AGENTS.md is a symlink to it).
3. `c96336b` [ROCm] Let simulator tests run on Mesa EGL and AMD ray tracing GPUs -- `tests/test_support/runtime.py`, `tests/examples/test_libero.py` (log text only).
4. `4995b0c` [ROCm] Add the lock file for the AMD GPU dependency stack -- `.gitignore` line 12 ignores `uv.lock`; upstream force-adds the per-platform locks, so `git add -f`. (Commit 2 missed it; added as a new commit, no amend.)
5. `6bafdd5` [ROCm] Use the ROCm 7.0 PyTorch wheels for AMD GPUs -- index `rocm7.1` -> `rocm7.0`, Docker base `rocm/dev-ubuntu-22.04:7.0`, docs. Reason below.

Root `pyproject.toml`, `uv.lock`, `docker/Dockerfile` and the dgpu/spark/thor/orin directories are byte-identical to the tag (`git diff --stat mirror-n1.7 -- <those>` empty); root `uv lock --check` -> `Resolved 180 packages`, clean. `jargon.py --port Isaac-GR00T-n1.7` clean; `prose.py` clean on all five messages. ruff check/format clean on the touched Python.

### Porter choices a reviewer may challenge

- **torch 2.10.0+rocm7.0, not the plan's +rocm7.1.** With `torch 2.10.0+rocm7.1` every bf16/fp16 `mm`/`bmm`/`addmm` whose second operand is row-major `[K,N]` cost ~520-600 ms of host time per call (GPU time ~0.05 ms); fp32 and `F.linear` (weight `[N,K]`) were fast; `torch.backends.cuda.preferred_blas_library("cublas")` fixed `mm` but not `addmm`. GR00T's `CategorySpecificLinear` (`gr00t/model/modules/embodiment_conditioned_mlp.py:79`, `torch.bmm(x, self.W[cat_ids])`) runs 22 such bmm per action chunk: action head 12,231 ms eager and 12,227 ms with torch.compile; a 1-step fine-tune took 162 s. Same calls on the same host: 0.03-0.08 ms with `torch 2.10.0+rocm7.0` and `2.7.1+rocm6.3`; `2.11.0+rocm7.2` would not start here (`(null): No such file or directory`). The rocm7.0 wheel's arch list equals rocm7.1's (gfx900..gfx1201, gfx950, gfx1150, gfx1151). Registered `torch-2.10-rocm7.1-hipblaslt-bf16-gemm-host-stall` (rocm-bug-report, unruled). Not checked on a non-partitioned MI300X or another arch. Repro (both wheels): `python agent_space/bmm_repro3.py default` = time `x @ W`, `torch.addmm(b, x, W)`, `F.linear(x, W.t().contiguous())` for bf16 `x[41,1024]`, `W[1024,1536]`.
- **`UV_NO_SYNC=1` in `scripts/activate_rocm.sh`** (the plan's optional activation script turned out to be needed). `tests/conftest.py` sets `UV_PROJECT_ENVIRONMENT=$VIRTUAL_ENV`, and `test_data_config_md.py` / `test_finetune_new_embodiment_md.py` run `uv run python -c ...` in the repo root, which syncs the root lock (CUDA torch 2.7.1, flash-attn 2.7.4.post1 cu12 wheel, tensorrt) into the active ROCm env. Seen here: the first non-GPU run swapped torch to `2.7.1` (`torch.version.cuda` 12.8), crashed once in pyarrow mid-swap (segfault in `test_stats_pipeline.py`), and later runs failed on a half-deleted `triton/` (triton and triton-rocm share the package directory). The README's own `uv run` commands do the same to `.venv`. Upstream Spark/Thor have the same latent issue; not ours to fix.
- **`setuptools` listed in the ROCm manifest.** The CUDA torch/triton wheels pull it in, the ROCm ones do not; `import deepspeed` -> `torch.utils.cpp_extension` -> `import setuptools` failed without it.
- **flash-attn opt-in is CK-only (gfx90a/gfx942/gfx950), v2.8.3** (the Spark installer's version; plan said try 2.7.4.post1 first), refuses other arches, honors `GPU_ARCHS` for `docker build`. Avoids the Triton-AMD backward defect (`flash-attn-2.8.3-triton-amd-bwd-dout-strides`) entirely. **Not built this round:** no ROCm toolkit on the host, and the oldest TheRock pip SDK (7.9) is newer than torch's ROCm 7.0; a mismatched hipcc is not evidence. Owed to a validator on a host with `/opt/rocm` 7.0.
- `install_deps.sh` runs apt only when `dpkg -s ffmpeg libaio-dev` fails (upstream's dgpu installer always runs apt).
- `find_nvidia_egl_vendor_file()` kept its name; it honors `__EGL_VENDOR_LIBRARY_FILENAMES` first (glvnd loads only those files when it is set), then NVIDIA, then `*mesa*.json`. `has_rt_core_gpu()` falls back to `has_amd_ray_accelerator_gpu()`: any KFD topology node with `gfx_target_version >= 100300` (no ROCm userspace needed; lists all GPUs like nvidia-smi does).

### Host setup used (job-local, nothing shared touched)

- Python: the job venv is 3.11 and the project pins `==3.10.*`, so the port env is a uv venv at `$FLEET_VENV/py310` (uv-managed CPython 3.10.22, `UV_PYTHON_INSTALL_DIR`/`UV_CACHE_DIR` under the job dir).
- git-lfs 3.6.1 release binary in the job dir; `git lfs install --local --skip-repo && git lfs pull` (64 LFS files, `demo_data/` 55 MB).
- FFmpeg 6.1.1 and Mesa 25.2 (EGL, llvmpipe, radeonsi, RADV) without root: private `APT_CONFIG` (lists/cache in the job dir, `Dir::State::status /var/lib/dpkg/status`, `Debug::NoLocking`), `apt-get install --download-only` (127 debs), `dpkg-deb -x` into `<job>/root`, `LD_LIBRARY_PATH=<job>/root/usr/lib/x86_64-linux-gnu`. The installer ran unmodified with a job-local `dpkg` shim on PATH that answers `-s` with 0 (so it skips apt).
- Install: `UV_PROJECT_ENVIRONMENT=$FLEET_VENV/py310 bash scripts/deployment/rocm/install_deps.sh` (fresh venv; `uv sync` of 152 packages + editable gr00t). `import torch` -> `2.10.0+rocm7.0 7.0.51831`, device count 1.

### Results at 6bafdd5 (torch 2.10.0+rocm7.0)

- **Non-GPU suite:** `source scripts/activate_rocm.sh; python -m pytest tests/ -m "not gpu" --ignore=tests/scripts/deployment/test_trt_pipeline.py --timeout=600` -> **254 passed, 29 deselected, 0 failed/skipped** (26 s); torch still `2.10.0+rocm7.0` afterwards. `test_trt_pipeline.py` is ignored because it does `import tensorrt` at module level (collection error otherwise); TensorRT is out of scope. Not run on unmodified `mirror-n1.7` since nothing failed.
- The plan's risk 2 was wrong for the non-GPU files: `test_gr00t_processor.py`, `test_variable_image_size.py`, `test_gr00t_policy.py` and `test_policy_md.py` mock the VLM or use a tiny model and pass with no token.
- **GPU, no model needed:** `tests/gr00t/utils/test_torchcodec_import.py` -> 1 passed (torchcodec 0.10.0 PyPI wheel on ROCm torch, FFmpeg 6.1).
- **tf32 reproduced and fixed** (stand-in harness `agent_space/test_tf32_standin.py` = `test_experiment_run.py` with three edits: model path from `GR00T_CKPT`, `config.model.model_name` = `Qwen/Qwen3-VL-2B-Instruct`, `tune_diffusion_model`/`optim` overridable). Checkpoint: ungated `nvidia/GR00T-N1.7-3B` (rev 373d34e) copied as symlinks with `config.json`/`processor_config.json` naming the public `Qwen/Qwen3-VL-2B-Instruct` (same `Qwen3VLForConditionalGeneration` architecture as Cosmos-Reason2-2B; the GR00T checkpoint's own backbone weights load over it). Mirror `experiment.py`: `ValueError: --tf32 requires Ampere or a newer GPU arch, cuda>=11 and torch>=1.7` (1 failed, 10 s). Fixed `experiment.py`: warning `tf32 is not supported on this GPU; training without it.`, 1 step, checkpoint saved, `train_loss` 1.3405, 1 passed (34 s). With the DiT trainable (the real test's setting) the step OOMs in the optimizer on this 24 GiB partition (21.9 GiB allocated after backward; also with SGD), so the passing run froze the DiT (`TUNE_DIT=0`). README states 40 GB+ for fine-tuning: a partition limit, not a port failure.
- **GPU policy tests with the stand-in backbone** (unmodified `tests/gr00t/policy/test_gr00t_policy_gpu.py`; `TEST_CACHE_PATH/models/GR00T-N1.7-3B` -> the stand-in checkpoint, Qwen linked into the conftest's shared HF cache): **7 passed** (32 s; 130 s on the rocm7.1 wheel), including `test_get_action_deterministic`. Stand-in evidence only.
- **Benchmark with the stand-in backbone** (`benchmark_inference.py --model-path <stand-in of GR00T-N1.7-LIBERO libero_10, rev 6585403> --dataset-path demo_data/libero_demo`, SDPA): eager E2E 111.6 ms (backbone 34.2, action head 71.7), **torch.compile max-autotune E2E 70.5 ms / 14.2 Hz** (action head 27.8 ms). On the rocm7.1 wheel: 12,277 / 12,275 ms. The script labels the device "Radeon" because torch reports "AMD Radeon Graphics" on this host (`/opt/amdgpu/share/libdrm/amdgpu.ids` missing): cosmetic, host-side.
- **Wheel:** `uv build --wheel` -> `gr00t-0.1.0-py3-none-any.whl` builds, but its metadata comes from the root manifest (`torch==2.7.1`, `flash-attn`, `tensorrt-cu12`); see open question 2.
- **CUDA no-regression:** no CUDA source; root manifest/lock/Dockerfile untouched; tf32 guard passes `tf32=True` through when `is_torch_tf32_available()`; test-helper NVIDIA branches first and unchanged. No nvcc compile applies.

### Blocked on model access (nvidia/Cosmos-Reason2-2B, gated; not port failures)

Every GPU test below loads the backbone weights through `Qwen3VLForConditionalGeneration.from_pretrained("nvidia/Cosmos-Reason2-2B")` (checkpoint `config.json` `model_name`) and its processor; the helpers also assert `HF_TOKEN` when their model cache is empty. Not run with the real backbone:
- `tests/gr00t/policy/test_gr00t_policy_gpu.py` (7; passed only with the stand-in, above)
- `tests/gr00t/experiment/test_experiment_run.py::test_experiment_run_single_gpu` (tf32 path shown with the stand-in, above; needs >24 GiB as written)
- `tests/getting_started/test_finetune_new_embodiment_md.py::test_open_loop_eval`
- `tests/scripts/deployment/test_standalone_inference.py` (12: libero, droid, simplerenv_fractal, simplerenv_bridge x 3)
- `tests/examples/test_so100.py`, `tests/examples/test_droid.py` (3)
- `tests/examples/test_libero.py`, `tests/examples/test_simplerenv.py` (3; fine-tune/server with the backbone first)
- `benchmark_inference.py` on the real LIBERO checkpoint (stand-in numbers above)

### Simulator rendering findings (LIBERO itself blocked as above)

- On this CDNA host, Mesa EGL (extracted, `__EGL_VENDOR_LIBRARY_FILENAMES=<job>/root/.../50_mesa.json`, `LIBGL_DRIVERS_PATH=<job>/root/usr/lib/x86_64-linux-gnu/dri`) enumerates 64 EGL devices: 63 radeonsi render nodes (one per CPX partition, all GPUs in the box) and `EGL_MESA_device_software` last (index 63). Context creation on any radeonsi device fails (`radeonsi: error: can't create a graphics context on a compute chip`, `EGL_BAD_ALLOC`); `LIBGL_ALWAYS_SOFTWARE=1` is refused for an explicitly selected hardware device. MuJoCo's `mujoco.egl` lists only the first 10 devices (`eglQueryDevicesEXT(max_devices=10)`), so `MUJOCO_EGL_DEVICE_ID` cannot reach the software device; with the probe patched to list 128, device 63 renders: `llvmpipe (LLVM 20.1.2, 256 bits)`, 128x128 frame, 81.5% nonzero pixels.
- So the plan's "LIBERO renders on llvmpipe on CDNA" does not work out of the box here: robosuite/MuJoCo pick a radeonsi device first. Whoever runs LIBERO on a CDNA host must find how robosuite (LIBERO's pinned version) selects the EGL device, or hide the render nodes (`--device` only `/dev/kfd` plus one node, or a container without `/dev/dri`). RDNA hosts (radeonsi with graphics) should not hit this. Not changed in the fork this round.
- `has_rt_core_gpu()` here: False (gfx942). Simulated topologies: gfx1100 True, gfx1030 True, gfx90a False. `find_nvidia_egl_vendor_file()`: raises with no vendor file; returns Mesa's `50_mesa.json` via `__EGL_VENDOR_LIBRARY_FILENAMES`.

### Not validated

- `docker/Dockerfile.rocm` and `docker/build.sh --profile=rocm`: written, never built (no Docker on fleet jobs; jeff ruling). `bash -n` clean.
- flash-attn opt-in path: not built (above).
- Multi-GPU `examples/finetune.sh`: not run (one GPU pinned).

### Open questions for jeff

1. (Q1, still open) Hugging Face access for `nvidia/Cosmos-Reason2-2B`. Every GPU gate test needs it; the list above is what it blocks.
2. Release wheel: `uv build` takes metadata from the root (CUDA) manifest, so the wheel pins `torch==2.7.1`, `flash-attn`, `tensorrt-cu12` and is not installable as a ROCm wheel; its version is `0.1.0` (upstream never bumps it). Options: (a) the release line's deliverable is the installer + lock (no wheel); (b) a ROCm wheel built from metadata matching `scripts/deployment/rocm/pyproject.toml` with version `0.1.0+rocm.<rev>`, which needs a build-time manifest swap (the shape the Thor installer used to have) or a root-manifest change that breaks byte-identity with upstream. Porter made no change.
3. The rocm7.1 wheel defect (deferral `torch-2.10-rocm7.1-hipblaslt-bf16-gemm-host-stall`): ruling defer/now, and whether to check it on a non-partitioned MI300X before filing.

## Lesson for cuda-to-rocm: a uv project's `uv run` re-syncs the CUDA lock over a separate ROCm environment

For `strategy-b-torch.md` (packaging). A project that keeps its CUDA dependencies in the root `pyproject.toml`/`uv.lock` and gets a ROCm environment from a second manifest (`uv sync --project <dir>`) loses that environment the first time anything runs `uv run` in the repo root: uv syncs the root lock into the project environment, replacing the ROCm torch with the CUDA build (and here installing a CUDA flash-attn wheel). Test suites that forward the active venv to `uv run` subprocesses (`UV_PROJECT_ENVIRONMENT=$VIRTUAL_ENV`) do it silently mid-run. Fix: export `UV_NO_SYNC=1` in the ROCm activation script and image. Symptom to recognize: `torch.version.cuda` set and `torch.cuda.is_available()` False in an env installed as ROCm. Recovering needs a fresh venv, because `triton` and `triton-rocm` install into the same `triton/` directory and uninstalling one leaves the other broken (`module 'triton' has no attribute 'language'`). (Isaac-GR00T-n1.7, uv 0.12)

## Lesson for cuda-to-rocm: torch 2.10.0+rocm7.1 wheel stalls ~0.5 s per bf16 matmul with a row-major weight

For `libraries.md` (or `performance.md`). With PyTorch's `2.10.0+rocm7.1` wheel on MI300X (gfx942, CPX partition), bf16/fp16 `torch.mm`/`bmm`/`addmm` with the second operand row-major `[K,N]` take ~0.5 s of host time per call in hipBLASLt while the kernel takes microseconds; `F.linear` (weight `[N,K]`) and fp32 are fast. Symptom: a model with per-category weight tensors used through `torch.bmm` (or `x @ W`) runs 100x slow, the profiler shows `aten::bmm` dominating self-CPU time with tiny device time, and torch.compile does not help. The `2.10.0+rocm7.0` wheel (same arch list) does not have it. Check a candidate wheel with a 3-line timing of `x @ W` in bf16 before pinning it. (Isaac-GR00T-n1.7, 2026-12-04)

## Lesson for cuda-to-rocm: Mesa's software EGL device is last, and MuJoCo only looks at the first 10

For `platform-limits.md`. On a CDNA (compute-only) host, headless EGL rendering must use Mesa's llvmpipe software device, because radeonsi cannot create a graphics context on a compute chip (`EGL_BAD_ALLOC`). Mesa lists one EGL device per DRM render node and the software device after all of them; a partitioned MI300X box exposes dozens of render nodes, and `mujoco.egl` enumerates only `max_devices=10`, so `MUJOCO_EGL_DEVICE_ID` cannot select it and the default picks a radeonsi device. Expose fewer render nodes to the process (container `--device` list) or select the software device by enumerating all devices. `LIBGL_ALWAYS_SOFTWARE=1` does not apply to an explicitly selected hardware device. (Isaac-GR00T-n1.7)

## Lesson for moat-porting: a fleet job without root can still get FFmpeg and Mesa runtime libraries

For the Fleet hosts section. Private apt (`APT_CONFIG` with `Dir::State::lists`/`Dir::Cache` in the job dir, `Dir::State::status "/var/lib/dpkg/status"`, `Debug::NoLocking "true"`), `apt-get update`, `apt-get install --download-only -y --no-install-recommends ffmpeg libegl1 libegl-mesa0 libgl1-mesa-dri mesa-vulkan-drivers ...`, `dpkg-deb -x` each deb into `<job>/root`, then `LD_LIBRARY_PATH=<job>/root/usr/lib/x86_64-linux-gnu` (plus `__EGL_VENDOR_LIBRARY_FILENAMES` and `LIBGL_DRIVERS_PATH` for Mesa). An installer that checks `dpkg -s` before apt can run unmodified with a job-local `dpkg` shim. When the project pins a Python the job venv does not have, a uv venv inside `$FLEET_VENV` (with `UV_PYTHON_INSTALL_DIR` in the job dir) keeps the guard and the shared env intact. (Isaac-GR00T-n1.7)
