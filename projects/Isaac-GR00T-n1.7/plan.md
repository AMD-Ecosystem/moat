# Isaac-GR00T-n1.7 port plan

Planned 2026-12-04 on linux-gfx942 (headless fleet job, no GPU used) against upstream tag `n1.7-release` = `23ace64f17aa5015259b8609d371eb61a357c776` (2026-04-17), which is also the fork's `mirror-n1.7` and `release/n1.7.amd0` tips.

Starting point was the `Isaac-GR00T` project's plan (2026-12-02, upstream `main` 708617f). Every claim below was re-derived at the tag; where the tag differs from `main` it says so. The differences that change the port: the tag pins Python 3.10 / torch 2.7.1 / torchvision 0.22.1 / flash-attn 2.7.4.post1 / torchcodec 0.4.0 (not 2.9.0 / 2.8.3 / 0.10.0), it has no `tools/check_manifest_alignment.py`, no `multigpu` or `edge_device` markers, and no RoboCasa tests.

**One decision from Jeff is still open (Hugging Face access, carried over from the `Isaac-GR00T` Q3) and one waiver needs recording; see notes.md "Planning 2026-12-04", top of section.** Neither changes this plan's file list. The porter can start; no GPU test can pass until Q1 there is answered.

## Project

- Name: Isaac-GR00T-n1.7 (GR00T N1.7: Qwen3-VL backbone `nvidia/Cosmos-Reason2-2B` + flow-matching DiT action head)
- Upstream: https://github.com/NVIDIA/Isaac-GR00T, tag `n1.7-release` (releases are tags only)
- Fork: https://github.com/AMD-Ecosystem/Isaac-GR00T; pristine `mirror-n1.7` (= tag), port branch `release/n1.7.amd0`
- Delivery: release line (`fork-release`, jeff 2026-12-04); approval tags `n1.7-release+rocm.<rev>`. Nothing goes upstream.

## Existing AMD support

None, re-checked for the tag: no ROCm/AMD/HIP text anywhere in the tree (`git grep -i -E '\brocm\b|\bhip\b|\bamd\b'` hits one licence line in `ATTRIBUTIONS.md`), and the intake for the parent project found no upstream issue, PR or other AMD fork. The layers underneath are AMD-supported: PyTorch ROCm wheels, flash-attention's own ROCm backends (dispositioned `already-supported`), DeepSpeed's ROCm support. Decision: port. No NVIDIA-tuned kernels live in this tree, so the mechanical-versus-AMD-native question does not arise; the only performance choice is the attention backend (below).

## Build classification

Pure Python package, no compiled code. `ext_type` is `python-pytorch` (already recorded at intake; confirmed).

Evidence at the tag: `pyproject.toml` uses `setuptools.build_meta` with `packages.find include = ["gr00t*"]`; `git ls-files '*.cu' '*.cuh' '*.cpp' '*.c'` is empty (304 tracked files); `utils/surface.py generate` found 0 CUDA files and 0 build components.

What is CUDA-bound is the packaging. Root `pyproject.toml` at the tag (`requires-python = "==3.10.*"`):
- `torch==2.7.1`, `torchvision==0.22.1` from the explicit `pytorch-cu128` index (`[tool.uv.sources]`, Linux);
- `flash-attn==2.7.4.post1` unconditionally, with `[tool.uv.sources]` URLs to the `+cu12torch2.7` GitHub release wheels on x86_64 and an in-repo aarch64 wheel;
- `tensorrt-cu12>=10.15.1.29` on x86_64 (`tensorrt-cu13` on aarch64);
- `torchcodec==0.4.0` on x86_64, `deepspeed==0.17.6`, `transformers==4.57.3`, `diffusers==0.35.1`, `numpy==1.26.4`;
- `[tool.uv] required-environments` = Linux x86_64 and Linux aarch64 only.

`uv.lock` resolves all of that, so a plain `uv sync` (what the README tells dGPU users to run, and what `scripts/deployment/dgpu/install_deps.sh` and `docker/Dockerfile` run) installs CUDA torch, cu12 flash-attn and TensorRT on an AMD host. `dgpu/install_deps.sh` also installs `cuda-toolkit-12-8` from NVIDIA's apt repo for DeepSpeed.

## Port strategy

Neither Strategy A nor B: nothing to hipify. The port is a ROCm install path plus the runtime fixes a ROCm PyTorch needs.

### Install vehicle

The tag already has upstream's per-platform manifest pattern, without the alignment checker that `main` later added: `scripts/deployment/{spark,thor,orin}/` each carry a self-contained `pyproject.toml` + `uv.lock` + `install_deps.sh` (and a Dockerfile), consumed in place with `uv sync --project "$SCRIPT_DIR" --no-install-project --extra dev` followed by `uv pip install --no-deps -e "$REPO_ROOT"` (spark `install_deps.sh`, "consumed in place ... we no longer copy them over the repo root"). The ROCm path is a fourth such platform, `scripts/deployment/rocm/`. This is the least invasive choice because:
- the root `pyproject.toml`, `uv.lock`, `docker/Dockerfile` and every CUDA install path stay byte-identical, so the CUDA install cannot regress and a later `sync-branch` round from a newer upstream tag never conflicts on the lock file;
- it is the shape upstream already uses for non-default hardware, so a reader finds ROCm where they find Spark and Thor;
- the alternative, markers inside the root manifest, cannot express it: uv has no environment marker that tells a ROCm host from a CUDA host on the same x86_64 Linux, so a root-manifest change would have to replace the CUDA index or add a uv extra/conflict group that rewrites the root lock.

With no alignment checker at the tag there is no registry to update; the ROCm manifest copies the root's non-hardware pins verbatim and the porter diffs them by hand (recorded in notes) so the two cannot silently drift.

### Torch version (planner choice; a reviewer may challenge it)

Checked live on download.pytorch.org 2026-12-04 (cp310 x86_64 wheels):
- the tag's exact pins exist: `torch 2.7.1+rocm6.3` / `torchvision 0.22.1+rocm6.3` (also `+rocm6.2.4`);
- `torch 2.10.0` exists as `+rocm7.0` and `+rocm7.1`, with `torchvision 0.25.0+rocm7.1` and `pytorch-triton-rocm 3.5.x` on the same index; newer `2.11`..`2.14` exist on rocm7.1/rocm7.2.

Arch coverage, from PyTorch's release build script (`.ci/docker/manywheel/build.sh`, `PYTORCH_ROCM_ARCH`): v2.7.1 builds `gfx900;gfx906;gfx908;gfx90a;gfx942;gfx1030;gfx1100;gfx1101;gfx1102;gfx1200;gfx1201`; v2.10.0 adds `gfx950;gfx1150;gfx1151`.

The ROCm manifest uses **`torch==2.10.0`, `torchvision==0.25.0` from `https://download.pytorch.org/whl/rocm7.1`, `torchcodec==0.10.0` from PyPI, Python 3.10**. Reasons:
1. The tag itself already runs this code on torch 2.10.0 + torchvision 0.25.0 + torchcodec 0.10.0 + transformers 4.57.3: that is exactly `scripts/deployment/spark/pyproject.toml` at `23ace64` (Thor: the same with transformers 4.57.6). So it is a combination upstream ships at this release, not an untested bump.
2. `+rocm6.3` has no gfx950 (MI355) or gfx1151 code objects and is a December-2024 ROCm; a release line made today should run on current AMD hardware.
3. PyPI has `torchcodec 0.10.0` cp310 manylinux_2_28 x86_64 (checked), so Python can stay at the tag's 3.10, which also matches `docker/Dockerfile` and the simulator venvs (`uv venv --python 3.10`).

Fallback if 2.10 shows a defect the tag's code trips on: `torch==2.7.1+rocm6.3` / `torchvision==0.22.1+rocm6.3` / `torchcodec==0.4.0`, which loses gfx950 and gfx1151; the porter records why if it comes to that. A validator may add evidence on a TheRock torch as an extra run, recorded as such; the documented path is the pytorch.org rocm7.1 wheel.

### Attention backend

At the tag, `Gr00tN1d7Config.use_flash_attention` defaults to `True` (`gr00t/configs/model/gr00t_n1d7.py:49`), and `Qwen3Backbone.__init__` (`gr00t/model/modules/qwen3_backbone.py:66-76`) uses `attn_implementation="flash_attention_2"` only when `import flash_attn` succeeds, otherwise `"sdpa"` with a warning. The DiT head always calls `F.scaled_dot_product_attention` (`gr00t/model/modules/dit.py`). So:
- **Default ROCm install: no flash-attn.** The backbone takes upstream's own SDPA fallback (AOTriton flash/mem-efficient kernels on ROCm). Upstream code running as designed, no ROCm branch.
- **Opt-in:** `install_deps.sh` builds flash-attention from source when asked (`GR00T_ROCM_FLASH_ATTN=1`; the name is the porter's), caching the wheel under `GROOT_CACHE_DIR` the way the Spark installer does. CK backend with `GPU_ARCHS` from the detected GPU on gfx90a/gfx942/gfx950; Triton AMD backend (`FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE`, needed again at run time) on RDNA. Version: try the tag's `2.7.4.post1` first; if it does not build against torch 2.10 or lacks CK kernels for the arch (gfx950), use `v2.8.3`, and record which.
- Known defect on the Triton route: flash-attn 2.8.3's Triton AMD backend computes wrong dq/dk for a non-contiguous dout (deferral `flash-attn-2.8.3-triton-amd-bwd-dout-strides`, ruled defer). GR00T's default fine-tune freezes the backbone (`tune_llm=False`, `tune_visual=False`, `tune_top_llm_layers=0`; all GPU tests set these), so no backward pass runs through flash-attn by default. The README states the Triton route is for inference and frozen-backbone fine-tuning, or the installer refuses it when asked to tune the backbone; porter picks one and records it.

`depends_on: ["flash-attention"]` is satisfied: `moatlib.py deps` reads `Isaac-GR00T-n1.7: depends_on=['flash-attention'] -> READY (deps complete)` (its record is `unclaimed`; `data/dispositions.json` has `dao-ailab/flash-attention` dispositioned `already-supported`, jeff 2026-11-10). It is an optional runtime backend here; leave the record as is.

## CUDA surface inventory

No kernels, warp intrinsics, textures or direct CUDA library calls. Device-relevant Python at the tag, each mapped:

| site | what | ROCm |
|---|---|---|
| `gr00t/experiment/experiment.py:226` | `TrainingArguments(tf32=config.training.tf32)`; default `True` (`configs/training/training_config.py:51`); `test_experiment_run.py:128` sets it explicitly | **Breaks.** transformers 4.57.3 `training_args.py:1853-1862` raises `ValueError("--tf32 requires Ampere or a newer GPU arch, cuda>=11 and torch>=1.7")` when `is_torch_tf32_available()` is false, which it is whenever `torch.version.cuda is None` (`utils/import_utils.py:741`), i.e. on every ROCm torch. Re-read from the v4.57.3 tag 2026-12-04. Every fine-tune fails before step 0. Fix below. |
| `gr00t/model/modules/dit.py:29-34` | `get_device_capability() == (12, 1)` forces math SDPA on Spark | Harmless: ROCm reports gfx major/minor (gfx942 -> (9,4), gfx1201 -> (12,0), gfx1151 -> (11,5)); no AMD part reports (12,1). `GR00T_DIT_SDPA_MODE` still works. |
| `gr00t/experiment/experiment.py:124`, `dist_utils.py` | `init_process_group(backend="nccl")` + `torch.cuda.set_device` under torchrun | `nccl` maps to RCCL in ROCm torch. No change. |
| `experiment.py:197-200`, `configs/deepspeed/zero{2,3}_config.json` | DeepSpeed only when `num_gpus > 1` and not `use_ddp` | DeepSpeed 0.17.6 from PyPI (sdist, ops unbuilt). ZeRO-2 with HF's optimizer needs no DeepSpeed CUDA op. Risk: its import probes `CUDA_HOME` (README line 165 already warns of this on CUDA); the installer exports `ROCM_HOME` if needed. |
| `training_config.py` | `optim="adamw_torch_fused"` default | Fused AdamW is supported in ROCm torch. |
| `gr00t/utils/video_utils.py` | torchcodec CPU decode | PyPI torchcodec 0.10.0 against ROCm torch 2.10.0 must load (`test_torchcodec_import.py`). |
| `examples/finetune.sh:154-158` | `CUDA_VISIBLE_DEVICES` default, `torchrun` | ROCm torch honors `CUDA_VISIBLE_DEVICES`. No change. |
| `tests/test_support/runtime.py:487-507` | `has_rt_core_gpu()` asks `nvidia-smi` for RTX/L40/L4 names | On AMD always False, so the SimplerEnv rollout is skipped and only server start is tested. In scope (jeff ruling): add an AMD branch. |
| `tests/test_support/runtime.py:510-521` | `find_nvidia_egl_vendor_file()` globs `*nvidia*.json` under glvnd `egl_vendor.d`, raises otherwise | LIBERO test fails at its first line on any non-NVIDIA host. In scope (jeff ruling): accept a Mesa vendor file. |
| `gr00t/eval/rollout_policy.py:396`, `scripts/deployment/*trt*`, `build_tensorrt_engine.py`, `export_onnx_n1d7.py` | TensorRT engines | Out of scope (jeff 2026-11-12 ruling, carried over); imported lazily, never reached by in-scope tests. |

## Risk list

1. **tf32 ValueError** (above): certain, blocks all fine-tuning. Shared-code fix.
2. **Gated backbone.** `nvidia/Cosmos-Reason2-2B` is gated (Hub API `"gated": "auto"`, checked 2026-12-04); `nvidia/GR00T-N1.7-3B` and `nvidia/GR00T-N1.7-LIBERO` are not. Every GPU test downloads the backbone's config/processor, and so do some non-GPU tests (`test_gr00t_processor.py`, `test_variable_image_size.py`, `test_gr00t_policy.py`, `test_policy_md.py`); `runtime.hf_hub_download_cmd` asserts on `HF_TOKEN`. No fleet job has one. Notes Q1.
3. **torch 2.10 against code pinned to 2.7.1.** Mitigated by upstream's own Spark manifest at the tag; fallback above.
4. **torchcodec wheel against ROCm torch.** PyPI torchcodec is a CPU build linked to libtorch; if it fails to load on the ROCm wheel, build torchcodec 0.10.0 from source in the installer (the Spark installer has that code path) rather than repinning.
5. **DeepSpeed import on ROCm** (`CUDA_HOME` probe). Single-GPU tests do not configure DeepSpeed, but transformers/accelerate may import it once installed. Installer exports `ROCM_HOME`; a 2-GPU `examples/finetune.sh` run is the only multi-GPU evidence (no multi-GPU test at the tag).
6. **Numerics.** GPU tests check keys, shapes, finiteness, bounds and run-to-run determinism, not stored CUDA outputs. `test_get_action_deterministic` needs bitwise-repeatable inference; if it fails, look at nondeterministic SDPA/hipBLASLt algorithm selection before blaming the port.
7. **Simulator rendering on AMD.** LIBERO (robosuite/MuJoCo) needs EGL with `EGL_EXT_platform_device`; Mesa provides it (radeonsi on RDNA, and an llvmpipe software device). CDNA parts have no graphics engine, so on a wave64 host the simulator renders on llvmpipe while the policy server runs on the GPU, which is what the test exercises; record which EGL device rendered. SimplerEnv (SAPIEN 2.2.2) needs Vulkan; on RDNA RADV provides it and the RT check should pass; on CDNA the rollout is skipped exactly as upstream skips it on A100/H100. The sim client venvs (`setup_libero.sh` installs PyPI `torch==2.5.1`, `setup_SimplerEnv.sh` `torchvision==0.22.0`) get CUDA builds of torch that run on CPU on an AMD host; confirm the client never asks for a GPU before treating that as fine. A host without `/dev/dri` render nodes or Mesa is an environment gap, not a port failure (jeff ruling).
8. **flash-attn CK build time** (tens of minutes per arch on a shared host): cap `MAX_JOBS`, cache the wheel.
9. **Memory**: inference 16 GB+, fine-tune 40 GB+ (README). Fine-tune tests run 1-2 steps at batch 2; a 24 GB RDNA card may still OOM in the 3B fine-tune, which is a hardware limit recorded with the measured peak, not a port failure.
10. **FFmpeg**: torchcodec 0.10 needs FFmpeg 4-7; Ubuntu 22.04 ships 4.4, 24.04 ships 6.1. Installer installs `ffmpeg` via apt as the dGPU installer does.
11. **Git LFS**: `demo_data/` is LFS; the fork clone needs `git lfs pull` (moat-porting: "git lfs install --local" vs the freeze hook).
12. **Submodules**: `external_dependencies/{LIBERO,SimplerEnv}` are submodules (`.gitmodules`); the sim setup scripts init them. `external_dependencies/robocasa` is also a submodule but nothing at the tag uses it.

## File-by-file change list

All on `release/n1.7.amd0`. Commit titles carry `[ROCm]` only where the change is ROCm-specific.

1. `scripts/deployment/rocm/pyproject.toml` (new): self-contained, modeled on `scripts/deployment/spark/pyproject.toml` and on the root manifest. Every non-hardware pin copied from the root at the tag (transformers 4.57.3, diffusers 0.35.1, numpy 1.26.4, peft 0.17.1, av 16.1.0, datasets 3.6.0, ...); `requires-python = "==3.10.*"`; `torch==2.10.0`, `torchvision==0.25.0` (and `pytorch-triton-rocm`) from an explicit `pytorch-rocm7.1` index; `torchcodec==0.10.0`; `deepspeed==0.17.6`; `onnx` kept (pure Python, used by the export script's imports); no `flash-attn`, no `tensorrt*`, no `triton` (ROCm torch pulls `pytorch-triton-rocm`); `required-environments` Linux x86_64 only; same `dev` extra and `[tool.pytest.ini_options]`/ruff blocks as the Spark manifest.
2. `scripts/deployment/rocm/uv.lock` (new): `uv lock --project scripts/deployment/rocm`.
3. `scripts/deployment/rocm/install_deps.sh` (new), modeled on the Spark installer: x86_64 check, apt `ffmpeg libaio-dev`, uv bootstrap, `UV_PROJECT_ENVIRONMENT` default `$REPO_ROOT/.venv`, `uv sync --project "$SCRIPT_DIR" --no-install-project --extra dev`, `uv pip install --no-deps -e "$REPO_ROOT"`, the optional flash-attn build, `ROCM_HOME` export for DeepSpeed if needed. No CUDA toolkit step.
4. `scripts/activate_rocm.sh` (new, only if something must be set per shell, such as `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE`), following `activate_spark.sh`. Skip if nothing needs setting.
5. `gr00t/experiment/experiment.py`: pass `tf32=config.training.tf32 and is_torch_tf32_available()` (from `transformers.utils`), with one `logger.warning` when tf32 was requested but is unavailable. Platform-neutral (it also fixes pre-Ampere CUDA GPUs), so no `[ROCm]` prefix. Do not change the config default or the tests.
6. `tests/test_support/runtime.py` (jeff ruling, simulator tests in scope):
   - `find_nvidia_egl_vendor_file()`: keep the NVIDIA search first; otherwise accept a Mesa vendor file (`*mesa*.json`) or a file named by `__EGL_VENDOR_LIBRARY_FILENAMES`; update the error text. Keep the function name (the test imports it) or rename it and its one call site in `tests/examples/test_libero.py:230`; porter's choice, smaller diff preferred.
   - `has_rt_core_gpu()`: when `nvidia-smi` is absent, report True for an AMD GPU with ray accelerators (RDNA2 and later: gfx103x, gfx11xx, gfx12xx), e.g. from `torch.cuda.get_device_properties(0).gcnArchName` or `rocminfo`; CDNA (gfx9xx) stays False, matching upstream's treatment of compute-only data-center GPUs.
7. `docker/Dockerfile.rocm` (new, jeff ruling): a `rocm/dev-ubuntu-22.04` (ROCm 7.1) base, Python 3.10, runs `scripts/deployment/rocm/install_deps.sh` with `UV_PROJECT_ENVIRONMENT=/workspace/.venv`, Mesa EGL/Vulkan (`libegl1 libegl-mesa0 mesa-vulkan-drivers`) instead of the NVIDIA vendor JSONs, `MUJOCO_GL=egl PYOPENGL_PLATFORM=egl`; `docker run --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host` in its header and in `docker/README.md`. `docker/build.sh` selects Dockerfiles by `--profile=` (`thor`, ...); add a `rocm` profile there. Recorded not validated until jeff or a Docker-capable host builds and runs it.
8. `README.md`: an "AMD GPUs (ROCm)" subsection under Set Up the Environment beside Spark/Thor/Orin: supported GPUs as validated, `bash scripts/deployment/rocm/install_deps.sh`, the flash-attn opt-in and its RDNA caveat, the TensorRT note (PyTorch inference path only), the Docker file. The "CUDA / Python per platform" line gains the ROCm row. No device-selection variables in front of example commands.
9. `scripts/deployment/README.md`: one row in the platform table pointing at the ROCm section; state that the TensorRT sections do not apply on ROCm.

No change to the root `pyproject.toml`, `uv.lock`, `docker/Dockerfile`, any model code, or any CUDA path.

## Build commands

```bash
git clone https://github.com/AMD-Ecosystem/Isaac-GR00T && cd Isaac-GR00T
git checkout release/n1.7.amd0 && git lfs pull
bash scripts/deployment/rocm/install_deps.sh                            # default: SDPA backbone
GR00T_ROCM_FLASH_ATTN=1 bash scripts/deployment/rocm/install_deps.sh    # flash-attn evidence run
source .venv/bin/activate
python -c "import torch, gr00t; print(torch.__version__, torch.version.hip, torch.cuda.get_arch_list(), torch.cuda.get_device_name())"
```

On a fleet job, set `UV_PROJECT_ENVIRONMENT=$FLEET_VENV` (nothing installs outside the job venv) and keep `HIP_VISIBLE_DEVICES` as dispatched. Nothing is compiled except the optional flash-attn wheel. The release wheel the line ships is `uv build` of the pure-Python `gr00t` package plus the ROCm manifest; it carries no device code.

## Test plan

Prerequisite for every GPU test, and for the non-GPU tests named in risk 2: `HF_TOKEN` for an account that accepted the `nvidia/Cosmos-Reason2-2B` terms, or a pre-staged HF cache (notes Q1). Upstream's `tests/conftest.py` sets `GROOT_HF_LOCAL_FIRST=1`, so a populated `HF_HOME` is used first.

**Non-GPU regression (every platform):**

```bash
pytest -m "not gpu" tests/
```

Record pass/fail/skip counts. If anything fails, run the same command on unmodified `mirror-n1.7` in the same environment so a pre-existing failure is not charged to the port. `test_trt_pipeline.py`'s two non-GPU cases only run `build_trt_pipeline.py --help` and the missing-`--model-path` error; they are in this set, and if they fail for want of `tensorrt` that is recorded as out of scope, not a port failure.

**GPU gate (each platform, SDPA default install, `-p no:xdist` is harmless here and keeps one GPU):**

```bash
pytest tests/gr00t/utils/test_torchcodec_import.py
pytest tests/gr00t/policy/test_gr00t_policy_gpu.py
pytest tests/gr00t/experiment/test_experiment_run.py       # single test: test_experiment_run_single_gpu (tf32=True)
pytest tests/getting_started/test_finetune_new_embodiment_md.py
pytest -m gpu tests/scripts/deployment/test_standalone_inference.py
pytest tests/examples/test_so100.py tests/examples/test_droid.py
hf download nvidia/GR00T-N1.7-LIBERO --local-dir checkpoints/GR00T-N1.7-LIBERO
python scripts/deployment/benchmark_inference.py --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10   # eager + torch.compile, no TensorRT
```

`benchmark_inference.py` is the torch.compile coverage (Triton on ROCm); record eager and compiled latencies.

**Simulator tests (in scope, jeff ruling; the tag has two, see notes):**

```bash
pytest tests/examples/test_libero.py
pytest tests/examples/test_simplerenv.py
```

On RDNA: Mesa radeonsi EGL and RADV Vulkan; the SimplerEnv rollout must run (the patched RT check returns True) and print `results:` / `success rate:`. On CDNA: LIBERO renders through Mesa's software EGL device; SimplerEnv checks server start only, as upstream does on compute-only GPUs. Record the EGL vendor and Vulkan driver each run used. A host without render nodes or Mesa records the tests as an environment gap.

**flash-attn (one wave64 platform, CK build):** rerun `test_gr00t_policy_gpu.py`, `test_experiment_run.py` and `test_finetune_new_embodiment_md.py` with flash-attn installed; confirm from the log that the "Falling back to sdpa" warning is absent. On wave32, the Triton-route build plus the policy test is extra evidence, not a gate.

**Multi-GPU (extra evidence, one wave64 job with 2+ GPUs):** the tag has no multi-GPU test. Run `examples/finetune.sh` with `NUM_GPUS=2` and a 2-step `MAX_STEPS` on `demo_data` (torchrun, RCCL, DeepSpeed ZeRO-2 since `use_ddp` defaults off). Not a gate.

**Docker:** `docker build -f docker/Dockerfile.rocm -t gr00t-rocm .` and the GPU policy test inside it; owed until jeff or a Docker-capable host runs it.

**Excluded:** TensorRT tests (`test_trt_pipeline.py::test_trt_full_pipeline`) and every TensorRT/ONNX deployment path.

**CUDA no-regression:** root manifest, lock file, `docker/Dockerfile` and every CUDA install path untouched; the only shared-code change is the tf32 guard, which passes `tf32=True` through unchanged on an Ampere+ CUDA GPU. Check with `uv lock --check` of the root project on the port branch (no GPU needed) and the non-GPU suite. No nvcc compile because there is no CUDA source; the test-helper edits keep the NVIDIA branches first and unchanged.

## Open questions

For jeff: notes.md "Planning 2026-12-04" (Q1 Hugging Face access, Q2 the Windows waiver on this line). Planner-level choices a reviewer may challenge: torch 2.10.0+rocm7.1 rather than the tag's 2.7.1 (available as +rocm6.3); flash-attn opt-in rather than default; the ROCm manifest under `scripts/deployment/rocm/` rather than markers in the root manifest; Mesa software EGL as the LIBERO rendering stack on CDNA hosts.
