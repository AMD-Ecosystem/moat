# Isaac-GR00T port plan

Planned 2026-12-02 on linux-gfx942 against upstream `main` at `708617f5716c63fc0a327391492ea2b91977ae90` (2026-11-17), which is also the fork's `main` tip.

**Three decisions from Jeff are open (notes.md, "Planning 2026-12-02", top of section). The porter must not start until they are ruled.** This plan is written so that each answer changes only the items it names.

## Project

- Name: Isaac-GR00T (GR00T N1.7: Qwen3-VL backbone `nvidia/Cosmos-Reason2-2B` + flow-matching DiT action head)
- Upstream: https://github.com/NVIDIA/Isaac-GR00T, default branch `main`; release tags `n1-release` .. `n1.7-release`, a `release` branch
- Fork: https://github.com/AMD-Ecosystem/Isaac-GR00T, port branch `moat-port` (base depends on Q2)
- Delivery: fork-only (Jeff, 2026-11-23). NVIDIA owns upstream; nothing is sent upstream (no PR, issue or comment).

## Existing AMD support

None. No upstream issue or PR mentions ROCm/AMD, no fork under ROCm or AMD-Ecosystem other than ours, no AMD text in the docs (intake, 2026-11-12; re-checked the fork tip equals upstream). The pieces underneath are AMD-supported: PyTorch ROCm wheels, flash-attention's own ROCm backends (dispositioned `already-supported`), DeepSpeed ROCm support. Decision: port; there is nothing authoritative to validate instead.

No NVIDIA-tuned kernels live in this tree, so the mechanical-versus-AMD-native question does not arise. The only performance-relevant choice is the attention backend (SDPA via AOTriton versus flash-attn CK), covered below.

## Build classification

Pure Python package, no compiled code: `ext_type` recorded as `python-pytorch`.

Evidence: `pyproject.toml` uses `setuptools.build_meta` with `packages.find include = ["gr00t*"]`; no `.cu`/`.cuh`/`.cpp`, no `CUDAExtension`, no `setup.py` building an extension (`gr00t/model/gr00t_n1d7/setup.py` is a model-pipeline module, not a build script). `utils/surface.py generate` found 0 CUDA files and 0 build components.

What is CUDA-bound is the packaging: `pyproject.toml` hard-depends on `flash-attn==2.8.3` with `[tool.uv.sources]` URLs to cu12 wheels, `tensorrt-cu12` and `tensorrt-cu12-libs` on every x86_64 install, torch/torchvision from the `pytorch-cu128` index, and `uv.lock` resolves all of that. A plain `uv sync` therefore installs a CUDA torch and the TensorRT wheels on an AMD host.

## Port strategy

Neither Strategy A nor B: there is nothing to hipify. The port is a ROCm install path plus the runtime fixes a ROCm PyTorch needs, following upstream's own per-platform pattern.

Upstream already ships self-contained per-platform manifests consumed in place with `uv sync --project scripts/deployment/<platform> --no-install-project` (Spark, Thor, Orin: `pyproject.toml` + `uv.lock` + `install_deps.sh`), checked against the root manifest by `tools/check_manifest_alignment.py` (live gate in `tests/tools/test_manifest_alignment.py`). The ROCm path is a fifth platform in that pattern, `scripts/deployment/rocm/`. The root `pyproject.toml` and `uv.lock` stay byte-identical, so the CUDA install is untouched and later upstream syncs do not conflict on the lock file.

### Torch version

Upstream root pins `torch==2.9.0` / `torchvision==0.24.0`. A ROCm torch 2.9.0 exists only as `+rocm6.4` (download.pytorch.org/whl/rocm6.4, checked 2026-12-02), which has no gfx950 code objects and is several ROCm releases old. The ROCm manifest uses **`torch==2.10.0` / `torchvision==0.25.0` from `https://download.pytorch.org/whl/rocm7.1`** (both cp312 x86_64 wheels present; `pytorch-triton-rocm` 3.5.x on the same index), with `torchcodec==0.10.0` from PyPI. This is the same torch/torchvision/torchcodec triple upstream's own Spark manifest ships with the same `transformers==4.57.3`, so it is a combination upstream already supports, and it covers gfx90a, gfx942, gfx950, gfx1100 and gfx120x. `torch`, `torchvision`, `torchcodec`, `triton`, `flash-attn`, `deepspeed`, `tensorrt*` and `nvidia-*` are auto-skipped "HW-tied" names in the alignment checker, so this divergence needs no allowlist entry.

A validator may add evidence on a TheRock 10.x torch (2.12+) as an extra run, recorded as such; the documented path is the pytorch.org rocm7.1 wheel.

### Attention backend

`Gr00tN1d7Config.use_flash_attention` defaults to `True`, and `qwen3_backbone.py:168` uses `flash_attention_2` only when `import flash_attn` succeeds, otherwise SDPA with a warning. The DiT head always uses `F.scaled_dot_product_attention`. So:

- Default ROCm install: no flash-attn; the backbone takes upstream's SDPA fallback (AOTriton flash/mem-efficient kernels on ROCm). This is upstream code running as designed, not a ROCm special case.
- Opt-in: `install_deps.sh` builds flash-attention v2.8.3 from source when asked (`GR00T_ROCM_FLASH_ATTN=1`, name is the porter's choice): CK backend for gfx90a/gfx942/gfx950 (`GPU_ARCHS` from the detected GPU), Triton AMD backend (`FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE`, needed again at run time) on RDNA. Wheel cached under `GROOT_CACHE_DIR` like `build_flash_attn.sh` does for Spark. Not the CUDA `build_flash_attn.sh` itself, which is nvcc/arch-list specific.
- Known defect on the Triton route: flash-attn 2.8.3's Triton AMD backend computes wrong dq/dk for a non-contiguous dout (deferral `flash-attn-2.8.3-triton-amd-bwd-dout-strides`, ColossalAI). GR00T's default fine-tune freezes the backbone (`tune_llm=False`, `tune_visual=False`, `tune_top_llm_layers=0`), so no backward pass runs through flash-attn by default; README text must say the Triton route is inference/frozen-backbone only until a flash-attn release carries the fix, or the installer must refuse the Triton route when the backbone is tuned. Porter picks one and records it.

`depends_on: ["flash-attention"]` is satisfied: `moatlib.py deps` reports READY (the dependency is dispositioned `already-supported`, Jeff 2026-11-10). It is an optional runtime backend here rather than a hard build dependency; leave the record as is.

## CUDA surface inventory

No kernels, no warp intrinsics, no textures, no CUDA libraries called directly. Device-relevant Python, each mapped:

| site | what | ROCm |
|---|---|---|
| `gr00t/experiment/experiment.py:289` | `TrainingArguments(tf32=config.training.tf32)`, default `True`; tests set it explicitly (`test_experiment_run.py:135`, `_run_distributed_experiment.py:84`) | **Breaks.** transformers 4.57.3 `training_args.py:1853-1862` raises `ValueError("--tf32 requires Ampere ...")` when `is_torch_tf32_available()` is false, and that returns false whenever `torch.version.cuda is None` (`utils/import_utils.py:741`), i.e. every ROCm torch. Every fine-tune fails before step 0. Fix below. |
| `gr00t/model/modules/dit.py:33` | `get_device_capability() == (12, 1)` forces math SDPA on Spark | Harmless: ROCm reports gfx major/minor (gfx942 -> (9,4), gfx1201 -> (12,0), gfx1151 -> (11,5)); no AMD part reports (12,1). `GR00T_DIT_SDPA_MODE` override still works. |
| `qwen3_backbone.py:206-240` | Conv3d `channels_last_3d` hook (cuDNN perf workaround) | Numerically equivalent everywhere; MIOpen path. Watch only for speed. |
| `experiment.py:143-153`, `dist_utils.py`, `sharded_mixture_dataset.py` | `init_process_group(backend="nccl", device_id=...)` | `nccl` maps to RCCL in ROCm torch. No change. |
| `experiment.py:258-262`, `configs/deepspeed/zero2_config.json` | DeepSpeed ZeRO-2 when `num_gpus > 1` and not `use_ddp`; optimizer comes from HF (`adamw_torch_fused`, `zero_allow_untested_optimizer`) | DeepSpeed 0.17.6 sdist installs with ops unbuilt; ZeRO-2 with an external torch optimizer needs no DeepSpeed CUDA op. Risk: any JIT op build needs `ROCM_HOME`/hipcc. |
| `training_config.py:55` | `optim="adamw_torch_fused"` | Fused AdamW is supported in ROCm torch. |
| `gr00t/utils/video_utils.py` | torchcodec CPU decode | PyPI `torchcodec==0.10.0` x86_64 wheel against ROCm torch 2.10: must load (`test_torchcodec_import.py`). Risk: the wheel resolving a CUDA-only torch library. |
| `tests/conftest.py:65-91` | xdist workers pinned via `CUDA_VISIBLE_DEVICES` | ROCm torch honors `CUDA_VISIBLE_DEVICES`; validators run with one GPU pinned by `HIP_VISIBLE_DEVICES` and no xdist for GPU tests. |
| `tests/test_support/runtime.py:543-575` | `has_rt_core_gpu()` via `nvidia-smi`; `find_nvidia_egl_vendor_file()` raises without an NVIDIA EGL vendor JSON | Only the simulator example tests use these; handling depends on Q1. |

TensorRT (`scripts/deployment/trt/*`, `gr00t/deployment/*`, the TRT branches of `gr00t/eval/rollout_policy.py`) is out of scope by Jeff's 2026-11-12 ruling; on ROCm those paths are imported lazily and are never reached by the in-scope tests.

## Risk list

1. **tf32 ValueError** (above): certain, blocks all fine-tuning. Shared-code fix.
2. **Numerics: SDPA versus flash-attn, ROCm versus CUDA.** The GPU tests do not compare against stored CUDA outputs (`test_gr00t_policy_gpu.py` checks keys, shapes, finiteness, bounds and run-to-run determinism; weights are skipped via `GROOT_SKIP_HF_MODEL_WEIGHTS=1`). `test_get_action_deterministic` needs bitwise-repeatable inference on ROCm; AOTriton SDPA and hipBLASLt are deterministic for fixed shapes, but if it fails check `torch.use_deterministic_algorithms` and atomics in the backward-free path before blaming the port.
3. **Gated backbone.** `nvidia/Cosmos-Reason2-2B` is gated (`"gated": "auto"` on the Hub API, checked 2026-12-02) and every GPU test downloads its config/processor. No fleet host has an `HF_TOKEN`. See Q3.
4. **torchcodec wheel against ROCm torch.** If it fails to load, build torchcodec 0.10.0 from source in the installer (the Spark installer already has that code path) rather than pinning differently.
5. **DeepSpeed on ROCm.** 0.17.6 from PyPI; if import probes CUDA (`CUDA_HOME`) the installer must export `ROCM_HOME` and DeepSpeed's ROCm detection must find hipcc. Multi-GPU validation proves it.
6. **flash-attn CK build time** (tens of minutes per arch on a shared host): cap `MAX_JOBS`; cache the wheel.
7. **Memory**: inference 16 GB+, fine-tune 40 GB+ (README). Fine-tune tests use `max_steps: 1` on `demo_data`, but a 24 GB RDNA card may OOM on fine-tune; if so that is a hardware limit, recorded with the measured peak, not a port failure. Run the 3B fine-tune tests on 48 GB+ parts where possible.
8. **FFmpeg version**: torchcodec 0.10 needs FFmpeg 4-7; Ubuntu 24.04 ships 6. Installer installs `ffmpeg` via apt as the dGPU installer does.
9. **Git LFS**: `demo_data/` parquet files are LFS; the fork clone needs `git lfs pull` (see moat-porting "git lfs install --local" trap with the freeze hook).

## File-by-file change list

All on the fork's port branch. Commit titles carry `[ROCm]` only where the change is ROCm-specific.

1. `scripts/deployment/rocm/pyproject.toml` (new): self-contained, modeled on `scripts/deployment/spark/pyproject.toml`. Same non-HW pins as the root manifest (transformers 4.57.3, diffusers 0.35.1, numpy 1.26.4, peft, onnx/onnxscript, ...) so the alignment check passes with no new allowlist entries; `torch==2.10.0`, `torchvision==0.25.0` from an explicit `pytorch-rocm7.1` index (and `pytorch-triton-rocm` from it); `torchcodec==0.10.0`; `deepspeed==0.17.6`; no `flash-attn`, no `tensorrt*`; `required-environments` Linux x86_64 only; same `dev` extra as root.
2. `scripts/deployment/rocm/uv.lock` (new): `uv lock --project scripts/deployment/rocm`.
3. `scripts/deployment/rocm/install_deps.sh` (new): x86_64 check, apt `ffmpeg libaio-dev`, uv bootstrap, `UV_PROJECT_ENVIRONMENT` default `$REPO_ROOT/.venv`, `uv sync --project "$SCRIPT_DIR" --no-install-project --extra dev`, `uv pip install --no-deps -e "$REPO_ROOT"`, optional flash-attn ROCm build (above), `ROCM_HOME` export for DeepSpeed if needed. No CUDA toolkit step.
4. `scripts/activate_rocm.sh` (new, only if needed): runtime env such as `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` for the Triton route. Skip if nothing needs setting.
5. `tools/check_manifest_alignment.py`: add `"rocm": REPO_ROOT / "scripts" / "deployment" / "rocm" / "pyproject.toml"` to `MANIFESTS`; update the "four manifests" wording in it and in `tests/tools/test_manifest_alignment.py` docstrings/messages. The Jetson-specific assertions (`for jetson in ("orin", "spark", "thor")`) stay as they are.
6. `gr00t/experiment/experiment.py`: pass `tf32=config.training.tf32 if (not config.training.tf32 or is_torch_tf32_available()) else None` (import from `transformers.utils`), with one `logger.warning` when tf32 is requested but unavailable. Platform-neutral (it also fixes pre-Ampere CUDA GPUs and CPU), so no `[ROCm]` prefix. Do not change the config default or the tests.
7. `README.md`: an "AMD GPUs (ROCm)" subsection under Set Up the Environment, beside the Spark/Thor/Orin ones: supported GPUs as validated, `bash scripts/deployment/rocm/install_deps.sh`, the flash-attn opt-in and its RDNA caveat, the TensorRT note (PyTorch inference path only). Hardware Requirements line gains the ROCm row. No device-selection variables in front of example commands.
8. `scripts/deployment/README.md`: one row in the platform table pointing at the ROCm section; state that the TensorRT sections do not apply on ROCm.
9. Depending on Q1: `tests/test_support/runtime.py` (accept a Mesa/AMD EGL vendor file, or an explicit `__EGL_VENDOR_LIBRARY_FILENAMES`, and an AMD branch of `has_rt_core_gpu()` for RDNA ray accelerators) and a `docker/Dockerfile.rocm`.

No change to `pyproject.toml`, `uv.lock`, `docker/Dockerfile`, any model code, or any CUDA path.

## Build commands

```bash
git clone https://github.com/AMD-Ecosystem/Isaac-GR00T && cd Isaac-GR00T
git checkout moat-port && git lfs pull
bash scripts/deployment/rocm/install_deps.sh          # default: SDPA backbone
GR00T_ROCM_FLASH_ATTN=1 bash scripts/deployment/rocm/install_deps.sh   # wave64 extra evidence
source .venv/bin/activate
python -c "import torch, gr00t; print(torch.__version__, torch.version.hip, torch.cuda.get_device_name())"
```

On a fleet job, use `$FLEET_VENV` as `UV_PROJECT_ENVIRONMENT` (the job guard forbids installing elsewhere) and keep `HIP_VISIBLE_DEVICES` as dispatched. Nothing is compiled except the optional flash-attn wheel, so there is no per-arch build of the project itself.

## Test plan

Prerequisite for every GPU test: `HF_TOKEN` for an account that has accepted the `nvidia/Cosmos-Reason2-2B` terms (Q3). The checkpoints `nvidia/GR00T-N1.7-*` are not gated.

**Non-GPU regression (every platform, must match upstream's pass set):**

```bash
pytest -m "not gpu and not multigpu and not edge_device" -n auto tests/
```

Record pass/fail/skip counts; compare against the same command on the fork's unmodified `main` in the same environment if anything fails, so pre-existing failures are not charged to the port. `tests/tools/test_manifest_alignment.py` must pass with the ROCm manifest registered.

**GPU gate (each platform; SDPA default install):**

```bash
pytest -p no:xdist tests/gr00t/utils/test_torchcodec_import.py
pytest -p no:xdist tests/gr00t/policy/test_gr00t_policy_gpu.py
pytest -p no:xdist "tests/gr00t/experiment/test_experiment_run.py::test_experiment_run_single_gpu"
pytest -p no:xdist tests/getting_started/test_finetune_new_embodiment_md.py
pytest -p no:xdist -m gpu tests/scripts/deployment/test_standalone_inference.py
pytest -p no:xdist -m gpu tests/examples/test_so100.py tests/examples/test_droid.py
hf download nvidia/GR00T-N1.7-LIBERO --local-dir checkpoints/GR00T-N1.7-LIBERO
python scripts/deployment/benchmark_inference.py --model-path checkpoints/GR00T-N1.7-LIBERO/libero_10   # eager + torch.compile; no --trt-engine-path
```

The `-m gpu` filter on `test_standalone_inference.py` keeps the `edge_device`-only case out. `benchmark_inference.py` is the torch.compile coverage (Triton on ROCm); record eager and compiled latencies.

**Multi-GPU (at least one wave64 platform, a job with 2+ GPUs):**

```bash
pytest -p no:xdist -m multigpu tests/gr00t/experiment/test_experiment_run.py tests/gr00t/experiment/test_best_metric_callback_save.py
```

This exercises RCCL and DeepSpeed ZeRO-2. A wave32 host with one card records it as not run; the component is satisfied by the wave64 run.

**flash-attn (wave64 platform, CK build):** rerun `test_gr00t_policy_gpu.py`, the single-GPU experiment test and `test_finetune_new_embodiment_md.py` with flash-attn installed; confirm from the log that the "Falling back to sdpa" warning is absent. On a wave32 platform, the Triton-route build plus the policy test is extra evidence, not a gate.

**Simulator examples:** per Q1.

**Excluded:** TensorRT tests (`test_trt_pipeline.py`, `test_build_tensorrt_engine.py`, `test_trt_pipeline_modes.py`, GPU case of `test_vl_attention_padding_mask.py`), `edge_device` tests.

**CUDA no-regression:** the root manifest, lock file and every CUDA install path are untouched; the only shared-code change is the tf32 guard, which on a CUDA Ampere+ GPU passes `tf32` through unchanged. A `uv lock --check` of the root project on the port branch (no GPU needed) plus the non-GPU suite on a CUDA-free host is the check; there is no nvcc compile because there is no CUDA source.

## Open questions

The three decisions for Jeff (Q1 simulator examples and Docker, Q2 delivery shape, Q3 Hugging Face access) are written in notes.md under "Planning 2026-12-02". Planner-level choices made here, which a reviewer may challenge: torch 2.10.0+rocm7.1 rather than the root pin 2.9.0; flash-attn opt-in rather than default; the ROCm manifest as a fifth platform under `scripts/deployment/` rather than markers in the root manifest.
