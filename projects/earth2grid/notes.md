# earth2grid notes

## Intake screen (2026-12-21, upstream main 8fdff5a)

Recommendation: **fork** (adopt as a small port that is mostly validation). Requested by jeff as a follow-on to physicsnemo, whose DLWP-HEALPix and healda models and 33 earth2grid-marked tests need it (physicsnemo notes, "Ruling 2026-12-21 (jeffdaily): question 2, the gate's scope", option B: a non-blocking follow-on).

### What it is

NVlabs/earth2grid: PyTorch utilities for geographic grids (HEALPix, cubed sphere, lat/lon regridding). Python package plus two torch extensions built by `setup.py` through `torch.utils.cpp_extension`: `earth2grid._healpix_bare` (`CppExtension`, host C++ wrapping the vendored HEALPix C library) and `healpixpad_cuda` (`CUDAExtension`, `earth2grid/csrc/healpixpad/healpixpad_cuda.cpp` plus `healpixpad_cuda_fwd.cu` and `healpixpad_cuda_bwd.cu`). Version 2025.11.1. Upstream is NVIDIA-owned (NVlabs), active (last push 2026-02-23), not archived, 56 stars, 4 open PRs, none ROCm-related. Runtime deps: torch, einops, numpy, scipy; optional `cuhpx` (NVlabs/cuHPX, Apache-2.0) for GPU ring/nest reordering, with a pure-torch fallback in `earth2grid/healpix/core.py` when it is absent.

### Licence

- Top level: **Apache-2.0** (`LICENSE.txt`; `pyproject.toml` `license = "Apache-2.0"`; GitHub reports Apache-2.0). Recorded with `set-license-spdx earth2grid Apache-2.0 --evidence https://github.com/NVlabs/earth2grid/blob/8fdff5a78d324f8d25afe224915301b3169bffe2/LICENSE.txt` (tier 1).
- Per-file scan of every tracked file (no submodules; `.gitmodules` absent): 53 files carry `SPDX-License-Identifier: Apache-2.0` (NVIDIA 2022-2024 copyright), including all of `earth2grid/csrc/` and both `.cu` files. The remainder without a header are config, docs, markdown, `uv.lock` and test fixtures.
- `earth2grid/third_party/healpix_bare/` (vendored, compiled into `_healpix_bare`): **BSD-3-Clause** (`LICENSE`, Copyright 1997-2019 Gorski, Hivon, Reinecke et al.; `healpix_bare.c`/`.h` headers say "Licensed under a 3-clause BSD style license - see LICENSE"). Permissive.
- `earth2grid/third_party/zephyr/healpix.py` (vendored, the `zephyr` padding backend): **MIT** (`LICENSE`, Copyright 2018 Jonathan Weyn); the .py itself has no header, the directory LICENSE covers it.
- `docs/image_scraper.py`: BSD-3-Clause (sphinx-gallery, Copyright 2015 Oscar Najera). Docs build only.
- `python3 utils/licenses.py scan-nvidia agent_space/earth2grid-screen`: no NVIDIA proprietary licence text.
- Conclusion: clean file by file; every component permissive. This clears contributing upstream (and also using the fork).

### Duplicate effort

None found.
- No `AMD-Ecosystem/earth2grid`, `ROCm/earth2grid` (or AMD-AGI, amd) repository; `gh search repos earth2grid` returns only upstream.
- Upstream PRs and issues, all states, `hip OR rocm OR amd`: none. Branches: `barycentric-linear fix-docs issue/45 main pages`, none ROCm.
- Fork list (24 forks): no AMD/ROCm owner or name.
- README and `docs/`: no mention of AMD, ROCm, HIP or gfx. README prerequisites name only a CUDA install and the NGC container.
- `gh search code healpixpad`: users (physicsnemo, DLESyM, dlwp-hpx, DeepLink-org/AIChipBenchmark, which reimplements the padding as a benchmark op), no HIP port.

### Viability

The CUDA surface is one small, wave-agnostic extension:
- Kernels: forward `HEALPixPadFwd_bulk_k` (copy the face interior into the padded output) and `HEALPixPadFwd_haloSD_k` (fill the halo from neighboring faces); backward `HEALPixPadBck_bulk_k`, then `_haloTB_k`, `_haloLR_k`, `_haloCR_k` (add halo gradients back into the neighboring faces' edges and corners). Plain index arithmetic over `PackedTensorAccessor32` 5-D tensors (B, 12, C, H, W or channels-last), one element or one vector per thread, 64 threads per block, grid from element count.
- No warp intrinsics (`__shfl`, `__ballot`, `__activemask`, `__syncwarp`, `warpSize`), no `__shared__`, no atomics, no inline PTX/asm, no textures, no CUDA libraries. Nothing depends on wavefront size.
- Vectorization: `healpixpad.h` reinterprets elements as `uint16_t`/`uint32_t`/`uint2`/`uint4` (`VecW<T,W>`, up to 16 bytes) after a host-side alignment check (`get_best_vector_width`); HIP has these types. Dtypes double, float, Half, BFloat16 via an explicit `switch`, stream from `at::cuda::getCurrentCUDAStream()`.
- NVTX only under `USE_NVTX`, which `setup.py` never defines.
- Backward halo kernels do non-atomic `+=` into the output; they run as separate launches on one stream. Whether threads of one launch can hit the same element (e.g. large `pad` relative to face size) is shared CUDA/HIP behavior and is not verified here; the planner should make sure the gradient tests cover large pads, and no race-free claim should be made from this source read.

**Compile check (no GPU used):** unmodified upstream 8fdff5a, image torch `2.16.0a0+git6c3af02` (HIP 7.16.26385, TheRock pip SDK), in a scratch clone:

    cd agent_space/earth2grid-screen
    PYTORCH_ROCM_ARCH="gfx942;gfx1100" MAX_JOBS=16 HIP_VISIBLE_DEVICES= python3 setup.py build_ext --inplace

Result rc=0. PyTorch's hipify ran (`healpixpad_cuda_fwd.cu -> healpixpad_hip_fwd.hip [ok]`, same for bwd, `cudamacro.h -> hipmacro.h`), hipcc compiled both kernels for gfx942 and gfx1100, and both `.so` files linked (`healpixpad_cuda...so` against `amdhip64`, `c10_hip`, `torch_hip`). 10 warnings, all host-side `-Wnarrowing` in `healpix_bare.c` and `healpix_bare_wrapper.cpp`, the same on CUDA builds. So PyTorch's ROCm path builds this extension with **zero source changes** on Linux. GPU correctness was not run (out of scope for intake).

Tests: pytest under `tests/` (`make test` runs `coverage run -m pytest`; `pytest-regtest` fixtures in `tests/_regtest_outputs`). GPU tests are `@pytest.mark.parametrize("device", ["cpu", "cuda"])` in `test_healpix_padding.py` (18 `cuda` references), `test_healpix.py` (13), `test_cubedsphere_padding.py` (4), `test_regrid.py` (3); `cuda` is the device name on ROCm torch too. `test_hpx_pad_versus_zephyr` compares the HIP kernel against the pure-Python backend, a good correctness oracle. Upstream CI is CPU (GitHub `ci.yml`, GitLab `.gitlab-ci.yml`).

Likely work for the port, for the planner to confirm:
1. Validate on wave64, wave32 and Windows with the full pytest suite (likely no Linux source change at all).
2. Windows risk: `setup.py` `get_compiler()` runs `gcc --version` and, failing that, still passes `-std=c++20` as the cxx flag, which MSVC/clang-cl spell `/std:c++20`; check whether the Windows build needs a guarded fix in `setup.py`.
3. Upstream text: README install prerequisites mention only CUDA; a short ROCm install note (TheRock ROCm torch, same `pip install --no-build-isolation` command) is the likely upstream deliverable alongside any Windows fix. NVIDIA-owned upstream (NVlabs, not the NVIDIA org): whether a PR is welcome is the person's call when it comes; the Apache-2.0 tree is clean either way.

Dependencies on other MOAT projects: **none** (`depends_on` left empty; torch, einops, numpy, scipy only). `cuhpx` is optional with a pure-torch fallback and is not a MOAT project.

### physicsnemo relationship

- physicsnemo does not need earth2grid as a hard dependency: `physicsnemo/nn/module/hpx/padding.py` keeps a pure-torch `HEALPixPadding` and only `HEALPixPaddingv2` (the "accelerated path") imports `earth2grid.healpix._padding.pad`, guarded by `check_version_spec("earth2grid", "0.1.0", hard_fail=False)`. Its install hint is `pip install --no-build-isolation https://github.com/NVlabs/earth2grid/archive/main.tar.gz`.
- Recommendation for physicsnemo: list earth2grid in its notes as an **optional module dependency**, not in `depends_on` (consistent with the ruling that it does not block physicsnemo). Because unmodified upstream compiles on ROCm Linux, the physicsnemo porter or validator can try installing upstream main with that command on Linux and running the 33 earth2grid-marked tests, rather than leaving them skipped until this port lands; GPU results from that run are evidence for this project too. That is a choice for physicsnemo's round; this intake did not edit physicsnemo's records (its work lock is held by a porter).

## Install as a dependency

Linux, ROCm torch already installed (TheRock wheels), from the upstream source (or the fork's `moat-port` once it exists):

    pip install --no-build-isolation https://github.com/NVlabs/earth2grid/archive/main.tar.gz

`--no-build-isolation` is required so the extension builds against the installed ROCm torch; `PYTORCH_ROCM_ARCH` selects the gfx targets. The wheel is torch-minor specific (`setup.py` pins `torch>=X.Y,<X.(Y+1)`). Windows: not yet checked.

## GPU check of unmodified upstream on linux-gfx942 (2026-12-21)

Requested by jeff: does unmodified upstream already work on ROCm Linux, before a fork decision. Fleet job on an MI300X (gfx942, one pinned GPU). No lock taken, no state changed, no fork; only this section written.

**Verdict for gfx942: works unchanged for everything upstream tests and everything physicsnemo uses (full suite green, forward padding bit-exact in every dtype and layout), with one real defect in shared code: the padding kernel's backward is wrong and nondeterministic when `padding > nside/2`.** The defect is in the vendor-neutral algorithm (a non-atomic `+=` race inside one launch), not in anything the HIP port touches, so it is not a ROCm port item; whether CUDA shows it too is **not yet run on NVIDIA**. For physicsnemo's purposes earth2grid can be used as upstream ships it on Linux gfx942 (its padding is `((k-1)//2)*dilation`, and every physicsnemo test passes), subject to the large-pad caveat below and to the other architecture's check.

### Environment

- Job venv (`$FLEET_VENV`, Python 3.11.17) with TheRock wheels: `rocm[libraries,devel]==10.2.0`, `rocm-sdk-device-gfx942==10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/`; `torch==2.15.0+rocm10.2.0` plus its split kernel package `amd-torch-device-gfx942==2.15.0+rocm10.2.0` from `https://stable.repo.amd.com/rocm/pytorch/whl-next/` (without the device package every GPU op fails with `hipErrorInvalidKernelFile`). `torch.version.hip` 7.17.26434, triton 3.9.0+git0a6e13e6.rocm10.2.0. A `.pth` puts the SDK's `share/amd_smi` first (the base-env amdsmi is 10.1).
- Build deps: einops 0.8.2, scipy, numpy 1.26.4, setuptools, wheel, packaging, ninja; tests: pytest, pytest-regtest 1.5.1, pytest-timeout, matplotlib.

### 1. Build (documented command, unmodified 8fdff5a)

Upstream `main` is still `8fdff5a78d324f8d25afe224915301b3169bffe2` (`git ls-remote`), so the README command builds exactly the intake commit; it was run against the pinned archive:

    PATH=$FLEET_VENV/bin:$(rocm-sdk path --root)/bin:$PATH PYTORCH_ROCM_ARCH=gfx942 MAX_JOBS=27 \
      $FLEET_VENV/bin/python -m pip install -v --no-build-isolation \
      https://github.com/NVlabs/earth2grid/archive/8fdff5a78d324f8d25afe224915301b3169bffe2.tar.gz

rc=0 in 1m42s, `earth2grid-2025.11.1+torch215`. hipify converted `healpixpad_cuda_fwd.cu`, `healpixpad_cuda_bwd.cu` and `cudamacro.h`; the SDK `hipcc` compiled both kernels with `--offload-arch=gfx942`. Warnings: only the known host-side `-Wnarrowing` in `healpix_bare.c` and `healpix_bare_wrapper.cpp`. Extension check (from a neutral directory, `python -I`):

    healpixpad_cuda  .../venv/lib/python3.11/site-packages/healpixpad_cuda.cpython-311-x86_64-linux-gnu.so  (forward, backward)
    _healpix_bare    .../venv/lib/python3.11/site-packages/earth2grid/_healpix_bare.cpython-311-x86_64-linux-gnu.so

The `.so` needs `libamdhip64.so.7` and `libc10_hip.so` and embeds an `amdgcn-amd-amdhsa--gfx942` code object: the HIP build. `cuhpx` is not installed, so reordering used earth2grid's pure-torch fallback. Note `setup.py` swallows an `OSError` from `CUDAExtension` with only a warning, and `_padding/cuda.py` sets `healpixpad_cuda = None` on import failure, so a build that silently lacks the kernel is possible on other hosts; check the import as above.

### 2. earth2grid test suite on the GPU

Run from a copy of `tests/` outside the source tree (`tests/__init__.py` would otherwise put the checkout's `earth2grid/` ahead of the installed one):

    cd <job>/e2g-tests && PATH=$FLEET_VENV/bin:$PATH timeout 3000 python -m pytest tests -rA -p no:cacheprovider --timeout 600 -q

**531 passed, 2 skipped, 1 xfailed, 0 failed** in 88 s. Classification:

- 2 skipped, by design (not port, not environment): `test_healpix_pad[cpu-PaddingBackends.cuda]` and `test_healpix_pad_torch_compile[cpu-PaddingBackends.cuda]`, "CUDA padding backend not supported on CPU"; their `cuda` variants ran.
- 1 xfailed, upstream: `test_grid_visualize` is marked `@pytest.mark.xfail` unconditionally (CPU plotting).
- No GPU test skipped. GPU tests that ran on the GPU and passed: `test_healpix_pad_cuda_channels_last` (all 336, the HIP kernel against the pure-torch `indexing` backend, forward and backward, f64/f32/bf16/f16, both layouts), `test_healpix_pad[cuda-*]` (3, including the HIP backend), `test_healpix_pad_torch_compile[cuda-*]` (3, inductor on ROCm), `test_reorder[*-cuda-16]` (9), `test_zonal_average[cuda-True]`, `test_to_double_pixelization_cuda`, `test_latlon_cuda_set_device_regression`, `test_cubedsphere_pad[cuda]`, `test_cubedsphere_reorder[cuda]`, plus `test_regrid.py`'s bilinear test, which also runs its interpolator on `cuda` when one is present. Warnings: Triton FP-fusion default notice and a Dynamo notice about tracing a pybind builtin; neither affects results.
- Upstream's GPU padding test only uses `padding` 1 and 2 with `nside` 4 to 16, so it never reaches the defect below.

### 2b. Padding against earth2grid's own pure-PyTorch path

Script `padcmp.py` (job `scripts/`): random inputs, reference = `PaddingBackends.indexing` on CPU in float64 from the same rounded inputs; 14 shapes from (B=1, C=1, nside=1, pad=1) to (B=1, C=64, nside=128, pad=8) and (B=1, C=4, nside=256, pad=1), with flat offsets 0 to 3 to break vector alignment; float32, float64, float16, bfloat16; standard (B,F,C,H,W), channels-last (`stride(2)==1`) and 4-D input; forward and backward, backward repeated 5 times. 112 cases.

- **Forward: largest difference 0 in every dtype and layout** (bit-exact against the float64 reference rounded to the dtype, and against the same-dtype CPU path), including pad == nside and unaligned inputs.
- **Backward for pad <= nside/2: correct.** Largest |GPU - reference| (float64-sum rounded to dtype): float64 1.78e-15, float32 2.4e-7, float16 2.4e-3, bfloat16 3.1e-2 at gradient magnitudes 3 to 13 (one rounding); zero run-to-run spread.
- **Backward for pad > nside/2: wrong and nondeterministic, all dtypes and layouts.** All 24 failing cases had pad == nside. Sweep `padsweep.py` (float64, 10 repeats, nside 2 to 32) and `padthresh.py` pin the boundary exactly: nside=8 pad=4 err 8.9e-16, pad=5 err 4.99; nside=16 pad=8 1.8e-15, pad=9 5.84; nside=32 pad=16 1.8e-15, pad=17 6.01. At nside=32 pad=31, 72188 of 73728 gradient elements are wrong (max error 8.7 at gradient scale about 13) and repeated runs differ by up to 11.9. Some pad == nside runs happened to come out right for one layout (nside 4 and 8 standard), which is what a race looks like. The error is unchanged with `AMD_SERIALIZE_KERNEL=3`, so it is inside one kernel launch, not between launches.
- Mechanism (source read, consistent with the threshold): `HEALPixPadBck_haloTB_k` (`healpixpad_cuda_bwd.cu:268-272`) has each thread `p` do a non-atomic `+=` into row `padSize-1-p` and row `dimL-padSize+p` of the same face; when `2*padSize > dimL` those row sets overlap between different threads of the same launch, so read-modify-write updates are lost. `haloLR_k` has the same shape (lines 312-316). The forward path accepts any `pad <= nside` (it `exit(1)`s the process above that, `healpixpad_cuda_fwd.cu:510-513`, on CUDA too).
- Classification: **upstream** (shared, vendor-neutral algorithm); not a port item. Whether NVIDIA hardware reproduces it is not verified here; an NVIDIA run of `padthresh.py` would settle that before anything is said upstream. Relevance to physicsnemo: its HEALPix conv pads `((kernel_size-1)//2)*dilation`, so the defect needs a coarse level with nside < 2*pad (for example nside 8 with kernel 3 and dilation 5); no physicsnemo test does that.

### 3. physicsnemo's earth2grid-marked tests

physicsnemo at the planner's commit `07b1e7e065d82f5705427ffadcd8fa473b6e2ceb` (`port/physicsnemo` plan.md), version `2.4.0a0`, installed from that checkout with pip (the README's basic install, from source) into a second venv `<job>/venv-pnemo` layered over the job venv by a `site.addsitedir` `.pth`, so it uses the same torch, ROCm SDK and earth2grid binaries:

    venv-pnemo/bin/python -m pip install <job>/dl/warp_lang-1.17.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl   # AMD-Ecosystem/warp v1.17.0-amd0
    venv-pnemo/bin/python -m pip install <job>/pnemo pytest pytest-timeout
    venv-pnemo/bin/python -m pip install "scipy>=1.15"   # physicsnemo needs numpy>=2.2.6 (got 2.4.6); the job venv's scipy is built for numpy 1.x
    venv-pnemo/bin/python -m pip install --no-deps --index-url https://stable.repo.amd.com/rocm/pytorch/whl-next/ \
      "torchvision==0.29.0+rocm10.2.0" "amd-torchvision-device-gfx942==0.29.0+rocm10.2.0"

Two environment fixes were needed, neither a port issue: the scipy rebuild above (`numpy.dtype size changed` otherwise) and TheRock's torchvision, because `timm` pulled PyPI `torchvision 0.29.2` (CUDA build), which fails collection with `RuntimeError: operator torchvision::nms does not exist`. The physicsnemo planner's install recipe should name the ROCm torchvision explicitly. `warp.get_cuda_devices()` reports `['cuda:0']`.

Markers: `@requires_module("earth2grid")` on 30 functions in `test/nn/module/test_healpix.py` and 3 in `test/models/healda/test_healda.py` (the planner's 33), plus a module-level `pytest.importorskip("earth2grid")` in `test/experimental/models/healda/test_video_healda.py`. (`test/core/test_registry.py` only lists earth2grid models as skipped when it is absent.) The `device` fixture is `["cpu", "cuda:0"]`.

    cd <job>/pnemo && PATH=venv-pnemo/bin:$FLEET_VENV/bin:$PATH timeout 3000 venv-pnemo/bin/python -m pytest \
      test/nn/module/test_healpix.py test/models/healda/test_healda.py \
      test/experimental/models/healda/test_video_healda.py -rA -p no:cacheprovider --timeout 900

**89 passed, 3 skipped, 0 failed** in 153 s. 45 of the passes ran on the GPU: `test_healpix.py` 76 passed (39 on `cuda:0`, including `test_HEALPixPaddingv2_forward[cuda:0]` and the two other `HEALPixPaddingv2` `cuda:0` cases, which go through the HIP kernel), `test_healda.py` 10 (5 on `cuda:0`, including `test_healda_forward_accuracy` against the repository's reference `.pth` outputs), `test_video_healda.py` 3 (`test_video_healda_cuda_full` on the GPU). The 3 skips are by design: the `cpu` parametrizations of `HEALPixPaddingv2` tests ("HEALPixPaddingv2 requires a CUDA device"). No pretrained weights or external data used. Warnings: OpenBLAS OpenMP-loop notices (240, environment), Triton FP-fusion notice, HealDA v1 deprecation.

### What a port would need (gfx942)

Nothing to build or run on Linux gfx942: unmodified upstream works for every tested path. The only defect found is the large-pad backward race, which is upstream's to fix (an atomic add or a launch split for the overlapping halo rows, or a check that rejects `2*pad > nside`). If jeff wants it reported, the next step is an NVIDIA run of `padthresh.py` and then a drafted upstream issue for his approval; neither was done here (headless job, no GitHub writes).

## GPU check of unmodified upstream on linux-gfx1100 (2026-12-21)

Requested by jeff, the wave32 half of the check above. Fleet job on a Radeon Pro W7800 48GB (gfx1100, one pinned GPU). No lock taken, no state changed, no fork; only this section written.

**Verdict for gfx1100: already supported on Linux, unchanged. Full earth2grid suite green, forward padding bit-exact in every dtype and layout, physicsnemo's earth2grid tests all pass on the GPU.** The same shared-code defect as on gfx942 reproduces here: the padding backward is wrong and nondeterministic for `padding > nside/2` (same threshold, same mechanism), so it is an upstream algorithm defect seen on both wavefront sizes, not a port item and not wave-dependent. NVIDIA not run. No port work is needed on Linux gfx1100.

### Environment

- Job venv (`$FLEET_VENV`, Python 3.11.17): `rocm[libraries,devel]==10.2.0`, `rocm-sdk-device-gfx1100==10.2.0`, `torch==2.15.0+rocm10.2.0`, `amd-torch-device-gfx1100==2.15.0+rocm10.2.0` and `amd-torch-device-gfx110x==2.15.0+rocm10.2.0`, all from `https://stable.repo.amd.com/rocm/whl-next/` (the torch path redirects to `.../rocm/pytorch/whl-next/`). `torch.version.hip` 7.17.26434, triton 3.9.0+git0a6e13e6.rocm10.2.0. `.pth` putting the SDK's `share/amd_smi` first (without it `device_count()` is 0 over the 10.1 base links), and the venv `bin` and `$(rocm-sdk path --root)/bin` first on PATH.
- gfx1100 needs the family package `amd-torch-device-gfx110x` as well as the chip package: AOTriton's images (`torch/lib/aotriton.images/`) are only there. With the chip package alone, `F.scaled_dot_product_attention` flash and memory-efficient paths fail with `hipErrorInvalidImage` in every dtype (same on `torch==2.14.0+rocm10.2.0`), the math path works; this is the case `cuda-to-rocm` `strategy-b-torch.md` already describes. earth2grid itself does not use SDPA; physicsnemo's DiT does (below).

### 1. Build (documented command, unmodified 8fdff5a)

    PATH=$FLEET_VENV/bin:$(rocm-sdk path --root)/bin:$PATH PYTORCH_ROCM_ARCH=gfx1100 MAX_JOBS=10 \
      $FLEET_VENV/bin/python -m pip install -v --no-build-isolation \
      https://github.com/NVlabs/earth2grid/archive/8fdff5a78d324f8d25afe224915301b3169bffe2.tar.gz

rc=0 in 61 s, `earth2grid-2025.11.1+torch215`. hipify converted `healpixpad_cuda_fwd.cu`, `healpixpad_cuda_bwd.cu`, `cudamacro.h`; the SDK `hipcc` compiled both `.hip` files with `--offload-arch=gfx1100`; link against `-lamdhip64 -lc10_hip -ltorch_hip`. Warnings: only the known host `-Wnarrowing` (8 in `healpix_bare.c`, 2 in `healpix_bare_wrapper.cpp`). Extension check from a neutral directory with `python -I`:

    healpixpad_cuda  $FLEET_VENV/lib/python3.11/site-packages/healpixpad_cuda.cpython-311-x86_64-linux-gnu.so  (forward, backward)
    _healpix_bare    $FLEET_VENV/lib/python3.11/site-packages/earth2grid/_healpix_bare.cpython-311-x86_64-linux-gnu.so
    libamdhip64 loaded from $FLEET_VENV/.../_rocm_sdk_core/lib/libamdhip64.so.7; code object amdgcn-amd-amdhsa--gfx1100

`earth2grid.healpix._padding` selects `PaddingBackends.cuda` (the HIP kernel) because `torch.cuda.is_available()`. `cuhpx` not installed (pure-torch reorder fallback).

### 2. earth2grid test suite on the GPU

From a copy of `tests/` outside the source tree (as on gfx942):

    cd <job>/work/e2g_tests && PATH=$FLEET_VENV/bin:$(rocm-sdk path --root)/bin:$PATH \
      timeout 3000 python -m pytest tests -p no:cacheprovider -rfEs --timeout=900 -v

**531 passed, 2 skipped, 1 xfailed, 0 failed** (53 s; identical on a rerun after the gfx110x package was added). Classification, identical to gfx942:

- 2 skipped, by design: `test_healpix_pad[cpu-PaddingBackends.cuda]`, `test_healpix_pad_torch_compile[cpu-PaddingBackends.cuda]` ("CUDA padding backend not supported on CPU"); the `cuda` variants ran and passed.
- 1 xfailed, upstream: `test_grid_visualize`, unconditional `@pytest.mark.xfail`.
- No GPU test skipped. Ran on the GPU and passed: `test_healpix_pad_cuda_channels_last` 336/336 (HIP kernel vs pure-torch, forward and backward, f64/f32/bf16/f16, both layouts), `test_healpix_pad[cuda-*]` 3, `test_healpix_pad_torch_compile[cuda-*]` 3, `test_grid_healpix_pad[...-device1]` 24, `test_reorder[*-cuda-16]` 9, `test_zonal_average[cuda-True]`, `test_to_double_pixelization_cuda`, `test_latlon_cuda_set_device_regression`, `test_cubedsphere_pad[cuda]`, `test_cubedsphere_reorder[cuda]`, and `test_regrid.py`'s bilinear test (runs its interpolator on `cuda`). Warnings: Triton FP-fusion notice, Dynamo pybind notice.

### 2b. Padding against earth2grid's pure-PyTorch path

`<job>/work/scripts/pad_compare.py`: random inputs and random upstream gradients; HIP backend on the GPU against `PaddingBackends.indexing` on the CPU, both in the same dtype and in float64 from the same rounded inputs. nside 1, 2, 4, 8, 16, 32, 64 with every pad in {1, 2, 3, nside/2, nside-1} below nside, (B, C) in (1,1), (2,3), (3,8), (1,33), plus (2, 64, 128, 1) and (1, 16, 128, 127); float32, float64, float16, bfloat16; standard (B,F,C,H,W), channels-last strides and 4-D input. 880 cases.

- **Forward: bit-exact (max |diff| 0) against the same-dtype pure-torch path in all 880 cases.** Against float64 the largest difference is one rounding of the corner averages: float32 1.2e-7, float16 9.8e-4, bfloat16 7.8e-3, float64 0.
- **Backward for pad <= nside/2: correct**, float64 within 3.6e-15 of the reference; low-precision differences are single roundings.
- **Backward for pad > nside/2: wrong and nondeterministic in every dtype and layout.** Largest |diff| vs float64: float64 9.39 (3, 8, 64, 63, channels-last), float32 9.06, float16 8.51, bfloat16 8.63 (1, 16, 128, 127), at gradient magnitudes around 10. `<job>/work/scripts/pad_bwd_probe.py` (float64, B=2, C=4, 10 repeated backward passes per case): pad = nside/2 is exact and deterministic for nside 4 to 64 (1 distinct result in 10); above it, nside=4 pad=3 10 distinct results, 12 of 1536 gradient elements wrong; nside=32 pad=31 10 distinct, 14546 of 98304 wrong, error up to 6.4; nside=64 pad=63 187224 of 393216 wrong, error up to 7.7. Some above-threshold cases (nside=8 pad 5 to 7, nside=16 pad 9 and 15) came out right in this probe but wrong in other runs, as a race does. The zephyr backend agrees with the indexing backend to 5e-15 forward and backward, so the reference is self-consistent.
- Mechanism: as on gfx942 (`HEALPixPadBck_haloTB_k`, `_haloLR_k` and also `_haloCR_k` in `healpixpad_cuda_bwd.cu` each `+=` into rows/columns `padSize-1-p` and `dimL-padSize+p` from different threads; the sets overlap within one launch exactly when `2*padSize > nside`, matching the measured threshold). Classification: **upstream**, shared code, both wave sizes. Not run on NVIDIA.

### 3. physicsnemo's earth2grid-marked tests

physicsnemo at `07b1e7e065d8` (the planner's commit, `2.4.0a0`), from a source checkout with an editable pip install plus the `dev` dependency group, into a separate venv `${FLEET_VENV}-pnemo` (a plain Python 3.11 venv with its own copy of the same wheels, not layered):

    P=${FLEET_VENV}-pnemo/bin/python
    $P -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel]==10.2.0" "rocm-sdk-device-gfx1100==10.2.0" \
      "torch==2.15.0+rocm10.2.0" "amd-torch-device-gfx1100==2.15.0+rocm10.2.0" "amd-torch-device-gfx110x==2.15.0+rocm10.2.0"
    PYTORCH_ROCM_ARCH=gfx1100 $P -m pip install --no-build-isolation https://github.com/NVlabs/earth2grid/archive/8fdff5a78d324f8d25afe224915301b3169bffe2.tar.gz
    $P -m pip install warp_lang-1.17.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl   # AMD-Ecosystem/warp release v1.17.0-amd0
    $P -m pip install -e . --group dev
    $P -m pip install --no-deps --force-reinstall --index-url https://stable.repo.amd.com/rocm/whl-next/ \
      "torchvision==0.29.2+rocm10.2.0" "amd-torchvision-device-gfx1100==0.29.2+rocm10.2.0"

As on gfx942, `timm` pulls PyPI torchvision; it was replaced by TheRock's. `torchvision 0.29.2+rocm10.2.0` is the build that pairs with torch 2.15 (`torch>=2.14.0`); `0.29.0+rocm10.2.0` pins `torch==2.14.0+rocm10.2.0` and fails `pip check` against 2.15. `pip check` clean; numpy 2.4.6, scipy 1.17.1; `warp.get_cuda_devices()` is `['cuda:0']`.

    cd <job>/work/physicsnemo && PATH=${FLEET_VENV}-pnemo/bin:$PATH timeout 2400 python -m pytest \
      test/nn/module/test_healpix.py test/models/healda/test_healda.py \
      test/experimental/models/healda/test_video_healda.py test/core/test_registry.py \
      -p no:cacheprovider -rfEs --timeout=1200 -v

**120 passed, 3 skipped, 0 failed** (6 min 39 s). The 33 `@requires_module("earth2grid")` functions (30 in `test_healpix.py`, 3 in `test_healda.py`) expand to 89 instances: **44 on `cuda:0` passed**, 41 on CPU plus 1 device-less passed, 3 skipped by design (`cpu` parametrizations of `HEALPixPaddingv2` tests, "HEALPixPaddingv2 requires a CUDA device"). The `importorskip` file `test_video_healda.py` 3 passed, including `test_video_healda_cuda_full`; `test_registry.py` 31 passed. A direct check confirms `HEALPixPaddingv2` on the GPU calls `healpixpad_cuda.forward` and `.backward` (the HIP kernel) and matches the pure-torch `HEALPixPadding` exactly (padding 2, nside 16).

The first run, before `amd-torch-device-gfx110x` was installed, had 6 failures, all environment: `test_healda_forward_accuracy[cuda:0-*]` (2), `test_healda_checkpoint[cuda:0]`, `test_healda_time_length[cuda:0-1|2]`, `test_video_healda_cuda_full`, each `torch.AcceleratorError: hipErrorInvalidImage` in `F.scaled_dot_product_attention` (`physicsnemo/nn/module/dit_layers.py:269`, timm attention), not in earth2grid. They pass with the family package. The physicsnemo install recipe for RDNA hosts should name `amd-torch-device-gfx110x` (or `torch[device-gfx110x]`) alongside the chip package.

### What a port would need (gfx1100)

Nothing on Linux gfx1100. Together with the gfx942 section, both Linux wave sizes pass unchanged, so earth2grid can be recorded as already supported on Linux and physicsnemo can use upstream earth2grid as is. Windows was not checked (intake item 2, the `-std=c++20` flag). The one defect, the large-pad backward race, reproduces identically on both wave sizes and is upstream's; the next step, if jeff wants it reported, is an NVIDIA run of `pad_bwd_probe.py` and then a drafted upstream issue for his approval.
