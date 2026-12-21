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
