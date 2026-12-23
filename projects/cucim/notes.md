# cucim notes

## Intake (2026-11-11)

### Disposition override

`data/dispositions.json` carries a 2026-08-06 `skip` for rapidsai/cucim (reason `ported-elsewhere`, note "RAPIDS: the ROCm-DS team owns this domain"). Jeff Daily's 2026-11-11 ruling overrides that disposition: MOAT takes cucim up for the coverage the AMD port lacks, Radeon (wave32) and Windows. The project was scaffolded with `scaffold --force` on that ruling. The skip row itself is left as written; changing it is a person's call.

### Fork

The AMD fork already exists: AMD-Ecosystem/hipCIM (GitHub fork of rapidsai/cucim), default branch `amd-develop`. Jeff asked the AMD-Ecosystem admins for write access on 2026-11-11; until it is granted nobody in MOAT can push `moat-port` there, so the stage is left at intake for Jeff (no `awaiting-fork`, no `release-forks`). Whether MOAT builds on `amd-develop` or ports independently from upstream `main` is Jeff's ruling; the assessment below is the input. `fork_default_branch` was scaffolded as upstream's `main`.

### Licence

- Top level: Apache-2.0 (LICENSE), tier 1, `utils/licenses.py check rapidsai/cucim`.
- `scan-nvidia` on a shallow upstream clone (agent_space/cucim-screen): no NVIDIA proprietary licence text. No submodules. Vendored code under `python/cucim/src/cucim/skimage/_vendored` is CuPy/SciPy-derived (MIT/BSD), and `cpp/include/cucim/3rdparty` (dlpack etc.) is permissive.
- The AMD fork relicensed its own changes "Apache-2.0-only" on 2026-06-04 (commit ab172a9, reverting an earlier MIT dual-licence) and added AMD copyright headers to modified files (3370898).

### Duplicate effort

- AMD-Ecosystem/hipCIM `amd-develop` is the authoritative AMD port (AMD staff, ships the `amd-hipcim` wheel and the rocm.docs.amd.com/projects/hipCIM site). ROCm-LS/hipCIM is archived and its README redirects to AMD-Ecosystem/hipCIM. ROCm-LS/hipCIMwip is archived too. jeffdaily/hipCIM (2026-06-04) is Jeff's own earlier repo.
- Upstream: no open or merged ROCm/HIP/AMD PR, no hip/rocm/amd branch, no AMD mention in README/docs. The AMD work was never offered upstream.
- So this is the "authoritative but incomplete" case of `assess-existing-support.md`: the AMD port is Instinct-only and Linux-only; MOAT's differentiator would be wave32 and Windows.

### CUDA surface (upstream main 27f7540, 2026-11-10)

- 4 `.cu` files (skimage feature/filter kernels loaded by CuPy) plus about 127 CuPy `RawKernel`/`ElementwiseKernel`/`RawModule` sites in Python: most GPU code is CuPy kernels JIT-compiled at runtime, so the port depends on a ROCm CuPy.
- C++ (`cpp/`, `gds/`): cuslide/cuslide2 whole-slide TIFF readers using nvJPEG and, since upstream PR #1148/#1122 (2026-09), nvImageCodec in `cucim.kit.cuslide2`; cuFile (GDS); CUDA runtime memory/staging. Little device code of its own.
- Build: CMake superbuild (C++ libs + plugins) and scikit-build Python bindings, which upstream moved from pybind11 to nanobind in PR #1188 (2026-10-30). Not a torch extension: Strategy-A-shaped for the C++ part, CuPy-on-ROCm for the Python part.
- Tests: pytest suite under `python/cucim/src/cucim/**/tests` and `python/cucim/tests`, gtest/Catch2 C++ tests under `cpp/tests` and plugin `tests/`. Some need downloaded sample slides.
- Upstream is active (pushed 2026-11-11), not archived. Upstream is Linux-only even on CUDA (`Operating System :: POSIX :: Linux`, conda/pip manylinux only).

### Viability

Yes on Linux (proven by the AMD fork on Instinct). Radeon wave32 on Linux looks reachable. Windows is the hard part and may end as a waiver candidate (see risks).

## AMD fork assessment

Compared `AMD-Ecosystem/hipCIM@amd-develop` (f650f03, 2026-10-15) with `rapidsai/cucim@main` (27f7540, 2026-11-10):

- **Ahead/behind:** 114 commits ahead (14 merges), 84 behind. Merge base a0fb9b5, 2026-06-03 ("Update Changelog", the upstream v26.06.00 tag line); the fork merged tag v26.06.00 on 2026-07-08 (ef35ce9) and has not synced since. The port itself started as one squashed commit "AMD ROCm port of cuCIM" (c9e8860, 2026-05-11) on an older upstream.
- **Size:** 208 files, +38457 / -1801 against the merge base (100 added, 95 modified, 10 deleted, 3 renamed). A large share is not port code: `docs/` (ROCm docs-site conversion, about 20% of files), `test_data/baseline` fixtures, a 1516-line `run_amd` build/test/coverage driver, coverage tooling (`scripts/cucim_compare_*.py`, `hipcim_filter_cpp_coverage.py`, `hip_profile_shim.c`), CONTRIBUTING/README rewrites, and a deleted notebook.
- **Port code proper:** `cpp/include/cucim/cuda_runtime_api.h` (494-line CUDA->HIP compat header, Strategy A), nvJPEG replaced by rocJPEG (`cuslide/loader/rocjpeg_processor.cpp` 792 lines, `rocjpeg_jpegtables.h`), cuFile mapped to an AMD shim (`gds/include/cufile_amd.h`, hipFile), ROCm path/RPATH discovery, `python/cucim/src/cucim/clara/_rocm_init.py` (dlopens `libamdhip64`, `librocjpeg`), a new `hipcim` Python package and the package rename to `amd-hipcim` depending on `amd-cupy`, `is_hip` test tolerances, integer interpolation and loop_batch_axis fixes.
- **Feature additions beyond a port:** a new `cucim.kit.cumed` plugin with NIfTI-1 and DICOM readers (743-line cumed.cpp, nifti.h, dicom.h, libopenjpeg/libjpeg-turbo deps), a process-level GPU tile cache, multi-IFD TIFF handling, rocJPEG handle pooling. These are product work, not upstreamable as a port.
- **Noise:** relicensing and AMD copyright headers on modified upstream files, package/distribution rename, docs-site restructure, `[skip ci]`-style changelog merges, internal ticket ids (AIOSS-xxxx) in commit titles.
- **Divergence from upstream since the base:** upstream changed 168 files (+14229/-3555) the fork lacks, including the nanobind binding port (#1188), `cuslide2` + nvImageCodec (#1122, #1145, #1148), the new `cucim.skimage.filters.rank` module with its own `.cu` (#1115), 64-bit label indexing (#1087) and conda rattler-build. Rebasing the fork onto current upstream is a substantial merge (bindings and the slide reader both moved).
- **GPUs claimed:** Instinct only. README and docs list gfx942 (MI300X/MI325X) and gfx950 (MI350X/MI355X); `setup.py` `DEFAULT_GPU_ARCHS = ("gfx942", "gfx950")`, `run_amd` `AMDGPU_TARGETS=gfx942;gfx950`, cuslide CMake `_CUSLIDE_GPU_TARGETS gfx942;gfx950`, trove classifier `Environment :: GPU :: AMD Instinct :: MI300`. All are overridable defaults, not hard wave64 code.
- **Wave64 assumptions seen:** none hard-coded in the C++ or in the fork's Python edits; the CuPy kernels already read `warpSize` from device properties (`_separable_filtering.py`, `_pba_2d.py`). Wave32 correctness of the CuPy kernels has simply never been run.
- **Linux-only pieces:** rocJPEG (VA-API backed, Linux only; the fork even auto-configures the VA-API driver path), hipFile/cuFile (Linux amdgpu only), `_rocm_init.py` loading `.so` names, `run_amd` bash driver, manylinux-only wheels, and the upstream C++ itself (about 37 files using unistd/mman/fcntl/dlopen/pthread).
- **Offered upstream:** no. No PR, issue or branch on rapidsai/cucim; the fork is a downstream product.

### Radeon (wave32) and Windows risks

- CuPy is a hard dependency, recorded with `set-deps cucim cupy`: the MOAT `cupy` project (fork ROCm/cupy, stage review-passed) has validated linux-gfx90a, linux-gfx1201 and windows-gfx1151, so a wave32 and Windows ROCm CuPy exists in MOAT. The fork's `amd-cupy` wheel pin is an AMD product wheel whose Radeon/Windows coverage is unverified; the planner should build against MOAT's cupy. Every `skimage` routine runs through it, and its CuPy kernels have never run on wave32.
- rocJPEG on Radeon: check per-arch support before relying on the GPU decode path.
- Windows: rocJPEG and hipFile do not exist on Windows (CPU decode fallback only, named as such); the C++ tree is POSIX-heavy and upstream never built on Windows even for CUDA. The pure-Python `cucim.skimage` half may be reachable on Windows through MOAT's cupy; the C++ `clara`/cuslide half means porting cucim to Windows first. A partial-scope or waiver question for Jeff, not an agent's call.
- If Jeff rules to build on `amd-develop`, the first job is syncing it with upstream (nanobind, cuslide2/nvImageCodec, the new rank `.cu`).

### Recommendation

`fork` (record via `set-intake`). Worth taking up for wave32 on top of the authoritative AMD port; Windows is plausible for `cucim.skimage` via MOAT's cupy and hard for the C++ slide reader, so the Windows scope needs Jeff's ruling. No upstream PR has been offered by AMD, so any upstream destination is Jeff's call too.

## Rulings (2026-11-11, Jeff Daily)

- Base: independent port from the tip of upstream rapidsai/cucim `main` (record the exact commit when porting starts). AMD-Ecosystem/hipCIM `amd-develop` (114 ahead / 84 behind, based on v26.06.00) is reference material only. The fork is AMD-Ecosystem/hipCIM (named differently from the project, so `release-forks` will not find it by name; record it with `set-fork-url cucim https://github.com/AMD-Ecosystem/hipCIM --by "Jeff Daily"` once write access exists and `moat-port` is pushed). Its `main` is the upstream mirror; AMD's branches are left alone.
- Release lines: cuCIM follows the RAPIDS two-month cadence with `release/YY.MM` branches. MOAT ports and maintains release lines from 26.08 onward (26.08, 26.10, 26.12 and each later release), the releases the AMD team has not done (their hipCIM shipped against 26.06). Same model as Warp: pristine copy of upstream's release branch plus a MOAT-owned AMD branch on top, buildable wheels, sign-off by in-fork review PR then tag and freeze; one MOAT project per line (`cucim-26.08`, ...), each depending on the previous. Requires the release-line tooling (being built now).
- Windows: waiver approved by Jeff Daily (rocJPEG and hipFile do not exist on Windows; POSIX-heavy C++; upstream never supported Windows).
- `cpp/include/cucim/dynlib/helper.h` (Apache-2.0 SPDX plus a stale NVIDIA "proprietary rights" paragraph): do not touch or use it; delete it on `moat-port` and replace what `cpp/src/core/cucim_plugin.h` needs from it with a fresh implementation, in its own commit, CUDA path verified with nvcc.

## Planning (2026-12-22, linux-gfx942)

Upstream `main` at 529796fc58f9f8fe276418d31d83b97df2d2308f (2026-12-14, VERSION 27.02.00), cloned read-only. Nothing in the fork was edited or pushed. Strategy and work list: `plan.md`.

### Corrections to the intake notes

- The wheel is setuptools through rapids-build-backend, abi3 cp312. It is not scikit-build.
- `scan-nvidia` at this commit reports one file with NVIDIA proprietary text, `cpp/include/cucim/dynlib/helper.h`. It has more users than `cucim_plugin.h`: `cpp/src/core/cucim_plugin.cpp`, `gds/include/cufile_stub.h` and `gds/src/cufile_stub.cpp` include it too.
- Six CuPy-loaded device source files, not four (two PBA headers were not counted). `surface.py generate`: 6 files, 20 components; 13 added by hand.
- The AMD fork does not map cuFile to hipFile. `cufile_amd.h` declares cuFile types, and the build sets `CUCIM_SUPPORT_GDS OFF`.
- nvImageCodec replaced nothing yet: cuslide (nvJPEG) is still the default plugin, cuslide2 is opt-in through `ENABLE_CUSLIDE2=1`.

### skimage and core on MI300X

Python 3.11, MOAT CuPy `cupy-rocm-10-2` 14.2.0, ROCm 10.2 wheels, one MI300X, `pytest -n 10 --dist=worksteal` in parallel shards over `src/cucim/skimage`, `src/cucim/core` and `tests/unit/core`.

| run | passed | failed | errors | skipped |
|---|---|---|---|---|
| unmodified upstream | 8357 | 9226 | 10 | 85 |
| scratch copy with P1 to P3 of plan.md | 17355 | 72 | 9 | 250 |

The scratch run combines two passes. The first used an all-ones 64-bit shuffle mask and lost 3333 tests to `hipErrorLaunchFailure`; the `_vendored`, `transform` and remaining shards were rerun after the mask was corrected. The filters, morphology, restoration, feature, measure, segmentation and metrics shards had no such failure and were not rerun.

Unmodified failures by cause: 8378 `no template named 'is_floating_point' in namespace 'std'`; 749 `The mask must be a 64-bit integer`; 90 `unknown type name 'uint64_t'`; the rest single tests.

Remaining 81 by cause: `cucim_atomic_min/max` type mismatch 40; NVIDIA assembly in `test_ndimage_cache` 9; PyWavelets built for another NumPy 7 (this venv only); one-voxel-thick 3D blob against scikit-image's QHull 5; `spsolve` missing in CuPy on ROCm 4; fp64-ratio attribute missing 4; `make_unsigned<float16>` 2; `eigvalsh` internal error 2; SVD sign 2; random stream 2; int64 cval 1; block size from a zero attribute 1; pyramid tolerance 1; template bound 1.

Scratch edits, for the porter to redo properly: `#include <type_traits>` ahead of `_ndimage_includes` and `<type_traits>`, `<cstdint>` ahead of `_includes` when `cupy.cuda.runtime.is_hip`; the float16 trait specializations under `#ifndef __HIP__`; and in the warp spline kernel, on HIP:

    #define LANE_MASK (0xffffffffull << (__builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u)) & 32))

The spline fix was compared with `scipy.ndimage.spline_filter1d` (order 3, mirror) at (lines, samples, dtype, channels, warps per block): (1,64,f4,1,default), (3,64,f4,1,default), (5,64,f4,1,4), (7,33,f4,1,2), (600,33,f4,1,1), (601,33,f4,1,4), (9,600,f8,1,default), (9,512,f4,2,default), (1,600,f8,3,default). Largest error 5.5e-7 for f4 and 5.6e-16 for f8. The all-ones mask faulted at (1,64) and passed at (4,64) and (600,33).

Single checks: `test_pyramids_sigma_sequence_with_channel_axis[pyramid_laplacian-0]` passes with `HIPRTC_COMPILE_OPTIONS_APPEND=-ffp-contract=off`, `test_bounding_values` does not. `cp.asarray(float(2**63-1)).astype('i8')` gives 9223372032559808512 on the GPU.

### CuPy 14.2 defects found

- **Device attribute numbers.** `Device().attributes` on MI300X returns `MaxThreadsPerBlock` 0, `MaxBlockDimX` 0, `MaxSharedMemoryPerBlock` 0, `WarpSize` 1. The constants (`cudaDevAttrMaxThreadsPerBlock` is 0, `cudaDevAttrWarpSize` is 9) do not match the enum in ROCm 10.2's `hip_runtime_api.h`. `getDeviceProperties` is right: 1024, 65536, warpSize 64. Seen in cuCIM as a `ZeroDivisionError` from `spline_filter1d` on complex64 of shape (32769, 1025), axis 0.
- **`cp.linalg.eigvalsh`** on shape (262144, 3, 3), f4 and f8: `rocblas_status_internal_error`. (32768, 3, 3) is correct. Whether CuPy or rocSOLVER is at fault is not established.

### rocJPEG, hipFile, CCCL

- rocJPEG 1.13 capability query on MI300X, baseline JPEG: supported, ROI decode, 32 cores, 64x64 to 16384x16384, subsampling 444/440/422/420/400, no hardware RGB conversion. gfx1100 not queried.
- hipFile 0.6.0: driver open works; handle registration and an 8192-byte read into GPU memory work with and without `O_DIRECT` on overlayfs; `hipFileDriverGetProperties` returns 5030.
- `hipccl` in ROCm 10.2 is CCCL 3.0.2. `cuda::mr::resource_ref<cuda::mr::device_accessible>` compiles with hipcc when `LIBCUDACXX_ENABLE_EXPERIMENTAL_MEMORY_RESOURCE` is defined. `any_resource`, `<cuda/stream>`, `<cuda/devices>` and `<cuda/memory_pool>` are absent. Upstream pins CCCL 3.7.0.
- ROCm 10.2 has no static hipFile library.

### Not done here

No C++ was built, no gfx1100 run was made, and no nvcc compile was made (this host has no nvcc). `tests/` other than `tests/unit/core` needs the built library and was not run.

## Lesson for cuda-to-rocm: Runtime-compiled kernels are HIP debug builds for the shuffle mask check

For `faults-wavefront.md`, an addition to "A full 64-bit `*_sync` mask in 32-lane group code traps in a HIP debug build on wave64". A kernel compiled through hipRTC has no `NDEBUG` unless the caller adds it, and CuPy does not, so users of a released wheel hit the trap. In cuCIM's spline prefilter the all-ones mask raised `hipErrorLaunchFailure`; the same kernel with `HIPRTC_COMPILE_OPTIONS_APPEND=-DNDEBUG` gave correct results, and so did the caller's 32-lane mask without it. The mask is the fix. Test with a partly filled last block, because full blocks pass with the wrong mask. (cucim, ROCm 10.2, gfx942)

## Lesson for cuda-to-rocm: One launch failure fails every later test in the process

For `diagnosis.md`. After a kernel raises a hardware exception, every later GPU call in that process returns `hipErrorLaunchFailure`. With `pytest-xdist`, two or three faults became 3333 failures across unrelated modules. Take the first failure of each worker and rerun it in a fresh process before counting or classifying anything. (cucim)

## Lesson for cuda-to-rocm: double to int64 out of range does not saturate cleanly

For `faults-numerics.md`. Converting a `double` at or above 2^63 to `int64` gives 0x7FFFFFFFFFFFFFFF on CUDA and 0x7FFFFFFF00000000 on AMD (gfx942, ROCm 10.2). It appears when an integer extreme such as `INT64_MAX` passes through a `double` parameter, for example a boundary fill value. Keep such values in an integer type. (cucim)

## Rulings 2026-12-22 (jeffdaily): release packaging and hosting

- Wheel name `cucim-rocm-10-2` (matching MOAT's `cupy-rocm-10-2`; import name stays `cucim`), versions like `26.08.0+rocm10.2.amd0`. Upstream publishes `cucim-cu12` / `cucim-cu13` per CUDA major; a ROCm wheel is pinned to one ROCm minor (`rocm[libraries]>=10.2,<10.3`, `cupy-rocm-10-2`), so the minor is in the name. It cannot share an environment with `cucim-cu12`, `cucim-cu13` or `amd-hipcim`; release notes say to uninstall any other `cucim*` package first.
- Releases are GitHub Releases on AMD-Ecosystem/hipCIM, tagged like `v26.08.00-amd0`, on MOAT's own branches; AMD's `amd-develop` and other branches are not touched. Jeff tells the hipCIM team first (Teams message drafted 2026-12-22).
- Upstream dependencies (529796f): runtime `click`, `cupy-cuda13x[ctk]`, `lazy-loader`, `numpy`, `nvidia-nvimgcodec-cu13[nvjpeg,nvjpeg2k,nvtiff]`, `scikit-image`, `scipy`; build `rapids-build-backend`. No other RAPIDS library (no RMM, RAFT, cuDF or KvikIO). On ROCm: `cupy-rocm-10-2` for CuPy and rocJPEG/own codec layer for nvImageCodec (plan).

- 2026-12-22 (jeffdaily): the porter starts on linux-gfx942; the Python tests (`cucim.skimage`, `cucim.core`) run on linux-gfx1100 before the round is called ported.

- 2026-12-22 (jeffdaily): cuslide2 stays in scope as the last phase (after skimage/core, cuslide on rocJPEG, hipFile, packaging). ROCm has no nvImageCodec counterpart; the codec layer uses libtiff, the shared rocJPEG processor (GPU JPEG), and the CPU codecs for JPEG 2000, LZW and deflate, which the README and release notes name as CPU-decoded (CUDA decodes them on the GPU through nvJPEG2000/nvTIFF in cuslide2).

## Porter round 1 (2026-12-22, linux-gfx942, fork e8e3daa)

Phases 1 to 4 of the plan are done and pushed: `helper.h`, HIP build of libcucim / cumed / bindings, skimage and core, cuslide on rocJPEG with hipFile. **Next: packaging (phase 6 of the plan, which Jeff's order puts before cuslide2), then cuslide2.** The round stopped at this boundary because it was past the round budget. The state stays `porting`; the work lock is released.

### Results (MI300X, ROCm 10.2.0 wheels, CuPy 14.2.0 ROCm release wheel, Python 3.12.3)

| suite | result |
|---|---|
| `cucim.skimage`, `cucim.core`, `tests/unit/core` (6 shards x 10 workers) | 17441 passed, 0 failed, 245 skipped (vendored 3004, transform 1239, filters+morphology 9284, measure 1651, feature+segmentation+restoration 493, rest+core 1770) |
| `python/cucim/tests` without `unit/core`, default plugin, serial | 163 passed, 0 failed, 19 skipped (15 need cuslide2, 3 upstream gh-998, 1 upstream gh-626) |
| `cucim_tests` | 16 of 17 cases, 1150 of 1151 assertions; the failing case opens the private `philips_tiff_000.tif` |
| `cuslide_tests` | 2 of 3 cases, 1252 of 1253 assertions; same missing file |
| `interleave.hip` for all 25 Linux targets with `--offload-compress` | compiles, 11.7 KB object |

With 6 or 8 workers `test_read_region_cuda_memleak` fails: it measures memory used on the whole device. It passes alone, and 60 rounds of batched reads stay at 818 MiB.

### Commands

Everything is in the job directory. The venv is `$FLEET_VENV/py312`, because the pip guard refuses paths outside `$FLEET_VENV`. OpenSlide (headers from tag v4.0.0, library from the `openslide-bin` wheel) sits in a prefix that `CONDA_PREFIX` names for the build only; yasm comes from an unpacked Ubuntu package.

    export ROCM_PATH="$(rocm-sdk path --root)" CMAKE_PREFIX_PATH="$(rocm-sdk path --root)" MAX_JOBS=38
    CONDA_PREFIX=<openslide prefix> CUCIM_ENABLE_HIP=ON ./run build_local all release
    bash test_data/gen_images.sh
    CUCIM_TESTDATA_FOLDER=$PWD/test_data LD_LIBRARY_PATH=<openslide prefix>/lib build-release/bin/cucim_tests   # run from python/cucim/src/cucim/clara so the plugins are found
    cd python/cucim && PYTHONPATH=src python -m pytest -n 10 src/cucim tests/unit/core

`run` finds its top directory from the current directory's git root, so start it inside the fork; `utils/timeit.sh` changes directory first.

### rocJPEG against libjpeg-turbo

One tile, plane by plane: Y, Cb and Cr at most 1 apart; RGB at most 3 apart when libjpeg-turbo also upsamples without interpolation. Through `CuImage`: at most 3 for 4:4:4 and for RGB tiles, with and without JPEGTables; equal for progressive and 48x48 tiles, which take the CPU path with a warning. 4:2:2 and 4:2:0 tiles differ from `device="cpu"` at sharp color edges (mean 2.4 and 3.3 on a photograph) because rocJPEG repeats chroma samples and libjpeg-turbo interpolates. A 2-pixel stripe pattern differs by 45 on average for the same reason, and by the same amount between libjpeg-turbo's own two modes.

### Deviations from the plan

- P1/P5: the float16 trait specializations are kept on HIP. Dropping them makes `is_floating_point<float16>` false; keeping them also fixes P5.
- P7: on HIP the `max_dynamic_shared_size_bytes` setter is skipped (`hipFuncSetAttribute` returns `hipErrorUnknown`; HIP has one limit).
- `random_walker(mode="bf")` works through `splu` (factorization on the CPU by SciPy, solve on the GPU).
- hipFile rejects pinned and managed memory ("Memory type backing pointer is incompatible with hipFile"), so they use the POSIX path.
- `run build_local all` skips cuslide2 in HIP builds until its phase. Remove that then.
- The change in `cufile_driver.cpp` for a failed `cuFileDriverGetProperties` also applies to CUDA: default cache sizes instead of a message and 0.
- The spline prefilter's fp64 ratio falls back to 64 on ROCm because CuPy has no such constant. Results are right; the crossover to the warp kernel is not tuned for MI300X.

### Open: device-to-host copies lose data now and then (not cuCIM)

In about half of the parallel runs of `filters/tests/test_separable_filtering.py`, one comparison fails with 64 to 192 wrong consecutive values. What is established:

- The GPU data is right. A second `cp.asnumpy` of the same array is correct, and the first host copy stays wrong, so bytes were not written to the host buffer.
- 34 of 36 recorded holes start exactly on a 4 KiB page of the host buffer. The usual sizes are 256, 512 and 768 bytes. Of 35 failures, 34 were right after the second copy; the other was not looked into. The hole is nearly always in the first array copied after the kernels.
- `HSA_ENABLE_SDMA=0` does not help.
- With five copies of the file at 10 workers each, 8 rounds per setting: see the counts below. `GPU_PINNED_MIN_XFER_SIZE=100000`, which turns off pinning of pageable host memory in the HIP runtime, removed every failure.
- Loops of plain CuPy (`asnumpy` of a fresh kernel result, 1 and 30 processes, about 177,000 copies) did not reproduce it, so there is no standalone reproducer yet. ROCm 10.2.0, amdgpu 6.16.13, one MI300X, HIP device 7.

This can fail any test on this host that compares through host memory. Rerun a failure of this shape alone before reading it as a port defect. The variable is a diagnostic; it is not set anywhere in the port.

| setting | runs | runs with a failure | failed tests |
|---|---|---|---|
| default | 40 | 23 | 29 |
| `GPU_PINNED_MIN_XFER_SIZE=100000` | 40 | 0 | 0 |

### What the review must check

- **gfx1100 Python run: owed.** This host has no wave32 GPU. Run `cucim.skimage`, `cucim.core` and `tests/unit/core` on linux-gfx1100 at the round's head before the project is called ported. Watch `WARP_MASK` in the spline prefilter and the float-to-int64 conversion. Query rocJPEG's capabilities there before the first decode.
- **CUDA compile with nvcc on the mi355 host: owed.** It covers `helper.h`, the `CUCIM_ENABLE_HIP=OFF` paths of all CMake files, `cufile_driver.cpp`, `cufile_stub.cpp`, `ifd.cpp`, and the changed kernel preambles.
- Corrupt JPEG tiles end to end on a GPU: **not run.** The host-side parser was tested alone (ASan, UBSan, every prefix up to 900 bytes): it flags a stream without scan data and garbage, which `RocJpegDecoder::decode` turns into an error before any rocJPEG call, and a truncated stream, which goes to the CPU. The combined run was blocked by the harness's safety check, and the request forbids such streams on a shared GPU. Read `decode()` in `librocjpeg.cpp` with that in mind.
- `RocJpegProcessor::request` restates the tile selection of `NvJpegProcessor::request`; compare the two.
- `examples/cpp/CMakeLists.txt.examples.release.in` still names the CUDA language.
- Not tested: a real Aperio or Philips slide, a second GPU (`device="cuda:1"`), a runtime-only ROCm install (VA-API driver name), beside torch. The last two belong to packaging. RPATHs in the copied `.so` files still name the build tree.

- 2026-12-22 (jeffdaily): the first release line is `cucim-26.12` (upstream `release/26.12`), scaffolded once the development line passes review; 26.08 and 26.10 only if someone needs them. MONAI (dev, moat-port) pins `cucim-cu13>=26.6.0` only in its `nvimgcodec` extra (and notes cucim>26.8 needs NumPy 2.x, which MONAI validated with 2.5.5); its `cucim` extra is unpinned, so 26.12 satisfies MONAI. The plan's MONAI check with our wheel on gfx1100 is the proof.

## Porter round 2 (2026-12-22, linux-gfx1100, fork 89e46bb)

The wave32 run Jeff asked for. No wave32 defect was found in the kernels, and no test tolerance or kernel was changed for gfx1100. One port defect was found and fixed: a crash at exit in programs that link libcucim (not specific to wave32). One commit on top of e8e3daa: 89e46bb, `[ROCm] Do not close hipFile from a static destructor`.

Host: Radeon Pro W7800 48GB (gfx1100, warpSize 32, 64 KiB shared memory per block), amdgpu 7.1.9, ROCm 10.2.0 wheels, CuPy 14.2.0 ROCm release wheel, Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, scikit-image 0.26.0.

### Results

| suite | commit | result |
|---|---|---|
| `cucim.skimage`, `cucim.core`, `tests/unit/core`, default settings, cold kernel cache, 24 workers | e8e3daa | 17432 passed, 9 failed, 245 skipped (vendored 3004, transform 1239, filters+morphology 9280+4 failed, measure 1646+5 failed, feature+segmentation+restoration 493, rest+core 1770) |
| the same, warm cache, 26 workers | 89e46bb | 17437 passed, 4 failed, 245 skipped |
| filters+morphology and measure again, `GPU_PINNED_MIN_XFER_SIZE=100000`, 20 workers | e8e3daa sources | 9284 and 1650 passed, 0 failed (one more skip: a test that needs 4 GB of free GPU memory; it passed in the runs above) |
| the 9 tests that failed first, alone, 3 times | 89e46bb | 9 passed each time |
| `python/cucim/tests` without `unit/core`, serial | 89e46bb | 163 passed, 0 failed, 19 skipped (same skips as gfx942) |
| `cucim_tests` | 89e46bb | 16 of 17 cases, 1150 of 1151 assertions; the failing case opens the private `philips_tiff_000.tif` |
| `cuslide_tests` | 89e46bb | 2 of 3 cases, 1252 of 1253 assertions; same missing file |

The total of 17441 tests is the same as on gfx942. No default-settings run of the whole suite was free of failures. All 13 failures are attributed to the device-to-host copy defect below, not to the port.

Also run at 89e46bb: `cumed_tests` (passes), `cucim_benchmarks`, `cucim_primitives_benchmarks`, `cuslide_benchmarks`, `cumed_benchmarks` and `tiff_image` (all exit 0 on the generated 4096x4096 file). `cuslide_benchmarks` links the installed `install/lib/libcucim.so`, whose RPATH fits a wheel only, so it needs `$ROCM_PATH/lib` on `LD_LIBRARY_PATH`. `surface.json` now lists what is covered; the wheel and the cuslide2 parts are `owed`.

### Reading non-JPEG tiles with `device="cuda"` aborts the process (upstream behavior)

A deflate TIFF (`test_data/generated/tiff_stripe_4096x4096_256.tif`) reads exactly with `device="cpu"`, but with `device="cuda"` a worker thread throws `Unsupported compression method` and the process terminates. The check is upstream's: with a batch processor, `IFD::read_region_tiles` accepts JPEG only. The port did not change it, and no reader test covers it. It was read, not run, for CUDA, and LZW and JPEG 2000 take the same branch. So the plan's sentence that those codecs stay on the CPU "as they are on CUDA" holds for `device="cpu"` only; the README must not promise a CPU fallback for them. The libtiff line `Deflate compression support is not configured` is also upstream's (`zlib OFF`).

### Kernels the plan names, checked against SciPy on wave32

Largest absolute differences: spline prefilter (order 3, mirror, both axes, 1 to 1100 lines, 33 to 40000 samples) 5.5e-7 for f4 and 6.7e-16 for f8, and 5.3e-7 for complex64 of shape (32769, 1025); distance transform `_pba_2d`/`_pba_3d` on seven shapes 4.5e-7; Gaussian filter in 2D and 3D, sigma 1, 3 and 6, three modes, 3.6e-7 for f4 and 5.6e-16 for f8; median (`histogram_median` where it applies) equal for u1, i1 and u2 with 5, 15 and 31 wide footprints. u2 over the full range needs more shared memory than the 64 KiB there is and takes the sorting path with cuCIM's own warning, as designed.

Also the same as on MI300X: `Device().attributes` is wrong (0, 0, 0, 1), an out-of-range `double` to `int64` gives 0x7FFFFFFF00000000, and `cp.linalg.eigvalsh` on (262144, 3, 3) returns `rocblas_status_internal_error`.

### rocJPEG on gfx1100

Queried before the first decode: supported, baseline only, 1 core reported, ROI decode, 64x64 to 16384x16384, subsampling 444/440/422/420/400, no hardware RGB conversion. So JPEG tiles decode on the GPU here. Through `CuImage`, against `device="cpu"`, on a 2048x2048 photograph: at most 3 apart for 4:4:4, 1 for RGB tiles, 25 (mean 0.5) for 4:2:2 and 36 (mean 0.7) for 4:2:0, the chroma upsampling difference round 1 describes; 48x48 tiles are equal and warn that they are decoded on the CPU. Repeated reads with 4 workers are equal. No stream without scan data was fed to the decoder.

### The defect fixed

`cucim_tests` ended with SIGSEGV after its summary, every time. libcucim loads hipFile with dlopen, and in a program that links libcucim the dynamic linker finalizes hipFile first; `~CuFileDriverInitializer` then called `hipFileDriverClose()`, which clears a destroyed map (`hipFile::BatchContextMap::clear`). HIP builds no longer make that call. Python loads libcucim at run time and exited cleanly before too. Round 1 did not record an exit status, so gfx942 probably crashed as well.

### Device-to-host copies lose data now and then (not cuCIM; seen on gfx1100 too)

Round 1's finding, on a second GPU and driver. Registered as `hip-d2h-pageable-copy-holes`.

- An out-of-tree pytest plugin made `cp.asnumpy` copy the same unchanged array three times. The copies disagreed 7 times (64 to 1235 values) in default-settings runs, and never with `GPU_PINNED_MIN_XFER_SIZE=100000`.
- `test_filter_axis_views.py` with `test_separable_filtering.py`, 4 or 5 workers per copy, complete runs only: default settings 10 of 10 copies had a failure (28 failed tests); with the variable 0 of 11.
- The failures show runs of zeros or stale values in results that are otherwise right.
- The perimeter and solidity tests fail because scikit-image's reference is computed from a damaged host copy of the labels.
- Plain CuPy with the same array size (12 processes, 969 copies) did not reproduce it. There is still no standalone reproducer.
- The variable is a diagnostic and is not set anywhere in the port. It can silently give a user wrong pixels, so it matters beyond the tests.

### Slow spells on this host

For minutes at a time everything in the job venv ran 10 to 50 times slower: a bare `import cupy; cp.ones(3).sum()` took 15 to 45 s, then 0.8 s a few minutes later, alone or with 24 others. Several repeat runs of the two files above hit their time limit in such a spell; they are left out of the counts. cuCIM is not involved. The cause was not found. Other jobs kept the load at 40 to 65.

### Commands

As in round 1, with `device-gfx1100` and `MAX_JOBS=8`; the venv was made with `uv venv --seed` because the image's Python 3.12 has no `ensurepip`. yasm 1.3.0 came from an unpacked Ubuntu package.

    CONDA_PREFIX=<openslide prefix> CUCIM_ENABLE_HIP=ON ./run build_local all release
    cd python/cucim
    PYTHONPATH=src python -m pytest -q -n <N> --dist=worksteal <shard paths>
    PYTHONPATH=src python -m pytest -v tests --ignore=tests/unit/core      # serial, nothing else on the GPU

### What the review must check

- **This is not the whole port. Later rounds owe packaging (phase 6) and then cuslide2 (phase 5).** Packaging includes the wheel `cucim-rocm-10-2`, the runtime-only install test, the check beside torch, **and the README's ROCm section: no document in the fork mentions ROCm yet**. cuslide2 is last by Jeff's ruling of 2026-12-22; `run build_local all` skips it in HIP builds until then.
- **CUDA compile with nvcc on the mi355 host: still owed.** The list in round 1 stands; 89e46bb adds only a `CUCIM_ENABLE_HIP` block to `cufile_driver.cpp`.
- **Re-run on gfx942 at 89e46bb:** `cucim_tests` with its exit status (expect 1 from the missing slide, not 139) and the reader tests. No kernel or Python file changed, so round 1's skimage and core results are for the same sources.
- 89e46bb: hipFile is not closed when a process unloads libcucim without exiting. hipFile stays loaded (`RTLD_NODELETE`), so the cost is one open driver.
- Non-JPEG tiles with `device="cuda"` abort the process, from upstream code (section above). Decide whether the port leaves it.
- A failure in a parallel run that shows a run of zeros or stale values: rerun it alone before calling it a port defect.
- Open from round 1, unchanged: corrupt JPEG tiles end to end on a GPU; `RocJpegProcessor::request` against `NvJpegProcessor::request`; `examples/cpp/CMakeLists.txt.examples.release.in` names the CUDA language; a real Aperio or Philips slide; a second GPU (`device="cuda:1"`); RPATHs in the copied `.so` files.

## Lesson for cuda-to-rocm: Do not call a dlopened ROCm library from a static destructor

For `faults-memory-streams.md`. cuCIM opens hipFile in a static constructor and closed it in the matching destructor. In a program that links the project's library, the dynamic linker finalizes a library that was loaded with dlopen before the one that loaded it, so the close call ran on destroyed objects: SIGSEGV at exit, after every test had passed. The same library loaded from Python exits cleanly, so a Python suite does not show it. Skip the call at process exit, and check the exit status of C++ test programs, not only their summary. (cucim, hipFile 0.6.0, ROCm 10.2)

## Lesson for cuda-to-rocm: Copy twice to tell a bad host copy from a bad kernel

For `diagnosis.md`. When a comparison fails now and then under parallel load with a run of zeros or stale values, replace `cupy.asnumpy` in a pytest plugin with a version that copies the same array three times and logs any difference. Copies of an unchanged array that disagree clear the kernel. `GPU_PINNED_MIN_XFER_SIZE=100000` (no pinning of pageable host memory) then tells whether the pinned path is involved. A test's CPU reference can be the damaged side, if it is computed from a host copy. (cucim, ROCm 10.2, gfx942 and gfx1100)
