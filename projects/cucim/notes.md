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

## Lesson for cuda-to-rocm: Floating point to int64 out of range does not saturate cleanly

For `faults-numerics.md`. CUDA saturates a floating-point value that is out of range for `int64`. AMD GPUs convert the two 32-bit halves separately, so the result can be wrong at both ends, and the sign can flip. Measured on gfx942 with ROCm 10.2:

| input | result | saturated value |
|---|---|---|
| double 2^63 | 0x7FFFFFFF00000000 | INT64_MAX |
| float -1e30 | +4294967296 | INT64_MIN |
| float -1e19 | +8446744093203103744 | INT64_MIN |
| double -1e19 | -9223372034873491456 | INT64_MIN |

It appears when an integer extreme passes through a `double` parameter (a boundary fill value), and in filters that write `int64` output. Clamp both ends before the cast, and test both ends for `float` and `double`; a test of the upper end alone passes with half a fix. (cucim)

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

## Review 2026-12-23 (linux-gfx942, fork 89e46bb)

Verdict: `changes-requested`, for findings 1 and 2. Range 529796fc..89e46bb, read commit by commit. A child agent checked every finding against the code. Host: MI300X, ROCm 10.2.0 wheels, CuPy 14.2.0 ROCm wheel, Python 3.12, one GPU pinned. The nvcc compile of the CUDA path runs on another host and is not part of this record. As agreed before the review, packaging, the README ROCm section and cuslide2 are later rounds and are not counted as defects.

### Findings that block

1. `python/cucim/src/cucim/skimage/_vendored/_ndimage_filters_core.py:254-258`: the HIP `convert()` clamps only the upper bound, so a negative value below the int64 range changes sign or is wrong. Measured through the vendored `ndimage` filters (minimum, median, uniform, grey_erosion, correlate; size 3, `output=int64`); every result should be INT64_MIN:

   | input | result |
   |---|---|
   | float32 -1e30 | +4294967296 |
   | float32 -1e19 | +8446744093203103744 |
   | float64 -1e19 | -9223372034873491456 |

   Fix: add a lower clamp for signed `B`, and a test with values below and above the range for float32 and float64. uint64 output is not affected (`cast()` passes only non-negative values or NaN). NaN gives 0 here; the PTX manual says 0x8000000000000000, which was not checked on NVIDIA. Correct the comment at :236-238 to match what the code then does.
2. `cpp/plugins/cucim.kit.cuslide/src/cuslide/jpeg/librocjpeg.cpp:350-360` (constant at :29): the staging surface always holds 128 tiles, whatever the batch. It is allocated for each `device="cuda"` read that reaches the hardware decoder and freed afterwards. Peak device memory for reading one 256x256 patch: 180 MiB with 256-pixel tiles, 228 (512), 1668 (2048), 6276 (4096). `NvJpegProcessor` sizes its buffers by the batch. Fix: pass `min(gpu_batch_size_, 128)` from `rocjpeg_processor.cpp:28`.

### To fix in the same round

3. `python/cucim/src/cucim/skimage/feature/tests/test_corner.py:339-340`: the comment blames the workspace size. The cause is a batch count above 65536 (see eigvalsh below). The workaround itself is right.
4. `cpp/src/filesystem/cufile_driver.cpp:318-323`: this change is not guarded, so the CUDA build loses the "cuFileDriverGetProperties() failed!" message. The default sizes are an improvement on CUDA too (a size of 0 read nothing or wrong data). Keep them and restore the message, at least for CUDA.
5. No test outside cuslide2 compares GPU-decoded pixels (`test_batch_decoding.py` checks only shapes) and the port adds a decoder without one. Add a cuda-against-cpu pixel test: YCbCr, RGB, shared JPEGTables, and the small-tile CPU fallback. Upstream has the same gap for nvJPEG.
6. `python/cucim/src/cucim/skimage/_vendored/tests/test_ndimage_cache.py:67-69`: assumes a 100 MHz wall clock. HIP says to query `hipDeviceAttributeWallClockRate` (`hip_runtime_api.h:633`). gfx90a runs it at 25 MHz, so the delay is 4 times longer there. Minor.
7. The lesson "double to int64 out of range does not saturate cleanly" in this file is incomplete: 0x7FFFFFFF00000000 is only one of the wrong results, and negative and float32 inputs are worse because the sign can flip. Correct it before it is promoted; finding 1 has the values.

### Squash list (commit messages only, not blocking)

- ff851a9: "Out-of-range conversions ... saturate as they do on CUDA" is too broad, see finding 1.
- e8e3daa: the Test Plan runs `pytest -n 8 tests`. The memory-leak test reads whole-device memory, so `tests` must run serially.
- 3ff8cfb: does not say that the default cache sizes and the removed message also affect CUDA.

### Inherited from upstream, waiting for a decision

- `read_region(..., device="cuda")` hangs when the locations share few distinct tiles. On a 256-tile JPEG with `batch_size=1, num_workers=1` and 64x64 patches: `[(64*i,0) for i in range(10)]` and `[(0,0)]*20` both hit a 30 s timeout (rc 124); the same calls on the CPU finish, and 10 locations in different tiles finish on the GPU. `rocjpeg_processor.cpp:84-90` returns to wait for more patches when fewer than `gpu_batch_size_` tiles are queued. `nvjpeg_processor.cpp:225-243` has the same rule by reading; it was not run on NVIDIA. This is a plausible real use (dense small patches), so it deserves a fix.
- Non-JPEG tiles with `device="cuda"` abort the process (rc 134, "Unsupported compression method"): deflate, LZW, and also uncompressed tiles, with `num_workers` 0 and 2. JPEG 2000 was not run. The code is not touched by the port.
- `ifd.cpp:892-897` calls host `memset` on device memory for a patch outside the image. It works here (rc 0, zeros), so nothing to do for this port.

### Results

| check | result |
|---|---|
| `./run build_local all release`, `CUCIM_ENABLE_HIP=ON` | rc 0 |
| cuslide plugin for all 25 ROCm 10.2 Linux targets | rc 0; 25 distinct targets in `llvm-objdump --offloading`; 3.0 MB. Every GPU run below used this plugin |
| skimage, core, tests/unit/core, defaults | 17435 passed, 4 failed, 247 skipped |
| same, `GPU_PINNED_MIN_XFER_SIZE=100000` | 17440 passed, 0 failed, 246 skipped |
| two 4 GB tests, which can skip on low free memory, alone | 2 passed |
| reader tests, serial, GPU otherwise idle | 163 passed, 19 skipped, rc 0 (15 cuslide2, 3 gh-998, 1 gh-626) |
| `cucim_tests` | rc 1: 16 of 17 cases, 1150 of 1151 assertions; the failure is a slide file that is not public (`test_metadata.cpp:185`). No SIGSEGV at exit |
| `cuslide_tests` | rc 1: 2 of 3 cases, 1252 of 1253; also a missing slide |
| `cumed_tests` | rc 0 |
| process exit after a GPU decode | 30 of 30 rc 0 |
| file I/O and hipFile (5 read flags, 2 write flags; device, pinned, managed, host memory; aligned and not) | 104 cases, 0 wrong |
| 6 threads, 288 GPU reads | 0 mismatches |
| JPEG header parser, host only, ASan and UBSan | none of the 1433 proper prefixes and no stream without scan data is accepted for the GPU; 200000 fuzz iterations clean. A scan cut to 1, 2 or 16 bytes that still ends in EOI is accepted; not tried on the GPU |
| `helper.h` | fresh text, no NVIDIA paragraph; `scan-nvidia` clean; both callers of `unload_library` check for null |
| `jargon.py --port cucim`, ASCII, titles, trailers | clean |
| exported `tf::` symbols in `libcucim.so.27` | 0 |

The two skimage passes ran at the same time, 42 workers each. The 4 failures of the default pass are `test_separable_kernel_sizes_3d` (`convolve1d-7-0-shape1`, `convolve1d-10-1-shape1`, `convolve1d-10-2-shape1`: 192 consecutive wrong values, zeros in the two whose output was read) and `test_perimeter[True-0.025-0.1-shape1]` (the reference side has 237 labels against 169). All pass alone, 3 times each. They match `hip-d2h-pageable-copy-holes` and disappear with the setting, so they are attributed to that defect and not to the port. That is one pass with each setting, not a rate.

rocJPEG against `device="cpu"` (tiles of 240, 256 and 512; single and batched reads):

| subsampling | max difference | mean |
|---|---|---|
| 4:4:4 and RGB | 3 | not recorded |
| 4:2:2 | 85 | 2.4 |
| 4:2:0 | 129 | 3.3 |

Against libjpeg-turbo with `TJFLAG_FASTUPSAMPLE` the maximum is 3 and the mean 0.028 for every subsampling, so the larger 4:2:x differences are chroma interpolation only.

### eigvalsh: a batch-count limit in rocSOLVER

CuPy is not involved. Direct calls to `rocsolver_ssyevj_strided_batched` and `rocsolver_ssyevd_strided_batched` succeed at a batch of 65536 and return `rocblas_status_internal_error` at 65537, 131072 and 262144, for n=3 and n=8. So it is a limit on the batch count, not memory. The open issue ROCm/rocm-libraries#14983 (grids above 65536 in y or z on gfx12) looks related but describes another architecture. Not rerun on a ROCm newer than 10.2.

```cpp
#include <rocsolver/rocsolver.h>
#include <hip/hip_runtime_api.h>
#include <cstdio>
#include <vector>
int main() {
  rocblas_handle h; rocblas_create_handle(&h);
  const int n = 3;
  for (int bc : {65536, 65537}) {
    std::vector<float> a((size_t)n * n * bc);
    for (int b = 0; b < bc; b++) for (int i = 0; i < n; i++) for (int j = 0; j < n; j++)
      a[(size_t)b * n * n + i * n + j] = (i == j) * (b % 7 + i) + 0.25f;
    float *A, *W, *R; int *I;
    hipMalloc(&A, a.size() * 4); hipMalloc(&W, (size_t)n * bc * 4);
    hipMalloc(&R, (size_t)n * bc * 4); hipMalloc(&I, bc * 4ull);
    hipMemcpy(A, a.data(), a.size() * 4, hipMemcpyHostToDevice);
    auto s = rocsolver_ssyevd_strided_batched(h, rocblas_evect_none, rocblas_fill_lower,
                                              n, A, n, n * n, W, n, R, n, I, bc);
    printf("batch=%d %s\n", bc, rocblas_status_to_string(s));
  }
}
```

(Shortened from the program that was run, which also covered syevj, n=8 and the other batch sizes.)

### Commands

`$OPENSLIDE` is the OpenSlide prefix; porter round 1 has the environment setup.

```
CONDA_PREFIX=$OPENSLIDE CUCIM_ENABLE_HIP=ON ./run build_local all release
# all targets: set CMAKE_HIP_ARCHITECTURES in the cache of the plugin's build-release with cmake, then
./run build_local cuslide && ./run build_local cucim
cd python/cucim
PYTHONPATH=$PWD/src python -m pytest -q -n <w> --dist=worksteal -p no:cacheprovider src/cucim/skimage src/cucim/core tests/unit/core
GPU_PINNED_MIN_XFER_SIZE=100000 PYTHONPATH=$PWD/src python -m pytest ...   # same arguments
```

The suite ran as six parallel shards from an exported copy of 89e46bb. `./run` has no option for GPU targets. `build_local cuslide` deletes the `.so` files from `clara/` (upstream behavior); `build_local cucim` copies them back.

### For the packaging round

- The copied `.so` files keep a RUNPATH into the build tree and the venv SDK, with an empty entry.
- `./run` needs a way to choose GPU targets.
- `examples/cpp/CMakeLists.txt.examples.release.in` still has `LANGUAGES CUDA CXX`.

### Environment and what was not tested

The porter's `py312`, `openslide` and `yasm` were hard-link copied with `cp -al`; launcher shebangs and three symlinks were rewritten in the copy only, and nothing in it refers to the old job. No tracked file in the fork clone was changed, and nothing was pushed to the fork.

Not tested: a second GPU, real Aperio or Philips slides, a runtime-only install, use in one process with torch.

## CUDA 12.8 compile check at 89e46bb (2026-12-22, linux-gfx950, no NVIDIA GPU)

Fork `moat-port` 89e46bb against upstream 529796fc. nvcc and NVRTC 12.8.93, GCC 13.3, CMake 4.4.5, Python 3.12.3. Run time: **`cuda-not-validated`** (no NVIDIA GPU; no kernel ran). Records only: no state, lock or fork change.

**Result: no compile or link regression. One unintended CUDA change for the reviewer (item 1): the port looks up a different cuFile symbol. It is harmless with every libcufile that CUDA 12 or 13 ships, as far as checked.**

### Differences that reach a CUDA user

1. **`gds/src/cufile_stub.cpp` now looks up `cuFileDriverClose_v2` instead of `cuFileDriverClose`.** `cufile.h` has `#define cuFileDriverClose cuFileDriverClose_v2`. Upstream's `IMPORT_FUNCTION` uses `#name` directly, which does not expand the macro. The port passes `name` through a second macro, `CUFILE_SYMBOL(name)`, which does. The other 12 names are unchanged. libcufile 1.4.0 (CUDA 11.8), 1.5.1, 1.6.1, 1.7.2, 1.8.1, 1.9.1 and 1.13.1 (12.8) export both names, and the old one only calls the new one, so nothing changes there. libcufile 1.0.0, 1.1.1, 1.2.1 and 1.3.1 do not have `_v2`: the lookup would give null and the driver would not be closed. cuCIM supports CUDA 12 and 13 only. Suggested fix: use `#name` directly in the CUDA branch of `IMPORT_FUNCTION`.
2. **`cufile_driver.cpp`: when `cuFileDriverGetProperties` fails**, the cache sizes become 128 MiB and nothing is printed; upstream printed a message and left them at 0. Failure path only. Deliberate (round 1), but it is shared code and the message is lost on CUDA.
3. **`dynlib/helper.h` is an installed header.** `load_library` takes an `std::initializer_list` where it took a `std::vector`, so outside code that passes a vector no longer compiles (confirmed with nvcc). No caller in the tree does. `unload_library(nullptr)` is no longer guarded; both callers check first. `get_last_load_library_error()` returns an empty string where upstream built a `std::string` from a null pointer.
4. `run build_local cuslide2` prints a new CMake warning, "Manually-specified variables were not used by the project: CUCIM_ENABLE_HIP", because that plugin does not declare the option yet. Cosmetic.

### C++ build

`./run build_local <libcucim|cuslide|cuslide2|cumed|cucim> release` for both commits at the same absolute path, so objects compare byte for byte. All five components build at both commits.

| compared | result |
|---|---|
| compile commands, 1294 | same, except `-DCUCIM_ENABLE_HIP=0` added to 33 in libcucim and `cufile_stub` |
| compiler warnings | same |
| link lines, 299 | same (static cudart, nvJPEG and culibos; cuFile through the stub) |
| objects, 863 | 859 byte-identical |
| NEEDED, RUNPATH, SONAME, exported and undefined dynamic symbols | same for every library and program |
| installed files | same lists (2652 in `install`); 4 differ there: `helper.h`, `libcucim.so`, `cucim-config.cmake`, `cucim-targets.cmake`. In the plugins only `cucim.kit.cuslide` differs |
| wheel `cucim_cu12-27.2.0-cp312-abi3` | builds at both; same 364 files, same metadata |

The four objects:

- `cucim_plugin.cpp`: the inlined `load_library` error path (item 3).
- `cufile_stub.cpp`: one string (item 1); the instructions are the same.
- `cufile_driver.cpp`: the constructor (item 2). The rest is function order, string labels and line numbers.
- `ifd.cpp`: line numbers in messages, shifted by 10.

`cucim-config.cmake` wraps the old content in `if(OFF) ... else()`, and `cucim-targets.cmake` gains an include entry that evaluates to nothing. The three plugins and the binding consume both files and get the same compile commands. The new `helper.h` also compiles as CUDA C++20 with nvcc and loads, resolves and reports errors correctly. `cucim_tests` without a GPU or sample files gives the same 13 passed and 4 failed cases at both commits.

### Device code

No CMake target compiles a `.cu` file with nvcc; CuPy compiles them all at run time. They were therefore compiled with NVRTC through CuPy 14.3.0 (`cupy-cuda12x`) for sm_80 and sm_90. A no-op stand-in for the CUDA runtime let cuCIM's own code and tests build their kernels; launches did nothing, so test results mean nothing and are not reported. **No kernel failed to compile at either commit or target.** The port edits none of the `.cu` and PBA files.

Kernels are paired after undoing the port's text edits (`#ifdef __HIP__` blocks, `convert<B>`, `WARP_MASK`, `uint64_t`/`int64_t` spelling), then code, constant and shared-memory sections are compared.

| | sm_80 | sm_90 |
|---|---|---|
| kernels compiled, upstream / port | 7767 / 7780 | 7799 / 7780 |
| paired | 7623 | 7628 |
| paired, same device code | 7552 | 7549 |
| paired, different device code | 71 | 79 |

| source | pairs per target | device code |
|---|---|---|
| `pba_kernels_2d.h`, `pba_kernels_3d.h` | 4, 2 | same |
| `_hessian_det_appx.cu`, `blob.cu` | 4, 4 | same |
| `histogram_median.cu` | 96 | same |
| `histogram_rank.cu` | 20 (sm_80), 18 (sm_90) | same |
| spline prefilter | 698 (175 with changed text) | same |
| regionprops intensity | 53, 58 | same |
| separable filtering | 570, 571 | 12 and 22 differ |
| all kernels with ndimage `cast()`, separable included | 2762, 2754 | 71 and 79 differ |

All differing kernels contain `cast()`, which now calls a one-line `convert<B>(a)` that returns `(B)a`. The meaning is the same; the extra inlined call changes instruction selection. About half have the same opcodes in another order or with other registers. The rest differ in loads and stores (one 8-byte load against two 4-byte loads, for complex64), moves, integer address arithmetic and branches. No floating-point arithmetic opcode count differs. Results should not change; speed was not measured. Keeping `return (B)a;` in `cast()` for CUDA would remove the difference.

The unpaired 2% are kernels seen at one commit only, because tests stop early or crash without a GPU (45 worker crashes; the full `port` sm_90 run was stopped at 98% after its kernels were covered by reruns). Those looked at differ from their nearest partner in dtype, filter width or a constant, not in port code.

Python paths: `getDeviceProperties` has the keys the port now reads (`maxThreadsPerBlock`, `maxThreadsDim`, `sharedMemPerBlock`, `sharedMemPerBlockOptin`) in CuPy's CUDA build, and `driver_types.h` describes them as it does the attributes they replace. `random_walker` still calls `spsolve` on CUDA.

### Not covered

- Anything at run time, including GPU decoding, cuFile I/O and cuslide2 with a real nvImageCodec. cuslide2 loads nvImageCodec with dlopen and builds against the headers in the tree; the library was not installed, and the directly linked variant (`WITH_DYNAMIC_NVIMGCODEC=OFF`) was not built.
- `CUCIM_STATIC_GDS=ON`, debug builds, CUDA 13, and the GCC 14 that upstream's conda builds use.
- The anisotropic distance transform stopped in CuPy's Thrust sort in the direct runs. Its raw kernels are in the PBA files above.

### Commands

OpenSlide (v4.0.0 headers, `openslide-bin` library) and yasm sit in a prefix named by `CONDA_PREFIX`, as in round 1.

    export CUDACXX=/usr/local/cuda-12.8/bin/nvcc CUDA_HOME=/usr/local/cuda-12.8 CONDA_PREFIX=<openslide prefix> MAX_JOBS=64
    ./run build_local all release
    python -m pip wheel python/cucim --no-deps --no-build-isolation -w <dir>
## Porter round 3 (2026-12-23, linux-gfx942, fork f8daea5)

Answers "Review 2026-12-23". Seven commits on 89e46bb, no history rewritten. The state is `ported`; the work lock is released.

| review item | commit | change |
|---|---|---|
| 1 | 6def45a | `convert()` also clamps below the int64 range; comment corrected |
| 5 | 0c25018 | new `tests/unit/clara/test_rocjpeg_decoding.py`, GPU pixels against the CPU path |
| 2 | 6aba626 | staging buffer holds one GPU batch, at most 128 tiles |
| hang | 48de5e0 | `RocJpegProcessor::request` decodes a partial batch when a task in progress needs it |
| 4 | cb7f544 | the `cuFileDriverGetProperties() failed!` message is back for CUDA; default sizes kept in both builds |
| 6 | 2d534ab | delay kernel asks HIP for the wall clock rate (attribute 10017, 100000 kHz here) |
| 3 | f8daea5 | `test_corner.py` comment: more than 65536 matrices in a batch |
| 7 | this file | the int64 lesson is corrected above |

Not changed, as asked: the abort for non-JPEG tiles with `device="cuda"`, `eigvalsh`, the nvJPEG code.

### Peak GPU memory for one 256x256 patch

| tile size | 89e46bb | f8daea5 |
|---|---|---|
| 256 | 158 MiB | 180 MiB |
| 512 | 228 MiB | 136 MiB |
| 2048 | 1668 MiB | 180 MiB |
| 4096 | 6276 MiB | 324 MiB |

One run each, sampled with `memGetInfo`. The review measured 180 MiB for 256-pixel tiles on 89e46bb, so that row shows no real change.

### The hang

The loader requests more patches only after the current ones finish. `request()` held tiles back until a full GPU batch was queued, even when a patch in progress needed one of them. The next call to `request()` comes after at most `gpu_batch_size_` tile tasks, so it now checks that many tasks at the front of the queue and decodes at once if one of them lacks its tile. The same check overrides the "previous batch still in use" return. Deferring no longer moves `fetch_after_`.

It was wider than the review's two cases: 100 random 600x600 patches with `batch_size=2, num_workers=4` on a 1024x1024 image with 256-pixel tiles also hung on 89e46bb.

Tests: seven patch lists, each in a child process with a 60 s limit, compared with the whole image; also an iterator that is dropped after one patch. About 1 s each now, all seven time out on 89e46bb. A separate random stress (3 seeds of 45 s; patch 16 to 1100, batch 1 to 8, 1 to 6 workers, prefetch 0 to 4) made 6500 reads of 261579 patches with no hang and no wrong pixel.

**What would confirm it for nvJPEG.** `nvjpeg_processor.cpp` has the same rule by reading and was not run. On an NVIDIA GPU, with an unmodified upstream cuCIM (`cucim-cu13`, or a build of 529796f) and any JPEG TIFF with 256x256 tiles, at least 2048x512 pixels:

    cat > hang.py <<'EOF'
    import sys
    from cucim import CuImage
    img = CuImage(sys.argv[1])
    loc = {"row": [(64 * i, 0) for i in range(10)], "same": [(0, 0)] * 20,
           "spread": [(256 * (i % 7), 256 * (i // 7)) for i in range(10)]}[sys.argv[2]]
    print(sum(1 for _ in img.read_region(loc, (64, 64), batch_size=1, num_workers=1, device=sys.argv[3])))
    EOF
    for k in row same spread; do for d in cuda cpu; do timeout 60 python hang.py x.tif $k $d; echo "$k $d rc $?"; done; done

The defect is confirmed if `row cuda` and `same cuda` end with rc 124 while `spread cuda` and all `cpu` runs print the count with rc 0. Leave `ENABLE_CUSLIDE2` unset, or another decoder is used.

### GPU pixels against the CPU path

1024x1024 image, tiles of 240 and 256, whole-image and batched reads, with and without shared JPEGTables:

| tiles | largest difference | mean | limit in the test |
|---|---|---|---|
| RGB | 1 | 0.026 | 3 |
| 4:4:4 | 3 | 0.032 | 3 |
| 4:2:2 | 3 | 0.028 | 4 |
| 4:2:0 | 3 | 0.039 | 4 |

The mean limit is 0.1 for all. 4:2:2 and 4:2:0 differ from the CPU for a second reason besides rounding: libjpeg-turbo interpolates chroma and rocJPEG repeats samples. The review measured up to 85 and 129 for that at sharp color edges, which is no useful limit, so the test image has sharp luma and slowly changing chroma. 48x48 tiles are decoded on the CPU and are equal.

`tifffile` with `photometric="rgb"` and JPEG writes YCbCr unless `compressionargs` has `outcolorspace`. The review's `rgb_256.tif` is YCbCr 4:4:4, so its RGB row did not cover the RGB path (planar output and the interleave kernel). The new test writes real RGB tiles and checks the tag. Whether round 1's RGB files had the same problem is not known.

### Results (MI300X, ROCm 10.2.0 wheels, CuPy 14.2.0 ROCm wheel, Python 3.12.3)

| check | result |
|---|---|
| `./run build_local all release`, `CUCIM_ENABLE_HIP=ON` | rc 0 |
| skimage, core, tests/unit/core, `GPU_PINNED_MIN_XFER_SIZE=100000` | 17503 passed, 0 failed, 247 skipped |
| same, defaults | 17499 passed, 6 failed, 245 skipped |
| two 4 GB tests that skipped in the first row, alone | 2 passed |
| reader tests, serial, no other run of this job on the GPU | 182 passed, 19 skipped (same skips as the review), rc 0 |
| new int64 tests | 64 passed; on 89e46bb 16 failed, 48 passed |
| new JPEG tests | 19 passed; on 89e46bb 8 failed (7 hangs, memory), 11 passed |
| `cucim_tests` | rc 1: 16 of 17 cases, 1150 of 1151 assertions; private `philips_tiff_000.tif` |
| `cuslide_tests` | rc 1: 2 of 3 cases, 1252 of 1253 assertions; same file |
| `cufile_driver.cpp`, `-DCUCIM_ENABLE_HIP=0 -fsyntax-only` against the HIP headers | rc 0, message present |
| `jargon.py --port cucim` | clean |

The 6 failures with defaults: `test_separable_kernel_sizes_3d` (`convolve1d-10-0-shape1`, `correlate1d-1-1-shape1`, `correlate1d-1-2-shape1`), `test_image[blob_kwargs1-3-3]`, `test_feret_diameter_max[blob_kwargs0-spacing2-2]`, `test_axis_zero_view_respects_grid_limit[1]`. Five show 32 to 192 wrong values, with zeros where the output was read; the feret test found 10 labels on one side and 21 on the other. All six pass alone, 3 times. This matches `hip-d2h-pageable-copy-holes`. Both passes ran at the same time.

`test_cache_miss_leaves_caller_work_pending[True-weights]` failed once in an earlier run, with a cold kernel cache and another test run beside it: its 250 ms delay ended before the check. It passed in 6 of 6 later runs and in both full passes. The delay is the same number of ticks as before on this GPU.

NaN to int64 stays 0, which upstream's `test_nan_samples_store_zero` expects from the interpolation code. Values above the range give INT64_MAX as on CUDA; SciPy gives INT64_MIN on x86, so the test compares with SciPy only where SciPy is defined.

### Commands

    CONDA_PREFIX=<openslide prefix> CUCIM_ENABLE_HIP=ON ./run build_local all release
    cd python/cucim
    GPU_PINNED_MIN_XFER_SIZE=100000 PYTHONPATH=src python -m pytest -q -n <w> --dist=worksteal <shard paths>   # and once without the variable
    PYTHONPATH=src python -m pytest -q tests --ignore=tests/unit/core      # serial

The baseline of the new tests ran the kernels of 89e46bb from `git archive` and the library built by the review job. The environment is a `cp -al` copy of the review job's; shebangs and symlinks were rewritten in the copy, and nothing in it points at that job.

### Squash list (commit messages only)

- ff851a9: "Out-of-range conversions ... saturate as they do on CUDA" was true for the upper end only; 6def45a completes it.
- e8e3daa: the Test Plan runs `pytest -n 8 tests`; `tests` must run serially.
- 3ff8cfb: does not say that the default cache sizes and the removed message affect CUDA; cb7f544 restores the message.
- 6def45a, 6aba626, 48de5e0, cb7f544 and f8daea5 fix commits of this branch, so they fold into ff851a9, e8e3daa, e8e3daa, 3ff8cfb and 9f79ec3. 2d534ab folds into 9f79ec3.

### What the review must check

- **CUDA compile with nvcc on the mi355 host at f8daea5.** 89e46bb passed there ("CUDA 12.8 compile check at 89e46bb", which arrived during this round). New on that path since then: `cufile_driver.cpp` in C++, and text inside `#ifdef __HIP__` in the skimage `cast()` kernels. The rocJPEG files are not in the CUDA build.
- That check's item 2 (lost cuFile message) is fixed by cb7f544. Not acted on, because they were not part of this round: item 1 (`cuFileDriverClose_v2` lookup on CUDA; suggested fix: `#name` in the CUDA branch of `IMPORT_FUNCTION`), item 3 (`helper.h` signature), and the extra `convert<B>()` call in `cast()` that changes instruction selection on CUDA. The reviewer decides whether they need a change.
- **gfx1100 run of the new tests at f8daea5:** `tests/unit/clara/test_rocjpeg_decoding.py` (serial; the pixel limits were measured on gfx942 only) and `src/cucim/skimage/_vendored/tests/test_ndimage_filters.py -k int64`, plus `test_ndimage_cache.py`, whose clock rate now comes from HIP.
- `RocJpegProcessor::request`: after every return, the first `gpu_batch_size_` queued tasks must have their tiles in the cache. That is the argument against a hang.
- The new JPEG tests are skipped on CUDA: by reading, nvJPEG would hang in them, and the pixel limits were not measured there.
- Owed by later rounds, unchanged: packaging with the README, then cuslide2. Not tested: a second GPU, real Aperio or Philips slides, a corrupt tile on the GPU.

## Review 2 2026-12-23 (linux-gfx942, fork f8daea5)

Verdict: `review-passed`. Range 89e46bb..f8daea5. No finding blocks. A child agent checked the findings against the code. Both commits were built from fresh clones (`./run build_local all release`, `CUCIM_ENABLE_HIP=ON`, rc 0). Nothing was pushed to the fork.

### The three CUDA-side findings

None changes a result on a CUDA version that cuCIM supports, and the packaging and cuslide2 rounds come before any upstream PR. So none blocks, but **1 and 2 are code changes and go first in the next porter round**; a squash or a note does not fix them.

1. `gds/src/cufile_stub.cpp:16-19`: fix in the next round. `name` is expanded before `CUFILE_SYMBOL` applies `#`, so CUDA looks up `cuFileDriverClose_v2`. It is the only one of the 13 names that `cufile.h` (cu13) redefines, and that package's library exports both. Give the CUDA branch its own `IMPORT_FUNCTION` with `#name`; that restores upstream's string exactly.
2. `cpp/include/cucim/dynlib/helper.h:23,27,46-49`: fix in the next round. It is an installed header. Take `const std::vector<const char*>&` again, treat mode -1 as `RTLD_LAZY` (now -1 goes straight to `dlopen`), and guard `unload_library` against null. The one in-tree list call compiles with the vector signature, as it did upstream.
3. `cpp/src/filesystem/cufile_driver.cpp:318-325`: closed by cb7f544. The message is back on CUDA. The 128 MiB default stays: the old value of 0 made staged reads copy nothing.

The extra `convert<B>()` call in `cast()` on CUDA needs no change: same meaning, no floating-point opcode count differs.

### For the next porter round, not blocking

- `python/cucim/tests/unit/clara/test_rocjpeg_decoding.py`: no test asserts that the hardware decoder ran. If rocJPEG reports no decoder, the plugin uses libjpeg-turbo with a warning, and the pixel tests compare the CPU decoder with itself. Assert that the warning is absent. On this host the hardware did run: the memory test fails on 89e46bb, and GPU and CPU pixels differ by up to 3.
- `test_gpu_memory_follows_batch_size` measures the whole device, so it needs the GPU alone. Run `tests` serially.

### Found in upstream code, not touched by the port

- **A file with one bad tile size hangs `read_region(device="cuda")`.** JPEG TIFF, last `TileByteCounts` entry set to 2^31-1, `[(0,0),(W-64,H-64)]`, 64x64 patches, `batch_size=1, num_workers=1`: rc 124 after 40 s on both commits; `device="cpu"` raises "exceeds file size". `ThreadBatchDataLoader::request` (`thread_batch_data_loader.cpp`) throws out of `load_func_` before the batch processor is asked to decode, and the destructor then waits for tasks whose tiles nobody decodes, because it calls `shutdown()` after `wait_batch()`. By reading, nvJPEG has the same problem. Registered as `cuda-read-hangs-on-bad-tile-size`.
- **Patches that cross the image border keep one unfilled row per empty tile with `device="cuda"`.** `ifd.cpp:1269-1270` passes the height `ey - sy`; the other `cudaMemset2D` calls add 1. The row holds old GPU memory instead of the background value; the CPU path is right. The line is the same in 529796fc. Registered as `cuda-border-patch-unfilled-row`.

### Results

| check | 89e46bb | f8daea5 |
|---|---|---|
| new int64 tests | 16 failed, 48 passed | 64 passed |
| new JPEG tests | 8 failed (7 hangs, memory), 11 passed | 19 passed |
| peak GPU memory for one 256x256 patch, two runs, tiles of 256 | 180, 182 MiB | 180, 138 MiB |
| tiles of 512 | 228, 230 MiB | 136, 142 MiB |
| tiles of 2048 | 1668, 1668 MiB | 184, 176 MiB |
| tiles of 4096 | 6276, 6280 MiB | 324, 328 MiB |

| check at f8daea5 | result |
|---|---|
| skimage, core, tests/unit/core, `GPU_PINNED_MIN_XFER_SIZE=100000` | 17505 passed, 0 failed, 245 skipped |
| same, defaults | 17494 passed, 9 failed, 247 skipped (the two extra skips are the 4 GB tests; both passed in the row above) |
| reader tests, serial, GPU otherwise idle | 182 passed, 19 skipped, rc 0 |
| `cucim_tests` | rc 1: 16 of 17 cases, 1150 of 1151 assertions; private `philips_tiff_000.tif` |
| `cuslide_tests` | rc 1: 2 of 3 cases, 1252 of 1253 assertions; same file |
| random reads, 12 runs of 50 or 55 s | 4587 reads, 124743 patches: no hang, no wrong pixel inside the image |
| `jargon.py --port cucim`, titles, trailers, ASCII | clean |

The random reads used patches of 1 to 1100 pixels, batches of 1 to 8, 1 to 8 workers, prefetch 0 to 5, tiles of 64, 256, 512 and 2048 in YCbCr, RGB and shared-table files, dropped iterators, and patches across the border. One file has 4096 tiles, so its whole-image read needs more than one GPU batch of 1024. They were compared with the whole-image GPU read, which is at most 3 from the CPU read.

`RocJpegProcessor::request`: the claim holds by reading. After each return, each of the first `gpu_batch_size_` tasks that needs a tile has it, and at most that many tasks are waited for before the next call. It relies on the thread pool starting tasks in order, which Taskflow 3.2.0 does; check that if Taskflow is upgraded.

### The 9 failures with default settings

All nine are attributed to `hip-d2h-pageable-copy-holes`. They pass alone, 3 of 3 times, and none fails with the setting.

- `test_mean_intensity[4-*-float32-2-*]` (4): cuCIM's value, -59641.88, is right; the scikit-image side was wrong. It is computed from host copies.
- `test_area_convex_and_solidity[blob_kwargs1-*-3]` (3): here cuCIM's value was wrong, 310257 against 306758. `convex_hull.py:273` copies the hull points to the host. Setting 32 to 768 bytes of that copy to zero gives exactly 310257 in most positions tried.
- `test_distance_transform_edt_additional_shapes` (2): `[2-shape33]` has 192 wrong values and `[98-shape24]` 2611; the wrong values shown are about 1e-43, not distances.

Several tests in one process fail with the same wrong value because a hole can stay in place. With a plugin that copies each array three times, two default runs logged 77 disagreements, 35 of them at the same bytes (81680 to 81928), and two runs with the setting logged none. Each run covered about 3270 tests and was cut by its time limit near the end. An earlier attempt with 60 workers beside the full suites was discarded: it exhausted the GPU (`hipErrorLaunchOutOfResources`).

This also means a user can get a wrong `area_convex` or `solidity` from cuCIM on an affected driver, not only a wrong test reference.

### Squash list

Porter round 3's list stands. Nothing to add.

### Owed

- gfx1100: the new JPEG tests (serial), the int64 tests and `test_ndimage_cache.py`.
- nvcc compile of the CUDA path after the next round's fixes.
- Not tested: a second GPU, real Aperio or Philips slides, a corrupt JPEG stream on the GPU.

### Commands

    CONDA_PREFIX=<openslide prefix> CUCIM_ENABLE_HIP=ON ./run build_local all release
    cd python/cucim
    GPU_PINNED_MIN_XFER_SIZE=100000 PYTHONPATH=src python -m pytest -q -n <w> --dist=worksteal <shard paths>   # and once without the variable
    PYTHONPATH=src python -m pytest -q tests --ignore=tests/unit/core      # serial

The suites ran from `git archive` copies. The environment is a `cp -al` copy of the porter's; paths in scripts and symlinks were rewritten in the copy, and a search found nothing left that points at the old job.

## CUDA 12.8 compile check at f8daea5 (2026-12-23, linux-gfx950, no NVIDIA GPU)

Fork `moat-port` f8daea5 (round 3) against upstream 529796fc, with 89e46bb built again beside them, so round 3's own effect is measured. nvcc and NVRTC 12.8.93, GCC 13.3, CMake 4.4.5, Python 3.12.3, CuPy 14.3.0 (`cupy-cuda12x`). Run time: **`cuda-not-validated`** (no NVIDIA GPU; no kernel ran). Notes only: no state, lock or fork change.

**Result: no compile or link regression. In the installed product, round 3 changes one thing on CUDA: the `cuFileDriverGetProperties() failed!` message is back. Of the three findings at 89e46bb, two stand and one is half fixed.**

### The three findings of the check at 89e46bb

"Review 2", written on another host at the same time, reaches the same status and asks for fixes to 1 and 3 in the next porter round (its numbers for them are 1 and 2). After that round this compile check is owed again.

| finding | at f8daea5 |
|---|---|
| 1. `cufile_stub.cpp` looks up `cuFileDriverClose_v2` instead of `cuFileDriverClose` | **Stands.** The file is unchanged and the string in the object is still `_v2`. No effect with the libcufile versions of CUDA 12 that were checked. Suggested fix, unchanged: use `#name` directly in the CUDA branch of `IMPORT_FUNCTION`. |
| 2. `cufile_driver.cpp` when `cuFileDriverGetProperties` fails | **Message fixed by cb7f544.** Still different from upstream: the cache sizes become 128 MiB, where upstream leaves them at 0. Deliberate; failure path only. |
| 3. `dynlib/helper.h` is an installed header with a changed interface | **Stands.** No public header changed in round 3. With nvcc, a caller that passes a `std::vector` to `load_library` compiles against upstream and fails against the port. No caller in the tree does this. Also still different: `unload_library(nullptr)` is not guarded, and a mode of -1 goes to `dlopen` instead of meaning `RTLD_LAZY` (from "Review 2"). The new header itself compiles, links and works with nvcc (C++20). |

The cosmetic CMake warning about the unused `CUCIM_ENABLE_HIP` in cuslide2 is also still there.

### What round 3 changes on CUDA

| commit | on CUDA |
|---|---|
| cb7f544, cuFile message | Message restored. The only object that differs between 89e46bb and f8daea5. |
| 6def45a, int64 clamp | None. The new code is inside `#ifdef __HIP__`; the text left for a CUDA compiler is the same. |
| 6aba626 staging buffer, 48de5e0 hang fix | None. The rocJPEG files are not in the CUDA build. The same hang in `nvjpeg_processor.cpp`, if real, is still there. |
| 0c25018, JPEG tests | Skipped on CUDA. |
| 2d534ab, f8daea5 | Tests only, HIP branches. |

The new int64 tests in `test_ndimage_filters.py` (64) do run on CUDA. They were not run on an NVIDIA GPU.

### C++ build

`./run build_local <component> release` for libcucim, cuslide, cuslide2, cumed and cucim: the components of `all`, with the three plugins side by side. All three commits were built at the same absolute path. All components and the wheel build at each.

| compared | upstream / f8daea5 | 89e46bb / f8daea5 |
|---|---|---|
| compile commands, 1294 | `-DCUCIM_ENABLE_HIP=0` added to 33 | same |
| compiler warnings | same | same |
| link lines, 299 | same | same |
| objects, 863 | 859 identical | 862 identical |
| NEEDED, RUNPATH, SONAME, exported and undefined dynamic symbols | same | same |
| installed files (2652 in `install`, 36 for the plugins, 1 for the binding) | same lists; 5 differ | same lists; `libcucim.so` differs |
| wheel `cucim_cu12-27.2.0`, 364 files | same list and metadata | same list and metadata |

- The 4 objects are the ones found at 89e46bb: `cucim_plugin.cpp` (inlined `helper.h` error path), `cufile_stub.cpp` (one string), `ifd.cpp` (line numbers), `cufile_driver.cpp`.
- `cufile_driver.cpp` is closer to upstream than before: only the two stores of the default size in the constructor, and line numbers.
- The 5 installed files: `helper.h`, `cucim-config.cmake`, `cucim-targets.cmake`, `libcucim.so`, `cucim.kit.cuslide`.
- `cucim_tests` without a GPU or sample files gives 13 passed and 4 failed cases at all three commits. The Python binding loads at all three.

### Device code

No CMake target compiles a `.cu` file; CuPy compiles them at run time. As in the first check, they were compiled with NVRTC for sm_80 and sm_90 behind a no-op stand-in for the CUDA runtime. Test results under it mean nothing and are not reported.

| upstream / f8daea5 | sm_80 | sm_90 |
|---|---|---|
| kernels recorded | 7538 / 7525 | 7544 / 7433 |
| paired | 7305 | 7250 |
| paired, device code really differs | 59 | 59 |

| source | pairs, sm_80 / sm_90 | device code |
|---|---|---|
| `pba_kernels_2d.h`, `pba_kernels_3d.h` | 4 and 2 / 4 and 2 | same |
| `_hessian_det_appx.cu`, `blob.cu` | 4 and 4 / 4 and 4 | same |
| `histogram_median.cu` | 96 / 96 | same |
| `histogram_rank.cu` | 26 / 12 | same |
| spline prefilter | 698 / 698 | same |
| regionprops intensity | 49 / 49 | same |
| separable filtering | 558 / 546 | some differ (`cast()`) |
| all kernels with `cast()`, separable included | 2478 / 2440 | 59 / 59 differ |

- **The extra `convert<B>()` call in `cast()` is the only cause of the 118 differences.** With `(B)a` put back in the port's `cast()` and nothing else changed, all 118 give upstream's code. The meaning is the same. The opcodes that differ are loads, stores, moves, integer address arithmetic and branches; no floating-point arithmetic. Results should not change; speed was not measured. Writing `(B)a` in `cast()` for CUDA would remove the difference.
- **89e46bb and f8daea5 give the same device code.** 13 (sm_80) and 7 (sm_90) recorded pairs differed, and all 20 are equal when each kernel is compiled in its own process.
- **Correction to the first check.** Its 71 and 79 differing kernels include noise. CuPy 14.3 passes `--pch` to NVRTC 12.8, and the code of a kernel can then depend on what the process compiled before. Here 70 and 64 were recorded, 59 and 59 are real. Compare NVRTC output from one fresh process per kernel, without `--pch`.
- Kernels seen at one commit only: the 139 (sm_80) and 115 (sm_90) port kernels among them that contain `cast()` give the same code with upstream's `cast()` text. The others contain no port text that a CUDA compiler sees, except the regionprops type spelling (`long long` for `int64_t`), which made no difference in the 98 pairs.
- One kernel failed to compile, at 89e46bb and f8daea5 on sm_90: `X values[0]` in `test_rank.py`. The size comes from a sum that the stand-in never computes, and it varies between runs of one commit. Upstream's kernel fails the same way with size 0, and the rank code is the same text at all commits. Not a port defect.
- Six compiles (one at 89e46bb, five at f8daea5) were cut off by a test's time limit; all six compile on their own. A few log records were unreadable and are left out.

### Not covered

- Anything at run time: GPU decoding, cuFile I/O, the nvJPEG hang, speed.
- cuslide2 with a real nvImageCodec. It loads the library with dlopen and builds against the headers in the tree; the library was not installed, and the directly linked variant (`WITH_DYNAMIC_NVIMGCODEC=OFF`) was not built.
- `CUCIM_STATIC_GDS=ON`, debug builds, CUDA 13, GCC 14.
- The anisotropic distance transform stops in CuPy's Thrust sort without a GPU; its raw kernels are in the PBA files above.

### Commands

As in the check at 89e46bb, once per commit:

    export CUDACXX=/usr/local/cuda-12.8/bin/nvcc CUDA_HOME=/usr/local/cuda-12.8 CONDA_PREFIX=<openslide prefix> MAX_JOBS=64
    for c in libcucim cuslide cuslide2 cumed cucim; do ./run build_local $c release; done
    python -m pip wheel python/cucim --no-deps --no-build-isolation -w <dir>

## Porter round 4 (2026-12-23, linux-gfx942, fork 70e6681)

Answers findings 1 and 2 of "Review 2" (items 1 and 3 of the CUDA compile checks). Two commits on f8daea5, no history rewritten. The state is `delta-ported`; the work lock is released.

| finding | commit | change |
|---|---|---|
| 1. `cuFileDriverClose_v2` looked up on CUDA | 0b9302b | `IMPORT_FUNCTION` is defined once per platform and uses `#name` itself; `CUFILE_SYMBOL` is gone |
| 2. `helper.h` interface | 70e6681 | `load_library` takes `const std::vector<const char*>&` again; mode -1 means `RTLD_LAZY` and is the default; `unload_library(nullptr)` does nothing. New `cpp/tests/test_dynlib.cpp` in `cucim_tests` |

The file replaced by 16db17a was not opened. The interface was restored from what "Review 2" and the two compile checks say about it, so any other difference from it is not known here; the consumer below settles that when it is compiled against both headers.

### Checks without a CUDA toolkit

- **Symbol names.** The CUDA branch of `cufile_stub.cpp` was preprocessed against the HIP headers with `-DcuFileDriverClose=cuFileDriverClose_v2`, as `cufile.h` defines it. The 13 names looked up are the same as in 529796f. The same command on f8daea5 gives `cuFileDriverClose_v2`.
- **Outside consumer.** It compiles with `-Wall -Wextra -Werror` and runs with g++ and ROCm's clang++, C++17 and C++20. Against the header of f8daea5 it does not compile (three errors, all for the vector overload).
- A list with one name in braces, `load_library({"a.so"})`, picks the `const char*` overload; the meaning is the same. clang warns about the braces (`-Wbraced-scalar-init`), g++ does not. The call in `cufile_stub.cpp` has that form, as upstream wrote it.

### Results (MI300X, ROCm 10.2.0 wheels, CuPy 14.2.0 ROCm wheel, Python 3.12.3)

| check | result |
|---|---|
| `./run build_local all release`, `CUCIM_ENABLE_HIP=ON` | rc 0 |
| cuslide plugin for all 25 ROCm 10.2 Linux targets | rc 0; 25 distinct targets in `llvm-objdump --offloading`; 3.0 MB. The runs below used this plugin |
| `cucim_tests "[test_dynlib.cpp]"` | 3 cases, 24 assertions, all pass |
| `cucim_tests` | rc 1: 19 of 20 cases, 1174 of 1175 assertions; private `philips_tiff_000.tif` |
| `cuslide_tests` | rc 1: 2 of 3 cases, 1252 of 1253 assertions; same file |
| reader tests, serial, GPU otherwise idle | 182 passed, 19 skipped, rc 0 |
| skimage, core, tests/unit/core, `GPU_PINNED_MIN_XFER_SIZE=100000` | 17505 passed, 0 failed, 245 skipped |
| `jargon.py --port cucim` | clean |

The skimage and core shards ran from a `git archive` copy of f8daea5 while the C++ was building; no file under `python/` differs between f8daea5 and 70e6681, and those tests do not load the C++ library built here. They were not run with default settings.

### Commands

    CONDA_PREFIX=<openslide prefix> CUCIM_ENABLE_HIP=ON ./run build_local all release
    cmake -DCMAKE_HIP_ARCHITECTURES="<25 targets>" cpp/plugins/cucim.kit.cuslide/build-release
    ./run build_local cuslide release && ./run build_local cucim release
    build-release/bin/cucim_tests "[test_dynlib.cpp]"
    cd python/cucim
    GPU_PINNED_MIN_XFER_SIZE=100000 PYTHONPATH=src python -m pytest -q -n <w> --dist=worksteal <shard paths>
    PYTHONPATH=src python -m pytest -q tests --ignore=tests/unit/core      # serial

    # names looked up by the CUDA branch, without a CUDA toolkit
    g++ -std=c++20 -E -P -D__HIP_PLATFORM_AMD__ -DCUCIM_ENABLE_HIP=0 -DCUCIM_SUPPORT_GDS=1 -DCUCIM_STATIC_GDS=0 -DcuFileDriverClose=cuFileDriverClose_v2 -Icpp/hip/include -Icpp/include -Igds/include -I$ROCM_PATH/include gds/src/cufile_stub.cpp | grep -oE 'get_library_symbol<\w+>\(handle_, "\w+"'

The consumer:

    cat > consumer.cpp <<'EOT'
    #include <cucim/dynlib/helper.h>
    #include <cstdio>
    #include <vector>
    namespace d = cucim::dynlib;
    int main() {
        std::vector<const char*> v{"nope.so", "libm.so.6"};
        const std::vector<const char*> cv = v;
        d::LibraryHandle (*one)(const char*, int) = d::load_library;
        d::LibraryHandle (*many)(const std::vector<const char*>&, int) = d::load_library;
        d::LibraryHandle h[] = {d::load_library("libm.so.6"), d::load_library("libm.so.6", -1), d::load_library(v), d::load_library(cv, -1),
                                d::load_library({"nope.so", "libm.so.6"}, RTLD_NOW), one("libm.so.6", -1), many(v, RTLD_LAZY)};
        int bad = 0;
        for (auto x : h) { auto f = x ? d::get_library_symbol<double (*)(double)>(x, "sqrt") : nullptr; bad += !(f && f(9.0) == 3.0); d::unload_library(x); }
        d::unload_library(nullptr);
        printf("bad %d\n", bad); return bad;
    }
    EOT
    g++ -std=c++20 -Wall -Wextra -Werror -Icpp/include consumer.cpp -ldl -o consumer && ./consumer      # "bad 0"

The environment is a `cp -al` copy of the review job's, with paths rewritten in the copy; a search found nothing left that points at that job. Search with `/usr/bin/grep -r`: the shell's own `grep` function honors the venv's `.gitignore` and reported nothing while 86 files still named the old job.

### What the review must check

- **CUDA compile with nvcc on the mi355 host at 70e6681: owed.** It must show two things. First, the CUDA build looks up `cuFileDriverClose`: the string in `cufile_stub.cpp.o` matches upstream's (the object also has the symbol `cuFileDriverClose_v2`, because `cufile.h` renames the function the stub defines; that is so upstream too). Second, `consumer.cpp` above compiles and runs with nvcc against upstream's `helper.h` and against ours, and `cucim_tests` builds with `test_dynlib.cpp`.
- The delta f8daea5..70e6681 is four files: `cufile_stub.cpp`, `helper.h`, `cpp/tests/CMakeLists.txt`, `test_dynlib.cpp`.
- Still open from "Review 2", not part of this round: `test_rocjpeg_decoding.py` does not assert that the hardware decoder ran.
- Not touched, waiting for Jeff: `cuda-read-hangs-on-bad-tile-size` and `cuda-border-patch-unfilled-row` in `deferred.json`.
- Owed as before: the gfx1100 run of the new JPEG tests (serial), the int64 tests and `test_ndimage_cache.py`; then packaging with the README, then cuslide2.
- Squash list, in addition to round 3's: 0b9302b folds into 3ff8cfb, 70e6681 into 16db17a.

### Questions for Jeff

1. **A TIFF with one bad tile size hangs `read_region(device="cuda")` (upstream code). Fix it in the next porter round?** The CPU path raises an error; the GPU path never returns. Recommendation: yes, in its own commit without the `[ROCm]` prefix, since the loader is shared code and a damaged file should not hang a user's process. Check the CUDA build with nvcc.
2. **A patch across the image border keeps one unfilled row per empty tile on the GPU (upstream code, `ifd.cpp:1270`, missing `+ 1`). Fix it in the next porter round?** The row holds old GPU memory instead of the background value. Recommendation: yes, in its own commit with a test that compares with the CPU path. It is one line, and the wrong pixels are silent.

## Review 3 2026-12-23 (linux-gfx942, fork 70e6681)

Verdict: `review-passed`. Range f8daea5..70e6681, two commits, four files. No finding blocks. A child agent checked the findings and read the diff on its own; it found no other defect. Nothing was pushed to the fork.

### The two findings of "Review 2"

1. **cuFile names: fixed by 0b9302b.** With `cufile.h`'s macro emulated, the CUDA branch looks up the same 14 names (13 distinct, `cuFileDriverOpen` twice) as 529796fc; f8daea5 gives `cuFileDriverClose_v2`. The HIP branch expands to the same expressions as at f8daea5.
2. **`helper.h`: fixed by 70e6681.** As the reviewer, upstream's header was read for its declarations only (the search pattern also printed its three one-line `return` statements). **No overload or default is missing or different**: `LibraryHandle`, `load_library(const char*, int = -1)`, `load_library(const std::vector<const char*>&, int = -1)`, `get_library_symbol<T>`, `get_last_load_library_error()`, `unload_library`. Only parameter names differ.

Still a fresh implementation: the round's changes to the header are the `std::vector` parameter, the -1 mode and the null check, all described in "Review 2" and written on top of 16db17a's own text; the file has no NVIDIA notice. It was not compared with the replaced file for similarity, as the ruling asks. The porter's statement that they did not open that file fits their job log, which contains no text of it.

### Not blocking

- `cpp/include/cucim/dynlib/helper.h:7-10`: upstream's header also includes `cucim/macros/defines.h`; ours has not since 16db17a. An outside file that includes only `helper.h` and uses, for example, `CUCIM_LOG_ERROR` or `CUCIM_PLATFORM_LINUX` compiles against upstream and not against ours (confirmed with g++). Nothing in the tree relies on it. Add `#include "cucim/macros/defines.h"` in the next porter round.
- `get_last_load_library_error()` returns an empty string when there was no error; upstream builds a `std::string` from null. Known since the first CUDA check, and better than upstream; keep it.

### Results (MI300X, ROCm 10.2.0 wheels, CuPy 14.2.0 ROCm wheel, Python 3.12.3)

| check | result |
|---|---|
| `./run build_local all release`, `CUCIM_ENABLE_HIP=ON`, fresh clone, gfx942 only | rc 0; no warning in the changed files |
| the consumer of "Porter round 4", g++ and ROCm clang++, C++17 and C++20, `-Wall -Wextra -Werror` | upstream's header and ours: builds, "bad 0" in all 8. f8daea5: does not build |
| a second consumer: exact type of each function, default modes, error text, empty list, null handle | same: upstream and ours pass in all 8, f8daea5 does not build |
| `cucim_tests` | rc 1: 19 of 20 cases, 1174 of 1175 assertions; private `philips_tiff_000.tif` |
| `cuslide_tests` | rc 1: 2 of 3 cases, 1252 of 1253 assertions; same file |
| reader tests, serial, GPU otherwise idle | 182 passed, 19 skipped, rc 0 |
| skimage, core, tests/unit/core, `GPU_PINNED_MIN_XFER_SIZE=100000` | 17505 passed, 0 failed, 245 skipped |
| `jargon.py --port cucim`, titles, trailers, ASCII | clean |

The three `test_dynlib.cpp` cases pass in `cucim_tests`. Not repeated: the build for all 25 targets, and the skimage run with default settings.

### Squash list (commit messages only), added to the lists of rounds 3 and 4

- 0b9302b: the first Test Plan command needs `-D__HIP_PLATFORM_AMD__`. Without it g++ prints the names but ends with an error (rc 1).

### Owed

- **CUDA compile check with nvcc at 70e6681**, running on the mi355 host in parallel; its result was not seen here. What it must show is in "Porter round 4".
- gfx1100: the new JPEG tests (serial), the int64 tests and `test_ndimage_cache.py`.
- From "Review 2": `test_rocjpeg_decoding.py` does not assert that the hardware decoder ran.

### Commands

    CONDA_PREFIX=<openslide prefix> CUCIM_ENABLE_HIP=ON ./run build_local all release
    build-release/bin/cucim_tests; <cuslide build>/cuslide_tests      # CUCIM_TESTDATA_FOLDER=<src>/test_data
    cd python/cucim
    GPU_PINNED_MIN_XFER_SIZE=100000 PYTHONPATH=src python -m pytest -q -n <w> --dist=worksteal <shard paths>
    PYTHONPATH=src python -m pytest -q tests --ignore=tests/unit/core      # serial
    g++ -std=c++20 -Wall -Wextra -Werror -I<529796fc or HEAD>/cpp/include consumer.cpp -ldl -o consumer && ./consumer

The environment is a `cp -al` copy of the porter job's, with paths rewritten in the copy; a search found nothing left that points at that job.

### Questions for Jeff

The two of "Porter round 4" stand, with the same recommendations: fix `cuda-read-hangs-on-bad-tile-size` (yes) and fix `cuda-border-patch-unfilled-row` (yes), each in its own commit in the next porter round. This review adds none.

## CUDA 12.8 compile check at 70e6681 (2026-12-23, linux-gfx950, no NVIDIA GPU)

Fork `moat-port` 70e6681 (round 4) against upstream 529796fc, with f8daea5 built again beside them, so round 4's own effect is measured. nvcc and NVRTC 12.8.93, GCC 13.3, CMake 4.4.5, Python 3.12.3, CuPy 14.3.0 (`cupy-cuda12x`). Run time: **`cuda-not-validated`** (no NVIDIA GPU; no kernel ran). Notes only: no state, lock or fork change.

**Result: no compile or link regression. Both round-4 fixes work on CUDA: `cufile_stub.cpp.o` is byte-identical to upstream's again, and the outside consumer compiles and runs with nvcc against both headers. One small difference in `helper.h` is left (below).**

"Review 3" passed the same head on another host while this ran, and lists this check as owed; this section answers it.

### The findings of the check at f8daea5

| finding | at 70e6681 |
|---|---|
| 1. `cuFileDriverClose_v2` looked up instead of `cuFileDriverClose` | **Fixed.** See "cuFile names". |
| 2. `cufile_driver.cpp` when `cuFileDriverGetProperties` fails | Unchanged, deliberate: the message is printed as upstream; the cache sizes become 128 MiB where upstream leaves 0. Failure path only. |
| 3. `dynlib/helper.h` interface | **Fixed** for the vector overload, mode -1 and `unload_library(nullptr)`. One difference is left; see "helper.h". |
| CMake warning about the unused `CUCIM_ENABLE_HIP` in cuslide2 | Still there, cosmetic. |

### cuFile names

Three independent looks give the same names, in the same order, at upstream and 70e6681 (14 lookups, 13 names; `cuFileDriverOpen` is looked up twice):

- **Object:** `cufile_stub.cpp.o` is byte-identical. It holds both `cuFileDriverClose` (the lookup) and `cuFileDriverClose_v2` (the function the stub defines, renamed by `cufile.h`). At f8daea5 only the `_v2` string is there.
- **Preprocessor:** the CUDA branch expanded against the 12.8 `cufile.h`.
- **Run on the host:** each tree's stub object, linked into a small program, loads the toolkit's libcufile 1.13.1, and `LD_DEBUG=symbols` lists the `dlsym` calls. Upstream and 70e6681 ask for `cuFileDriverClose`, f8daea5 for `cuFileDriverClose_v2`.

### helper.h

| test, with nvcc | upstream | f8daea5 | 70e6681 |
|---|---|---|---|
| `consumer.cpp` of round 4, as `.cpp` and as `.cu`, C++17 and C++20, `-Wall -Wextra -Werror` for the host compiler | `bad 0` | does not compile (vector overload) | `bad 0` |
| the same as `.cu`, C++11 and C++14 | `bad 0` | not run | `bad 0` |
| the same against the installed `include/` | `bad 0` | not run | `bad 0` |
| `cucim_tests "[test_dynlib.cpp]"` | no such test | no such test | 3 cases, 24 assertions pass |

- **Left over, not blocking:** upstream's header includes `../macros/defines.h`; ours does not. Outside code that includes only `helper.h` and uses a macro from there (tested: `CUCIM_PLATFORM_LINUX`) compiles against upstream and not against 70e6681. Nothing in the tree depends on it. Adding `#include "cucim/macros/defines.h"` would close it. "Review 3" found the same and asks for it in the next porter round.
- `get_last_load_library_error()` with no pending error returns an empty string; upstream builds a `std::string` from a null pointer. An improvement, no valid caller is affected.

### C++ build

`./run build_local <component> release` for libcucim, cuslide, cuslide2, cumed and cucim, all three commits at the same absolute path. All components and the wheel build at each.

| compared | upstream / 70e6681 | f8daea5 / 70e6681 |
|---|---|---|
| compile commands, 1294 | `-DCUCIM_ENABLE_HIP=0` added to 33; new `test_dynlib.cpp` | new `test_dynlib.cpp` |
| compiler warnings | same | same |
| link lines, 299 | same, except `test_dynlib.cpp.o` in `cucim_tests` | same exception |
| objects, 863 | 860 identical, 1 new | 862 identical, 1 new |
| NEEDED, RUNPATH, SONAME, exported and undefined dynamic symbols | same | same |
| installed files (2652 in `install`, 36 for the plugins, 1 for the binding) | same lists; 5 differ | same lists; `helper.h` and `libcucim.so` differ |
| wheel `cucim_cu12-27.2.0`, 364 files | same list and metadata | same list and metadata |

- The 3 objects that differ from upstream (4 at f8daea5): `cucim_plugin.cpp` (only `Plugin::try_load`, the inlined error path of `helper.h`), `cufile_driver.cpp` (the default size in the constructor, and line numbers), `ifd.cpp` (line numbers).
- The 5 installed files are those found at f8daea5: `helper.h`, `cucim-config.cmake`, `cucim-targets.cmake`, `libcucim.so`, `cucim.kit.cuslide`.
- `cucim_tests` without a GPU or sample files: 13 passed and 4 failed cases at upstream and f8daea5, 16 and 4 at 70e6681. The same 4 assertions fail at upstream and 70e6681. The Python binding loads at all three.

### Device code

No CMake target compiles a `.cu` file; CuPy compiles them at run time. **Nothing under `python/` differs between f8daea5 and 70e6681**, so round 4 cannot change device code. The kernels of upstream and 70e6681 were compiled again with NVRTC, behind the same no-op stand-in for the CUDA runtime; test results under it mean nothing. **Every recorded kernel compiled, at both commits and both targets.**

| upstream / 70e6681 | sm_80 | sm_90 |
|---|---|---|
| kernels recorded | 7722 / 7780 | 7533 / 7599 |
| failed to compile | 0 / 0 | 0 / 0 |
| paired | 7551 | 7300 |
| paired, device code really differs (one fresh NVRTC process per kernel) | 59 | 61 |

| source | pairs, sm_80 / sm_90 | device code |
|---|---|---|
| `pba_kernels_2d.h`, `pba_kernels_3d.h` | 4 and 2 / 4 and 2 | same |
| `_hessian_det_appx.cu`, `blob.cu` | 4 and 4 / 4 and 4 | same |
| `histogram_median.cu` | 96 / 96 | same |
| `histogram_rank.cu` | 20 / 18 | same |
| spline prefilter | 698 / 698 | same |
| regionprops intensity | 47 / 47 | same |
| separable filtering | 564 / 559 | some differ (`cast()`) |
| all kernels with `cast()`, separable included | 2661 / 2456 | 59 / 61 differ |

- As at f8daea5, the extra `convert<B>()` call in `cast()` is the only cause of the real differences: with `(B)a` put back, all of them give upstream's code. The opcodes that differ are loads, stores, moves, integer arithmetic and branches. `HFMA2.MMA` also appears, only in the form `-RZ, RZ, constant`, which loads a constant. Results should not change; speed was not measured.
- The counts differ a little from the check at f8daea5 because tests stop early without a GPU and not at the same place each time. Kernels seen at one commit only: 117 (sm_80) and 230 (sm_90) of the 70e6681 ones contain `cast()`; with upstream's `cast()` text all but 2 give the same code (the `cast()` effect again). The others contain no port text that a CUDA compiler sees, except the regionprops type spelling (`long long` for `int64_t`), which made no difference in the 94 pairs.
- The sm_80 numbers join the main run and a rerun of the test files that had unpaired kernels. The rerun was cut at 100 s, at 96% or later. The main run of 70e6681 at sm_80 was stopped at 99% (16644 of about 16840 results; no new kernel in its last minutes). The other three main runs finished.

### Not covered

- Anything at run time: GPU decoding, cuFile I/O, the nvJPEG hang, speed.
- cuslide2 with a real nvImageCodec. It loads the library with dlopen and builds against the headers in the tree; the library was not installed, and the directly linked variant (`WITH_DYNAMIC_NVIMGCODEC=OFF`) was not built.
- `CUCIM_STATIC_GDS=ON`, debug builds, CUDA 13, GCC 14.
- The anisotropic distance transform stops in CuPy's Thrust sort without a GPU; its raw kernels are in the PBA files above.

### Commands

As in the check at f8daea5, once per commit, then:

    nvcc -std=c++20 -Xcompiler -Wall,-Wextra,-Werror -Icpp/include consumer.cu -ldl -o consumer && ./consumer      # "bad 0"
    build-release/bin/cucim_tests "[test_dynlib.cpp]"
    # stubload.cpp: #include "cufile_stub.h", then int main() { CuFileStub s; s.load(); }
    nvcc -std=c++20 -DCUCIM_ENABLE_HIP=0 -DCUCIM_SUPPORT_GDS=1 -DCUCIM_STATIC_GDS=0 -Igds/include -Icpp/include stubload.cpp <cufile_stub.cpp.o> <platform.cpp.o> -ldl -o stubload
    LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64 LD_DEBUG=symbols ./stubload 2>&1 | grep -E 'symbol=cuFile.*libcufile'

## Install as a dependency

For a project that imports `cucim` (MONAI). Linux x86_64, Python 3.12 or later, ROCm 10.2 pip packages, no system ROCm. No wheel is published yet, so build it from the fork (`CONTRIBUTING.md`, "Building for AMD GPUs (ROCm)"), or use the one a porter or validator job on the same host built. First uninstall every other `cucim*`, `amd-hipcim` and `cupy*` package. Then, with the device package for the host's GPU:

    pip install "https://github.com/ROCm/cupy/releases/download/v14.2.0-amd0/cupy_rocm_10_2-14.2.0%2Brocm10.2.amd0-cp312-cp312-manylinux_2_28_x86_64.whl" "rocm[device-gfx942]==10.2.*" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
    pip install <dir>/cucim_rocm_10_2-*.whl --extra-index-url https://stable.repo.amd.com/rocm/whl-next/

No `LD_PRELOAD`, `ROCM_PATH` or `LIBVA_*` variable is needed.

## Porter round 5 (2026-12-23, linux-gfx942, fork 82c57a2)

Packaging, and the one-line fix both reviews asked for. Four commits on 70e6681, no history rewritten. cuslide2 was not started and the two upstream loader issues were not touched. The state is `delta-ported`; the work lock is released.

| commit | change |
|---|---|
| 9f34f08 | `helper.h` includes `cucim/macros/defines.h` again |
| 70fba3a | `CUCIM_HIP_ARCHITECTURES` chooses the GPU targets in `./run build_local` |
| 8213ade | the `cucim-rocm-10-2` wheel, and running on the runtime-only ROCm pip packages |
| 82c57a2 | README (install, GPUs, formats) and CONTRIBUTING (build), where upstream documents each |

### How the package works

- **Name and requirements.** The C++ build writes the ROCm version it used to `clara/rocm_version.txt` (generated, ignored by git). If the file is there, `setup.py` sets the name `cucim-rocm-<major>-<minor>` and replaces the CuPy and nvImageCodec requirements with `cupy-rocm-10-2>=14.2.0` and `rocm[libraries]>=10.2,<10.3`. rapids-build-backend can only append `-cu<major>`, so the name cannot come from it; `RAPIDS_DISABLE_CUDA=true` is its own switch for a build without nvcc. No ROCm version is in the source, apart from the commands in the docs.
- **Version label.** The development line builds plain `27.2.0`. For a release line, append the label to `VERSION` before the build, which is how upstream's `ci/build_wheel.sh` stamps its versions. Tested: `27.02.00+rocm10.2.amd0` gives `cucim_rocm_10_2-27.2.0+rocm10.2.amd0-cp312-abi3-linux_x86_64.whl`, which imports and reads a TIFF.
- **Libraries.** In a HIP build `./run` copies the installed libraries, whose RUNPATH is only `$ORIGIN:$ORIGIN/../../_rocm_sdk_core/lib`. Before, they kept absolute build paths and an empty entry. `import cucim` also loads amdhip64, rocJPEG and hipFile through `rocm_sdk`, with local symbol visibility.
- **VA-API driver.** The ROCm 10.2 runtime wheel has only `librocm_sysdeps_gallium_drv_video.so`, and libva looks for `radeonsi_drv_video.so`, so `rocJpegCreate` fails with `ROCJPEG_STATUS_NOT_INITIALIZED`. Confirmed with a small program outside cuCIM; it works with `LIBVA_DRIVER_NAME=librocm_sysdeps_gallium`. `import cucim` sets that variable if it is unset and the driver has only that name. ROCm fixed this after 10.2: ROCm/TheRock#10115 (merged 2026-11-19) maps to the same name, and #10148 makes the bundled libva ignore the variable. So there is nothing to report, and the code can go when 10.2 is no longer supported.

### Results (MI300X, ROCm 10.2.0 wheels, CuPy 14.2.0 ROCm wheel, Python 3.12.3)

| check | result |
|---|---|
| `./run build_local all release`, HIP, all 25 ROCm 10.2 Linux targets | rc 0; 25 distinct targets in the plugin |
| `cucim_tests` | rc 1: 19 of 20 cases, 1174 of 1175 assertions; private `philips_tiff_000.tif` |
| `cuslide_tests` | rc 1: 2 of 3 cases, 1252 of 1253 assertions; same file |
| reader tests, source tree, serial | 182 passed, 19 skipped, rc 0 |
| skimage, core, tests/unit/core, source tree, `GPU_PINNED_MIN_XFER_SIZE=100000` | 17505 passed, 0 failed, 245 skipped |
| new venv, the README's install commands as written, wheel built at 82c57a2 | installs; smoke test passes (skimage and core against scikit-image and SciPy, JPEG YCbCr and RGB on the GPU, deflate on the CPU, hipFile read to the GPU). Every ROCm library comes from the venv |
| reader tests against the installed wheel, runtime-only venv, serial | 182 passed, 19 skipped, rc 0 |
| skimage exposure, color, registration, util, segmentation and tests/unit/core, installed wheel | 874 passed, 1 failed, 1 skipped. The failure needs PNG files that upstream's wheel does not contain either |
| with PyTorch 2.16.0+rocm10.2 in one process, both import orders, `num_workers=2` | pass |
| CUDA names, with a stand-in `nvcc` that reports 12.8 or 13.4 | `cucim-cu12` and `cucim-cu13`; file list same as 529796fc, METADATA same except for the README text |
| `helper.h` alone with `CUCIM_PLATFORM_LINUX` | upstream and 82c57a2 compile, 70e6681 does not |
| `jargon.py --port cucim`, codespell on the changed docs | clean |

No system ROCm on this host, and no `LD_PRELOAD` in any run. The skimage suite and the installed-wheel suites ran before the commits were made, on the same Python code; the C++ tests, the source-tree readers and the README install were repeated at 82c57a2. The skimage suite was not run with default settings.

### Commands

    export ROCM_PATH="$(rocm-sdk path --root)" CMAKE_PREFIX_PATH="$(rocm-sdk path --root)" MAX_JOBS=40
    export CUCIM_ENABLE_HIP=ON CUCIM_HIP_ARCHITECTURES="$(rocm-sdk targets)"
    CONDA_PREFIX=<openslide prefix> ./run build_local all release
    RAPIDS_DISABLE_CUDA=true python -m pip wheel python/cucim/ -w dist --no-deps --disable-pip-version-check
    # C++ tests: start them in the plugin's build folder
    cd cpp/plugins/cucim.kit.cuslide/build-release/lib && LD_LIBRARY_PATH=<openslide prefix>/lib CUCIM_TESTDATA_FOLDER=<src>/test_data <src>/build-release/bin/cucim_tests
    cd python/cucim
    PYTHONPATH=src python -m pytest -q tests --ignore=tests/unit/core      # serial
    GPU_PINNED_MIN_XFER_SIZE=100000 PYTHONPATH=src python -m pytest -q -n <w> --dist=worksteal <shard paths>
    # installed wheel: copy tests/ and pyproject.toml out of the tree, run pytest there with the venv's python

Traps for the next job:

- **`cucim_tests` must start in `cpp/plugins/cucim.kit.cuslide/build-release/lib`**, not in `python/cucim/src/cucim/clara` as before. The libraries in `clara/` no longer name this machine's ROCm folder, so a C++ program started there fails with `librocjpeg.so.1: cannot open shared object file` (3 failed cases).
- `llvm-objdump --offloading` writes the extracted device code next to its input. Run on `clara/`, those files end up in the next wheel. Use a copy.
- setuptools reuses `python/cucim/build/`. `./run build_local clean` now removes it.
- Unset the worker's `PYTHONPATH` (Python 3.11 packages) before using pip on a 3.12 venv; it hides missing packages.

The environment is a hard-link copy of the review job's, with `bin/` written fresh; a search found nothing in it that points at that job.

### What the review must check

- **CUDA check with a real nvcc on the mi355 host at 82c57a2: owed.** It must show that the CUDA build still compiles, that the wheels are still called `cucim-cu12` and `cucim-cu13` with upstream's requirements, that they contain no `rocm_version.txt`, and that `helper.h` with a macro from `defines.h` compiles. What changed on that path: `helper.h`, `setup.py` (returns early), `cucim/__init__.py` (returns early), `run`.
- `LIBVA_DRIVER_NAME` is set for the whole process. Another library in it that uses the system's libva would look for the same name and lose hardware video decoding; child processes inherit it. Setting it only around `rocJpegCreate` would change the environment while other threads may read it. A user who has already set the variable, for example to `radeonsi`, keeps that value, and GPU decoding then fails on the 10.2 runtime wheels.
- The wheel built here is tagged `linux_x86_64` and needs glibc 2.38. A release wheel must be built in a manylinux_2_28 container and go through auditwheel with the ROCm libraries excluded. This host has no container runtime, so that is **not tested**.
- `file(STRINGS ${hip_DIR}/../../../.info/version ...)` stops the configure step if the ROCm installation has no such file. The pip SDK has it.
- `examples/cpp/CMakeLists.txt.examples.release.in` still names the CUDA language. The generated file is not installed or packaged, so it was left.
- Python 3.13 and 3.14 were not tried; the README names their CuPy wheels, which exist.
- Still open from earlier: `test_rocjpeg_decoding.py` does not assert that the hardware decoder ran; the gfx1100 run of the JPEG tests (serial), the int64 tests and `test_ndimage_cache.py`. A gfx1100 run should use the wheel in a runtime-only venv, which also tests the driver name there.
- Next phase after the review: cuslide2 (the only items left in `owed`).
- Squash list, in addition to the earlier ones: 9f34f08 folds into 16db17a.

### Questions for Jeff

1. **A TIFF with one bad tile size hangs `read_region(device="cuda")` (upstream code, `cuda-read-hangs-on-bad-tile-size`). Fix it in the next porter round?** The CPU path raises an error; the GPU path never returns. Recommendation: yes, in its own commit without the `[ROCm]` prefix, because a damaged file should not hang a user's process.
2. **A patch across the image border keeps one unfilled row per empty tile on the GPU (upstream code, `cuda-border-patch-unfilled-row`, a missing `+ 1` in `ifd.cpp`). Fix it in the next porter round?** The row holds old GPU memory instead of the background value. Recommendation: yes, in its own commit with a test against the CPU path; the wrong pixels are silent.

Both were asked in "Porter round 4" and are unchanged. This round adds none.

## Lesson for cuda-to-rocm: rocJPEG and rocDecode do not start on the ROCm 10.2 runtime wheels

For `libraries.md` (rocJPEG, rocDecode). With only `rocm[libraries]` installed and not `rocm[devel]`, `rocJpegCreate` returns `ROCJPEG_STATUS_NOT_INITIALIZED`. The wheel cannot carry the symlink `radeonsi_drv_video.so` that libva looks for; it has `librocm_sysdeps_gallium_drv_video.so`. Set `LIBVA_DRIVER_NAME=librocm_sysdeps_gallium` before the first decoder is created. Later ROCm versions do not need it (ROCm/TheRock#10115). A port tested only with the devel package installed never shows this, so test the finished package in an environment without it.

## Lesson for cuda-to-rocm: The HIP compiler driver leaves absolute paths in an installed library

For `build-cmake-link.md` (RPATH). A shared library with one HIP source is linked by the HIP compiler driver, which adds an RPATH to its own ROCm folders. CMake does not know about these entries, so `cmake --install` keeps them and a wheel ships the build machine's paths. If the HIP sources do not need `-fgpu-rdc`, set `LINKER_LANGUAGE CXX` on the target; the C++ compiler links it with only CMake's RPATH. Check with `readelf -d` on the installed file.

## Review 4 2026-12-23 (linux-gfx942, fork 82c57a2)

Verdict: `changes-requested`, for finding 1 only. Range 70e6681..82c57a2, four commits, nine files. One child agent read the diff on its own, another tried to refute each finding; the text below has their corrections. Nothing was pushed to the fork.

### Finding that blocks

1. **`import cucim` followed by a GPU JPEG read ends the process with a segmentation fault when the user has `LIBVA_DRIVER_NAME` set, for example to `radeonsi`.** `cpp/plugins/cucim.kit.cuslide/src/cuslide/jpeg/librocjpeg.cpp:88-91` (from e8e3daa, not from this round). `rocJpegCreate` fails but returns a handle; `acquire()` passes it to `rocJpegDestroy`, which crashes in `vaDestroyContext`. The readable error at lines 96-101 never reaches Python.
   - Measured: whole-image and batched reads both exit 139; rocgdb shows `vaDestroyContext` <- `~RocJpegVappiDecoder` <- `rocJpegDestroy` <- our `RocJpegDecoder` constructor. A ctypes program without cuCIM crashes the same way, and survives if it does not call `rocJpegDestroy`.
   - Cause, from the rocJPEG 10.2 source (read, not run): `va_context_id_` is never initialized, and the destructor uses it once the VA display exists. If the render node cannot be opened there is no display yet, so that case should still give the error.
   - Why it blocks: this round decided to keep a user's value, and ROCm/TheRock#10148 calls `radeonsi` a common desktop setting. The round's notes say decoding "then fails"; it takes the user's process down.
   - Fix: do not call `rocJpegDestroy` after a failed `rocJpegCreate`. For `ROCJPEG_STATUS_HW_JPEG_DECODER_NOT_SUPPORTED`, remember the result per device, because a decoder is built for every GPU read and each would leak a handle. Name `LIBVA_DRIVER_NAME` in the error text. Add a test that runs a GPU read in a subprocess with a wrong `LIBVA_DRIVER_NAME` and expects a Python exception (skip it where rocJPEG ignores the variable). Lines 119 and 397 only see handles whose creation succeeded.

### To fix in the same round, not blocking

2. `python/cucim/src/cucim/__init__.py:67-90`, `LIBVA_DRIVER_NAME`. See the next section: say it in the README, and set it only for ROCm 10.2 (`rocm_version.txt` has the version). Later ROCm keeps the same file names, so the present test would go on setting it for no benefit.
3. `README.md`, table "Reading images": it holds only for tiled images with 8-bit, 3-channel, interleaved RGB or YCbCr pixels (`IFD::is_read_optimizable`, `tiff/ifd.cpp:574`). Others go through libtiff on the CPU, come back as RGBA and are copied to the GPU. A grayscale JPEG with `device="cuda"` gave shape (512, 512, 4) and the slow-path warning. Add one sentence; the bullet about non-JPEG tiles has the same limit.
4. `run:492-494`: the cuslide2 copy has no HIP condition, so a plugin left by a CUDA build of the same build type goes into the ROCm wheel. Guard it. CONTRIBUTING.md:237 asks for `clean` only before a CUDA build.
5. `run:456` and `run:483` accept only `CUCIM_ENABLE_HIP=ON`, CMake also `1`, `on`, `TRUE`. With those, `all` tries to build cuslide2 and stops without a CUDA toolkit; component builds end in a wheel without `rocm_version.txt`, so with CUDA requirements. Accept only ON/OFF, or normalize once.
6. `__init__.py:79`: with `rocm_sdk` importable and `_rocm_sdk_core` missing, `rocm_sdk.preload_libraries` raises `UnboundLocalError` (a bug in `rocm_sdk` 10.2), which is not caught, so `import cucim` fails. Only a damaged installation gets there. Catch `Exception`.
7. Smaller, in `run`: unsetting `CUCIM_HIP_ARCHITECTURES` keeps the cached targets, although the help says "the GPUs in this machine"; and `build_local cucim <type>` alone copies from `install/`, which all build types share. Say "after `clean_cache`" in the help, or pass the variable always.

### `LIBVA_DRIVER_NAME` at import

- **Only on ROCm builds:** yes. Without `rocm_version.txt` the variable stays unset (run with the marker moved away).
- **Never overrides a user's value:** yes; the consequence is finding 1.
- **System ROCm:** by reading, `rocm_sdk` is not importable there and the function returns before setting anything. With `rocm[devel]` the driver has the `radeonsi` name too, so the condition is false. No system ROCm on this host to run it.
- **Machines with another VA driver:** the system's libva does obey it, in this process and in child processes. With Ubuntu's libva 2.22, unset: it opens `radeonsi_drv_video.so`; after `import cucim`, a child opens `/usr/lib/x86_64-linux-gnu/dri/librocm_sysdeps_gallium_drv_video.so`, which does not exist there. libva takes the name from the variable without looking at the GPU, so an Intel `iHD` driver is missed the same way (not run, no such GPU). FFmpeg, PyAV or GStreamer then lose VA-API decoding. ROCm's own libva is a separate library.
- **Narrower:** nothing better found. Setting it around `rocJpegCreate` calls `setenv` while other threads may call `getenv`, which is undefined in glibc and can crash; an import normally happens before such threads exist. rocJPEG has no parameter for the driver name and does not expose its VA display, so `vaSetDriverName` cannot be used. Limiting it to 10.2 and documenting it is the right size.
- **ROCm fixed it after 10.2:** confirmed. ROCm/TheRock#10115 merged 2026-11-19 and #10148 merged 2026-11-20, both to `main`; the child agent found both in `release/therock-10.3` and neither in `release/therock-10.2`. The released 10.2.0 wheels fail here without the variable and work with it.

### Results (MI300X, ROCm 10.2.0 wheels, CuPy 14.2.0 ROCm wheel, Python 3.12.3)

| check | result |
|---|---|
| CONTRIBUTING's steps in a new venv, fresh clone at 82c57a2, `CUCIM_HIP_ARCHITECTURES="$(rocm-sdk targets)"` | rc 0; 25 targets in the plugin; every RUNPATH is `$ORIGIN:$ORIGIN/../../_rocm_sdk_core/lib` |
| README's install commands in another new venv, with that wheel | installs, `pip check` clean; smoke test passes; every ROCm library comes from the venv |
| `pip show` | `cucim-rocm-10-2` 27.2.0; `Requires-Dist` has `cupy-rocm-10-2>=14.2.0` and `rocm[libraries]<10.3,>=10.2`, no NVIDIA runtime package |
| CUDA wheels with a stand-in `nvcc` (12.8, 13.4), 82c57a2 against 529796f | `cucim-cu12`, `cucim-cu13`; METADATA headers and the 358 file names are identical; no `rocm_version.txt` |
| `cucim_tests` | rc 1: 19 of 20 cases, 1174 of 1175 assertions; private `philips_tiff_000.tif` |
| `cuslide_tests` | rc 1: 2 of 3 cases, 1252 of 1253 assertions; same file |
| reader tests, installed wheel, serial, no suite running | 182 passed, 19 skipped, rc 0 |
| skimage, core, tests/unit/core, installed wheel, `GPU_PINNED_MIN_XFER_SIZE=100000` | 17475 passed, 30 failed, 245 skipped. All 30 are `FileNotFoundError` for PNG files that the wheel lacks, as does upstream's |
| core and skimage/registration, source tree (contains those 30) | 877 passed, 13 skipped, rc 0 |
| with PyTorch 2.16.0+rocm10.2 in one process, both import orders | pass |
| CuPy wheel URLs for cp313 and cp314 in the README | exist (HTTP 200); not installed |
| `jargon.py --port cucim`, title lengths, trailers, ASCII | clean; branch not behind `main` |

README against the rules: ROCm pip packages only, no device-selection variable in front of a command, CPU-decoded formats and the non-JPEG limit named (finding 3 narrows it), and the packages it cannot share an environment with are listed. Both lessons of round 5 were read; the rocJPEG one was confirmed here for rocJPEG, not run for rocDecode.

### Squash list (commit messages only)

Nothing new beyond the earlier lists and 9f34f08 into 16db17a.

### Owed

- CUDA check with a real nvcc at 82c57a2, running on mi355 in parallel; its result was not seen here.
- Unchanged: the gfx1100 runs, a manylinux_2_28 build of the wheel, Python 3.13 and 3.14, `test_rocjpeg_decoding.py` not asserting that the hardware decoder ran.

### Commands

    # build and install: as in CONTRIBUTING.md and README.md, with CONDA_PREFIX=<openslide prefix>
    LIBVA_DRIVER_NAME=radeonsi python -c "from cucim import CuImage; CuImage('jpeg.tif').read_region(device='cuda')"      # finding 1, exit 139
    # installed wheel: tests/ and pyproject.toml copied out of the tree
    python -m pytest -q tests --ignore=tests/unit/core      # serial
    GPU_PINNED_MIN_XFER_SIZE=100000 python -m pytest -q -n <w> --dist=worksteal --pyargs cucim.skimage.<package>... cucim.core tests/unit/core

### Questions for Jeff

The two of "Porter round 5" stand, with the same recommendations. This review adds none.

## CUDA 12.8 compile check at 82c57a2 (2026-12-23, linux-gfx950, no NVIDIA GPU)

Fork `moat-port` 82c57a2 (round 5) against upstream 529796fc, with 70e6681 built again beside them, so round 5's own effect is measured. nvcc and NVRTC 12.8.93, GCC 13.3, Python 3.12.3, CuPy 14.3.0 (`cupy-cuda12x`). Run time: **`cuda-not-validated`** (no NVIDIA GPU; no kernel ran). Notes only: no state, lock or fork change.

**Result: no compile, link or packaging regression on CUDA. Round 5 changes no object file of a CUDA build. The wheels are still `cucim-cu12` and `cucim-cu13` with upstream's requirements, `import cucim` does not touch `LIBVA_DRIVER_NAME`, and the CUDA instructions in README and CONTRIBUTING are unchanged. The `helper.h` difference left at 70e6681 is closed.**

This is the check that "Review 4" lists as owed. Its blocking finding is in `librocjpeg.cpp`, which a CUDA build does not compile.

### Against the check at 70e6681

| item at 70e6681 | at 82c57a2 |
|---|---|
| `helper.h` alone did not provide the macros of `defines.h` | **Fixed.** With nvcc, C++17 and C++20, source and installed header: upstream and 82c57a2 compile, 70e6681 does not. |
| `cufile_driver.cpp` when `cuFileDriverGetProperties` fails: cache sizes become 128 MiB, upstream leaves 0 | Unchanged, deliberate. Failure path only. |
| CMake warning about the unused `CUCIM_ENABLE_HIP` in cuslide2 | Still there, cosmetic. The only new warning against upstream. |
| extra `convert<B>()` call in `cast()` changes instruction selection | Unchanged; see "Device code". |

### helper.h

The port replaces the text of `cpp/include/cucim/dynlib/helper.h`; the file is not deleted. The outside consumer of round 4 compiles with nvcc and prints `bad 0` at all three commits: as `.cpp` and `.cu` in C++17 and C++20 with `-Wall -Wextra -Werror` for the host compiler, as `.cu` in C++11 and C++14, and against the installed `include/`. `cucim_tests "[test_dynlib.cpp]"`: 3 cases, 24 assertions pass. The include is written `"cucim/macros/defines.h"` where upstream has `"../macros/defines.h"`; this makes no difference, because upstream's `defines.h` needs the same `-I` path itself (tested without it: both fail).

### Packaging

Wheels from `pip wheel python/cucim --no-deps --no-build-isolation`, for each commit with the real nvcc 12.8 and with a stand-in `nvcc` that reports 13.0. The cu13 wheels hold the binaries built with 12.8, so they test the name and metadata, not a CUDA 13 build.

| 529796fc / 82c57a2 | cu12 | cu13 |
|---|---|---|
| file name | same, `cucim_cu12-27.2.0-cp312-abi3-linux_x86_64.whl` | same, `cucim_cu13-27.2.0-cp312-abi3-linux_x86_64.whl` |
| METADATA headers, with every `Requires-Dist`, and WHEEL | same | same |
| CuPy requirement | `cupy-cuda12x[ctk]!=14.1.0,>=14.0.1` | `cupy-cuda13x[ctk]!=14.1.0,>=14.0.1` |
| nvImageCodec requirement | `nvidia-nvimgcodec-cu12[nvjpeg,nvjpeg2k,nvtiff]<0.11.0,>=0.10.0` | `nvidia-nvimgcodec-cu13[...]`, same range |
| 364 files | same list, no `rocm_version.txt` | same |

- The only METADATA change is the README text in the description: 36 lines added, none removed. The PyPI page of the CUDA packages would show the ROCm section too.
- `pyproject.toml`, `dependencies.yaml`, `ci/` and `conda/` do not differ from upstream.
- A `rocm_version.txt` left by a HIP build is removed by the next `./run build_local`. Tested with a planted file and `build_local cucim release`.
- `./run build_local clean` now also removes `python/cucim/build`, on CUDA too. It is setuptools' own build folder; harmless.

**`LIBVA_DRIVER_NAME`.** The unpacked wheels were imported in a CuPy CUDA environment, with the variable unset and set to `radeonsi`, and with a stand-in `rocm_sdk` module on the path or not. For the cu12 wheels of all three commits and the cu13 wheel of 82c57a2, the variable is the same before and after in Python and in libc, no `putenv` call names it, and `rocm_sdk` is not imported. Control: the same 82c57a2 wheel with a `rocm_version.txt` added and the stand-in present does set it, so the test can see the change.

**Docs.** Against 529796fc, README.md has one added block (36 lines) and CONTRIBUTING.md one (33 lines). No line is changed or removed.

### C++ build

`./run build_local <component> release` for libcucim, cuslide, cuslide2, cumed and cucim, all three commits at the same absolute path. All components build at each.

| compared | upstream / 82c57a2 | 70e6681 / 82c57a2 |
|---|---|---|
| compile commands, 1294 | `-DCUCIM_ENABLE_HIP=0` added to 33; new `test_dynlib.cpp` | same |
| compiler warnings | same | same |
| link lines, 299 | same, except `test_dynlib.cpp.o` in `cucim_tests` | same |
| objects | of 863, 860 identical; 1 new | all 864 identical |
| NEEDED, RUNPATH, SONAME, exported and undefined dynamic symbols | same | same; every library and program is byte-identical |
| installed files (2652 in `install`, 36 for the plugins, 1 for the binding) | same lists; 5 differ | same lists; only `helper.h` differs |

- The 3 objects that differ from upstream are those of 70e6681: `cucim_plugin.cpp` (the inlined error path of `helper.h` in `Plugin::try_load`), `cufile_driver.cpp` (the default size in the constructor, and line numbers), `ifd.cpp` (line numbers). The 5 installed files are also the same ones.
- cuFile: `cufile_stub.cpp.o` is byte-identical to upstream's, and linked into a small program it makes the same 14 lookups in the toolkit's libcufile, in the same order, `cuFileDriverClose` among them.
- `cucim_tests` without a GPU or sample files: 13 passed and 4 failed cases at upstream, 16 and 4 at 70e6681 and 82c57a2; the same 4 assertions fail. The Python binding loads at all three.

### Device code

No CMake target compiles a `.cu` file; CuPy compiles them at run time. **Under `python/`, round 5 changes only `CMakeLists.txt`, `setup.py` and `cucim/__init__.py`**, so it cannot change device code. The kernels of upstream and 82c57a2 were compiled again with NVRTC, behind the same no-op stand-in for the CUDA runtime; test results under it mean nothing. **Every recorded kernel compiled, at both commits and both targets.**

| upstream / 82c57a2 | sm_80 | sm_90 |
|---|---|---|
| kernels recorded | 7827 / 7849 | 7798 / 7827 |
| failed to compile | 0 / 0 | 0 / 0 |
| paired | 7615 | 7607 |
| paired, device code really differs (one fresh NVRTC process per kernel) | 61 | 59 |

| source | pairs, sm_80 / sm_90 | device code |
|---|---|---|
| `pba_kernels_2d.h`, `pba_kernels_3d.h` | 4 and 2 / 4 and 2 | same |
| `_hessian_det_appx.cu`, `blob.cu` | 4 and 4 / 4 and 4 | same |
| `histogram_median.cu` | 96 / 96 | same |
| `histogram_rank.cu` | 22 / 19 | same |
| spline prefilter | 698 / 698 | same |
| regionprops intensity | 56 / 53 | same |
| separable filtering | 560 / 558 | some differ (`cast()`) |
| all kernels with `cast()`, separable included | 2689 / 2697 | 61 / 59 differ |

- As before, the `convert<B>()` call in `cast()` is the only cause: with `(B)a` put back, all 120 give upstream's code. The opcodes that differ are loads, stores, moves, integer arithmetic and branches, and `HFMA2.MMA` only in the form `-RZ, RZ, constant`, which loads a constant. Results should not change; speed was not measured.
- Kernels seen only at 82c57a2: 156 (sm_80) and 104 (sm_90) contain `cast()`; with upstream's text all but 2 give the same code. The others contain no port text that a CUDA compiler sees, except the regionprops type spelling, which made no difference in the 109 pairs.
- The counts are a little higher than at 70e6681 because both targets now join the main run, which finished everywhere, and a rerun of the 42 test files that had unpaired kernels. The rerun was cut at 240 s, at 98% or later.

### Not covered

- Anything at run time: GPU decoding, cuFile I/O, the nvJPEG hang, speed.
- cuslide2 with a real nvImageCodec. It loads the library with dlopen and builds against the headers in the tree; the library was not installed, and the directly linked variant (`WITH_DYNAMIC_NVIMGCODEC=OFF`) was not built.
- A CUDA 13 compile, `CUCIM_STATIC_GDS=ON`, debug builds, GCC 14, and the `auditwheel` step of `ci/build_wheel.sh`.
- The anisotropic distance transform stops in CuPy's Thrust sort without a GPU; its raw kernels are in the PBA files above.

### Commands

As in the checks at f8daea5 and 70e6681, once per commit, then:

    nvcc -std=c++20 -Icpp/include macro.cu      # includes only cucim/dynlib/helper.h, #error unless CUCIM_PLATFORM_LINUX
    # cu13 name: a script called nvcc, first on PATH, that prints: nvcc --version | sed 's/12\.8/13.0/g'
    PATH=<stand-in dir>:$PATH python -m pip wheel python/cucim --no-deps --no-build-isolation -w <dir>
    unzip -p <wheel> '*/METADATA' | grep -E '^(Name|Requires-Dist)'

## Porter round 6 (2026-12-23, linux-gfx942, fork c8b93f4)

Answers "Review 4": finding 1 (blocking) and findings 2 to 7. Four commits on 82c57a2, no history rewritten. cuslide2 was not started and the two upstream loader issues were not touched. The state is `delta-ported`; the work lock is released.

| finding | commit | change |
|---|---|---|
| 1 | b49fae8 | a failed `rocJpegCreate` no longer leads to `rocJpegDestroy`; GPUs without a JPEG decoder are remembered; the error names `LIBVA_DRIVER_NAME` |
| 2 (code), 6 | 929deaa | `LIBVA_DRIVER_NAME` is set only if `rocm_version.txt` says 10.2; every exception of `rocm_sdk` is caught |
| 4, 5, 7 | a1eef8b | `./run`: `CUCIM_ENABLE_HIP` is converted to ON or OFF once, other values stop the build; no cuslide2 copy in a HIP build; help text |
| 2 (docs), 3 | c8b93f4 | README: which images take the GPU path, and `LIBVA_DRIVER_NAME` |

After any other failure of `rocJpegCreate` each read asks again and leaks one handle. That is on purpose: the cause can go away (access to `/dev/dri`), and the caller gets an exception each time.

### The rocJPEG defect

Deferral `rocjpeg-destroy-after-failed-create-segfault`. `RocJpegVappiDecoder` does not list `va_context_id_` in its constructor. If `vaInitialize` fails, the destructor finds a VA display, compares the uninitialized value with 0 and calls `vaDestroyContext` with it.

| ROCm (TheRock pip packages, gfx942) | how `rocJpegCreate` was made to fail | destroy | without destroy |
|---|---|---|---|
| 10.2.0 | nothing needed: it fails on the runtime wheels; same with `LIBVA_DRIVER_NAME=radeonsi` | exit 139, 10 of 10 (4 as installed, 6 with the driver file renamed) | exit 0 |
| 10.3.0rc1 | driver file renamed in the test venv | exit 139, 6 of 6 | exit 0 |
| 10.4.0a20261222 | driver file renamed in the test venv | exit 0, 6 of 6 | exit 0 |

With 10.3.0rc1 and 10.4 `rocJpegCreate` succeeds whatever `LIBVA_DRIVER_NAME` or `LIBVA_DRIVERS_PATH` says, so there only a missing or broken driver leads to the crash.

Source (rocm-systems, `projects/rocjpeg/src/rocjpeg_vaapi_decoder.cpp`, 2026-12-23): `main` (5b5fb764b2) has `va_context_id_{0}`; `release/therock-10.2` (43fa692e56) and `release/therock-10.3` (c6a97ad0d9) do not. So it is fixed for 10.4 and open in 10.3. The commit that fixed `main` was not looked up: the `gh api` query for the file's history needs an approval that a headless job cannot get. Nothing was drafted.

Reproducer, no cuCIM needed:

    cat > destroy.py <<'EOT'
    import ctypes, rocm_sdk, sys
    p = [str(x) for x in rocm_sdk.find_libraries("amdhip64", "rocjpeg")]
    ctypes.CDLL(p[0]); rj = ctypes.CDLL(p[1])
    h = ctypes.c_void_p()
    print("create", rj.rocJpegCreate(0, 0, ctypes.byref(h)), "handle", hex(h.value or 0), flush=True)
    if sys.argv[1] == "destroy": print("destroy", rj.rocJpegDestroy(h), flush=True)
    print("alive", flush=True)
    EOT
    python destroy.py destroy; python destroy.py keep      # 10.2: exit 139, exit 0
    # 10.3 and later: first rename <site-packages>/_rocm_sdk_core/lib/rocm_sysdeps/lib/librocm_sysdeps_gallium_drv_video.so

### Results (MI300X, ROCm 10.2.0 wheels, CuPy 14.2.0 ROCm wheel, Python 3.12.3)

| check | result |
|---|---|
| `./run build_local all release`, HIP, all 25 ROCm 10.2 Linux targets | rc 0; 25 targets in the plugin; every RUNPATH is `$ORIGIN:$ORIGIN/../../_rocm_sdk_core/lib` |
| new tests | 11 passed; on the 82c57a2 wheel 5 failed: both reads with a wrong driver name end with SIGSEGV, and 3 of the 9 import tests fail |
| reader tests (all of `tests` except `unit/core`), source tree, runtime wheels only, serial, no suite running | 193 passed, 19 skipped, rc 0 (182 before, 11 new) |
| skimage, core, tests/unit/core, `GPU_PINNED_MIN_XFER_SIZE=100000` | 17505 passed, 0 failed, 245 skipped |
| `cucim_tests` | rc 1: 19 of 20 cases, 1174 of 1175 assertions; private `philips_tiff_000.tif` |
| `cuslide_tests` | rc 1: 2 of 3 cases, 1252 of 1253 assertions; same file |
| README install in a new venv, wheel of this build | installs, `pip check` clean, smoke test passes, every ROCm library comes from the venv |
| GPU without a JPEG decoder, simulated by preloading a `rocJpegCreate` that returns `ROCJPEG_STATUS_HW_JPEG_DECODER_NOT_SUPPORTED` | 20 reads equal the CPU path with 1 create call and 0 destroy; 82c57a2 makes 20 and 20 |
| `CUCIM_ENABLE_HIP=1 ./run build_local all release` with a planted cuslide2 file | rc 0; HIP build, libraries byte-identical to those of `ON`, no cuslide2 in `clara/` |
| `./run build_local all release` with a stand-in cmake, 13 values of `CUCIM_ENABLE_HIP` | the true spellings all give the HIP build, the false ones, empty and unset the CUDA build with cuslide2 as before, `maybe` stops with rc 1 |
| `jargon.py --port cucim`, codespell, ruff format | clean |

The builds, suites and tests ran just before the commits were made, on the same files. The skimage suite ran from a copy of `python/cucim` without the C++ libraries, which it does not use; `diff -r` against the tree showed no difference. Not repeated: the suites against the installed wheel, PyTorch in the same process, and the CUDA wheel names with a stand-in `nvcc` (`setup.py` did not change). The reader tests were not run on ROCm 10.3 or 10.4, so the skip of the new test for a rocJPEG that ignores `LIBVA_DRIVER_NAME` is untested.

### Commands

As in "Porter round 5", plus:

    cd python/cucim
    PYTHONPATH=src python -m pytest -q tests/unit/test_rocm_setup.py tests/unit/clara/test_rocjpeg_decoding.py -k "rocm_setup or wrong_driver"
    LIBVA_DRIVER_NAME=radeonsi PYTHONPATH=src python -c "from cucim import CuImage; CuImage('jpeg.tif').read_region(device='cuda')"      # RuntimeError, was exit 139

On this image `python3.12 -m venv` fails because ensurepip is missing. Use `--without-pip` and install pip with `python -m pip --python <venv>/bin/python`.

### What the review must check

- **CUDA check with a real nvcc on the mi355 host at c8b93f4: owed again**, because CUDA builds use `run` and `cucim/__init__.py`. It must show that `./run build_local all release` without `CUCIM_ENABLE_HIP` still builds and packs cuslide2, that the wheels are still `cucim-cu12` and `cucim-cu13` with upstream's requirements, and that `import cucim` leaves `LIBVA_DRIVER_NAME` alone. `librocjpeg.cpp` is not compiled there.
- `./run build_local` now stops for a `CUCIM_ENABLE_HIP` that is neither true nor false. CMake would have taken most such values as false.
- The pool still calls `rocJpegDestroy` in two places (its destructor, and after a failed `rocJpegDecodeBatched`). Both only see handles whose creation succeeded.
- `LIBVA_DRIVER_NAME` is decided by the ROCm version of the build. The package requires the same minor version, so only an environment that breaks that requirement can differ.
- Unchanged and still open: the gfx1100 runs, a manylinux_2_28 build of the wheel, Python 3.13 and 3.14, `test_rocjpeg_decoding.py` not asserting that the hardware decoder ran, and cuslide2 as the next phase.
- Squash list, in addition to the earlier ones: b49fae8 folds into e8e3daa; 929deaa and the cuslide2 and `CUCIM_ENABLE_HIP` parts of a1eef8b into 8213ade; the help text of a1eef8b into 70fba3a; c8b93f4 into 82c57a2.

### Questions for Jeff

1. **A TIFF with one bad tile size hangs `read_region(device="cuda")` (upstream code, `cuda-read-hangs-on-bad-tile-size`). Fix it in the next porter round?** The CPU path raises an error; the GPU path never returns. Recommendation: yes, in its own commit without the `[ROCm]` prefix, because a damaged file should not hang a user's process.
2. **A patch across the image border keeps one unfilled row per empty tile on the GPU (upstream code, `cuda-border-patch-unfilled-row`, a missing `+ 1` in `ifd.cpp`). Fix it in the next porter round?** The row holds old GPU memory instead of the background value. Recommendation: yes, in its own commit with a test against the CPU path; the wrong pixels are silent.
3. **New: `rocJpegDestroy` crashes after a failed `rocJpegCreate` in ROCm 10.3.0rc1; `main` is fixed (`rocjpeg-destroy-after-failed-create-segfault`). Ask the rocJPEG team to take the one-line fix into 10.3?** On 10.3 it needs a missing or broken VA-API driver, and cuCIM no longer runs into it. Recommendation: yes, while 10.3 is still a release candidate, since the change is one initializer; a draft would be brought to you first.

## Lesson for cuda-to-rocm: Do not destroy the handle of a failed rocJpegCreate

For `libraries.md` (rocJPEG). `rocJpegCreate` can return an error and still set the handle. Passing that handle to `rocJpegDestroy` crashes in `vaDestroyContext` on ROCm 10.2.0 and 10.3.0rc1 if the VA-API driver could not be loaded (fixed in the 10.4 nightly of 2026-12-22). A user reaches this with `LIBVA_DRIVER_NAME` set to another driver. Leave the handle alone and report the error. Each failed creation also keeps a `/dev/dri/renderD*` descriptor and about 4 MB. Do not use the status to detect a GPU without a JPEG decoder: such a GPU gives `ROCJPEG_STATUS_EXECUTION_FAILED`, like many other failures, and not `ROCJPEG_STATUS_HW_JPEG_DECODER_NOT_SUPPORTED`, because Mesa rejects the profile first. Ask the kernel for the JPEG ring count (`DRM_IOCTL_AMDGPU_INFO`, `AMDGPU_INFO_HW_IP_INFO`, `AMDGPU_HW_IP_VCN_JPEG`, `available_rings`) before `rocJpegCreate`, and use the CPU if there are none. Test the first with a wrong `LIBVA_DRIVER_NAME` in a child process, and the second with a preloaded `ioctl` that reports no rings; a replaced `rocJpegCreate` that returns the expected status hides the fault.

## Review 5 2026-12-23 (linux-gfx942, fork c8b93f4)

Verdict: `changes-requested`, for finding 1 only. Range 82c57a2..c8b93f4, four commits, six files. One child agent read the diff on its own, another tried to refute each finding; the text below has its corrections. Nothing was pushed to the fork. All findings of Review 4 are fixed as asked; finding 1 is about a premise that Review 4 itself suggested.

### Finding that blocks

1. **On a GPU without a JPEG decoder, `read_region(device="cuda")` raises an error for every JPEG tile. The CPU fallback, and the new per-device cache, are never reached.** `cpp/plugins/cucim.kit.cuslide/src/cuslide/jpeg/librocjpeg.cpp:94-100`. The README lists gfx1034 as supported, and gfx1034 is such a GPU.
   - The code waits for `ROCJPEG_STATUS_HW_JPEG_DECODER_NOT_SUPPORTED`. The Mesa driver answers `VA_STATUS_ERROR_UNSUPPORTED_PROFILE` when a codec is missing (`vlVaQueryConfigEntrypoints`), and rocJPEG turns that into `ROCJPEG_STATUS_EXECUTION_FAILED` at `rocjpeg_vaapi_decoder.cpp:652` (10.2), before the line that would return the expected status. The order is the same in 10.3 and `main`.
   - Measured on MI300X with the real ROCm 10.2 driver: a preload makes rocJPEG ask about MPEG-2, which this GPU lacks, instead of JPEG. The driver answers 0xc, `rocJpegCreate` returns -6, and cuCIM raises "could not open the JPEG decoder of GPU 0 (ROCJPEG_STATUS_EXECUTION_FAILED) ... unset LIBVA_DRIVER_NAME", which is the wrong advice. Each read also leaks 3 render-node descriptors and about 4 MB.
   - Round 6's simulation replaced `rocJpegCreate` by one that returns the expected status, so it did not show this. That case was repeated here and works.
   - That gfx1034 is affected comes from the sources, not from a run: for VCN 3.0.33 the kernel adds no JPEG block (`amdgpu_discovery.c`), and Mesa reports JPEG only if the GPU has JPEG queues. No other target in the README lacks one on bare metal. Some SR-IOV guests may.
   - Fix: ask for the number of JPEG rings before `rocJpegCreate` (libdrm, `amdgpu_query_hw_ip_info` for the JPEG block on the GPU's render node). With none, use the CPU path; that also avoids the leak. If that is too much, treat `EXECUTION_FAILED` as "no decoder" with a warning that names the status, but do not cache it: HIP failures and `vaCreateContext` return it as well, and those can be temporary. A wrong or missing driver and no access to `/dev/dri` return `NOT_INITIALIZED` and must go on raising.
   - Test it with a driver that really lacks the codec (`nojpeg.c` below), not with a replaced `rocJpegCreate`.

### To fix in the same round, not blocking

2. `librocjpeg.cpp:91-106`: every failed `rocJpegCreate` that raises also leaks one descriptor of `/dev/dri/renderD*` and about 4 MB, not only a small handle (200 reads with `LIBVA_DRIVER_NAME=radeonsi`: 19 to 218 descriptors, 881 to 2038 MiB). Only a process that keeps retrying notices. Destroying the handle is no option before 10.4. State the cost in the code comment.
3. `python/cucim/tests/unit/clara/test_rocjpeg_decoding.py:318`: the test accepts any creation error, because every such message contains `LIBVA_DRIVER_NAME`. It still catches the crash. Expect `ROCJPEG_STATUS_NOT_INITIALIZED`, and make one read with the variable unset as a control.
4. The lesson "Do not destroy the handle of a failed rocJpegCreate" says to rely on `ROCJPEG_STATUS_HW_JPEG_DECODER_NOT_SUPPORTED`. Correct it with finding 1 before it is promoted.

### The points the review was asked to check

- **`LIBVA_DRIVER_NAME` in subprocesses** (installed wheel, runtime packages only):

| value | result |
|---|---|
| unset | cucim sets `librocm_sysdeps_gallium`; decodes on the GPU |
| `no_such_driver`, `radeonsi` | kept; RuntimeError on each read, exit 0 (was 139) |
| empty | kept; same error |
| corrected in the same process after two failed reads | decodes |
| new process with the variable unset | decodes |

- **The cache cannot hide a later success after a wrong driver name.** Driver failures return `NOT_INITIALIZED`, which is not cached, and the cache lives in the process.
- **Import side effect:** only with `rocm_version.txt` of 10.2, never over a user's value. Review 4's analysis of system ROCm, other VA drivers and narrower fixes stands; it is now limited to 10.2 and in the README. That ROCm fixed the driver lookup after 10.2 was confirmed in Review 4 and not looked up again.
- **README:** its install commands were extracted from the file and run as written in a new venv. ROCm pip packages only, no device-selection variable, CPU formats, the non-JPEG limit and the packages it cannot share an environment with are named. Its GPU list is what finding 1 contradicts.

### Results (MI300X, ROCm 10.2.0 wheels, CuPy 14.2.0 ROCm wheel, Python 3.12.3; everything built from a clean clone at c8b93f4)

| check | result |
|---|---|
| `./run build_local all release`, HIP, all targets, and the wheel | rc 0; 25 targets; every RUNPATH is `$ORIGIN:$ORIGIN/../../_rocm_sdk_core/lib`; no cuslide2 |
| README install, new venv | rc 0, `pip check` clean, smoke test passes, every ROCm library comes from the venv |
| `pip show`, `Requires-Dist` | `cucim-rocm-10-2` 27.2.0; `cupy-rocm-10-2>=14.2.0`, `rocm[libraries]<10.3,>=10.2`; no NVIDIA runtime package |
| CUDA wheels with a stand-in `nvcc` (12.8, 13.4), against 529796fc | `cucim-cu12`, `cucim-cu13`; METADATA headers and file lists identical; no `rocm_version.txt` |
| reader tests, installed wheel, serial, no suite running | 193 passed, 19 skipped, rc 0 |
| skimage, core, tests/unit/core, source tree, `GPU_PINNED_MIN_XFER_SIZE=100000` | 17505 passed, 0 failed, 245 skipped |
| `cucim_tests` | rc 1: 19 of 20 cases, 1174 of 1175 assertions; `test_metadata.cpp:185`, private `philips_tiff_000.tif`. In the folder the notes name, the message is that the cumed plugin cannot be loaded, because only cuslide is there; from a folder with both plugins it is the missing file |
| `cuslide_tests` | rc 1: 2 of 3 cases, 1252 of 1253 assertions; private `philips_tiff_000.tif` |
| with PyTorch 2.16.0+rocm10.2 in one process, both import orders | pass |
| `jargon.py --port cucim`, titles, trailers, ASCII, `bash -n run` | clean; branch not behind `main` |

### Squash list (commit messages only)

b49fae8 says it remembers the GPUs without a JPEG decoder, which is not true with the real driver; it changes with the fix of finding 1. Nothing else beyond the earlier lists.

### Owed

- CUDA check with a real nvcc at c8b93f4, running on mi355 in parallel; its result was not seen here.
- A GPU JPEG read on a gfx1034, if one is available.
- Unchanged: the gfx1100 runs, a manylinux_2_28 build of the wheel, Python 3.13 and 3.14, the reader tests on ROCm 10.3 or 10.4, `test_rocjpeg_decoding.py` not asserting that the hardware decoder ran.
- The deferrals `rocjpeg-destroy-after-failed-create-crash` and `rocjpeg-destroy-after-failed-create-segfault` describe the same defect; a person can close one.

### Commands

Build, install and suites as in "Porter round 5". The driver without the codec (`gcc -shared -fPIC -o nojpeg.so nojpeg.c -ldl`, then `LD_PRELOAD=$PWD/nojpeg.so python -c "from cucim import CuImage; CuImage('jpeg.tif').read_region(device='cuda')"`):

    // LD_PRELOAD: rocJPEG asks the real driver about MPEG-2, which MI300X does not decode, instead of JPEG.
    // The answer is what the real Mesa driver says for a codec the GPU lacks.
    #define _GNU_SOURCE
    #include <dlfcn.h>
    #include <stdio.h>
    typedef int (*fn)(void*, int, int*, int*);
    int vaQueryConfigEntrypoints(void* d, int profile, int* list, int* n)
    {
        void* h = dlopen("librocm_sysdeps_va.so.2", RTLD_NOLOAD | RTLD_LAZY);
        fn f = (fn)dlvsym(h, "vaQueryConfigEntrypoints", "AMDROCM_SYSDEPS_1.0");
        int r = f(d, 1 /* VAProfileMPEG2Main */, list, n);
        fprintf(stderr, "shim: profile %d asked as MPEG2Main: status 0x%x, %d entrypoints\n", profile, r, *n);
        return r;
    }

### Questions for Jeff

1. **A TIFF with one bad tile size hangs `read_region(device="cuda")` (upstream code, `cuda-read-hangs-on-bad-tile-size`). Fix it in the next porter round?** Recommendation: yes, in its own commit without the `[ROCm]` prefix; a damaged file should not hang a user's process.
2. **A patch across the image border keeps one unfilled row per empty tile on the GPU (upstream code, `cuda-border-patch-unfilled-row`). Fix it in the next porter round?** Recommendation: yes, in its own commit with a test against the CPU path; the wrong pixels are silent.
3. **`rocJpegDestroy` crashes after a failed `rocJpegCreate` in ROCm 10.3.0rc1; `main` is fixed. Ask the rocJPEG team to take the one-line fix into 10.3?** Recommendation: yes, while 10.3 is a release candidate; the draft comes to you first.
4. **New: rocJPEG returns `EXECUTION_FAILED` instead of `HW_JPEG_DECODER_NOT_SUPPORTED` on a GPU without a JPEG decoder, `main` included (`rocjpeg-no-decoder-wrong-status`). Prepare a bug report?** Recommendation: yes, after the simulation has been repeated on the 10.4 nightly and existing issues have been searched. cuCIM needs its own fix for 10.2 either way.

## CUDA 12.8 compile check at c8b93f4 (2026-12-23, linux-gfx950, no NVIDIA GPU)

Fork `moat-port` c8b93f4 (round 6) against upstream 529796fc, with 82c57a2 built again beside them, so round 6's own effect is measured. nvcc and NVRTC 12.8.93, GCC 13.3, Python 3.12.3, CuPy 14.3.0 (`cupy-cuda12x`). Run time: **`cuda-not-validated`** (no NVIDIA GPU; no kernel ran). Notes only: no state, lock or fork change.

**Result: no compile, link or packaging regression on CUDA. Round 6 changes one installed file of a CUDA build, `cucim/__init__.py`, and there only code that returns at once on CUDA. The wheels are still `cucim-cu12` and `cucim-cu13` with upstream's requirements, `import cucim` does not touch `LIBVA_DRIVER_NAME`, and the CUDA instructions in README and CONTRIBUTING are unchanged.**

This is the check that "Porter round 6" and "Review 5" list as owed. The rocJPEG fix of round 6 and the blocking finding of "Review 5" are both in `librocjpeg.cpp`, which a CUDA build does not compile. The next round moves the head; if it changes only that file, the README and the rocJPEG tests, the CUDA build is the one checked here.

### Against the check at 82c57a2

| item | at c8b93f4 |
|---|---|
| objects, libraries and programs | all byte-identical to those of 82c57a2 |
| `cufile_driver.cpp` when `cuFileDriverGetProperties` fails: cache sizes become 128 MiB, upstream leaves 0 | Unchanged, deliberate. Failure path only. |
| CMake warning about the unused `CUCIM_ENABLE_HIP` in cuslide2 | Still there, cosmetic. The only new warning against upstream. |
| extra `convert<B>()` call in `cast()` changes instruction selection | Unchanged; see "Device code". |

### `./run`, changed in round 6

- `./run build_local all release`, the literal command with `CUCIM_ENABLE_HIP` unset, gives rc 0 at all three commits (earlier checks built the components one by one). At c8b93f4 it builds cuslide2 and copies all five libraries to `clara/`: `libcucim`, `cuslide`, `cuslide2`, `cumed`, `_cucim`. `cucim.kit.cuslide2` is byte-identical to upstream's and is in the wheels.
- With a stand-in cmake that records its arguments: the 15 calls are upstream's plus `-DCUCIM_ENABLE_HIP=OFF` in the 5 configure calls. Empty, `OFF`, `0`, `off`, `no`, `false` and `N` give the same calls as unset, and cuslide2 is copied. `maybe` stops with rc 1.
- **Can CUDA behavior change?** Only for a user who sets `CUCIM_ENABLE_HIP`, a variable upstream does not have. `MAX_JOBS`, if set, limits the compile jobs (since an earlier round).

### helper.h

The port replaces the text of `cpp/include/cucim/dynlib/helper.h`; the file is not deleted, and round 6 does not touch it. The outside consumer compiles with nvcc and prints `bad 0` at all three commits: `.cpp` and `.cu` in C++17 and C++20 with `-Wall -Wextra -Werror` for the host compiler, `.cu` in C++11 and C++14, and against the installed `include/`. A file that includes only `helper.h` and uses a macro of `defines.h` compiles too. `cucim_tests "[test_dynlib.cpp]"`: 3 cases, 24 assertions pass.

### Packaging

Wheels from `pip wheel python/cucim --no-deps --no-build-isolation`, for each commit with the real nvcc 12.8 and with a stand-in `nvcc` that reports 13.0. The cu13 wheels hold the binaries built with 12.8, so they test the name and metadata, not a CUDA 13 build.

| 529796fc / c8b93f4 | cu12 | cu13 |
|---|---|---|
| file name | same, `cucim_cu12-27.2.0-cp312-abi3-linux_x86_64.whl` | same, `cucim_cu13-27.2.0-cp312-abi3-linux_x86_64.whl` |
| METADATA headers, with every `Requires-Dist`, and WHEEL | same | same |
| CuPy requirement | `cupy-cuda12x[ctk]!=14.1.0,>=14.0.1` | `cupy-cuda13x[ctk]!=14.1.0,>=14.0.1` |
| nvImageCodec requirement | `nvidia-nvimgcodec-cu12[nvjpeg,nvjpeg2k,nvtiff]<0.11.0,>=0.10.0` | `nvidia-nvimgcodec-cu13[...]`, same range |
| 364 files | same list, no `rocm_version.txt` | same |

- The only METADATA change is the README text in the description: 38 lines added, none removed.
- `pyproject.toml`, `dependencies.yaml`, `ci/` and `conda/` do not differ from upstream.

**`LIBVA_DRIVER_NAME`.** The unpacked wheels were imported in a CuPy CUDA environment: variable unset without a `rocm_sdk` module, unset with a stand-in `rocm_sdk` on the path, and set to `radeonsi` with the stand-in. For the cu12 wheels of all three commits and the cu13 wheel of c8b93f4 the variable is the same before and after, in Python and in libc, no `putenv` call names it, and `rocm_sdk` is not imported. Control: the c8b93f4 wheel with a `rocm_version.txt` of 10.2.0 added and the stand-in present does set it, so the test can see a change. `test_rocm_setup.py` passes against the cu12 wheel (9 passed).

**Docs.** Against 529796fc, README.md has one added block (38 lines, 2 of them from round 6) and CONTRIBUTING.md one (33 lines). No line is changed or removed.

### C++ build

All three commits built at the same absolute path.

| compared | upstream / c8b93f4 | 82c57a2 / c8b93f4 |
|---|---|---|
| compile commands, 1294 | `-DCUCIM_ENABLE_HIP=0` added to 33; new `test_dynlib.cpp` | same |
| compiler warnings | same | same |
| link lines, 299 | same, except `test_dynlib.cpp.o` in `cucim_tests` | same |
| objects | of 863, 860 identical; 1 new | all 864 identical |
| NEEDED, RUNPATH, SONAME, exported and undefined dynamic symbols | same | same; all 19 libraries and programs byte-identical |
| installed files (2652 in `install`, 36 for the plugins, 1 for the binding) | same lists; 5 differ | all identical |

- The 3 objects that differ from upstream are the same as at 82c57a2: `cucim_plugin.cpp` (the inlined error path of `helper.h`), `cufile_driver.cpp` (the default size, and line numbers), `ifd.cpp` (line numbers). The 5 installed files: `helper.h`, `cucim-config.cmake`, `cucim-targets.cmake`, `libcucim.so`, `cucim.kit.cuslide`.
- cuFile: the stub, linked into a small program, makes upstream's 14 lookups in the toolkit's libcufile in the same order, `cuFileDriverClose` among them.
- `cucim_tests` without a GPU or sample files: 13 passed and 4 failed cases at upstream, 16 and 4 at 82c57a2 and c8b93f4; the same 4 assertions fail. The Python binding loads at all three.

### Device code

No CMake target compiles a `.cu` file; CuPy compiles them at run time. **Under `python/`, round 6 changes only `cucim/__init__.py` and two test files**, so it cannot change device code. The kernels of upstream and c8b93f4 were compiled again with NVRTC, behind the same no-op stand-in for the CUDA runtime; test results under it mean nothing. **No kernel failed to compile, at either commit or target.** One sm_90 record was cut off when the rerun was stopped; that kernel compiles on its own.

| upstream / c8b93f4 | sm_80 | sm_90 |
|---|---|---|
| kernels recorded | 7747 / 7814 | 7788 / 7901 |
| failed to compile | 0 / 0 | 0 / 0 |
| paired | 7561 | 7629 |
| paired, device code really differs (one fresh NVRTC process per kernel) | 59 | 59 |

| source | pairs, sm_80 / sm_90 | device code |
|---|---|---|
| `pba_kernels_2d.h`, `pba_kernels_3d.h` | 4 and 2 / 4 and 2 | same |
| `_hessian_det_appx.cu`, `blob.cu` | 4 and 4 / 4 and 4 | same |
| `histogram_median.cu` | 96 / 96 | same |
| `histogram_rank.cu` | 22 / 23 | same |
| spline prefilter | 698 / 698 | same |
| regionprops intensity | 47 / 51 | same |
| separable filtering | 561 / 566 | some differ (`cast()`) |
| all kernels with `cast()`, separable included | 2633 / 2683 | 59 / 59 differ |

- As before, the `convert<B>()` call in `cast()` is the only cause: with `(B)a` put back, all 118 give upstream's code. The opcodes that differ are loads, stores, moves, integer arithmetic and branches, and `HFMA2.MMA` only in the form `-RZ, RZ, constant`, which loads a constant. Results should not change; speed was not measured.
- Kernels seen only at c8b93f4: 197 (sm_80) and 187 (sm_90) contain `cast()`; with upstream's text all give the same code. The others contain no port text that a CUDA compiler sees, except the regionprops type spelling, which made no difference in the 98 pairs.
- The counts move a little from check to check because tests stop early without a GPU. Both targets join the main run, which finished everywhere, and a rerun of the test files that had unpaired kernels, cut at 240 s, at 98% or later.

### Not covered

- Anything at run time: GPU decoding, cuFile I/O, the nvJPEG hang, speed.
- cuslide2 with a real nvImageCodec. It loads the library with dlopen and builds against the headers in the tree; the library was not installed, and the directly linked variant (`WITH_DYNAMIC_NVIMGCODEC=OFF`) was not built.
- A CUDA 13 compile, `CUCIM_STATIC_GDS=ON`, debug builds, GCC 14, and the `auditwheel` step of `ci/build_wheel.sh`.
- The anisotropic distance transform stops in CuPy's Thrust sort without a GPU; its raw kernels are in the PBA files above.

### Commands

As in the check at 82c57a2, once per commit, with the build as one command:

    export CUDACXX=/usr/local/cuda-12.8/bin/nvcc CUDA_HOME=/usr/local/cuda-12.8 CONDA_PREFIX=<openslide prefix> MAX_JOBS=64
    ./run build_local all release
    PYTHONPATH=<unpacked cu12 wheel> python -m pytest -q test_rocm_setup.py      # a copy outside the source tree

## Porter round 7 (cuslide2) (2026-12-23, linux-gfx942, fork 64ddce3)

The request for this round said the project was `review-passed` at c8b93f4. The records said `changes-requested` ("Review 5"), so this round first fixes that review's findings 1 to 4 and then does the cuslide2 phase. Eight commits on c8b93f4, no history rewritten. No surface item is owed any more. The two upstream loader defects were not touched. The state is `delta-ported`; the work lock is released.

| commit | change |
|---|---|
| 03bc272 | Review 5, findings 1 and 2: ask the kernel for the number of JPEG rings before `rocJpegCreate`; none means the CPU path. The comment states what a failed creation leaks |
| 6d4bb10 | finding 3: the wrong-driver test expects `ROCJPEG_STATUS_NOT_INITIALIZED` and has a control read |
| 81fcd21 | cuslide2 with HIP: CMake, `src/hip/nvimgcodec.h`, `hip_code_stream.h`, `hip_tiff_parser.cpp`, `hip_decoder.cpp` |
| cd61701 | `~TIFF` double delete, HIP builds only |
| 56dd1c2 | `./run` builds and copies cuslide2 in a HIP build |
| cc4b111 | `test_cuslide2_rocm.py`, 76 tests |
| bf73790 | README section "cuslide2 on AMD GPUs" |
| 64ddce3 | a JPEG 2000 tile whose codestream has another size than the tile raises an error instead of skewed pixels |

Finding 4 is the lesson "Do not destroy the handle of a failed rocJpegCreate", corrected above.

### Design

- `CUCIM_HAS_NVIMGCODEC` stays defined in HIP builds, because it guards the callers. The names of nvImageCodec that the headers need come from `src/hip/nvimgcodec.h`. Nothing is fetched or loaded with `dlopen`.
- JPEG tiles with three interleaved channels go to the rocJPEG processor of cuslide with its rules for the CPU fallback. Everything else uses cuslide's CPU codecs on several threads and is then copied to the GPU, with one warning per kind of image.
- One rocJPEG decoder and tile buffer per IFD and device, behind a mutex, kept until the image is closed. Groups of at most 128 tiles and 128 MiB, and about as much staging memory. The decoder is dropped after a failure.
- It uses the current HIP device, as upstream does. A batch runs in a `std::async` thread that sets the caller's device.
- `CUCIM_MAX_DECODER_THREADS` sets the CPU threads; the default is a quarter of the hardware threads, at most 8.
- Empty tiles are 0, or 0xFF if IFD 0 is Aperio or Philips. Parts outside of the image are 0. MINISWHITE is returned as stored.
- Compression 33003 is converted from YCbCr unless the codestream uses the JPEG 2000 component transform. Upstream's own test writes RGB with that tag.
- These raise an error: bits per sample other than 8 and 16, palettes, JPEG with other than 1 or 3 contiguous channels, JPEG 2000 other than three interleaved 8-bit channels, YCbCr without JPEG, fill order 2, predictor 3, and other compressions (PackBits, WebP, Zstandard).
- libtiff's messages are silenced in this plugin's own copy; its last error is in the exception text.
- `test_nvimgcodec_version.cpp` is not in the HIP test build.

### Results (MI300X, ROCm 10.2.0 wheels, CuPy 14.2.0 ROCm wheel, Python 3.12.3, source tree)

| check | result |
|---|---|
| `./run build_local all release`, HIP, all 25 ROCm 10.2 Linux targets, and the wheel, at 64ddce3 | rc 0 |
| wheel, inspected one commit earlier (bf73790 plus uncommitted work) | has cuslide2; 25 targets; RUNPATH `$ORIGIN:$ORIGIN/../../_rocm_sdk_core/lib`; no undefined nvimgcodec symbol. The string `libnvimgcodec` occurs once, taken to be the error text in `ifd.cpp` |
| `tests/unit/clara` and `tests/unit/test_*.py`, default plugin | 276 passed, 1 skipped (upstream gh-626), 0 failed. The 15 cuslide2 tests skipped before now run and pass |
| the same with `ENABLE_CUSLIDE2=1`, without the two cuslide2 files | 172 passed, 1 skipped, **2 failed**, see below |
| skimage, core, tests/unit/core, `GPU_PINNED_MIN_XFER_SIZE=100000` | 17505 passed, 0 failed, 245 skipped, as in round 6 |
| `cuslide2_tests` | rc 1: 4 of 5 cases, 1439 of 1440 assertions; private `philips_tiff_000.tif` |
| `cuslide_tests` | rc 1: 2 of 3 cases, 1252 of 1253 assertions; same file |
| `cucim_tests` | rc 1: 19 of 20 cases, 1174 of 1175 assertions; same file |
| `cuslide2_benchmarks` | rc 0 from a folder with all plugins. It says nothing about cuslide2: upstream's `benchmarks/main.cpp:69` loads `cucim.kit.cuslide@...so`, whatever `ENABLE_CUSLIDE2` says. Without that library in the folder the cuCIM cases do nothing and rc is still 0. Left as it is; the speed table below comes from Python |
| GPU without a JPEG decoder (`noring.c` below) | c8b93f4: RuntimeError. Now cuslide and cuslide2 warn and give the pixels of the CPU path |
| `jargon.py --port cucim`, titles, trailers, ASCII, `bash -n run` | clean |

**The two failures with `ENABLE_CUSLIDE2=1`** are `test_load_rgba_image_metadata` and `test_load_slow_path_warning`. Both assert how the default plugin treats a one-channel image: it expands it to RGBA and prints a slow-path warning. cuslide2 reports the one channel that the file has. That comes from code shared with CUDA (`ifd.cpp`), so a CUDA build should fail them as well; this was read, not run.

**Pixels** (JPEG, JPEG 2000, LZW, Deflate, uncompressed; whole image, inside, tile and corner regions, batches). Lossless formats equal the source image. cuslide2 on the CPU equals cuslide on the CPU for every file that both read. cuslide2 on the GPU equals its CPU path, except JPEG, which rocJPEG and libjpeg-turbo round differently: at most 3, and at most 6 with 4:2:0.

**Speed** (4096x4096, 256x256 tiles, best of 3, shared host, GPU idle otherwise):

| plugin, file, device | whole image | one 256x256 patch | 256 patches, batches of 64 |
|---|---|---|---|
| cuslide JPEG cpu | 36.3 ms | 1.60 ms | 51.0 ms |
| cuslide JPEG cuda | 41.2 ms | 5.40 ms | 49.1 ms |
| cuslide2 JPEG cpu | 38.3 ms | 0.59 ms | 48.3 ms |
| cuslide2 JPEG cuda | 30.9 ms | 0.75 ms | **130.6 ms** |
| cuslide LZW cpu | 43.8 ms | 2.78 ms | 103.7 ms |
| cuslide2 LZW cpu | 41.8 ms | 1.03 ms | 76.1 ms |
| cuslide2 LZW cuda | 57.6 ms | 1.02 ms | 87.1 ms |
| cuslide JPEG 2000 cpu | 226.7 ms | 25.57 ms | 829.7 ms |
| cuslide2 JPEG 2000 cpu | 222.9 ms | 6.96 ms | 564.5 ms |
| cuslide2 JPEG 2000 cuda | 238.2 ms | 7.19 ms | 572.7 ms |

Batches of JPEG patches on the GPU are the one slow case, about 2.7 times cuslide. The likely cause, not measured, is that tiles shared by several patches are decoded again in each batch, while cuslide keeps them.

### For the release notes

"cuslide2 (`ENABLE_CUSLIDE2=1`) works on AMD GPUs without nvImageCodec. Tiled JPEG images with three interleaved channels are decoded on the GPU by rocJPEG. JPEG 2000, LZW, Deflate and uncompressed images are decoded on the CPU and copied to the GPU; on NVIDIA GPUs nvImageCodec can decode JPEG 2000, LZW and Deflate on the GPU."

### What the review must check

- **mi355, real nvcc: cuslide2's CUDA build must be unchanged. Owed.** The CUDA side of both `CMakeLists.txt` files was read here, not compiled, although 81fcd21 states it as a fact. Compare objects, link lines and the packed library with upstream 529796fc. The new files must not be compiled there, and `tiff.cpp` must give the same object (its change is inside `#ifdef CUCIM_ENABLE_HIP`; check that a CUDA build does not define that macro as 0 for this plugin). `run` changed too.
- **The installed wheel was not tested. Owed.** The fleet guard refused `pip install` into this job's own runtime-only venv, and no other way was tried. Install the wheel, then run the reader tests, once by default and once with `ENABLE_CUSLIDE2=1`.
- **ruff, codespell and clang-format were not run.** None is on this host and the guard refused to install them. Line lengths and ASCII were checked by script. The Test Plan of bf73790 names a codespell command that was therefore **not run**; run it, and see the squash list.
- No real Aperio or Philips slide was read; those paths were only seen with synthetic files.
- No run on a GPU that really lacks a JPEG decoder (gfx1034). The other checks owed in "Review 5" stay owed, gfx1100 among them.
- Damaged input: every size in `hip_tiff_parser.cpp` and `hip_decoder.cpp` comes from the file. A JPEG without scan data must not reach rocJPEG; do not try one on a shared GPU.

### Squash list (commit messages)

03bc272 folds into b49fae8, whose message about remembering GPUs changes with it; 6d4bb10 into the commit of that test; 64ddce3 into 81fcd21 and cc4b111. bf73790 must lose its codespell line unless the review runs it.

### Commands

`$SDK` is the ROCm root that `rocm-sdk path --root` prints, `$RT` its `lib` folder.

    export CUCIM_ENABLE_HIP=ON CUCIM_HIP_ARCHITECTURES="$(rocm-sdk targets)" ROCM_PATH=$SDK CMAKE_PREFIX_PATH=$SDK
    ./run build_local all release && RAPIDS_DISABLE_CUDA=true python -m pip wheel python/cucim/ -w dist --no-deps
    cd python/cucim
    PYTHONPATH=src python -m pytest -q tests/unit/clara tests/unit/test_*.py
    ENABLE_CUSLIDE2=1 PYTHONPATH=src python -m pytest -q tests/unit/clara tests/unit/test_*.py --ignore tests/unit/clara/test_cuslide2_plugin.py --ignore tests/unit/clara/test_cuslide2_rocm.py
    # cuslide2_tests and cuslide_tests: from the lib folder of the plugin's build-release
    CUCIM_TESTDATA_FOLDER=<checkout>/test_data ../bin/cuslide2_tests
    # cucim_tests: from a folder with libcucim and all plugins
    LD_LIBRARY_PATH=$RT:$RT/rocm_sysdeps/lib CUCIM_TESTDATA_FOLDER=<checkout>/test_data <checkout>/build-release/bin/cucim_tests

Copied libraries look for ROCm relative to the Python package. Without `LD_LIBRARY_PATH`, `cucim_tests` failed 3 cases with "Cannot load plugin!" and `cuslide2_benchmarks` did not find `libamdhip64.so.7`. `./run build_local` deletes the libraries in `clara/`, so do not build while tests run. `jargon.py --port` needs a local `main` in the fork clone (`git fetch origin main:main`).

`noring.c`, `gcc -shared -fPIC -o noring.so noring.c -ldl`, with the libdrm headers on the include path, then `LD_PRELOAD=$PWD/noring.so`. `nojpeg.c` of "Review 5" still gives the RuntimeError, as expected: it changes only the VA-API answer, and the kernel still reports JPEG rings.

    // LD_PRELOAD: the kernel driver says the GPU has no JPEG rings, as on gfx1034. Mesa and cuCIM both see it.
    #define _GNU_SOURCE
    #include <dlfcn.h>
    #include <stdarg.h>
    #include <stdint.h>
    #include <drm/amdgpu_drm.h>
    int ioctl(int fd, unsigned long req, ...)
    {
        static int (*real)(int, unsigned long, void*);
        if (!real) real = dlsym(RTLD_NEXT, "ioctl");
        va_list a; va_start(a, req); void* p = va_arg(a, void*); va_end(a);
        int r = real(fd, req, p);
        if (r == 0 && _IOC_TYPE(req) == 'd' && _IOC_NR(req) == DRM_COMMAND_BASE + DRM_AMDGPU_INFO) {
            struct drm_amdgpu_info* q = p;
            if (q->query == AMDGPU_INFO_HW_IP_INFO && q->query_hw_ip.type == AMDGPU_HW_IP_VCN_JPEG)
                ((struct drm_amdgpu_info_hw_ip*)(uintptr_t)q->return_pointer)->available_rings = 0;
            if (q->query == AMDGPU_INFO_HW_IP_COUNT && q->query_hw_ip.type == AMDGPU_HW_IP_VCN_JPEG)
                *(uint32_t*)(uintptr_t)q->return_pointer = 0;
        }
        return r;
    }

### Questions for Jeff

1. **The `~TIFF` double delete in cuslide2 is upstream's bug and is fixed for HIP builds only (cd61701). Apply it to CUDA builds too?** An owner other than the file handle, as in `cuslide2_tests`, frees the object twice. Your ruling kept the CUDA build exactly upstream's, so the fix is behind `#ifdef`. Recommendation: yes, without the guard and without the `[ROCm]` prefix, because it is an ordinary memory error; it needs one run of the mi355 check.
2. **Batches of JPEG patches on the GPU take 131 ms with cuslide2 and 49 ms with cuslide. Improve this before the first release?** Recommendation: no. cuslide2 is opt-in and the default plugin is the fast one; do it when upstream makes cuslide2 the default.
3. **A TIFF with one bad tile size hangs `read_region(device="cuda")` of the default plugin (upstream code, `cuda-read-hangs-on-bad-tile-size`). Fix it in the next porter round?** Recommendation: yes, in its own commit without the `[ROCm]` prefix; a damaged file should not hang a user's process.
4. **A patch across the image border keeps one unfilled row per empty tile on the GPU (upstream code, `cuda-border-patch-unfilled-row`). Fix it in the next porter round?** Recommendation: yes, in its own commit with a test against the CPU path; the wrong pixels are silent.
5. **`rocJpegDestroy` crashes after a failed `rocJpegCreate` in ROCm 10.3.0rc1; `main` is fixed. Ask the rocJPEG team to take the one-line fix into 10.3?** Recommendation: yes, while 10.3 is a release candidate; the draft comes to you first.
6. **rocJPEG returns `EXECUTION_FAILED` instead of `HW_JPEG_DECODER_NOT_SUPPORTED` on a GPU without a JPEG decoder (`rocjpeg-no-decoder-wrong-status`). Prepare a bug report?** Recommendation: yes, after a repeat on the 10.4 nightly with `noring.c` and a search for existing issues. cuCIM no longer depends on it.

## Review 6 2026-12-23 (linux-gfx942, fork 64ddce3)

Verdict: `review-passed`. Range c8b93f4..64ddce3, eight commits, 12 files, read commit by commit. One child agent read the diff on its own, a second tried to refute each finding; it refuted none, and the text below has its corrections. Nothing was pushed to the fork. Finding 1 of "Review 5" (no JPEG decoder) and its findings 2 to 4 are fixed.

None of the findings blocks: no valid file gave wrong pixels, a wrong error or an invalid memory access. Findings 1 to 4 need a damaged or hostile file. The next porter round should fix all of them. D is `cpp/plugins/cucim.kit.cuslide2/src/cuslide/nvimgcodec`, C is `cpp/plugins/cucim.kit.cuslide/src/cuslide`.

### To fix in the next porter round

1. **D/hip_decoder.cpp:359: the CPU path allocates and fills whatever tile size the file declares.** It uses `checked_mul3`, which only catches an overflow; the GPU path (:558) uses `checked_tile_size` (2 GiB, `CUCIM_MAX_TILE_BYTES`). A 300x420 image with TileWidth 16000000 takes 6 GB, and one with 2130706560 asks for about 760 GB. Several threads do this at once, also for empty tiles. The default plugin raises OverflowError for a region inside the image. Use `checked_tile_size` if `stream.is_tiled`. Not for strips: one strip of more than 2 GiB is valid. Add a test.
2. **D/hip_decoder.cpp:388-400, C/jpeg2k/color_conversion.cpp:377-382: heap over-read for a JPEG 2000 tile with subsampled chroma that is decoded as RGB** (33005, or 34712 without YCbCr photometric). `has_jpeg2000_size` checks only the image size. Shown under ASan with a 64x64 codestream with 2x2 chroma. The default plugin reaches the same upstream function for 33005; CUDA's cuslide2 does not. In the same place, a 12-bit codestream under an 8-bit tag is cut to its low 8 bits without an error. Require equal component sizes and 8-bit precision, in cuslide2 or in `libopenjpeg.cpp` for both plugins (question 3).
3. **C/lzw/lzw_libtiff.cpp:439 and :451: a corrupt LZW tile is read past its end.** Upstream removed libtiff's end-of-data check from `NextCode` (:228). Both plugins reach it. There is no fixed bound. The usual result is an error, but if the bytes behind the tile happen to complete it, the pixels come from other heap memory. The port's own test `lzw_corrupt` relies on the over-read ending in an error. Same question 3.
4. **D/hip_decoder.cpp:405-409: a Deflate tile that decodes to too few bytes is accepted**, and the missing part is background (or, with a predictor, what differencing makes of it). LZW and uncompressed tiles raise an error. `decode_deflate` never looks at `out_size`. The default plugin has the same gap. Compare with `stored_size`, because a short last strip is valid.
5. **codespell fails, so upstream's pre-commit would fail**: `renderD ==> rendered`, C/jpeg/librocjpeg.cpp:81, 140, 145. c8b93f4 had one of them, `main` none; the "codespell clean" of round 6 was wrong for that file. CONTRIBUTING.md:94 says to extend `ignore-words-list` in `python/cucim/pyproject.toml`; with `renderd` added it passes.
6. **`test_cuslide2_rocm.py`: no test fails if rocJPEG is never used.** GPU pixels are only compared with an upper bound, which libjpeg-turbo meets. On a GPU with a decoder, assert that stderr has no "JPEG tiles are decoded on the CPU with libjpeg-turbo" for the 4:2:0, 4:4:4 and RGB files.
7. **README.md:191, `CUCIM_MAX_DECODER_THREADS`**: not "the number of CPU threads for a read". With a cache, a single read decodes one tile after another; so do JPEG tiles that rocJPEG refuses; and each group of 64 patches of a batch has its own set of threads.
8. **D/hip_decoder.cpp:564-578: GPU memory is kept per directory and device until the image is closed.** Measured: 8 open 4096x4096 JPEG images keep 446 MiB, 56 MiB each; the default plugin keeps 2 MiB. A data loader with hundreds of open slides can run out of memory. At least say so in the README.

### The points the review was asked to check

- **The two failures with `ENABLE_CUSLIDE2=1` would fail on CUDA too** (read, not run). `test_load_rgba_image_metadata` wants shape `[32, 32, 4]` for a one-channel file, but CUDA's `num_channels` is nvImageCodec's plane count (`nvimgcodec_tiff_parser.cpp:827`) and nothing in cuslide2 expands to RGBA. `test_load_slow_path_warning` wants a message that only the default plugin's source contains (C/tiff/ifd.cpp:327). Upstream's `ci/` never sets `ENABLE_CUSLIDE2`.
- **The double delete is upstream's and CUDA has it.** `tiff.cpp` with the `#ifdef` block taken out, which is upstream's text, was built with ASan and a file opened through a `shared_ptr` on the CPU only: "attempting double-free" in `~TIFF`, called from the handle's deleter. With the block: clean. The plugin itself does not hit it, because `parser_open` moves the handle out of the object first; `TIFF::open` and `cuslide2_tests` do. HIP-only is correct but needlessly narrow: without the guard it is right for `parser_open`, `parser_close` and the constructor's error path as well.
- **Speed of JPEG batches**: the porter's explanation is right, now measured. 256 patches on the tile grid: cuslide2 50 ms, cuslide 48 ms. At random places, batches of 64: 137 ms against 52 ms, with 669 tile decodes instead of 256. `batch_size=256` does not help (149 ms), because `NvImageCodecProcessor` splits batches into groups of 64.
- **Installed wheel**: tested, see below. The fleet guard allowed the installs, since the venvs are inside `$FLEET_VENV`.
- **Pre-commit**: ruff 0.16.3 check and format, shellcheck and whitespace clean; codespell 2.4.3 see finding 5. The command in bf73790's Test Plan (README.md only) was run and passes, so that line can stay. The config has no clang-format hook. clang-format 23.1.8 with the repository's style would change 45 diff lines in `hip_decoder.cpp`, 7 in `hip_tiff_parser.cpp` and none in the other new code; `tiff.cpp` has the same 201 as upstream's version. Not a finding. The copyright hook was not run.

### Results (MI300X, ROCm 10.2.0 wheels, CuPy 14.2.0 ROCm wheel, Python 3.12.3; everything built from a clean clone at 64ddce3)

| check | result |
|---|---|
| `./run build_local all release`, HIP, all targets, and the wheel | rc 0; cuslide2 has 25 targets, RUNPATH `$ORIGIN:$ORIGIN/../../_rocm_sdk_core/lib`, no undefined nvimgcodec symbol; `libnvimgcodec` occurs only in an error text |
| README install, new venv | rc 0, `pip check` clean |
| installed wheel, reader tests, default plugin | 275 passed, 2 skipped (no openslide there; upstream gh-626), 0 failed |
| installed wheel, the same with `ENABLE_CUSLIDE2=1` | 273 passed, 2 skipped, the 2 failures above |
| source tree, reader tests, default plugin | 276 passed, 1 skipped, 0 failed |
| source tree, `ENABLE_CUSLIDE2=1` without the two cuslide2 files | 183 passed, 1 skipped, the same 2 failed (the porter counted 172 passed; the 11 more were not traced) |
| `cuslide2_tests` | rc 1: 4 of 5 cases, 1439 of 1440 assertions; private `philips_tiff_000.tif` |
| `cuslide_tests` | rc 1: 2 of 3 cases, 1252 of 1253 assertions; same file |
| `cucim_tests` | rc 1: 19 of 20 cases, 1174 of 1175 assertions; same file |
| skimage, core, tests/unit/core, source tree, `GPU_PINNED_MIN_XFER_SIZE=100000` | 17505 passed, 0 failed, 245 skipped |
| no JPEG rings (`noring.so`), installed wheel, both plugins | one warning, pixels of the CPU path, rc 0 |
| `LIBVA_DRIVER_NAME=radeonsi`, both plugins | RuntimeError with `ROCJPEG_STATUS_NOT_INITIALIZED`, rc 0 |
| ASan and UBSan, CPU path, 32 valid files | clean |
| the same, 74520 files with a few changed bytes | 304 stops: 112 LZW (finding 3), 23 JPEG 2000 (finding 2), the other 158 exceeded ASan's allocation limit or the time limit, and 11 were rejected as too large an allocation; those looked at declare a huge tile (finding 1). No invalid access in the new files themselves |
| `jargon.py --port cucim`, titles, trailers, ASCII | clean; branch not behind `main` |

The test runs above all had `GPU_PINNED_MIN_XFER_SIZE=100000` set.

**Pixels**, own 1100x1000 images with noise, installed wheel; largest difference for the whole image, an inner region and 40 patches in batches:

| file | cuslide2 CPU to source | cuslide2 GPU to CPU | CPU, cuslide2 to cuslide | GPU, cuslide2 to cuslide |
|---|---|---|---|---|
| uncompressed, LZW, LZW with predictor, Deflate, JPEG 2000 (33005) | 0 | 0, 0, 0 | 0, 0, 0 | not supported by cuslide |
| JPEG 4:2:0 | lossy | 8, 7, 8 | 0, 0, 0 | 0, 0, 0 |
| JPEG 4:4:4 | lossy | 3, 3, 3 | 0, 0, 0 | 0, 0, 0 |
| JPEG RGB | lossy | 1, 1, 1 | 0, 0, 0 | 0, 0, 0 |

No fallback warning appeared for JPEG, so rocJPEG decoded it. 8 is more than the porter's 6 for 4:2:0 because these images have more noise; the default plugin gives the same pixels.

### Squash list (commit messages only)

The porter's list stands, except that bf73790 may keep its codespell line. The ASan result can go into cd61701's message if the guard is removed.

### Owed

- The CUDA check with a real nvcc at 64ddce3, running on mi355 in parallel; its result was not seen here. The CUDA side was only read here and looked unchanged.
- A real Aperio and a real Philips slide; only synthetic files were read.
- Unchanged: a GPU without a JPEG decoder (gfx1034), the gfx1100 runs, a manylinux_2_28 build of the wheel, Python 3.13 and 3.14.

### Commands

Build, install and suites as in "Porter round 7 (cuslide2)" and the README. For ASan, the host sources of the plugin were compiled again with the commands in `compile_commands.json` plus `-fsanitize=address,undefined -g -O1`, and linked with the libraries in `link.txt` of `cuslide2_tests`. Programs, with `ASAN_OPTIONS=detect_leaks=0:protect_shadow_gap=0`:

    // double delete: argv[1] is any TIFF file
    { auto t = std::make_shared<cuslide::tiff::TIFF>(argv[1], O_RDONLY); t->construct_ifds(); }

    // damaged files: every directory, whole image, CPU
    TiffFileParser p(file); uint8_t* out = nullptr; const IfdInfo& i = p.get_ifd(0);
    decode_ifd_region_nvimgcodec(i, nullptr, 0, 0, i.width, i.height, out, cucim::io::Device("cpu"));

Always cap memory (`ulimit -v`, or `max_allocation_size_mb` for ASan) when reading damaged files with cuslide2 before finding 1 is fixed. Tile size of finding 1:

    tifffile.imwrite(f, np.zeros((300, 420, 3), np.uint8), photometric="rgb", tile=(128, 128), compression="lzw")
    with tifffile.TiffFile(f, mode="r+") as t: t.pages[0].tags["TileWidth"].overwrite(16000000)
    # ulimit -v 60000000; ENABLE_CUSLIDE2=1 or 0; CuImage(f).read_region((0, 0), (64, 64))

### Questions for Jeff

1. **Apply the `~TIFF` double-delete fix to CUDA builds too?** Porter's question 1. Recommendation: yes, without the guard and without the `[ROCm]` prefix. ASan shows the double free with upstream's own code, and the change is right in every normal ownership path. It needs one mi355 compile.
2. **Speed up JPEG batches in cuslide2 before the first release?** Porter's question 2. Recommendation: no. It is only slow when patches share tiles (137 ms against 52 ms for 256 patches), the plugin is opt-in, and the default one is fast. The later fix is to keep decoded tiles between groups; a larger batch does not help.
3. **New: fix the two over-reads (findings 2 and 3) in the shared cuslide decoders, so that the default plugin and CUDA users get the fix too?** Both are upstream bugs on damaged files. Recommendation: yes, each in its own commit without the `[ROCm]` prefix; a HIP-only check in cuslide2 would leave the default plugin open.
4. **A TIFF with one bad tile size hangs `read_region(device="cuda")` of the default plugin (`cuda-read-hangs-on-bad-tile-size`). Fix it in the next porter round?** Unchanged. Recommendation: yes, in its own commit without the prefix.
5. **A patch across the image border keeps one unfilled row per empty tile on the GPU (`cuda-border-patch-unfilled-row`). Fix it in the next porter round?** Unchanged. Recommendation: yes, with a test against the CPU path.
6. **`rocJpegDestroy` crashes after a failed `rocJpegCreate` in ROCm 10.3.0rc1; `main` is fixed. Ask the rocJPEG team to take the fix into 10.3?** Unchanged. Recommendation: yes, while 10.3 is a release candidate; the draft comes to you first.
7. **rocJPEG returns `EXECUTION_FAILED` on a GPU without a JPEG decoder (`rocjpeg-no-decoder-wrong-status`). Prepare a bug report?** Unchanged. Recommendation: yes, after a repeat on the 10.4 nightly and a search for existing issues.

## CUDA 12.8 compile check at 64ddce3 (2026-12-23, linux-gfx950, no NVIDIA GPU)

Fork `moat-port` 64ddce3 (round 7, cuslide2) against upstream 529796fc, with c8b93f4 built again beside them, so round 7's own effect is measured. nvcc and NVRTC 12.8.93, GCC 13.3, Python 3.12.3, CuPy 14.3.0 (`cupy-cuda12x`), nvImageCodec 0.10.1.12. Run time: **`cuda-not-validated`** (no NVIDIA GPU; no kernel ran). Notes only: no state, lock or fork change.

**Result: no compile, link or packaging regression on CUDA. cuslide2's CUDA build is byte-identical to upstream's, both with nvImageCodec loaded at run time and linked directly. Round 7 changes no byte of any CUDA object, library or program. The wheels are still `cucim-cu12` and `cucim-cu13` with upstream's requirements, `import cucim` does not touch `LIBVA_DRIVER_NAME`, and the CUDA instructions in README and CONTRIBUTING are unchanged.**

This is the CUDA check that "Porter round 7" and "Review 6" list as owed. If a later round removes the `#ifdef` around the `~TIFF` fix, `tiff.cpp` changes for CUDA and cuslide2 needs this check again.

### cuslide2

| 529796fc / 64ddce3 | run-time-loaded (default) | directly linked (`WITH_DYNAMIC_NVIMGCODEC=OFF`) |
|---|---|---|
| compile commands | 168, same | 166, same |
| link lines | 38, same | 37, same |
| compiler and CMake warnings | same | same |
| objects | 138, all identical | 136, all identical |
| plugin, `cuslide2_tests`, `cuslide2_benchmarks` | identical | identical |
| sha256 of the plugin | `3ec8db391f2c95bc...` | `0118bdc42065a97c...` |
| NEEDED | no nvimgcodec | `libnvimgcodec.so.0`, with 17 undefined nvimgcodec symbols |
| installed files | 8, identical | 7, identical |

- c8b93f4 gives the same bytes in both variants. The plugin inside all six wheels (three commits, cu12 and cu13) has the first hash.
- `CUCIM_ENABLE_HIP` is in no compile command of cuslide2, not even as 0, so the `#ifdef` in `tiff.cpp` is off; `tiff.cpp.o` is identical although its text is 8 lines longer. None of the new `hip_*` files or `src/hip` is in a compile command.
- `test_nvimgcodec_version.cpp`, now added through `target_sources`, keeps its place in the link line.
- nvImageCodec for the direct variant is the PyPI wheel `nvidia-nvimgcodec-cu12` 0.10.1.12 (its metadata says Apache License 2.0), in its own venv; no NVIDIA installer was used. CMake found the library and headers through the Python interpreter, as upstream's `nvimgcodec.cmake` intends.
- Both variants load at both commits; only the direct one maps `libnvimgcodec.so.0` at load. `cuslide2_tests` without a GPU or sample files: 5 cases passed, 2 failed, 1 skipped, at both commits and in both variants, with the same output except for the random seed.

### Against the check at c8b93f4

| item | at 64ddce3 |
|---|---|
| objects, libraries, programs, installed files | all byte-identical to those of c8b93f4 |
| CMake warning about the unused `CUCIM_ENABLE_HIP` in cuslide2 | **Gone**; cuslide2 declares the option now. No new warning against upstream is left. |
| directly linked nvImageCodec variant was not built | **Built**, see above |
| `cufile_driver.cpp` when `cuFileDriverGetProperties` fails: cache sizes become 128 MiB, upstream leaves 0 | Unchanged, deliberate. Failure path only. |
| extra `convert<B>()` call in `cast()` changes instruction selection | Unchanged; see "Device code". |

### `./run`, changed in round 7

- `./run build_local all release` gives rc 0 at all three commits. At 64ddce3 the components were first built one by one, three plugins at once, and the literal command was then run on that tree.
- With a stand-in cmake that records its arguments: the 15 calls are those of c8b93f4, which are upstream's plus `-DCUCIM_ENABLE_HIP=OFF` in the 5 configure calls. Empty, `OFF`, `0`, `off`, `no`, `false` and `N` give the same calls as unset. `maybe` stops with rc 1. cuslide2 is copied to `clara/` as before.
- **Can CUDA behavior change?** Only for a user who sets `CUCIM_ENABLE_HIP`, or `CUCIM_HIP_ARCHITECTURES`, which adds a CMake variable that a CUDA build does not use. Upstream has neither.

### helper.h

The port replaces the text of `cpp/include/cucim/dynlib/helper.h`; the file is not deleted, and round 7 does not touch it. The outside consumer compiles with nvcc and prints `bad 0` at all three commits: `.cpp` and `.cu` in C++17 and C++20 with `-Wall -Wextra -Werror` for the host compiler, `.cu` in C++11 and C++14, and against the installed `include/`. A file that includes only `helper.h` and uses a macro of `defines.h` compiles too. `cucim_tests "[test_dynlib.cpp]"`: 3 cases, 24 assertions pass.

### Packaging

Wheels from `pip wheel python/cucim --no-deps --no-build-isolation`, for each commit with the real nvcc 12.8 and with a stand-in `nvcc` that reports 13.0. The cu13 wheels hold the binaries built with 12.8, so they test the name and metadata, not a CUDA 13 build.

| 529796fc / 64ddce3 | cu12 | cu13 |
|---|---|---|
| file name | same, `cucim_cu12-27.2.0-cp312-abi3-linux_x86_64.whl` | same, `cucim_cu13-27.2.0-cp312-abi3-linux_x86_64.whl` |
| METADATA headers, with every `Requires-Dist`, and WHEEL | same | same |
| CuPy requirement | `cupy-cuda12x[ctk]!=14.1.0,>=14.0.1` | `cupy-cuda13x[ctk]!=14.1.0,>=14.0.1` |
| nvImageCodec requirement | `nvidia-nvimgcodec-cu12[nvjpeg,nvjpeg2k,nvtiff]<0.11.0,>=0.10.0` | `nvidia-nvimgcodec-cu13[...]`, same range |
| 364 files | same list, no `rocm_version.txt` | same |

- The only METADATA change is the README text in the description: 54 lines added, none removed.
- `pyproject.toml`, `dependencies.yaml`, `ci/` and `conda/` do not differ from upstream.

**`LIBVA_DRIVER_NAME`.** The unpacked wheels were imported in a CuPy CUDA environment: variable unset without a `rocm_sdk` module, unset with a stand-in `rocm_sdk` on the path, and set to `radeonsi` with the stand-in. For the cu12 wheels of all three commits and the cu13 wheel of 64ddce3 the variable is the same before and after, in Python and in libc, no `putenv` call names it, and `rocm_sdk` is not imported. Control: the 64ddce3 wheel with a `rocm_version.txt` added and the stand-in present does set it, so the test can see a change. `test_rocm_setup.py` passes against the cu12 wheel (9 passed).

**Docs.** Against 529796fc, README.md has two added blocks: the ROCm section (38 lines) and, new in round 7, "cuslide2 on AMD GPUs" (16 lines), placed after upstream's cuslide2 text. CONTRIBUTING.md has one (33 lines). No line is changed or removed.

### C++ build

All three commits built at the same absolute path. The counts are for the default build; the direct variant is above.

| compared | upstream / 64ddce3 | c8b93f4 / 64ddce3 |
|---|---|---|
| compile commands, 1294 at upstream | `-DCUCIM_ENABLE_HIP=0` added to 33; new `test_dynlib.cpp` | same |
| compiler warnings | same | same |
| link lines, 299 | same, except `test_dynlib.cpp.o` in `cucim_tests` | same |
| objects | of 863, 860 identical; 1 new | all 864 identical |
| NEEDED, RUNPATH, SONAME, exported and undefined dynamic symbols | same | same; all 19 libraries and programs byte-identical |
| installed files (2652 in `install`, 36 for the plugins, 1 for the binding) | same lists; 5 differ | all identical |

- The 3 objects that differ from upstream are the same as at c8b93f4: `cucim_plugin.cpp` (the inlined error path of `helper.h`), `cufile_driver.cpp` (the default size, and line numbers), `ifd.cpp` of cuslide (line numbers). The 5 installed files: `helper.h`, `cucim-config.cmake`, `cucim-targets.cmake`, `libcucim.so`, `cucim.kit.cuslide`.
- A trap for the next check: configuring an existing build folder again drops 31 taskflow examples and tests from `compile_commands.json` (298 instead of 329 in libcucim). They are not built either way. A port tree configured once in an empty folder has upstream's 328 plus `test_dynlib.cpp`; that is the count in the table.
- cuFile: the stub, linked into a small program, makes the same lookups in the toolkit's libcufile in the same order, `cuFileDriverClose` among them.
- `cucim_tests` without a GPU or sample files: 13 passed and 4 failed cases at upstream, 16 and 4 at c8b93f4 and 64ddce3; the same 4 assertions fail. The Python binding loads at all three.

### Device code

No CMake target compiles a `.cu` file; CuPy compiles them at run time. **Under `python/`, round 7 changes only two test files**, so it cannot change device code. The kernels of upstream and 64ddce3 were compiled again with NVRTC, behind the same no-op stand-in for the CUDA runtime; test results under it mean nothing. **No kernel failed to compile, at either commit or target.**

| upstream / 64ddce3 | sm_80 | sm_90 |
|---|---|---|
| kernels recorded | 7796 / 7802 | 7742 / 7880 |
| failed to compile | 0 / 0 | 0 / 0 |
| paired | 7615 | 7565 |
| paired, device code really differs (one fresh NVRTC process per kernel) | 59 | 61 |

| source | pairs, sm_80 / sm_90 | device code |
|---|---|---|
| `pba_kernels_2d.h`, `pba_kernels_3d.h` | 4 and 2 / 4 and 2 | same |
| `_hessian_det_appx.cu`, `blob.cu` | 4 and 4 / 4 and 4 | same |
| `histogram_median.cu` | 96 / 96 | same |
| `histogram_rank.cu` | 20 / 18 | same |
| spline prefilter | 698 / 698 | same |
| regionprops intensity | 48 / 52 | same |
| separable filtering | 568 / 566 | some differ (`cast()`) |
| all kernels with `cast()`, separable included | 2669 / 2638 | 59 / 61 differ |

- As before, the `convert<B>()` call in `cast()` is the only cause: with `(B)a` put back, all 120 give upstream's code. The opcodes that differ are loads, stores, moves, integer arithmetic and branches, and `HFMA2.MMA` only in the form `-RZ, RZ, constant`, which loads a constant. Results should not change; speed was not measured.
- Kernels seen only at 64ddce3: 115 (sm_80) and 210 (sm_90) contain `cast()`; with upstream's text all but 2 (sm_80) give the same code. The others contain no port text that a CUDA compiler sees, except the regionprops type spelling, which made no difference in the 100 pairs.
- The counts move a little from check to check because tests stop early without a GPU. Both targets join the main run, which finished everywhere, and a rerun of the 39 test files that had unpaired kernels. At 64ddce3 the rerun was cut at 240 s, at 99%.

### Not covered

- Anything at run time: GPU decoding, nvImageCodec decoding through either variant, cuFile I/O, the nvJPEG hang, speed.
- A CUDA 13 compile, `CUCIM_STATIC_GDS=ON`, debug builds, GCC 14, and the `auditwheel` step of `ci/build_wheel.sh`.
- The direct variant uses the pip wheel's library; conda's `libnvimgcodec-dev`, which is found with `find_package`, was not tried.
- The anisotropic distance transform stops in CuPy's Thrust sort without a GPU; its raw kernels are in the PBA files above.

### Commands

As in the check at c8b93f4, once per commit, then the direct variant in the same tree, after `libcucim` is installed:

    python3.12 -m venv nvimg && nvimg/bin/python -m pip install 'nvidia-nvimgcodec-cu12>=0.10.0,<0.11.0'
    cd cpp/plugins/cucim.kit.cuslide2
    cmake -S $PWD -B $PWD/build-direct -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=TRUE -DWITH_DYNAMIC_NVIMGCODEC=OFF -DPython3_EXECUTABLE=<nvimg>/bin/python -DCUCIM_INSTALL_TESTS=ON -DCUCIM_INSTALL_BENCHMARKS=ON -DCMAKE_INSTALL_PREFIX=$PWD/install-direct
    cmake --build build-direct --target install -- -j 64
## gfx1100 checks at 64ddce3 (2026-12-23)

Host linux-gfx1100 (Radeon Pro W7800 48GB, warp 32, amdgpu 7.1.9, kernel 6.8.0-149), ROCm 10.2.0 wheels, CuPy 14.2.0 ROCm release wheel (`cupy-rocm-10-2`, by URL), Python 3.12.3, package versions as in round 2. Asked for by Jeff. Notes only: no state, lock or fork change, nothing pushed to the fork.

**Result: no gfx1100 defect found. The checks that rounds 3 to 7 list as owed on gfx1100 pass, and every number of round 2 is reproduced except its 13 failures, which did not come back.**

**`GPU_PINNED_MIN_XFER_SIZE=100000` was set for every GPU process**, because this host showed silent corruption on 2026-12-22 between about 23:35 and 00:10 UTC, most likely the KFD SVM race of `hip-d2h-pageable-copy-holes`. So nothing here says how the suites behave with default settings.

The head was c8b93f4 at the start and moved to 64ddce3 during the run. The suites ran at c8b93f4; no file of `cucim.skimage`, `cucim.core` or `tests/unit/core` differs between the two. Everything else was built and run at both.

### Results

| check | commit | result |
|---|---|---|
| `./run build_local all release`, HIP, `CUCIM_HIP_ARCHITECTURES=gfx1100` | both | rc 0; `cuslide` (both) and `cuslide2` (64ddce3) hold gfx1100 code only |
| `cucim.skimage`, `cucim.core`, `tests/unit/core`, 24 workers | c8b93f4 | 17505 passed, 0 failed, 245 skipped; same totals as gfx942 |
| `tests` without `unit/core`, serial, nothing else of this job on the GPU | c8b93f4 | 193 passed, 19 skipped, rc 0 |
| the same | 64ddce3 | 284 passed, 4 skipped, rc 0 |
| of these: `test_rocjpeg_decoding.py`, `test_cuslide2_rocm.py`, `test_cuslide2_plugin.py` | 64ddce3 | 21, 76 and 15 passed |
| `tests/unit/clara` and `tests/unit/test_*.py` with `ENABLE_CUSLIDE2=1`, without the two cuslide2 files | 64ddce3 | 183 passed, 1 skipped, 2 failed: the two tests that "Porter round 7" explains |
| `cucim_tests` | both | rc 1: 19 of 20 cases, 1174 of 1175 assertions; private `philips_tiff_000.tif` |
| `cuslide_tests` | both | rc 1: 2 of 3 cases, 1252 of 1253 assertions; same file |
| `cuslide2_tests` | 64ddce3 | rc 1: 4 of 5 cases, 1439 of 1440 assertions; same file |

### Round 3's new tests

- **int64 clamp:** 64 passed. `test_ndimage_cache.py`: 19 passed, 10 skipped (CUDA only); HIP reports a wall clock of 100000 kHz here too.
- **Read hang:** the seven patch lists of `test_patches_that_share_tiles` pass, each in its child process with a 60 s limit; the slowest took 1.2 s.
- **Decoder memory:** the test passes. Peak for one 256x256 patch, tiles of 256, 512, 2048 and 4096: 282, 286, 330 and 474 MiB in a fresh process (c8b93f4, two equal runs). After one small GPU operation it is 134, 138, 182 and 324 MiB (326 at 64ddce3), so about 150 MiB is the first use of the GPU, not the decoder. gfx942 had 180, 136, 180 and 324.
- **GPU against CPU pixels**, tiles of 240 and 256, with and without shared tables; all repeated reads are equal, and both commits give the same numbers:

| tiles | largest difference | mean |
|---|---|---|
| RGB | 1 | 0.026 |
| 4:4:4 | 3 | 0.032 |
| 4:2:2 | 3 | 0.028 |
| 4:2:0 | 3 | 0.040 |

### rocJPEG on this GPU

Queried before the first decode: supported, 1 core, ROI decode, no hardware RGB conversion, 64x64 to 16384x16384. The raw capability words are those of round 2. The CPU fallback warning appeared only for the 48x48 file, so the other files were decoded by the hardware. No JPEG without scan data was fed to it.

### Against round 2

No job of this name has left a log on this host. The run compared here is the round 2 job (89e46bb), which overlapped the corruption window: its build and first suites ran from 23:29 to 23:57 UTC.

| number | round 2 | now |
|---|---|---|
| vendored | 3004 | 3068 (the 64 new int64 tests) |
| transform | 1239 | 1239 |
| filters, morphology | 9280 + 4 failed | 9284 |
| measure | 1646 + 5 failed | 1651 |
| feature, segmentation, restoration | 493 | 493 |
| rest, core | 1770 | 1770 |
| skipped, with reasons | 245 | the same |
| reader tests | 163, 19 skipped | 193, 19 skipped at c8b93f4; none of the 163 is missing or changed |
| `cuslide_tests` | 1252 of 1253 | the same |
| `cucim_tests` | 1150 of 1151 | 1174 of 1175 (3 new cases) |
| 2048x2048 photograph, GPU against CPU, 6 files x 2 regions | 3, 25, 36, 1, 3, 0 at most | all 12 rows equal, means included |

**Evidence about the corruption.** The only results that differ, other than added tests, are round 2's failures (9 cold, 4 warm). It had already tied them to host copies, and it had none with the variable. Nothing else in its numbers looks damaged. Its environment on disk is intact: 21943 files match the hashes in their packages' RECORD, `git fsck` of its fork clone reports nothing, and all 9907 cached kernels match their checksum (which covers damage after the write only). Its compiled libraries were not compared.

The host still has the conditions for the race: `pgmigrate_success` in `/proc/vmstat` rose by 7.5 million pages in 45 minutes of this run. The memory controller counts 0 corrected and 0 uncorrected errors since boot, which speaks against bad memory.

### The GPU was lost once during this run

The first pass of the suites ended in `hipErrorLaunchFailure` in all shards at about 04:46 UTC. Another job on another GPU of this host logged `HW Exception Error` at 04:46:33. Two GPUs in the same minute point to the host or driver, not to a cuCIM test, but the kernel log is not readable here and the cause is not known. About 5 minutes earlier this job had paused its own workers for some seconds (SIGSTOP) for the measurement below; a link is unlikely but not excluded. In the four shards that ran to the end, all 4741 failures and errors but one are that launch failure. The other is a pytest worker that died in `test_tvl1.py::test_3d_motion[float32]` after 59 launch failures of its own; that test passed in the second pass. Its file was then run alone four times: three passed (7.6, 34 and 49 s) and one hit a 60 s limit, in a slow spell. A new process could use the GPU at once. That pass was discarded, and all shards were run again from the start in new processes; the table has the second pass, which kept the kernels already compiled.

### The slow spells are memory

Round 2 could not explain them. During a spell plain Python arithmetic runs at normal speed, but copying a 64 MiB array reaches 0.04 to 0.14 GB/s and a random read takes 800 to 3200 ns. Outside a spell the same script gives 7 to 18 GB/s and 9 to 18 ns. With all 24 workers of this job paused the copy rate stayed at 0.12 GB/s, so this job was not the cause. What uses or slows the memory was not found.

### Commands

As in "Porter round 7", with these differences:

    export GPU_PINNED_MIN_XFER_SIZE=100000 MAX_JOBS=8 CUCIM_HIP_ARCHITECTURES=gfx1100
    export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=submodule.fetchJobs GIT_CONFIG_VALUE_0=8      # Boost's submodules in parallel

Started from `cuslide/build-release/lib`, as "Porter round 5" says, `cucim_tests` ends its one failing case with `Dependent library 'cucim.kit.cumed@27.02.00.so' cannot be loaded!`, which hides the missing slide. From a folder with links to all plugins, and ROCm's `lib` on `LD_LIBRARY_PATH`, it names the slide.

### Not covered

Default settings, the installed wheel, a runtime-only ROCm environment (this one has `rocm[devel]`, so the VA-API driver name of the 10.2 runtime wheel was not exercised), a second GPU, real Aperio or Philips slides.

## Porter round 8 (2026-12-23, linux-gfx942, fork 5c4597d)

Answers "Review 6", findings 1 to 8. Eight commits on 64ddce3, no history rewritten. No file of the shared cuslide decoders was changed, nor the two upstream loader issues or the `~TIFF` guard. The state is `delta-ported`; the work lock is released.

| finding | commit | change |
|---|---|---|
| 1 | dadd960 | the CPU path uses `checked_tile_size` (2 GiB) for tiles and `checked_raster_size` (16 GiB) for strips, the limits of the default plugin; OverflowError |
| 2 | b28bd5c | the JPEG 2000 header must name three unsigned 8-bit components, without subsampling unless the tile is converted from YCbCr |
| 3 | 3327b31 | 8 bytes of 0xFF behind the LZW data stop the shared decoder |
| 4 | 7405baa | libdeflate is called directly and the size is compared with `stored_size`; `deflate.cpp` leaves cuslide2's HIP source list, because nothing uses it any more |
| 8 | 0711073 | a decoder with more than 1 MiB of tiles is freed after the read; README |
| 6 | effd9b1 | test that no JPEG file falls back to the CPU |
| 7 | de90073 | README on `CUCIM_MAX_DECODER_THREADS` |
| 5 | 5c4597d | `renderd` in codespell's `ignore-words-list` |

### Whose defect, and is cuslide2 covered while the shared decoder is unfixed

| finding | the defect is in | cuslide2 on ROCm | default plugin (also CUDA users) |
|---|---|---|---|
| 1 tile size | the port | fixed | never had it |
| 2 JPEG 2000 | upstream, `color_conversion.cpp`; the port called it without a check | fully covered: such a tile never reaches the shared code | **open**: the subsampled test file ends the process with SIGSEGV; 12-bit samples are cut silently |
| 3 LZW | upstream, `lzw_libtiff.cpp` | no read outside of the buffer any more; one gap, see below | **open**: the test file is "decoded", its last 64 bytes come from behind the buffer |
| 4 Deflate | upstream, `deflate.cpp` ignores `out_size` | fully covered: that function is no longer used | **open**: the short file is "decoded" |

The default plugin column was run with the test files of this round (33005, LZW and Deflate, CPU).

**Why 8 bytes are enough for LZW.** A code of only ones is above every entry of the table at each code width, so its length is 0 and the decoder fails. The exception is entry 4095 of a full table; the next code then fails with "Corrupted LZW table". Right after a clear code any code above 256 fails. So at most a partial code, a clear or last-entry code and one more are read past the end, 36 bits.

**The gap for LZW.** If the data ends inside a code, its missing bits are read as ones. If that code exists and completes the tile, the last pixels are wrong without an error. They come from the tile's own table, not from other memory. Only a check in the shared decoder can close this (question 1).

### Tests

Each new case in `test_bad_files_raise` reads a crafted file on the CPU and for the GPU, with and without a cache, single and in batches. With the plugin of 64ddce3 all six fail; now they pass:

| case | 64ddce3 |
|---|---|
| `lzw_huge_tile` (6 GB tile), `huge_strip` (19 GB strip) | no size error |
| `jpeg2000_subsampled` | SIGSEGV |
| `jpeg2000_12_bit`, `lzw_short`, `deflate_short` | "decoded" |

- `lzw_short` sets `MALLOC_MMAP_THRESHOLD_`, so that glibc puts zeros behind the data; without that the old result depends on the heap.
- `test_open_images_keep_little_gpu_memory`: 199.5 MiB for each image at 64ddce3, limit 64. The driver reports the whole GPU, so other processes shift the value (90.5 with a second suite running); hence the large tiles.
- `test_jpeg_tiles_are_decoded_on_the_gpu`: a build whose `lacks_jpeg_decoder` always returns true fails it, and passes all 26 pixel comparisons. With `noring.so` it is skipped, because rocJPEG itself then finds no decoder.

### GPU memory and speed (finding 8)

| | 64ddce3 | 5c4597d |
|---|---|---|
| kept for each open 4096x4096 image, 256x256 tiles, after a whole read | 55.8 MiB | 0.2 MiB |
| whole image, GPU, best of 3, three runs | 30.8 to 40.0 ms | 38.7 to 44.3 ms |
| one 256x256 patch | 0.77 to 0.90 ms | 0.73 to 0.88 ms |
| 256 random patches, batches of 64 | 123 to 133 ms | 124 to 144 ms |

The host is shared and the runs scatter by as much as they differ, so a cost of a few milliseconds for each large read is possible.

### Results (MI300X, ROCm 10.2.0 wheels, CuPy 14.2.0 ROCm wheel, Python 3.12.3, source tree, `GPU_PINNED_MIN_XFER_SIZE=100000` exported)

| check | result |
|---|---|
| `./run build_local all release`, HIP, all 25 ROCm 10.2 Linux targets, and the wheel, at 5c4597d | rc 0; 25 targets in cuslide2, RUNPATH unchanged, no undefined nvimgcodec symbol |
| `hip_decoder.cpp` of each code commit | compiles on its own; the full build ran for the last one |
| `test_cuslide2_rocm.py` | 84 passed (76 before, 8 new) |
| reader tests, default plugin | 284 passed, 1 skipped (upstream gh-626), 0 failed |
| reader tests, `ENABLE_CUSLIDE2=1`, without the two cuslide2 files | 183 passed, 1 skipped, 2 failed: `test_load_rgba_image_metadata`, `test_load_slow_path_warning`, as in "Review 6" |
| `cuslide2_tests` | rc 1: 4 of 5 cases, 1439 of 1440 assertions; private `philips_tiff_000.tif` |
| `cuslide_tests` | rc 1: 2 of 3 cases, 1252 of 1253 assertions; same file |
| `cucim_tests` | rc 1: 19 of 20 cases, 1174 of 1175 assertions; same file |
| skimage, core, tests/unit/core | 17505 passed, 0 failed, 245 skipped |
| ASan and UBSan, CPU path, the 304 files that stopped in "Review 6" | 304 of 304 end normally |
| the same, 85440 newly damaged files | 0 stops |
| the same, valid files | same pixel sums as 64ddce3 |
| ruff 0.16.3 check and format, codespell 2.4.3, whitespace, on all files of the branch | clean |
| `jargon.py --port cucim`, titles, trailers, ASCII | clean |

- The two ASan runs over damaged files had `CUCIM_MAX_TILE_BYTES` and `CUCIM_MAX_RASTER_BYTES` at 256 MiB, so that large but permitted tiles do not hit ASan's own limit. They used a build from the review job's tree with this round's `hip_decoder.cpp`, which was read there and not changed.
- ruff must run with `--force-exclude`, as pre-commit does. Without it, it also reports files that `pyproject.toml` excludes.
- Upstream has no sign-off rule; one contributor signs off, and the branch has no sign-offs, as before.
- **Not run**: the installed wheel, the copyright hook, PyTorch in one process, any other GPU than the MI300X.

### Commands

As in "Porter round 7 (cuslide2)", plus:

    cd python/cucim
    PYTHONPATH=src python -m pytest -q tests/unit/clara/test_cuslide2_rocm.py -k "huge or jpeg2000 or lzw or deflate or memory or decoded_on_the_gpu"
    ruff check --force-exclude --config python/cucim/pyproject.toml <files>; ruff format --force-exclude --check <files>      # from the top folder

After a full build, `./run build_local all release` again takes 24 s if only `hip_decoder.cpp` changed. The fleet guard refuses a `git push` whose command contains shell variables; write the path out.

### What the review must check

- **mi355 CUDA check: not owed again.** No file that a CUDA build compiles changed. `cucim.kit.cuslide2/CMakeLists.txt` did, by one line inside `if (CUCIM_ENABLE_HIP)`; `pyproject.toml` only for codespell. The result at 64ddce3 (byte-identical to upstream) should therefore stand; this was read, not compiled.
- The strip limit is new. A strip of more than 16 GiB now raises an error on the CPU path; the default plugin has the same limit, and `CUCIM_MAX_RASTER_BYTES` raises it.
- A tile of up to 2 GiB is still allocated by each decoding thread (at most 8 by default), also for a damaged file. The default plugin has the same limit for each tile.
- JPEG 2000 tiles with signed samples are now rejected; before, negative values were cut to 8 bits.
- An error in a Deflate stream now says "Failed to decode TIFF tile N" and no longer gives libdeflate's reason.
- Unchanged and still open: a real Aperio and a real Philips slide, a GPU without a JPEG decoder (gfx1034), the gfx1100 runs, a manylinux_2_28 build, Python 3.13 and 3.14.

### Squash list, in addition to the earlier ones

dadd960, b28bd5c, 3327b31, 7405baa and 0711073 fold into 81fcd21 and cc4b111, their README part and de90073 into bf73790; effd9b1 into cc4b111; 5c4597d into the commit that adds `librocjpeg.cpp`.

### Questions for Jeff

1. **Three upstream decoders accept or over-read damaged tiles (JPEG 2000 with subsampled chroma, cut-off LZW, short Deflate). Fix them in the shared cuslide code, for the default plugin and CUDA users too?** cuslide2 on ROCm is protected now, but the default plugin crashes on the first and returns wrong pixels for the other two. Recommendation: yes, three commits without the `[ROCm]` prefix, each with this round's test file. The guards in cuslide2 for LZW and Deflate can then go. It needs one mi355 compile.
2. **Apply the `~TIFF` double-delete fix to CUDA builds too?** Unchanged. Recommendation: yes, without the guard and the prefix, in the same mi355 compile.
3. **Speed up JPEG batches in cuslide2 before the first release?** Unchanged. Recommendation: no; the plugin is opt-in and the default one is fast.
4. **A TIFF with one bad tile size hangs `read_region(device="cuda")` of the default plugin (`cuda-read-hangs-on-bad-tile-size`). Fix it in the next porter round?** Unchanged. Recommendation: yes, in its own commit without the prefix.
5. **A patch across the image border keeps one unfilled row per empty tile on the GPU (`cuda-border-patch-unfilled-row`). Fix it in the next porter round?** Unchanged. Recommendation: yes, with a test against the CPU path.
6. **`rocJpegDestroy` crashes after a failed `rocJpegCreate` in ROCm 10.3.0rc1; `main` is fixed. Ask the rocJPEG team to take the fix into 10.3?** Unchanged. Recommendation: yes, while 10.3 is a release candidate; the draft comes to you first.
7. **rocJPEG returns `EXECUTION_FAILED` on a GPU without a JPEG decoder (`rocjpeg-no-decoder-wrong-status`). Prepare a bug report?** Unchanged. Recommendation: yes, after a repeat on the 10.4 nightly and a search for existing issues.

## Review 7 2026-12-23 (linux-gfx942, fork 5c4597d)

Verdict: `changes-requested`, for findings 1 and 2. Both come from 0711073, the fix for the GPU memory of open images. Range 64ddce3..5c4597d, eight commits, 5 files. A child agent tried to refute each finding and refuted none. Nothing was pushed to the fork.

The hardening itself holds: 404 damaged files made for this review give 84 sanitizer reports in cuslide2 at 64ddce3 and none at 5c4597d.

Finding 1 is a judgment call. No pixels are wrong, and even the slow reads are about as fast as those of the default plugin. It is sent back because this round caused it, it affects valid files with common sizes, a small change removes it, and a validation at 5c4597d would have to be repeated.

D is `cpp/plugins/cucim.kit.cuslide2/src/cuslide/nvimgcodec`, C is `cpp/plugins/cucim.kit.cuslide/src/cuslide`.

### To fix

1. **D/hip_decoder.cpp:57 and :648: single GPU patches take 2 to 3.5 times as long as before if their tiles need more than 1 MiB.** The decoder is then freed after each read and created again for the next. Nine 256x256 tiles, or two of 512x512, are enough. Milliseconds for one patch at a random place, 4096x4096 JPEG 4:2:0, one image kept open, median of 5 x 40 reads, two runs:

   | tile, patch | 64ddce3 | 5c4597d | 5c4597d with a limit of 16 MiB | default plugin |
   |---|---|---|---|---|
   | 256, 256 | 0.93, 0.90 | 0.92, 0.88 | 0.77, 0.92 | 4.75 |
   | 256, 512 | 1.73, 1.72 | **5.24, 5.17** | 1.38, 1.73 | 6.01 |
   | 256, 1024 | 5.04, 4.35 | 8.49, 8.31 | 3.56, 4.57 | 9.05 |
   | 512, 256 | 1.49, 1.49 | **4.97, 4.99** | 1.44, 1.51 | 5.58 |
   | 512, 512 | 2.10, 2.11 | 5.86, 5.88 | 1.99, 2.14 | 6.20 |
   | 1024, 256 | 4.21, 4.23 | 7.95, 7.98 | 5.36, 4.24 | 8.24 |
   | 1024, 512 | 5.06, 4.97 | 8.79, 8.67 | 4.85, 4.91 | 8.87 |

   The rocJPEG handle comes from a pool, so it is not the cause; which of the other parts (HIP stream, rocJPEG stream handles, two buffers) costs the time was not measured. Best fix: keep a few idle decoders for each device, shared by all images, instead of one in each directory of each image; that also removes finding 2. Smallest fix: raise the limit to 16 MiB (`test_open_images_keep_little_gpu_memory` still passes), at the price of up to about 32 MiB of buffers for each level read.
2. **README.md:191: "Each open image keeps up to about 2 MB of GPU memory" is wrong.** Measured 8.2 MiB after one 256x256 patch and 32 MiB after a patch from each of four levels, the same as at 64ddce3. Each level has its own decoder, and an idle decoder also keeps a rocJPEG handle and a HIP stream, 4 MiB each as measured. 100 open slides with four levels read take about 3 GB. State the amount for each level, or fix it with the shared decoders. The memory test reads one level with large tiles and has a limit of 64 MiB, so it cannot notice this; add a case with several levels and small tiles.

### CUDA

No CUDA check is owed. The changed line of `cucim.kit.cuslide2/CMakeLists.txt` is inside `if (CUCIM_ENABLE_HIP)`, and `hip_decoder.cpp` is listed only there. `pyproject.toml` changes only codespell's word list. Read from the diff, not compiled. If the next round changes a shared cuslide file, a check is owed again.

### The points the review was asked to check

- **New tests at 64ddce3**: the six new cases of `test_bad_files_raise` and the memory test fail with the plugin of 64ddce3 and pass at 5c4597d. The existing case `lzw_corrupt` also fails there, because the test now sets `MALLOC_MMAP_THRESHOLD_`.
- **rocJPEG never used**: with a build whose `lacks_jpeg_decoder` always returns true, `test_jpeg_tiles_are_decoded_on_the_gpu` fails and the 26 pixel tests pass.
- **LZW padding**: 239562 cut-off streams, two thirds of them with a nearly full table, in a buffer that ends at an unmapped page: no read behind the 8 bytes. With 3 bytes the same program crashes.
- **The known LZW gap is real but small**: an LZW tile without its last 3 or 5 bytes is accepted with one wrong pixel, the last of the tile.
- **A JPEG 2000 header that declares smaller internal tiles than the data has** is still decoded, with empty parts and without an error. OpenJPEG accepts it, no memory is misused, and the default plugin does the same.

### Damaged files

404 files: truncated tiles of every codec, wrong tile, image and strip sizes, byte counts and offsets, wrong compression tags, 19 kinds of changed JPEG 2000 headers with three tags each, LZW streams with full tables, cut codes or without clear codes, and damaged Deflate streams. Each is opened and read as a region, as a whole and in batches, through Python. ASan runs used plugins rebuilt with `-fsanitize=address,undefined`. Damaged JPEG data was read on the CPU only.

| plugin | crashes | sanitizer reports |
|---|---|---|
| cuslide2 at 64ddce3, CPU | 21 SIGSEGV | 84 files |
| cuslide2 at 5c4597d, CPU | 0 | 0 |
| cuslide2 at 5c4597d, GPU, 383 files | 0, same result as on the CPU for each file but the valid JPEG, which was not compared | not run |
| default plugin, CPU | 41 SIGSEGV, 81 aborts | 85 files |

What remains in the default plugin. All of it is upstream code that the port did not change, so CUDA users should have it too (read, not run there):

| problem | where | id |
|---|---|---|
| **a valid Deflate file with a predictor crashes when it is opened** (new) | C/tiff/ifd.cpp:86 | `cuslide-deflate-predictor-open-crash` |
| in a batch, a damaged Deflate or JPEG 2000 tile aborts the process instead of raising an error (new) | exception leaves the worker thread | `cuslide-batch-decode-error-aborts` |
| a strip table that does not fit the image: over-read when the file is opened (new) | C/tiff/ifd.cpp:115-122 | `cuslide-strip-table-read-past-end` |
| JPEG 2000 with subsampled chroma, tag 33005: over-read, often SIGSEGV | `fast_image_to_rgb` | `cuslide-jpeg2000-subsampled-rgb-read-past-end` |
| LZW: over-read, and wrong pixels without an error, because the result of `decode_lzw` is ignored | `LZWDecode` | `cuslide-lzw-read-past-end` |
| short Deflate tile accepted | `decode_deflate` | `cuslide-deflate-short-tile-accepted` |

### Results (MI300X, ROCm 10.2.0 wheels, CuPy 14.2.0 ROCm wheel, Python 3.12.3, clean clone at 5c4597d, `GPU_PINNED_MIN_XFER_SIZE=100000` exported for the Python suites)

| check | result |
|---|---|
| `./run build_local all release`, HIP, all ROCm 10.2 Linux targets, and the wheel | rc 0; the wheel was not installed or tested |
| `test_cuslide2_rocm.py` | 84 passed |
| the other reader tests, default plugin | 200 passed, 1 skipped, 0 failed |
| reader tests, `ENABLE_CUSLIDE2=1`, without the two cuslide2 files | 183 passed, 1 skipped, 2 failed: `test_load_rgba_image_metadata`, `test_load_slow_path_warning`, as in "Review 6" |
| skimage, core, tests/unit/core | 17505 passed, 0 failed, 245 skipped |
| `cuslide2_tests`, `cuslide_tests`, `cucim_tests` | rc 1 each: 1439 of 1440, 1252 of 1253 and 1174 of 1175 assertions; the private `philips_tiff_000.tif` is missing |
| ruff 0.16.3 check and format, codespell 2.4.3 on the files of the branch | clean |
| `jargon.py --port cucim`, title lengths, trailers, ASCII | clean; branch not behind `main` |

Larger batches, 1024 random 256x256 patches, 64ddce3 against 5c4597d, range of three alternating runs; whole image, the same:

| tile size | batches of 64 | batches of 256 | whole image |
|---|---|---|---|
| 256 | 455-533 / 519-562 ms | 422-522 / 553-560 ms | 33-43 / 42-47 ms |
| 512 | 377-389 / 410-423 ms | 404-420 / 417-437 ms | 21-22 / 25 ms |
| 1024 | 404-427 / 455-481 ms | 427-441 / 449-473 ms | 23-24 / 27-28 ms |

So batches and whole images are up to about 15 to 20 % slower. After a whole read an open image with 256x256 tiles keeps 0 MiB more, against 54.5 before.

### Squash list, in addition to the porter's

- 0711073: "The time for whole images, single patches and batches does not change measurably" is not true (finding 1).

### Commands

The suites are as in "Porter round 8". For the sanitizer builds, the plugin's host sources were compiled again with their commands from `compile_commands.json` plus `-fsanitize=address,undefined -g -O1` and linked as in `link.txt`. Python then runs with `LD_PRELOAD` set to libasan and libstdc++, `ASAN_OPTIONS=detect_leaks=0:protect_shadow_gap=0`, and `CUCIM_PLUGINS=<the .so>`, which also selects the plugin of another commit. Do not set `ulimit -v` for GPU reads: HIP copies then fail with "invalid argument".

    # finding 1: one patch; P and T as in the table
    i = CuImage("jpeg_T.tif"); loc = np.random.default_rng(7).integers(0, 4096 - P, (40, 2))
    for l in loc: i.read_region(tuple(int(v) for v in l), (P, P), device="cuda")
    # finding 2: cupy.cuda.runtime.memGetInfo() before and after 32 open images, one patch read from each level
    # crash of the default plugin with a valid file
    tifffile.imwrite("x.tif", rgb_uint8, photometric="rgb", tile=(128, 128), compression="adobe_deflate", predictor=True); CuImage("x.tif")

### Questions for Jeff

1. **The default plugin crashes when it opens a valid Deflate TIFF that uses a predictor. Fix it in the next porter round?** New; upstream code, so CUDA users should be affected too. Recommendation: yes, in its own commit without the `[ROCm]` prefix and with a test. This is the most urgent of the upstream defects, because the file is not damaged.
2. **Fix the shared cuslide decoders for damaged files (JPEG 2000 with subsampled chroma, cut-off LZW, short Deflate), for the default plugin and CUDA users too?** The porter's question 1. Recommendation: yes, one commit each without the prefix. It needs one mi355 compile, shared with question 1.
3. **Two more upstream defects with damaged files: a batch read aborts the process instead of raising an error, and a wrong strip table is read past its end. Fix them in the same round?** New. Recommendation: yes, otherwise the checks from question 2 would raise errors that still abort batch reads.
4. **Apply the `~TIFF` double-delete fix to CUDA builds too?** Unchanged. Recommendation: yes, without the guard and the prefix, in the same mi355 compile.
5. **Speed up JPEG batches in cuslide2 before the first release?** Unchanged; separate from finding 1. Recommendation: no, the plugin is opt-in and the default one is fast.
6. **A TIFF with one bad tile size hangs `read_region(device="cuda")` of the default plugin (`cuda-read-hangs-on-bad-tile-size`). Fix it in the next porter round?** Unchanged. Recommendation: yes, in its own commit without the prefix.
7. **A patch across the image border keeps one unfilled row per empty tile on the GPU (`cuda-border-patch-unfilled-row`). Fix it in the next porter round?** Unchanged. Recommendation: yes, with a test against the CPU path.
8. **`rocJpegDestroy` crashes after a failed `rocJpegCreate` in ROCm 10.3.0rc1; `main` is fixed. Ask the rocJPEG team to take the fix into 10.3?** Unchanged. Recommendation: yes, while 10.3 is a release candidate; the draft comes to you first.
9. **rocJPEG returns `EXECUTION_FAILED` on a GPU without a JPEG decoder (`rocjpeg-no-decoder-wrong-status`). Prepare a bug report?** Unchanged. Recommendation: yes, after a repeat on the 10.4 nightly and a search for existing issues.

## Porter round 9 (2026-12-23, linux-gfx942, fork 34975c3)

Answers "Review 7", findings 1 and 2, with one commit on 5c4597d; no history rewritten. The round-8 hardening and its tests are unchanged, except for how the memory test measures. No shared cuslide decoder and none of the open upstream issues was touched. The state is `delta-ported`; the work lock is released.

### Cause and change

Median microseconds of the parts of a decoder (`cost.py` below): HIP stream create 2327 and destroy 1020; allocate 2 MiB 35 and free it 166; rocJPEG stream handle 4 and 1. So the lost 3.3 to 4 ms are almost only the HIP stream, not the buffers whose size decided about it.

| finding | change |
|---|---|
| 1 | idle decoders are in one pool for each GPU, shared by all images and levels. They always keep the HIP stream and the rocJPEG handle, and their buffers up to 16 MiB in total; larger buffers are freed after the read |
| 2 | follows from the pool: an open image keeps nothing. README.md:191 now states what an idle decoder keeps |

A higher limit alone (the review's 16 MiB column) was not used: it restores the speed, but leaves a decoder in each level of each image, 8 MiB plus buffers.

`RocJpegDecoder` gets `reset()`, `free_buffer()` and `buffer_size()`. The default plugin compiles this file too, but it only runs `reset()` once, from the constructor.

### Speed

GPU otherwise idle, two alternating runs. One patch at a random place, one image kept open, ms, median of 5 x 40 reads (the review's `patch.py`, plus 512/1024):

| tile, patch | 64ddce3 | 5c4597d | 34975c3 | default plugin |
|---|---|---|---|---|
| 256, 256 | 0.91, 0.91 | 0.88, 0.89 | 0.74, 0.89 | 4.92 |
| 256, 512 | 1.70, 1.70 | 5.14, 5.19 | 1.62, 1.63 | 6.06 |
| 256, 1024 | 4.42, 4.44 | 8.36, 8.50 | 4.21, 4.27 | 9.46 |
| 512, 256 | 1.48, 1.51 | 5.00, 4.87 | 1.39, 1.44 | 5.65 |
| 512, 512 | 2.05, 2.08 | 5.99, 5.75 | 1.96, 1.98 | 6.29 |
| 512, 1024 | 3.73, 3.92 | 7.55, 7.52 | 3.65, 3.65 | 8.47 |
| 1024, 256 | 4.30, 4.24 | 8.00, 7.87 | 4.09, 4.12 | 8.48 |
| 1024, 512 | 4.87, 4.96 | 8.82, 8.64 | 4.96, 4.93 | 9.21 |

1024 random 256x256 patches in batches, and the whole image, ms, range of three alternating runs (`perf.py`; the plugin was built before a change of line breaks only):

| tile | read | 64ddce3 | 5c4597d | round 9 |
|---|---|---|---|---|
| 256 | batches of 64 | 474-540 | 557-595 | 453-500 |
| 256 | batches of 256 | 518-563 | 563-571 | 469-503 |
| 256 | whole | 39-43 | 46-47 | 37-42 |
| 512 | batches of 64 | 390-394 | 419-441 | 360-388 |
| 512 | batches of 256 | 408-434 | 434-439 | 366-368 |
| 512 | whole | 22 | 25-26 | 21-22 |
| 1024 | batches of 64 | 401-440 | 448-459 | 381-392 |
| 1024 | batches of 256 | 419-461 | 437-459 | 391-401 |
| 1024 | whole | 23-24 | 27-28 | 18-23 |

### GPU memory

MiB for each open image, `memGetInfo`, 32 images (8 for the whole read):

| read | 64ddce3 | 5c4597d | 34975c3 |
|---|---|---|---|
| one 256x256 patch | 8.0 | 8.0 | 0.0 |
| a patch from each of 4 levels | 32.1 | 32.1 | 0.0 |
| whole image, 256x256 tiles | 54.5 (review) | 0 (review) | 0.0 |

So it was 8 MiB for each level: 4 for the HIP stream, 4 for the rocJPEG handle, and small buffers that fit into what the runtime had already reserved.

What the process keeps now, measured with 17 threads that read at the same time, for each further decoder: 10.2 MiB after 256/256 patches, 20.1 after 256/1024, 24.1 after 512/1024 (the largest that stays below the limit), 8.1 after whole images. This is where the README's "about 8 MB" and "buffers of up to 16 MB" come from. The memory stays until the process ends, also after all images are closed.

### Tests

- `test_open_images_keep_little_gpu_memory`: as before, 4 whole images with large tiles. New `test_open_images_keep_no_decoders`: 32 images, a small patch from each of 4 levels. Both fail with the plugin of 64ddce3; the new one also fails with that of 5c4597d.
- Both now read the memory of their own process from `/proc/self/fdinfo`. With `memGetInfo`, which reports the whole GPU, both failed once while the skimage suite ran beside them. fdinfo counts some memory more than once, so its values are only good for "nothing kept"; they are not in the tables above. Without the fdinfo keys, `memGetInfo` is used.
- `test_different_images_share_decoders`: five images with different tile sizes, color spaces and JPEG tables, read in turn and by 8 threads, against the CPU.

### Results (MI300X, ROCm 10.2.0 wheels, CuPy 14.2.0 ROCm wheel, Python 3.12.3, clean clone at 34975c3, `GPU_PINNED_MIN_XFER_SIZE=100000` exported for the Python suites)

| check | result |
|---|---|
| `./run build_local all release`, HIP, all ROCm 10.2 Linux targets, and the wheel | rc 0; RUNPATH unchanged, no undefined nvimgcodec symbol; the wheel was not installed |
| `test_cuslide2_rocm.py` | 86 passed (84 before, 2 new) |
| the other reader tests, default plugin | 200 passed, 1 skipped, 0 failed |
| reader tests, `ENABLE_CUSLIDE2=1`, without the two cuslide2 files | 183 passed, 1 skipped, 2 failed: `test_load_rgba_image_metadata`, `test_load_slow_path_warning`, as in "Review 7" |
| `cuslide2_tests`, `cuslide_tests`, `cucim_tests` | rc 1 each: 1439 of 1440, 1252 of 1253, 1174 of 1175 assertions; the private `philips_tiff_000.tif` is missing |
| skimage, core, tests/unit/core | 17505 passed, 0 failed, 245 skipped |
| the review's 404 damaged files, CPU, and 383 for the GPU | no crash; the same result for each file as at 5c4597d |
| the same 404 files on the CPU, ASan and UBSan | 0 reports |
| GPU reads of valid files with 17 threads and with 32 images of 4 levels, ASan and UBSan (host code) | 0 reports |
| `test_cuslide2_rocm.py` with a driver that reports no JPEG decoder (`noring.so`) | 85 passed, 1 skipped |
| ruff check and format, codespell, whitespace, on all files of the branch | clean |
| `jargon.py --port cucim`, title, trailers, ASCII | clean |

- The runs on damaged files, with sanitizers and with `noring.so` used an incremental build in a copy of the review job's tree, with the same C++ sources.
- The environment is a `cp -al` copy of the review job's; the source tree was copied in full. The copied `.pyc` files still named the old job and made two `test_warning_stacklevel` tests fail there, so the suites above ran in a new clone, which names nothing of the old job.
- **Not run**: more than one GPU in a process (the pool is separate for each GPU, but only one was pinned), the installed wheel, any other GPU than the MI300X.

### Commands

As in "Porter round 8" and "Review 7". The cost of the parts: time `hipStreamCreateWithFlags`, `hipMalloc`, `hipMemsetAsync`, `hipStreamSynchronize`, `rocJpegStreamCreate`, their counterparts, 31 times through ctypes, and take the median without the first. An idle decoder:

    # N = 17 images and threads, tile T, patch P
    read(images[0]); before = used()       # memGetInfo
    # all threads wait at a barrier, then each reads its own image 6 times
    print((used() - before) / (N - 1))

### What the review must check

- **No CUDA check is owed.** The changed C++ files are `librocjpeg.cpp`, `librocjpeg.h`, `hip_code_stream.h` and `hip_decoder.cpp`. The CMake files list them only for HIP builds. The headers are included only by HIP sources and, through `rocjpeg_processor.h`, by the default plugin's `ifd.cpp:35` inside `#if CUCIM_ENABLE_HIP`. Read, not compiled. The rest is `README.md` and `test_cuslide2_rocm.py`.
- **The pool is never destroyed**, on purpose: its decoders would call HIP in a static destructor. Before, decoders ended with their image.
- **The number of idle decoders has no limit of its own.** It is the largest number of GPU reads that ever ran at the same time. The rocJPEG handles already behaved like that.
- **`gpu_mutex` stays**, so reads of one level still take turns, as before. It no longer protects a decoder, only the amount of memory; removing it is a question of speed (question 5).
- `RocJpegDecoder::decode_on_gpu` now computes the layout of its buffer for each call and waits for its stream before it may free the buffer.

### Squash list, in addition to the earlier ones

- 34975c3 replaces the limit of 0711073; both fold into cc4b111 and 81fcd21, the README part into bf73790.
- 0711073: "The time for whole images, single patches and batches does not change measurably" is not true, nor is that the rocJPEG handle is the slow part. Drop both; the text of 34975c3 describes the final state.

### Questions for Jeff

None is new; all are about upstream code or ROCm. 1 to 3 are the most useful to decide now, because they can share one porter round and one mi355 compile.

1. **The default plugin crashes when it opens a valid Deflate TIFF that uses a predictor (`cuslide-deflate-predictor-open-crash`). Fix it in the next porter round?** Upstream code, so CUDA users should be affected too. Recommendation: yes, first of all, in its own commit without the `[ROCm]` prefix and with a test.
2. **Fix the shared cuslide decoders for damaged files (JPEG 2000 with subsampled chroma, cut-off LZW, short Deflate), for the default plugin and CUDA users too?** Recommendation: yes, one commit each without the prefix.
3. **A damaged tile in a batch read aborts the process, and a wrong strip table is read past its end (`cuslide-batch-decode-error-aborts`, `cuslide-strip-table-read-past-end`). Fix them in the same round?** Recommendation: yes, otherwise the new errors of question 2 would still abort batch reads.
4. **Apply the `~TIFF` double-delete fix to CUDA builds too?** Recommendation: yes, without the guard and the prefix, in the same mi355 compile.
5. **Speed up JPEG batches in cuslide2 before the first release?** Recommendation: no; the plugin is opt-in and the default one is fast.
6. **A TIFF with one bad tile size hangs `read_region(device="cuda")` of the default plugin (`cuda-read-hangs-on-bad-tile-size`). Fix it in the next porter round?** Recommendation: yes, in its own commit without the prefix.
7. **A patch across the image border keeps one unfilled row per empty tile on the GPU (`cuda-border-patch-unfilled-row`). Fix it in the next porter round?** Recommendation: yes, with a test against the CPU path.
8. **`rocJpegDestroy` crashes after a failed `rocJpegCreate` in ROCm 10.3.0rc1; `main` is fixed. Ask the rocJPEG team to take the fix into 10.3?** Recommendation: yes, while 10.3 is a release candidate; the draft comes to you first.
9. **rocJPEG returns `EXECUTION_FAILED` on a GPU without a JPEG decoder (`rocjpeg-no-decoder-wrong-status`). Prepare a bug report?** Recommendation: yes, after a repeat on the 10.4 nightly and a search for existing issues.

## Lesson for cuda-to-rocm: Creating a HIP stream for each call costs milliseconds

For `references/performance.md`. On an MI300X with ROCm 10.2, `hipStreamCreateWithFlags` took 2.3 ms and `hipStreamDestroy` 1.0 ms, against 35 and 166 microseconds to allocate and free 2 MiB, and each stream kept 4 MiB of GPU memory. Code that creates a stream with each short-lived object (a decoder, a request) therefore loses more time to the stream than to its buffers, and code that keeps one with each long-lived object (an open file) loses memory. Keep a few streams in a pool that all objects share, and time the parts of a slow constructor before choosing which to cache: here a size limit on the buffers had decided whether the stream was destroyed as well.

## Review 8 2026-12-23 (linux-gfx942, fork 34975c3)

Verdict: `review-passed`. Range 5c4597d..34975c3, one commit, 6 files. No finding blocks. Findings 1 and 2 of "Review 7" are fixed. Nothing was pushed to the fork. One defect of upstream's code was found on the way; it is older than this round and is question 1. A child agent tried to refute it and could not.

### CUDA

No CUDA check is owed. The changed C++ files are `librocjpeg.cpp`, `librocjpeg.h`, `hip_code_stream.h` and `hip_decoder.cpp`. Both plugins' CMake files list them only inside `if (CUCIM_ENABLE_HIP)`, and the only shared file that reaches them, `ifd.cpp:35` of the default plugin, includes them inside `#if CUCIM_ENABLE_HIP`. The rest is `README.md` and `test_cuslide2_rocm.py`. Read from the diff, not compiled.

### Speed

One patch at a random place, 4096x4096 JPEG 4:2:0, one image kept open, ms, median of 5 x 40 reads, two alternating runs, GPU otherwise idle:

| tile, patch | 64ddce3 | 5c4597d | 34975c3 |
|---|---|---|---|
| 256, 256 | 0.91, 0.88 | 0.82, 0.81 | 0.80, 0.82 |
| 256, 512 | 1.68, 1.61 | 4.96, 4.90 | 1.45, 1.62 |
| 256, 1024 | 4.38, 4.16 | 7.76, 7.53 | 3.79, 4.37 |
| 512, 256 | 1.47, 1.48 | 4.86, 4.86 | 1.35, 1.48 |
| 512, 512 | 2.12, 2.13 | 5.62, 5.59 | 1.79, 2.03 |
| 512, 1024 | 3.89, 3.94 | 7.21, 7.22 | 3.23, 3.76 |
| 1024, 256 | 4.45, 4.17 | 7.72, 7.84 | 4.05, 4.15 |
| 1024, 512 | 4.89, 4.77 | 8.47, 8.47 | 4.90, 5.05 |

1024 random 256x256 patches in batches, and the whole image, ms, two alternating runs:

| tile | read | 64ddce3 | 5c4597d | 34975c3 |
|---|---|---|---|---|
| 256 | batches of 64 | 523, 531 | 542, 583 | 468, 525 |
| 256 | batches of 256 | 515, 543 | 546, 562 | 504, 516 |
| 256 | whole | 42, 45 | 45, 47 | 43, 46 |
| 512 | batches of 64 | 385, 397 | 408, 414 | 406, 412 |
| 512 | batches of 256 | 426, 431 | 447, 444 | 356, 376 |
| 512 | whole | 22, 23 | 24, 26 | 20, 22 |
| 1024 | batches of 64 | 410, 426 | 444, 463 | 416, 417 |
| 1024 | batches of 256 | 455, 438 | 428, 449 | 405, 418 |
| 1024 | whole | 23, 24 | 26, 28 | 22, 23 |

512 in batches of 64 was no faster than 5c4597d here, against 360-388 ms in the porter's runs; with two runs this is not told apart from noise.

### GPU memory

MiB for each open image, `memGetInfo`: 8.0 at 5c4597d and 0.0 at 34975c3 after one patch; 32.1 and 0.0 after a patch from each of four levels; 0.0 and 0.0 after a whole image. For each further idle decoder, 17 threads: 10.2 MiB after 256/256 patches, 20.1 after 256/1024, 24.1 after 512/1024, 8.1 after whole images. The parts, measured alone: 4.0 for a rocJPEG handle and 4.0 for a HIP stream. README.md:191 agrees with all of this.

### Many threads

A preload counted the live HIP streams, rocJPEG handles and `hipMalloc` bytes of the plugin (`count.c`, `threads.py`). Every pixel comparison in the patch reads passed.

| step | decoders | buffers, MiB | peak, MiB |
|---|---|---|---|
| one thread, 24 reads | 1 | 0 | 27 |
| 32 threads, 3 shared images | 3 | 26 | 104 |
| 32 threads, own images, three rounds | 32, 32, 32 | 226, 240, 237 | 384, 370, 360 |
| 16 threads, whole images | 32 | 108 | 2364 |
| 8 threads, batches with 8 workers | 32 | 181 | 360 |
| 32 threads, 4 levels, two rounds | 32, 32 | 184, 184 | 202, 205 |
| all images closed | 32 | 184 | 184 |

So the number of decoders is the largest number of reads that ran at the same time and does not grow after that. Reads of one level take turns and share one decoder, so the README's "one for each read that ran at the same time" is an upper limit.

### A shared decoder and the image before

The new risk of this round is that a decoder and its rocJPEG stream handles now go from one image to another. 48 files with three tile sizes, three samplings, restart intervals, optimized Huffman tables, other quantization tables and progressive tiles: 576 rounds of reads in random order in one thread, and 288 with 16 threads, are all equal to those of a fresh process. After an error in the middle of a read (a tile with a wrong height), 20 of 20 following reads are correct.

`test_different_images_share_decoders` fails with a plugin whose `reset()` does not update the color space. Of the memory tests, both fail with the plugin of 64ddce3 and the new one with that of 5c4597d. Six copies of these tests at the same time pass.

### Results (MI300X, ROCm 10.2.0 wheels, CuPy 14.2.0 ROCm wheel, Python 3.12.3, `GPU_PINNED_MIN_XFER_SIZE=100000` exported for the Python suites)

| check | result |
|---|---|
| `test_cuslide2_rocm.py` | 86 passed |
| the other reader tests, default plugin | 200 passed, 1 skipped, 0 failed |
| reader tests, `ENABLE_CUSLIDE2=1`, without the two cuslide2 files | 183 passed, 1 skipped, 2 failed: `test_load_rgba_image_metadata`, `test_load_slow_path_warning`, as before |
| skimage, core, tests/unit/core | 17505 passed, 0 failed, 245 skipped |
| `cuslide2_tests`, `cuslide_tests`, `cucim_tests` | rc 1 each: 1439 of 1440, 1252 of 1253, 1174 of 1175 assertions; the private `philips_tiff_000.tif` is missing |
| "Review 7"'s 404 damaged files on the CPU, 383 for the GPU | no crash, the same result for each file as at 5c4597d |
| the 404 files on the CPU, ASan and UBSan | 0 reports |
| GPU reads with ASan and UBSan (host code): 17 threads; 32 images of 4 levels; the 48 files above | 0 reports |
| `test_cuslide2_rocm.py` with a driver that reports no JPEG decoder | 85 passed, 1 skipped |
| ruff 0.16.3 check and format, codespell, whitespace | clean |
| `jargon.py --port cucim`, title length, trailers, ASCII | clean |

- **No full build of my own.** The suites ran in a copy of the porter's clean clone and build at 34975c3. A new `./run build_local` was started and stopped while it still fetched Boost. The host sources of cuslide2 were compiled again, for the sanitizer and the mutant plugin. The copied C++ test programs have a RUNPATH into the porter's job, so they can load that job's libraries, which are of the same commit.
- **Not run**: several GPUs in one process, the installed wheel, any GPU but the MI300X.
- The first sanitizer run had no plugin, because its link failed, and reported 0 files. It was discarded; the numbers above are from the run after the fix.

### Found on the way: cuslide2 leaks a file descriptor for each opened image

Registered as `cuslide2-open-leaks-descriptor`. D is `cpp/plugins/cucim.kit.cuslide2/src/cuslide/tiff`. D/tiff.cpp:287 opens the file and :297 gives the descriptor to a `CuCIMFileHandle` whose `own_fd` stays false, so nothing closes it. `close()`, `with` and garbage collection do not help. Measured: 50 images leave 50 descriptors, with 64ddce3, 5c4597d and 34975c3 alike; the default plugin leaves none. With `ulimit -n 256` the 249th image fails with "Cannot open TIFF file"; the usual limit of 1024 is therefore reached after about 1000 images. Upstream's code, not changed by the port, so CUDA builds should have it too (read, not run there).

### Squash list, in addition to the earlier ones

- 34975c3: "1.8 to 3.3 times slower" should be "1.7 to 3.4 times"; the porter's own table and this one contain ratios of 1.73 and 3.38.

### Commands

As in "Review 7" and "Porter round 9". `count.c` wraps `hipStreamCreateWithFlags`, `hipStreamDestroy`, `hipMalloc`, `hipFree`, `rocJpegCreate`, `rocJpegDestroy` and the rocJPEG stream functions; it needs `dlopen(..., RTLD_NOLOAD)` to find the real ones, because the plugin is loaded with local symbols. The leak:

    n = lambda: len(os.listdir("/proc/self/fd"))
    a = n()
    for _ in range(50):
        with CuImage("x.tif"): pass
    print(n() - a)      # 50 with ENABLE_CUSLIDE2=1, 0 without

### Questions for Jeff

The nine of "Porter round 9" stand unchanged. One is new:

1. **cuslide2 leaks one file descriptor for each image it opens, so a process fails after about 1000 images (`cuslide2-open-leaks-descriptor`). Fix it in the next porter round?** Recommendation: yes, in its own commit without the `[ROCm]` prefix and with a test. It affects valid files, and the change is small: the file handle must own its descriptor. It touches a shared file, so it goes into the same mi355 compile as questions 1 to 4 of "Porter round 9". It need not hold up validation now, because the plugin is opt-in; if you want the fix in the first release, decide before the validations start, because the fix moves the head.

## Validation 2026-12-23 (linux-gfx1100, fork 34975c3)

Verdict: `completed`. First validation of this project on this platform. No port defect found. Nothing was pushed to the fork, and `git status` in the clone shows only the generated test images.

Host: Radeon Pro W7800 48GB (gfx1100, warp 32), one GPU pinned with `HIP_VISIBLE_DEVICES=3`, amdgpu 7.1.9, kernel 6.8.0-149, ROCm 10.2.0 wheels, CuPy 14.2.0 ROCm release wheel by URL, Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, scikit-image 0.26.0, GCC 13.3.

**`GPU_PINNED_MIN_XFER_SIZE=100000` was exported for every GPU process**, because this host's amdgpu driver has the KFD SVM copy race (`hip-d2h-pageable-copy-holes`, plan `rocm-mi300x-host-copy-partial-write.md`). So nothing here says how the suites behave with default settings.
## Validation 2026-12-23 (linux-gfx942, fork 34975c3)

Result: **completed**. First validation on this platform. MI300X (gfx942), one GPU pinned with `HIP_VISIBLE_DEVICES=7`, ROCm 10.2.0 pip packages, CuPy 14.2.0 ROCm release wheel, Python 3.12.3, GCC 13.3, amdgpu-dkms 6.16.13. Nothing was pushed to the fork, and its clone has no modified tracked file.

**`GPU_PINNED_MIN_XFER_SIZE=100000` was exported for every GPU process.** The host's amdgpu driver has the KFD SVM race that loses parts of pageable device-to-host copies (`rocm-mi300x-host-copy-partial-write.md` in the plans folder). These results therefore say nothing about default settings on a host with that driver.

### Build and package

- Fresh clone, CONTRIBUTING's ROCm steps, `CUCIM_HIP_ARCHITECTURES="$(rocm-sdk targets)"`, `MAX_JOBS=160`: `./run build_local all release` rc 0, wheel rc 0, 810 s together (much of it cloning Boost).
- `cucim_rocm_10_2-27.2.0-cp312-abi3-linux_x86_64.whl`, 11.9 MB, sha256 `b9bbb93bc2be2b316ef1ed8d90728cd89a6a99cc475d04ef11d2c50d6f2d5bcb`. It is not a manylinux wheel.
- Both cuslide plugins contain code for 25 of 25 targets. RUNPATH is `$ORIGIN:$ORIGIN/../../_rocm_sdk_core/lib` in all five libraries; none has an undefined nvimgcodec, CUDA, cuFile or nvJPEG symbol.
- The wheel was installed as the README says into a fresh runtime-only venv (`pip check` clean), and into a second one with PyTorch 2.16.0+rocm10.2.
- `libcucim.so` exports three weak symbols that contain `tf::` (type information and vtable of `std::thread::_State_impl` for a Taskflow lambda), where the plan's test 5 expects none. Builds of rounds 9 and review 8 have the same three. Harmless with ROCm 10.2: hipFile's own have other names, because its Taskflow is another version, and `LD_DEBUG=bindings` shows each library using its own.

### Results

| check | result |
|---|---|
| `./run build_local all release` and the wheel, fresh clone, `CUCIM_HIP_ARCHITECTURES="$(rocm-sdk targets)"`, 16 jobs | rc 0, 315 s; `cucim_rocm_10_2-27.2.0-cp312-abi3-linux_x86_64.whl` |
| the wheel, inspected | 25 targets in both cuslide and cuslide2; every RUNPATH is `$ORIGIN:$ORIGIN/../../_rocm_sdk_core/lib`; no undefined nvimgcodec symbol; requires `cupy-rocm-10-2>=14.2.0` and `rocm[libraries]<10.3,>=10.2` |
| README install in a new venv without `rocm[devel]` | rc 0, `pip check` clean; import works with no ROCm variable set, and sets `LIBVA_DRIVER_NAME=librocm_sysdeps_gallium` |
| `cucim.skimage`, `cucim.core`, `tests/unit/core`, source tree, cold kernel cache, 30 workers | **17505 passed, 0 failed, 245 skipped** (table below) |
| reader tests, **installed wheel**, serial, default plugin | **294 passed, 4 skipped, 0 failed** |
| reader tests, **installed wheel**, serial, `ENABLE_CUSLIDE2=1` | **292 passed, 4 skipped, 2 failed**: `test_load_rgba_image_metadata`, `test_load_slow_path_warning`, the two known one-channel tests |
| the same two runs from the source tree | the same counts and the same 2 failures |
| of these, in each of the two installed-wheel runs | `test_rocjpeg_decoding.py` 21, `test_cuslide2_rocm.py` 86, `test_cuslide2_plugin.py` 15, all passed |
| damaged and unsupported files, `test_bad_files_raise` (part of the 86) | 14 of 14 passed in both runs |
| `cucim_tests` | rc 1: 19 of 20 cases, 1174 of 1175 assertions |
| `cuslide_tests` | rc 1: 2 of 3 cases, 1252 of 1253 assertions |
| `cuslide2_tests` | rc 1: 4 of 5 cases, 1439 of 1440 assertions |
| `cumed_tests` | rc 0: 1 case, 1 assertion |
| the one failing case in each of the three | the private `philips_tiff_000.tif` is missing |
| PyTorch 2.15.0+rocm10.2.0 in one process, torch first and cucim first, each with the default plugin and with `ENABLE_CUSLIDE2=1` | 4 of 4 pass |
| all five benchmark programs and `tiff_image` | rc 0 |
| `jargon.py --port cucim`, titles, trailers, ASCII | clean |
| README and CONTRIBUTING | the ROCm build and install are documented, and were followed here |

| shard | passed | skipped |
|---|---|---|
| vendored | 3068 | 23 |
| transform | 1239 | 0 |
| filters, morphology | 9284 | 25 |
| measure | 1651 | 178 |
| feature, segmentation, restoration | 493 | 5 |
| rest, core, tests/unit/core | 1770 | 14 |

The reader counts are higher than in "Review 8" (286 + 1) because `tests/integration`, `tests/performance` and `tests/test_cucim.py` are included. The 4 skips are three memory tests that upstream switches off (gh-998) and gh-626.

### rocJPEG

Queried before the first decode: created, supported, 1 core, ROI decode, no hardware ROI decode, 3 components, 64x64 to 16384x16384. The capability words are those of the earlier gfx1100 rounds. `test_jpeg_tiles_are_decoded_on_the_gpu` passes, and the CPU fallback warning appeared only for the 48x48 file. No JPEG without scan data was fed to the decoder.

GPU against CPU pixels, installed wheel, tiles of 240 and 256, with and without shared tables. The default plugin and cuslide2 give the same numbers, repeated reads are equal, and all values equal those at 64ddce3:

| tiles | largest difference | mean |
|---|---|---|
| RGB | 1 | 0.026 |
| 4:4:4 | 3 | 0.032 |
| 4:2:2 | 3 | 0.028 |
| 4:2:0 | 3 | 0.040 |

The 2048x2048 photograph (6 files x 2 regions, default plugin) also gives the known values: at most 3 for 4:4:4, 25 for 4:2:2, 36 for 4:2:0 (chroma upsampling), 1 for RGB, 0 for 48x48 tiles.

### PyTorch in the same process

Each run does matrix products with PyTorch between cuCIM reads: whole images and batches with `num_workers=2`, JPEG 4:4:4, 4:2:0 and RGB, on the CPU and on the GPU (at most 3 apart), a tensor made from cuCIM's output through DLPack, and a Gaussian filter against SciPy. One HIP runtime, one rocJPEG and one hipFile are loaded, all from the venv.

- 2.15.0 is the newest Linux build for ROCm 10.2 and Python 3.12 that the package index listed here; the gfx942 rounds used 2.16.0.
- The plan's check `nm -D libcucim.so | grep tf::` can never find anything, because the names are mangled. With `nm -DC`, libcucim exports three weak Taskflow names (typeinfo, its name and the vtable of the `std::thread` state of `tf::Executor::_spawn`). The hipFile of ROCm 10.2.0 exports the same kind of names, but its `_spawn` has another signature, so they do not collide, and the runs above pass. They would collide if both used the same Taskflow version.

### CUDA no-regression gate

Not compiled here: this host has no CUDA toolkit. The last compile with nvcc is "CUDA 12.8 compile check at 64ddce3". From 64ddce3 to 34975c3, the changed C++ files are `librocjpeg.{h,cpp}`, `hip_code_stream.h` and `hip_decoder.cpp`; the CMake files list them only inside `if (CUCIM_ENABLE_HIP)`, and `ifd.cpp` reaches them only inside `#if CUCIM_ENABLE_HIP`. The changed CMake line is in such a block too. Read, not compiled, with the same conclusion as reviews 7 and 8.

### Mistakes in this run, not in the port

- The first version of the PyTorch script failed in all four runs. It kept arrays from a batch read without copying them, and the batch iterator reuses its buffer, as upstream's `test_batch_decoding.py` says. Without PyTorch: copied at once, 0 of 32 patches are wrong; kept as views, 18 to 31 are, on the CPU and the GPU alike. After the loop a kept GPU view can also give `hipErrorInvalidValue`.
- The plugin benchmarks return 0 even if they find no plugin. They count here only for the run in which the folder with the plugins was on `LD_LIBRARY_PATH` and no load error was printed.

### Environment and commands

The build venv is a full copy (`cp -a`) of the one of the "gfx1100 checks" job. Its scripts were rewritten to this job's path, its `.pyc` files removed, and a search over text, binaries and links found no name of another job. The venvs for the installed wheel and for PyTorch were made new under `$FLEET_VENV`. The kernel caches started empty.

    export GPU_PINNED_MIN_XFER_SIZE=100000 MAX_JOBS=16 CUCIM_ENABLE_HIP=ON
    export ROCM_PATH="$(rocm-sdk path --root)" CMAKE_PREFIX_PATH="$(rocm-sdk path --root)" CUCIM_HIP_ARCHITECTURES="$(rocm-sdk targets)"
    CONDA_PREFIX=<openslide prefix> ./run build_local all release
    RAPIDS_DISABLE_CUDA=true python -m pip wheel python/cucim/ -w dist --no-deps --disable-pip-version-check
    # suites: six shards at the same time from a git archive copy of 34975c3, python/cucim
    PYTHONPATH=src python -m pytest -q -n <w> --dist=worksteal --timeout=900 <shard paths>
    # readers: from a folder that holds only copies of tests/ and pyproject.toml, wheel venv, nothing else on the GPU
    ENABLE_CUSLIDE2=<0 or 1> python -m pytest -v --timeout=300 tests --ignore=tests/unit/core
    # C++ tests as in "Porter round 7 (cuslide2)"; benchmarks:
    LD_LIBRARY_PATH=<folder with all plugins>:$RT:$RT/rocm_sysdeps/lib:<openslide prefix>/lib cuslide_benchmarks --test_folder <src>/test_data --test_file generated/tiff_stripe_4096x4096_256.tif

The test runs were not wrapped in `timeit.sh`, so the telemetry has only the build time.

### Not covered

Default settings (without the variable above), the 404 damaged files of "Review 7" (they are not on this host), sanitizer builds, a second GPU, real Aperio or Philips slides, a manylinux_2_28 build, Python 3.13 and 3.14.

### Questions for Jeff

None is new. The nine of "Porter round 9" and the one of "Review 8" stand. All of the fixes they propose move the head, so this platform would then need a new validation.
| `cucim.skimage`, `cucim.core`, `tests/unit/core`, source tree | 17505 passed, 0 failed, 245 skipped |
| reader tests, installed wheel, serial, default plugin (`tests` without `tests/unit/core`) | 293 passed, 0 failed, 5 skipped |
| the same, `ENABLE_CUSLIDE2=1` | 291 passed, 5 skipped, 2 failed: `test_load_rgba_image_metadata`, `test_load_slow_path_warning`, the two known ones (one-channel images) |
| `cucim_tests` | rc 1: 1174 of 1175 assertions, 19 of 20 cases; private `philips_tiff_000.tif` |
| `cuslide_tests` | rc 1: 1252 of 1253 assertions, 2 of 3 cases; same file |
| `cuslide2_tests` | rc 1: 1439 of 1440 assertions, 4 of 5 cases; same file |
| `cumed_tests` | rc 0: 1 of 1 |
| the five benchmark programs and `tiff_image`, `--help` | start, rc 0 |
| rocJPEG capabilities | supported, ROI decode, 32 cores, 64x64 to 16384x16384, subsampling mask 0x2f, output mask 0x1f, no hardware RGB conversion |
| hipFile | driver open, handle registration, 8192-byte read to the GPU with and without `O_DIRECT`: ok |
| `rocJpegCreate` in the runtime-only venv, without cuCIM | -1 without `LIBVA_DRIVER_NAME`, 0 with `librocm_sysdeps_gallium`, as in round 5; `import cucim` sets it |
| smoke test of the installed wheel | pass; every ROCm library comes from the venv, no `LD_PRELOAD`, no `ROCM_PATH` |
| GPU against CPU pixels, both plugins | table below |
| 404 damaged files, cuslide2, CPU | no crash; same results as "Review 8" apart from which tile of an image is reported first |
| 383 damaged files, cuslide2, GPU (no damaged JPEG data) | no crash; same |
| 404 damaged files, default plugin, CPU | 121 crashes (82 aborts, 39 SIGSEGV), 122 in "Review 7". Known upstream defects; one of them is the valid Deflate file with a predictor |
| `test_cuslide2_rocm.py`, driver reports no JPEG decoder (`noring.so`) | 85 passed, 1 skipped |
| with PyTorch in one process, both import orders, both plugins, `num_workers=2` | 4 of 4 pass |
| `jargon.py --port cucim` | clean |
| CUDA compile | not run here, no nvcc. Last run at 64ddce3; the delta to 34975c3 only touches HIP-only sources, a line inside `if (CUCIM_ENABLE_HIP)`, README, a test and codespell words (read from the diff) |

GPU against CPU, 1100x1000 image, 256x256 tiles, largest and mean difference over the whole image, one region and 40 patches in batches. Both plugins give the same numbers:

| file | largest | mean |
|---|---|---|
| JPEG 4:2:0 | 8 | 0.30 to 0.31 |
| JPEG 4:4:4 | 3 | 0.05 |
| JPEG RGB | 1 | 0.03 |
| none, LZW, LZW with predictor, Deflate, JPEG 2000 (cuslide2 only) | 0 | 0 |

4:2:0 differs more because rocJPEG repeats chroma samples and libjpeg-turbo interpolates (round 1).

The five reader skips:

- One converter test needs OpenSlide and OpenCV. With `openslide-python`, `openslide-bin` and `opencv-python-headless` added it passes with both plugins.
- One is upstream's gh-626.
- Three are `test_tiff_iterator`, which upstream switches off. With `CUCIM_RUN_TIFF_ITERATOR_MEM_TEST=1` all three fail, because the test says `if <growth below 20 MB>: assert False`: it fails when there is no leak. Memory was flat over 100 iterations (17, -5 and -4 MB in every sample). Upstream's file, not changed by the port.

### Not covered

A manylinux_2_28 wheel, Python 3.13 and 3.14, several GPUs in one process, a real Aperio or Philips slide, MONAI, and default copy settings on this driver.

### Commands

As in "Porter round 7 (cuslide2)" and "Porter round 9". Readers from the installed wheel: copy `python/cucim/tests` and `pyproject.toml` to an empty folder and run there

    python -m pytest -q tests --ignore=tests/unit/core
    ENABLE_CUSLIDE2=1 python -m pytest -q tests --ignore=tests/unit/core

Two traps:

- **`cucim_tests` has a second failure with the same count.** Started in the cuslide plugin's build folder, it also reports 1174 of 1175, but because `cucim.kit.cumed` is not there ("cannot be loaded"). Start it in a folder with `libcucim` and all plugins, and read the message, not only the count.
- The build environment is a full copy of the review job's, not hard links. After rewriting paths, a scan of its files up to 3 MB other than `.pyc`, and of its symlinks, found nothing that names another job. The copied `.pyc` files still name the old job; `PYTHONPYCACHEPREFIX` in a job folder makes Python ignore them. The two venvs with the wheel are new.

### Questions for Jeff

None is new. The nine of "Porter round 9" and the one of "Review 8" stand.

## MONAI with the cucim-rocm-10-2 wheel on gfx1100 (2026-12-23)

Result: **the plan's MONAI check passes.** All 215 MONAI cases that the 2026-12-23 gfx1100 validation of MONAI skipped for want of cuCIM now run and pass, with no `LD_PRELOAD`. `TestCuCIM.test_read_malformats_2` and `_3`, which `amd-hipcim` 26.6.0 fails, pass. No test failed. This is an evidence run: no project state was changed and nothing was pushed to either fork.

**`GPU_PINNED_MIN_XFER_SIZE=100000` was exported for every GPU process**, because this host's amdgpu driver has the KFD SVM copy race (plan `rocm-mi300x-host-copy-partial-write.md`). So nothing here describes default settings on such a driver.

### Setup

- Radeon Pro W7800 48GB (gfx1100, wave32), one GPU pinned with `HIP_VISIBLE_DEVICES=3`, Ubuntu 24.04, `ulimit -c 0`, a timeout on every GPU run.
- cuCIM: `cucim_rocm_10_2-27.2.0-cp312-abi3-linux_x86_64.whl` of `moat-port` 34975c3, sha256 `348603178a721c75d8a244ec50fe8701651f7046463559d1f1a42fdb5947efb7`. It is a copy of the wheel that this platform's validation built from a clean clone; it was not rebuilt.
- The wheel does not depend on that job: every RUNPATH is relative, and no symlink or text file in the venv names it. Its libraries do contain that job's build paths as strings (source and assembler file names; see question 1).
- MONAI: fresh clone at 2a75b282, `_C` built for gfx1100 (exit 0, 118 s, 23 compile lines with `MONAI_ROCM_ARCH_LIST=gfx1100`, `rocm_arch_list()` = `gfx1100`). Tests ran from `git archive` exports with that `_C`, one export per concurrent process.
- New Python 3.12 venv: ROCm 10.2.0 pip packages, torch 2.15.0+rocm10.2.0, torchvision 0.29.2, `cupy-rocm-10-2` 14.2.0 release wheel by URL, NumPy 2.5.5, SciPy 1.18.1, scikit-image 0.26.0, tifffile 2026.12.12, openslide-python 1.4.7, pytest 9.2.0. `amd-cupy` and `amd-hipcim` were filtered out of MONAI's requirements and never installed.
- `LD_PRELOAD`, `LD_LIBRARY_PATH`, `ROCM_PATH`, `ROCM_HOME` and `LIBVA_*` unset. PyTorch is imported before cuCIM, the order in which `amd-hipcim` crashes in its worker threads; the multi-threaded reads pass.
- Weights: the 22 weight modules and `test_handler_mlflow` of MONAI's exclusion list are not among the modules run. The torch and Hugging Face caches are empty afterwards.

### Results

| run (pytest) | passed | skipped | failed |
|---|---|---|---|
| whole-slide images: `tests/utils/enums/test_wsireader.py`, the three `test_*patch_wsi_dataset.py`, `test_wsi_sliding_window_splitter.py` | 263 | 5 | 0 |
| the four `test_*cucim*_transform.py` files | 112 | 0 | 0 |
| the eight modules of the former CuPy sort errors | 467 | 0 | 0 |
| 56 more: every other module that names cuCIM or CuPy or uses a MONAI function that calls cuCIM, and the rest of `tests/metrics` | 1079 | 15 | 0 |

- The task names the reader file `tests/data/test_wsi_reader.py`; at 2a75b282 it is `tests/utils/enums/test_wsireader.py`.
- **A second time in upstream's own runner, one process** (`tests/runner.py`, the first three rows plus `test_nvtx_decorator`): Ran 857 in 204 s, OK, skipped=5.
- The passed counts contain 6 helper functions (`testing_data_config`) that pytest collects as tests. pytest also reports 2 errors for helpers that `test_rotate.py` imports (`test_resampler_lazy`, `test_local_inversion`: no such fixture). MONAI's notes describe them; the runner collects none of these.
- The 20 skips, none for cuCIM: 7 nvImageCodec, 6 TensorRT, 5 `TiffFileWSIReader cannot extract MPP from SVS files`, 1 Kvikio, 1 distributed test (wants more than one GPU).

The 215 cases, identified by running with cuCIM hidden (`sys.modules["cucim"] = None`):

| file | cases | with the wheel |
|---|---|---|
| `test_wsireader.py` (`TestCuCIM`) | 58 | 58 passed |
| `test_patch_wsi_dataset.py` | 20 | 20 passed |
| `test_sliding_patch_wsi_dataset.py` | 12 | 12 passed |
| `test_masked_patch_wsi_dataset.py` | 2 | 2 passed |
| `tests/apps/pathology/test_lesion_froc.py` | 10 | 10 passed |
| `test_cucim_transform.py`, `test_cucim_dict_transform.py` | 24 + 24 | 48 passed |
| `test_rand_cucim_transform.py`, `test_rand_cucim_dict_transform.py` | 32 + 32 | 64 passed |
| `test_nvtx_decorator.py` | 1 | 1 passed |

### The malformed files

Opening the TIFFs of `_2` (16x16x2) and `_3` (16x16x16x3) raises `RuntimeError: This format has more than one image with Subfile Type 0 so cannot be loaded!`, from `CuImage` itself and through MONAI's reader. `test_read_malformats_0` and `_1` (no channel, one channel) prove nothing: for the cuCIM backend the test returns at once, for rapidsai/cucim#230. cuCIM opens those two files and returns RGBA.

### The CuPy sort cases

A pytest plugin counted, per test, the calls of `cupy.cuda.thrust.sort/argsort/lexsort` and of `cucim.skimage.measure.label`, `cucim.skimage.morphology.binary_erosion` and `distance_transform_edt`.

| module | tests | errors at 91bd2d0c with `amd-cupy` | call cuCIM on the GPU | reach CuPy's sort |
|---|---|---|---|---|
| test_keep_largest_connected_component | 168 | 40 | 42 | 24 |
| test_keep_largest_connected_componentd | 64 | 15 | 16 | 15 |
| test_hausdorff_distance | 152 | 6 | 66 | 6 |
| test_auto3dseg | 30 | 3 | 3 | 3 |
| test_surface_dice | 7 | 2 | 4 | 2 |
| test_compute_meandice | 22 | 2 | 0 | 2 |
| test_point_based_window_inferer | 3 | 2 | 2 | 2 |
| test_surface_distance | 21 | 1 | 12 | 1 |
| total | 467 | 71 | 145 | 55 |

- All 467 pass. **55 tests reach CuPy's precompiled sort, 53 of them through cuCIM; without cuCIM it was 2.** Seven of the eight modules match the former error count exactly.
- **So 53 of the 69 cases are confirmed to reach the sort, not 69.** The other 16 are in test_keep_largest_connected_component. There, 18 tests call cuCIM's `label` on the GPU and pass, but make no sort call; with one component or none, `label` does not call it (measured). Why 40 failed before is not known: the logs of that run are gone.
- Three more modules reach cuCIM on the GPU: test_hausdorff_loss (26 tests), test_boundary_loss (8), test_distance_transform_edt (4). In total 183 tests call one of the three counted functions.

### What this does not show

- **GPU decoding.** MONAI's `CuCIMWSIReader` calls `read_region` without `device`, so cuCIM decodes on the CPU and MONAI copies the result to the GPU. rocJPEG is not used by these tests; the evidence for it is in "Validation 2026-12-23 (linux-gfx1100, fork 34975c3)". The reader's GPU work is the resize for `mpp` (`cucim.skimage.transform.resize`).
- `ENABLE_CUSLIDE2=1`, which MONAI does not need; MONAI's full unit runner and integration suite with cuCIM installed; default copy settings.

### Mistake in this run, not in the port

The first smoke test failed with CuPy's "Could not find the default include directories of hipcc". It ran at the same moment as the first use of the ROCm devel package by the MONAI build, which unpacks that package. That is the likely cause: the same script passed unchanged once the build was done, and no later run showed the error.

### Commands

    pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple "rocm[libraries,devel,device-gfx1100]==10.2.0" "torch[device-gfx1100]==2.15.0+rocm10.2.0" "torchvision[device-gfx1100]==0.29.2+rocm10.2.0"
    python monai/config/print_dependencies.py all_amd testing | grep -viE '^ *(amd-cupy|amd-hipcim)' > req.txt    # then pip install -r, with the versions above pinned
    # CuPy and cuCIM as in "Install as a dependency"
    BUILD_MONAI=1 PYTORCH_ROCM_ARCH=gfx1100 ROCM_HOME="$(rocm-sdk path --root)" python -m pip install --no-build-isolation --no-deps -v -e .
    export GPU_PINNED_MIN_XFER_SIZE=100000 HIP_VISIBLE_DEVICES=3 BUILD_MONAI=1 PYTORCH_ROCM_ARCH=gfx1100
    PYTHONPATH=<export>: timeout -k 20 1500 python -m pytest --timeout=600 -v -rfEs <files>
    PYTHONPATH=<export>: timeout -k 20 1500 python ./tests/runner.py -p '^(?:<modules>)$' --timeout 600

### Questions for Jeff (one per item, each with a recommendation; nothing acted on)

1. **Remove build paths from the wheel before it is released?** `libcucim.so.27`, the cuslide plugin and the cuslide2 plugin contain the absolute path of the build directory in 65 places: `__FILE__` strings of abseil, Taskflow and cuCIM, and file names of libjpeg-turbo's assembler sources. Nothing loads from them, but a public wheel would show the build host's directory layout. Recommendation: do not change the port for it; build the release wheels in a neutral directory such as `/build/cucim`.
2. **Repeat this MONAI run with the `cucim-26.12` release wheel?** That line is a different commit from the 27.2.0 development wheel tested here. Recommendation: yes, on gfx1100 only, and only the 215 cases and the eight sort modules; with a warm download they take about four minutes.
