# cucim plan

Development line. Planned 2026-12-22 on linux-gfx942 (MI300X). Evidence, commands and counts are in `notes.md`, "Planning (2026-12-22)".

## Project

- Upstream: rapidsai/cucim, default branch `main`.
- **Base commit: `529796fc58f9f8fe276418d31d83b97df2d2308f`** (2026-12-14, VERSION 27.02.00).
- Fork: AMD-Ecosystem/hipCIM. `main` is the upstream mirror; `moat-port` is ours. `amd-develop` (GitHub default) and every other AMD branch are left alone.
- Fork `main` and `moat-port` both sit at 27f754077806df8019c663cb607cd012e6308717 (2026-11-10) and `moat-port` has no commits of its own. The porter's first act is to fast-forward both to the base commit. Neither needs a force push.
- Goal: a buildable ROCm 10.2 wheel, import name `cucim`, with code for every Linux target ROCm 10.2 ships, wave64 and wave32, on top of MOAT's CuPy 14.2. First consumer: MONAI.
- Windows is waived (Jeff Daily, 2026-11-11).

## Existing AMD support

`amd-develop` (f650f03a) is AMD's own port of v26.06.00 for gfx942 and gfx950. Jeff ruled on 2026-11-11: independent port from upstream `main`, `amd-develop` as reference only. It predates nanobind, cuslide2/nvImageCodec, the CCCL memory resource, `filters.rank` and the warp-shuffle spline kernel, so it answers none of those.

| piece | how `amd-develop` did it | what we do |
|---|---|---|
| CUDA runtime in C++ | 494-line `cuda_runtime_api.h` compat header in the public include tree | same idea, as shim headers on the HIP include path only, limited to the 34 or so names in use |
| nvJPEG | `rocjpeg_processor.cpp` (792 lines): JPEGTables splice, host gather, native decode plus RGB interleave kernel, handle pool, tile cache | reference for the splice, the VA-API setup, the interleave and the cost of `rocJpegCreate`. Not the tile cache, not its whole-batch CPU fallback on any parse failure, not device id hard-coded to 0 |
| nvImageCodec | absent | our own work |
| cuFile | declares cuFile types in `cufile_amd.h`, still dlopens cuFile, builds with `CUCIM_SUPPORT_GDS OFF` | not reused; a real hipFile mapping |
| CuPy kernels | double-to-integer conversion through `rint`, integer min/max without `double`, test tolerances | reference for the numeric fixes; each one is re-derived against a failing test |
| ROCm discovery | `_rocm_init.py` preloads ROCm libraries and sets the VA-API variables | reference for the VA-API part |
| packaging | renamed to `amd-hipcim`/`hipcim`, default symbol visibility, `-Werror` and NVTX off | not reused. Default visibility is what makes `amd-hipcim` crash beside torch (see risks) |
| cumed NIfTI/DICOM, tile cache, docs site, `run_amd` | product features | excluded |

## Build classification

CMake superbuild plus a setuptools wheel; `ext_type` is `cmake`. Not a torch extension.

- `CMakeLists.txt`, `cpp/CMakeLists.txt`, `gds/CMakeLists.txt`, `cpp/plugins/cucim.kit.{cuslide,cuslide2,cumed}/CMakeLists.txt` and `python/CMakeLists.txt` are plain CMake, `project(cucim ... LANGUAGES CXX CUDA)`, CMake >= 4.3.
- The Python bindings are a nanobind abi3 module built by `python/CMakeLists.txt`. **The wheel is setuptools through rapids-build-backend, not scikit-build** (the intake notes and the task text say scikit-build): `./run build_local` copies the finished `.so` files into `python/cucim/src/cucim/clara/`, and the wheel packs them with `py_limited_api = cp312`.
- Python >= 3.12 is required. The job venv here is 3.11, so the porter creates a 3.12 venv (`/usr/bin/python3.12` or `uv`).

## Port strategy

Strategy A with **shim headers**: sources keep their CUDA spelling, and a directory that is on the include path only in the HIP build supplies `cuda_runtime.h`, `cuda_runtime_api.h`, `cufile.h`, `cuda/memory_resource`, `cuda/stream`, `cuda/devices` and `cuda/memory_pool`. The CUDA build never sees that directory.

- One option, `CUCIM_ENABLE_HIP` (default OFF), in the top-level, plugin and python CMake files. ON means `LANGUAGES CXX HIP`, `find_package(hip)`, no `find_package(CUDAToolkit)`, no `rapids_cuda_init_architectures`, no CCCL fetch.
- Where upstream links `CUDA::cudart_static`, link an interface target that resolves to `hip::amdhip64`. HIP has only a shared runtime, so that is a real dependency of the wheel, satisfied by the ROCm wheels.
- Only one file in the C++ tree becomes device code (the RGB interleave kernel in cuslide). Everything else is host C++ and stays with the host compiler.
- The CuPy kernels are compiled at run time for the GPU present, so they need no target list. They need the fixes below.

## CUDA surface inventory

Re-counted at 529796fc. `surface.json` is the checked form.

- **Device source files: 6** (intake said 4): `pba_kernels_2d.h`, `pba_kernels_3d.h`, `_hessian_det_appx.cu`, `blob.cu`, `histogram_median.cu`, `histogram_rank.cu`. 21 kernel markers, 44 device-code markers. All are loaded by CuPy at run time.
- **CuPy kernel sites** (tests included): 82 ElementwiseKernel, 8 RawKernel, 9 RawModule, 2 ReductionKernel, 2 `_core.ElementwiseKernel`, 22 `cp.fuse`, plus the generated ndimage kernels; 38 non-test files.
- **C++ runtime calls**: memcpy/memcpy2D/memset/memset2D, malloc/free/mallocHost/mallocManaged/mallocPitch/freeAsync, streams, `cudaPointerGetAttributes`, device count. All have direct HIP equivalents.
- **CCCL memory resource** (new since the intake): `device_resource.{h,cpp}`, `image_cache_per_process`, and `test_device_resource.cpp`.
- **nvJPEG**: cuslide's `nvjpeg_processor.{h,cpp}` and `jpeg/libnvjpeg.cpp`, called from `tiff/ifd.cpp`.
- **nvImageCodec** (new since the intake): all of cuslide2's TIFF parsing, metadata and decode; 17 functions behind a dlopen layer.
- **cuFile**: 13 functions through `gds/src/cufile_stub.cpp`; used by `cufile_driver.cpp`.
- **NVTX**: host-only `nvtx3` headers, harmless without a tool attached. Keep on.
- **`__cuda_array_interface__`** exported by the binding: CuPy on ROCm consumes it unchanged. Keep the name and the DLPack device value consistent with what CuPy's HIP build expects, and test both routes.

## What already works, measured on MI300X

Unmodified upstream `cucim.skimage` and `cucim.core` with MOAT's CuPy 14.2, Python 3.11: **8357 passed, 9226 failed, 10 errors, 85 skipped**. With only P1 to P3 below applied in a scratch copy: **17355 passed, 72 failed, 9 errors, 250 skipped**. Of the remaining 81, P4 to P7 account for 44 and the residual list for 37. So the Python half is a small port and the C++ half is where the work is.

| id | cause | failures | fix |
|---|---|---|---|
| P1 | two kernel preambles expect `std::` traits and `uint64_t` from CuPy's CUDA workaround header, which provides nothing under hipRTC | about 8470 | include `<type_traits>` and `<cstdint>` under HIP in `_ndimage_filters_core.py` and `_regionprops_gpu_utils.py`; drop their float16 trait specializations there |
| P2 | `__shfl_up_sync(0xffffffffu, ...)` in the spline prefilter: HIP requires a 64-bit mask | 749 | see P3 |
| P3 | the obvious fix for P2, an all-ones 64-bit mask, **compiles and then faults**. The kernel packs two logical 32-lane warps into one wave64; when one returns early, HIP's mask check traps on the inactive lanes and every later call in the process fails. The check is active whenever `NDEBUG` is undefined, which is how CuPy compiles; do not define it to hide this | 3333 in one run | mask only the caller's own 32 lanes: `0xffffffffull << (lane & 32)`. Verified against SciPy on 9 shapes, then on the whole suite. On wave32 the expression reduces to `0xffffffff`, by construction; not yet run there |
| P4 | `cucim_atomic_min/max(T*, T)` with `long long` against HIP's `int64_t`, which is `long` | 40 | one type in the generated code |
| P5 | `std::make_unsigned<float16>` in `rank` | 2 | HIP specialization, as CuPy's CUDA header provides |
| P6 | out-of-range `double` to `int64` gives `0x7FFFFFFF00000000` on AMD where CUDA saturates | 1 (int64 grey erosion with an extreme cval) | keep integer cval and extremes in integer type |
| P7 | **CuPy defect**: `Device().attributes` and `cudaDevAttr*` use numbers that do not match HIP's enum, so `MaxThreadsPerBlock`, `MaxBlockDimX` and `MaxSharedMemoryPerBlock` read 0 | 1, plus the hidden effects below | in cuCIM read `getDeviceProperties()`, which is correct on both backends. The CuPy defect goes to the `cupy` project |

P7 matters more than its one failing test. `spline_filter1d` on complex data longer than 32768 samples divides by zero, and `_median_hist.py` compares its block and shared-memory needs against 0, so a histogram median over many bins (16-bit data) warns and falls back to the slower sorting path.

Residual failures that are not port defects, to be handled in the tests:

- `test_fundamental_matrix_estimation`, `test_essential_matrix_estimation`: right answer with the opposite overall sign, which an SVD does not define.
- `test_random_noise` (2): fixed values from NVIDIA's random stream.
- 3D `test_image`, `test_area_convex_and_solidity` (5): the random blobs now include one that is a single voxel thick, the QHull case the test comments already name; scikit-image is the wrong side.
- `test_ndimage_cache` (9 errors): the test's own busy-wait kernel is NVIDIA assembly. Rewrite the wait for HIP so the cache tests run.
- `test_spline_prefilter` fp64-ratio (4): CuPy's HIP build has no such attribute.
- `test_random_walker` mode `bf` (4): CuPy has no `spsolve` on ROCm (`csrlsvqr`).
- `test_corner` eigenvalue reference (2): `cp.linalg.eigvalsh` on a batch of 262144 3x3 matrices returns `rocblas_status_internal_error`; 32768 works. Only the test's reference uses it. A ROCm or CuPy defect to reduce, not a cuCIM one.
- `test_pyramids` sigma sequence (1): passes with `-ffp-contract=off`, so FMA contraction. A HIP-only tolerance.
- `test_template` bounding value (1): 1.0000029 against 1 + 1e-7. Not contraction (it fails with it off too); cause open.
- `test_j_invariant` (7): a PyWavelets built for another NumPy in this job's venv, nothing to do with the port.

## Library replacements

### nvJPEG to rocJPEG (cuslide)

- New `rocjpeg_processor.{h,cpp}` beside the nvJPEG one, same interface, chosen in CMake.
- rocJPEG has no JPEGTables call. Splice the tables into each tile's stream on the host.
- `rocJpegStreamParse` reads host memory, so tiles are read to host memory first. The GDS-to-device input path cannot feed the decoder; say so in the README.
- YCbCr tiles decode to RGB directly. RGB-photometric tiles (Aperio) decode natively and pass through a small interleave kernel: the one device kernel, built for all targets with `--offload-compress`.
- Decode into a padded staging buffer: rocJPEG writes in multiples of 8 pixels, past a tight pitch.
- **CPU fallback, named**: libjpeg-turbo, already in cuslide, for what the hardware cannot decode (progressive, extended, CMYK, 4:1:1, below 64x64). The decision comes from `rocJpegGetDecoderCaps` and the header, per tile, with one warning that names the reason. Any other rocJPEG failure is an error, never a silent fallback.
- JPEG 2000, LZW and deflate stay on cuslide's CPU codecs, as they are on CUDA in this plugin. ROCm has no library for them.
- Reject a JPEG with no scan data on the host before it reaches the decoder: such a stream hangs the video engine. Never test this on a shared GPU.
- The device id comes from the requested device, not 0.

### nvImageCodec (cuslide2)

No ROCm equivalent exists, so cuslide2 needs our own implementation of the internal interface it calls: `decode_ifd_region_nvimgcodec`, `schedule_batch_decode`/`wait_batch_decode`, and `TiffFileParser`/`IfdInfo`.

- TIFF structure and metadata: libtiff, which cuslide already builds.
- JPEG tiles: the rocJPEG processor above, shared by both plugins.
- JPEG 2000, LZW, deflate: cuslide's CPU codecs, named as CPU.
- cuslide2 is opt-in today (`ENABLE_CUSLIDE2=1`), and upstream says it will replace cuslide. That makes it in scope, but second. Deferring it is Jeff's call (question 3), not the porter's.

### cuFile to hipFile

- `cufile_stub.cpp` dlopens `libhipfile.so.0` in the HIP build. All 13 functions exist with matching signatures (hipFile 0.6.0).
- Tested here: driver open works; register and read work with and without `O_DIRECT`. **`hipFileDriverGetProperties` returns error 5030**, and cuCIM then leaves its cache sizes unset. Fall back to cuCIM's own defaults in that case.
- Where hipFile cannot use direct storage, it and cuCIM's existing POSIX path take over. That is upstream's behavior on CUDA too.

### CCCL memory resource

Upstream uses CCCL 3.7's `cuda::mr`. ROCm 10.2's `hipccl` is CCCL 3.0.2: `resource_ref` compiles there behind an experimental macro, but `any_resource`, `<cuda/stream>`, `<cuda/devices>` and `<cuda/memory_pool>` do not exist. The shim headers implement the few types cuCIM uses, with the pool on `hipMallocAsync`/`hipFreeAsync`. `test_device_resource.cpp` is the acceptance test. Do not mix in hipccl's own `cuda/` headers.

### `dynlib/helper.h`

Delete it and write a fresh header, in its own commit, first. Users: `cpp/src/core/cucim_plugin.{h,cpp}`, **and also `gds/include/cufile_stub.h` and `gds/src/cufile_stub.cpp`**, plus the listing at `cpp/CMakeLists.txt:47`. Write it from the call sites, not from the old file: `LibraryHandle`, `load_library` (one name or a list, with flags), `get_library_symbol<T>`, `unload_library`, `get_last_load_library_error`. Verify the CUDA build with nvcc.

## File-by-file change list

1. `cpp/include/cucim/dynlib/helper.h`: delete and replace (own commit).
2. `cpp/cmake/hip/` (new): shim headers. HIP build only.
3. `CMakeLists.txt`, `cpp/`, `gds/`, `cpp/plugins/*/`, `python/`, and the `tests/`, `benchmarks/`, `examples/cpp/` CMake files: the option, the runtime target, RPATH.
4. `gds/src/cufile_stub.cpp`, `cpp/src/filesystem/cufile_driver.cpp`: hipFile names, properties fallback.
5. `cpp/plugins/cucim.kit.cuslide/`: rocJPEG processor, interleave kernel, selection in `tiff/ifd.cpp`.
6. `cpp/plugins/cucim.kit.cuslide2/`: codec layer replacement; no nvImageCodec fetch or dlopen in the HIP build.
7. `cpp/plugins/cucim.kit.cumed/`: runtime target only.
8. `python/cucim/src/cucim/skimage/`: P1 to P7.
9. `python/cucim/src/cucim/clara/__init__.py`: VA-API driver lookup for wheel installs, HIP only.
10. `python/cucim/pyproject.toml`, `setup.py`, `run`: ROCm wheel name and dependencies, `make -j` that honors `MAX_JOBS`.
11. Tests: the residual list above, each gated on HIP.
12. `README.md`: ROCm build and install section, including what decodes on the CPU.

## Build commands

Dependencies in a Python 3.12 venv: MOAT's CuPy wheel (below), `rocm[libraries,devel]==10.2.*` with the host's device package from the same index, `cmake>=4.3,<4.5`, `nanobind>=3.1,<3.2`, `ninja`, and `nasm` or `yasm` for libjpeg-turbo.

    export ROCM_PATH="$(rocm-sdk path --root)"
    export CMAKE_PREFIX_PATH="$ROCM_PATH" MAX_JOBS=<physical cores, 48 here>
    ./run build_local all release    # with CUCIM_ENABLE_HIP=ON passed through
    python -m pip wheel python/cucim -w dist --no-deps --no-build-isolation

`./run` calls `make -j $(nproc)`, which is 384 on this host; it must be capped before the first build. rapids-cmake and several dependencies are fetched from GitHub at configure time.

**GPU targets**, all 25 Linux targets of ROCm 10.2: gfx908, gfx90a, gfx942, gfx950, gfx1010, gfx1011, gfx1012, gfx1030, gfx1031, gfx1032, gfx1033, gfx1034, gfx1035, gfx1036, gfx1100, gfx1101, gfx1102, gfx1103, gfx1150, gfx1151, gfx1152, gfx1153, gfx1200, gfx1201, gfx1250. The default for a source build is the host's GPU; the wheel names the full list.

**Wheel**: built in manylinux_2_28, `py3.12+` abi3, distribution `cucim-rocm-10-2` (question 4), import name `cucim`, label `+rocm10.2.amd0`. No ROCm version in the source. RPATH `$ORIGIN/../../_rocm_sdk_core/lib`; ROCm libraries are excluded from auditwheel and never bundled. Depends on `cupy-rocm-10-2`.

## Test plan

### Installing CuPy (every validator)

Uninstall any other CuPy first, then, on gfx942 with Python 3.12:

    pip install \
      "https://github.com/ROCm/cupy/releases/download/v14.2.0-amd0/cupy_rocm_10_2-14.2.0%2Brocm10.2.amd0-cp312-cp312-manylinux_2_28_x86_64.whl" \
      "rocm[device-gfx942]==10.2.*" \
      --extra-index-url https://stable.repo.amd.com/rocm/whl-next/

Use `device-gfx1100` on a gfx1100 card. The package is not on PyPI, so it must be installed by URL before the cuCIM wheel. `status.json` records the dependency as `cupy`, unchanged.

### Suites

1. `python -m pytest src` in `python/cucim` (skimage, core). About 17,700 tests; the baseline to beat is the table above. Run in shards: measured here, six shards of 10 workers on one MI300X finish in about 6.5 minutes.
2. `python -m pytest tests` (clara readers, cache, cuslide2, integration), once with the default plugin and once with `ENABLE_CUSLIDE2=1`.
3. C++: `cucim_tests`, `cuslide_tests`, `cuslide2_tests`, `cumed_tests`, with `CUCIM_TESTDATA_FOLDER` set. The benchmarks and `tiff_image` must build and start.
4. Install test in a venv with only runtime ROCm wheels, no devel: import, one CPU read, one GPU read. The runtime wheels name the VA-API driver differently from the devel wheel, so this can fail while everything else passes.
5. Beside torch: `import torch`, then `read_region(num_workers=2)`; and `nm -D libcucim.so | grep tf::` prints nothing.
6. CUDA no-regression: compile everything with nvcc on a fleet host that has it. This host has none.

A `hipErrorLaunchFailure` poisons its process: every later test in that worker fails too. Find the first failure per worker and rerun it alone.

Platforms: linux-gfx942 (wave64) and linux-gfx1100 (wave32) at the same commit. gfx90a is a useful extra because its video engine differs.

### Sample data

| data | licence | use |
|---|---|---|
| generated TIFFs (`test_data/gen_images.sh`, pytest fixtures) | none needed | most reader tests |
| `generic_tiff_000.tif` (TCGA, via TUPAC) | CC BY 3.0 | C++ reader tests |
| `philips_tiff_000.tif` (Camelyon16) | CC0 | C++ reader tests |
| Aperio SVS from TCGA | CC BY 3.0 | RGB-photometric JPEG, the interleave path |

Upstream keeps the two named TIFFs in a private image. Generate files with the same layout where possible, and record any public slide used, with its licence, in `notes.md`. Commit no slide to the fork.

## Risk list

- **wave32 has never been run.** The CuPy kernels were read, not executed, there. Watch the spline kernel (P3), `_pba_2d`/`_pba_3d` and `_separable_filtering`, which size work from `warpSize`, and `histogram_median`. `Device().attributes["WarpSize"]` is wrong (P7); `getDeviceProperties` is right.
- **rocJPEG on gfx1100 is unprobed.** The capabilities above are from MI300X. Run the capability query there before the first decode; no decoder means the CPU path, reported as such.
- **hipFile exports Taskflow symbols**, and so would a cuCIM built with default visibility: `amd-hipcim` crashes in its worker threads when torch loads hipFile first. Upstream's hidden visibility prevents it. Do not relax it.
- **VA-API driver lookup** in runtime-only installs (suite 4). A machine that lists an integrated GPU first can also break rocJPEG initialization.
- **`rocJpegCreate` is expensive**; reuse handles, and release them before the HIP runtime shuts down.
- **Out-of-range float-to-integer conversion** (P6) can hide elsewhere: the suite only catches the cases it tests.
- **Wide base**: upstream moves quickly, and pending upstream work adds compiled CUB extensions through the empty `CUCIM_SKIMAGE_EXTENSION_TARGETS` hook. Stay on the recorded commit until review passes.

## How MONAI consumes it

MONAI imports `cucim` (`from cucim import CuImage`, `cucim.skimage`), so the import name must not change. Its environment installs MOAT's CuPy by URL, then this wheel, on Python 3.12 or later. The check is MONAI's own reader, transform and metric tests with our wheel and **no `LD_PRELOAD`**, including the two malformed-file reader tests that `amd-hipcim` fails (`TestCuCIM.test_read_malformats_2` and `_3`: the error is never raised). gfx1100 is the reason for this port, so MONAI on gfx1100 closes it. MONAI needs `skimage` and the default cuslide reader; it does not need cuslide2.

## Phase order

1. Fast-forward the mirror and `moat-port`; replace `helper.h`; nvcc compile.
2. CMake option, shims, `libcucim`, memory resource, bindings. Exit: `cucim_tests` passes and `import cucim` works.
3. `cucim.skimage` P1 to P7 and the residual tests.
4. cuslide on rocJPEG, hipFile. Exit: reader tests pass on the GPU. **MONAI can start here.**
5. cuslide2 codec layer.
6. Wheel, runtime-only install test, README.

Phases 2 and 3 are independent. A wave32 smoke run of phase 3 is worth doing before review, not after.

## Release lines

Upstream's oldest release branch from 26.08 on is `release/26.08` (796d9c7e70a716a75d531ce2f093dcaa3298612f; tag v26.08.00). `release/26.10` and `release/26.12` also exist.

26.08 is **not** the development line minus a few commits. It has pybind11 instead of nanobind, a CXX-only CMake project, nvImageCodec 0.9, no CCCL memory resource, no warp-shuffle spline kernel and no `histogram_rank.cu`.

| from this plan | carries to 26.08 |
|---|---|
| `helper.h`, hipFile, rocJPEG processor, cuslide2 codec layer | nearly as is |
| P1, P4 to P7 | where the code exists; re-run the suite to see |
| P2, P3, memory resource shims | not needed |
| CMake | redo against the older files |
| bindings | nothing to port in either; different build |

`release/26.12` differs from the base by 27 files (+90/-100), so it is almost a copy of this line. `release/26.08` to `release/26.10` is 63 files (+8817/-423). The delta from 26.10 to 26.12 is the large one.

No release-line project was scaffolded; that is question 2.

## Open questions

1. Which platform the porter starts on. Recommendation: gfx942.
2. Whether and when to scaffold the release lines. Recommendation: `cucim-26.08` once this line passes review.
3. Whether cuslide2 is in the first deliverable. Recommendation: in scope, as phase 5, without holding up MONAI.
4. The wheel's distribution name. Recommendation: `cucim-rocm-10-2`.
5. Whether the CuPy attribute defect gets a CuPy fix now. Recommendation: yes, in the `cupy` project; cuCIM works around it either way.
