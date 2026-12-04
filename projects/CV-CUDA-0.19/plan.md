# CV-CUDA-0.19 plan

## Project

- Name: `CV-CUDA-0.19`, release line of CVCUDA/CV-CUDA 0.19, beside the `CV-CUDA` development line (open upstream PR CVCUDA/CV-CUDA#293, `moat-port` frozen at `310dd19d`).
- Upstream: https://github.com/CVCUDA/CV-CUDA, tag `v0.19.0` = `3c06df7feb75` (`upstream_tag`). Upstream `main` is the same commit on 2026-12-04 (`git rev-list --count v0.19.0..upstream/main` = 0).
- Fork: https://github.com/AMD-Ecosystem/CV-CUDA. Pristine mirror `mirror-v0.19` and port branch `release/0.19.0.amd0` both sit at `3c06df7feb75` today.
- Delivery: `fork-release`, tag format `v{version}+rocm10.2.{rev}`, so the first release is tag `v0.19.0+rocm10.2.0` and wheel version `0.19.0+rocm10.2.0`. Sign-off is an in-fork review PR `release/0.19.0.amd0` -> `mirror-v0.19`, never merged.
- Binding rulings: release line ruled by jeff 2026-12-03 (wheel hosting program). The port is the development line's own commits replayed onto `v0.19.0` (notes.md). Build matrix ruled 2026-12-03 (hosting survey plan, "Rulings (jeff, 2026-12-03)"): py3-none-any where the package allows it, otherwise latest stable torch (2.15), Python 3.10-3.13, Linux x86_64, one binary covering all GPU archs (as for warp), plus Windows for every project without a Windows waiver. No hosted index yet (deferred by jeff 2026-12-03): wheels ship as GitHub release assets with pinned install commands.

All commit, count and tree facts below were produced in `projects/CV-CUDA-0.19/src` (fork clone, `upstream` remote = CVCUDA/CV-CUDA) on 2026-12-04; the replay was done in a local scratch worktree and nothing was pushed.

## Existing AMD support

Classification: **improvable; our own development line is the authoritative base.** `AMD-Ecosystem/CV-CUDA` `moat-port` (`310dd19d`) is the MOAT HIP port, review-passed, validated at `310dd19d` on linux-gfx90a (wave64) and linux-gfx1201 (wave32), linux-gfx1100 last at `358edc33`, CUDA objects proven identical to upstream v0.19.0 by nvcc 12.8 (notes of `CV-CUDA`, "CUDA compile check 2026-11-24 (c)"). Its Windows gate is waived (jeffdaily 2026-11-18: `src/nvcv/util/SymbolVersioning.hpp` emits ELF `.symver` for every public entry point, clang-cl rejects it). Its scope is the C++ libraries and C++ tests only: Python bindings were never built (`-DBUILD_PYTHON=0`; scope decision recorded in the dev-line notes, "R7 -- roctx lesson corrected"). No other AMD port exists. Upstream ships `cvcuda-cu12`/`cvcuda-cu13` wheels only.

## Build classification

`cmake` (already recorded). Top-level `CMakeLists.txt` with `enable_language(CUDA)`; Python bindings are nanobind modules built as one CMake `ExternalProject` per Python version (`cmake/BuildPython.cmake:88-105`, `python/CMakeLists.txt:40-49`), packaged by `python/build_wheels.sh` (setuptools + `wheel tags` + auditwheel).

## Port strategy

Strategy A (compat header + `LANGUAGE HIP` retag), inherited unchanged from the development line: `USE_HIP` option, `cmake/hip/` forwarding headers, `CvCudaHipCompat.h` force-included on every C++/HIP TU, `CUDA::*` targets mapped to `hip::host`/`roc::*`. This line adds two pieces the development line does not have: the Python bindings under HIP, and the release wheel.

## Replay of the development line onto v0.19.0

The development line is 29 non-merge commits plus two upstream merges (`4837d17c`: v0.17.0, `30096dfc`: v0.19.0) on top of a June base (`ef50300b`, v0.16.0+1). The second parent of `30096dfc` is exactly `v0.19.0`, and no upstream commit follows it, so `git diff v0.19.0 origin/moat-port` is precisely our delta (90 files, +2071/-439) and the release branch's target tree is the `310dd19d` tree.

### Which commits apply, which conflict

Command: cherry-pick each commit, in order, onto `v0.19.0` (`git cherry-pick <c>`, `--skip` on conflict).

Pre-merge commits (written against v0.16/v0.17; 11):

| commit | title | onto v0.19.0 | cause |
|---|---|---|---|
| `b623dffa` | Add AMD GPU (HIP/ROCm) build for CV-CUDA operators | CONFLICT, 20 files | upstream deleted `src/cvcuda/priv/legacy/` (7 of the files it edits) and rewrote ConfigCUDA.cmake, OpHQResize.cu (kernels moved to OpHQResizeKernel.cuh), OpMinMaxLoc.cu, OpCropFlipNormalizeReformat.cu, MathWrappersImpl.hpp, the priv and test CMakeLists, installation.rst; resolutions recorded in the `4837d17c` and `30096dfc` messages |
| `681ce6af` | docs: pass CMAKE_PREFIX_PATH | conflict (cascade) | edits the ROCm section `b623dffa` adds; content survives intact in `30096dfc` |
| `642b3526` | Auto-detect the HIP architecture | conflict (cascade) | edits the `USE_HIP` block; intact |
| `6f82cb89` | Map the runtime APIs the v0.17.0 code newly uses | conflict (cascade) | edits `cmake/hip/*` created by `b623dffa`; intact |
| `92cbcd1e` | Compile the operators added in v0.17.0 | CONFLICT | 2 of its files deleted upstream (legacy `gaussian_noise_util.cuh`, `resize_var_shape.cu`); OpBrightnessContrast/OpAdjustContrast rewritten in v0.18/v0.19 (re-done in `30096dfc` and `7cef6957`) |
| `a81c5717` | Keep the auto contrast reduction in 32-lane subgroups | **clean** | |
| `9174db47` | Correct the documented AMD architecture default | conflict (cascade) | docs section from `b623dffa`; intact |
| `a87da8c5` | Wait for the device zero fill before returning memory | conflict (cascade) | hunk sits next to `b623dffa`'s DefaultAllocator.cpp change; intact |
| `65834c23` | Give the homography refinement a whole wavefront | conflict (cascade) | `CvCudaHipCompat.h`; intact |
| `be328991` | Format the lines this branch adds | CONFLICT (partly obsolete) | one of its files (legacy `resize_var_shape.cu`) deleted upstream |
| `358edc33` | Finish formatting the resize kernel | **obsolete** | only touches legacy `resize_var_shape.cu`, deleted upstream; nothing to carry |

"Intact" was checked by reverting each commit from the `30096dfc` tree: `681ce6af`, `642b3526`, `6f82cb89`, `9174db47`, `a87da8c5`, `65834c23` revert cleanly, so their content is in that tree as written; `b623dffa`, `92cbcd1e`, `be328991`, `358edc33` do not (reworked by the merges), and `a81c5717`'s revert overlaps `be328991`'s formatting of the same lines.

Post-merge commits (written against the v0.19.0-based tree; 18): `5f91964a`, `7cef6957`, `7133a17b`, `2c08d77c`, `8da17190`, `c610c9ca`, `ff752787`, `f2ea4e0a`, `7f87d4ba`, `8f6c1884`, `db84d5c5`, `b3af16f6`, `b6e99983`, `42dca3a1`, `4237e85b`, `e7a9d2c5`, `0df47dbb`, `310dd19d`. Onto the bare tag, 6 conflict (cascade: `5f91964a`, `7cef6957`, `2c08d77c`, `8da17190` on files the pre-merge work creates; `b3af16f6` removes a barrier `b623dffa` added) and 12 apply; **onto the replayed pre-merge base below, all 18 apply cleanly.**

### Replay procedure (porter)

1. On `release/0.19.0.amd0` (= `v0.19.0`), one commit carrying the pre-merge work as the development line resolved it against v0.19.0: `git checkout 30096dfc -- . && git commit` (59 files, +1226/-111). The pre-merge series cannot be replayed commit by commit without re-doing the 2026-08 and 2026-11 merge resolutions by hand, and 10 of its 11 commits conflict or are obsolete. Title `[ROCm] Add AMD GPU (HIP/ROCm) build for CV-CUDA operators`; the body says it carries the commits listed above as resolved against v0.19.0 (naming each by subject), keeps the AI disclosure and a Test Plan, and says the commit alone does not build for ROCm (the operators v0.18/v0.19 added get their HIP handling in the next commits, as on the development line). A fresh message also drops the old `b623dffa` body's jargon hit.
2. `git cherry-pick -x` the 18 post-merge commits in order (list above). Messages stay as written; jeff ruled 2026-11-24 that the corrected staging messages are kept as is.
3. Check: `git diff origin/moat-port` on the branch is empty (it was in the scratch replay: 0 lines). Push `release/0.19.0.amd0`.
4. Then the new work (next sections), as separate commits on top.

Because step 3's tree is byte-identical to `310dd19d`, the C++ libraries and C++ tests are the development line's validated code; the validators still validate this project's own commits (evidence does not carry across projects), and the wheel adds new code.

## New work in this line: Python bindings under HIP

The surface (from `grep` over `python/`, v0.19.0): 185 C++ files in `python/common` and `python/mod_cvcuda`, all host code (`.cpp`/`.hpp`, no kernels). CUDA runtime use: `cudaStream_t` (96 sites), `cudaGetDevice`/`cudaSetDevice`, `cudaStreamPerThread`, `cudaStreamLegacy`, events, `cudaStreamWaitEvent`, `cudaPointerGetAttributes`, `cudaMemcpy2D(Async)`, `cudaMemset2D`, `cudaHostAlloc`, `cudaMemGetInfo`, `cudaStreamIsCapturing`; driver API `cuStreamIsCapturing`, `cuPointerGetAttribute`; NVTX ranges (`NvtxRange.hpp`); links `CUDA::cudart_static` and `CUDA::cuda_driver` (`python/mod_cvcuda/CMakeLists.txt:161-171`).

Changes (all guarded by `USE_HIP`, CUDA path untouched):
- `cmake/BuildPython.cmake`: forward `USE_HIP`, `CMAKE_PREFIX_PATH`, the compat directory and the force-include flag into `PYPROJ_COMMON_ARGS`; the sub-projects are separate CMake projects and inherit none of the top-level HIP setup.
- `python/CMakeLists.txt` and `python/mod_cvcuda/CMakeLists.txt`: under `USE_HIP`, skip `find_package(CUDAToolkit)`, `find_package(hip)`, and map `CUDA::cudart_static`/`CUDA::cuda_driver` to `hip::host` as the top level does. Factor the top-level mapping into one small `cmake/ConfigHIP.cmake` only if the duplication is more than a few lines.
- `cmake/hip/CvCudaHipCompat.h`: the missing names (`cudaStreamLegacy` -> `hipStreamLegacy`, `cuStreamIsCapturing`, `cuPointerGetAttribute`, `cudaErrorStubLibrary`, `cudaHostAllocPortable`, whatever the first compile reports). Check each against ROCm 10.2's headers.
- DLPack: `python/mod_cvcuda/nvcv/DLPackUtils.cpp:140,196,284-286`, `ExternalBuffer.cpp:849`, `Image.cpp:1147` use `kDLCUDA`. On HIP, export `kDLROCM` and accept `kDLROCM`/`kDLROCMHost` on import, because PyTorch ROCm and CuPy ROCm tag their tensors `kDLROCM`; without this every `torch.from_dlpack(cvcuda_tensor)` and `cvcuda.as_tensor(torch_tensor)` round trip fails. `__cuda_array_interface__` needs no change (PyTorch ROCm and CuPy ROCm both provide it with HIP pointers).
- Operators scoped out of the ROCm library (OSD, BndBox, BoxBlur; see Q1) must also be left out of the module: filter `operators/OpOSD.cpp`, `OpBndBox.cpp`, `OpBoxBlur.cpp`, `OsdElement.cpp` and their registrations in `python/mod_cvcuda/Main.cpp` (`ExportBoxBlur`, `ExportOSD` at :592-594, `ExportOpOSD`, `ExportOpBndBox`, `ExportOpBoxBlur` at :624-632, the `OsdElement.hpp` include at :48), or the module fails to link.
- `tests/cvcuda/nvtx_probe` (behind `BUILD_TESTS_PYTHON AND BUILD_PYTHON`) uses the NVTX injection API (`NvtxGetExportTableFunc_t`, `NVTX_ETID_CALLBACKS`), which roctx does not have; leave it out of the ROCm build and let `test_nvtx_markers.py` skip when the probe library is absent, if it does not already. That is one test file, named as unported in the release notes.

## New work in this line: the wheel

Matrix (ruling applied to this package): CV-CUDA's module links the C++ libraries, so it cannot be py3-none-any; it does not link torch, so the torch axis does not apply. One wheel per platform carrying four extension modules, as upstream's `build_wheels.sh` already does for a partial Python set (multi-version tag): **`cp310.cp311.cp312.cp313`, Linux x86_64, one wheel**, every ROCm 10.2 Linux GPU target in the one binary. Windows: none, if the waiver is recorded for this line (Q3).

ROCm: built against and pinned to ROCm 10.2, as the tag format says and as warp-1.14 was ruled (2026-11-18): TheRock wheels `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel]==10.2.*"` in the job's own venv, ROCm root from `rocm-sdk path --root`; `Requires-Dist: rocm[libraries]>=10.2,<10.3` (libcvcuda links hipBLAS and hipSOLVER, so the runtime alone is not enough; the porter confirms the extra's name). `CMAKE_HIP_ARCHITECTURES` = every target ROCm 10.2 supports on Linux (warp precedent: gfx908, gfx90a, gfx942, gfx950, gfx1010-1012, gfx1030-1036, gfx1100-1103, gfx1150-1153, gfx1200, gfx1201, gfx1250), derived from the installed SDK rather than hard-coded twice.

Changes:
- `python/setup.py.in`, `pyproject.toml.in`, `README.md.in`, `build_wheels.sh`: under `USE_HIP`, the distribution name (Q2), the `.libs` directory name, ROCm classifiers instead of the NVIDIA CUDA ones, `Requires-Dist: rocm[...]`, and a README that gives the ROCm install command. Version: `-DPYTHON_WHEEL_VERSION_SUFFIX=+rocm10.2.0` (existing hook, `cmake/BuildPython.cmake:184`), giving `0.19.0+rocm10.2.0`.
- `build_wheels.sh`: auditwheel must not vendor the ROCm runtime and libraries (`--exclude 'libamdhip64.so*' --exclude 'libhipblas.so*' --exclude 'libhipsolver.so*' --exclude 'librocblas.so*' ...`, all of them found by `ldd`), and the extension's RUNPATH must find the TheRock libraries at run time (as ROCm PyTorch wheels do: a preload in `__init__.py` through `rocm_sdk`, or RUNPATH entries relative to site-packages; the porter picks one and records why).
- Build container: manylinux_2_28 (TheRock's manylinux image), Python 3.10-3.13 interpreters present, as `build_wheels.sh` requires `python3.1x` on PATH.

## CUDA surface inventory

The C++ library surface is the development line's, unchanged; its inventory and fault-class analysis are in `git show origin/port/CV-CUDA:projects/CV-CUDA/plan.md` and that project's notes (texture-pitch clamp, warp-level code in 32-lane groups on wave64, `-ffp-contract=on` plus explicit FMA macros, `__fsqrt_rn`, cub -> hipCUB, cuBLAS/cuSOLVER -> hipBLAS/hipSOLVER, cuRAND -> hipRAND, NVTX -> roctx). `surface.json` (generated at `3c06df7feb75`: 130 CUDA files, 40 components) adds the Python module, the Python test suite, the wheel and the OSD operator group as planner entries.

## Risk list

1. **Fat binary across wave32 and wave64.** The development line validated one-arch builds only. Any host code that picks a launch shape from a compile-time wavefront width would be wrong in one half of a fat binary. The delta queries `hipDeviceAttributeWarpSize` at run time (OpFindHomography) and keeps warp-level code in 32-lane groups; the validator still runs the same wheel on a wave64 and a wave32 GPU.
2. **Build time and size for ~25 targets.** One arch builds 377 targets in minutes; 25 code objects per kernel multiply device compile time and `libcvcuda.so` size. Measure both; bring jeff the numbers if unreasonable (warp ruling), do not shorten the list.
3. **gfx908/gfx1010-1036/gfx1150-1153/gfx1250 are compile-only.** Release notes name which targets ran on hardware.
4. **ROCm 10.2 vs the SDKs the development line used** (7.16 on gfx90a, 10.1 on gfx1201). New compiler, possibly new codegen around the FMA fusion the development line pinned to nvcc's results; the bit-exact residual (copy races, CVCUDA/CV-CUDA#309) may move.
5. **DLPack device type** (above); silent if missed, because CuPy and torch both still accept `__cuda_array_interface__`, so only the DLPack tests catch it.
6. **auditwheel vendoring ROCm** (a multi-GB wheel, or two ROCm runtimes in one process).
7. **Python test dependencies on ROCm**: CuPy (43 test files import it; upstream CuPy supports ROCm on Linux, no MOAT build needed per the `cupy` project's "Install as a dependency"), PyTorch ROCm 2.15 for 6 test files. Check the CuPy ROCm wheel for ROCm 10.2 exists; if not, build CuPy from source in the job venv (authorized dependency build).
8. Multi-GPU test (`test_multi_gpu.py`) needs two GPUs; free-threading tests need 3.14t, which is outside the matrix.

## File-by-file change list (new work only; the replay is above)

- `cmake/BuildPython.cmake`: forward HIP configuration to the per-Python sub-builds.
- `python/CMakeLists.txt`, `python/common/CMakeLists.txt`, `python/mod_cvcuda/CMakeLists.txt`: HIP target mapping; OSD group filtered.
- `python/mod_cvcuda/Main.cpp`: OSD group registrations guarded.
- `python/mod_cvcuda/nvcv/DLPackUtils.cpp`, `ExternalBuffer.cpp`, `Image.cpp`: `kDLROCM` on HIP.
- `cmake/hip/CvCudaHipCompat.h` (and possibly `cmake/hip/cuda.h`): names the bindings use.
- `tests/cvcuda/CMakeLists.txt`: `nvtx_probe` out of the ROCm build; `tests/cvcuda/python/CMakeLists.txt`/`cvcuda_test_python.in`: OSD-group test files out of the ROCm run.
- `python/setup.py.in`, `pyproject.toml.in`, `README.md.in`, `build_wheels.sh`: ROCm package metadata, naming, auditwheel excludes, runtime library lookup.
- `docs/sphinx/installation.rst`: the ROCm section drops `-DBUILD_PYTHON=0` and gains the wheel build command and the pinned install command.

## Build commands

C++ build and tests (development-line recipe; TheRock ROCm 10.2 in the job venv; one arch for iteration):

```bash
ROCM_ROOT=$(rocm-sdk path --root)
cmake -S src -B build-hip -G Ninja -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx942 \
  -DCMAKE_PREFIX_PATH="$ROCM_ROOT;<job>/deps/prefix" \
  -DBUILD_PYTHON=OFF -DBUILD_TESTS=ON -DBUILD_TESTS_CPP=ON -DBUILD_TESTS_PYTHON=OFF \
  -DBUILD_TESTS_WHEELS=OFF -DBUILD_BENCH=OFF -DBUILD_DOCS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-hip -j"$MAX_JOBS"
```

Wheel (final spelling is the porter's; the documented `build.sh` path must produce it):

```bash
CVCUDA_BUILD_JOBS=$MAX_JOBS ./build.sh release build-rel -DUSE_HIP=1 \
  -DCMAKE_HIP_ARCHITECTURES="<every ROCm 10.2 Linux target>" -DCMAKE_PREFIX_PATH="$ROCM_ROOT" \
  -DPYTHON_VERSIONS="3.10;3.11;3.12;3.13" -DPYTHON_WHEEL_VERSION_SUFFIX=+rocm10.2.0
# -> build-rel/python3.x/... and python/repaired_wheels/<name>-0.19.0+rocm10.2.0-cp310.cp311.cp312.cp313-...-manylinux_2_28_x86_64.whl
```

## Test plan

On every gate platform (wave64: linux-gfx942 or gfx90a/gfx950; wave32: linux-gfx1100 or gfx1201), from the one release wheel, not a per-arch build:
1. C++ suites from the fat-binary build tree (same tree the wheel packs): `cvcuda_test_unit`, `nvcv_test_types_unit`, `nvcv_test_types_system`, `nvcv_test_cudatools_system`, `cvcuda_test_system`. Bar: the development line's at `310dd19d` (gfx90a: unit 63/1/0; cudatools 1182/1188, the two documented clusters; system 7799/18/16, all in the copy-race family of CVCUDA/CV-CUDA#309 plus `OpGammaContrast.varshape_correct_output/d1d45083`). Any failure outside those families is a regression.
2. Wheel checks: `unzip -l` shows four `cvcuda/_cvcuda.cpython-31x-x86_64-linux-gnu.so` (module `OUTPUT_NAME _cvcuda`, `python/mod_cvcuda/CMakeLists.txt:40`), `libcvcuda.so`/`libnvcv_types.so` in the `.libs` dir, no `libamdhip64`, `libhipblas`, `librocblas`; `strings` on `libcvcuda.so` lists every target of the ruled list.
3. Install the artifact: for each of Python 3.10, 3.11, 3.12, 3.13, a fresh venv, `pip install "rocm[libraries]==10.2.*"` from the TheRock index and then `pip install <wheel>`; `python -c "import cvcuda; print(cvcuda.__version__)"` prints `0.19.0+rocm10.2.0`.
4. Python suite against the installed wheel (not the build tree): `pytest tests/cvcuda/python` with numpy, CuPy ROCm and PyTorch ROCm 2.15 installed, one full run on Python 3.12 and an import-plus-smoke run (`test_tensor.py`, `test_image.py`, `test_opresize.py`, `test_interop_cai_stream.py`, the DLPack tests) on 3.10, 3.11 and 3.13. Upstream's runner is `cvcuda_test_python` (`tests/cvcuda/python/cvcuda_test_python.in`). Record pass/fail/skip counts and each skip's reason.
5. CPU-only regression: `pytest` tests that need no GPU (enum, datatype, format tests) green as on CUDA.
6. CUDA compile: before review, an nvcc configure and build of the release branch on an nvcc host (mi355), with `-DBUILD_PYTHON=ON`, so the Python CMake changes are proven inert for CUDA.

## Open questions for jeff

Q1. **OSD, bounding box and box blur.** The development line leaves these three operators (and their Python bindings and tests) out of the ROCm build. The original reason (a prebuilt CUDA-only cuOSD library) is gone since v0.17.0: they are now built from in-tree source (`OpOSD.cu`, `OsdRenderer.cu`, `textbackend/`), and the cut was kept on the development line only to avoid changing the open PR's scope. Options: (a) ship 0.19.0+rocm10.2.0 with the development line's scope and name the three operators as missing in the release notes, registering a deferred item to port them on the development line first; (b) port them in this line (new HIP work with no development-line counterpart, which a later release line would then have to carry separately). Recommendation: (a). The porter does the replay and the Python work under (a) and stops before review until this is answered, since a partial port needs your ruling.

Q2. **Wheel distribution name.** Upstream names wheels by CUDA major (`cvcuda-cu12`, `cvcuda-cu13`, import name `cvcuda`). Options: (a) `cvcuda-rocm10` (parallel naming, no PyPI project of that name exists, so an extra `--find-links` source cannot be shadowed by PyPI the way `warp-lang` was); (b) keep a CUDA name with a `+rocm` local version (shadowed by PyPI's higher versions, and wrong for a ROCm build). Recommendation: (a).

Q3. **Windows waiver for this line.** The `windows` gate is waived on `CV-CUDA` (jeffdaily 2026-11-18, ELF `.symver` in `SymbolVersioning.hpp`), and v0.19.0 still has the same unguarded `.symver` code, but this project carries no waiver and has a `windows-gfx1151` platform. The ruled matrix includes Windows "for every project without a Windows waiver". Suggested: record the same waiver on `CV-CUDA-0.19` with the same evidence; no Windows wheel.

Q4. **Python 3.14.** Upstream builds 3.10-3.14 and 3.14t; the ruled matrix is 3.10-3.13. Following the ruling (no 3.14 module in the wheel) unless you widen it.
