# catboost-1.2 plan

## Project

- Name: `catboost-1.2`, release line of the `catboost` project (ruled by Jeff Daily 2026-12-03, ROCm wheel hosting program).
- Upstream: https://github.com/catboost/catboost, tag `v1.2.10` (`upstream_tag`) = commit `b1bd2a6d7721` ("CatBoost release 1.2.10", 2026-02-17). Upstream releases only as tags.
- Fork: https://github.com/AMD-Ecosystem/catboost-moat. Pristine copy `mirror-v1.2` (= `b1bd2a6d`, written only by `mirror-branch`); port branch `release/1.2.10.amd0` (`fork_branch`, currently also `b1bd2a6d`).
- Superseded 2026-12-04 (notes, "Release ruling 2026-12-04"): tag format `v{version}+rocm.{rev}`, no ROCm version in the source; the wheel label `+rocm<X.Y>`, the ROCm pin and archive names are stamped at build time (done 2026-12-05, e2313b44). Release commit 3 below is replaced by that, and review 2026-12-05 added the CLI archive, cp314 and the manylinux_2_28 target.
- Delivery: `fork-release`, tag format `v{version}+rocm10.2.{rev}`, so the first release is tag `v1.2.10+rocm10.2.0` with wheels versioned `1.2.10+rocm10.2.0`. Sign-off is an in-fork review PR `release/1.2.10.amd0` -> `mirror-v1.2`, never merged.
- Source of the port: the `catboost` development line (`moat-port` on the same fork, head `7c047b9b91`, validated on linux-gfx90a, linux-gfx1100, windows-gfx1101, windows-gfx1201 and windows-gfx1151; upstream PR catboost/catboost#3111 open). Its records: `git show origin/main:projects/catboost/{plan,notes}.md`.

## Existing AMD support

Our own development line is the only AMD effort (intake recorded no other; the dev-line plan's search found no upstream HIP/ROCm code or PR besides ours). Classification: **improvable, authoritative (ours), reused as the base.** Decision: replay the dev line's port commits onto `v1.2.10`, add the release-only packaging commits below, and build ROCm wheels. No re-port, no AMD-native rewrite (the dev-line plan's port-vs-rewrite decision stands: the GBDT histogram kernels are hand-written shared-memory/shuffle kernels, not CUTLASS/wgmma).

Delivery vehicle: catboost does not merge GitHub PRs (it imports into its internal monorepo; acceptance is our change appearing on master), and #3111 has had no maintainer response since 2026-06-10. Hence the release line; the PR stays open.

## Build classification

`cmake` (already recorded as `ext_type`). Unchanged from the dev line: root `CMakeLists.txt` dispatches per-platform `CMakeLists.<os>-<arch>[-cuda].txt` (generated from ya.make); `cmake/cuda.cmake` owns the GPU toolchain through the project's own `target_cuda_sources()` helpers; no torch anywhere. The Python package (`catboost/python-package/setup.py`) builds the `_catboost` and `_hnsw` extensions by calling the same CMake (`build/build_native.py`), or packages extensions prebuilt with CMake (`--prebuilt-extensions-build-root-dir`), which is how upstream's own release (`ci/build_all.py`) makes its wheels.

## Port strategy: replay the development line

### The development line's port commits

`git log --oneline a691fb75..origin/moat-port` (a691fb75 is the dev line's upstream base, 274 upstream commits past `v1.2.10`; `git merge-base --is-ancestor b1bd2a6d a691fb75` is true):

| Commit | Title | Onto `v1.2.10` |
|---|---|---|
| `4f42ad5415` | [ROCm] Add HIP/ROCm GPU backend for AMD GPUs (84 files, +1143/-181) | applies with 2 trivial conflicts (below); 82 of its 84 per-file patches apply byte-identically |
| `7c047b9b91` | [ROCm] Auto-detect the HIP architecture instead of pinning gfx90a (`cmake/cuda.cmake`, +5/-7) | applies cleanly |

Both commits are taken; nothing in the dev line is dropped. Upstream changed only 5 of the port's 84 files between the tag and the dev base (`git diff --name-status b1bd2a6d a691fb75 -- <port files>`): `CMakeLists.txt` (in-source-build guard, 382184d808), `cmake/cuda.cmake` (`--threads 0` -> `2` in the CUDA branch, 17023fbc78), `catboost/cuda/targets/kernel/dcg.cu` and `reduce.cu` (CUDA 13 compatibility, 5f87627a43), and the build doc (1ae64d6ba1, c0cc096984, 250885622d). Three auto-merge; two conflict.

Trial replay (scratch worktree at `b1bd2a6d`, `git cherry-pick 4f42ad5415 7c047b9b91`; nothing pushed) found exactly these conflicts:

1. `catboost/cuda/cuda_util/kernel/reduce.cu`, hunk 1. The dev line wraps upstream's `#include <cuda/std/version>` / `<cuda/functional>` block in `#if !defined(USE_HIP)`. That block was added after the tag (5f87627a43) and does not exist at `v1.2.10`. **Resolution: drop the hunk, keep the file's other four hunks** (the `<< <` -> `<<<` launch normalization, which hipcc needs: clang rejects the spaced form). At the tag, `reduce.cu` already tests `_LIBCUDACXX_CUDA_API_VERSION` without including `<cuda/std/version>`; on HIP that macro is undefined, so the `thrust::plus` fallback is taken, exactly as on the dev line. Trap: `git checkout --ours` on this file also throws away the four auto-merged chevron hunks; resolve by hand (or apply the dev-line diff of this file minus hunk 1, which applies with offset -10).
2. `catboost/docs/en/installation/build-native-artifacts.md`. The dev line inserted its "HIP/ROCm support" section after a "CUDA support" section that upstream added after the tag. **Resolution: insert only the "HIP/ROCm support" section** at the same place (after "Dependencies and requirements"); do not import upstream's later "CUDA support" section or its `build-cuda-architectures.md` include, which does not exist at the tag. The `-DHAVE_HIP` bullet in the CMake options list auto-merges.

Verification the porter repeats after the replay: for every file in `git diff --name-only a691fb75 7c047b9b91`, `git diff a691fb75 7c047b9b91 -- <f> | git patch-id --stable` equals `git diff b1bd2a6d HEAD -- <f> | git patch-id --stable`, except exactly those two files. The trial got that result (84 files, +1137/-181).

Use `git cherry-pick -x` so each commit names its dev-line source, and add one line to the first commit's body saying what was adapted (the two resolutions). Keep the dev-line titles. The `Test Plan` in the replayed body names ROCm 7.2.1 and gfx90a; the porter updates it to the commands and results of this line's validation (ROCm 10.2), since the body describes this commit.

### Release-only commits (new on this line)

3. `[ROCm] Version the AMD GPU build as 1.2.10+rocm10.2.0`: `catboost/python-package/catboost/version.py` `VERSION = '1.2.10+rocm10.2.0'`, so `catboost.__version__` and the wheel metadata agree (setup.py reads it via `get_catboost_version()`; `CATBOOST_PACKAGE_VERSION` would change the wheel only). Leave the R, JVM, Spark and widget `package.json` versions alone: this line ships Python wheels only. `+rocm10.2.N`: 10.2 is the ROCm minor the wheel is built for and pinned to, N is this fork's build counter (same meaning as warp-1.14).
4. `[ROCm] Load the HIP runtime from the ROCm Python packages`: an installed wheel has no `/opt/rocm`; `_catboost.so`/`.pyd` needs `libamdhip64.so.7` / `amdhip64_7.dll` from the `rocm-sdk-core` wheel. Two parts, both active only in a HIP build (a CPU or CUDA build of the same tree must produce a byte-identical package and METADATA):
   - Import time: before `catboost/core.py` imports `_catboost`, call `rocm_sdk.initialize_process(preload_shortnames=["amdhip64"])` (TheRock's documented entry point, present in the 10.x `rocm_sdk` module; on Windows it also registers the DLL directory). Gate it on a marker the HIP build writes into the package (for example `catboost/_rocm_build.txt` holding the ROCm version from `<rocm>/.info/version`), so CPU and CUDA builds never import `rocm_sdk`.
   - Packaging: when the marker is present, `setup.py` ships it and appends `Requires-Dist: rocm>=10.2,<10.3` (from the marker's version, never hard-coded) without making `install_requires` dynamic for the other builds; see the warp-1.14 lesson "a ROCm wheel's runtime dependency with setuptools" (`git show origin/port/warp-1.14:projects/warp-1.14/notes.md`) for the setuptools trap (set both `install_requires` and `metadata.install_requires`, only when non-empty).
   - Do not vendor any ROCm library into the wheel, and do not run `auditwheel repair` (it would copy `libamdhip64` in); see the platform-tag item under Build.
5. Conditional, only if the ROCm 10.2 HIP compile fails on them: the two `pow(float, integer)` / `pow(double, float)` call sites that upstream fixed after the tag for CUDA 13 (`dcg.cu:56` `MakeDcgExponentialDecaysImpl`, `score_calcers.cuh` `AddLeaf`; upstream 5f87627a43 casts both arguments to `double`). The dev line compiled them only in the cast form. If clang's HIP math overloads resolve them (expected: `__clang_hip_cmath.h` promotes mixed arithmetic arguments to double), no commit. If not, cherry-pick just those two hunks of 5f87627a43 as a separate commit crediting upstream, not a HIP-gated rewrite (the cast is what upstream itself ships).

No other source change is planned. Anything else a ROCm 10.2 or Windows-wheel build needs is a new finding: record it in notes.md with the error, fix it in the smallest guarded form, and note whether the dev line (`moat-port`, frozen under PR #3111; a fix would be a `moat-fix-3111` round) needs the same fix.

## CUDA surface inventory

Unchanged from the dev-line plan (same kernels, same tag-vs-base delta outside the 5 files above has no `.cu`/`.cuh` except `score_calcers.cuh`'s cast): 82 `.cu`, ~450 `.cuh` under `catboost/cuda` and `library/cpp/cuda`; ~60 cuda* runtime symbols, all 1:1 HIP (graphs, stream capture, managed memory included); Thrust and CUB -> rocThrust/hipCUB (header-only, through the `hip_compat/cub/*` shims); cuSOLVER present but stubbed in the CMake build (`linear_cusolver_stub.cu`); no cuBLAS/cuFFT/cuRAND/cuSPARSE/cuDNN/NCCL, no driver API, no NVRTC. Inline PTX in `instructions.cuh` and `kernel_helpers.cuh` (replaced on HIP by the port). Textures appear only in vendored CUB iterators (`contrib/.../tex_obj_input_iterator.cuh`), unused on HIP. `surface.py` census at `b1bd2a6d`: 747 CUDA files (vendored CCCL/CUB included), markers kernel 623, device_code 4529, launch 308, warp_intrinsic 135, texture 3; libraries cub 2805, thrust 1005, cusolver 4, cudnn 5 (vendored-header mentions only).

Fault classes the port already handles (dev-line notes, "PORTER -- fault fixes applied" onward): wave64 warp-synchronous reductions, 64-bit shuffle masks (`CB_FULL_WARP_MASK` in `warp_mask.cuh`), hard-coded 32-lane layouts, float2/float4 operator collisions with HIP vector types, inline PTX, `__CUDA_ARCH__` fallbacks, RAII handle destruction, Windows clang-cl MSVC-ABI mangling of top-level `const`, and the four HIP-gated GPU algorithm fixes (split.cu one-hot shift overflow #3112, exact_estimation leaf bound #3113, histogram empty-grid divide-by-zero #3114, segmented sort temp sizing).

## Risk list

1. **First build against ROCm 10.2 (high).** Every dev-line validation used ROCm 7.2.1 (Linux, `/opt/rocm`) or TheRock 7.x (Windows). ROCm 10.2's rocPRIM/hipCUB/rocThrust, HIP headers and clang may reject or change something the port relies on (hipCUB deprecated APIs, `hip_compat/cub` shim paths, cooperative groups). Classify any failure before changing code; the warp-1.14 notes record a ROCm 10.2 rocPRIM `DeviceRadixSort::SortKeys` partial-bit-range bug (uint64 keys, end bit 64, begin bit > 0, n > 1024): check whether catboost's sort calls use such ranges (`cuda_util/sort.cpp`, `segmented_sort.cpp`, `reorder_bins`), because `test_sort`/`test_segmented_sort` are the detector.
2. **All-target release build (high cost, medium risk).** The release binary covers every target TheRock 10.2 ships on the OS (`<rocm>/share/therock/dist_info.json` `dist_amdgpu_targets`: 25 on Linux, gfx908 ... gfx1250; 22 on Windows), as for warp-1.14. The dev line never compiled gfx908, gfx10xx, gfx1150-1153, gfx1200, gfx1250 or gfx942/gfx950. A per-target compile error (an intrinsic or builtin missing on gfx10, a wave-size assumption at a target the compat header's `__GFX9__` test misclassifies) is a porter fix if it is a port bug; dropping a target is Jeff's call. Build time: 82 `.cu` x 25 targets; use `--offload-compress` (warp ruling: clang's default zstd level 3) and `--offload-jobs` bounded so concurrent files x offload jobs <= `-j`, both through `CMAKE_HIP_FLAGS` (no source change).
3. **Windows Python extension never built (high).** The dev line's Windows builds pruned the R/JVM/Python/Spark bindings ("Build-scoping (never commit)"), so `_catboost.pyd` has never been compiled with clang-cl + HIP. Expect Cython/Python-header and link issues; the Windows link also needed `clang_rt.builtins-x86_64.lib advapi32.lib userenv.lib` on the configure line (dev-line notes, 2026-06-01). By the build-just-works rule those belong in the build files, not the wheel recipe: fix on this line in Windows-guarded form and record that the dev line carries the same gap.
4. **Runtime library loading from wheels (medium).** Release commit 4; must work from a clean venv with only the wheel and `rocm`/`rocm-sdk-core` installed, cwd outside the source tree, on Linux and Windows, and must not bind a System32 or `/opt/rocm` runtime instead.
5. **manylinux tag honesty (medium).** Upstream builds in `manylinux2014` containers and only sets `--plat-name`. Our build host's glibc decides the real floor. Build in a `manylinux_2_28` container (TheRock 10.2's own floor) or check the built `_catboost.so` with `auditwheel show` and use the tag it reports; never claim a tag the symbol versions exceed.
6. **pow() overloads at the tag (low)**: release commit 5.
7. **Windows-only dev-line build recipe (low)**: conan tool exes (ragel, yasm, swig) not landing in `build/bin` on Windows, and TheRock's own `flatbuffers/` shadowing the bundled one (fixed in the port) -- follow the dev-line Windows recipe.

## File-by-file change list

- Replayed (commits 1-2): the dev line's 84 files, as listed by `git show --stat 4f42ad5415 7c047b9b91`, with the two resolutions above.
- `catboost/python-package/catboost/version.py`: version string (commit 3).
- `catboost/python-package/catboost/__init__.py` or `core.py` (before the `_catboost` import), `catboost/python-package/setup.py`, and the CMake step that writes the marker next to `_catboost` (in `catboost/python-package/catboost/CMakeLists.*-cuda.txt` or `cmake/cuda.cmake`'s HIP branch, whichever is smaller): commit 4.
- `catboost/docs/en/installation/` (the build page already gains the HIP section): one paragraph on installing the ROCm wheel from the fork's release page with `--extra-index-url https://stable.repo.amd.com/rocm/whl-next/`; the URL must match the release assets when they exist.
- Windows-only build-file fixes found while building the `.pyd` (risk 3).
- Conditional: `dcg.cu`, `score_calcers.cuh` (commit 5).

## Build commands

ROCm: TheRock 10.2 Python packages in the job's own venv (`pip install "rocm[devel]==10.2.*" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/`; the host image may carry an older ROCm, e.g. 10.1 on the gfx1201 host: do not use it for release artifacts). `R=$(rocm-sdk path --root)`; compilers `$R/lib/llvm/bin/clang{,++}`. Host deps as on the dev line: `conan>=2.4.1,<3`, `cython~=3.0.10`, `numpy<3`, `setuptools>=70.1,<83`, `cmake>=3.24,<4`, a JDK (Spark's `find_package(Java)` at configure time), and for the widget `jupyterlab>=3.0.6,<3.6` with node.

### Development build and GPU tests (each validator, its own arch)

As the dev line (`git show origin/main:projects/catboost/notes.md`, "Validation 2026-08-08"), with the ROCm root and one target:

```
cd src && conan install . --output-folder=build_hip --build=missing -s build_type=Release -s compiler.cppstd=20
cmake -G Ninja -S . -B build_hip/cm -DCMAKE_BUILD_TYPE=Release \
  -DHAVE_HIP=ON -DROCM_PATH="$R" -DCMAKE_PREFIX_PATH="$R" \
  -DCMAKE_C_COMPILER="$R/lib/llvm/bin/clang" -DCMAKE_CXX_COMPILER="$R/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER="$R/lib/llvm/bin/clang++" -DCMAKE_HIP_ARCHITECTURES=<gfx> \
  -DCMAKE_C_STANDARD_LIBRARIES="-lc -lm" -DCMAKE_CXX_STANDARD_LIBRARIES="-lc -lm" -DCMAKE_HIP_STANDARD_LIBRARIES="-lc -lm" \
  -DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=cmake/conan_provider.cmake
ninja -C build_hip/cm -j<MAX_JOBS> catboost-cuda-cuda_util-ut catboost-cuda-gpu_data-ut catboost-cuda-methods-ut \
  catboost-cuda-cuda_lib-ut catboost-cuda-ctrs-ut catboost-cuda-targets-ut catboost-cuda-train_lib-ut catboost/app/catboost
```

Windows: the dev line's all-clang-cl recipe (notes, "Build approach (all-clang-cl)" and windows-gfx1201 2026-06-06), with TheRock 10.2's Windows packages.

### Release wheels (the ruled matrix)

Matrix (Jeff Daily, 2026-12-03): CPython 3.10, 3.11, 3.12, 3.13; Linux x86_64 and Windows x86_64 (catboost has no Windows waiver, and the dev line validated three Windows arches); one binary per OS covering all GPU targets of ROCm 10.2 on that OS; no torch dependency (catboost does not link torch). That is 8 wheels: `catboost-1.2.10+rocm10.2.0-cp3{10,11,12,13}-cp3{10,11,12,13}-manylinux_2_28_x86_64.whl` (tag per risk 5) and `...-win_amd64.whl`. Upstream's 1.2.10 wheels cover cp38-cp314 on more platforms; the narrower set is the ruling, not a cut. Nothing for macOS or aarch64 (no ROCm target).

Recipe per OS, mirroring upstream's `ci/build_all.py` (one CMake build tree for all Pythons, so the GPU code compiles once; only the Python-dependent targets rebuild per version):

```
ARCHS=$(python -c "import json;print(json.load(open('$R/share/therock/dist_info.json'))['dist_amdgpu_targets'])")
# configure once as above, but with
#   -DCMAKE_HIP_ARCHITECTURES="$ARCHS"
#   -DCMAKE_HIP_FLAGS="--offload-compress --offload-jobs=<J>"      # J * concurrent HIP files <= -j
for py in 3.10 3.11 3.12 3.13; do
  cmake build_hip/cm -UCYTHON_* -DPython3_ROOT_DIR=<root of $py> -DCython_ROOT=<that python's cython bin dir>
  ninja -C build_hip/cm -j<MAX_JOBS> _catboost _hnsw
  (cd catboost/python-package && rm -rf .eggs && <python$py> setup.py bdist_wheel \
     --plat-name <manylinux_2_28_x86_64|win_amd64> --with-hnsw --prebuilt-widget \
     --prebuilt-extensions-build-root-dir="$PWD/../../build_hip/cm")
done
```

Build the widget once first (`setup.py build_widget`, arch-independent) so `--prebuilt-widget` finds it, as upstream's release does. Record per wheel: file name, size, sha256, `unzip -l` (one `_catboost` and one `_hnsw` extension, the marker, no `libamdhip64`/`amdhip64*.dll`/`cudart`), METADATA (`Version: 1.2.10+rocm10.2.0`, `Requires-Dist: rocm<10.3,>=10.2`), WHEEL tag, `auditwheel show` on Linux, and the build wall time with the offload settings used.

## Test plan

GPU correctness on each gate platform (wave64, wave32, Windows), the dev line's bar at this line's head:

- `catboost-cuda-cuda_util-ut --show-fails` twice: 48/48 both runs, identical `[good]` sets (determinism detects residual wave-size reduction races).
- `catboost-cuda-gpu_data-ut`: 20/20 (BinBuilderTest 3/3 exercises the split.cu fix).
- `catboost-cuda-methods-ut`: 29/30; the one failure is `TAddingLangevinNoiseTest`, established pre-existing and not AMD-specific (dev-line notes 2026-06-02; fails on NVIDIA too). Any other failure is a regression.
- Newly in scope for this line (built by the dev-line recipe but never run there): `catboost-cuda-cuda_lib-ut`, `catboost-cuda-ctrs-ut`, `catboost-cuda-targets-ut`, `catboost-cuda-train_lib-ut`. Run them; record counts; a failure is classified (port, ROCm, or pre-existing test issue shown on the dev line or CPU) before it is accepted.
- End-to-end CLI training, as on the dev line: `catboost fit --task-type GPU --devices 0` on the fixed synthetic 4000/1000-row, 10-feature, seed-42 dataset, 200 trees depth 6 Logloss, twice: `test_error.tsv` byte-identical across runs; compare bestTest with the CPU run (close, not bit-equal).
- Run all GPU tests serially on one pinned GPU.

Release-artifact validation (the wheels that will be uploaded, identified by sha256), on every gate platform: install the wheel for one Python into a clean venv in the job directory with `--extra-index-url https://stable.repo.amd.com/rocm/whl-next/`; from outside the source tree, `python -c "import catboost; print(catboost.__version__, catboost.utils.get_gpu_device_count())"` (expect `1.2.10+rocm10.2.0` and >= 1); a GPU fit/predict smoke (`CatBoostClassifier(task_type='GPU', devices='0')` on the same synthetic data, deterministic across two runs, close to `task_type='CPU'`); confirm via `/proc/self/maps` (Linux) or the loaded-module list (Windows) that the HIP runtime comes from the venv's `_rocm_sdk_core`. Then the Python package's GPU suite from the installed wheel: `catboost/python-package/ut/medium/gpu/conftest.py` parametrizes `task_type` over GPU for `ut/medium/test.py` (ya-style layout; the porter establishes the pytest invocation, which needs `CMAKE_SOURCE_DIR` for the shared `catboost/pytest/lib`); record pass/fail/skip counts. Each remaining Python version's wheel gets the import + GPU smoke on at least one platform per OS.

Non-GPU regression set: the CPU build (`HAVE_HIP` and `HAVE_CUDA` off) of this branch still configures and `_catboost` imports; the CPU-path Python tests (`ut/medium/test.py` with the default CPU `task_type`) pass on the installed ROCm wheel as on an upstream CPU build. CUDA path: unchanged by commits 1-2 (dev-line guarantee; the replay keeps every CUDA-side hunk, and the dropped `reduce.cu` hunk touched only a `!USE_HIP` wrapper around code that is absent at the tag); compile it with real nvcc on the mi355 host before the line is presented (standing rule), noting the dev line's pre-existing `target_cuda_cflags` host-compiler issue if it recurs.

## Open questions

1. **CLI binary and other artifacts.** Upstream's 1.2.10 release also ships the `catboost` CLI executable and model libraries (CUDA builds). The ruling names wheels; this plan ships only the 8 wheels. Should the release also carry `catboost-linux-x86_64` / `catboost-windows-x86_64.exe` ROCm builds? (Jeff's call; no cost to decide later, the same build tree produces them.)
2. **Target-list fallout.** If some of the 25/22 targets fail to compile or test (risk 2) and the cause is not a port bug, which targets to drop is Jeff's call; the porter records the error and stops on that question rather than shortening the list.
3. **Dev-line parity for new fixes.** Any fix this line needs that is not release-specific (Windows `.pyd` build, ROCm 10.2 compatibility) also belongs on the dev line. `moat-port` is frozen under #3111, so that would be a `moat-fix-3111` round; whether to run one is Jeff's call.

## Delta plan

None yet. Platform differences in this line are the Windows `.pyd` build (risk 3) and the per-OS target lists; both are handled in the porter's single round.
