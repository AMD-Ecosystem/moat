# Open3D-0.20 release line: plan

Planner: linux-gfx950 fleet job, 2026-12-04. Read-only analysis; no fork push. All counts below come from commands run against `AMD-Ecosystem/Open3D` (fetched 2026-12-04) and upstream `isl-org/Open3D`; each is recorded next to its number.

## Project

- Upstream: https://github.com/isl-org/Open3D, MIT. Release `v0.20.0` = `b6c5e196384ad71e75b6e6f9c5da22d046221f1d` ("Fix release packaging and CI uploads for v0.20 release (#7563)").
- Fork: https://github.com/AMD-Ecosystem/Open3D. Pristine mirror `mirror-v0.20` (review base, written only by `mirror-branch`) and port branch `release/0.20.0.amd0`: both at `b6c5e196` today (`git rev-parse v0.20.0^{commit} origin/mirror-v0.20 origin/release/0.20.0.amd0`).
- Delivery: `fork-release`, ruled by jeff 2026-12-03 (ROCm wheel hosting program). Tag format `v{version}+rocm10.2.{rev}`, so the first release is `v0.20.0+rocm10.2.0`. No upstream PR; sign-off is the in-fork review PR `release/0.20.0.amd0` -> `mirror-v0.20`, never merged.
- Source of the port: the `Open3D` development line (MOAT project `Open3D`, upstream PR isl-org/Open3D#7509). Its published `moat-port` is frozen at `50bb2505`; its open fix round `moat-fix-7509` is at `dfcc6922` (reviewed; linux-gfx90a and linux-gfx1100 completed there; windows-gfx1151 validation-failed there on a build-recipe problem, and a windows-gfx1151 porter round holds the development line's lock since 2026-12-04 06:31Z).

## Existing AMD support

Improvable, and authoritative: the development line is our own port, reviewed and GPU-validated on wave64, wave32 and Windows at earlier heads. Upstream has no HIP backend at v0.20.0 (it has CUDA and, new in 0.20, SYCL). Decision: inherit the development line's port by replaying its commits; do not re-port.

## The replay (core of this line)

### Which commits

The development line's own commits over upstream, in order (`git log --oneline --no-merges upstream/main..origin/moat-fix-7509` minus upstream's, i.e. the four on `moat-port` plus the fix round):

| # | dev sha | title | onto v0.20.0, in order |
|---|---|---|---|
| 1 | `73a20962` | [ROCm] Port the core GPU tensor stack to HIP (USE_HIP) | **conflicts**: 10 files, 30 hunks |
| 2 | `24de0d41` | [ROCm] Build the HIP port under the all-clang Windows toolchain | **conflicts**: 2 files, 2 hunks |
| 3 | `7563556a` | [ROCm] Auto-detect the HIP architecture instead of pinning gfx90a | applies cleanly |
| 4 | `50bb2505` | [ROCm] Correct HIP build docs and drop stray internal refs | applies cleanly |
| 5 | `c8713e74` | [ROCm] Fix the clang Windows build after the assimp/draco update | applies cleanly |
| 6 | `11c1d702` | [ROCm] Document the Windows HIP build | applies cleanly |
| - | `cf5a8b2d` | [ROCm] Merge main at 2ce4f7e0 (merge commit) | not replayed as a merge; its code adaptation becomes commit 8 below |
| 7 | `dfcc6922` | [ROCm] Fix the StdGPU hash map hang on AMD GPUs | applies cleanly |
| 8 | (new) | port the CUDA code v0.20.0 added (from `cf5a8b2d`'s resolution) | new commit, 7 files, +44/-6 |

Conflicts in commit 1 (hunk counts from `grep -c '^<<<<<<<'` after `git cherry-pick`): `CMakeLists.txt` 1, `cmake/Open3DSetGlobalProperties.cmake` 1, `cpp/open3d/core/hashmap/Dispatch.h` 1, `cpp/open3d/t/geometry/kernel/ImageImpl.h` 6, `PointCloudImpl.h` 5, `TransformImpl.h` 1, `TriangleMeshImpl.h` 1, `VoxelBlockGridImpl.h` 12, `cpp/open3d/t/pipelines/kernel/FillInLinearSystemImpl.h` 1, `docs/compilation.rst` 1. Conflicts in commit 2: `3rdparty/zlib/zlib.cmake` 1, `cpp/tests/CMakeLists.txt` 1. These are exactly the conflicts the development line resolved in `cf5a8b2d` (its notes, "Porter round 2026-11-30", list the same files and why: upstream's new SYCL branches beside the `__HIPCC__` guards, `DISPATCH_DIVISOR_SIZE_TO_BLOCK_T` moved to `core/BlockCopyDispatch.h`, `BUILD_WITH_CUDA_STATIC` made per-platform, RPATH lines, the `TBB::tbb` copy step, `ZLIB_INSTALL_DIR`, the docs ABI section). Commits 4 and 6 also edit `docs/compilation.rst`; they apply cleanly only on top of commit 1's derived resolution (below), so resolve commit 1's docs hunk exactly that way.

Commit 8 is the part of `cf5a8b2d` that is new code, not conflict resolution: `cpp/open3d/Macro.h` (always-on `OPEN3D_ASSERT`: device pass via `__HIP_DEVICE_COMPILE__`, the HIP host-pass lambda branch), `cpp/open3d/core/CUDAUtils.h` (the assert-report helper's guard), `cpp/open3d/core/BlockCopyDispatch.h` (guard), `cpp/open3d/core/hip/CUDAToHIP.h` (`__trap` and the six cudaEvent/cudaStreamWaitEvent aliases), `cpp/open3d/core/nns/KnnIndex.h` (`ihipStream_t` forward declaration), `cpp/open3d/t/pipelines/kernel/RegistrationImpl.h` (`OPEN3D_HOST_DEVICE` on the two `GetJacobianSymmetric` instantiations; nvcc sees these two lines), `cpp/tests/core/HashMap.cpp` (Slab guard on `InsertNoCapacitySlack`). Title suggestion: `[ROCm] Port the CUDA code added in v0.20.0 to HIP`; body per the development line's `cf5a8b2d` message, worded accurately (its reviewer noted the "every added line is HIP-only" claim is false for the two RegistrationImpl lines).

### The target tree, and proof the replay is exact

The development line's merged head already contains v0.20.0: `2ce4f7e0` (the upstream commit `cf5a8b2d` merged) is `v0.20.0` plus one commit, #7616 "Harden input validation for NPZ, triangle meshes, and Gaussian PLY", 25 files, none of them a port file except `TriangleMeshImpl.h`, where the hunks do not overlap.

Target tree **T** = v0.20.0 + `git diff 2ce4f7e0 dfcc6922` (48 files, +958/-148). It applies to v0.20.0 with no conflict (`git apply --3way --index`). Proof that T is right: applying #7616 (`git diff v0.20.0 2ce4f7e0`) on top of T gives tree `eb6b4b33b919d46caacfac118484f4a830921c09`, which is `dfcc6922^{tree}` exactly. So T is the reviewed, validated development-line tree with #7616 removed, and nothing else.

Trial replay (local throwaway worktree, nothing pushed): cherry-pick commits 1-7 with `-x`; resolve each conflicted file to T's content with the later series commits' patches to that file reverse-applied (every reverse patch applied cleanly, so each resolution is derived, not approximate). Result: commits 3-7 then apply cleanly, and `git diff <tip> T` is exactly commit 8's seven files. 45 files changed, +914/-142 over v0.20.0 after commit 7.

Porter recipe (in a fork clone with both `origin/moat-fix-7509` and the tag fetched; `T` built first on a scratch branch):

```
git fetch origin release/0.20.0.amd0 moat-fix-7509 && git fetch https://github.com/isl-org/Open3D.git tag v0.20.0
git switch -c scratch-T v0.20.0 && git diff 2ce4f7e0 dfcc6922 | git apply --3way --index && git commit -m T
git switch release/0.20.0.amd0
# for each of 73a20962 24de0d41 7563556a 50bb2505 c8713e74 11c1d702 dfcc6922:
git cherry-pick -x <sha>
#   on conflict, for each unmerged file f: git show scratch-T:f > f, then reverse-apply
#   (patch -R) every LATER series commit's diff for f; git add f; git cherry-pick --continue
# commit 8: git diff HEAD scratch-T | git apply --index && git commit   (7 files)
git diff scratch-T HEAD        # must be empty before the first build
```

Reword commit 1's body on replay (`cherry-pick -e`): it carries two in-house-vocabulary lines (`python3 utils/jargon.py -C <clone> --commits v0.20.0..<tip>`: "fault-class" at body lines 25 and 29), which the development line could not reword because `moat-port` is published. Everything else in the series is jargon-clean, and the T diff itself is clean (`--diff` mode).

### Keeping the replay current

The development line is moving: its windows-gfx1151 porter round (lock taken 2026-12-04) is fixing the documented Windows command at `dfcc6922` (system TBB with the new shared default fails `install(EXPORT)`; a vcpkg gtest shadows the bundled one). At porting time, list `git log --oneline dfcc6922..origin/moat-fix-7509` and replay any new non-merge commits after commit 7, in order, before commit 8 if they touch commit 8's files. Re-derive T from the then-current head the same way (a later upstream merge into the development line would change `2ce4f7e0`; recompute the #7616-style difference against v0.20.0 and repeat the tree-equality proof).

## Build classification

CMake (`ext_type` = `cmake`, already recorded). Evidence: top-level `CMakeLists.txt`, `option(USE_HIP ...)` added by commit 1 at `CMakeLists.txt:66`; `enable_language(HIP)` at the `BUILD_CUDA_MODULE AND USE_HIP` branch (`CMakeLists.txt:518` in the replayed tree); Python wheel via the `pip-package` custom target (`cpp/pybind/CMakeLists.txt:244`).

## Port strategy

Strategy A (compat header), inherited unchanged: `USE_HIP=ON` forces `BUILD_CUDA_MODULE=ON`, retags `.cu` as `LANGUAGE HIP` in `open3d_set_hip_properties`, force-includes `cpp/open3d/core/hip/CUDAToHIP.h`, swaps cuBLAS/cuSOLVER for hipBLAS/hipSOLVER, builds stdgpu `503c63af` with its HIP backend. The CUDA path is untouched (nvcc PTX identical to upstream in all 27 TUs at `dfcc6922`, development-line notes "CUDA compile check (nvcc) at dfcc69222").

New work on this line beyond the replay is release packaging only (below).

## CUDA surface inventory

`python3 utils/surface.py generate Open3D-0.20` on v0.20.0: 148 CUDA files, 104 components (`surface.json`). Covered by the replay (development-line evidence; re-proven on this line by validation):

| Area | Where | HIP/ROCm mapping (from the replay) | Risk |
|---|---|---|---|
| Tensor kernels | `core/kernel/*CUDA.cu` (Arange, BinaryEW, UnaryEW, IndexGetSet, IndexReduction, NonZero, Reduction) | compat header; `ReductionCUDA.cu` uses runtime `warpSize`, mask widened to 64-bit | low |
| FAISS warp-select KNN | `core/nns/kernel/*.cuh`, `KnnSearchOps.cu` | `kWarpSize` stays 32, wave64 runs as two 32-lane groups; inline PTX replaced by clang builtins; 64-bit masks | medium (validated wave32 + wave64) |
| Fixed-radius / hybrid NNS | `core/nns/FixedRadiusSearch*.cuh` | hipCUB via `cub` namespace alias | low |
| Hash maps | `core/hashmap/CUDA/*` | stdgpu (default) via HIP backend at `503c63af` (wavefront livelock fix stotko/stdgpu#484); Slab backend compiles but is not wave64-correct and its tests are guarded off | medium; Slab see Q3 |
| Linear algebra | `core/linalg/*CUDA.cpp`, `LinalgHeadersCUDA.h` | hipBLAS / hipSOLVER Dn compat API | low |
| t-geometry / t-pipelines kernels | `t/geometry/kernel/*Impl.h`, `t/pipelines/kernel/*` (ICP, symmetric ICP, NDT, odometry, TSDF/VoxelBlockGrid, raycasting) | `__CUDACC__` guards extended with `__HIPCC__`; `OPEN3D_HOST_DEVICE` on explicit instantiations | low |
| Device asserts | `Macro.h`, `CUDAUtils.h` | `__builtin_trap`, HIP host-pass lambda (commit 8) | low |
| NPP image filters | `t/geometry/kernel/NPPImage.cpp` | **stubbed** under HIP (LogError); no ROCm NPP | Q2 |
| ML ops | `cpp/open3d/ml/**` (62 `.cu`/`.cuh`: `git ls-files 'cpp/open3d/ml/*.cu' 'cpp/open3d/ml/*.cuh' \| wc -l`), torch and TF op libraries | **not built** (`BUILD_PYTORCH_OPS`/`BUILD_TENSORFLOW_OPS` OFF); CUTLASS is used only through one SIMT fp32 GEMM wrapper, `ml/impl/GemmCUDA.h` `GemmColumnMajorCUDA`, which a hipBLAS `sgemm` replaces (SYCL already has the parallel `GemmSYCL.cpp`); warp intrinsics in 2 files (`ContinuousConvCUDAKernels.cu`, `SparseConvCUDAKernels.cu`) | Q1 |

## Release packaging (new commits on this line)

### Commit 9: version

`CMakeLists.txt` version block (`OPEN3D_VERSION_FULL`, lines ~368-380 at v0.20.0): under `USE_HIP AND NOT DEVELOPER_BUILD`, append the local label `+rocm<ROCm major>.<minor>.<rev>`, giving `0.20.0+rocm10.2.0`. The ROCm minor is read at configure time from the SDK in use (TheRock writes `<root>/.info/version`; error if absent rather than guess), and `<rev>` is a cache variable defaulting to `0`, documented as this line's build counter (warp-1.14 precedent: the last number is not a ROCm patch version). `OPEN3D_VERSION_FULL` feeds the wheel version and `open3d.__version__` (`cpp/pybind/CMakeLists.txt:233` passes it as `PROJECT_VERSION`; `python/open3d/__init__.py:119`). Developer builds keep upstream's `0.20.0+<hash>`. The tag `v0.20.0+rocm10.2.0` must equal `v` + the built wheel's version.

### Commit 10: release GPU target list

Release builds force `BUILD_COMMON_CUDA_ARCHS=ON` (`CMakeLists.txt:245-249`, `DEVELOPER_BUILD=OFF`), but the HIP branch ignores it and auto-detects the host GPU, failing on a GPU-less build host (commit 3's design). Add to the HIP branch: when `CMAKE_HIP_ARCHITECTURES` is unset and `BUILD_COMMON_CUDA_ARCHS` is ON, set it from `dist_amdgpu_targets` in `<rocm>/share/therock/dist_info.json` (warp-1.14 precedent: 25 Linux targets gfx908, gfx90a, gfx942, gfx950, gfx1010-1012, gfx1030-1036, gfx1100-1103, gfx1150-1153, gfx1200, gfx1201, gfx1250; 22 on Windows), error with a message naming `CMAKE_HIP_ARCHITECTURES` if the file is absent; add `--offload-compress` for HIP TUs in release builds (warp: device code 324 MB -> 11 MB). The list must reach the stdgpu ExternalProject intact (a `;` list through `CMAKE_ARGS` needs `LIST_SEPARATOR`). This is the "one binary covering all GPU archs" of the ruling.

### Commit 11: wheel packaging for HIP

- `python/setup.py`: under HIP (`BUILD_CUDA_MODULE` ON and `USE_HIP` ON) do not append `-cuda` on Windows and do not add `Environment :: GPU :: NVIDIA CUDA`; use `Environment :: GPU`. Package name stays `open3d` on both OSes (warp kept `warp-lang`; see Q4). Add `Requires-Dist: rocm[libraries]>=10.2,<10.3` from the SDK version used (warp's `parse_config_files` technique, recorded in its notes, so the CUDA wheel's metadata is unchanged).
- `python/open3d/__init__.py`: load the HIP runtime and hipBLAS/hipSOLVER from the pip ROCm SDK when present (`rocm_sdk.initialize_process(preload_shortnames=[...], check_version="10.2.*")`, as warp does), on Linux and Windows; on Windows the existing DLL-directory scan covers only `nvidia/*/bin` and `cuda.*bin` PATH entries, so a ROCm wheel otherwise fails to import (development-line Windows option trial, 2026-11-20).
- `cpp/pybind/CMakeLists.txt:48`: `target_link_options(pybind PUBLIC "/force:multiple")` under `WIN32` breaks the clang GNU-driver link; respell as `LINKER:/force:multiple` (or gate on MSVC). Measured on the development line's Windows trial: 686/687 then link failure; with the respelling it links and imports.
- RUNPATH: the Linux `.so`s must not depend on the build machine's SDK path; with the preload above, `$ORIGIN` RUNPATH plus the preloaded SONAMEs is enough. Verify with `readelf -d` and an import with no `LD_LIBRARY_PATH`.
- Windows: vcpkg `USE_SYSTEM_*` DLLs (curl, OpenSSL, jpeg, zeromq, embree, TBB) must ship inside the wheel or be avoided (static vcpkg triplet, or upstream's bundled 3rdparty where it builds under clang). Porter's choice; record it.

These three commits change shared build files; each keeps the CUDA path byte-identical (nvcc compile check below).

## Wheel build (ruled matrix)

Ruling (jeff 2026-12-03): latest stable torch (2.15) where a wheel links torch, Python 3.10-3.13, Linux x86_64, one binary covering all GPU archs, plus Windows for every project without a Windows waiver. Open3D has no Windows waiver, so: **8 wheels**, `cp310`-`cp313` x {`manylinux_2_35_x86_64` (glibc of the Ubuntu 22.04 build host; `python/setup.py:72` derives it), `win_amd64`}. Without ML ops (Q1) the wheels link no torch, so they are per Python only; if Q1 brings ML ops in, each wheel is also tied to `torch==2.15.0+rocm10.2.0`.

Option set: upstream's own release wheel (`.github/workflows/ubuntu-wheel.yml`, `util/ci_utils.sh` `build_pip_package_from_installed`, `docker/Dockerfile.wheel:150` passes `build_azure_kinect build_jupyter`): `DEVELOPER_BUILD=OFF BUILD_SHARED_LIBS=ON BUILD_PYTHON_MODULE=ON BUILD_GUI=ON BUILD_LIBREALSENSE=ON BUILD_AZURE_KINECT=ON BUILD_JUPYTER_EXTENSION=ON BUILD_WEBRTC=ON BUILD_COMMON_ISPC_ISAS=ON BUILD_UNIT_TESTS=OFF`, with `USE_HIP=ON` in place of the CUDA toolkit. ML ops per Q1. These host-side features were never built with `USE_HIP=ON` on Linux; on Windows the development line measured Python, IPP and ISPC passing and GUI needing glslangValidator plus two small fixes (`-Wunused-private-field` in `GaussianSplatRenderer.h:273`, imgui include order on hosts with a vcpkg imgui). Building them is in scope, not optional.

Two stages, as upstream does, so the 25-target HIP compile runs once per OS rather than once per Python:

```
# ROCm: TheRock pip SDK in the job venv
$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel]==10.2.0"
R=$($FLEET_VENV/bin/python -m rocm_sdk path --root)
# stage 1: C++ library + devel package (once)
cmake -S src -B build-lib -G Ninja -DUSE_HIP=ON -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=$R -DROCM_PATH=$R -DDEVELOPER_BUILD=OFF -DBUILD_SHARED_LIBS=ON \
  -DBUILD_PYTHON_MODULE=OFF -DBUILD_GUI=ON -DBUILD_LIBREALSENSE=ON -DBUILD_AZURE_KINECT=ON \
  -DBUILD_COMMON_ISPC_ISAS=ON -DBUILD_UNIT_TESTS=ON -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF \
  -DCMAKE_INSTALL_PREFIX=<prefix> -DCMAKE_BUILD_TYPE=Release
cmake --build build-lib -j $MAX_JOBS && cmake --build build-lib --target package
# stage 2: one wheel per Python 3.10..3.13 against the installed library
cmake -S src -B build-py3XX -G Ninja -DOPEN3D_USE_INSTALLED_LIBRARY=ON -DOpen3D_ROOT=<prefix> \
  -DUSE_HIP=ON -DBUILD_PYTHON_MODULE=ON -DBUILD_JUPYTER_EXTENSION=ON -DBUILD_WEBRTC=ON \
  -DDEVELOPER_BUILD=OFF -DPython3_EXECUTABLE=<python3.XX> <same HIP/prefix flags>
cmake --build build-py3XX --target pip-package
```

Risk: `OPEN3D_USE_INSTALLED_LIBRARY` has only been used with CUDA and SYCL devel packages; the installed `Open3DConfig.cmake` must carry the HIP link interface (hip::host, hipBLAS, hipSOLVER, stdgpu). If it does not and the fix is not small, fall back to one full build per Python with ccache and record the time. Windows: the same two stages with the development line's documented clang + vcpkg command (`docs/compilation.rst` "On Windows", as fixed by the development line's current round). Python interpreters for the matrix come from `uv python install 3.10 3.11 3.12 3.13` or equivalent, inside the job directory.

Release workflow guard: v0.20.0 has no tag-triggered workflow (`grep -n "tags:" .github/workflows/*.yml` is empty), so unlike warp-1.14 no workflow change is needed; inherited fork Actions stay disabled. Re-check after the replay.

## Risk list

1. **Replay drift** (high, mechanical): T must be recomputed if the development line moves before porting; the tree-equality proof above is the check. Never hand-merge a conflicted file without comparing against T.
2. **Fat binary build** (medium): 25 targets x the HIP TUs (27 core plus stdgpu) on one build; size and time unmeasured for Open3D. `--offload-compress` and stdgpu's target list are the two places it can silently go to one arch. Proof: `llvm-objdump --offloading` (or `roc-obj-ls`) on `libOpen3D.so` lists every target.
3. **Installed-library wheel stage under HIP** (medium): above.
4. **Runtime library loading from pip ROCm** (medium): Linux RUNPATH/preload, Windows DLL directories; the first-import fallback-to-CPU message on Windows (`open3d.cpu` missing) is the symptom.
5. **Host features never built with USE_HIP on Linux** (GUI/Filament/Vulkan, WebRTC/Jupyter, librealsense, Azure Kinect): expected to be HIP-independent; any break is a build fix in this line.
6. **StdGPU on every target** (medium): `503c63af`'s AMD lane-serialization fix was validated on gfx90a, gfx1100, gfx1151; gfx942/gfx950 not yet (this line's wave64 validation on gfx950 covers one).
7. **Warp size** (low): FAISS select runs two 32-lane groups per wave64; validated on both families. Slab backend wave64-incorrect (compiled, tests guarded): Q3.
8. **Known test failures carried from the development line**: `Odometry.RGBDOdometryMultiScaleHybrid/1` (NPP stub, Q2) and `NNSParityTest.KnnSearchHighDimParityCPU/1` (float32 GEMM distance formulation cannot reach the 0.99 bar on any GPU: 0.833-0.84 measured, NumPy float32 emulation 0.838-0.840). Neither is a release blocker by itself; both must appear in release notes as known limitations.
9. **Package-name shadowing** (low, documentation): `pip install open3d` with our release as an extra source resolves to PyPI's CUDA/CPU `open3d` (pip takes the highest version; warp measured this). Install instructions pin the exact version or URL.

## File-by-file change list

Replay (commits 1-8): the 48 files of `git diff 2ce4f7e0 dfcc6922 --stat` (6 added: `cpp/open3d/core/hip/CUDAToHIP.h`, `cpp/open3d/core/hip/hip_compat/{cuda.h,cuda_runtime.h,cuda_runtime_api.h,cub/cub.cuh}`, `3rdparty/assimp/0004-fix-draco-non-msvc-windows.patch`; 42 modified across `CMakeLists.txt`, `3rdparty/{assimp,find_dependencies,libpng,stdgpu,zlib}`, `cmake/Open3D{SetGlobalProperties,ShowAndAbortOnWarning}.cmake`, `cpp/open3d/{Macro.h,core/**,t/**,utility/{CPUInfo.cpp,MiniVec.h}}`, `cpp/tests/{CMakeLists.txt,core/HashMap.cpp,t/geometry/VoxelBlockGrid.cpp}`, `docs/compilation.rst`, `CHANGELOG.md`).

`CHANGELOG.md`: commit 1's line names "PR #7509"; on this line drop or reword it (the release is not that PR), porter's call.

Release packaging (commits 9-11): `CMakeLists.txt` (version label, release target list), `3rdparty/stdgpu/stdgpu.cmake` (target-list pass-through, if needed), `cmake/Open3DSetGlobalProperties.cmake` (`--offload-compress`), `python/setup.py`, `python/open3d/__init__.py`, `cpp/pybind/CMakeLists.txt`, `docs/compilation.rst` (release-wheel build and install section with the pinned install command), and Windows packaging files as the porter's DLL choice requires.

Plus any commit Q1-Q3 rulings add.

## Build commands (development build, any arch)

Same as the development line, from the replayed tree:

```
R=$($FLEET_VENV/bin/python -m rocm_sdk path --root); export PATH=$FLEET_VENV/bin:$R/bin:$PATH
cmake -S src -B build -G Ninja -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=<gfx> \
  -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=$R -DROCM_PATH=$R \
  -DBUILD_PYTORCH_OPS=OFF -DBUILD_TENSORFLOW_OPS=OFF -DBUILD_GUI=OFF -DBUILD_WEBRTC=OFF \
  -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF -DBUILD_PYTHON_MODULE=OFF -DBUILD_UNIT_TESTS=ON \
  -DBUILD_ISPC_MODULE=OFF -DWITH_IPP=OFF -DCMAKE_BUILD_TYPE=Release -DDEVELOPER_BUILD=ON
cmake --build build -j $MAX_JOBS --target tests
```

Wipe the build directory after any change to the stdgpu pin (development-line lesson: the first ninja after a dependency bump does not rebuild its consumers).

## Test plan

Order: Linux wave64 (gfx950 or gfx90a) first, then Linux wave32 (gfx1100), then windows-gfx1151 last (standing rule). Each GPU run under `ulimit -c 0`, serial, one GPU, with a kill timeout; HashMap/VoxelBlockGrid one test per process with a 120 s timeout (hang history).

1. **Replay proof** (porter, before the first build): `git diff scratch-T HEAD` empty after commit 8.
2. **C++ GPU suite from the source build at the release head** (`build/bin/tests`, PermuteDevices fixtures run CPU and GPU, CPU is the oracle), the development line's four filters: `*MemoryManager*`; `*Tensor*:*Reduction*`; `*HashMap*:*VoxelBlockGrid*`; `*NearestNeighbor*:*KnnIndex*:*FixedRadiusIndex*:*Knn*:*Hybrid*:*Registration*:*Feature*`; plus the five dedup-heavy HashMap tests with `--gtest_repeat=30 --gtest_break_on_failure`. Baseline at `dfcc6922`: 521 pass, 2 known failures (risk 8). The release tree lacks #7616's test additions (`cpp/tests/geometry/TriangleMesh.cpp`, `io/TriangleMeshIO.cpp`, `t/geometry/TriangleMesh.cpp`, `t/io/NumpyIO.cpp`, `t/io/PointCloudIO.cpp`), so any of those inside the filters will be absent; report the exact test-list difference against the `dfcc6922` runs rather than only the count.
3. **Wheel install-and-test** (the release gate; the artifacts that ship): install each built wheel into the job venv (the fleet guard allows only that venv; warp-1.14 did the same) with `--extra-index-url https://stable.repo.amd.com/rocm/whl-next/`, from outside the source tree: `python -c "import open3d; print(open3d.__version__, open3d.core.cuda.is_available(), open3d.core.cuda.device_count())"` (expect `0.20.0+rocm10.2.0 True >=1`), then `pytest python/test` from the release tree against the installed wheel (`util/ci_utils.sh` `run_python_tests`; 19 test files parametrize over `CUDA:0` via `open3d_test.list_devices`), at least on the host's Python and one other in the matrix; the other Pythons get the import smoke. Record per-file pass/fail; `python/test/ml_ops` self-skips without ML ops. `test_torch_integration.py` needs `torch==2.15.0+rocm10.2.0[device-<gfx>]` (the `device-<gfx>` extra, warp-1.14 notes) and is run once.
4. **Multi-arch proof**: the release `libOpen3D.so`/`Open3D.dll` lists all target code objects (risk 2); the wave64 and wave32 runs use the same release wheel, not per-arch builds.
5. **Non-GPU regression**: the CPU instances of the suites above, and the wheel's CPU code paths through `pytest` (`CPU:0` parametrizations).
6. **CUDA no-regression** (mi355 host, nvcc 12.8, compile only): the development line's procedure (`CUDA compile check (nvcc) at dfcc69222` in its notes) on the release head against v0.20.0: static build both trees, per-TU `--ptx` and host `-E` comparison of all nvcc TUs; expected identical PTX, host diffs only the known warp-mask literals, `WARP_SHFL_DOWN` mask type and `OPEN3D_HOST_DEVICE` instantiations, plus nothing from commits 9-11.
7. **Windows**: the documented Windows command from a clean build directory, the same C++ filters, then the `win_amd64` wheels' import smoke and `pytest` from the installed wheel.

## Open questions (for jeff; none ruled)

The development line's scope cuts were planner decisions recorded in its notes ("Scoped OUT of the lead"); its records show no ruling by jeff on them. A release wheel publishes those cuts to users as a product, so each is a scope question for this line. They are listed as `owed` in `surface.json` so nothing reaches release with an unruled cut; the porter may start the replay and packaging (everything above) without them, but not drop any of them.

- **Q1. ML ops (`open3d.ml.torch`, `open3d.ml.tf`).** Upstream's Linux wheel ships them (`BUILD_PYTORCH_OPS=ON`, TF ON up to Python 3.13). The development line left them out on the premise that CUTLASS does not port; in fact CUTLASS enters through one SIMT fp32 GEMM wrapper (`ml/impl/GemmCUDA.h`), replaceable by hipBLAS `sgemm`, plus 62 ML `.cu`/`.cuh` files with warp intrinsics in two. Options: (a) port the torch ops in this line (wheels then tie to torch 2.15 ROCm 10.2 per the ruling; TF ops additionally need a TensorFlow ROCm build for ROCm 10.2 to link against, whose availability the porter checks before proposing them); (b) port them on the development line first and replay; (c) ship without ML ops and say so in the release notes. Recommendation: (b), with (c) for 0.20.0+rocm10.2.0 if the release should not wait.
- **Q2. NPP image filters on GPU.** Stubbed under HIP (error at call time; CPU/IPP path works). ROCm has no NPP; the seven GPU image ops Open3D routes to NPP (`t/geometry/kernel/NPPImage.h`: RGBToGray, Dilate, Resize, Filter, FilterBilateral, FilterGaussian, FilterSobel) could be written as HIP kernels (each is a small stencil or pointwise kernel); no ROCm library is a drop-in for these NPP calls. Options: implement HIP versions (development line first), or ship the stub and document it.
- **Q3. Slab hash backend on wave64.** Compiles, not wave64-correct, tests guarded off; StdGPU (default) works. Options: fix lane election for wave64, or make selecting Slab on an AMD GPU a clear error, or leave as is and document.
- **Q4. Wheel name.** `open3d` on Linux and Windows with the `+rocm10.2.N` local version (warp precedent `warp-lang`), versus a distinct name such as `open3d-rocm`. The hosting survey's naming constraint ("never take an upstream PyPI name") is about PyPI, and these are GitHub release assets; confirm that `open3d` is acceptable there.
- **Q5. Release-only commits 9-11.** The version label belongs only here. The release target list, the HIP wheel packaging and the `/force:multiple` fix would also help the development line; whether they go into its next fix round is a person's call. Default: commit them here and record each in notes as a development-line candidate.
