# CV-CUDA-0.19 notes

Release line of the `CV-CUDA` project, ruled by jeff 2026-12-03 (ROCm wheel
hosting program). Upstream cuts releases only as tags, so the pristine mirror
`mirror-v0.19` on https://github.com/AMD-Ecosystem/CV-CUDA copies tag `v0.19.0` (`upstream_tag`), and the port lives
on `release/0.19.0.amd0`. The port is the `CV-CUDA` development line's own commits (its
moat-port delta over upstream, not upstream's later commits) replayed onto
`v0.19.0`; build matrix and wheel stage per the hosting plan.

## Planning 2026-12-04 (planner, linux-gfx942)

Plan in `plan.md`. Evidence for the replay table, run in `projects/CV-CUDA-0.19/src` (fork clone; `upstream` = CVCUDA/CV-CUDA, tags fetched) and a local scratch worktree of it (nothing pushed):

```bash
git rev-parse v0.19.0^{commit} origin/mirror-v0.19 origin/release/0.19.0.amd0   # all 3c06df7f
git rev-list --count v0.19.0..upstream/main                                      # 0
git diff --quiet 30096dfc^2 v0.19.0                                              # equal: the v0.19.0 merge's upstream parent is the tag
git log --reverse --no-merges origin/moat-port --not upstream/main               # 29 commits (11 before 30096dfc, 18 after)
# per-commit cherry-pick onto v0.19.0, --skip on conflict: 1 of 11 pre-merge clean (a81c5717), 12 of 18 post-merge clean
# replay: v0.19.0 + (git checkout 30096dfc -- .; commit) + cherry-pick of the 18 post-merge commits: all clean
git diff origin/moat-port                                                        # 0 lines: tree identical to 310dd19d
```

Python bindings were never in the development line's scope (`-DBUILD_PYTHON=0`); this line adds them for the wheel (plan, "New work in this line"). Open questions Q1-Q4 in the plan go to jeff; Q1 (OSD/BndBox/BoxBlur scope) must be answered before review.

## Porting 2026-12-04 (porter, linux-gfx942)

Host: MI300 (gfx942, 64-lane), `HIP_VISIBLE_DEVICES=1` (dispatcher pin), GPU runs under `ulimit -c 0`. ROCm: TheRock pip SDK 10.2.0 in the job venv (`pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel]==10.2.*"`, then every installed `rocm-sdk-device-*` upgraded to `==10.2.0`, `rocm-sdk init`); `ROCM_PATH=$(rocm-sdk path --root)`, `PATH`/`LD_LIBRARY_PATH` from it. `rocm-sdk targets` on 10.2.0: gfx1010-1012, gfx1030-1036, gfx1100-1103, gfx1200, gfx1201, gfx1150-1153, gfx908, gfx90a, gfx942, gfx950, gfx1250 (25 targets).

Clone: the fork's global git-lfs install left an LFS `pre-push` hook, so `protect-fork` refused to install over it ("NON-moat pre-push hook"). Removed `.git/hooks/pre-push` (nothing in this port is an LFS object), re-ran `protect-fork`: installed. A local `mirror-v0.19` branch is needed for `jargon.py --port` (it resolves `mirror-v0.19..release/0.19.0.amd0` locally).

### Replay (plan steps 1-3): done, pushed `3c06df7f..17c66531`

```bash
git checkout -b release/0.19.0.amd0 origin/release/0.19.0.amd0      # = v0.19.0 = 3c06df7f
git checkout 30096dfc -- . && git commit -F <msg>                    # 59 files, +1226/-111 -> carry commit
for c in 5f91964a 7cef6957 7133a17b 2c08d77c 8da17190 c610c9ca ff752787 f2ea4e0a 7f87d4ba \
         8f6c1884 db84d5c5 b3af16f6 b6e99983 42dca3a1 4237e85b e7a9d2c5 0df47dbb 310dd19d; do
  git cherry-pick -x $c; done                                        # all 18 clean
git diff --stat origin/moat-port                                     # empty: tree identical to 310dd19d
python3 utils/jargon.py --port CV-CUDA-0.19                          # clean (fresh carry message drops b623dffa's old hit)
git push origin release/0.19.0.amd0                                  # plain push
python3 utils/moatlib.py advance-head CV-CUDA-0.19 17c66531c4841f30c2102401f2df7640fd4310f8
```

The carry commit's title is `[ROCm] Add AMD GPU (HIP/ROCm) build for CV-CUDA operators`; its body lists the ten pre-merge subjects it carries (358edc33 is obsolete: it touches only the deleted legacy `resize_var_shape.cu`), says the commit alone does not build for ROCm, and has the AI disclosure and a Test Plan. 19 commits on top of `v0.19.0`.

Build check of the replayed head before pushing (googletest v1.14.0 built into `<job>/deps/prefix` as on the development line; build tree outside the clone):

```bash
cmake -S projects/CV-CUDA-0.19/src -B <job>/build-hip -G Ninja -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx942 \
  -DCMAKE_HIP_COMPILER=$ROCM_PATH/llvm/bin/clang++ -DCMAKE_PREFIX_PATH="$ROCM_PATH;<job>/deps/prefix" \
  -DBUILD_PYTHON=OFF -DBUILD_TESTS=ON -DBUILD_TESTS_CPP=ON -DBUILD_TESTS_PYTHON=OFF -DBUILD_TESTS_WHEELS=OFF \
  -DBUILD_BENCH=OFF -DBUILD_DOCS=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DPUBLIC_API_COMPILERS=
utils/timeit.sh CV-CUDA-0.19 compile -- cmake --build <job>/build-hip -j96   # rc=0, 377/377 (ROCm 10.2.0, gfx942)
build-hip/bin/cvcuda_test_unit             # 63 passed / 1 skipped (StreamIdTest.HandleReuse) / 0 failed
build-hip/bin/nvcv_test_cudatools_system   # 1181/1188: 6x InterpolationVarShapeWrapTest.correct_shift (/0,/6,/7,/11,/12,/17; fixture race) + TypeTraitsMakeTypeVectorTest/3 -- the documented families
```

This is a porter smoke, not validation; `cvcuda_test_system` is left to the validator.

### Python bindings under HIP (Q1-independent part): done, pushed `17c66531..9b7738b7`

Three commits on top of the replay (head `9b7738b7`, recorded with `advance-head`; jargon clean; titles <= 72):

- `210ee74a [ROCm] Build the Python bindings with HIP`: `cmake/BuildPython.cmake` forwards `USE_HIP`, `CVCUDA_HIP_COMPAT_DIR`, `CMAKE_PREFIX_PATH`, `CVCUDA_ROCTX_LIBRARY` to the per-Python sub-projects; `python/CMakeLists.txt` repeats the host half of the top-level HIP setup (definitions, force-include, `hip_INCLUDE_DIRS`, `CUDA::cudart_static`/`CUDA::cuda_driver` -> `hip::host`, roctx for `NvtxRange.hpp`), about 15 lines, kept in place instead of factoring a `ConfigHIP.cmake` so the validated library CMake is untouched; `find_package(CUDAToolkit)` guarded in `python/common` and `python/mod_cvcuda`; compat header gains `cudaStreamLegacy`, `cudaStreamGetFlags`, `cudaErrorStubLibrary` (-> `hipErrorInsufficientDriver`; HIP has no stub library); `tests/cvcuda/nvtx_probe` not built under `USE_HIP` (the runner `cvcuda_test_python` already skips `test_nvtx_markers.py` when the probe file is absent, so no test change).
- `14dc247a [ROCm] Use the ROCm DLPack device type and stream convention`: `kDLGpuDevice` (= `kDLROCM` on HIP, `kDLCUDA` otherwise) in `DLPackUtils.hpp`, used at the four export sites (two in `DLPackUtils.cpp`, the CAI wrap in `ExternalBuffer.cpp`, `Image.cpp`); `IsCudaAccessible` also accepts `kDLROCM`/`kDLROCMHost` on HIP. Stream convention, beyond the plan: the DLPack spec gives ROCm a different `stream` reading (0 = default stream; 1 and 2 unused) and PyTorch ROCm passes `stream=0` from `torch.from_dlpack` when its current stream is the default, which the CUDA parser treats as "no sync" -- a producer/consumer race. On HIP, `ParseDLPackStreamArg` maps 0 to the legacy default stream with sync, and `RequestDLPackCapsule` asks producers for `stream=0` instead of 1 (PyTorch and CuPy ROCm happen to map 1 to `ExternalStream(1)` = `hipStreamLegacy`, so 1 worked by accident). The two multi-GPU tests that assert `__dlpack_device__() == (2, 1)` (`test_resource_lifetime.py`, `test_free_threading_acceptance.py`) now expect 10 when `cupy.cuda.runtime.is_hip`.
- `9b7738b7 [ROCm] Accept the default streams when wrapping an external stream`: found by the import smoke. `import cvcuda` wraps the null stream as `cvcuda.Stream.default`; `Stream(IExternalStream&)` validates with `cudaStreamGetFlags`, and on ROCm 10.2 `hipStreamGetFlags(nullptr)` returns `hipErrorInvalidValue` -> "ImportError: Invalid cuda stream". On HIP the check now skips the null stream and `hipStreamLegacy` (deferred `hip-stream-getflags-legacy-null`, see below).

clang-format 14.0.6 (the pre-commit pin) applied to the changed `.cpp`/`.hpp`; NOT to `cmake/hip/CvCudaHipCompat.h`, which the development line keeps hand-aligned (clang-format rewrites 300 lines of it).

Build (incremental in `<job>/build-hip`, Python 3.11 from the job venv on PATH, `nanobind==3.0.1` in the venv):
```bash
cmake <job>/build-hip -DBUILD_PYTHON=ON -DBUILD_PYTHON_WHEEL=OFF -DPYTHON_VERSIONS=3.11 -DBUILD_TESTS_PYTHON=ON
utils/timeit.sh CV-CUDA-0.19 compile -- cmake --build <job>/build-hip -j96   # rc=0, 0 errors at 9b7738b7; bin/cvcuda_test_python generated, no nvtx_probe
```

**The module links but does not import at `9b7738b7` -- this is the Q1 stop.** The shared object leaves `cvcudaBndBoxCreate/Submit`, `cvcudaBoxBlurCreate/Submit`, `cvcudaOSDCreate/Submit` undefined (the ROCm library build filters those operators out), so `import cvcuda` fails with `undefined symbol: cvcudaBndBoxSubmit`. Under Q1 (a) the module filters `OsdElement.cpp`, `operators/OpOSD.cpp`, `OpBndBox.cpp`, `OpBoxBlur.cpp` and guards `ExportBoxBlur`, `ExportOSD`, `ExportOpOSD`, `ExportOpBndBox`, `ExportOpBoxBlur` in `Main.cpp` (plus the OSD-group Python test files out of the ROCm run); under (b) the operators get ported and none of that is needed. Not chosen: nothing for it is committed.

Evidence for the committed Q1-independent work, from a throwaway local filter (the (a) edits above applied in the working tree, built, run, then `git checkout` back; `git status --porcelain` clean at push):
```
import cvcuda                                  # 0.19.0; Stream.default wraps the null stream
cvcuda.Tensor(...).cuda().__dlpack_device__()  # (10, 0)
cvcuda.as_tensor(<that buffer>)                # DLPack round trip ok; cvcuda.flip ok
# PyTorch 2.15.0+rocm10.2.0 (torch[device-gfx942], see below):
torch -> cvcuda.as_tensor -> cvcuda.flip -> torch.from_dlpack   # equals torch.flip
20 x (torch.rand 1x512x512x3 -> cvcuda.flip -> torch.from_dlpack) on torch's default stream   # all equal (stream=0 sync path)
cvcuda.as_image(...).cuda()                    # (10, 0), equals the source
```
The pytest suite was not run: it needs the Q1 resolution to import, and CuPy (43 test files) has no ROCm 10.2 wheel (PyPI has `cupy-rocm-7-0` only); the validator builds CuPy from source in its venv (authorized dependency build) or the plan's test step 4 is adjusted.

HIP runtime defect (ROCm 10.2.0 TheRock pip SDK, gfx942, amdgpu 6.16.13), one process per call, standalone reproducer:
```cpp
hipStream_t s = /* nullptr | hipStreamLegacy | hipStreamPerThread */;
unsigned f; hipStreamGetFlags(s, &f);   // null: hipErrorInvalidValue; legacy: SIGSEGV; per-thread: hipSuccess
int p; hipStreamGetPriority(s, &p);      // legacy: SIGSEGV
hipDevice_t d; hipStreamGetDevice(s, &d);// legacy: SIGSEGV
// hipStreamGetId / Synchronize / Query / IsCapturing: hipSuccess on all three handles
```
Registered `deferred.py` `hip-stream-getflags-legacy-null` (rocm-bug-report, component clr) on this project; the upstream issue (ROCm/rocm-systems, labels `bug` + the clr project label) is for jeff to file.

### Stopped: steps that wait on jeff's open questions

- **Q1 (OSD/BndBox/BoxBlur)**: the module filter and `Main.cpp` guards, the OSD-group test exclusions, and therefore an importable module, the Python test run, and review. Recommendation unchanged (plan: (a)).
- **Q2 (distribution name)** and **Q4 (Python versions)**: the whole wheel stage (`setup.py.in`, `pyproject.toml.in`, `README.md.in`, `build_wheels.sh`, `PYTHON_VERSIONS`, the `.libs` name, `Requires-Dist`), the fat-binary build for every target, and the `installation.rst` wheel section (which also cannot drop `-DBUILD_PYTHON=0` from the ROCm section until the module imports). Not started.
- **Q3 (Windows waiver)**: nothing to do on Linux; no Windows work attempted.
- **CUDA compile check (plan test step 6)**: still owed before review: nvcc configure/build of `release/0.19.0.amd0` with `-DBUILD_PYTHON=ON` on the mi355 host; `14dc247a`/`9b7738b7` are `#ifdef USE_HIP`-guarded and `kDefaultStream` is `1` on CUDA, so the CUDA objects should not change, but that is unproven.

Facts for the wheel step when it is unblocked (gathered at `9b7738b7`, gfx942-only build):
- NEEDED: `libcvcuda.so.0.19.0` -> `libnvcv_types.so.0`, `librocprofiler-sdk-roctx.so.1`, `libhipsolver.so.1`, `libamdhip64.so.7` (no direct `libhipblas`/`librocblas`; they come through hipSOLVER); `libnvcv_types` -> `libamdhip64.so.7`; `_cvcuda*.so` -> `libcvcuda.so.0`, `libnvcv_types.so.0`, roctx, `libamdhip64.so.7`. The ROCm 10.2 HIP soname is still `.so.7`. These ROCm sonames are the auditwheel `--exclude` set (plus whatever hipSOLVER pulls, by `ldd`).
- RUNPATHs currently carry absolute build-venv paths (`.../_rocm_sdk_devel/lib`, the clang runtime dir); the wheel must replace them (auditwheel repair, or `rocm_sdk` preload in `__init__.py`).
- `libcvcuda.so.0.19.0` is 147 MB for gfx942 alone (unstripped Release); risk 2 (25 targets) will multiply the device part.
- TheRock 10.2 PyTorch splits device code into per-target packages: `torch==2.15.0+rocm10.2.0` alone fails on the first kernel with `hipErrorInvalidKernelFile` ("Could not find device type specific kpack code objects"); install `torch[device-gfx942]` (extra `device-<gfx>`, package `amd-torch-device-<gfx>`). The validator's test venv needs the extra for its GPU.

Top-level oddity, not changed (validated code): `CMakeLists.txt` reads `INTERFACE_INCLUDE_DIRECTORIES` of `hip::host`, which ROCm 10.2's `hip-config` leaves unset, and falls back to `/opt/rocm/include` (absent here). The build works because every target that needs HIP headers links `hip::host`; the Python sub-project uses `hip_INCLUDE_DIRS` instead.

Telemetry: compile phases wrapped with `utils/timeit.sh`; state left at `porting` (lock held by linux-gfx942) because the port is not complete -- `ported` waits for Q1 and the wheel.

## Lesson for cuda-to-rocm: DLPack stream argument differs on ROCm

Reference file: the interop/runtime section that covers DLPack and `__cuda_array_interface__`. A HIP port that exports or imports DLPack must change two things besides the device type (`kDLROCM`, which PyTorch and CuPy ROCm emit and expect): the `stream` argument of `__dlpack__` means something else on ROCm. CUDA: 1 = legacy default, 2 = per-thread default, 0 disallowed. ROCm: 0 = default stream, 1 and 2 unused. PyTorch ROCm's `from_dlpack` passes `stream=0` when its current stream is the default, so a producer that keeps the CUDA reading ("0/None = no sync") silently skips the producer-to-consumer ordering. As a consumer, request `stream=0`. (CuPy and PyTorch ROCm map `stream=1` to `ExternalStream(1)`, which happens to be `hipStreamLegacy`, so the CUDA value works by accident.) `__cuda_array_interface__` keeps the CUDA stream values on ROCm, and `hipStreamLegacy`/`hipStreamPerThread` are numerically 1/2, so CAI code needs no change.

## Lesson for cuda-to-rocm: hipStreamGetFlags on default-stream handles

Reference file: `diagnosis.md` (runtime divergences). Code that validates an externally supplied stream with `cudaStreamGetFlags` breaks on HIP: on ROCm 10.2 `hipStreamGetFlags(nullptr)` returns `hipErrorInvalidValue` (CUDA: success), and `hipStreamGetFlags`, `hipStreamGetPriority` and `hipStreamGetDevice` crash on `hipStreamLegacy`. Treat the null stream and `hipStreamLegacy` as always valid before calling them. `hipStreamGetId`, `hipStreamQuery`, `hipStreamSynchronize` and `hipStreamIsCapturing` accept all three default handles.

## Lesson for moat-porting: TheRock PyTorch device packages

Reference: fleet build recipes / test venvs. From TheRock ROCm 10.2 on, `torch==<v>+rocm10.2.0` carries no GPU code objects; the first kernel fails with `hipErrorInvalidKernelFile` and `AMD_LOG_LEVEL=1` shows "Could not find device type specific kpack code objects". Install `torch[device-<gfx>]==<v>+rocm10.2.0` from the same index. Also: upgrading `rocm[libraries,devel]` in a venv that already has `rocm-sdk-device-*` wheels leaves them at the old version; upgrade them to the same version and re-run `rocm-sdk init`.

## Release ruling 2026-12-04: tags and versions carry no ROCm version

jeff, 2026-12-04: a release tag changes only when the source changes; a new ROCm minor never by itself cuts a new release. For this line:
- The tag format is `v{version}-amd{rev}` (re-recorded with `set-delivery`; it replaces the earlier `v{version}+rocm10.2.{rev}` and the briefly recorded `v{version}+rocm.{rev}`). The first release is `v<ver>-amd0`, a later fix release `v<ver>-amd1`, matching the port branch `release/<ver>.amd<rev>`. The ROCm version never goes in the tag.
- The GitHub release title is plain English with no revision: "<Project> <ver> for AMD GPUs"; a fix release adds ", update N".
- Only the wheel/package version names ROCm, and it always carries the port revision: `<ver>+rocm<X.Y>.amd<rev>` (e.g. `+rocm10.2.amd0` for the first release, `+rocm10.2.amd1` for the fix release tagged `-amd1`), never `+rocm10.2.0`. The build stamps `rocm<X.Y>` from the ROCm actually used; `<rev>` is an integer constant in the port's source that a fix release increases. pip orders `rocm10.2.amd0 < rocm10.2.amd1 < rocm10.3.amd0`, every package maps to exactly one tag, and a published file is never replaced by a same-named rebuild (jeff 2026-12-04; main 09e44bae).
- Non-Python artifacts (archives, conda packages) use the same `<ver>+rocm<X.Y>.amd<rev>` string wherever the version appears in the file name.
- No ROCm version in the source. Keep upstream's version string in the tree; stamp the `rocm<X.Y>` part of the wheel's local version label (`+rocm<X.Y>.amd<rev>`, below) and the ROCm requirement pin (`rocm...>=X.Y,<X.(Y+1)`) at build time from the ROCm actually used, and never make the build refuse a ROCm that differs from a hard-coded label. ROCm-specific package names (`cvcuda-rocm10.2`, `cupy-rocm-10-2`) and archive names are likewise derived at build time, so each ROCm's assets get distinct names and can sit side by side on one release.
- When a new ROCm minor comes out (tooling on main since cabeea6f; AGENTS.md and the moat-checkup skill have the procedure): validate the released commit under that ROCm on every required gate and record each pass with `moatlib.py record-rocm-validation <name> <platform> --rocm X.Y --sha <released sha> --evidence "<notes section>"` (it refuses any other commit); build that ROCm's assets from the same commit and bring jeff their names and sha256s; his approval is recorded with `moatlib.py approve-rocm-assets <name> --rocm X.Y --asset <file>=<sha256>... --by jeffdaily` (refused while a required gate lacks a pass under that ROCm); then `upstream.py --release-assets --apply --name <name> --asset <file>... --via <host> --container <name>` attaches them to the existing release. On a fail, a sync-style fix round tags the next revision (`+rocm.1`).
- Record per platform whether the binary is coupled to the ROCm minor (Warp's Windows DLL imports `hiprtc0717.dll` by name, so Windows needs a rebuild per minor; Linux imports only major-version sonames).

## Porting 2026-12-08 (porter, linux-gfx942): OSD-group replay, importable module, wheel

WHY: jeff ruled 2026-12-04 that OSD, BndBox, BoxBlur and their text renderer are ported on the `CV-CUDA` development line first and replayed here. That round (`310dd19d..f5b1b521` on the development line) passed review and validation on gfx90a, gfx1100 and gfx1201, jeff approved it (AMD-Ecosystem/CV-CUDA#2), and it is merged into the development line's port branch. This answers Q1 (option (b), by way of the development line). The earlier porter of this line had stopped; `set-state CV-CUDA-0.19 linux-gfx942 porting` re-stamped the lock to this job, as expected.

Host: MI300X (gfx942, wave64), `HIP_VISIBLE_DEVICES=4` (dispatcher pin; `amd-smi process` idle on every GPU at start), every GPU run under `ulimit -c 0`, one GPU process at a time. ROCm: TheRock pip SDK 10.2.0 in the job venv over the image's 10.1 (`rocm[libraries,devel]==10.2.0` plus every `rocm-sdk-device-*==10.2.0`, index `https://stable.repo.amd.com/rocm/whl-next/`, `rocm-sdk init`), `ROCM_PATH=$(rocm-sdk path --root)`. Fork clone: `GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/AMD-Ecosystem/CV-CUDA.git projects/CV-CUDA-0.19/src`, `upstream` remote added, git-lfs `pre-push` moved to `pre-push.lfs`, `protect-fork` installed; local `mirror-v0.19` for `jargon.py --port`.

### Replay of the development line's round (`9b7738b7..f3654b19`)

`6f7bd6b5`, `3da1ef8f`, `c93ced77` are this line's `210ee74a`, `14dc247a`, `9b7738b7` (checked: `git diff 9b7738b7 c93ced77` empty, and this branch's tree at `9b7738b7` equals `c93ced77`'s), so they were skipped. The other twelve, in order, `git cherry-pick -x` (all clean):

| development line | this line | title |
|---|---|---|
| `165c3fc6` | `2426c552` | Value-initialize the OSD text context colors with {} |
| `3939c757` | `5742b373` | [ROCm] Build the OSD, bounding box and box blur operators |
| `52d07530` | `24bf4024` | [ROCm] Document the Python bindings in the ROCm build (**adapted**) |
| `06928120` | `dab1fb83` | [ROCm] Skip the CUDA array rejection tests without image support |
| `a651e8d5` | `5a6b461f` | [ROCm] Describe the ROCm default stream in the DLPack comments |
| `8bce9347` | `52508b7a` | [ROCm] Mix a host plane into the failed image rebind test on ROCm |
| `10a67f14` | `82a4c5fc` | [ROCm] Keep the DLPack stream note's original lines intact |
| `02b83283` | `b6cbfedc` | [ROCm] Recognize pageable host memory when wrapping an array |
| `ac4d104d` | `5101353a` | [ROCm] Expect the HIP error name in the CheckError test |
| `0334d457` | `b198ede8` | [ROCm] Spin on the wall clock in the Python test delay kernels |
| `122417f9` | `10a726ab` | [ROCm] Find HIP instead of the CUDA Toolkit in the cvcuda package |
| `f5b1b521` | `f3654b19` | [ROCm] Scale the test spin by the device's wall clock rate |

Adaptation of `52d07530`: the development line passes `-DBUILD_PYTHON_WHEEL=0` and says wheel packaging is not supported for ROCm. This line ships a wheel, so its version drops `-DBUILD_PYTHON=0` without adding `-DBUILD_PYTHON_WHEEL=0` and leaves out the missing-wheel sentence; its message says so. Check: `git diff f5b1b521 f3654b19` is exactly that three-line installation.rst difference; every other file is byte-identical to the development line's approved tip.

(Process slip, fixed before any push: the first local attempt committed the unadapted cherry-pick because the adapted text was never staged; the branch was reset to `9b7738b7` and the replay redone. Nothing of it was pushed.)

### gfx942 build and tests of the replayed tree (`f3654b19`)

Prerequisites (job-local): googletest v1.14.0 into `<job>/deps/prefix`; `numpy==2.4.6 nanobind==3.0.1 Cython==3.2.9 fastrlock 'scipy>=1.15,<1.17' patchelf 'auditwheel>=6.4' build` in the job venv; CuPy v14.2.0 from a `--recurse-submodules` clone in `<job>/deps/cupy` (`CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx942 CUPY_NUM_BUILD_JOBS=96 ROCM_HOME=$ROCM_PATH $FLEET_VENV/bin/python -m pip install --no-build-isolation -v .`, rc=0; smoke `cupy 14.2.0, numpy 2.4.6, is_hip=True`, `arange(1000).sum()` = 499500).

```
cmake -S projects/CV-CUDA-0.19/src -B <job>/build-hip -G Ninja -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx942 \
  -DCMAKE_HIP_COMPILER=$ROCM_PATH/llvm/bin/clang++ -DCMAKE_PREFIX_PATH="$ROCM_PATH;<job>/deps/prefix" \
  -DBUILD_PYTHON=ON -DBUILD_PYTHON_WHEEL=OFF -DPYTHON_VERSIONS=3.11 -DBUILD_TESTS=ON -DBUILD_TESTS_CPP=ON -DBUILD_TESTS_PYTHON=ON \
  -DBUILD_TESTS_WHEELS=OFF -DBUILD_BENCH=OFF -DBUILD_DOCS=OFF -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DPUBLIC_API_COMPILERS=
utils/timeit.sh CV-CUDA-0.19 compile -- cmake --build <job>/build-hip -j96      # rc=0, 406/406
PYTHONPATH=<job>/build-hip/python3 python -c "import cvcuda"                     # imports; osd, bndbox, boxblur present
```
**The Q1 stop is cleared: the module imports.**

C++ (every `run_tests.sh` binary, each `NVCV_LEAK_DETECTION=abort utils/timeit.sh CV-CUDA-0.19 test -- <job>/build-hip/bin/<t>`, `LD_LIBRARY_PATH=$ROCM_PATH/lib`, `$ROCM_PATH/bin` on PATH):
```
cvcuda_test_cuda_architecture_policy   # 14 tests OK
cvcuda_test_package_config             # 2 tests OK
nvcv_test_types_system                 # 2248 run: 2247 passed, 1 skipped (TensorLayoutMakeExecTests.from_range/8c2fe60e, the test's own), 0 failed
nvcv_test_types_system_version_commit  # 1/1 passed
nvcv_test_types_unit                   # 700/700 passed
nvcv_test_cudatools_system             # 1188 run: 1180 passed, 8 failed (documented residuals)
cvcuda_test_system_smoke               # 14/14 passed
cvcuda_test_system                     # 7967 run: 7932 passed, 20 skipped, 15 failed, 488 s
cvcuda_test_system_hqresize_env        # 195 run: 193 passed, 2 skipped; + 1/1
cvcuda_test_unit                       # 80 run: 79 passed, 1 skipped (StreamIdTest.HandleReuse), 0 failed
```
- cudatools: `InterpolationVarShapeWrapTest/{0,5,6,7,11,12,17}.correct_shift` (fixture copy race, CVCUDA/CV-CUDA#309) and `TypeTraitsMakeTypeVectorTest/3`, the development line's families.
- cvcuda_test_system: OSD/BndBox/BoxBlur group 134 OK, 0 failed. 20 skips = the 18 of earlier records + the two `hipDeviceAttributeImageSupport` skips (`OpMerge_Negative`/`OpSplit_Negative ...cuda_array_rejected_by_image_container`, gfx942 has no image support). All 15 failures are copy-race members or the GammaContrast case: `OpColorTwistPlanarVarShape/{0,3}`, `OpPadAndStack.integer_planar_interleaved_parity`, `_/OpGammaContrast.varshape_correct_output/d1d45083`, `_/OpPadAndStackF16.correct_output/{30d50c81,74f61ec4,7e210ef2,93e396c0}`, `_/OpPadAndStackPlanar.varshape_matches_interleaved/{21ebbdc9,733015be,7ad6e0fc,86eb4c90,b42abf91,ba81082d,bed91630}` (`ba81082d` is a new member name of the same parametrized race family).

Python (build tree, real runner):
```
env -u PYTHONPATH NVCV_LEAK_DETECTION=abort FORCE_PYTHON_TESTS=1 utils/timeit.sh CV-CUDA-0.19 test -- bash <job>/build-hip/bin/run_tests.sh cvcuda,python
    # cvcuda_test_python: 13365 passed, 450 skipped, 0 failed, 237 s, rc=0
```
Skips: torch/torchvision absent, free-threaded ABI, two-GPU cases; `test_nvtx_markers.py` skipped by the runner (no probe under HIP).

**Comparison with the development line at `f5b1b521`:** identical shape. C++ counts match the gfx90a/gfx1100/gfx1201 records of that tip (types 2247/1 skip, types_unit 700, unit 79/1, cudatools residuals 6-10 in the same two families, system 7967 run with only race/GammaContrast failures, OSD group 134/134), and the Python suite matches exactly (13365 passed, 450 skipped, 0 failed). The gfx942-specific difference (2 extra skips for no image support) is the same as the development line's gfx942/gfx950 records.

Fleet trap: the job environment exports `PYTHONPATH=<job>/pylib` (holds typing_extensions, jsonschema, ...). `pip install` into another interpreter then reports packages "already satisfied" that the build's own `PYTHONPATH=<build>/python3` hides (nanobind stubgen on Python 3.10 failed with "requires the 'typing_extensions' package"). Install with `env -u PYTHONPATH`.

### The wheel (`f3654b19..c895c322`)

- `[ROCm] Package the Python bindings as a ROCm wheel` (`cmake/BuildPython.cmake`, `python/setup.py.in`, `python/pyproject.toml.in`, `python/build_wheels.sh`, new `python/README.rocm.md.in`). Under `USE_HIP` with the wheel target on: the ROCm `X.Y` is read at configure time from `rocm-core/rocm_version.h` (found through `hip_INCLUDE_DIRS`, `ROCM_PATH`, `/opt/rocm`); distribution `cvcuda-rocm<X.Y>` (wheel file prefix `cvcuda_rocm<X>_<Y>`), version `<project version>+rocm<X.Y>.amd<rev>` with `set(CVCUDA_ROCM_WHEEL_REVISION 0)` the integer revision constant in `cmake/BuildPython.cmake`, `Requires-Dist: rocm[libraries]>=X.Y,<X.(Y+1)`, classifier `Environment :: GPU` instead of the two NVIDIA CUDA ones, the ROCm README. No ROCm version is in tracked source (checked: `grep -n '10\.2\|10_2'` over the changed files is empty); an explicit `-DPYTHON_WHEEL_VERSION_SUFFIX` still wins. auditwheel `--exclude`s `libamdhip64.so.*`, `librocprofiler-sdk-roctx.so.*`, `libhipsolver.so.*` (passed to `build_wheels.sh` through `CVCUDA_WHEEL_AUDITWHEEL_EXCLUDES`, `:`-separated because CMake splits `;` lists into separate arguments; default `libcuda.so.1`). Runtime library lookup: picked a preload over site-packages-relative RUNPATHs, as TheRock's PyTorch wheels do: the generated `cvcuda/__init__.py` (HIP builds only, prepended to `EXTRA_IMPORTS`) does `rocm_sdk.initialize_process(preload_shortnames=["amdhip64", "rocprofiler-sdk-roctx", "hipsolver"])` when `rocm_sdk` imports, and otherwise leaves the libraries to the dynamic linker (system-wide ROCm). Reason: RUNPATHs would hard-code the `_rocm_sdk_core`/`_rocm_sdk_libraries` package layout, while `rocm_sdk.find_libraries` is TheRock's supported lookup. CUDA path: the three templates expand byte-identically for CUDA 12 (`cmake -P agent_space/tmplcmp/cmp.cmake`, old vs new template with the CUDA branch's variables: `setup.py.in identical`, `pyproject.toml.in identical`, `README identical`), and the `build_wheels.sh` command line is unchanged on CUDA (`_build_wheels_env` is empty there).
- `[ROCm] Document the ROCm wheel build` (`docs/sphinx/installation.rst`, ROCm section): wheel name/version scheme, the no-vendoring rule, the all-targets build command (`-DCMAKE_HIP_ARCHITECTURES="$(rocm-sdk targets)"`), wheel-step prerequisites, the install command with `device-<gfx>`.

Release rulings applied: tag/branch untouched; version `0.19.0+rocm10.2.amd0` stamped at build time; revision an integer constant in source; no ROCm version in tracked source. The release-archive license-texts ruling does not apply: the wheel bundles no ROCm library (`unzip -l` lists only `libcvcuda`, `libnvcv_types`, the four extension modules, `__init__.py`, stubs, `tv/`, and CV-CUDA's `LICENSE.md`).

Q2 (distribution name): read as answered by the 2026-12-04 release ruling, which names `cvcuda-rocm10.2` as the example of a build-time-derived ROCm package name; implemented as `cvcuda-rocm<X.Y>`. If jeff meant something else (the plan's `cvcuda-rocm10`), it is one line in `cmake/BuildPython.cmake`. Q4 (Python versions): the ruled matrix, 3.10-3.13 (`-DPYTHON_VERSIONS="3.10;3.11;3.12;3.13"`), so no 3.14 module; the generated metadata still carries upstream's 3.14 classifier and `<3.15` bound (cosmetic; the cp310-cp313 tags gate installation). Q3: the windows waiver is recorded on this project.

gfx942-only wheel (iteration build, documented `build.sh` path):
```
CVCUDA_BUILD_JOBS=96 utils/timeit.sh CV-CUDA-0.19 compile -- <src>/build.sh release <job>/build-whl942 -DUSE_HIP=1 \
  -DCMAKE_HIP_ARCHITECTURES=gfx942 -DCMAKE_PREFIX_PATH="$ROCM_PATH;<job>/deps/prefix" -DPYTHON_VERSIONS="3.10;3.11;3.12;3.13"
# rc=0 -> cvcuda_rocm10_2-0.19.0+rocm10.2.amd0-cp310.cp311.cp312.cp313-cp310.cp311.cp312.cp313-manylinux_2_38_x86_64.whl (28 MB)
```
Interpreters: Python 3.10/3.12/3.13 from `uv python install` into `<job>/pythons` (with per-version venvs holding `nanobind==3.0.1`, numpy, and for 3.10 `typing_extensions`, exposed as `python3.1x` wrapper scripts in `<job>/pybin`); 3.11 = the job venv. `uv python install` also drops `python3.1x` links into `~/.local/bin` (shared home): removed right away. Wheel contents: four `_cvcuda.cpython-31x` modules (NEEDED: the hashed `libcvcuda`/`libnvcv_types`, `librocprofiler-sdk-roctx.so.1`, `libamdhip64.so.7`; RPATH `$ORIGIN/../cvcuda_rocm10_2.libs`), `cvcuda_rocm10_2.libs/libcvcuda-<hash>.so.0.19.0` (148 MB, NEEDED adds `libhipsolver.so.1`) and `libnvcv_types-<hash>.so.0.19.0`; no ROCm library. METADATA: `Name: cvcuda-rocm10.2`, `Version: 0.19.0+rocm10.2.amd0`, `Requires-Dist: rocm[libraries]<10.3,>=10.2`. Platform tag `manylinux_2_38` (max `GLIBC_2.38`): built on the host (Ubuntu 24.04, glibc 2.39), not in a manylinux_2_28 container; see the question below.

Installed-wheel tests (fresh `uv venv` per Python under `$FLEET_VENV/pyenvs/test-3.1x`, `rocm[libraries,device-gfx942]==10.2.*` from the TheRock index, then the wheel; `LD_LIBRARY_PATH` unset):
- `rocm[device]` is NOT the local GPU: on the index it resolved to `rocm-sdk-device-gfx1010`. Install `device-<gfx>`; README and docs say so.
- 3.12: `importlib.metadata.version("cvcuda-rocm10.2")` = `0.19.0+rocm10.2.amd0`, `cvcuda.__version__` = `0.19.0` (upstream's module version, unchanged), flip on the GPU, `__dlpack_device__()` = `(10, 0)`; no `LD_LIBRARY_PATH` needed (the preload works).
- Full suite against the installed wheel, Python 3.11, in a venv with its own `rocm[libraries,devel,device-gfx942]==10.2.*` and a CuPy v14.2.0 built against that venv's `rocm-sdk path --root`, CuPy imported before collection (`python -c "import sys, cupy, pytest; sys.exit(pytest.main(sys.argv[1:]))" -q tests/cvcuda/python --ignore=tests/cvcuda/python/test_nvtx_markers.py`, `CVCUDA_VERSION=0.19.0`): **13365 passed, 450 skipped, 0 failed**, the build tree's result exactly.

### The all-targets release build (plan risk 2) and `[ROCm] Compress the embedded GPU code objects`

First attempt, every target of `rocm-sdk targets` (25: gfx1010-1012, gfx1030-1036, gfx1100-1103, gfx1150-1153, gfx1200, gfx1201, gfx1250, gfx908, gfx90a, gfx942, gfx950), at the wheel commits:
```
CVCUDA_BUILD_JOBS=128 utils/timeit.sh CV-CUDA-0.19 compile -- <src>/build.sh release <job>/build-rel -DUSE_HIP=1 \
  -DCMAKE_HIP_ARCHITECTURES="$(rocm-sdk targets)" -DCMAKE_PREFIX_PATH="$ROCM_PATH;<job>/deps/prefix" -DPYTHON_VERSIONS="3.10;3.11;3.12;3.13"
# rc=1 after 3700 s: lib/libcvcuda.so.0.19.0 fails to link,
# ld.lld: error: ...Types.cpp.o:(.gcc_except_table...): relocation R_X86_64_PC32 out of range
```
Magnitudes: `libcvcuda_priv.a` 2.93 GB; `OpRemap.cu.o` 539 MB (`.hip_fatbin` 532 MB), `OpWarpPerspective` 208 MB, `OpGaussian` 202 MB; the slowest objects take 20-58 min each at 25 targets. zlib level 6 on OpRemap's bundle: 5.4x.

Fix, keeping every target: `b0ee10e7` adds `--offload-compress` to `CMAKE_HIP_FLAGS` under `USE_HIP` (top-level `CMakeLists.txt`, after `-ffp-contract=on`). Rebuild, same command: **rc=0**, wheel built and repaired. Results: `libcvcuda_priv.a` 152 MB, `libcvcuda.so.0.19.0` 121 MB (smaller than the uncompressed gfx942-only build's 148 MB), wheel `cvcuda_rocm10_2-0.19.0+rocm10.2.amd0-cp310.cp311.cp312.cp313-cp310.cp311.cp312.cp313-manylinux_2_38_x86_64.whl` 92.7 MB, sha256 `d0bb9b4911665d543d869b5f196792d386d0efbf850eaa436f5c26308608dd15` (job-local artifact, not published). Each object embeds a `CCOB` (compressed) bundle; `clang-offload-bundler --list --type=o` on `OpFlip.cu.o`'s `.hip_fatbin` lists all 25 `hip-amdgcn-amd-amdhsa--gfx*` entries plus the host entry. Wheel README lists the 25 targets and the `device-gfx942` install line. Build time is dominated by the device compiles (about an hour at -j128/-j160 on this 192-core host, ccache warm for host objects on the second run); not shortened.

### Tests at the head `b0ee10e7` (gfx942, from the all-targets tree and its wheel)

C++ (the `run_tests.sh` list from `<job>/build-rel`, the tree the wheel packs; each `NVCV_LEAK_DETECTION=abort utils/timeit.sh CV-CUDA-0.19 test -- <job>/build-rel/bin/<t>`):
```
cvcuda_test_cuda_architecture_policy   # 14 tests OK
cvcuda_test_package_config             # 2 tests OK
nvcv_test_types_system                 # 2248 run: 2247 passed, 1 skipped, 0 failed
nvcv_test_types_system_version_commit  # 1/1 passed
nvcv_test_types_unit                   # 700/700 passed
nvcv_test_cudatools_system             # 1188 run: 1181 passed, 7 failed (InterpolationVarShapeWrapTest/{0,6,7,11,12,17}.correct_shift, TypeTraitsMakeTypeVectorTest/3)
cvcuda_test_system_smoke               # 14/14 passed
cvcuda_test_system                     # 7967 run: 7929 passed, 20 skipped, 18 failed, 485 s
cvcuda_test_system_hqresize_env        # 193 passed, 2 skipped (three sub-runs) + 1/1
cvcuda_test_unit                       # 80 run: 79 passed, 1 skipped (StreamIdTest.HandleReuse), 0 failed
```
cvcuda_test_system failures, all copy-race (CVCUDA/CV-CUDA#309) or the GammaContrast case: `OpColorTwistPlanarVarShape/{0,3}`, `OpPadAndStack.integer_planar_interleaved_parity`, `_/OpGammaContrast.varshape_correct_output/d1d45083`, `_/OpPadAndStackF16.correct_output/{30d50c81,74f61ec4,7e210ef2,93e396c0,b6ce2c6a}`, `_/OpPadAndStackPlanar.varshape_matches_interleaved/{21ebbdc9,524fa942,69fb71be,733015be,7ad6e0fc,86eb4c90,8ba5f8fc,b42abf91,bed91630}` (every name appears in an earlier record of this family). OSD/BndBox/BoxBlur 134 OK. So compressed bundles and the 25-target binary change nothing on gfx942.

Installed release wheel (the `d0bb9b49...` file above):
```
# each of $FLEET_VENV/pyenvs/test-3.10 .. test-3.13 (fresh uv venvs, rocm[libraries,device-gfx942]==10.2.* + the wheel), LD_LIBRARY_PATH unset
python agent_space/wheel_smoke.py   # all four: dist 0.19.0+rocm10.2.amd0, module 0.19.0, flip/resize/gaussian on a cvcuda.Stream, (10, 0) DLPack device, osd/bndbox/boxblur present: SMOKE OK
# test-3.11 with its own rocm[devel] and CuPy built against it; CuPy imported first (see the question below)
python -X faulthandler -c "import sys, cupy, pytest; sys.exit(pytest.main(sys.argv[1:]))" -q -rfE -p no:cacheprovider tests/cvcuda/python --ignore=tests/cvcuda/python/test_nvtx_markers.py
    # 13365 passed, 450 skipped, 0 failed, 215 s
```
The plan asked for the full run on 3.12; it ran on 3.11 because the coherent CuPy-for-ROCm-10.2 test venv was built there (a CuPy built in the 3.12 venv against the job venv's ROCm put two HIP runtimes in the process: `hipErrorContextIsDestroyed`, wrong values; a test-environment error, not the wheel). 3.10, 3.12 and 3.13 got the import-plus-smoke run.

Comparison with the development line at `f5b1b521`: same shape on every suite (see the build-tree comparison above); nothing new.

### Gates
- `python3 utils/jargon.py --port CV-CUDA-0.19` -> `jargon: clean`. `python3 utils/check.py commits` -> ok. `utils/prose.py` clean on the new commit bodies (identifiers in code spans after it flagged lowercase `rocm`). Titles <= 72, `[ROCm]` on every new commit except `2426c552` (shared-code fix, as on the development line), AI disclosure and fenced Test Plan in each, no trailer.
- Integrity: `git -C projects/CV-CUDA-0.19/src status --porcelain --untracked-files=no` empty at `b0ee10e7`.
- Pushed `9b7738b7..b0ee10e7` to `release/0.19.0.amd0` (plain push); `advance-head CV-CUDA-0.19 b0ee10e7`.

### Still owed (not done on this host)
- **CUDA compile (plan test step 6)** of `b0ee10e7` with nvcc and `-DBUILD_PYTHON=ON` (mi355 host). What can reach nvcc beyond the development line's nvcc-checked `f5b1b521`: the three Python packaging templates (proven to expand byte-identically for CUDA 12 by the `cmake -P` comparison above), `build_wheels.sh` (default exclude list unchanged), `cmake/BuildPython.cmake` (new blocks under `if(USE_HIP)`; `_build_wheels_env` empty on CUDA), top-level `CMakeLists.txt` (`--offload-compress` inside `if(USE_HIP)`), docs. No device source changed. Expected identical; unproven until run.
- wave32 (gfx1100/gfx1201) and gfx90a runs of the same wheel: validators.

### Questions for jeff (open; not decided here)
- **J1. Wheel platform tag.** The plan's build container is TheRock's manylinux_2_28 image; this host has no docker/podman, so the wheel was built on the host (Ubuntu 24.04, glibc 2.39) and auditwheel tagged it `manylinux_2_38` (highest symbol `GLIBC_2.38`). It installs on glibc >= 2.38 only (not Ubuntu 22.04, not RHEL 9), while TheRock's own ROCm wheels are manylinux_2_28. Options: (a) build the release asset in a manylinux_2_28 container on a host that has a container runtime (nothing in the source changes; `AUDITWHEEL_PLAT` is honored by `build_wheels.sh`); (b) accept `manylinux_2_38` for this release. Recommendation: (a), because the wheel otherwise excludes the most common enterprise distributions. Does not block review of the source.
- **J2. `import cvcuda` before CuPy breaks CuPy's runtime compilation in a TheRock pip environment.** The wheel finds the ROCm libraries through `rocm_sdk.initialize_process(preload_shortnames=["amdhip64", "rocprofiler-sdk-roctx", "hipsolver"])`, which is what TheRock's PyTorch wheels do. That loads `libamdhip64`/`libamd_comgr` through the `_rocm_sdk_core/lib` path. A CuPy built from source links the same files through `_rocm_sdk_devel/lib` (hardlinks of one inode, so one runtime), but hiprtc then resolves its HIP headers from the load path of the runtime, and `_rocm_sdk_core` carries no HIP headers: every CuPy JIT kernel compiled after `import cvcuda` fails with `HIPRTC_ERROR_COMPILATION` (libstdc++ `initializer_list` errors). Evidence: probe `agent_space/rtc_probe.py` (CuPy only: ok; preload of `amdhip64` alone, from the core path: FAIL; `import cupy` then `import cvcuda`: ok); full suite on the installed wheel, plain order: 1074 failed (1073 `HIPRTC_ERROR_COMPILATION`), 12291 passed; CuPy imported first: 13365 passed, 0 failed. The same preload in `import torch` (TheRock PyTorch) would break CuPy the same way, so this looks like a TheRock layout issue (headers only in `rocm-sdk-devel`, runtime loaded from `rocm-sdk-core`) rather than a CV-CUDA defect. Options: (a) keep the preload (PyTorch parity) and say in the wheel README that CuPy should be imported before `cvcuda` when CuPy JIT kernels are used; (b) skip the preload when `libamdhip64` is already loadable without it (does not help the cvcuda-first order); (c) drop the preload and require `LD_LIBRARY_PATH`/a system ROCm (worse for users). Separately, a ROCm/TheRock issue may be worth filing (component: clr/hiprtc header lookup). Recommendation: (a) plus the upstream report; not implemented, your call.
- Q2 interpretation (above): `cvcuda-rocm<X.Y>` taken from the release ruling's example; confirm.

## Lesson for cuda-to-rocm: compress offload bundles before building for every ROCm target

Reference file: the build and link problems reference (Linux). A HIP library built for all ~25 targets a ROCm release supports can carry gigabytes of embedded code objects: here 2.9 GB in one static archive, 532 MB for a single object's `.hip_fatbin`. The final shared-library link then fails with `ld.lld: error: ... relocation R_X86_64_PC32 out of range`, because the device data pushes sections past the reach of 32-bit PC-relative relocations. Add `--offload-compress` to the HIP compile flags (CMake: `CMAKE_HIP_FLAGS`): each object then embeds a compressed (`CCOB`) bundle that the HIP runtime decompresses at module load. In this project the library went from unlinkable to 121 MB for 25 targets, smaller than the uncompressed single-target build (148 MB), with no test change. `clang-offload-bundler --list --type=o --input=<extracted .hip_fatbin>` still lists every target of a compressed bundle.

## Lesson for cuda-to-rocm: ROCm Python packages (TheRock) and runtime compilation

Reference file: `linux-host-setup.md` (pip-installed ROCm SDK) or `diagnosis.md`. Two traps when a port's Python package relies on the `rocm` pip packages. (1) The generic `device` extra (`pip install "rocm[device]"`) picks the local GPU only when `offload-arch` can run while pip builds the `rocm` sdist: the sdist resolves the extra at build time from `ROCM_SDK_TARGET_FAMILY` if set, else by running `offload-arch` from the interpreter's scripts directory or PATH. In a fresh venv there is no `offload-arch` yet (`rocm-sdk-core`, which provides it, is installed by the same command), so it silently falls back to the packaged default, gfx1010 in 10.2.0 (`rocm-sdk-device-gfx1010` on an MI300X here). Name the target extra (`rocm[libraries,device-gfx942]`) or set `ROCM_SDK_TARGET_FAMILY`. Reported as ROCm/TheRock#10557 (https://github.com/ROCm/TheRock/issues/10557, filed 2026-12-07). (2) `rocm_sdk.preload_libraries("amdhip64")` (what TheRock's PyTorch wheels do on import) loads the HIP runtime through `_rocm_sdk_core/lib`. hiprtc resolves its HIP headers relative to where the runtime was loaded, and the core package has no HIP headers, so any hiprtc user that runs afterwards (a CuPy built from source against `rocm-sdk path --root`, for example) fails every JIT compile with `HIPRTC_ERROR_COMPILATION` and libstdc++ errors such as `initializer_list: expected '{'`. Loading the runtime through the devel path first (import CuPy before the package that preloads) avoids it. Also: a test venv whose CuPy links one venv's ROCm while the package preloads another venv's ROCm puts two HIP runtimes in one process (`hipErrorContextIsDestroyed`, wrong values); build CuPy against the same environment's ROCm.

## Lesson for moat-porting: fleet job Python environment traps

Reference: fleet build recipes / test venvs. (1) Fleet jobs export `PYTHONPATH=<job>/pylib` (typing_extensions, jsonschema, ...). `pip install` into another interpreter then reports a package "already satisfied" that a build hides by setting its own `PYTHONPATH` (nanobind stubgen on Python 3.10 failed with "requires the 'typing_extensions' package"). Install with `env -u PYTHONPATH`. (2) `uv python install` also writes `python3.<minor>` links into `~/.local/bin`, which every job on the host shares; remove the links it created (or use `--no-bin`) and reach the interpreters by full path or job-local wrapper scripts. A symlink to a venv's interpreter does not activate the venv (the venv is found next to the invoked path); use a wrapper script that `exec`s the venv's interpreter. (3) The fleet guard refuses `pip install` whose command line does not name `$FLEET_VENV`; job-local venvs for extra Python versions go under `$FLEET_VENV/pyenvs/`.

### surface.json at `ported`
Filled for the pre-push surface gate (it refused the `ported` push with 45 components "neither covered nor scoped out"): 31 covered with evidence from this round, 14 scoped out with reasons. `python3 utils/check.py surface` -> ok. **J3 for jeff (confirm, not decided here):** the scoped-out entries include the benchmarks (`BUILD_BENCH`, `cvcuda_bench_device_utils`) and samples (`BUILD_SAMPLES`), both default OFF upstream and never in this line's plan or the development line's port; also the free-threading probe (3.14t, outside the ruled matrix) and the NVTX probe (no roctx injection API). If any of these should ship with the release, say which.

## Review 2026-12-08 (reviewer, linux-gfx942) at `b0ee10e7`

Scope: `release/0.19.0.amd0` vs `v0.19.0` (`3c06df7f` = `mirror-v0.19`), 40 commits. Replay checked, not re-reviewed: `git diff f5b1b521 f3654b19` is exactly the three adapted `installation.rst` lines (development line's approved tip otherwise byte-identical). Full read of the new work `f3654b19..b0ee10e7` (top-level `CMakeLists.txt`, `cmake/BuildPython.cmake`, `python/build_wheels.sh`, `setup.py.in`, `pyproject.toml.in`, new `README.rocm.md.in`, `installation.rst`) against the unchanged surrounding code (`python/__init__.py.in`: the preload lands before `from ._cvcuda import *`; `build_wheels.sh` `PLATFORM_TAG`/`REPAIRED_WHEEL_DIR`). Checked against the TheRock `rocm==10.2.0` sdist source (`pip download --no-deps`): `initialize_process(preload_shortnames=...)` exists with that signature, `amdhip64`/`rocprofiler-sdk-roctx`/`hipsolver` are registered shortnames, missing libraries are skipped, not raised; the `libraries` and `device-<gfx>` extras exist. CUDA side: `cmake -P` expansion of the old and new `setup.py.in`/`pyproject.toml.in` with the CUDA else-branch's variables is byte-identical; `README.md.in` is untouched; `build_wheels.sh` still passes only `--exclude libcuda.so.1` by default; `--offload-compress` and the preload sit inside `if(USE_HIP)`. `jargon.py --port`: clean; titles <= 72; no trailers; fork clone clean.

Not findings (jeff's rulings or open questions): J1 (platform tag, ruled: manylinux_2_28 container), the `cvcuda-rocm<X.Y>` name (ruled), J2, J3. J2 note: whatever jeff rules, the Test Plan of `76e584c0` (`python -m pytest tests/cvcuda/python` in plain order) has to match it, since in plain order that command fails 1074 tests under a source-built CuPy (notes above).

### Findings

R1. **The wheel README says a system-wide ROCm works instead of the ROCm Python packages; pip refuses that install.** `python/README.rocm.md.in:25` ("A system-wide ROCm ${_rocm} installation on the library search path works too."), and `docs/sphinx/installation.rst:411` implies the same ("loads the libraries from it, or from a system-wide ROCm installation"). The wheel's metadata has a hard `Requires-Dist: rocm[libraries]<10.3,>=10.2` (`cmake/BuildPython.cmake`, `CVCUDA_WHEEL_ROCM_REQUIREMENT`). `rocm` is not on PyPI under those versions (PyPI's `rocm` is an unrelated 0.1.0 placeholder sdist, checked at https://pypi.org/pypi/rocm/json), so a user with only a system ROCm who runs the README's `pip install ./cvcuda_rocm10_2-*.whl` gets "No matching distribution found for rocm[libraries]". The runtime fallback in `__init__.py` is real, but only reachable through `pip install --no-deps` (which then also skips numpy). Fix: either drop the sentence and the "or from a system-wide ROCm installation" clause, or say how (`--no-deps`, numpy installed separately, ROCm libraries on the loader path). The `__init__.py` preload comment is accurate and needs no change.

R2. **Overstated lesson: "`pip install "rocm[device]"` does not select the local GPU"** (`## Lesson for cuda-to-rocm: ROCm Python packages (TheRock) and runtime compilation`, trap (1)). The `rocm==10.2.0` sdist's `setup.py` resolves the generic `device` extra at sdist build time with `_dist_info.determine_target_family()`: `ROCM_SDK_TARGET_FAMILY` if set, else `discover_current_target_family()`, which runs `offload-arch` from the interpreter's scripts dir or PATH, and falls back to `DEFAULT_TARGET_FAMILY = 'gfx1010'` when that finds nothing. So the gfx1010 result is the fallback when `offload-arch` cannot run during the build (a fresh venv has none yet, because `rocm-sdk-core` that provides it is being installed in the same command), not a rule that the generic extra never matches the GPU. Reword before promotion: the generic `device` extra picks the GPU only when `offload-arch` already runs at install time, otherwise silently resolves to gfx1010; name the target extra (`device-gfx942`) or set `ROCM_SDK_TARGET_FAMILY`. The README and docs already use the target extra, so no source change follows.

### Still owed before presenting (not a review gate)
nvcc compile of `b0ee10e7` (AGENTS: CUDA compile before bringing jeff a round). The CUDA-visible delta over the nvcc-checked `f5b1b521` (PASS 2026-12-05, `BUILD_PYTHON` on, wheel built) is shown inert above, so the run should be a formality, but it has not been done at this head.

Verdict: **changes-requested** (R1 in the fork; R2 in this file).
## CUDA no-regression compile at b0ee10e7 (job-local nvcc 12.8, 2026-12-08)
RESULT: **PASS, no regression on the CUDA path.** The release-line head `b0ee10e7` (`release/0.19.0.amd0`) and the baseline `3c06df7f` (`mirror-v0.19` tip = upstream tag `v0.19.0`) both configure, compile, link and build the repaired `cvcuda_cu12-0.19.0-cp311-cp311-manylinux_2_38_x86_64.whl` with nvcc 12.8, `BUILD_PYTHON` on (wheel target at its default ON), tests on. Same diagnostics on both, no compiler warning on either. All 79 CUDA objects and the linked `libcvcuda.so.0.19.0` have identical normalized SASS; the wheels have identical METADATA, WHEEL and member list. Every host-object difference is a `__LINE__` shift or an unguarded test edit already in the development line's nvcc-checked tip (below). This settles the "Still owed" CUDA compile item above. Compile and link only, no GPU of any kind. Not a pipeline role: no lock, stage or platform state touched; nothing pushed to the fork; no `gh` writes. Host: MI300X fleet host (not the mi355 host the plan named; nvcc does not need a GPU).

Toolchain (all job-local; nothing in shared paths): CUDA 12.8.1 runfile `cuda_12.8.1_570.124.06_linux.run` (md5 `e281945bf4ea42788db29457ebc1e6ae`, matches NVIDIA's list) unpacked with `sh <runfile> --extract=<job>/cudax --tmpdir=<job>/tmp` only (no install step, no `--toolkitpath`), then the toolkit components (`cuda_cccl cuda_cudart cuda_cuobjdump cuda_cupti cuda_cuxxfilt cuda_nvcc cuda_nvdisasm cuda_nvml_dev cuda_nvprune cuda_nvrtc cuda_nvtx cuda_opencl cuda_profiler_api cuda_sanitizer_api libcublas libcufft libcufile libcurand libcusolver libcusparse libnpp libnvfatbin libnvjitlink libnvjpeg`) merged with `cp -al` into one root `<job>/cuda`, `include -> targets/x86_64-linux/include` and `lib64 -> targets/x86_64-linux/lib` links added. nvcc `V12.8.93`; this toolkit ships `nvdisasm`, so `cuobjdump -sass` works without a borrowed disassembler. `/usr/local/cuda` absent before the extract, after it and at the end of the job (extract mode never touches it). No driver: `LIBRARY_PATH=<job>/cuda/lib64/stubs` for links, and `LD_LIBRARY_PATH=<job>/cv/cudastub` (`libcuda.so.1 -> <job>/cuda/lib64/stubs/libcuda.so`) so `nanobind.stubgen` can import `cvcuda` in the wheel step. gcc 13.3.0, cmake 3.31.6 and ninja 1.13.0 from the job venv, Python 3.11.17 (job venv); `nanobind==3.0.1`, `patchelf` 0.19.3, `auditwheel` 6.8.2 pip-installed into the job venv. googletest v1.14.0 with gmock into `<job>/cv/gtest`; git-lfs 3.6.1 binary in `<job>/tools/bin` (`git lfs install --local && git lfs pull`) to materialize `src/nvcv/util/stubs/*_stub.so`. Trees: two separate fork clones, detached at `b0ee10e722f28a24fd195cf108e0ad0a48bfe504` (`<job>/cv/head`) and `3c06df7feb75510c3e4a80dfd6da30b8fbed0dd6` (`<job>/cv/base`, `origin/mirror-v0.19`; `git ls-remote` of upstream gives the same sha for `refs/tags/v0.19.0`); neither has modified tracked files.

Commands (same for both trees, the development line's 2026-12-05 recipe, sm_80 only, 48 jobs per tree, both trees concurrently):
```
unset PYTHONPATH
export PATH=<job>/venv/bin:<job>/tools/bin:<job>/cuda/bin:/usr/bin:/bin
export CUDAToolkit_ROOT=<job>/cuda CUDACXX=<job>/cuda/bin/nvcc CMAKE_PREFIX_PATH=<job>/cv/gtest GTEST_ROOT=<job>/cv/gtest
export LIBRARY_PATH=<job>/cuda/lib64/stubs LD_LIBRARY_PATH=<job>/cv/cudastub CCACHE_DISABLE=1 TMPDIR=<job>/tmp
cmake -S <tree> -B <tree>/build-cuda -G Ninja -DUSE_HIP=OFF -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CUDA_COMPILER=<job>/cuda/bin/nvcc -DCUDAToolkit_ROOT=<job>/cuda \
  -DCMAKE_PREFIX_PATH=<job>/cv/gtest -DGTest_DIR=<job>/cv/gtest/lib/cmake/GTest \
  -DBUILD_PYTHON=ON -DPYTHON_VERSIONS=3.11 -DBUILD_TESTS=ON -DBUILD_TESTS_CPP=ON -DBUILD_TESTS_PYTHON=ON \
  -DBUILD_TESTS_WHEELS=OFF -DBUILD_BENCH=OFF -DBUILD_DOCS=OFF -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DPUBLIC_API_COMPILERS= -DCVCUDA_BUILD_JOBS=48
utils/timeit.sh CV-CUDA-0.19 cuda-compile -- cmake --build <tree>/build-cuda -j48 -- -k 0
```

Results:
- Configure: rc=0 on both. Log differences: the line numbers of the four `ConfigCompiler.cmake` "gcc-11 not found" warnings (`:114` head vs `:108` base, included from `CMakeLists.txt:209` vs `:110`) and of the four `CMake Warning (dev) at cmake/BuildPython.cmake:<n> (add_custom_command)` warnings (`268/282/289/302` vs `202/216/223/236`), shifted by the port's added lines; plus upstream's "Manually-specified variables were not used by the project: USE_HIP" on the base only (expected).
- Build: rc=0 on both, first attempt, 428/428 steps, 292 s each, wheel repaired in each (`nanobind.stubgen` against the driver stub as in the development line's entries). Build logs with tree paths normalized and progress lines dropped differ only in a setuptools temp directory name and the order of Python `set` printouts in auditwheel's library listing.
- Diagnostics: `grep -iE 'warning|error'` over each build log, paths normalized: the same 17 lines on both (two `CMake Warning (dev) at CMakeLists.txt:24 (find_package)` in the standalone sub-configures from `GTEST_ROOT`/CMP0144, four setuptools `pyproject.toml` overwrite lines, and `CheckError.cpp`/`TestCheckError.cpp`/`nanobind/src/error.cpp` progress lines). **No compiler warning on either tree.**
- Build graph and flags: 401 object/library edges in each top-level `build.ninja`; the 377 compile commands from `ninja -t commands all`, tree path normalized and depfile/output arguments dropped, are identical. `--offload-compress` (`b0ee10e7`, inside `if(USE_HIP)`) appears in no CUDA command.
- Device code: `cuobjdump -sass` (12.8, its own `nvdisasm`) of all 79 `.cu.o`, normalizing the path-derived `_GLOBAL__N__<hash>`, `_cu_<hash>` and `__nv_static_` name parts: **79 identical, 0 different, 0 unmatched** (25,585,253 SASS lines at the head). Sensitivity: `OsdRenderer.cu.o` (4 functions, 43,345 lines) matches its counterpart and does not match `OpFlip.cu.o`. The linked `libcvcuda.so.0.19.0`: normalized SASS identical (29,168,024 lines, 19,383 functions), and `cuobjdump --list-elf` gives the same per-arch ELF counts on both (87 sm_80 plus upstream's own sm_50..sm_120 TUs, 18-20 each).
- Host objects: `.text*`, `.rodata*` and `.nv_fatbin` of all 610 `.o` files (Python sub-build included), with the tree path (`/cv/head/` vs `/cv/base/`, same length) and the path-derived `_GLOBAL__N__`, `_INTERNAL_<8 hex>_` and `_cu_<hash>` name parts normalized: 540 identical; 58 `cvcuda_priv` `.cu.o` differ only in raw `.nv_fatbin` bytes (path-derived module hash; the SASS above is what compares); 12 differ in host code:
  - 10 are `__LINE__` immediates only (same instruction count, every changed instruction differs only in an immediate, one constant delta per file matching the lines the port adds above): `OpFindHomography.cu.o` (2, delta 20: the five 4-line `#if defined(__HIP_PLATFORM_AMD__) || defined(USE_HIP)` mask blocks above the `NVCV_CHECK_THROW` at base lines 1397-1398), `TestOpFindHomography.cpp.o` (101, delta 2), `TestOpMedianBlur.cpp.o` (240, delta 4), `TestOpPosterize.cpp.o` (99, deltas 4 and 8), `TestOpSolarize.cpp.o` (80, delta 5), `TestOpMerge.cpp.o`/`TestOpSplit.cpp.o` (2 each, delta 8, `ChannelCopyTestUtils.hpp` `CheckCudaArrayRejected` image-support skip under `USE_HIP`), `DeviceFullTensorWrap.cu.o` (32, delta 2) and `DeviceTensorWrap.cu.o` (128, delta 2; host stubs only, device SASS identical), `TestCheckError.cpp.o` (1: `0x78 -> 0x7b`, the `EXPECT_STREQ` line 120 -> 123, as recorded by the development line at `f5b1b521`). Every source change behind them is inside a HIP-only preprocessor branch.
  - `TestTypeTraits.cpp.o`: after normalizing immediates and addresses no function differs (line immediates plus `.LC` string-label renumbering). Source: `pix = {1}` -> `pix = cuda::SetAll<DataType>(1)` for 1-element vectors, unguarded, from the development line's `346c50e7` (the same value on CUDA).
  - `TestMathOps.cpp.o`: the min/max variable-template rename (`minValue`/`maxValue`, same values) and the two float4 cases spelled with an explicit 4th `0.f` (the CUDA aggregate zero-filled it), unguarded, from `346c50e7`. Same mangled test names, so the same template values; the `UnaryPlus`/`UnaryMinus` float4 bodies differ only in how gcc materializes the constant (base: 8-byte load plus `movq $0x3f9d70a4`; head: one 16-byte `movaps`), and the head's `.rodata.cst16` holds `(-1.23, 0.12, 1.23, 0)` and `(1.23, -0.12, -1.23, 0)` as the base's does. Both files are byte-identical to the development line's `moat-port` tip (`f5b1b521`), which the 2026-12-05 entry compiled with nvcc against `310dd19d` and upstream PR #293 already carries. Documented intent, not a regression.
- Outputs: the same 14 binaries in `bin/`; `libcvcuda.so.0.19.0` exports the same 217 dynamic symbols and `libnvcv_types.so.0.19.0` the same 213; `libnvcv_types.so.0.19.0` is byte-identical. The generated `cvcuda-config.cmake`, `cvcuda-config-version.cmake` and `nvcv_types-config-version.cmake` are byte-identical (still `find_dependency(CUDAToolkit)`). The build-tree `_cvcuda.cpython-311-x86_64-linux-gnu.so` is identical once the embedded tree path and the 20-byte build ID are normalized.
- Wheel: same name on both. `METADATA` (`Name: cvcuda-cu12`, `Version: 0.19.0`, the two NVIDIA CUDA classifiers) and `WHEEL` byte-identical, so the release line's rewritten `setup.py.in`/`pyproject.toml.in` and `BuildPython.cmake` produce upstream's CUDA metadata exactly. Same 26 members with the same sizes; the only name difference is auditwheel's content hash in `cvcuda_cu12.libs/libcvcuda-<hash>.so.0.19.0` (`53331547` head, `eaf95629` base; 90,415,545 bytes each), which follows the path-derived fatbin bytes. Every other member is byte-identical except `cvcuda/_cvcuda...so`, whose NEEDED entry names that hashed file and whose build ID and embedded build path differ. Wheel sizes 51,059,535 (head) and 51,055,683 (base) bytes.

No port regression, so no fix is proposed. Scratch: `<job>/cv/scripts/{build.sh,cmp.py,immcheck.py,fncount.py,strdiff.py,disdiff.sh}`, logs `<job>/cv/{head,base}.{configure,build}.log` (job directory, not committed).

## Porting 2026-12-08 (porter, linux-gfx942): review fixes R1, R2

`set-state CV-CUDA-0.19 linux-gfx942 porting` took the lock (the previous holder had released it at `ported`). Fresh job directory: fork re-cloned (`GIT_LFS_SKIP_SMUDGE=1`), git-lfs `pre-push` moved to `pre-push.lfs`, `protect-fork` installed.

R1 (fork): `23363732` `[ROCm] Drop the system-wide ROCm claim from the wheel docs`, a new commit on `release/0.19.0.amd0` on top of `b0ee10e7`. `python/README.rocm.md.in`: the "A system-wide ROCm ... works too." sentence removed, and the Requirements bullet `ROCm ${_rocm}` became `The ROCm ${_rocm} Python packages` (a bare "ROCm 10.2" requirement read the same way). `docs/sphinx/installation.rst:411`: ", or from a system-wide ROCm installation" removed. No `--no-deps` route documented, by jeff's ruling (TheRock's ROCm Python packages are the only configuration the docs describe). The install lines are unchanged and keep naming `device-gfx942` (ROCm/TheRock#10557). The runtime fallback in the generated `__init__.py` stays as code. Docs-only delta: no compiled source, CMake or Python template logic changed (the README template is text substituted into the wheel's METADATA), so no C++ rerun. The build-from-source prerequisites (`/opt/rocm`, "7.x recommended") are the development line's approved text and outside R1; untouched.

R2 (notes): lesson trap (1) in `## Lesson for cuda-to-rocm: ROCm Python packages (TheRock) and runtime compilation` reworded as the review asked (the generic `device` extra resolves at sdist build time through `ROCM_SDK_TARGET_FAMILY` or `offload-arch`, so in a fresh venv it falls back to the packaged default, gfx1010 in 10.2.0), citing ROCm/TheRock#10557.

Environment (job-local): `rocm[libraries,devel,device-gfx942]==10.2.0` into the job venv from `https://stable.repo.amd.com/rocm/whl-next/` over the image's 10.1 (pip warns that the leftover 10.1 device packages conflict; unused), `rocm-sdk init`; `nanobind==3.0.1 numpy==2.4.6 patchelf auditwheel build wheel` into the job venv; googletest v1.14.0 into `<job>/deps/prefix` (configure needs GTest with `BUILD_TESTS` at its default ON). MOAT's own tools need the job `PYTHONPATH` (jsonschema) while the build needs it unset, so `MOAT_PYTHON` pointed at a wrapper that sets it for MOAT's tools only.

Wheel, gfx942 only, Python 3.11 only (iteration build; the release asset is the all-targets 3.10-3.13 build, and this delta does not change how it is built):
```
CVCUDA_BUILD_JOBS=192 utils/timeit.sh CV-CUDA-0.19 compile -- <src>/build.sh release <job>/build-whl942 -DUSE_HIP=1 \
  -DCMAKE_HIP_ARCHITECTURES=gfx942 -DCMAKE_PREFIX_PATH="$ROCM_PATH;<job>/deps/prefix" -DPYTHON_VERSIONS=3.11
# rc=0 -> cvcuda_rocm10_2-0.19.0+rocm10.2.amd0-cp311-cp311-manylinux_2_38_x86_64.whl
#   sha256 ace90bbec2e06c93ede226e181bd6be83f6b081403953d9b919f439b4594eca5 (job-local, not published)
unzip -p <wheel> '*.dist-info/METADATA' | grep -ciE 'system-wide|search path'     # 0
```
METADATA: `Name: cvcuda-rocm10.2`, `Version: 0.19.0+rocm10.2.amd0`, `Requires-Dist: rocm[libraries]<10.3,>=10.2`; the rendered README has the two install lines (`rocm[libraries,device-gfx942]==10.2.*` from the TheRock index, then the wheel), no system-wide sentence, and Requirements `- The ROCm 10.2 Python packages`.

Clean venv, installed as the docs say: `uv venv` at `$FLEET_VENV/pyenvs/test-3.11` (Python 3.11.17), then the docs' first line (`rocm[libraries,device-gfx942]==10.2.*`, `--index-url https://stable.repo.amd.com/rocm/whl-next/`) -> `rocm`, `rocm-sdk-core`, `rocm-sdk-libraries`, `rocm-sdk-device-gfx942` 10.2.0, then the wheel by path (installed, `rocm[libraries]` satisfied). Import check with `LD_LIBRARY_PATH` unset: dist `0.19.0+rocm10.2.amd0`, `cvcuda.__version__` `0.19.0`. Test-only additions to that venv: `rocm[devel]==10.2.*` plus `rocm-sdk init`, CuPy v14.2.0 built from source against that venv's `rocm-sdk path --root` (`CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx942`, `--no-build-isolation`, rc=0), `numpy==2.4.6 Cython==3.2.9 fastrlock 'scipy>=1.15,<1.17'`, upstream's `tests/requirements.tests.common.txt` (pytest 9.1.1, pillow 12.3.0, typing-extensions), and `cuda-python==12.9.4` from upstream's `requirements.tests.cu12.txt` (`test_cache.py` imports `cuda.bindings.runtime` unconditionally; with no NVIDIA driver the device count call fails and those cases skip).

Python suite against the installed wheel, `ulimit -c 0`, `HIP_VISIBLE_DEVICES=4`, CuPy imported first (J2), test venv activated:
```
env -u PYTHONPATH -u LD_LIBRARY_PATH PATH=$T/bin:$PATH VIRTUAL_ENV=$T CVCUDA_VERSION=0.19.0 NVCV_LEAK_DETECTION=abort \
  utils/timeit.sh CV-CUDA-0.19 test -- $T/bin/python -X faulthandler -c "import os, sys, cupy, pytest; os.chdir(sys.argv[1]); sys.exit(pytest.main(sys.argv[2:]))" \
  <src> -q -rfE -p no:cacheprovider tests/cvcuda/python --ignore=tests/cvcuda/python/test_nvtx_markers.py
# 13365 passed, 450 skipped, 0 failed, 217 s, rc=0
```
Matches the expected count and the earlier record at `b0ee10e7` exactly.

Test-harness trap (not the wheel): the first run without activating the venv gave 1118 failed / 12247 passed, all `HIPRTC_ERROR_COMPILATION` with `hip_version.h` macro redefinitions from the image's `/opt/python-3.11-venv/.../_rocm_sdk_devel` (ROCm 10.1). CuPy picks its ROCm root from `ROCM_HOME`, else from `hipcc` on PATH (`cupy/_environment.py:get_rocm_path`), and the image's 10.1 `hipcc` came first, so its JIT compiles pulled in 10.1 headers next to the 10.2 runtime. Putting the venv's `bin` first (what activation does) fixed it. Fleet hosts whose image Python carries a ROCm SDK need the test venv activated or `ROCM_HOME` set.

Gates: `python3 utils/jargon.py --port CV-CUDA-0.19` -> `jargon: clean`; `python3 utils/check.py commits` -> `commits: ok`; `utils/prose.py` on the commit body -> clean (the first local draft flagged a bare `rocm[libraries]`; that commit and one with a Test Plan correction were redone locally with the same tree, before any push). Title 52 chars, `[ROCm]`, AI disclosure, fenced Test Plan, no trailer. Integrity: `git -C projects/CV-CUDA-0.19/src status --porcelain --untracked-files=no` empty. Pushed `b0ee10e7..23363732` to `release/0.19.0.amd0` (plain push, protect-fork hook ran).

CUDA: the delta touches only `python/README.rocm.md.in` (read only under `USE_HIP`) and `installation.rst`, so the nvcc result above at `b0ee10e7` still describes the CUDA path; not rerun.

## Review 2026-12-08 (reviewer, linux-gfx942) at `23363732`

Delta re-review of `b0ee10e7..23363732` (`release/0.19.0.amd0`, one commit, `docs/sphinx/installation.rst` and `python/README.rocm.md.in`, +2/-4). The rest of the line passed the `b0ee10e7` review apart from R1; nothing else changed.

- R1 resolved. The README's "A system-wide ROCm ... works too." sentence and the installation guide's ", or from a system-wide ROCm installation" clause are gone; the README's Requirements bullet now reads "The ROCm ${_rocm} Python packages", consistent with the hard `rocm[libraries]` requirement in the metadata. `git diff mirror-v0.19 23363732` has no remaining added line claiming a system-wide install works or describing a `--no-deps` route; the one remaining "system-wide ROCm" is the generated `__init__.py` preload comment describing the runtime fallback, which the earlier review found accurate. The build-from-source `/opt/rocm` prerequisites are the development line's approved text, outside R1.
- R2 resolved. Lesson trap (1) now says the generic `device` extra is resolved at sdist build time from `ROCM_SDK_TARGET_FAMILY` or `offload-arch`, and falls back to gfx1010 in a fresh venv; matches the `rocm==10.2.0` sdist behavior checked in the earlier review.
- Commit: title 58 chars with `[ROCm]` (README.rocm is ROCm-only text), AI disclosure, fenced Test Plan (imports CuPy before the test run, per J2), no trailer. `jargon.py -C <src> --commits/--diff b0ee10e7..23363732` clean; `prose.py` on the body clean. Docs-only, no compiled or CMake logic touched, so the `b0ee10e7` nvcc result still covers the CUDA path.

J2 and J3 stay open questions for jeff (above), not findings.

Verdict: **review-passed** at `23363732`.

## Validation 2026-12-08 (linux-gfx1100, port-ready, head `23363732` on release/0.19.0.amd0)

RESULT: **completed** at `233637329687a368048bff535f5f3ea491684f04`. Fresh fork clone, the documented `build.sh` ROCm command for gfx1100 (which also builds the release wheel), every binary upstream's `run_tests.sh` runs plus the Python suite through the real runner, then the gfx1100 release wheel installed in a clean venv as the installation guide says and the Python suite run against it from outside the tree. Every result matches the development line's gfx1100 record at `f5b1b521` and this line's gfx942 records; no new finding. J2 does not reproduce with the CuPy 14.2 release wheel (below).

Host: AMD Radeon Pro W7800 48GB (gfx1100, wave32), `HIP_VISIBLE_DEVICES=2` (dispatcher pin), every GPU run under `ulimit -c 0`, one GPU process at a time. Shared host under load (load average 30-45 from other jobs), so `CVCUDA_BUILD_JOBS=$MAX_JOBS` (8). ROCm: TheRock pip SDK 10.2.0 in the job venv over the image's 10.1 (`rocm[libraries,devel]==10.2.0` plus `rocm-sdk-device-gfx1100==10.2.0`, index `https://stable.repo.amd.com/rocm/whl-next/`, `rocm-sdk init`), HIP 7.17.26434, AMD clang 24.0.0, `ROCM_PATH=$(rocm-sdk path --root)`. Fork: `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/0.19.0.amd0 https://github.com/AMD-Ecosystem/CV-CUDA.git projects/CV-CUDA-0.19/src` at `23363732`, git-lfs `pre-push` moved to `pre-push.lfs`, `protect-fork` installed, local `mirror-v0.19`. googletest v1.14.0 into `<job>/deps/prefix`; `numpy==2.4.6 nanobind==3.0.1 patchelf auditwheel build wheel` in the job venv.

### Build (documented command, from an empty directory)
```
CVCUDA_BUILD_JOBS=8 utils/timeit.sh CV-CUDA-0.19 compile -- <src>/build.sh release <job>/build-rel -DUSE_HIP=1 \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_PREFIX_PATH="$ROCM_PATH;<job>/deps/prefix" -DPYTHON_VERSIONS=3.11
# rc=0, 407/407, 379 s (host ccache warm), 0 errors; only the known -Wunused-value nodiscard warnings
#   (PerDeviceResource.hpp, OpTvResize.cu:1285)
# -> build-rel/python3/repaired_wheels/cvcuda_rocm10_2-0.19.0+rocm10.2.amd0-cp311-cp311-manylinux_2_38_x86_64.whl
#    18,008,839 bytes, sha256 14701f3c8a5465897db77066712ff3bd5037b5d3632209b3e4cacae4e2b7aa44 (job-local, not published)
```
`OpFlip.cu.o`'s `.hip_fatbin` is a compressed (`CCOB`) bundle listing `hip-amdgcn-amd-amdhsa--gfx1100` plus the host entry. Wheel METADATA: `Name: cvcuda-rocm10.2`, `Version: 0.19.0+rocm10.2.amd0`, `Requires-Dist: rocm[libraries]<10.3,>=10.2`, README target list `gfx1100`; contents are CV-CUDA's own `libcvcuda`/`libnvcv_types` (hashed, in `cvcuda_rocm10_2.libs`), `_cvcuda.cpython-311`, `__init__.py`, `tv/`, stubs, `LICENSE.md`; no ROCm library.

### C++ (every `run_tests.sh` binary, each `NVCV_LEAK_DETECTION=abort utils/timeit.sh CV-CUDA-0.19 test -- <job>/build-rel/bin/<t>`, `LD_LIBRARY_PATH=$ROCM_PATH/lib`)
```
cvcuda_test_cuda_architecture_policy   # 14 tests OK
cvcuda_test_package_config             # 2 tests OK
nvcv_test_types_system                 # 2248 run: 2247 passed, 1 skipped (TensorLayoutMakeExecTests.from_range/8c2fe60e), 0 failed
## Validation 2026-12-08 (linux-gfx90a, port-ready, head `23363732` on release/0.19.0.amd0)

RESULT: **completed** at `233637329687a368048bff535f5f3ea491684f04`. Every `run_tests.sh` binary and the Python suite (build tree, real runner) pass apart from the known copy-race families (CVCUDA/CV-CUDA#309), the GammaContrast case and the documented cudatools residuals. The installed release wheel passes the full Python suite from outside the tree in plain import order with the cupy-14.2 release wheel. Same shape as the development line's gfx90a record at `f5b1b521` and this line's gfx942 records.

Host: MI250X (gfx90a, wave64), `HIP_VISIBLE_DEVICES=3` (dispatcher pin; `amd-smi process` idle on every GPU at start), every GPU run under `ulimit -c 0`, one GPU process at a time. ROCm: TheRock pip SDK 10.2.0 in the job venv over the image's 10.1 (`$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel,device-gfx90a]==10.2.0"`, `rocm-sdk init`; leftover 10.1 device packages of other targets warn, unused), `ROCM_PATH=$(rocm-sdk path --root)`, `$ROCM_PATH/bin` on PATH. Fresh fork clone: `GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/AMD-Ecosystem/CV-CUDA.git projects/CV-CUDA-0.19/src`, detached at `23363732`. googletest v1.14.0 into `<job>/deps/prefix`; `nanobind==3.0.1 numpy==2.4.6 patchelf auditwheel build wheel` in the job venv; Python 3.12 for the second wheel ABI from a `uv venv -p /usr/bin/python3.12` under `$FLEET_VENV/pyenvs/build-3.12` (nanobind 3.0.1, numpy), exposed as a `python3.12` wrapper script in `<job>/pybin`. All Python and CMake commands with `PYTHONPATH` unset (fleet trap above).

### Build (documented ROCm command, one tree for tests and the wheel)
```
CVCUDA_BUILD_JOBS=128 utils/timeit.sh CV-CUDA-0.19 compile -- <src>/build.sh release <job>/build-rel -DUSE_HIP=1 \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a -DCMAKE_PREFIX_PATH="$ROCM_PATH;<job>/deps/prefix" -DPYTHON_VERSIONS="3.11;3.12"
# rc=0, 415/415; gcc-14 (build.sh default), HIP compiler Clang 24.0.0 from the SDK, "ROCm wheel: ROCm 10.2"
# -> build-rel/python3/repaired_wheels/cvcuda_rocm10_2-0.19.0+rocm10.2.amd0-cp311.cp312-cp311.cp312-manylinux_2_38_x86_64.whl
#    17,753,087 bytes, sha256 cda9291e85e65e18f4e9545a78bbce835b308a044ddf04fd6edd043921e97452 (job-local, gfx90a only, not a release asset)
```
`BUILD_TESTS` at its default ON builds every C++ test and the Python test runner in the same tree.

### C++ (every `run_tests.sh` binary, each `utils/timeit.sh CV-CUDA-0.19 test -- env NVCV_LEAK_DETECTION=abort <job>/build-rel/bin/<t>`)
```
cvcuda_test_cuda_architecture_policy   # Ran 14 tests, OK
cvcuda_test_package_config             # Ran 2 tests, OK ($ROCM_PATH/bin on PATH)
nvcv_test_types_system                 # 2248 run: 2247 passed, 1 skipped (TensorLayoutMakeExecTests.from_range/8c2fe60e, the test's own), 0 failed
nvcv_test_types_system_version_commit  # 1/1 passed
nvcv_test_types_unit                   # 700/700 passed
nvcv_test_cudatools_system             # 1188 run: 1180 passed, 8 failed (documented residuals)
cvcuda_test_system_smoke               # 14/14 passed
cvcuda_test_system                     # 7967 run: 7930 passed, 18 skipped, 19 failed, 519 s
cvcuda_test_system_hqresize_env        # 195 run: 193 passed, 2 skipped (three sub-runs, same counts) + 1/1, rc=0
cvcuda_test_unit                       # 80 run: 79 passed, 1 skipped (StreamIdTest.HandleReuse), 0 failed
```
- cudatools: `InterpolationVarShapeWrapTest/{0,5,6,7,11,12,17}.correct_shift` (fixture copy race, CVCUDA/CV-CUDA#309) and `TypeTraitsMakeTypeVectorTest/3`: exactly the development line's gfx1100 set at `f5b1b521`.
- cvcuda_test_system: the same 18 skips as the development line's gfx1100 record (no image-support skips: gfx1100 has image support). All 19 failures are copy-race members or the GammaContrast case, each name in an earlier record of its family: `OpColorTwistPlanarVarShape/{0,3}`, `OpPadAndStack.integer_planar_interleaved_parity`, `_/OpGammaContrast.varshape_correct_output/d1d45083`, `_/OpPadAndStackF16.correct_output/{13201701,2a17f1d7,30d50c81,74f61ec4,7e210ef2,93e396c0,b6ce2c6a,c7767b43}`, `_/OpPadAndStackPlanar.varshape_matches_interleaved/{21ebbdc9,524fa942,733015be,7ad6e0fc,86eb4c90,b42abf91,bed91630}` (`b6ce2c6a`, `524fa942` are in this line's gfx942 `b0ee10e7` record). OSD/BndBox/BoxBlur group (`--gtest_filter='*OSD*:*Osd*:*BndBox*:*BoxBlur*'`): 134/134 passed. No crash, hang or leak abort.

### Python, build tree (real runner)
```
FORCE_PYTHON_TESTS=1 utils/timeit.sh CV-CUDA-0.19 test -- bash <job>/build-rel/bin/run_tests.sh cvcuda,python   # PYTHONPATH unset, job venv first on PATH
    # cvcuda_test_python: 13365 passed, 450 skipped, 0 failed, 205 s, rc=0 (runner skips test_nvtx_markers.py: no probe under HIP)
```
CuPy in the job venv: the cupy-14.2 release wheel `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp311-cp311-manylinux_2_28_x86_64.whl` from the fleet's shared manylinux staging directory (not a source build), plus `tests/requirements.tests.common.txt` and `cuda-python==12.9.4`. One warning: the image's old SciPy in the job venv complains about numpy 2.4.6 (test environment, no effect).

### Installed release wheel (clean venv, plain order)
Clean venv `uv venv --python 3.11 $FLEET_VENV/pyenvs/wheel-3.11` (CPython 3.11.5), then the installation guide's two lines for this GPU, in order:
```
pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,device-gfx1100]==10.2.*"   # rocm, rocm-sdk-core, rocm-sdk-libraries, rocm-sdk-device-gfx1100 10.2.0
pip install <job>/build-rel/python3/repaired_wheels/cvcuda_rocm10_2-0.19.0+rocm10.2.amd0-cp311-cp311-manylinux_2_38_x86_64.whl
```
Test-only additions: the cupy-14.2 release wheel (cp311, above), `tests/requirements.tests.common.txt` (pytest 9.1.1, pillow 12.3.0), `cuda-python==12.9.4`. No `rocm[devel]` in this venv, no `LD_LIBRARY_PATH`, `ROCM_PATH` or `ROCM_HOME`, venv `bin` first on PATH (`env -i`). Suite from cwd `/tmp/j2run` (outside the tree; `cvcuda.__file__` resolves to the venv's site-packages), plain `python -m pytest`, no CuPy-first import, empty `CUPY_CACHE_DIR` so every JIT kernel is really compiled:
```
utils/timeit.sh CV-CUDA-0.19 test -- python -X faulthandler -m pytest -q -r fE -p no:cacheprovider <src>/tests/cvcuda/python --ignore=<src>/tests/cvcuda/python/test_nvtx_markers.py
    # CVCUDA_VERSION=0.19.0 NVCV_LEAK_DETECTION=abort
    # 13365 passed, 450 skipped, 0 failed, 223 s, rc=0; 66 kernels compiled into the empty cache
grep -c HIPRTC_ERROR <log>   # 0
```
Matches the build-tree run, the development line's gfx1100 Python result at `f5b1b521` (13365/450/0) and this line's gfx942 installed-wheel result exactly.

### J2 evidence on gfx1100 (cupy-14.2 release wheel)
**J2 does not reproduce with the CuPy 14.2 release wheel: the plain-order suite above has no `HIPRTC_ERROR_COMPILATION`, and importing cvcuda first and then compiling CuPy kernels works.** Probe `agent_space/j2_probe.py <order>` (cwd `/tmp/j2run`, same clean venv and environment): imports in the given order, prints the mapped HIP libraries, compiles and runs a CuPy `ElementwiseKernel` and a `RawKernel` that includes `<initializer_list>` (the header that failed in J2), then a `cvcuda.flip` on CuPy data.
```
j2_probe.py cvcuda-first   # empty CUPY_CACHE_DIR (11 cache files written, so both kernels compiled): ElementwiseKernel ok, RawKernel ok, flip ok -> PASS
j2_probe.py cupy-only      # PASS
j2_probe.py cupy-first     # PASS
```
In all three orders the process maps exactly one `libamdhip64.so.7`, `libhiprtc.so.7` and `libamd_comgr.so.3`, all from the venv's `_rocm_sdk_core/lib`: the release-wheel CuPy loads the runtime from the same package the cvcuda preload uses, so the core/devel path split behind J2 does not arise. J2 stays a source-built-CuPy issue (CuPy linked through `_rocm_sdk_devel`); it is consistent with the cupy-14.2 release line's hiprtc header fix (its `2a1edfad9`). For jeff's J2 ruling: with the release CuPy wheel, option (a)'s README note about import order is not needed for users of that wheel.

### Other gates
- CUDA no-regression: not rerun. The nvcc result at `b0ee10e7` (PASS) covers this head: `b0ee10e7..23363732` touches only `python/README.rocm.md.in` (read only under `USE_HIP`) and `installation.rst`. No CUDA toolkit on this host either.
- Jargon: `python3 utils/jargon.py --port CV-CUDA-0.19` -> `jargon: clean`.
- Docs: `docs/sphinx/installation.rst` "Building for AMD GPUs (ROCm)" with the wheel build and install lines; the build above used it as written (plus the googletest prefix).
- Integrity: `git -C projects/CV-CUDA-0.19/src status --porcelain --untracked-files=no` empty at `23363732`.
cvcuda_test_system                     # 7967 run: 7932 passed, 18 skipped, 17 failed, 612 s
cvcuda_test_system_hqresize_env        # 195 run: 193 passed, 2 skipped (three sub-runs), + 1/1
cvcuda_test_unit                       # 80 run: 79 passed, 1 skipped (StreamIdTest.HandleReuse), 0 failed
```
- The last four binaries need `LD_LIBRARY_PATH=$ROCM_PATH/lib` with the pip SDK (first attempt without it: exit 127, `librocprofiler-sdk-roctx.so.1: cannot open shared object file`; their RUNPATH carries only the SDK's clang runtime dirs, while the nvcv binaries carry `_rocm_sdk_devel/lib`). The development line's records set it for every binary; the recorded runs above are with it. Environment, not the port.
- cudatools: `InterpolationVarShapeWrapTest/{0,5,6,7,11,12,17}.correct_shift` (copy-race fixture, CVCUDA/CV-CUDA#309) and `TypeTraitsMakeTypeVectorTest/3`, the development line's families.
- cvcuda_test_system: the 17 failures are all copy-race members or the GammaContrast case, and every name appears in the development line's gfx90a list at `f5b1b521`: `OpColorTwistPlanarVarShape/{0,1,3}`, `OpPadAndStack.integer_planar_interleaved_parity`, `_/OpGammaContrast.varshape_correct_output/d1d45083`, `_/OpPadAndStackF16.correct_output/{30d50c81,74f61ec4,7e210ef2,93e396c0,b6ce2c6a}`, `_/OpPadAndStackPlanar.varshape_matches_interleaved/{21ebbdc9,733015be,7ad6e0fc,86eb4c90,8ba5f8fc,b42abf91,bed91630}`. 18 skips = the development line's 18 on gfx90a (gfx90a has image support, so no `cuda_array_rejected_by_image_container` skips as on gfx942). OSD/BndBox/BoxBlur tests (case-insensitive name match): 135 run, 135 OK. No crash, hang or NaN.

### Python, build tree (real runner)
```
utils/timeit.sh CV-CUDA-0.19 test -- env -u PYTHONPATH -u LD_LIBRARY_PATH bash <job>/build-rel/bin/run_tests.sh cvcuda,python
    # cvcuda_test_python, python3.11: 13365 passed, 450 skipped, 0 failed, 248 s; HIPRTC_ERROR_COMPILATION: 0
```
CuPy in the job venv: the cupy-14.2 release wheel `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp311-cp311-manylinux_2_28_x86_64.whl` (staged fleet copy), plus `pytest==9.1.1 pillow==12.3.0 typing-extensions cuda-python==12.9.4 'scipy>=1.15,<1.17'`. The runner also probes `python3.12`, which (the build-only venv) has no CuPy, so it ran 3.11 only; 3.12 is covered by the installed-wheel run below. NVTX marker test skipped by the runner (no probe under HIP). Skips: torch/torchvision absent, free-threaded ABI, two-GPU cases.

### Installed release wheel, clean venv, from outside the tree
Venv exactly as the installation guide says: `uv venv --seed -p /usr/bin/python3.12 $FLEET_VENV/pyenvs/test-3.12`, then
```
python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,device-gfx90a]==10.2.*"   # rocm, rocm-sdk-core, rocm-sdk-libraries, rocm-sdk-device-gfx90a 10.2.0
python -m pip install <job>/build-rel/python3/repaired_wheels/cvcuda_rocm10_2-*.whl                                       # cvcuda-rocm10.2 0.19.0+rocm10.2.amd0
```
Test-only additions: the cupy-14.2 release wheel `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp312-cp312-manylinux_2_28_x86_64.whl` (with `rocm[libraries,device-gfx90a]==10.2.*`, already satisfied), `tests/requirements.tests.common.txt` (pytest 9.1.1, pillow 12.3.0), `cuda-python==12.9.4`. No `rocm[devel]`, no source-built CuPy. Environment for every run: `env -i HOME PATH=$T/bin:/usr/local/bin:/usr/bin:/bin VIRTUAL_ENV=$T HIP_VISIBLE_DEVICES=3` (a clean activated shell: no `LD_LIBRARY_PATH`, no `PYTHONPATH`, none of the image's ROCm 10.1 on PATH). `cvcuda.__file__` and `cupy.__file__` resolve to the venv's site-packages.

Smoke: dist `0.19.0+rocm10.2.amd0`, `cvcuda.__version__` `0.19.0`, `cvcuda.flip` of a CuPy array equals the NumPy-style flip, `__dlpack_device__()` = `(10, 0)`, `osd`/`bndbox`/`boxblur` present.

Full suite, tests copied out of the tree to `<job>/wheeltest/python`, plain order (no CuPy-first import):
```
utils/timeit.sh CV-CUDA-0.19 test -- env -i ... CVCUDA_VERSION=0.19.0 NVCV_LEAK_DETECTION=abort \
  bash -c "cd <job>/wheeltest && python -X faulthandler -m pytest -q -rfE -p no:cacheprovider python --ignore=python/test_nvtx_markers.py"
    # 13357 passed, 458 skipped, 0 failed, 241 s, rc=0; HIPRTC_ERROR_COMPILATION: 0 (repeat with -rs: same counts, 202 s)
python -m pytest -q <src>/tests/cvcuda/python/test_samples_common.py     # same venv, cwd /tmp: 8 passed
```
The 8 extra skips are all `test_samples_common.py` ("common.py" / "interoperability/pynvvideocodec_interop.py is not available in this test installation"): it loads the source tree's `samples/*.py` with a mocked `cvcuda`, so an out-of-tree copy of the tests has none. Run in place against the same venv they pass, so 13357 + 8 = 13365 passed and 450 skipped, the build tree's result exactly. Remaining skips: torch 261, free-threaded ABI 123, torchvision 45, two-GPU cases 21.

### J2 evidence (cvcuda before CuPy, cupy-14.2 release wheel)
Probe `agent_space/j2_probe.py`: each case in a fresh interpreter with an empty `CUPY_CACHE_DIR` and a kernel body unique to the run, so the `ElementwiseKernel` really compiles through hiprtc; it checks the result and lists the `libamdhip64`/`libhiprtc` mappings in `/proc/self/maps`.
```
# installed-wheel venv (test-3.12: rocm-sdk-core/libraries/device-gfx90a only)
cupy-only          PASS  HIPRTC_ERROR_COMPILATION=False
cvcuda-first       PASS  HIPRTC_ERROR_COMPILATION=False
cupy-then-cvcuda   PASS  HIPRTC_ERROR_COMPILATION=False
#   every case maps one runtime: _rocm_sdk_core/lib/libamdhip64.so.7 and _rocm_sdk_core/lib/libhiprtc.so.7
# job venv (python3.11, rocm-sdk-devel 10.2.0 also installed, build-tree cvcuda on PYTHONPATH): same three PASS, same core-path mappings
```
Result: **with the cupy-14.2 release wheel, importing cvcuda first does not break CuPy's runtime compilation on gfx90a.** No `HIPRTC_ERROR_COMPILATION` in the probe, in the installed-wheel suite (plain order), or in the build-tree suite. The release CuPy loads the HIP runtime and hiprtc from `_rocm_sdk_core`, the same path the cvcuda preload uses, so there is no core/devel split for hiprtc's header lookup, even with `rocm-sdk-devel` present. J2's failure (1073 `HIPRTC_ERROR_COMPILATION` in plain order on gfx942) is specific to a source-built CuPy that links the runtime through `_rocm_sdk_devel`. This bears on J2's options and on the Test Plan of `76e584c0` (plain-order `pytest` works with the release CuPy); still jeff's call, not decided here.

### Other gates
- CUDA no-regression: not rerun. The nvcc pass at `b0ee10e7` still covers the CUDA path; `b0ee10e7..23363732` is docs-only (`python/README.rocm.md.in`, `installation.rst`).
- Jargon: `python3 utils/jargon.py --port CV-CUDA-0.19` -> `jargon: clean`.
- Docs: `docs/sphinx/installation.rst` "Building for AMD GPUs (ROCm)" documents the build, the wheel build and the wheel install (used verbatim above, `gfx90a` for the target).
- Integrity: `git -C projects/CV-CUDA-0.19/src status --porcelain --untracked-files=no` empty at `23363732`.

State: linux-gfx90a -> `completed` at `23363732`.

## J2 ruling (jeff, 2026-12-08)
jeff ruled J2 option (a) after the gfx90a and gfx1100 evidence with the cupy-14.2 release wheel (plain order, 0 `HIPRTC_ERROR_COMPILATION`; one runtime from `_rocm_sdk_core`): change nothing in CV-CUDA. Keep the `rocm_sdk` preload, add no import-order note, file no TheRock issue. The release notes name the CuPy wheel the Python suite was validated with (`cupy-rocm-10-2` 14.2.0+rocm10.2.amd0); that sentence is drafted with the release review PR. A source-built CuPy linked through `_rocm_sdk_devel` is CuPy's to fix (the cupy release line's hiprtc header fix `2a1edfad9`, queued for the cupy development line's fix round).

## J3 ruling (jeff, 2026-12-08)
jeff ruled J3 (2026-12-08): benchmarks (`BUILD_BENCH`), samples (`BUILD_SAMPLES`) and the NVTX probe stay out of the release. Python 3.14 joins the release build (the 2026-12-04 matrix ruling, 3.10-3.14; this line had used the earlier 3.10-3.13). Free-threaded 3.14t is added to both the CV-CUDA 0.19 and the cupy 14.2 release builds, as upstream ships it, and validated with the free-threading tests (they need the cupy cp314t wheel). If a 3.14t build or test fails, do not drop it: build upstream with 3.14t for CUDA and run the same tests on real NVIDIA hardware first. If it fails there too, the release notes say so; if it passes there, find and fix our problem. The surface entry `library:cvcuda_free_threading_probe` is therefore in scope from this ruling on.

## Porting 2026-12-08 (porter, linux-gfx942): J3 round, Python 3.14 and free-threaded 3.14t

WHY: jeff's J3 ruling (above): the release wheel carries 3.10-3.14 plus the free-threaded 3.14t, as upstream's cvcuda-cu12 0.19.0 wheel does, and 3.14t is validated with the free-threading tests rather than dropped. `set-state CV-CUDA-0.19 linux-gfx942 porting` took the lock (no holder). Fresh job directory: fork re-cloned (`GIT_LFS_SKIP_SMUDGE=1`), `protect-fork` installed, local `mirror-v0.19` for the jargon gate.

Host: MI300X (gfx942), `HIP_VISIBLE_DEVICES=3` (dispatcher pin; `amd-smi process` idle on every GPU at start), every GPU run under `ulimit -c 0`, one GPU process at a time. ROCm: `rocm[libraries,devel,device-gfx942]==10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/` into the job venv over the image's 10.1, `rocm-sdk init`, `ROCM_PATH=$(rocm-sdk path --root)`; googletest v1.14.0 into `<job>/deps/prefix`. Interpreters: `uv python install --no-bin 3.10 3.12 3.13 3.14 3.14t` into `<job>/pythons` (job-local; nothing written to `~/.local/bin`), one venv per version under `$FLEET_VENV/pyenvs/build-3.X` with `nanobind==3.0.1 numpy typing_extensions`, exposed as `python3.X` wrapper scripts in `<job>/pybin` ahead of the image's interpreters; 3.11 = the job venv (`nanobind==3.0.1 numpy==2.4.6 patchelf auditwheel build wheel`). Build environment: `PYTHONPATH` unset, `PATH=<job>/pybin:$ROCM_PATH/bin:...`, `LD_LIBRARY_PATH=$ROCM_PATH/lib` (without it the wheel step's nanobind stubgen on 3.10 fails to import the module: `libhipsolver.so.1: cannot open shared object file`; the build venvs carry no `rocm_sdk`, so the module's preload is absent. Environment, not source).

### Step 1, the release Python set

`git grep -nE '3\.1[0-4]t?'` over `docs/`, `python/`, `build.sh`, `cmake/`, `CMakeLists.txt`, `README.md`, `ci/`, `docker/`: the only text naming this line's release set as 3.10-3.13 is the ROCm wheel build command in `docs/sphinx/installation.rst:418`. `python/README.rocm.md.in` says "Python 3.10 or later" (no set), `build_wheels.sh` already lists `310 ... 314 314t` (upstream), and the setup/pyproject templates carry upstream's 3.10-3.14 classifiers and `<3.15` bound. Changed only the installation guide line.

### Step 2, the free-threading probe on rocprofiler-sdk

`tests/cvcuda/free_threading_probe/FreeThreadingProbe.cpp` under `USE_HIP`:
- includes `<rocprofiler-sdk/registration.h>` and `<rocprofiler-sdk/rocprofiler.h>` instead of `<cupti.h>`;
- a small block gives the CUPTI identifiers the observers use (`CUpti_CallbackDomain`, `CUpti_CallbackId`, `CUpti_CallbackData::callbackSite`, `CUPTI_CB_DOMAIN_RUNTIME_API`, `CUPTI_API_ENTER/EXIT`, the nine `CUPTI_RUNTIME_TRACE_CBID_*`) as aliases of the rocprofiler-sdk values (`ROCPROFILER_CALLBACK_TRACING_HIP_RUNTIME_API`, `ROCPROFILER_CALLBACK_PHASE_ENTER/EXIT`, `ROCPROFILER_HIP_RUNTIME_API_ID_hipMemcpy2D`, `_hipMemcpy2D_spt`, `_hipMemcpy2DAsync`, `_hipMemcpy2DAsync_spt`, `_hipStreamSynchronize`, `_hipStreamSynchronize_spt`, `_hipEventRecord`, `_hipEventRecord_spt`, `_hipDeviceSynchronize`), so `ObserveImageCpuCopy`, `ObserveEventRecord`, `ObserveDeviceSynchronize` and `ObserveCudaRuntime` are shared unchanged;
- `AbortCuptiFailure`/`CuptiSubscriber`/`EnableCuptiCallback` are replaced by a HIP version: `rocprofiler_configure` (exported from the probe) returns a tool whose `initialize` creates one context, configures callback tracing for the HIP runtime API domain with the nine operations, and starts it; the callback forwards `{record.phase}` to `ObserveCudaRuntime` only for operations enabled so far (an atomic bitmask), which is what `cuptiEnableCallback` gives the CUDA probe. Failures abort with `rocprofiler_get_status_string`.
- CMake (`tests/cvcuda/free_threading_probe/CMakeLists.txt`) under `USE_HIP`: `find_library(CVCUDA_ROCPROFILER_SDK_LIBRARY NAMES rocprofiler-sdk HINTS ${ROCM_PATH} $ENV{ROCM_PATH} /opt/rocm PATH_SUFFIXES lib lib64)` (same pattern as the roctx lookup at top level; the headers are already on the HIP include path), and links `hip::host` plus that library instead of `CUDA::cudart CUDA::cupti`. `find_package(rocprofiler-sdk)` was not used: its config requires `AMDDeviceLibs` with build-machine hints. The CUDA branches are the original lines (only re-indented inside `else()`).

The probe links `librocprofiler-sdk.so.1` and `libamdhip64.so.7` (RUNPATH the build's ROCm lib dir); `librocprofiler-sdk.so.1` is in `rocm-sdk-core`, so it also loads in a runtime-only environment. Header check: `ninja -t deps` on the probe object lists only the 10.2 SDK's `rocprofiler-sdk/*.h` and `hip/hip_runtime_api.h`.

Direct check of the HIP tool path (before CuPy for 3.14t existed), `agent_space/probe_smoke.py` on 3.14t with the probe in `LD_PRELOAD`: arm the device-synchronize gate, call `hipDeviceSynchronize` from a thread, `cvcudaTestWaitForDeviceSynchronize(5000)` -> 1, release -> `hipDeviceSynchronize` returns 0; same for the `hipEventRecord` entry gate (count 1). So rocprofiler-sdk finds `rocprofiler_configure` in the preloaded probe, the callbacks fire on the calling thread, and blocking in them is safe.

### Free-threaded bindings: CUDA driver names (found by the build)

The 3.14t extension module failed to compile: under `NB_FREE_THREADED`, `python/mod_cvcuda/nvcv/Submission.cpp` uses `CUdeviceptr`, `cuPointerGetAttribute(..., CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, ...)`, `Stream.cpp` uses `CUstreamCaptureStatus`, `cuStreamIsCapturing`, `CU_STREAM_CAPTURE_STATUS_NONE`, and `Image.cpp` uses `cudaHostAllocPortable`. Mapped in the existing compat headers: `cmake/hip/cuda.h` (driver names; `CUdeviceptr` is `uintptr_t` because the bindings `reinterpret_cast` a `const void *` to it) and `cmake/hip/CvCudaHipCompat.h` (`cudaHostAllocPortable` -> `hipHostMallocPortable`). Behavior check, `agent_space/ptrattr.py`: `hipPointerGetAttribute(RANGE_START_ADDR)` returns the allocation base for device (`base+4096` -> base) and pinned host memory; for pageable host memory it fails with 1 and, unlike the CUDA driver call, leaves that as the runtime's last error. The `cuPointerGetAttribute` wrapper therefore clears the error it recorded itself (only when no error was pending before the call).

### Commits (on `release/0.19.0.amd0`, on top of `23363732`)

| sha | title |
|---|---|
| `6327333c` | [ROCm] Trace the HIP runtime in the free-threading probe |
| `48f9ad38` | [ROCm] Map the driver APIs the free-threaded bindings use |
| `56f2e64a` | [ROCm] Build the ROCm wheel for Python 3.10 through 3.14t |

All three `[ROCm]` (every added line is HIP-only or the ROCm wheel command), AI disclosure, fenced Test Plan, no trailer. CUDA path: the probe's CUDA code and CMake lines are unchanged under `#else`/`else()`; `cmake/hip/*` is read only by the HIP build. nvcc compile check: from the primary.

### Step 3, build

Iteration build (gfx942 only, same command with `-DCMAKE_HIP_ARCHITECTURES=gfx942`) found the driver-API break and the stubgen environment issue above. Release build, documented command, from an empty directory, at the committed tree:
```
CVCUDA_BUILD_JOBS=192 utils/timeit.sh CV-CUDA-0.19 compile -- <src>/build.sh release <job>/build-rel -DUSE_HIP=1 \
  -DCMAKE_HIP_ARCHITECTURES="$(rocm-sdk targets)" -DCMAKE_PREFIX_PATH="$ROCM_PATH;<job>/deps/prefix" \
  -DPYTHON_VERSIONS="3.10;3.11;3.12;3.13;3.14;3.14t"
# rc=0, about 60 min (OpRemap.cu alone about 57 min at 25 targets)
```
(A first all-targets attempt was stopped and its directory deleted because the `cuda.h` change landed after it started; the recorded build started after the last source edit.)

Wheel `cvcuda_rocm10_2-0.19.0+rocm10.2.amd0-py3-none-manylinux_2_38_x86_64.whl`, 95101077 bytes, sha256 `130e0388e9589268457d8dee63ff4cfdb462ea75f506754817e9dd1edef73395` (job-local, not published). Six modules: `_cvcuda.cpython-310`, `-311`, `-312`, `-313`, `-314` and `-314t-x86_64-linux-gnu.so`; `cvcuda_rocm10_2.libs/libcvcuda-f4a721fc.so.0.19.0` (121 MB), `libnvcv_types-7268a085.so.0.19.0`. METADATA `Name: cvcuda-rocm10.2`, `Version: 0.19.0+rocm10.2.amd0`, `Requires-Python: >=3.10, <3.15`, `Requires-Dist: rocm[libraries]<10.3,>=10.2`. The tag is now `py3-none` (was `cp310.cp311.cp312.cp313`): `build_wheels.sh` (upstream) uses `py3-none` when every entry of its supported list is present, so this matches upstream's own behavior; `Requires-Python` bounds it. Platform tag still `manylinux_2_38` (host build; J1 ruled the release asset comes from the manylinux_2_28 container).

### Step 4, CuPy for 3.14 and 3.14t

- 3.14t: the primary's `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp314-cp314t-manylinux_2_28_x86_64.whl` appeared in `/var/lib/jenkins/fleet/shared/manylinux/cupy-0847f0d1b/` at 21:36 UTC (sha256 `ac7630aa618b807a0fd7d0bff88bdbd5bcdbf328b920932760eb7bca267119d7`), used in place. JIT smoke with the GIL disabled: `(arange(10)*3).sum()` = 135 with an empty `CUPY_CACHE_DIR`, no ROCm on PATH.
- 3.14 (build-tree runner only): no cp314 wheel of `0847f0d1b` is staged, so the runner's 3.14 venv used `cupy-5555733b0/..._cp314-cp314-...whl`, the previous release head. It predates the bundled thrust headers, so its JIT needs `rocm[devel]==10.2.0` in the same venv (without it: `fatal error: 'thrust/detail/config/namespace.h' file not found`). The 3.14 venv therefore carries `rocm[libraries,devel,device-gfx942]==10.2.0` and the venv's `bin` on PATH (CuPy finds the ROCm root from `hipcc`). One coherent ROCm in that process.

### Step 5, tests (gfx942, `HIP_VISIBLE_DEVICES=3`, `ulimit -c 0`, one GPU process at a time)

Python suite, release tree, real runner. The runner selects every `python3.X` on PATH that imports `pytest, cupy, numpy`, so each version ran with a PATH holding only that version's wrapper (`<job>/testbin-3.14`, `<job>/testbin-3.14t`); a PATH that also held the 3.14t venv's `bin` made the runner pick that venv's `python3.14` (the free-threaded interpreter under the plain name) as "3.14", and that attempt was discarded.
```
# 3.14
env -u PYTHONPATH -u LD_LIBRARY_PATH PATH=<job>/testbin-3.14:$FLEET_VENV/pyenvs/build-3.14/bin:/usr/local/bin:/usr/bin:/bin \
  NVCV_LEAK_DETECTION=abort utils/timeit.sh CV-CUDA-0.19 test -- bash <job>/build-rel/bin/run_tests.sh cvcuda,python
    # 13365 passed, 450 skipped, 0 failed, 207 s (the 3.11/3.12 result exactly; HIPRTC_ERROR_COMPILATION 0)
# 3.14t (runs test_free_threading_acceptance.py with the probe preloaded)
env -u PYTHONPATH -u LD_LIBRARY_PATH PATH=<job>/testbin-3.14t:/usr/local/bin:/usr/bin:/bin NVCV_LEAK_DETECTION=abort \
  utils/timeit.sh CV-CUDA-0.19 test -- bash <job>/build-rel/bin/cvcuda_test_python <src>/tests/cvcuda/python -rs --durations=25 \
  -o faulthandler_timeout=900 --deselect projects/CV-CUDA-0.19/src/tests/cvcuda/python/test_multi_threading.py::test_parallel_resource_submit
    # 13463 passed, 347 skipped, 4 failed, 1 deselected, 535 s
```
3.14t was run through `cvcuda_test_python` (what `run_tests.sh cvcuda,python` executes) because `run_tests.sh` does not forward pytest arguments, and one test had to be deselected on the command line (below; source untouched). The deselect id is relative to the moat checkout because `timeit.sh` runs the command from there.

3.14t accounting against 3.11/3.12 (13365 passed, 450 skipped, 13815 collected): same 13815 collected. Skips 347 = torch 261 + torchvision 45 + two-GPU 24 + 17 upstream free-threaded-only skips ("Free-threaded argument wrappers still retain consumed intermediates" 12, "Ordinary binding child-owner snapshots" 5). Of the 123 free-threading tests that skip on 3.11/3.12 ("requires the free-threaded ABI"), 116 pass, 3 skip (need two GPUs), 4 fail. 13365 + 116 - 17 - 1 = 13463.

Installed release wheel, clean venv per the installation guide, tests from outside the tree:
```
uv venv --seed -p <job>/pythons/cpython-3.14.8+freethreaded-linux-x86_64-gnu/bin/python3.14t $FLEET_VENV/pyenvs/test-3.14t
python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,device-gfx942]==10.2.*"   # rocm, sdk-core, sdk-libraries, sdk-device-gfx942 10.2.0
python -m pip install <job>/build-rel/python3/repaired_wheels/cvcuda_rocm10_2-*.whl                                       # cvcuda-rocm10.2 0.19.0+rocm10.2.amd0
# test-only: the cp314t CuPy wheel above, tests/requirements.tests.common.txt (pytest 9.1.1, pillow 12.3.0), cuda-python==12.9.4, scipy 1.16.3; numpy 2.5.5
# tests copied to <job>/wheeltest/python; every run under env -i HOME PATH=$T/bin:... VIRTUAL_ENV=$T
python -X faulthandler -m pytest -q -rfE -p no:cacheprovider python --ignore=python/test_nvtx_markers.py \
  --deselect python/test_multi_threading.py::test_parallel_resource_submit
    # with LD_LIBRARY_PATH=$T/.../_rocm_sdk_core/lib and CVCUDA_FREE_THREADING_PROBE=<job>/build-rel/lib/libcvcuda_free_threading_probe.so:
    # 13358 passed, 356 skipped, 100 failed (all in test_free_threading_acceptance.py), 1 deselected, 403 s; HIPRTC_ERROR_COMPILATION 0
```
Every file except `test_free_threading_acceptance.py` passed. Skips 356 = the build tree's 347 + 8 `test_samples_common.py` (the out-of-tree copy has no `samples/`, as in the earlier wheel runs) + 1 (`test_python_and_core_nvtx_first_use_are_independent` skips itself when `libcvcuda.so.0` is not loadable under that name). `LD_LIBRARY_PATH` points at the venv's own `_rocm_sdk_core/lib`, the directory the wheel's `rocm_sdk` preload and the CuPy wheel already load from, only so the probe's `libamdhip64.so.7`/`librocprofiler-sdk.so.1` resolve to the same files (the probe's RUNPATH names the build SDK, which would load a second HIP runtime).

The 100 failures: 99 children exit with SIGABRT and empty stderr, 1 with SIGSEGV (`test_import_retains_completion_after_external_producer_stream_is_destroyed`, below). The aborts are the probe's own harness: `ResolveLibrary` in `FreeThreadingProbe.cpp` finds CV-CUDA's entry points with `dlopen("libcvcuda.so.0" / "libnvcv_types.so.0", RTLD_NOLOAD)` and calls `std::abort()` without a message when that fails, and in a wheel auditwheel has renamed both libraries (`cvcuda_rocm10_2.libs/libcvcuda-f4a721fc.so.0.19.0`, `libnvcv_types-7268a085.so.0.19.0`). This is upstream's probe design and applies to their auditwheel-repaired `cvcuda-cu12` wheels the same way (upstream's `test_wheels.sh` only imports the wheel). To still run the probe tests against the installed wheel's code, the file was rerun with a side directory of symlinks giving the two hashed libraries their unhashed names (same inodes, so `RTLD_NOLOAD` finds the loaded copies), `LD_LIBRARY_PATH=<job>/wheeltest/solinks:$T/.../_rocm_sdk_core/lib`:
```
python -X faulthandler -m pytest -q -rfE -p no:cacheprovider python/test_free_threading_acceptance.py
    # 116 passed, 3 skipped, 4 failed, 303 s: the build tree's result exactly
```

C++ (only the probe changed among compiled tests): `NVCV_LEAK_DETECTION=abort LD_LIBRARY_PATH=$ROCM_PATH/lib <job>/build-rel/bin/cvcuda_test_system_smoke` -> 14/14 passed.

Gates: `python3 utils/jargon.py --port CV-CUDA-0.19` -> `jargon: clean`; `python3 utils/check.py commits` -> `commits: ok`; `utils/prose.py` on the three commit bodies -> clean; `git diff --check 23363732..HEAD` clean, no non-ASCII. Integrity: `git -C projects/CV-CUDA-0.19/src status --porcelain --untracked-files=no` empty at `56f2e64a`. Pushed `23363732..56f2e64a` to `release/0.19.0.amd0` (plain push); `advance-head CV-CUDA-0.19 56f2e64a8d498ae4bdfeaf6ba5fac74e983433f9`. `surface.json`: `library:cvcuda_free_threading_probe` moved from scoped_out to covered (`check.py surface` ok).

### Step 6, the 3.14t failures (none marked skipped; for the primary's NVIDIA comparison)

All four are in `tests/cvcuda/python/test_free_threading_acceptance.py`, identical in the build tree and the installed wheel. An early run on the gfx942-only tree (before the release build) showed the same four.

1. `test_python_and_core_nvtx_first_use_are_independent`: `Failed: libcvcuda.so.0 is not loadable despite libnvcv_types.so.0 being available: ... OSError: librocprofiler-sdk-roctx.so.1: cannot open shared object file` (installed wheel with the symlinks: `libhipsolver.so.1: cannot open shared object file`). Reading: environment, the same requirement the C++ binaries have with the pip ROCm (validator notes at `23363732`). The test loads `libcvcuda.so.0` in a fresh child with a bare `ctypes.CDLL`, outside the module's `rocm_sdk` preload, and the build-tree `libcvcuda.so.0` has RUNPATH `$ORIGIN` only: CMake treats the ROCm lib directory as an implicit link directory of the HIP linker and leaves it out (the CXX-linked `libnvcv_types.so.0` gets it). With `LD_LIBRARY_PATH=$ROCM_PATH/lib` it passes (`1 passed in 1.91s`); with a system ROCm in the loader path it would too. Not the probe port. If the primary wants it green without the variable, the port could add the ROCm lib directory to libcvcuda's build RPATH under `USE_HIP`; not done here.
2. `test_import_retains_completion_after_external_producer_stream_is_destroyed`: child SIGSEGV (-11), empty stderr. gdb: `SIGSEGV` in libamdhip64 <- `hipEventRecord` <- `_cvcuda` at the script's `cvcuda.flip(tensor, ...)`, after `cp.cuda.runtime.streamDestroy(handle)`. Reading: upstream binding behavior that HIP does not tolerate. On import, `SubmissionState::seed` (`python/mod_cvcuda/nvcv/Submission.cpp:314`) stores the producer's raw stream handle from `__cuda_array_interface__["stream"]` (no owner, no event), and the first consumer's `prepare` -> `wait` records an event on that handle (`cudaEventRecord(event, previous.stream)`, line 232), after the producer destroyed the stream. HIP frees the stream object at destroy and the record dereferences it. If upstream's CUDA build passes this test on NVIDIA, CUDA accepts a record on a destroyed handle; the fix would be to record the completion event at import (in `seed`, while the stream is alive), which is what the test's name describes. The skill's stream-pool workaround (faults-memory-streams.md) does not apply: CuPy destroys the stream, not code behind the compat header. Not changed here; the primary's NVIDIA run decides.
3. `test_image_cpu_does_not_hold_submission_lock_while_waiting_for_copy[0]` (gil=0): `AssertionError: Image.cpu() held the submission read lock while waiting for its producer, preventing a writer from releasing that producer`.
4. `test_image_cpu_does_not_hold_submission_lock_while_waiting_for_copy[1]` (gil=1): child SIGABRT, `FreeThreadingProbe: GPU callback gate timed out after 20000 ms`.

   3 and 4 have one cause, a HIP runtime behavior: **`hipStreamSynchronize(S)` holds S's lock for the whole host-side wait, so an enqueue to S from another thread (here `hipEventRecord(e, S)`) blocks until S drains.** CUDA does not block the other thread. Evidence: gdb on the test's child script (`agent_space/imgcpu_dbg.py`, built from the test with `agent_space/mkscript.py`) shows the `Image.cpu()` thread in `hipStreamSynchronize` on its private stream (busy-waiting on an HSA signal behind the probe's gated host function on the producer stream), and the writer thread in `hipEventRecord` blocked in `__lll_lock_wait` on a mutex at that private stream's object + 0x330; breakpoints show the writer's two records: the producer stream (returns), then the same event on `Image.cpu()`'s stream (blocks). All CV-CUDA streams are created `hipStreamNonBlocking`, so the null stream is not involved. Standalone reproducer with no CV-CUDA and no probe (`agent_space/sync_repro.py`, ROCm 10.2, gfx942): thread A drains S behind a blocked host function, thread B records an event on S -> `hipStreamSynchronize`: B blocked > 5 s; A waiting with `hipEventSynchronize` on an event recorded on S instead: B returns in 0.001 s. With gil=1 the blocked writer also keeps the main thread from releasing the gate, hence the probe's 20 s abort. Reading: ROCm (clr) behavior, not the probe port or the test. A port-side workaround exists (drain with an event plus `hipEventSynchronize` instead of `hipStreamSynchronize`), but `Image.cpu()` is not the only place the bindings drain a stream another thread may enqueue to, a global remap in the compat header would hide `hipStreamSynchronize` from the probe's own image-copy gate (it watches `hipStreamSynchronize` entry), and the choice belongs with the primary's NVIDIA result. Registered as deferred `hip-stream-synchronize-holds-stream-lock` (rocm-bug-report, clr).

Not a failure but not run to completion in the suite: `test_multi_threading.py::test_parallel_resource_submit` runs `len(os.sched_getaffinity(0))` threads, 384 on this host, each doing 10000 `resource.submitStreamSync(cvcuda.Stream())` on one shared tensor. Under 3.14t it had not finished after 41 min in the runner (384 threads, about 378 parked in futex waits, about 450% CPU, steady progress, no deadlock in the stacks). Measured alone with CPU affinity limiting the thread count (`taskset -c 0-N python3.14t -m pytest test_multi_threading.py::test_parallel_resource_submit`): 3.14t 8 threads 3.0 s, 32 threads 18.8 s, 64 threads 92.7 s, 128 threads 548.7 s, all passed; 3.14 (GIL) 8 threads 1.2 s, 32 threads 1.5 s. Each doubling costs about 5-6x, so 384 threads extrapolates to about 2.4 h. Under free threading every submit serializes on the tensor's submission lock and pays a `hipEventRecord` plus `hipStreamWaitEvent`, with a futex convoy that grows with the thread count; the GIL build serializes in Python instead and stays cheap. Correct but host-size-dependent; the primary should time upstream on NVIDIA at the same thread counts (taskset 8/32/64/128) before deciding whether this is ours. `test_parallel_bndbox` (also 384 threads, one call each) passes in 1.5 s.

Reproducer for 3 and 4 (`agent_space/sync_repro.py`; run as `python sync_repro.py stream` and `python sync_repro.py event` with the ROCm lib directory on `LD_LIBRARY_PATH`):
```python
# Thread A drains stream S (blocked behind a host function on stream P) while thread B records an event on S.
import ctypes, sys, threading, time
hip = ctypes.CDLL("libamdhip64.so.7")
mode = sys.argv[1]  # "stream" -> hipStreamSynchronize(S); "event" -> hipEventSynchronize(event recorded on S)
gate = threading.Event()
CB = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
host_fn = CB(lambda _: gate.wait(20))
def mk_stream():
    s = ctypes.c_void_p(); assert hip.hipStreamCreateWithFlags(ctypes.byref(s), 1) == 0; return s
def mk_event():
    e = ctypes.c_void_p(); assert hip.hipEventCreateWithFlags(ctypes.byref(e), 2) == 0; return e
P, S = mk_stream(), mk_stream()
assert hip.hipLaunchHostFunc(P, host_fn, None) == 0
dep = mk_event(); hip.hipEventRecord(dep, P); hip.hipStreamWaitEvent(S, dep, 0)
def drain():
    if mode == "stream":
        hip.hipStreamSynchronize(S)
    else:
        done = mk_event(); hip.hipEventRecord(done, S); hip.hipEventSynchronize(done)
a = threading.Thread(target=drain); a.start(); time.sleep(1)
other = mk_event(); t0 = time.monotonic()
b = threading.Thread(target=lambda: hip.hipEventRecord(other, S)); b.start(); b.join(5)
print(f"{mode}: hipEventRecord on S from another thread {'BLOCKED >5 s' if b.is_alive() else 'returned in %.3f s' % (time.monotonic() - t0)}")
gate.set(); a.join(); b.join()
```
Output on gfx942: `stream: hipEventRecord on S from another thread BLOCKED >5 s`, `event: hipEventRecord on S from another thread returned in 0.001 s`.

### Questions and items for the primary (not decided here)
- The four 3.14t failures above, for the upstream-on-NVIDIA comparison (jeff's J3 rule). Proposed fixes if NVIDIA passes: (2) record the completion event in `SubmissionState::seed`; (3, 4) drain with an event in `Image.cpu()` under `USE_HIP`, or wait for a clr fix; (1) a ROCm lib directory in libcvcuda's build RPATH, or keep documenting `LD_LIBRARY_PATH` for build-tree runs.
- `test_parallel_resource_submit` timing at 384 threads (above).
- The 3.14 runner used the previous release head's cp314 CuPy (`5555733b0`) plus `rocm[devel]`; a cp314 wheel of `0847f0d1b` would make that run match the release CuPy.

## Lesson for cuda-to-rocm: rocprofiler-sdk callback tracing replaces CUPTI runtime-API callbacks

Reference file: `libraries.md` (the "CUPTI | none" row and its "Negative entries" paragraph, which say CUPTI has no ROCm analogue). That holds for CUPTI's activity and metrics APIs, but a CUPTI runtime-API subscriber (`cuptiSubscribe` + `cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_RUNTIME_API, cbid)`, reading `callbackSite` enter/exit) maps cleanly onto rocprofiler-sdk callback tracing: export `rocprofiler_configure` from the tool library, and in its `initialize` create a context, `rocprofiler_configure_callback_tracing_service(ctx, ROCPROFILER_CALLBACK_TRACING_HIP_RUNTIME_API, ops, n, cb, nullptr)` with the `ROCPROFILER_HIP_RUNTIME_API_ID_*` operations (per-thread-stream variants are `_spt`: `hipMemcpy2D_spt`, `hipStreamSynchronize_spt`, `hipEventRecord_spt`), and `rocprofiler_start_context`. The callback gets `record.operation` and `record.phase` (`ROCPROFILER_CALLBACK_PHASE_ENTER/EXIT`) on the calling thread, and blocking inside it is safe (a test probe gated `hipDeviceSynchronize` and `hipEventRecord` this way). Contexts are created only during tool initialization, so configure every operation you may need up front and gate forwarding with your own flags to mimic `cuptiEnableCallback` later. Discovery: rocprofiler-sdk finds `rocprofiler_configure` in any library already loaded when the HIP runtime registers, so an `LD_PRELOAD`ed tool works without `ROCP_TOOL_LIBRARIES`. Link `librocprofiler-sdk.so` (in TheRock's `rocm-sdk-core` too) by `find_library`; `find_package(rocprofiler-sdk)` in the 10.2 pip SDK requires `AMDDeviceLibs` with build-machine hints. (CV-CUDA free-threading test probe.)

## Lesson for cuda-to-rocm: hipStreamSynchronize blocks other threads' enqueues to the same stream

Reference file: `faults-memory-streams.md`. On ROCm 10.2 (clr), `hipStreamSynchronize(S)` holds S's internal lock for the whole host-side wait, so any other thread that enqueues to S (`hipEventRecord(e, S)`, presumably launches and copies too) blocks until S drains. CUDA lets the other thread enqueue. Code that tracks readers by recording "reader done" events onto the reader's stream, while the reader drains that stream, deadlocks if the drain waits on something the recording thread would release (a host-function gate, a writer that releases a producer). Fingerprint: one thread in `hipStreamSynchronize` (busy-waiting in `BusyWaitSignal::WaitRelaxed`), another in `hipEventRecord` -> two unexported libamdhip64 frames -> `__lll_lock_wait`, the mutex address a few hundred bytes into the `hipStream_t` being synchronized. Reproduce without the project: stream P runs a host function that blocks on a Python `threading.Event`, S waits on an event recorded on P, thread A calls `hipStreamSynchronize(S)`, thread B calls `hipEventRecord(e, S)`; B blocks. Workaround: drain with an event, `hipEventRecord(done, S)` then `hipEventSynchronize(done)`, which leaves S's lock free (B returned in 1 ms). (CV-CUDA `Image.cpu()` free-threading test, gfx942.)

## Review 2026-12-09 (reviewer, linux-gfx90a): J3 delta 23363732..56f2e64a

Scope: `release/0.19.0.amd0`, `6327333c`, `48f9ad38`, `56f2e64a` (5 files, +193/-5), read against the unchanged probe observers (`ObserveImageCpuCopy`, `ObserveEventRecord`, `ObserveDeviceSynchronize`, the three `Enable*Probe` once-blocks), the callers in `python/mod_cvcuda/nvcv/Submission.cpp:54-90`, `Stream.cpp:1293-1311`, `Image.cpp:1306`, `CudaFwd.h` (`CUstream` = `hipStream_t` under HIP), the probe's LD_PRELOAD setup in `test_free_threading_acceptance.py:285-301`, and the ROCm 10.2 SDK headers `rocprofiler-sdk/{registration,callback_tracing,fwd}.h`, `rocprofiler-sdk/hip/runtime_api_id.h`.

Checked, no finding: `rocprofiler_configure` matches the 10.2 signature and `rocprofiler_tool_configure_result_t` field order {size, initialize, finalize, tool_data}; it is `extern "C"` at file scope and the probe target does not go through `ConfigBuildTree`'s hidden-visibility preset (porter's smoke on 3.14t shows the tool initializes from the preloaded probe). `initialize` creates the context, configures `ROCPROFILER_CALLBACK_TRACING_HIP_RUNTIME_API` with all nine operations (each id, including the four `_spt`, exists in `runtime_api_id.h`; `operations` is `const rocprofiler_tracing_operation_t*`, `int32_t`), then starts it, which is required because contexts can only be created during tool initialization. The bitmask forward reproduces `cuptiEnableCallback` (the CUDA probe never disables a callback); every `EnableCuptiCallback` caller passes one of the nine ids, so the abort branch is unreachable. ENTER/EXIT map onto `callbackSite` and `record.kind` onto the domain the observers compare. CUDA path: `unifdef -UUSE_HIP` of the new `FreeThreadingProbe.cpp` equals `23363732` except the `#include <cupti.h>` indent (and unifdef's blank lines); the CMake `else()` link line and the CUPTI `FATAL_ERROR` carry the original items in the original order; `cmake/hip/*` is read only by the HIP build. Driver mappings: `HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR` writes an 8-byte `hipDeviceptr_t` into the caller's `CUdeviceptr` (same width as CUDA's), `hipStreamIsCapturing(hipStream_t, hipStreamCaptureStatus*)` matches `cuStreamIsCapturing`'s shape and the caller falls back to the runtime query on any error, `hipHostMallocPortable` is the flag `hipHostMalloc` (the existing `cudaHostAlloc` mapping) takes. The error clearing in `cuPointerGetAttribute` consumes only an error the query itself set (it skips the clear when one was already pending). Commits: titles 56/57/57, `[ROCm]` correct on all three (HIP-only lines), AI disclosure, fenced Test Plans, no trailer; `jargon.py --port`: clean; `check.py commits`: ok; no non-ASCII in the diff.

Lesson `hipStreamSynchronize blocks other threads' enqueues to the same stream`: the porter's reproducer (extended with two more enqueue kinds, `agent_space/syncrepro/r.py`) on gfx90a, ROCm 10.1.0 TheRock pip packages: `hipStreamSynchronize(S)` blocks another thread's `hipEventRecord(e, S)`, `hipMemsetAsync(.., S)` and `hipLaunchHostFunc(S, ..)` for > 5 s each; draining with `hipEventRecord` + `hipEventSynchronize` instead, all three return in <= 1 ms. So the "presumably launches and copies too" hedge can become "enqueues of every kind tested (event record, memset, host function), on gfx942 with ROCm 10.2 and gfx90a with ROCm 10.1". Its sentence "CUDA lets the other thread enqueue" is the same claim the primary's NVIDIA comparison is testing for failures 3 and 4; promote the lesson only after that run confirms it.

Squash list (commit message only, non-blocking): `56f2e64a`'s title "Build the ROCm wheel for Python 3.10 through 3.14t" reads as a build change, but the commit only edits the documented command in `docs/sphinx/installation.rst`; something like "[ROCm] List Python 3.10 through 3.14t in the ROCm wheel command" if the line is ever rewritten.

Verdict: review-passed at `56f2e64a`. The four 3.14t failures and the 384-thread timing stay with the primary's NVIDIA comparison (none comes from the code in this delta).

## NVIDIA comparison for the 3.14t failures (primary, 2026-12-08, jeff's J3 rule)
Upstream v0.19.0 (`3c06df7feb75`, unmodified) built for CUDA on an H100 80GB (driver 590.48, nvcc 13.3, gcc 13.2, `-DCMAKE_CUDA_ARCHITECTURES=90 -DPYTHON_VERSIONS=3.14t -DENABLE_COMPAT_OLD_GLIBC=OFF -DBUILD_TESTS_CPP=OFF -DBUILD_TESTS_PYTHON=ON`; the compat stubs are LFS files and the C++ standalone tests are not part of this comparison), CPython 3.14.10t (GIL disabled), nanobind 3.0.1, numpy 2.4.4, cupy-cuda13x 14.2.0, cuda-python 13.0.3, upstream's CUPTI free-threading probe. Script: primary's `agent_space/nv-cvcuda-314t.sh` (one bounded Slurm job, 32 cores, build 7 min).
- `test_free_threading_acceptance.py`: **120 passed, 3 skipped** (the three need two GPUs), 158 s. The ROCm line: 116 passed, 3 skipped, 4 failed.
- The four ROCm failures run by id: **4 passed** (`test_python_and_core_nvtx_first_use_are_independent`, `test_import_retains_completion_after_external_producer_stream_is_destroyed`, both `test_image_cpu_does_not_hold_submission_lock_while_waiting_for_copy` cases).
- `test_parallel_resource_submit` under `taskset`: 8 threads 1.1 s, 32 threads 4.5 s (ROCm 3.14t on gfx942: 3.0 s and 18.8 s; 64 and 128 not available on the 32-core node).
- Cross-thread record during a drain (the porter's reproducer with libcudart 13.3): `cudaStreamSynchronize` mode returned in 0.001 s, `cudaEventSynchronize` mode 0.001 s. On ROCm the stream mode blocks > 5 s.
- Whole Python suite on 3.14t (nvtx marker test excluded, as on ROCm): **13468 passed, 347 skipped, 0 failed**, 317 s (includes `test_parallel_resource_submit` at 32 threads).

Verdict under jeff's rule: NVIDIA passes every case, so all four failures and the scaling gap are ours to fix; none goes into release notes. Next: a porter round (seed the completion event at import; drain `Image.cpu()` and the stream-sync submit path with an event under USE_HIP; the build-tree RPATH for the nvtx loadability test; then time `test_parallel_resource_submit` again), and a clr report of the `hipStreamSynchronize` stream-lock behavior with the standalone reproducer, drafted for jeff.

## CUDA no-regression compile at 56f2e64a (job-local nvcc 12.8, 2026-12-08)
RESULT: **PASS, no regression on the CUDA path.** The release-line head `56f2e64a` (`release/0.19.0.amd0`, J3 round) and the baseline `3c06df7f` (`mirror-v0.19` tip, which is upstream's lightweight tag `v0.19.0` per `git ls-remote`) both configure, compile, link and build the repaired `cvcuda_cu12-0.19.0-cp312.cp314-cp312.cp314t-manylinux_2_38_x86_64.whl` with nvcc 12.8. `-DPYTHON_VERSIONS="3.12;3.14t"` was set, so the CUDA build compiles the free-threading probe (`tests/cvcuda/CMakeLists.txt` adds it only for a `3.Nt` entry) and the 3.14t bindings (`NB_FREE_THREADED` paths in `Submission.cpp`/`Stream.cpp`/`Image.cpp`). Both trees give the same diagnostics, and neither has a compiler warning. The probe object, the probe `.so` and every binding object for both Python versions are byte-identical to the baseline. All 79 CUDA objects and `libcvcuda.so.0.19.0` have identical normalized SASS, and the wheels have identical METADATA, WHEEL and member list. The only host-code differences are the 12 files the `b0ee10e7` entry above already explained, with the same per-file counts; none of their sources changed in `b0ee10e7..56f2e64a`. Compile and link only, no GPU of any kind. Not a pipeline role: no lock, stage or platform state touched, nothing pushed to the fork, no `gh` writes. Host: the mi355 fleet host (nvcc needs no GPU).

Toolchain (all job-local). CUDA 12.8.1 runfile `cuda_12.8.1_570.124.06_linux.run` (md5 `e281945bf4ea42788db29457ebc1e6ae`, same as the earlier entry) downloaded into `<job>/dl` and unpacked with `sh <runfile> --extract=<job>/cudax --tmpdir=<job>/tmp` only (no install step, no `--toolkitpath`). The same 24 toolkit components as the `b0ee10e7` entry were merged with `cp -al` into `<job>/cuda`, with `include`/`lib64` links to `targets/x86_64-linux`. nvcc `V12.8.93`. Host note: this host's image already ships a root-owned `/usr/local/cuda -> /etc/alternatives/cuda -> /usr/local/cuda-12.8` (dated 2026-10-21, so it predates this job and extract mode did not create it). The link was unchanged at the end of the job. Neither build's `CMakeCache.txt` or `build.ninja` mentions `/usr/local/cuda`, because the configure passes `CMAKE_CUDA_COMPILER`/`CUDAToolkit_ROOT` explicitly and PATH leaves it out. That image path means CMake auto-detection can turn CUDA on in any HIP build on this host that does not set `USE_HIP`/`CMAKE_CUDA_COMPILER` explicitly. No driver: `LIBRARY_PATH=<job>/cuda/lib64/stubs` for links, and `LD_LIBRARY_PATH=<job>/cv/cudastub` (`libcuda.so.1` -> the stub) for the wheel step's `nanobind.stubgen` import. gcc 13.3.0, cmake 3.31.6 and ninja 1.13.0 from the job venv. Python 3.12.15 and 3.14.8t from `uv python install --no-bin 3.12 3.14t` (`UV_PYTHON_INSTALL_DIR=<job>/pythons`, nothing written to `~/.local/bin`). Each has a venv under `$FLEET_VENV/pyenvs/build-3.12` and `build-3.14t` with `nanobind==3.0.1`, numpy 2.5.5 and typing_extensions, exposed as `python3.12`/`python3.14t` wrapper scripts in `<job>/pybin`. `python3` (used by `build_wheels.sh`) is a wrapper for the job venv's 3.11.17 with `nanobind==3.0.1`, `build` 1.5.0, `auditwheel` 6.8.2, `patchelf` 0.19.3 and setuptools 79. googletest v1.14.0 with gmock went into `<job>/cv/gtest`. `git lfs pull` was run in each clone for `src/nvcv/util/stubs/*_stub.so`. Trees: `<job>/cv/head` detached at `56f2e64a8d498ae4bdfeaf6ba5fac74e983433f9` and `<job>/cv/base` detached at `3c06df7feb75510c3e4a80dfd6da30b8fbed0dd6`. Neither has modified tracked files. timeit needed `MOAT_PYTHON` pointing at a wrapper that runs `/opt/python-3.11-venv/bin/python3` with `PYTHONPATH=<job>/pylib`, because the build environment unsets `PYTHONPATH` and the job's `pylib` has 3.11-only `rpds` binaries.

Commands. Both trees used the same commands: the `b0ee10e7` recipe with only the Python set changed, sm_80 only, 32 jobs per tree, both trees concurrently.
```
unset PYTHONPATH VIRTUAL_ENV
export PATH=<job>/pybin:<job>/venv/bin:<job>/cuda/bin:/usr/bin:/bin
export CUDAToolkit_ROOT=<job>/cuda CUDACXX=<job>/cuda/bin/nvcc CMAKE_PREFIX_PATH=<job>/cv/gtest GTEST_ROOT=<job>/cv/gtest
export LIBRARY_PATH=<job>/cuda/lib64/stubs LD_LIBRARY_PATH=<job>/cv/cudastub CCACHE_DISABLE=1 TMPDIR=<job>/tmp
cmake -S <tree> -B <tree>/build-cuda -G Ninja -DUSE_HIP=OFF -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CUDA_COMPILER=<job>/cuda/bin/nvcc -DCUDAToolkit_ROOT=<job>/cuda \
  -DCMAKE_PREFIX_PATH=<job>/cv/gtest -DGTest_DIR=<job>/cv/gtest/lib/cmake/GTest \
  -DBUILD_PYTHON=ON "-DPYTHON_VERSIONS=3.12;3.14t" -DBUILD_TESTS=ON -DBUILD_TESTS_CPP=ON -DBUILD_TESTS_PYTHON=ON \
  -DBUILD_TESTS_WHEELS=OFF -DBUILD_BENCH=OFF -DBUILD_DOCS=OFF -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DPUBLIC_API_COMPILERS= -DCVCUDA_BUILD_JOBS=32
MOAT_PYTHON=<wrapper> utils/timeit.sh CV-CUDA-0.19 cuda-compile -- cmake --build <tree>/build-cuda -j32 -- -k 0
```

Results:
- Configure: rc=0 on both. The log differences are the same kind as at `b0ee10e7`, with the same line numbers. They are the `ConfigCompiler.cmake` "gcc-11 not found" warnings (`:114` included from `CMakeLists.txt:209` on head, `:108` from `:110` on base) and the `BuildPython.cmake` dev warnings (`268/282/289/302` vs `202/216/223/236`, included from `:263` vs `:145`). Upstream's "Manually-specified variables were not used by the project: USE_HIP" appears on the base only, as expected.
- Build: rc=0 on both, first attempt, 438/438 steps (218 s base, 220 s head). Both wheels were repaired: `Python Tag: cp312.cp314`, `ABI Tag: cp312.cp314t`, the same on both.
- Diagnostics: `grep -iE 'warning|error'` over each build log, with paths normalized and ninja progress lines dropped, gives the same 10 lines on both. They are the two `CMake Warning (dev) at CMakeLists.txt:24 (find_package)` sub-configure warnings with their CMP0144 text, plus the setuptools `install_requires`/`license` overwrite lines. **No compiler warning on either tree.**
- Build graph and flags: `ninja -t commands all` was run for the top level and for both Python sub-builds (`python3.12/build`, `python3.14t/build`). With the tree path normalized and depfile/output arguments dropped, all 712 commands are identical. That includes the probe's compile (no `USE_HIP`, plain CUDA include path) and its link against `CUDA::cudart CUDA::cupti`.
- J3 files on the CUDA path: `FreeThreadingProbe.cpp.o` is byte-identical to the baseline in `.text*`/`.rodata*`. `lib/libcvcuda_free_threading_probe.so` is byte-identical as a file (107 exports, NEEDED `libcudart.so.12`, `libcupti.so.12`). The `Submission.cpp.o`, `Stream.cpp.o`, `Image.cpp.o` and `cvcuda_util/Stream.cpp.o` objects of both the 3.12 and the 3.14t sub-builds are identical. So the `#if defined(USE_HIP)`/`else()` branches in `6327333c` leave the CUDA probe exactly as upstream wrote it. `cmake/hip/cuda.h` and `CvCudaHipCompat.h` (`48f9ad38`) are not on the CUDA include path, and `installation.rst` (`56f2e64a`) is not compiled.
- Device code: `cuobjdump -sass` (12.8, with its own `nvdisasm`) was run on all 79 `.cu.o` and on the linked `libcvcuda.so.0.19.0`, normalizing the path-derived `_GLOBAL__N__`, `_cu_<hash>`, `__nv_static_` and `_INTERNAL_` name parts: **80 identical, 0 different, 0 unmatched**. That is 25,585,727 SASS lines across the objects, and 29,168,892 lines and 19,383 functions in the library.
- Host objects: `.text*`, `.rodata*` and `.nv_fatbin` of all 745 `.o` files (both Python sub-builds included) were compared directly from the ELF sections, with the tree path and the path-derived name parts normalized. 675 are identical. 58 `cvcuda_priv` `.cu.o` differ only in raw `.nv_fatbin` bytes (the path-derived module hash; the SASS above is what compares). 12 differ in host code. They are exactly the 12 of the `b0ee10e7` entry, with the same changed-instruction counts: `OpFindHomography.cu.o` 2, `TestOpFindHomography.cpp.o` 101, `TestOpMedianBlur.cpp.o` 240, `TestOpMerge.cpp.o` 2, `TestOpPosterize.cpp.o` 99, `TestOpSolarize.cpp.o` 80, `TestOpSplit.cpp.o` 2, `DeviceFullTensorWrap.cu.o` 32, `DeviceTensorWrap.cu.o` 128 and `TestCheckError.cpp.o` 1. Each has the same instruction count on both trees, and 0 differences remain once immediates and addresses are normalized (`__LINE__` shifts from HIP-only blocks). `TestMathOps.cpp.o` (51,850 vs 51,854 instructions) and `TestTypeTraits.cpp.o` keep the documented residue from the development line's `346c50e7`. `git diff --stat b0ee10e7 56f2e64a` touches only `cmake/hip/{CvCudaHipCompat.h,cuda.h}`, `docs/sphinx/installation.rst`, `python/README.rocm.md.in` and the two probe files, so none of these 12 sources moved since that analysis.
- Outputs: the same 14 binaries in `bin/`. `libcvcuda.so.0.19.0` exports the same 217 dynamic symbols. `libnvcv_types.so.0.19.0` (213 exports) is byte-identical. `cvcuda-config.cmake` and `cvcuda-config-version.cmake` are byte-identical.
- Wheel: same name on both. `METADATA` (`Name: cvcuda-cu12`, `Version: 0.19.0`, upstream's classifiers 3.10-3.14 and NVIDIA CUDA 12) and `WHEEL` (the four cross tags `cp312/cp314 x cp312/cp314t`, upstream's `build_wheels.sh` behavior on both) are byte-identical. Both have the same 22 members with the same sizes and the same `RECORD` member names, except auditwheel's content hash in `cvcuda_cu12.libs/libcvcuda-<hash>.so.0.19.0` (`c40d8de9` head, `b075d341` base; 90,415,545 bytes each), which follows the path-derived fatbin bytes and the `__LINE__` immediates. Of the members that differ in bytes: `_cvcuda.cpython-312-...so` and `_cvcuda.cpython-314t-...so` have identical `.text`, `.rodata` and `.data.rel.ro` (path-normalized) and identical NEEDED/RUNPATH (hash-normalized), and `RECORD` differs only by those hashes. Wheel sizes are 52,452,452 bytes (head) and 52,454,507 bytes (base).

No port regression, so no fix is proposed. Scratch: `<job>/cv/scripts/{build.sh,sass.sh,cmp.py,moatpy}`, logs `<job>/cv/{head,base}.{configure,build}.log`, SASS dumps `<job>/cv/sass-{head,base}` (job directory, not committed).

## Porting 2026-12-09 (porter, linux-gfx942): the four 3.14t failures and the submit scaling (jeff's J3 rule)

WHY: upstream v0.19.0 on an H100 passes all four 3.14t tests that fail on ROCm and its whole 3.14t suite (primary's NVIDIA comparison above), so under jeff's J3 rule they are ours to fix in this round, CUDA path byte-identical. `set-state CV-CUDA-0.19 linux-gfx942 porting` took the lock (no holder; the selector had offered `validator` for the `review-passed` head, the dispatch named the porter).

Host: MI300X (gfx942), `HIP_VISIBLE_DEVICES=5` (dispatcher pin; `amd-smi process` idle on every GPU at start), every GPU run under `ulimit -c 0`, one GPU process at a time. Fresh job directory set up as in the J3 round above: fork re-cloned (`GIT_LFS_SKIP_SMUDGE=1`; the clone's git-lfs `pre-push` removed so `protect-fork` could install the freeze hook), `rocm[libraries,devel,device-gfx942]==10.2.0` into the job venv, `rocm-sdk init`, googletest v1.14.0 into `<job>/deps/prefix`, `uv python install --no-bin 3.10 3.12 3.13 3.14 3.14t` into `<job>/pythons`, build venvs and `python3.X` wrappers in `<job>/pybin`, build environment `PYTHONPATH` unset with `LD_LIBRARY_PATH=$ROCM_PATH/lib` for the wheel step's stubgen (environment, as recorded in the J3 round).

CuPy for 3.14t: the staged cp314t wheel is not on this host (`/var/lib/jenkins/fleet/shared/manylinux/cupy-0847f0d1b/` here holds only cp311 and cp312; the cp314t one was built on another host), so CuPy `0847f0d1b` (the same commit) was built from source for 3.14t in the job directory: `CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx942 CUPY_NUM_BUILD_JOBS=64 ROCM_HOME=$ROCM_PATH python3.14t -m build --wheel --no-isolation` (Cython 3.2.9, numpy 2.5.5) -> `cupy-14.2.0-cp314-cp314t-linux_x86_64.whl`. It records `_rocm_sdk.json`, bundles the rocThrust/rocPRIM/hipCUB headers and preloads ROCm through `rocm_sdk` like the release wheel; its absolute build RPATHs were removed with `patchelf --remove-rpath` (61 modules) so it resolves ROCm only from the venv it is installed into (sha256 `9c4daa09...`). Smoke with the GIL disabled: `(arange(10)*3).sum()` = 135, `cumsum` OK. Difference from the release wheel: gfx942 only, not auditwheel-repaired. 3.12 used the staged release wheel `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp312`.

### Commits (on `release/0.19.0.amd0`, on top of `56f2e64a`)

| sha | title |
|---|---|
| `2ee51ccc` | [ROCm] Keep an imported producer's completion past its stream |
| `f0bbc5a8` | [ROCm] Drain streams through an event so other threads can enqueue |
| `1a59c862` | [ROCm] Add the ROCm library directory to the build RPATH |

1. `2ee51ccc` (`python/mod_cvcuda/nvcv/Submission.cpp`, `SubmissionState::seed`, `#ifdef USE_HIP`): for a raw producer handle (no owner: not the per-thread stream; the legacy stream returns earlier), the seed makes a stream owned by the state (`m_handoff`, created like `exportAccess` creates it, reused when it is on the same device) wait on the producer stream at once, through the existing `wait()` (event recorded on the producer stream while it is alive), and records that owned stream as the writer. Later consumers and re-exports (`tensor.cuda()` advertises the writer stream in the CAI) order against a live stream. Upstream's CUDA build passes the test with the same raw-handle record after `cudaStreamDestroy`, so the CUDA path keeps its code; HIP frees the stream object at destroy.
2. `f0bbc5a8` (compat layer, as preferred in the dispatch): `cmake/hip/CvCudaHipCompat.h` maps `cudaStreamSynchronize` to `cvcuda_hipStreamSynchronize`: `hipEventCreateWithFlags(DisableTiming)`, `hipEventRecord(e, s)`, `hipEventSynchronize(e)`, `hipEventDestroy`. It waits for exactly the work enqueued before the call, which is all `cudaStreamSynchronize` guarantees, so it is equivalent for every call site (16 in `src/` and `python/`: the operators' internal syncs in AdaptiveThreshold, FindHomography, Inpaint, MedianBlur, MinAreaRect, Erase; `Image.cpu()`, `Stream.sync()`, the ResourceGuard drains, the cross-device submit; plus the tests). Kept on `hipStreamSynchronize`: the null/legacy and per-thread handles (default-stream semantics; another thread cannot enqueue to this thread's per-thread stream, and `DefaultAllocator.cpp` syncs stream 0), a stream of another device than the current one (the event would belong to the wrong device), and a capturing stream (keeps the capture error). Why the compat layer and not the call sites: one change covers every drain another thread may enqueue behind, not only `Image.cpu()`. The cost was that the free-threading probe observes a drain at `hipStreamSynchronize` entry (`test_image_cpu_copy_failure_drains_pending_copy_before_unwind`, the copy-failure cleanup gate); under `USE_HIP` the probe now also counts `hipEventSynchronize` as that entry (`kHipEventSynchronize` traced and enabled with the image-copy observers). The probe's event-record gate also sees the helper's `hipEventRecord`, which matters only for a drain inside an armed window; the whole free-threading file passes (below). It did not change `test_parallel_resource_submit` (below): that test never drains a stream.
3. `1a59c862` (top-level `CMakeLists.txt`, inside the `USE_HIP` target macro): every target the HIP build defines gets `$<TARGET_FILE_DIR:hip::amdhip64>` appended to `BUILD_RPATH`. Applied to all targets rather than only those with `.cu` sources, because `libcvcuda` itself has only `.cpp` sources and links HIP through the static `cvcuda_priv`. Install RPATH unchanged.

CUDA path: `unifdef -UUSE_HIP` of `Submission.cpp` and `FreeThreadingProbe.cpp` equals `56f2e64a` (unifdef installed on the host with apt); the CMake lines are inside `if(USE_HIP)`; `cmake/hip/*` is read only by the HIP build. nvcc compile check: from the primary.

### Build

Iteration builds (gfx942 only, `-DPYTHON_VERSIONS="3.11;3.14t"` unmodified at `56f2e64a` in a worktree, `<job>/build-base`; `"3.12;3.14t"` with the changes, `<job>/build-it`) for the before/after measurements. Release build, documented command, from an empty directory at `1a59c862`:
```
CVCUDA_BUILD_JOBS=192 utils/timeit.sh CV-CUDA-0.19 compile -- <src>/build.sh release <job>/build-rel -DUSE_HIP=1 \
  -DCMAKE_HIP_ARCHITECTURES="$(rocm-sdk targets)" -DCMAKE_PREFIX_PATH="$ROCM_PATH;<job>/deps/prefix" \
  -DPYTHON_VERSIONS="3.10;3.11;3.12;3.13;3.14;3.14t"
# rc=0, 3750 s, 449/449 (25 targets)
```
Wheel `cvcuda_rocm10_2-0.19.0+rocm10.2.amd0-py3-none-manylinux_2_38_x86_64.whl`, 95122473 bytes, sha256 `ad75c3e318249cfd21fbc94714ba22bded26cd068c4d2fee3bf626eb36175795` (job-local, not published), six modules 3.10-3.14t. RPATHs as at `56f2e64a`: modules `$ORIGIN/../cvcuda_rocm10_2.libs`, `libcvcuda-<hash>` `$ORIGIN`, `libnvcv_types-<hash>` none; no build-machine path reaches the wheel (auditwheel rewrites them).

Item 3 check, build tree, `env -i PATH=/usr/bin:/bin ldd`: at `56f2e64a` `libcvcuda.so.0.19.0` (RUNPATH `$ORIGIN` plus LLVM runtime dirs only) had 3 unresolved libraries and `cvcuda_test_system` 2, `cvcuda_test_system_smoke` 2, `cvcuda_test_unit` 4 (the C++ binaries that load libcvcuda); at `1a59c862` every library and binary in `lib/` and `bin/` resolves, and all C++ tests below ran with `LD_LIBRARY_PATH` unset. So the `LD_LIBRARY_PATH=$ROCM_PATH/lib` earlier records needed for the build-tree C++ binaries is no longer needed.

### Tests (gfx942, `HIP_VISIBLE_DEVICES=5`, `ulimit -c 0`, `LD_LIBRARY_PATH` unset unless stated)

The four failures, by id plus both `test_image_cpu_copy_failure_drains_pending_copy_before_unwind` cases (the probe-gate cases item 2 touches), 3.14t, same venv and command: at `56f2e64a` (`build-base`) 4 failed (-11, 1, -6 as recorded), 2 passed; at `1a59c862` (`build-it`) 6 passed.

C++, every `run_tests.sh` binary of `build-rel`, each `NVCV_LEAK_DETECTION=abort utils/timeit.sh CV-CUDA-0.19 test -- <job>/build-rel/bin/<t>`, no `LD_LIBRARY_PATH`:
```
cvcuda_test_cuda_architecture_policy   # OK
cvcuda_test_package_config             # OK
nvcv_test_types_system                 # 2248 run: 2247 passed, 1 skipped (TensorLayoutMakeExecTests.from_range/8c2fe60e), 0 failed
nvcv_test_types_system_version_commit  # 1/1 passed
nvcv_test_types_unit                   # 700/700 passed
nvcv_test_cudatools_system             # 1188 run: 1178 passed, 10 failed: InterpolationVarShapeWrapTest/{0,5,6,7,11,12,15,17,19}.correct_shift, TypeTraitsMakeTypeVectorTest/3
cvcuda_test_system_smoke               # 14/14 passed
cvcuda_test_system                     # 7967 run: 7933 passed, 20 skipped, 14 failed, 492 s
cvcuda_test_system_hqresize_env        # 193 passed, 2 skipped (three sub-runs) + 1/1
cvcuda_test_unit                       # 80 run: 79 passed, 1 skipped (StreamIdTest.HandleReuse)
```
Comparison with the gfx942 records (`f3654b19`, `b0ee10e7`): the same shape. cudatools: only the `InterpolationVarShapeWrapTest.correct_shift` fixture copy-race family (CVCUDA/CV-CUDA#309; members vary per run, 6-10 in earlier records) and `TypeTraitsMakeTypeVectorTest/3`. cvcuda_test_system: the same 20 skips; the 14 failures are copy-race members or the GammaContrast case: `OpColorTwistPlanarVarShape/{0,3}`, `OpPadAndStack.integer_planar_interleaved_parity`, `_/OpGammaContrast.varshape_correct_output/d1d45083`, `_/OpPadAndStackF16.correct_output/{30d50c81,74f61ec4,7e210ef2,93e396c0,c7767b43}`, `_/OpPadAndStackPlanar.varshape_matches_interleaved/{21ebbdc9,733015be,7ad6e0fc,b42abf91,bed91630}` (each name in an earlier record of its family; `c7767b43` in the gfx1100 record). No crash, hang or leak abort.

Python, release tree, real runner:
```
# 3.12 (PATH holding only a python3.12 wrapper of the run-3.12 venv: staged cp312 CuPy release wheel, rocm[libraries,device-gfx942]==10.2.0, pytest 9.1.1, pillow 12.3.0, cuda-python 12.9.4, scipy 1.16.3, numpy 2.5.5)
env -u PYTHONPATH -u LD_LIBRARY_PATH PATH=<job>/testbin-3.12:/usr/local/bin:/usr/bin:/bin NVCV_LEAK_DETECTION=abort \
  utils/timeit.sh CV-CUDA-0.19 test -- bash <job>/build-rel/bin/run_tests.sh cvcuda,python
    # 13365 passed, 450 skipped, 0 failed, 226 s; HIPRTC_ERROR_COMPILATION 0
# 3.14t (same packages, the source-built cp314t CuPy; through cvcuda_test_python, which preloads the probe)
env -u PYTHONPATH -u LD_LIBRARY_PATH PATH=<job>/testbin-3.14t:/usr/local/bin:/usr/bin:/bin NVCV_LEAK_DETECTION=abort \
  utils/timeit.sh CV-CUDA-0.19 test -- bash <job>/build-rel/bin/cvcuda_test_python <src>/tests/cvcuda/python -rfEs \
  -o faulthandler_timeout=900 --deselect projects/CV-CUDA-0.19/src/tests/cvcuda/python/test_multi_threading.py::test_parallel_resource_submit
    # 13467 passed, 347 skipped, 0 failed, 1 deselected, 475 s; HIPRTC_ERROR_COMPILATION 0
```
3.14t equals upstream on the H100 (13468 passed, 347 skipped, which includes `test_parallel_resource_submit` at 32 threads); `test_parallel_resource_submit` was deselected only because it runs `len(os.sched_getaffinity(0))` = 384 threads here, and is timed separately below. The free-threading file within it: 120 passed, 3 skipped (two GPUs), as on the H100. The same file on the gfx942-only `build-it` before the release build: 120 passed, 3 skipped.

Installed release wheel, clean venv (`uv venv --seed -p <job>/pythons/.../python3.14t`, `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,device-gfx942]==10.2.*"`, then the wheel; test-only: the cp314t CuPy above, pytest, pillow, cuda-python 12.9.4, scipy, numpy), tests copied to `<job>/wheeltest/python`, `env -i`, the probe symlink step of the J3 round (`<job>/wheeltest/solinks/libcvcuda.so.0` and `libnvcv_types.so.0` -> the wheel's hashed libraries):
```
LD_LIBRARY_PATH=<job>/wheeltest/solinks:$T/.../_rocm_sdk_core/lib:$T/.../_rocm_sdk_libraries/lib \
CVCUDA_FREE_THREADING_PROBE=<job>/build-rel/lib/libcvcuda_free_threading_probe.so \
python -X faulthandler -m pytest -q -rfEs -p no:cacheprovider python/test_free_threading_acceptance.py
    # 120 passed, 3 skipped, 258 s
```
With only `_rocm_sdk_core/lib` (the J3 round's variable) `test_python_and_core_nvtx_first_use_are_independent` fails on `libhipsolver.so.1` (119 passed, 1 failed): that test loads `libcvcuda.so.0` with a bare ctypes in a child, which exists only through our symlinks (without them the test skips itself in a wheel), and so bypasses the module's `rocm_sdk` preload, which loads `libhipsolver` from `_rocm_sdk_libraries`. Adding that directory gives the child the files the preload would load. Harness environment, not the wheel.

### Step 4, `test_parallel_resource_submit` (3.14t, alone, `taskset -c 0-<N-1>`, `agent_space/time_prs.sh`)

| threads | before (`56f2e64a`) | after (`1a59c862`) | after, idle cores kept out of C2 | H100 (CUDA) |
|---|---|---|---|---|
| 8 | 1.5 s | 1.5 s | 1.5 s | 1.1 s |
| 32 | 24.0 s | 23.0 s | 4.55 s | 4.5 s |
| 64 | 144.8 s | 152.8 s | 29.1 s | n/a |
| 128 | 1211 s | 1463 s | 234 s | n/a |
| 384 (unrestricted) | -- | > 1800 s (30 min cap, unfinished) | > 1850 s (stopped unfinished) | n/a |

384 threads cannot finish in a test-sized budget on this host either way (the J3 round also stopped it after 41 min inside the suite); at 384 the convoy dominates. (The J3 round measured 3.0 s / 18.8 s / 92.7 s / 548.7 s on another gfx942 host; the run-to-run spread at 64+ threads is large.)

Where the threads wait: gdb samples of all threads at 32 threads (6 snapshots, `sudo -n gdb -p`, ptrace scope blocks a plain attach; `agent_space/sample_prs.sh`): 174 binding-thread samples, all parked in the bindings' own locks: 129 in `_PyMutex_LockTimed` (nanobind `ft_mutex`s; the module has no symbols, so which mutex is not resolved) and 42 in `pthread_cond_wait` (the registry's `condition_variable_any`, which `unlock()` signals with `notify_all`); none inside libamdhip64. The submit path makes no stream drain, so item 2 cannot help it. Serialized cost per submit grows with the thread count on gfx942 (80000 submits in 1.5 s = 19 us at 8 threads, 320000 in 23 s = 72 us at 32) while the H100 stays flat (14 us), and no sample catches the lock holder running: the time goes to waking the next waiter. This host's CPU idle states: `acpi_idle`, `C2` with an 800 us exit latency enabled, governor `schedutil`. Control: the same run with one `nice -n 19` busy loop pinned to each CPU of the set (`agent_space/with_spinners.sh`; a woken test thread preempts it at once, and the cores stay out of C2): 32 threads 4.55 s, the H100's 4.5 s; 64 threads 29.1 s. CPU placement matters less (32 threads on four different CPU sets: 17.1-27.9 s). The HIP calls inside the critical section cost 6.2 us per `hipGetDevice`+`hipEventRecord`+`hipStreamWaitEvent` (`agent_space/apilat.py`, one thread), a few us more than CUDA's typical cost, which alone does not explain a 5x gap. Conclusion: at the thread counts NVIDIA was measured at, the remaining gap is this host's deep idle state in a lock convoy of upstream's bindings (the same code on CUDA), not ROCm or the port; nothing of ours to fix. Beyond 32 threads the convoy itself grows superlinearly even with the cores awake (64: 29 s, 128: 234 s), in upstream's design (every unlock wakes every waiter); no NVIDIA numbers exist there (the H100 node had 32 cores). The host's idle-state policy is a host setting this job did not change.

### Observations (not changed here)
- The GIL build has the same raw-handle pattern (`Resource::seedLastStream` stores the producer handle; `Stream::waitFor` later records on it). `agent_space/destroyed_producer.py` (the test's script without the free-threading harness) on 3.12 passes 5/5 at `1a59c862` without crashing, so HIP does not fault there today, but the record still goes to a destroyed handle. No test covers it; fixing it would extend item 1 to the GIL path. For the reviewer and jeff.
- The deferred `hip-stream-synchronize-holds-stream-lock` (clr report) still stands: the compat change works around it in CV-CUDA; other HIP code is still exposed.

### Gates
`python3 utils/jargon.py --port CV-CUDA-0.19` -> `jargon: clean`; `python3 utils/check.py commits` -> `commits: ok`; `utils/prose.py` on the three bodies -> clean; `git diff --check 56f2e64a..HEAD` clean, no non-ASCII; titles 61/66/56, `[ROCm]` (every added line is HIP-only), AI disclosure and a fenced Test Plan in each, no trailer. Integrity: `git -C projects/CV-CUDA-0.19/src status --porcelain --untracked-files=no` empty at `1a59c862`. Pushed `56f2e64a..1a59c862` to `release/0.19.0.amd0` (plain push); `advance-head CV-CUDA-0.19 1a59c862a06b0cf27182c6ca1ad9195cbd9e3d25`; stage `delta-ported` for the reviewer. Still owed: the CUDA compile check from the primary; revalidation on gfx90a and gfx1100 at the new head.

## Lesson for cuda-to-rocm: a thread-scaling gap against NVIDIA can be the host's CPU idle states

Reference file: `diagnosis.md`. A multithreaded host-side path that serializes on a lock (here free-threaded Python bindings submitting from many threads to one shared resource) measured 5x slower at 32 threads on an MI300X host than on an H100 node, and the gap grew with the thread count. gdb samples of all threads showed every thread asleep in a futex and none inside the HIP runtime, so the cost was the lock handoff, not the GPU API. The host's `cpuidle` driver was `acpi_idle` with a `C2` state of 800 us exit latency enabled; every handoff woke a core from it. Running one `nice -n 19` busy loop pinned to each CPU of the test's affinity set (cores stay awake, a woken thread preempts the loop at once) brought the 32-thread time to the H100's exactly. Before porting work on such a gap, read `/sys/devices/system/cpu/cpu0/cpuidle/state*/{name,latency}` and repeat the measurement with that control; compare per-operation cost across thread counts (flat on one host and growing on the other points at wake-up latency). Do not change a shared host's idle policy to get the number. (CV-CUDA 3.14t `test_parallel_resource_submit`, gfx942.)

## Lesson for cuda-to-rocm: hipStreamSynchronize blocks other threads' enqueues to the same stream (update)

Addendum to the lesson above, now confirmed against CUDA (primary's H100 run: `cudaStreamSynchronize` mode returned in 1 ms) and applied as a fix: a compat-layer `cudaStreamSynchronize` that records an event on the stream and waits with `hipEventSynchronize` is equivalent (it waits for the work enqueued before the call) and fixed two hanging free-threading tests. Keep `hipStreamSynchronize` for the null/legacy and per-thread handles, a stream of another device, and a capturing stream. A test probe that traces `hipStreamSynchronize` entry to detect a drain must also trace `hipEventSynchronize` afterwards.

## Review 2026-12-09 (reviewer, linux-gfx90a): fix-round delta 56f2e64a..1a59c862

Scope: `release/0.19.0.amd0`, `2ee51ccc`, `f0bbc5a8`, `1a59c862` (4 files, +78/-2). I read them against the unchanged code they interact with: `SubmissionState::{wait,prepare,exportAccess,seed}` and `SameStream` (`python/mod_cvcuda/nvcv/Submission.cpp`), `AllocationSubmissionState`, `StreamHandleOwner` (`Stream.hpp:41-95`, `Stream.cpp:90-112`), the seed callers (`Tensor.cpp:245-259`, `Array.cpp:158-171`, `Image.cpp:607-627`, `ExternalBuffer.cpp:950-954`), every `cudaStreamSynchronize` call in `src/` and `python/` (15 calls: `OpFindHomography.cu` x4, `OpInpaint`, `OpMinAreaRect`, `OpErase`, `OpMedianBlur`, `OpAdaptiveThreshold`, `DefaultAllocator.cpp:83` (stream 0), `Stream.cpp:1159`, `NativeResourceGuard.hpp:398`, `Image.cpp:1380`, `Resource.cpp:285`, `ResourceGuard.hpp:288`, plus 86 test files), the probe's `ObserveImageCpuCopy` gate and its test (`test_free_threading_acceptance.py:4997`), `SubmissionLocks::unlock`, and `python/build_wheels.sh`.

Hardware checks on gfx90a (MI210, `HIP_VISIBLE_DEVICES=1`, `ulimit -c 0`). I copied the fork's `CvCudaHipCompat.h` and built standalone probes with hipcc against both the image's ROCm 10.1 and `rocm[devel,device-gfx90a]==10.2.0` (whl-next, scratch venv); sources are in `agent_space/rv/{t,s,l}.cpp`. ROCm 10.2 results, 10.1 the same within noise:
- Ordering. A drain after `hipLaunchHostFunc` (300 ms sleep) waited 300.2 ms. Kernel, then host function, then kernel: `hipStreamQuery` was `hipSuccess` after the drain. On a blocking stream behind null-stream work, the drain waited for the null-stream kernel.
- Errors and the fallback. On a destroyed handle the helper and plain `hipStreamSynchronize` return the same code (0 on both; HIP does not validate the handle). On a capturing stream the helper returns 900 (`hipErrorStreamCaptureUnsupported`), and `hipStreamEndCapture` then returns 901 (the capture is invalidated), as CUDA does. `hipGetLastError` is 0 after a successful drain.
- Cross-thread enqueue. While another thread is in `hipStreamSynchronize(S)`, a kernel launch to S blocked for 2170 ms. With the helper the launch returned in 0.0 ms. So the header comment's "a launch" is now measured, beyond the event-record, memset and host-function cases in the earlier review.
- Cost per drain. On an idle stream: 0.16 us plain, 10.3 us with the helper. After a one-thread kernel: 12.5 us plain, 13.4 us with the helper. The extra ~10 us is event create, record, sync and destroy plus three queries. At the 15 sites (operator-internal syncs that follow solver or copy work, and user-visible drains) it does not matter.

Checked, no finding:
- `f0bbc5a8` (event drain). It is equivalent at all 15 library and binding calls. It waits for exactly the work enqueued before the call, including host functions and the blocking-stream dependency on the null stream. Every failure path returns an error before claiming completion. In `Image.cpu()` (`Image.cpp:1380`), a failed event create or record therefore takes the conservative "cannot prove the copies finished" branch, which retains the buffers. The event is destroyed on every path and is complete before destruction. The exceptions are detected correctly: null, `hipStreamLegacy` and `hipStreamPerThread` are compared before any query. `DefaultAllocator.cpp:83`'s `::cudaStreamSynchronize(0)` expands to a call to the global-namespace helper with a null handle, which falls back. A stream of another device falls back to `hipStreamSynchronize`, so the event never belongs to the wrong device. A capturing stream also falls back and keeps the capture error. Token-pasted identifiers such as `CUPTI_RUNTIME_TRACE_CBID_cudaStreamSynchronize_v3020` are single tokens, so the macro does not touch them.
- The probe change keeps `test_image_cpu_copy_failure_drains_pending_copy_before_unwind` meaningful. The gate fires only on the copy-failure thread, after the failing second copy, while the first copy is pending. Between that failure and the drain the thread runs only `locks.unlock()`, which makes no HIP call. So the only `hipEventSynchronize` the gate can see there is the drain itself. If the drain were removed, the thread would unwind without entering it, and the test would fail on `WaitForImageCpuCleanupSync` and `copy_done`. The fallback path (`hipStreamSynchronize`) is still traced. `kHipEventSynchronize` is configured with the other nine operations at tool initialization and enabled with the image-copy observers.
- `2ee51ccc` (seed): ordering, lifetime and device handling. The `DeviceGuard(device)` makes the handoff stream on the producer's device. `wait(next, *m_handoff)` records on the producer stream while it is alive. The handoff's `StreamHandleOwner(..., owns=true)` is copied into `m_writer` and into any `Access` exported afterwards, so replacing `m_handoff` on a device change cannot destroy a stream still referenced. The replaced owners are destroyed after the lease is released (declaration order, as in upstream's code). Recording the state-owned stream as the writer also stops a later stream that reuses the freed handle value from comparing `SameStream` equal and skipping its wait.
- The CUDA path is unchanged. `unifdef -UUSE_HIP` of `Submission.cpp` and `FreeThreadingProbe.cpp` at `1a59c862` equals `56f2e64a`. The compat header is force-included only by the HIP build (`CMakeLists.txt:50-55`). The RPATH line is inside `_cvcuda_hipify_target`, which only the `USE_HIP` branch defines.
- `1a59c862` (RPATH). `$<TARGET_FILE_DIR:hip::amdhip64>` is appended to `BUILD_RPATH` only, and is ignored on static and object targets. The wheel cannot inherit it: `build_wheels.sh:85` rewrites each library's RPATH with `patchelf --force-rpath --set-rpath`, and auditwheel repairs the result. That matches the porter's recorded wheel RPATHs, which are unchanged from `56f2e64a`.
- Commits. Titles are 61, 66 and 56 characters, and `[ROCm]` is correct on all three (every added line is HIP-only). Each has the AI disclosure and a fenced Test Plan, and none has a trailer. `jargon.py --port`: clean. `check.py commits`: ok. `git diff --check`: clean. No non-ASCII.
- The two new lessons match the evidence recorded with them.

### Finding

R1. `2ee51ccc` puts a HIP stream creation on the free-threaded import path, which costs milliseconds per newly seeded allocation (`python/mod_cvcuda/nvcv/Submission.cpp:343-357`). `seed` creates `m_handoff` with `cudaStreamCreateWithFlags` whenever the state has none on that device. The state is per allocation (`AllocationSubmissionState`, a weak registry keyed by allocation base, `Submission.cpp:54-90`). It is shared only while some wrapper holds it, so every import with a non-default producer stream (`cvcuda.as_tensor`/`as_image` of a CuPy or torch array from a stream context, via `Tensor.cpp:259`, `Array.cpp:171`, `Image.cpp:627`) of an allocation with no live wrapper creates a new stream. That stream is destroyed when the last wrapper dies. Measured on gfx90a with ROCm 10.2 (`agent_space/rv/s.cpp`): `hipStreamCreateWithFlags(NonBlocking)` 3.5-4.3 ms, `hipStreamDestroy` 1.1 ms, against 0.66 us for the event record plus stream wait that the seed otherwise needs. ROCm 10.1: 3.0-3.2 ms and 1.0 ms. A frame loop that imports a fresh (or recycled and expired) buffer per frame pays about 4.6 ms per buffer per frame. Neither upstream's CUDA build nor this port before the commit paid it. Upstream's `exportAccess` creates the same kind of stream, but only to export a per-thread writer, not on import. This cost is not measured on gfx942. The porter should measure there, along with the fix. The fix should keep what the commit gets right (no record on a dead handle, and no `SameStream` match on a reused handle value) without one stream creation per import. For example, take the handoff stream from a per-device pool of state-owned carrier streams. A carrier returns to the pool when its last owner drops, and it is reused only after `hipStreamQuery` reports it idle, so a reused carrier carries no pending wait and adds no false dependency between unrelated allocations. Then time `as_tensor` of fresh CuPy arrays imported from a non-default stream on 3.14t before and after. `test_import_retains_completion_after_external_producer_stream_is_destroyed` must still pass.

### For jeff (not a finding of this delta)

The porter's observation stands: the GIL build keeps the producer's raw handle (`Resource::seedLastStream`, `Resource.cpp:373-384`) and records on it later, so a producer that destroys its stream after the import leaves a use-after-free of the HIP stream object. My destroyed-handle probe confirms that HIP does not validate the handle. That is the same fault `2ee51ccc` fixes for 3.14t. It is upstream's code, identical on CUDA, and upstream tests the case only in free-threaded mode (`gil=0`). The 3.12 script passes 5/5 today. Whether the release line extends the fix to the GIL build is your call.

Verdict: changes-requested at `1a59c862` (R1). The drain helper, the probe change, the RPATH change and the commit messages need no further change.
## CUDA no-regression compile at 1a59c862 (job-local nvcc 12.8, 2026-12-08)
RESULT: **PASS, no regression on the CUDA path.** The release-line head `1a59c862` (`release/0.19.0.amd0`, the 3.14t fix round `2ee51ccc`, `f0bbc5a8`, `1a59c862` on top of `56f2e64a`) and the baseline `3c06df7f` (`mirror-v0.19` tip; `git ls-remote` of upstream gives the same sha for `refs/tags/v0.19.0`) both configure, compile, link and build the repaired `cvcuda_cu12-0.19.0-cp312.cp314-cp312.cp314t-manylinux_2_38_x86_64.whl` with nvcc 12.8, `-DPYTHON_VERSIONS="3.12;3.14t"` and tests on, so the free-threading probe and both binding sub-builds (`NB_FREE_THREADED` paths included) compile for CUDA. The diagnostics are the same on both trees, with no compiler warning on either. All 715 build commands (top level plus both Python sub-builds, RPATHs included) are identical. The round's files are byte-identical on the CUDA path: `Submission.cpp.o` in both sub-builds, `FreeThreadingProbe.cpp.o`, and `libcvcuda_free_threading_probe.so` as a file. All 79 CUDA objects and `libcvcuda.so.0.19.0` have identical normalized SASS. The wheels have identical METADATA, WHEEL and member list. The only host-code differences are the 12 files the `b0ee10e7` and `56f2e64a` entries explain, with the same per-file counts. Compile and link only, no GPU of any kind. Not a pipeline role: no lock, stage or platform state touched, nothing pushed to the fork, no `gh` writes. Host: the mi355 fleet host (nvcc needs no GPU).

Toolchain (all job-local). The CUDA 12.8.1 runfile `cuda_12.8.1_570.124.06_linux.run` was copied from the earlier nvcc job's download directory on this host into `<job>/dl` (md5 `e281945bf4ea42788db29457ebc1e6ae`, NVIDIA's value). It was unpacked with `sh <runfile> --extract=<job>/cudax --tmpdir=<job>/tmp` only (no install step, no `--toolkitpath`). The same 24 toolkit components as the earlier entries were merged with `cp -al` into `<job>/cuda`, with `include`/`lib64` links to `targets/x86_64-linux`. nvcc `V12.8.93`, with its own `nvdisasm`. The image's root-owned `/usr/local/cuda -> /etc/alternatives/cuda` (dated 2026-10-21, see the `56f2e64a` entry) was the same before the extract and at the end of the job. Neither build's `CMakeCache.txt` or `build.ninja` mentions `/usr/local/cuda`. No driver: `LIBRARY_PATH=<job>/cuda/lib64/stubs` for links, and `LD_LIBRARY_PATH=<job>/cv/cudastub` (`libcuda.so.1` -> the stub) for the wheel step's `nanobind.stubgen` import. gcc 13.3.0, cmake 3.31.6 and ninja 1.13.0. Python 3.12.15 and 3.14.8t (GIL disabled) came from `uv python install --no-bin 3.12 3.14t` with `UV_PYTHON_INSTALL_DIR=<job>/pythons`. Each has a venv under `$FLEET_VENV/pyenvs/build-<v>` with `nanobind==3.0.1`, numpy 2.5.5 and typing_extensions, exposed as `python3.12`/`python3.14t` wrappers in `<job>/pybin`. `python3` (used by `build_wheels.sh`) is a wrapper for the job venv's 3.11.17 with `nanobind==3.0.1`, `build` 1.5.0, `auditwheel` 6.8.2, `patchelf` 0.19.3, setuptools 79 and `wheel` 0.48.0. googletest v1.14.0 with gmock went into `<job>/cv/gtest`. `git lfs pull` was run in each clone for `src/nvcv/util/stubs/*_stub.so`. Trees: `<job>/cv/head` detached at `1a59c862a06b0cf27182c6ca1ad9195cbd9e3d25` and `<job>/cv/base` detached at `3c06df7feb75510c3e4a80dfd6da30b8fbed0dd6`. Neither has modified tracked files. timeit ran with `MOAT_PYTHON` set to a wrapper for `/opt/python-3.11-venv/bin/python3`, because the build environment unsets `PYTHONPATH`.

Commands. Both trees used the same commands, the `56f2e64a` recipe unchanged: sm_80 only, 32 jobs per tree, both trees concurrently.
```
unset PYTHONPATH VIRTUAL_ENV
export PATH=<job>/pybin:<job>/venv/bin:<job>/cuda/bin:/usr/bin:/bin
export CUDAToolkit_ROOT=<job>/cuda CUDACXX=<job>/cuda/bin/nvcc CMAKE_PREFIX_PATH=<job>/cv/gtest GTEST_ROOT=<job>/cv/gtest
export LIBRARY_PATH=<job>/cuda/lib64/stubs LD_LIBRARY_PATH=<job>/cv/cudastub CCACHE_DISABLE=1 TMPDIR=<job>/tmp
cmake -S <tree> -B <tree>/build-cuda -G Ninja -DUSE_HIP=OFF -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CUDA_COMPILER=<job>/cuda/bin/nvcc -DCUDAToolkit_ROOT=<job>/cuda \
  -DCMAKE_PREFIX_PATH=<job>/cv/gtest -DGTest_DIR=<job>/cv/gtest/lib/cmake/GTest \
  -DBUILD_PYTHON=ON "-DPYTHON_VERSIONS=3.12;3.14t" -DBUILD_TESTS=ON -DBUILD_TESTS_CPP=ON -DBUILD_TESTS_PYTHON=ON \
  -DBUILD_TESTS_WHEELS=OFF -DBUILD_BENCH=OFF -DBUILD_DOCS=OFF -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DPUBLIC_API_COMPILERS= -DCVCUDA_BUILD_JOBS=32
MOAT_PYTHON=<wrapper> utils/timeit.sh CV-CUDA-0.19 cuda-compile -- cmake --build <tree>/build-cuda -j32 -- -k 0
```

Results:
- Configure: rc=0 on both. The log differences are line numbers only. The `ConfigCompiler.cmake` "gcc-11 not found" warnings are `:114` included from `CMakeLists.txt:214` on head and `:108` from `:110` on base. The `BuildPython.cmake` dev warnings are `268/282/289/302` vs `202/216/223/236`, included from `:268` vs `:145`. The head's top-level include lines moved by +5 from `56f2e64a` (`209`/`263`), which is `1a59c862`'s RPATH block. Upstream's "Manually-specified variables were not used by the project: USE_HIP" appears on the base only, as expected.
- Build, first attempt: rc=1 on both, identically. All 437 compile and link steps passed (219 s head, 221 s base), and only the last step, `wheel.util`, failed: `build_wheels.sh` retags the wheel with `python3 -m wheel tags`, and the fresh job venv had no `wheel` package (`No module named wheel`). Environment, not the port: the same failure on both trees. `wheel==0.48.0` (the version the earlier job's venv had) was installed into the job venv. The same command re-run on each tree finished the remaining wheel steps, rc=0, 11 steps, 7 s each. Both repaired wheels: `Python Tag: cp312.cp314`, `ABI Tag: cp312.cp314t`.
- Diagnostics: `grep -iE 'warning|error'` over each tree's two build logs, with paths normalized and ninja progress lines dropped, gives the same 15 lines on both. They are the two `CMake Warning (dev) at CMakeLists.txt:24 (find_package)` sub-configure warnings with their CMP0144 text, the setuptools `license`/`install_requires` overwrite lines, and the first attempt's `ninja: build stopped`. **No compiler warning on either tree.**
- Build graph and flags: `ninja -t commands all` for the top level and both Python sub-builds (`python3.12/build`, `python3.14t/build`), with the tree path normalized and depfile/output arguments dropped: all 715 commands are identical. That includes every link line's `-rpath`, so `1a59c862`'s `BUILD_RPATH` property (inside `if(USE_HIP)`) adds nothing to the CUDA build, and the probe's compile and its link against `CUDA::cudart CUDA::cupti`. `ninja -t deps` lists no `cmake/hip/` header for any compile, so `f0bbc5a8`'s `CvCudaHipCompat.h` change is not seen by the CUDA build.
- This round's files on the CUDA path: the `Submission.cpp.o` (`2ee51ccc`, `#ifdef USE_HIP`), `Stream.cpp.o` and `Image.cpp.o` objects of both the 3.12 and the 3.14t sub-builds, `cvcuda_util/Stream.cpp.o`, and `FreeThreadingProbe.cpp.o` (`f0bbc5a8`, `#if defined(USE_HIP)`) have identical `.text*`/`.rodata*` to the baseline. `lib/libcvcuda_free_threading_probe.so` is byte-identical as a file.
- Device code: `cuobjdump -sass` (12.8, with its own `nvdisasm`) was run on all 79 `.cu.o` and on the linked `libcvcuda.so.0.19.0`, normalizing the path-derived `_GLOBAL__N__`, `_cu_<hash>`, `__nv_static_` and `_INTERNAL_` name parts: **80 identical, 0 different, 0 unmatched**. That is 25,585,727 SASS lines across the objects, and 29,168,892 lines and 19,383 functions in the library, the same counts as at `56f2e64a`. The wheel's `cvcuda_cu12.libs/libcvcuda-<hash>.so.0.19.0` also has identical normalized SASS on both (29,168,892 lines).
- Host objects: `.text*`, `.rodata*` and `.nv_fatbin` of all 745 `.o` files (both Python sub-builds included) were compared directly from the ELF sections, with the tree path and the path-derived name parts normalized. 675 are identical. 58 `cvcuda_priv` `.cu.o` differ only in raw `.nv_fatbin` bytes (the path-derived module hash; the SASS above is what compares). 12 differ in host code. They are exactly the 12 of the `b0ee10e7` and `56f2e64a` entries, with the same changed-instruction counts (`objdump -d`): `OpFindHomography.cu.o` 2, `TestOpFindHomography.cpp.o` 101, `TestOpMedianBlur.cpp.o` 240, `TestOpMerge.cpp.o` 2, `TestOpPosterize.cpp.o` 99, `TestOpSolarize.cpp.o` 80, `TestOpSplit.cpp.o` 2, `DeviceFullTensorWrap.cu.o` 32, `DeviceTensorWrap.cu.o` 128 and `TestCheckError.cpp.o` 1. Each has the same instruction count on both trees, and 0 differences remain once immediates and addresses are normalized (`__LINE__` shifts from HIP-only blocks). `TestMathOps.cpp.o` (51,850 vs 51,854 instructions) keeps the documented residue from the development line's `346c50e7`. `TestTypeTraits.cpp.o` (70,379 on both) differs after normalization only by one 49-instruction function placed elsewhere in `.text`; the sorted normalized instruction lists are identical. `git diff --stat 56f2e64a 1a59c862` touches only `CMakeLists.txt`, `cmake/hip/CvCudaHipCompat.h`, `python/mod_cvcuda/nvcv/Submission.cpp` and `tests/cvcuda/free_threading_probe/FreeThreadingProbe.cpp`, so none of these 12 sources moved since the `b0ee10e7` analysis.
- Outputs: the same 14 binaries in `bin/`. `libcvcuda.so.0.19.0` exports the same 217 dynamic symbols with the same NEEDED/RUNPATH (path-normalized). `libnvcv_types.so.0.19.0` (213 exports) is byte-identical. `cvcuda-config.cmake`, `cvcuda-config-version.cmake`, `nvcv_types-config.cmake`, `nvcv_types-config-version.cmake` and `nvcv_types-config-release.cmake` are byte-identical.
- Wheel: the same name on both. `METADATA` (`Name: cvcuda-cu12`, `Version: 0.19.0`, upstream's classifiers 3.10-3.14 and NVIDIA CUDA 12, `Requires-Python: >=3.10, <3.15`) and `WHEEL` (the four cross tags `cp312/cp314 x cp312/cp314t`) are byte-identical. Both have the same 22 members with the same sizes and the same `RECORD` names and sizes, except auditwheel's content hash in `cvcuda_cu12.libs/libcvcuda-<hash>.so.0.19.0` (`67c47688` head, `a4eb4cb2` base), which follows the path-derived fatbin bytes and the `__LINE__` immediates. Only four members differ in bytes. `_cvcuda.cpython-312-...so` and `_cvcuda.cpython-314t-...so` have identical `.text`, `.rodata` and `.data.rel.ro` (path-normalized) and identical NEEDED/RUNPATH (hash-normalized). `RECORD` differs only by those hashes, and the hashed `libcvcuda` has identical SASS. Wheel sizes are 52,452,422 bytes (head, sha256 `6e3b98c0...`) and 52,455,212 bytes (base, sha256 `afc128b0...`), both job-local and unpublished.

No port regression, so no fix is proposed. Scratch: `<job>/cv/scripts/{build.sh,sass.sh,cmp.py,immcheck.sh,moatpy}`, logs `<job>/cv/{head,base}.{configure,build1,build}.log`, SASS dumps `<job>/cv/sass-{head,base}`, unpacked wheels `<job>/cv/whl-{head,base}` (job directory, not committed). The four `cuda-compile` lines this job added to `stats.jsonl` are the two first attempts (exit 1, wheel step) and the two wheel-step re-runs.

## Porting 2026-12-09 (porter, linux-gfx942): review R1 (handoff stream per import)

WHY: review R1 at `1a59c862`: `2ee51ccc` created a HIP stream on every free-threaded import of an allocation with no live wrapper. `set-state CV-CUDA-0.19 linux-gfx942 porting` took the lock (released by linux-gfx90a; no holder).

Host: MI300X (gfx942), `HIP_VISIBLE_DEVICES=5` (dispatcher pin), `ulimit -c 0`, one GPU process at a time. Environment reused read-only from the finished r5 job directory on this host (its `rocm[libraries,devel,device-gfx942]==10.2.0` job venv as `ROCM_PATH`, googletest prefix, `uv` interpreters, the `run-3.12`/`run-3.14t` test venvs with the cp312 release CuPy and the source-built cp314t CuPy, and its gfx942 `build-base` (`56f2e64a`) and `build-it` (`1a59c862`) trees as the before builds). Nothing was written there. Fresh fork clone here (`GIT_LFS_SKIP_SMUDGE=1`, lfs pre-push removed, `protect-fork`). clang-format 14.0.6 (the repo's pre-commit pin) into `$FLEET_VENV`.

### Measurements behind the design (gfx942, ROCm 10.2, standalone hipcc probes)
- `hipStreamCreateWithFlags(NonBlocking)` 3250 us, `hipStreamDestroy` 1336 us, `hipStreamQuery` on an idle stream 0.19 us, record plus wait on one stream 0.43 us.
- **`hipStreamDestroy` blocks the host until the stream's queued work completes**: destroying a stream that waits on an event behind a 2 s kernel took 1965 ms (CUDA's destroy returns at once). So at `1a59c862`, dropping the last wrapper of an import whose producer was still running stalled the thread that ran the deferred release: in CV-CUDA (`agent/where.py`) the next unrelated `as_tensor` took 2988 ms (at `56f2e64a` 0.1 ms). The review's per-import cost was the smaller half of the problem.
- `hipStreamQuery` on a busy stream returns 600 (`hipErrorNotReady`) and leaves no last error (`hipPeekAtLastError`/`hipGetLastError` 0), so the pool needs no error cleanup.

### Commit `ac289ad0` `[ROCm] Reuse idle handoff streams for imported producers`
`python/mod_cvcuda/nvcv/Submission.cpp` (`USE_HIP` only) adds `HandoffPool`, a per-device pool of state-owned handoff streams; `seed` takes `m_handoff` from it instead of creating a stream. The pool stores `shared_ptr<StreamHandleOwner>`s that own their streams (`owns=true`, so `retainsHandleLifetime()` is unchanged) and hands out an aliasing `shared_ptr<const StreamHandleOwner>` whose deleter returns the owner to the pool. Acquire takes the first free stream for which `hipStreamQuery` is `hipSuccess`, otherwise creates one. Release keeps the stream unless the device already has 64 free streams and the released one is idle, in which case the owner destroys it, so a release never waits on GPU work. Kept from `2ee51ccc`: nothing records on the producer handle after the import (the seed's `wait` still runs while it is alive), and the writer is a state-owned stream that stays alive in the pool, so no new stream can take its handle value and `SameStream` cannot match a reused value. A stream referenced by a state or an exported view is never in the pool, so it is never shared between allocations; the idle check means a reused stream carries no pending wait (no false dependency). `cmake/hip/CvCudaHipCompat.h` gains `#define cudaStreamQuery hipStreamQuery`. `exportAccess`'s per-thread handoff creation (upstream's code) is unchanged.

Considered and not taken: one shared carrier per device (every import would order behind every other import's producer); an event-only writer (would need `exportAccess`, `prepare` and `isOrderedOn` to handle a writer with no live stream, since `tensor.cuda()` advertises the writer stream).

CUDA path: `unifdef -UUSE_HIP` of `Submission.cpp` equals `1a59c862` (the `<deque>` include sits inside `#ifdef USE_HIP`); the compat header is read only by the HIP build. The primary runs the nvcc compile check.

### Build
`CVCUDA_BUILD_JOBS=96 utils/timeit.sh CV-CUDA-0.19 compile -- <src>/build.sh release <job>/build-it -DUSE_HIP=1 -DCMAKE_HIP_ARCHITECTURES=gfx942 -DCMAKE_PREFIX_PATH="$ROCM_PATH;<deps>/prefix" -DPYTHON_VERSIONS="3.12;3.14t"`: rc=0. (The first attempt failed in `Submission.cpp` on the missing `cudaStreamQuery` mapping, hence the compat line.) The tests below ran on the build before the last edit, which only moved the `<deque>` include under `USE_HIP` and a blank line inside the block; after rebuilding, the 3.14t `Submission.cpp.o` differs from the tested one only in immediates (`objdump -d` with immediates and addresses normalized: 0 differing lines; `__LINE__` shifts), and the free-threading file, the timing and the smoke test were rerun on the final build (results below match). The documented all-targets release build was not rerun for this binding-only delta (last done at `1a59c862`, 449/449).

### Timing (3.14t, `agent/bench_import.py`: per import a new `cp.cuda.Stream(non_blocking=True)`, `cp.full` on it, `cvcuda.as_tensor` timed inside the stream context, then the wrapper dropped; median of 300 after 10 warm-ups)
| build | `as_tensor` median | import + `flip_into` enqueue (`agent/bench_e2e.py`) |
|---|---|---|
| `56f2e64a` (raw handle, crashes if the producer stream is destroyed) | 17.5 us | 47.2 us |
| `1a59c862` (stream per import) | 3403-3507 us | 3587 us |
| `ac289ad0` | 36.3-40.8 us | 58.7-65.7 us |

3.12 (GIL; the free-threaded seed is not compiled): 13.7 us at `1a59c862`, 14.1 us at `ac289ad0`. The remaining ~20 us over `56f2e64a` is the work the fix needs at import, measured standalone: event record on the fresh producer stream 2.6 us, cross-stream wait 6.7 us, query of the handoff stream 3.4 us, plus the state's event creation (at `56f2e64a` the first consumer paid the event creation and record instead). Busy-stream check (`agent/pool_check.py`: import on a stream running a 3 s `wall_clock64` spin kernel, drop it, import an unrelated buffer from an idle stream and consume it): `ac289ad0` 5.5 ms from the drop to the unrelated consumer's completion while the spin still runs, and re-importing the busy allocation still waits 2917 ms for it; `1a59c862` 3005 ms (the destroy stall).

### Tests (`build-it`, `LD_LIBRARY_PATH` unset)
```
# free-threading file, 3.14t, probe preloaded
PYTHONPATH=<job>/build-it/python3 CVCUDA_FREE_THREADING_PROBE=<job>/build-it/lib/libcvcuda_free_threading_probe.so NVCV_LEAK_DETECTION=abort \
  utils/timeit.sh CV-CUDA-0.19 test -- python3.14t -X faulthandler -m pytest -q -rfEs -p no:cacheprovider <src>/tests/cvcuda/python/test_free_threading_acceptance.py
    # 120 passed, 3 skipped (two GPUs), 263 s; on the final build 120 passed, 3 skipped, 258 s
    # test_import_retains_completion_after_external_producer_stream_is_destroyed: passed (also alone on the final build)
# 3.14t whole suite
env -u PYTHONPATH -u LD_LIBRARY_PATH PATH=<testbin-3.14t>:/usr/local/bin:/usr/bin:/bin NVCV_LEAK_DETECTION=abort \
  utils/timeit.sh CV-CUDA-0.19 test -- bash <job>/build-it/bin/cvcuda_test_python <src>/tests/cvcuda/python -rfEs -o faulthandler_timeout=900 \
  --deselect projects/CV-CUDA-0.19/src/tests/cvcuda/python/test_multi_threading.py::test_parallel_resource_submit
    # 13467 passed, 347 skipped, 1 deselected, 0 failed, 479 s (the 1a59c862 result exactly)
# 3.12 whole suite
env -u PYTHONPATH -u LD_LIBRARY_PATH PATH=<testbin-3.12>:/usr/local/bin:/usr/bin:/bin NVCV_LEAK_DETECTION=abort \
  utils/timeit.sh CV-CUDA-0.19 test -- bash <job>/build-it/bin/run_tests.sh cvcuda,python
    # 13365 passed, 450 skipped, 0 failed, 225 s (the 1a59c862 result exactly)
NVCV_LEAK_DETECTION=abort utils/timeit.sh CV-CUDA-0.19 test -- <job>/build-it/bin/cvcuda_test_system_smoke   # 14/14 passed (also on the final build)
```
`test_parallel_resource_submit` deselected for the 384-thread count on this host, as in the last two rounds (it never imports with a producer stream).

### Gates
`jargon.py --port CV-CUDA-0.19`: clean. `check.py commits`: ok. `prose.py` on the body: clean. `git diff --check 1a59c862..HEAD`: clean, no non-ASCII. Title 56 characters, `[ROCm]` (HIP-only lines), AI disclosure, fenced Test Plan, no trailer. clang-format 14.0.6: the new code is clean apart from the unindented `#ifdef USE_HIP` lines, which match the port's existing block in this file. Integrity: `git -C projects/CV-CUDA-0.19/src status --porcelain --untracked-files=no` empty. Pushed `1a59c862..ac289ad0` to `release/0.19.0.amd0` (plain push); `advance-head CV-CUDA-0.19 ac289ad029cb70c0355c795841b8caae5a77d59d`. Still owed: the CUDA compile check (primary), the reviewer, and revalidation on gfx90a and gfx1100.

## Lesson for cuda-to-rocm: hipStreamDestroy waits for the stream's queued work

Reference file: `faults-memory-streams.md`. `cudaStreamDestroy` returns at once and releases the stream once its queued work completes; `hipStreamDestroy` (ROCm 10.2, gfx942) blocks the calling thread until that work completes, including a pending `hipStreamWaitEvent` on another stream's work (1965 ms for a stream waiting behind a 2 s kernel). Code that creates a short-lived helper stream per object and destroys it in the object's destructor therefore stalls whichever thread drops the object, for as long as the work it waited on still runs, on top of the milliseconds that creating (about 3.3 ms) and destroying (about 1.3 ms) a HIP stream cost. Pool such streams instead, reuse one only when `hipStreamQuery` returns `hipSuccess` (a busy query returns `hipErrorNotReady` and sets no last error), and destroy only idle ones. (CV-CUDA free-threaded import handoff stream, gfx942.)

## Review 2026-12-09 (reviewer, linux-gfx90a): R1 delta 1a59c862..ac289ad0

Scope: `release/0.19.0.amd0`, `ac289ad0` (2 files, +70/-13), read against `SubmissionState::{wait,prepare,seed,exportAccess}`, `SameStream`, `m_lastReader`, `StreamHandleOwner` (`Stream.hpp`, `Stream.cpp:90-130`) and the three export consumers (`ExternalBuffer.cpp:1087`, `Resource.cpp:411`, `Main.cpp:404`).

Hardware checks on gfx90a (MI210, `HIP_VISIBLE_DEVICES=1`, `ulimit -c 0`), ROCm 10.2 (`rocm[devel,device-gfx90a]==10.2.0`, the earlier review's scratch venv, read only) and the image's ROCm 10.1, which gave the same results within noise. `agent_space/rv5/pool.cpp` compiles `HandoffPool` copied verbatim from the fork with an awk extract (only the capture changed, see R1) against a minimal `StreamHandleOwner` that destroys its stream, and counts creates and destroys:
- Idle check. A stream waiting on an event behind a 1 s kernel queries 600 (`hipErrorNotReady`), still 600 after the event is destroyed (the order `~SubmissionState` uses: events first, then the members holding the lease), and idle after 1000 ms. Reusing it afterwards succeeds and `hipGetLastError` is 0. So a reused stream carries no wait, and an event destroyed under a pending wait does not poison the pooled stream.
- Re-timed import (R1). Median of 300, per import a new producer stream: the seed path costs 3543 us at `1a59c862` (create + record + wait) and 14.9 us with the pool (query + record + wait, including the first record on the fresh producer stream). Dropping the last owner costs 1019 us at `1a59c862` (`hipStreamDestroy`) and 0.4 us with the pool. ROCm 10.1: 3549/1042 against 14.5/0.5 us. This is the binding's handoff path in isolation. I did not time `cvcuda.as_tensor` itself here because this host has no 3.14t CuPy build; the porter's end-to-end gfx942 numbers (3403-3507 us to 36-41 us) agree in size.
- Busy drop. Dropping a lease whose stream waits behind a 2 s kernel returns in 0.00 ms and the stream goes back to the pool. The next 70 acquires never return it while it is busy; each one creates a new stream. Same file `d.cpp`: `hipStreamDestroy` of a stream waiting behind, or running, a 2 s kernel blocks 2000 ms on both ROCm versions, which reproduces the porter's lesson on gfx90a.
- Cap. Dropping 200 idle leases destroys 136 and keeps 64. Dropping 100 leases while their streams are busy destroys none (0.43 ms in total), and once they are idle 100 acquires create nothing new.
- Free threading. 32 threads x 2000 acquire/enqueue/copy/release iterations on one device: no stream was leased to two holders at once (tracked under a separate mutex), 0 HIP errors, 3-5 streams created, 445 ms. At exit the pool's 64 streams are still alive and the process exits 0.

Checked, no finding:
- R1 is resolved. Import no longer creates or destroys a stream in steady state, and the drop never waits for GPU work.
- The two properties `2ee51ccc` got right still hold. `seed` still calls `wait(next, *m_handoff)` while the producer handle is alive and then records the pooled stream as the writer, so nothing records on the producer handle later. A stream with a live lease is never in the pool, and a pooled stream is never destroyed while any `Access` holds it, so no new stream can take a handle value that some `Access` still compares in `SameStream`. Only idle streams with no owner are destroyed past the cap. The pooled `StreamHandleOwner` object is reused across allocations, so `m_lastReader` and `adoptOwner` may later see the same pointer again. Equal pointers then name the same live HIP stream, whose queue order already contains the earlier wait, so the reader fast path stays correct.
- Locking. `m_mutex` is a leaf lock. No Python runs and no lease is destroyed under it: `erase` destroys only a moved-from pointer, and in `release` the owner (a by-value parameter) is destroyed after the `lock_guard`, so `hipStreamDestroy` runs outside the lock. The deleter cannot re-enter the lock from `Acquire`. `std::mutex` instead of `ft_mutex` is safe because the critical section makes no Python call and cannot block for long. The function-local static is initialized thread-safely and deliberately leaked, so a lease dropped during interpreter teardown still has a pool. A failed control-block allocation calls the deleter, which returns the stream.
- Devices. `Acquire` runs under `seed`'s `DeviceGuard(device)`, so a new stream is created on the producer's device, and the pool is keyed by device. `release` may run on any thread with any current device. `hipStreamQuery` and `hipStreamDestroy` act on the stream's own device (it is never a null or per-thread handle here), as the destroy at `1a59c862` already did from arbitrary threads. Not exercised across two GPUs because this job is pinned to one.
- The CUDA path is unchanged. `unifdef -UUSE_HIP` of `Submission.cpp` gives identical output at `1a59c862` and `ac289ad0`; `<deque>` is inside `#ifdef USE_HIP`. The `cudaStreamQuery` mapping is in the compat header that only the HIP build force-includes.
- Commit: the title is 56 characters, and `[ROCm]` is correct because every added line is HIP-only. It has the AI disclosure and a fenced Test Plan, and no trailer or non-ASCII. `jargon.py --port`: clean. `check.py commits`: ok. `prose.py` on the body: clean. `git diff --check`: clean.
- The new lesson (`hipStreamDestroy` waits for queued work) matches the evidence, and it also holds on gfx90a with ROCm 10.1 and 10.2 (above).

### Findings

R1. The deleter lambda captures a variable with static storage duration, which is ill-formed C++ (`python/mod_cvcuda/nvcv/Submission.cpp:97`, `[pool, device, owner]`; `pool` is the function-local `static auto *pool` at `:65`). A lambda capture must name a variable with automatic storage. g++ accepts it with an on-by-default warning, so the documented `build.sh` (which selects g++) built and the porter's tests ran. clang rejects it, and so does g++ with the project's own `-DWARNINGS_AS_ERRORS=ON`. Reproduced on the verbatim fork code (`agent_space/rv5/host.cpp` including `orig.inc` extracted from `ac289ad0`). g++ 13.3.0: `warning: capture of variable 'pool' with non-automatic storage duration` (2 errors with `-Werror`). ROCm 10.1 `amdclang++`: `error: 'pool' cannot be captured because it does not have automatic storage duration`. Fix: capture `[device, owner]` and keep `pool->release(...)` in the body; the static is visible without capture. Behavior is unchanged: the probes above ran with exactly that change.

R2 (commit message only, fold into the fix commit's wording). The body says "The pool keeps at most 64 streams per device". `release` (`Submission.cpp:112-113`) keeps a busy stream whatever the pool size, and nothing trims the pool later, so the pool can exceed 64 and stays at its peak (measured: 100 busy releases kept, none destroyed). That bound is reasonable, since it is the peak of streams in flight, and needs no code change. The text should say what the code does: a released stream is destroyed only when the device already holds 64 free streams and the released one is idle.

Verdict: changes-requested at `ac289ad0` (R1, with R2 in the same round). The pool design, its thread safety, device handling, cap behavior and the CUDA path need no further change. The re-review is the one-line capture fix plus the commit text.
## CUDA no-regression compile at ac289ad0 (job-local nvcc 12.8, 2026-12-08)
RESULT: **PASS, no regression on the CUDA path.** The release-line head `ac289ad0` (`release/0.19.0.amd0`, review R1 round `[ROCm] Reuse idle handoff streams for imported producers` on top of `1a59c862`) and the baseline `3c06df7f` (`mirror-v0.19` tip; `git ls-remote` of upstream gives the same sha for `refs/tags/v0.19.0`) both configure, compile, link and build the repaired `cvcuda_cu12-0.19.0-cp312.cp314-cp312.cp314t-manylinux_2_38_x86_64.whl` with nvcc 12.8, `-DPYTHON_VERSIONS="3.12;3.14t"` and tests on, so the free-threading probe and both binding sub-builds (`NB_FREE_THREADED` paths included) compile for CUDA. Both trees give the same diagnostics, and neither has a compiler warning. All 712 build commands are identical. The round's files are byte-identical on the CUDA path: `Submission.cpp.o` in both sub-builds, `FreeThreadingProbe.cpp.o`, and `libcvcuda_free_threading_probe.so` as a file. All 79 CUDA objects and `libcvcuda.so.0.19.0` have identical normalized SASS. The wheels have identical METADATA, WHEEL and member list. The only host-code differences are the same 12 files the `b0ee10e7`, `56f2e64a` and `1a59c862` entries explain, with the same per-file counts. Compile and link only, no GPU of any kind. Not a pipeline role: no lock, stage or platform state touched, nothing pushed to the fork, no `gh` writes. Host: the mi355 fleet host (nvcc needs no GPU).

Source check first: `unifdef -UUSE_HIP python/mod_cvcuda/nvcv/Submission.cpp` at `ac289ad0` is textually identical to the same at `1a59c862` and at `3c06df7f`. `HandoffPool`, the `<deque>` include and the `seed` change all sit inside `#ifdef USE_HIP`. The other file of the round, `cmake/hip/CvCudaHipCompat.h` (`#define cudaStreamQuery hipStreamQuery`), is read only by the HIP build; `ninja -t deps` lists no `cmake/hip/` header for any compile of either CUDA tree.

Toolchain (all job-local). The CUDA 12.8.1 runfile `cuda_12.8.1_570.124.06_linux.run` was copied from the earlier nvcc job's download directory on this host into `<job>/dl` (md5 `e281945bf4ea42788db29457ebc1e6ae`, NVIDIA's value). It was unpacked with `sh <runfile> --extract=<job>/cudax --tmpdir=<job>/tmp` only (no install step, no `--toolkitpath`). 25 toolkit components were merged with `cp -al` into `<job>/cuda` (every `cuda_*` and `lib*` tree except `cuda_documentation`, `cuda_demo_suite`, `cuda_gdb`, `cuda_nsight`, `cuda_nvvp`, `cuda_sandbox_dev`), with `include`/`lib64` links to `targets/x86_64-linux`. nvcc `V12.8.93`, with its own `cuobjdump`/`nvdisasm`. The image's root-owned `/usr/local/cuda -> /etc/alternatives/cuda -> /usr/local/cuda-12.8` (dated 2026-10-21) was the same before the extract and at the end of the job, and `/usr/local` gained nothing. (`/usr/local` itself is writable by the job user on this image, which is why extract mode matters here.) Neither build's `CMakeCache.txt` or `build.ninja` mentions `/usr/local/cuda`. No driver: `LIBRARY_PATH=<job>/cuda/lib64/stubs` for links, and `LD_LIBRARY_PATH=<job>/cv/cudastub` (`libcuda.so.1` -> the stub) for the wheel step's `nanobind.stubgen` import. gcc 13.3.0, cmake 3.31.6 and ninja 1.13.0. Python 3.12.15 and 3.14.8t (GIL disabled) came from `uv python install --no-bin 3.12 3.14t` with `UV_PYTHON_INSTALL_DIR=<job>/pythons`. Each has a venv under `$FLEET_VENV/pyenvs/build-<v>` with `nanobind==3.0.1`, numpy 2.5.5 and typing_extensions, exposed as `python3.12`/`python3.14t` wrappers in `<job>/pybin`. `python3` (used by `build_wheels.sh`) is a wrapper for the job venv's 3.11.17 with `nanobind==3.0.1`, `build` 1.5.0, `auditwheel` 6.8.2, `patchelf` 0.19.3, setuptools 79.0.1 and `wheel` 0.48.0 (installed up front this time, so the wheel step did not fail as in the `1a59c862` entry's first attempt). googletest v1.14.0 with gmock went into `<job>/cv/gtest`. `git lfs pull` was run in each clone for `src/nvcv/util/stubs/*_stub.so`. Trees: `<job>/cv/head` detached at `ac289ad029cb70c0355c795841b8caae5a77d59d` and `<job>/cv/base` detached at `3c06df7feb75510c3e4a80dfd6da30b8fbed0dd6`. Neither has modified tracked files. timeit ran with `MOAT_PYTHON` set to a wrapper for `/opt/python-3.11-venv/bin/python3`.

Commands. Both trees used the same commands, the `56f2e64a` recipe unchanged: sm_80 only, 32 jobs per tree, both trees concurrently.
```
unset PYTHONPATH VIRTUAL_ENV
export PATH=<job>/pybin:<job>/venv/bin:<job>/cuda/bin:/usr/bin:/bin
export CUDAToolkit_ROOT=<job>/cuda CUDACXX=<job>/cuda/bin/nvcc CMAKE_PREFIX_PATH=<job>/cv/gtest GTEST_ROOT=<job>/cv/gtest
export LIBRARY_PATH=<job>/cuda/lib64/stubs LD_LIBRARY_PATH=<job>/cv/cudastub CCACHE_DISABLE=1 TMPDIR=<job>/tmp
cmake -S <tree> -B <tree>/build-cuda -G Ninja -DUSE_HIP=OFF -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CUDA_COMPILER=<job>/cuda/bin/nvcc -DCUDAToolkit_ROOT=<job>/cuda \
  -DCMAKE_PREFIX_PATH=<job>/cv/gtest -DGTest_DIR=<job>/cv/gtest/lib/cmake/GTest \
  -DBUILD_PYTHON=ON "-DPYTHON_VERSIONS=3.12;3.14t" -DBUILD_TESTS=ON -DBUILD_TESTS_CPP=ON -DBUILD_TESTS_PYTHON=ON \
  -DBUILD_TESTS_WHEELS=OFF -DBUILD_BENCH=OFF -DBUILD_DOCS=OFF -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DPUBLIC_API_COMPILERS= -DCVCUDA_BUILD_JOBS=32
MOAT_PYTHON=<wrapper> utils/timeit.sh CV-CUDA-0.19 cuda-compile -- cmake --build <tree>/build-cuda -j32 -- -k 0
```

Results:
- Configure: rc=0 on both. The log differences are line numbers only, exactly as at `1a59c862`. The `ConfigCompiler.cmake` "gcc-11 not found" warnings are `:114` included from `CMakeLists.txt:214` on head and `:108` from `:110` on base. The `BuildPython.cmake` dev warnings are `268/282/289/302` vs `202/216/223/236`, included from `:268` vs `:145`. Upstream's "Manually-specified variables were not used by the project: USE_HIP" appears on the base only, as expected.
- Build: rc=0 on both, first attempt, 438 steps (212 s head, 213 s base), wheel step included. Both repaired wheels: `Python Tag: cp312.cp314`, `ABI Tag: cp312.cp314t`.
- Diagnostics: `grep -iE 'warning|error'` over each build log, with paths normalized and ninja progress lines dropped, gives the same 10 lines on both. They are the two `CMake Warning (dev) at CMakeLists.txt:24 (find_package)` sub-configure warnings with their CMP0144 text, plus the setuptools `install_requires`/`license` overwrite lines. **No compiler warning on either tree.**
- Build graph and flags: `ninja -t commands all` for the top level and both Python sub-builds (`python3.12/build`, `python3.14t/build`), with the tree path normalized and `-MD`/`-MF` arguments dropped: all 712 commands are identical, including the probe's compile and its link against `CUDA::cudart CUDA::cupti`.
- This round's files on the CUDA path: `Submission.cpp.o` of both the 3.12 and the 3.14t sub-builds and `FreeThreadingProbe.cpp.o` have identical `.text*`/`.rodata*` to the baseline. `lib/libcvcuda_free_threading_probe.so` is byte-identical as a file.
- Device code: `cuobjdump -sass` (12.8) was run on all 79 `.cu.o` and on the linked `libcvcuda.so.0.19.0`, normalizing the path-derived `_GLOBAL__N__`, `_cu_<hash>`, `__nv_static_` and `_INTERNAL_` name parts: **80 identical, 0 different, 0 unmatched**. That is 25,585,727 SASS lines across the objects, and 29,168,892 lines and 19,383 functions in the library, the same counts as at `56f2e64a` and `1a59c862`. The wheel's `cvcuda_cu12.libs/libcvcuda-<hash>.so.0.19.0` also has identical normalized SASS on both (29,168,892 lines).
- Host objects: `.text*`, `.rodata*` and `.nv_fatbin` of all 745 `.o` files (both Python sub-builds included) were compared directly from the ELF sections, with the tree path and the path-derived name parts normalized. 675 are identical. 58 `cvcuda_priv` `.cu.o` differ only in raw `.nv_fatbin` bytes (the path-derived module hash; the SASS above is what compares). 12 differ in host code, the same 12 as the earlier entries with the same changed-instruction counts (`objdump -d`): `OpFindHomography.cu.o` 2, `TestOpFindHomography.cpp.o` 101, `TestOpMedianBlur.cpp.o` 240, `TestOpMerge.cpp.o` 2, `TestOpPosterize.cpp.o` 99, `TestOpSolarize.cpp.o` 80, `TestOpSplit.cpp.o` 2, `DeviceFullTensorWrap.cu.o` 32, `DeviceTensorWrap.cu.o` 128 and `TestCheckError.cpp.o` 1. Each has the same instruction count on both trees, and 0 differences remain once immediates and addresses are normalized (`__LINE__` shifts from HIP-only blocks). `TestMathOps.cpp.o` (51,850 vs 51,854 instructions) keeps the documented residue from the development line's `346c50e7`. `TestTypeTraits.cpp.o` (70,379 on both) has identical sorted normalized instruction lists (one function placed elsewhere). `git diff --stat 1a59c862 ac289ad0` touches only `cmake/hip/CvCudaHipCompat.h` and `python/mod_cvcuda/nvcv/Submission.cpp`, so none of these 12 sources moved.
- Outputs: the same 14 binaries in `bin/`. `libcvcuda.so.0.19.0` exports the same 217 dynamic symbols. `libnvcv_types.so.0.19.0` is byte-identical. `cvcuda-config.cmake` and `cvcuda-config-version.cmake` are byte-identical.
- Wheel: the same name on both. `METADATA` (`Name: cvcuda-cu12`, `Version: 0.19.0`, `Requires-Python: >=3.10, <3.15`) and `WHEEL` (the four cross tags `cp312/cp314 x cp312/cp314t`) are byte-identical. Both have the same 22 members with the same sizes and the same `RECORD` names and sizes, except auditwheel's content hash in `cvcuda_cu12.libs/libcvcuda-<hash>.so.0.19.0` (`233b7d3d` head, `8bed6b64` base). Only four members differ in bytes: `_cvcuda.cpython-312-...so` and `_cvcuda.cpython-314t-...so` have identical `.text`, `.rodata` and `.data.rel.ro` (path-normalized) and identical NEEDED/RUNPATH (hash-normalized); `RECORD` differs only by the hashes of those three files; and the hashed `libcvcuda` has identical SASS. Wheel sizes are 52,454,945 bytes (head, sha256 `8d5a9ffc...`) and 52,450,879 bytes (base, sha256 `dec925d8...`), both job-local and unpublished.

No port regression, so no fix is proposed. Scratch: `<job>/cv/scripts/{build.sh,sass.sh,cmp.py,immcheck.sh,moatpy}`, logs `<job>/cv/{head,base}.{configure,build}.log`, `cmp.out`, SASS dumps `<job>/cv/sass-{head,base}`, unpacked wheels `<job>/cv/whl-{head,base}` (job directory, not committed). The two `cuda-compile` lines this job added to `stats.jsonl` are the two builds.

## Porting 2026-12-09 (porter, linux-gfx942): review R1 and R2 at `ac289ad0`

WHY: review of `1a59c862..ac289ad0` (changes-requested): R1, the `HandoffPool` deleter captured the function-local static `pool`; R2, `ac289ad0`'s body misdescribed the pool cap. `set-state CV-CUDA-0.19 linux-gfx942 porting` took the lock (released by linux-gfx90a; no holder). `ac289ad0` not amended or rewritten.

Host: MI300X (gfx942), `HIP_VISIBLE_DEVICES=5` (dispatcher pin, `amd-smi process` idle at start), `ulimit -c 0`, one GPU process at a time. Toolchain and test venvs reused read-only from the finished r5 job directory exactly as in the round above (its `rocm[libraries,devel,device-gfx942]==10.2.0` venv as `ROCM_PATH`, googletest prefix, `pybin`, `testbin-3.12`/`testbin-3.14t`); nothing written there. Fresh fork clone in this job (`GIT_LFS_SKIP_SMUDGE=1`, lfs `pre-push` removed, `protect-fork`; a local `mirror-v0.19` branch from `origin/mirror-v0.19` so `jargon.py --port` can resolve its range).

### Commit `26b161bd` `[ROCm] Capture only automatic variables in the handoff stream deleter`
`python/mod_cvcuda/nvcv/Submission.cpp` (inside `#ifdef USE_HIP`): the lease deleter captures `[device, owner]` and still calls `pool->release(...)` in its body (the static needs no capture); the three lines re-wrapped as clang-format 14.0.6 lays them out (the file's only remaining clang-format differences are the existing unindented `#ifdef USE_HIP` lines). The body states the pool behavior as the code has it (a released stream is destroyed only when its device already holds 64 free streams and that stream is idle; a busy stream is always kept and nothing trims the pool, so it keeps its peak) and says it corrects `ac289ad0`'s description. CUDA path: `unifdef -UUSE_HIP` of `Submission.cpp` identical at `ac289ad0` and `26b161bd`, and the file is the round's only change. The primary runs the nvcc compile check.

### Build (documented command, build tree)
```
CVCUDA_BUILD_JOBS=96 utils/timeit.sh CV-CUDA-0.19 compile -- <src>/build.sh release <job>/build-it -DUSE_HIP=1 -DCMAKE_HIP_ARCHITECTURES=gfx942 \
  -DCMAKE_PREFIX_PATH="$ROCM_PATH;<r5>/deps/prefix" -DPYTHON_VERSIONS="3.12;3.14t"
# rc=0, 212 s, both repaired wheels (cp312.cp314 / cp312.cp314t tags)
```

### Compile checks of Submission.cpp (3.14t sub-build flags, `NB_FREE_THREADED`, `USE_HIP`)
`-DWARNINGS_AS_ERRORS=ON`: the python3.14t sub-build was reconfigured from the exact `cmake` command the top-level `build.ninja` runs for it, with `-DWARNINGS_AS_ERRORS=ON` (134 `-Werror` lines in its `build.ninja`), once against this clone (`<job>/build-werror-fix`) and once against a worktree at `ac289ad0` (`<job>/build-werror-ac289ad0`); then the Submission.cpp command from `ninja -t commands mod_cvcuda/CMakeFiles/cvcuda_module_python.dir/nvcv/Submission.cpp.o | tail -1` was run.
- `ac289ad0`: rc=1, g++ 13.3 `Submission.cpp:97:64: error: capture of variable 'pool' with non-automatic storage duration [-Werror]`.
- `26b161bd`: rc=0, no diagnostic.

amdclang++ (TheRock ROCm 10.2, `AMD clang version 24.0.0git`), same flags as the 3.14t compile in `build-it` (LTO flags dropped):
- Unmodified, both versions also stop on an upstream line clang rejects: `python/mod_cvcuda/include/nvcv/python/CAPI.hpp:32:8: error: template specialization requires 'template<>'` (`struct type_caster<nvcv::DataType>;`, identical on `mirror-v0.19`; g++ accepts it). With `-I` pointed at a scratch copy of `python/mod_cvcuda/include` where only that line reads `template<> struct ...`:
- `ac289ad0`: rc=1, `Submission.cpp:97:64: error: 'pool' cannot be captured because it does not have automatic storage duration` (with and without `-Werror`).
- `26b161bd`: rc=0, no diagnostic, with and without `-Werror`.

Observed, not part of this round: the HIP Python sub-build cannot complete with `-DWARNINGS_AS_ERRORS=ON` regardless of R1. Running all 128 compile commands of `build-werror-fix` directly (ignoring order) fails 5 files on `-Werror=unused-result` because `hipGetLastError` is `[[nodiscard]]` and upstream discards `cudaGetLastError()` to clear the error: `python/common/CheckError.cpp:47,56`, `src/nvcv/util/CheckError.cpp:98`, `python/mod_cvcuda/nvcv/DLPackUtils.cpp:51`, `python/mod_cvcuda/nvcv/ExternalBuffer.cpp:78,98`, `python/mod_cvcuda/include/nvcv/python/ResourceGuard.hpp:299` (via `Main.cpp`); every one is an upstream line (`git blame` commits are ancestors of `mirror-v0.19`). Two more failed only on generated `.inc` files the direct run skipped. Under ninja the build stops at the two `CheckError.cpp` objects, so `Submission.cpp` is never reached there. The top-level C++ library was not tried with `-Werror`. Not fixed here (outside the review's scope); for the reviewer or a person to rule whether the release line should build with warnings as errors.

### Tests (`build-it`, `LD_LIBRARY_PATH` unset; same commands as the round above)
```
PYTHONPATH=<job>/build-it/python3 CVCUDA_FREE_THREADING_PROBE=<job>/build-it/lib/libcvcuda_free_threading_probe.so NVCV_LEAK_DETECTION=abort \
  utils/timeit.sh CV-CUDA-0.19 test -- <r5>/testbin-3.14t/python3.14t -X faulthandler -m pytest -q -rfEs -p no:cacheprovider <src>/tests/cvcuda/python/test_free_threading_acceptance.py
    # 120 passed, 3 skipped (requires 2 GPUs), 260 s
env -u PYTHONPATH -u LD_LIBRARY_PATH PATH=<r5>/testbin-3.12:/usr/local/bin:/usr/bin:/bin NVCV_LEAK_DETECTION=abort \
  utils/timeit.sh CV-CUDA-0.19 test -- bash <job>/build-it/bin/run_tests.sh cvcuda,python
    # 13365 passed, 450 skipped, 0 failed, 204 s (the ac289ad0 result exactly)
NVCV_LEAK_DETECTION=abort utils/timeit.sh CV-CUDA-0.19 test -- <job>/build-it/bin/cvcuda_test_system_smoke   # 14/14 passed
```
The 3.14t whole suite was not rerun (not asked; the change is a capture list).

### Gates
`jargon.py --port CV-CUDA-0.19`: clean. `check.py commits`: ok. `prose.py` on the body: clean. `git diff --check ac289ad0..HEAD`: clean, no non-ASCII. Title 69 characters, `[ROCm]` (the changed lines are HIP-only), AI disclosure, fenced Test Plan, no trailer. Integrity: `git -C projects/CV-CUDA-0.19/src status --porcelain --untracked-files=no` empty. Pushed `ac289ad0..26b161bd` to `release/0.19.0.amd0` (plain push; `ls-remote` shows `26b161bd`); `advance-head CV-CUDA-0.19 26b161bdb96a5283b35c47e9398d7560e59473b0`. Still owed: the CUDA compile check (primary), the re-review, and revalidation on gfx90a and gfx1100.

## Review 2026-12-09 (reviewer, linux-gfx90a): R1/R2 delta ac289ad0..26b161bd

Scope: `release/0.19.0.amd0`, one commit `26b161bd` (`python/mod_cvcuda/nvcv/Submission.cpp`, +3/-3, inside `#ifdef USE_HIP`), plus its message. The rest of `56f2e64a..ac289ad0` passed the earlier reviews apart from R1/R2. Fresh fork clone in this job; `ls-remote` shows `26b161bd` at the branch tip.

Compile checks on this host (my own, not the porter's). The python3.14t sub-build was configured twice with `-DWARNINGS_AS_ERRORS=ON` (134 `-Werror` lines in `build.ninja`), once from this clone at `26b161bd` and once from a worktree at `ac289ad0`, with `nvcv_types_ROOT` pointing at the finished gfx90a validation build tree at `23363732`. That reuse is sound because `src/` is unchanged in `23363732..26b161bd`, and `CVCUDA_HIP_COMPAT_DIR` pointed at each checkout's own `cmake/hip`. Interpreter: uv CPython 3.14.8 free-threaded with nanobind 3.0.1 in a job venv. Then I ran the Submission.cpp command from `ninja -t commands mod_cvcuda/CMakeFiles/cvcuda_module_python.dir/nvcv/Submission.cpp.o | tail -1` (flags include `-DNB_FREE_THREADED -DUSE_HIP -Werror -std=gnu++17`):
- g++-14 (the compiler the documented build selects here): `ac289ad0` rc=1, `Submission.cpp:97:64: error: capture of variable 'pool' with non-automatic storage duration [-Werror]`; `26b161bd` rc=0, no diagnostic.
- g++ 13.3.0, same command: same results (`ac289ad0` rc=1 with the same error, `26b161bd` rc=0).
- amdclang++ (AMD clang 24.0.0git, ROCm 10.2 pip SDK), same command with `-flto=auto -fno-fat-lto-objects` dropped. Unmodified: both commits fail on the upstream line `python/mod_cvcuda/include/nvcv/python/CAPI.hpp:32:8: error: template specialization requires 'template<>'` (`struct type_caster<nvcv::DataType>;`, identical on `mirror-v0.19`; g++ accepts it). `ac289ad0` also reports `Submission.cpp:97:64: error: 'pool' cannot be captured because it does not have automatic storage duration`. With `-I` pointed at a scratch copy of `python/mod_cvcuda/include` where only line 32 reads `template<> struct ...`: `ac289ad0` rc=1 (the `pool` error, with and without `-Werror`), `26b161bd` rc=0 with 0 warnings, with and without `-Werror`.

Checked, no finding:
- R1 is resolved. The deleter captures `[device, owner]` and calls `pool->release(...)` in its body. `pool` is a function-local static, which the body can name without a capture. Behavior is identical: `release` is reached with the same arguments.
- R2 is resolved. The body states what `release` (`Submission.cpp:108-117`) does: a released stream is destroyed only when the device already holds 64 free streams and the stream is idle, a busy stream is always kept, and nothing trims the pool. It also says it corrects `ac289ad0`'s description; `ac289ad0` is not rewritten.
- Nothing else changed. `git diff --name-only ac289ad0 26b161bd` lists only `Submission.cpp`; one commit; `git diff --check` clean; the re-wrap is layout only.
- The CUDA path is byte-identical. `unifdef -UUSE_HIP` of `Submission.cpp` gives identical output at `56f2e64a`, `ac289ad0` and `26b161bd`.
- Commit: the title is 69 characters, and `[ROCm]` is correct because the changed lines are HIP-only. The message has the AI disclosure and a fenced Test Plan, and no trailer or non-ASCII. `jargon.py --port CV-CUDA-0.19`: clean. `check.py commits`: ok. `prose.py` on the body: clean. Integrity: `git status --porcelain --untracked-files=no` is empty.

Observation, not a finding for this round. `-DWARNINGS_AS_ERRORS=ON` is not the documented build (default `OFF`, `cmake/ConfigBuildTree.cmake:68`). The porter found that the HIP Python sub-build cannot complete with it on upstream lines that discard `cudaGetLastError()` (`[[nodiscard]]` `hipGetLastError`). I did not reproduce that here, and the porter's notes leave it for a person to rule. `CAPI.hpp:32` is an upstream line and only matters to a clang host build, which the documented build does not use.

Verdict: review-passed at `26b161bd`. Still owed: the CUDA compile check on the primary, and revalidation on gfx90a and gfx1100.

## NVIDIA comparison for the test_parallel_resource_submit scaling (primary, 2026-12-09)
Upstream v0.19.0 for CUDA on an H100 node with 128 CPUs (Intel Xeon Gold 6430, cpuidle intel_idle/menu with POLL, C1, C1E and C6 all enabled), CPython 3.14.10t, the same build as the earlier comparison (`agent_space/nv-cvcuda-scaling.sh`), `test_multi_threading.py::test_parallel_resource_submit` alone under `taskset -c 0-<N-1>`, two repetitions:

| threads | CUDA, H100 (rep 1 / rep 2) | ROCm gfx942 at 1a59c862 (porter) | ROCm, idle cores kept out of C2 |
|---|---|---|---|
| 8 | 1.5 s / 1.9 s | 1.5 s | 1.5 s |
| 32 | 16.4 s / 130.5 s | 23.0 s | 4.55 s |
| 64 | 1325 s / 1394 s | 152.8 s | 29.1 s |
| 128 | > 2400 s (timeout) / > 2400 s | 1463 s | 234 s |

Upstream on NVIDIA scales the same way, and worse at 64 and 128 threads on this host: the cost is the test's lock convoy (every thread's 10000 submits serialize on one tensor's submission lock) amplified by deep CPU idle states, not ROCm. The earlier 4.5 s at 32 threads came from a 32-CPU allocation. Under jeff's rule nothing here is ours to fix and nothing goes into release notes; the test simply cannot finish at a 384-thread host's `len(os.sched_getaffinity(0))` on either vendor, which is why the suite runs deselect it on such hosts.
## CUDA no-regression compile at 26b161bd (job-local nvcc 12.8, 2026-12-08)
RESULT: **PASS, no regression on the CUDA path.** The release-line head `26b161bd` (`release/0.19.0.amd0`, `[ROCm] Capture only automatic variables in the handoff stream deleter` on top of `ac289ad0`) and the baseline `3c06df7f` (`mirror-v0.19` tip; `git ls-remote` of upstream gives the same sha for `refs/tags/v0.19.0`) both configure, compile, link and build the repaired `cvcuda_cu12-0.19.0-cp312.cp314-cp312.cp314t-manylinux_2_38_x86_64.whl` with nvcc 12.8, `-DPYTHON_VERSIONS="3.12;3.14t"` and tests on, so the free-threading probe and both binding sub-builds (`NB_FREE_THREADED` paths included) compile for CUDA. Both trees give the same diagnostics, and neither has a compiler warning. All 712 build commands are identical. `Submission.cpp.o` of both sub-builds and `FreeThreadingProbe.cpp.o` have identical code sections, and `libcvcuda_free_threading_probe.so` is byte-identical. All 79 CUDA objects and `libcvcuda.so.0.19.0` have identical normalized SASS. The wheels have identical METADATA, WHEEL and member list. The only host-code differences are the same 12 files the earlier entries explain, with the same per-file counts. Compile and link only, no GPU of any kind. Not a pipeline role: no lock, stage or platform state touched, nothing pushed to the fork, no `gh` writes. Host: the mi355 fleet host (nvcc needs no GPU).

Source check first: `unifdef -UUSE_HIP python/mod_cvcuda/nvcv/Submission.cpp` gives the same text (md5 `63c692b1...`) at `3c06df7f`, `56f2e64a`, `ac289ad0` and `26b161bd`. `git diff --name-only ac289ad0 26b161bd` lists only that file; the change (capture list `[pool, device, owner]` -> `[device, owner]` plus re-wrap) is inside `#ifdef USE_HIP`.

Toolchain (all job-local, the `ac289ad0` entry's setup repeated in this job). The CUDA 12.8.1 runfile `cuda_12.8.1_570.124.06_linux.run` was hard-linked from the earlier nvcc job's download directory on this host into `<job>/dl` (md5 `e281945bf4ea42788db29457ebc1e6ae`, NVIDIA's value) and unpacked with `sh <runfile> --extract=<job>/cudax --tmpdir=<job>/tmp` only (no install step, no `--toolkitpath`). 25 components were merged with `cp -al` into `<job>/cuda` (every `cuda_*` and `lib*` tree except `cuda_documentation`, `cuda_demo_suite`, `cuda_gdb`, `cuda_nsight`, `cuda_nvvp`, `cuda_sandbox_dev`), with `include`/`lib64` links to `targets/x86_64-linux`. nvcc `V12.8.93` (`cuda_12.8.r12.8/compiler.35583870_0`), with its own `cuobjdump`. `ls -la /usr/local` was identical before the extract and at the end of the job, and `/usr/local/cuda` still resolves to the image's `/usr/local/cuda-12.8`; neither build's `CMakeCache.txt` or `build.ninja` mentions `/usr/local/cuda`. No driver: `LIBRARY_PATH=<job>/cuda/lib64/stubs`, and `LD_LIBRARY_PATH=<job>/cv/cudastub` (`libcuda.so.1` -> the stub) for the wheel step's `nanobind.stubgen` import. gcc 13.3.0, cmake 3.31.6, ninja 1.13.0. Python 3.12.15 and 3.14.8t (GIL disabled) from `uv python install --no-bin 3.12 3.14t` with `UV_PYTHON_INSTALL_DIR=<job>/pythons`, each with a venv under `$FLEET_VENV/pyenvs/build-<v>` holding `nanobind==3.0.1`, numpy 2.5.5 and typing_extensions, exposed as `python3.12`/`python3.14t` wrappers in `<job>/pybin`. `python3` (used by `build_wheels.sh`) wraps the job venv's 3.11.17 with `nanobind==3.0.1`, `build` 1.5.0, `auditwheel` 6.8.2, `patchelf` 0.19.3, setuptools 79.0.1 and `wheel` 0.48.0. googletest v1.14.0 with gmock in `<job>/cv/gtest`. `git lfs pull` in each clone for `src/nvcv/util/stubs/*_stub.so`. Trees: `<job>/cv/head` detached at `26b161bdb96a5283b35c47e9398d7560e59473b0` and `<job>/cv/base` detached at `3c06df7feb75510c3e4a80dfd6da30b8fbed0dd6`, neither with modified tracked files.

Commands: the `ac289ad0` entry's, unchanged (sm_80 only, 32 jobs per tree, both trees concurrently):
```
unset PYTHONPATH VIRTUAL_ENV
export PATH=<job>/pybin:<job>/venv/bin:<job>/cuda/bin:/usr/bin:/bin
export CUDAToolkit_ROOT=<job>/cuda CUDACXX=<job>/cuda/bin/nvcc CMAKE_PREFIX_PATH=<job>/cv/gtest GTEST_ROOT=<job>/cv/gtest
export LIBRARY_PATH=<job>/cuda/lib64/stubs LD_LIBRARY_PATH=<job>/cv/cudastub CCACHE_DISABLE=1 TMPDIR=<job>/tmp
cmake -S <tree> -B <tree>/build-cuda -G Ninja -DUSE_HIP=OFF -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CUDA_COMPILER=<job>/cuda/bin/nvcc -DCUDAToolkit_ROOT=<job>/cuda \
  -DCMAKE_PREFIX_PATH=<job>/cv/gtest -DGTest_DIR=<job>/cv/gtest/lib/cmake/GTest \
  -DBUILD_PYTHON=ON "-DPYTHON_VERSIONS=3.12;3.14t" -DBUILD_TESTS=ON -DBUILD_TESTS_CPP=ON -DBUILD_TESTS_PYTHON=ON \
  -DBUILD_TESTS_WHEELS=OFF -DBUILD_BENCH=OFF -DBUILD_DOCS=OFF -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DPUBLIC_API_COMPILERS= -DCVCUDA_BUILD_JOBS=32
MOAT_PYTHON=<wrapper> utils/timeit.sh CV-CUDA-0.19 cuda-compile -- cmake --build <tree>/build-cuda -j32 -- -k 0
```

Results:
- Configure: rc=0 on both. The log differences are line numbers only, as at `ac289ad0`: `ConfigCompiler.cmake` "gcc-11 not found" warnings at `:114` from `CMakeLists.txt:214` (head) vs `:108` from `:110` (base); `BuildPython.cmake` dev warnings at `268/282/289/302` vs `202/216/223/236`, from `:268` vs `:145`. "Manually-specified variables were not used by the project: USE_HIP" on the base only, as expected.
- Build: rc=0 on both, first attempt, 438 steps (217.7 s each), wheel step included. Both repaired wheels: `Python Tag: cp312.cp314`, `ABI Tag: cp312.cp314t`.
- Diagnostics: `grep -iE 'warning|error'` over each build log, paths normalized and ninja progress lines dropped, gives the same 10 lines on both (the two `CMake Warning (dev) at CMakeLists.txt:24 (find_package)` sub-configure warnings with their CMP0144 text, plus the setuptools `install_requires`/`license` overwrite lines). **No compiler warning on either tree.**
- Build graph and flags: `ninja -t commands all` for the top level and both Python sub-builds, tree path normalized and `-MD`/`-MF` dropped: all 712 commands identical, including the probe's compile and link.
- This round's file on the CUDA path: `Submission.cpp.o` of the 3.12 and the 3.14t sub-builds and `FreeThreadingProbe.cpp.o` have identical `.text*`/`.rodata*`. `lib/libcvcuda_free_threading_probe.so` is byte-identical.
- Device code: `cuobjdump -sass` (12.8) on all 79 `.cu.o` and on `libcvcuda.so.0.19.0`, normalizing the path-derived `_GLOBAL__N__`, `_cu_<hash>`, `__nv_static_` and `_INTERNAL_` name parts: **80 identical, 0 different, 0 unmatched**; 25,585,727 SASS lines across the objects, 29,168,892 lines and 19,383 functions in the library, the same counts as the `56f2e64a`, `1a59c862` and `ac289ad0` entries.
- Host objects (`.text*`, `.rodata*`, `.nv_fatbin` of all 745 `.o`, both sub-builds included, path and path-derived names normalized): 675 identical, 58 `cvcuda_priv` `.cu.o` differ only in raw `.nv_fatbin` bytes (path-derived module hash), 12 differ in host code: the same 12 as the earlier entries with the same changed-instruction counts (`OpFindHomography.cu.o` 2, `TestOpFindHomography.cpp.o` 101, `TestOpMedianBlur.cpp.o` 240, `TestOpMerge.cpp.o` 2, `TestOpPosterize.cpp.o` 99, `TestOpSolarize.cpp.o` 80, `TestOpSplit.cpp.o` 2, `DeviceFullTensorWrap.cu.o` 32, `DeviceTensorWrap.cu.o` 128, `TestCheckError.cpp.o` 1; each 0 after normalizing immediates and addresses, `__LINE__` shifts from HIP-only blocks). `TestMathOps.cpp.o` (51,850 vs 51,854) keeps the documented residue from the development line's `346c50e7`; `TestTypeTraits.cpp.o` (70,379 on both) has identical sorted normalized instruction lists.
- Outputs: the same 14 binaries in `bin/`; `libcvcuda.so.0.19.0` exports the same 217 dynamic symbols; `libnvcv_types.so.0.19.0`, `cvcuda-config.cmake` and `cvcuda-config-version.cmake` byte-identical.
- Wheel: same name. `METADATA` (`Name: cvcuda-cu12`, `Version: 0.19.0`, `Requires-Python: >=3.10, <3.15`) and `WHEEL` (four tags `cp312/cp314 x cp312/cp314t`) byte-identical. Same 22 members with the same sizes, apart from auditwheel's content hash in the `libcvcuda-<hash>.so.0.19.0` name (`c6220357` head, `0af0e8df` base). Four members differ in bytes: both `_cvcuda.cpython-{312,314t}-...so` have identical `.text`, `.rodata` and `.data.rel.ro` (path-normalized) and identical NEEDED/RUNPATH (hash-normalized); `RECORD` differs only in the lines of those three files; the hashed `libcvcuda` has identical normalized SASS (29,168,892 lines). Wheel sizes 52,453,192 bytes (head, sha256 `37e666ad...`) and 52,453,854 bytes (base, sha256 `031e37c8...`), job-local and unpublished.

No port regression, so no fix is proposed. Scratch (job directory, not committed): `<job>/cv/scripts/{build.sh,sass.sh,cmp.py,immcheck.sh,secs.py,moatpy}`, logs `<job>/cv/{head,base}.{configure,build}.log`, `cmp.out`, SASS dumps `<job>/cv/sass-{head,base}`, unpacked wheels `<job>/cv/whl-{head,base}`. The two `cuda-compile` lines this job added to `stats.jsonl` are the two builds.

## Validation 2026-12-09 (linux-gfx1100, revalidate, head `26b161bd` on release/0.19.0.amd0)

RESULT: **completed** at `26b161bdb96a5283b35c47e9398d7560e59473b0`. Fresh fork clone, the documented `build.sh` ROCm command for gfx1100 with `PYTHON_VERSIONS` 3.10-3.14t and tests on, every `run_tests.sh` C++ binary with `LD_LIBRARY_PATH` unset, the Python suite through the real runner for 3.12, 3.14 and 3.14t, then the release wheel (py3-none, six modules) installed in clean 3.12 and 3.14t venvs as the installation guide says and the suite run from outside the tree in plain import order. Every result matches this platform's `23363732` record and this line's gfx942 records at `1a59c862`/`26b161bd`, with one note: the cudatools copy-race family has a new member on this card, `InterpolationVarShapeWrapTest/10` (below).

Host: AMD Radeon Pro W7800 48GB (gfx1100, wave32), 64 CPUs (Threadripper PRO 5975WX), `HIP_VISIBLE_DEVICES=3` (dispatcher pin; `amd-smi process` idle on every GPU at start), every GPU run under `ulimit -c 0`, one GPU process at a time. ROCm: `rocm[libraries,devel,device-gfx1100]==10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/` into the job venv over the image's 10.1, `rocm-sdk init`, `ROCM_PATH=$(rocm-sdk path --root)` (`rocm_version.h` 10.2.0). Fork: `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/0.19.0.amd0 https://github.com/AMD-Ecosystem/CV-CUDA.git projects/CV-CUDA-0.19/src` at `26b161bd`, git-lfs `pre-push` moved aside, `protect-fork` installed, local `mirror-v0.19`. googletest v1.14.0 into `<job>/deps/prefix`. Interpreters: `uv python install --no-bin 3.10 3.12 3.13 3.14 3.14t` into `<job>/pythons` (nothing written to `~/.local/bin`), build venvs `$FLEET_VENV/pyenvs/build-3.X` with `nanobind==3.0.1`, numpy, typing_extensions, exposed as `python3.X`/`python3.14t` wrapper scripts in `<job>/pybin`; 3.11 = the job venv (`nanobind==3.0.1 numpy==2.4.6 patchelf auditwheel build wheel`). `timeit.sh` needs jsonschema, which only the fleet `PYTHONPATH` provides, so it ran with `MOAT_PYTHON=<wrapper>` setting `PYTHONPATH` for the recorder alone; the build and test commands had `PYTHONPATH` unset.

### Build (documented command, from an empty directory, `LD_LIBRARY_PATH` unset)
```
PATH=<job>/pybin:$FLEET_VENV/bin:$ROCM_PATH/bin:/usr/local/bin:/usr/bin:/bin CVCUDA_BUILD_JOBS=32 \
utils/timeit.sh CV-CUDA-0.19 compile -- <src>/build.sh release <job>/build-rel -DUSE_HIP=1 \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_PREFIX_PATH="$ROCM_PATH;<job>/deps/prefix" \
  -DPYTHON_VERSIONS="3.10;3.11;3.12;3.13;3.14;3.14t"
# rc=0, 449/449, 273 s (host ccache warm); only the known loop-unroll and nodiscard warnings
# -> build-rel/python3/repaired_wheels/cvcuda_rocm10_2-0.19.0+rocm10.2.amd0-py3-none-manylinux_2_38_x86_64.whl
#    24,132,837 bytes, sha256 6c791e2616796c7ff8419945035a7540937fc7b70bf568506c77b37a207f93de (job-local, gfx1100 only, not a release asset)
```
The wheel step's nanobind stubgen for every version ran without `LD_LIBRARY_PATH` (the J3 round needed it at `56f2e64a`; `1a59c862`'s build RPATH covers it). Wheel: six modules `_cvcuda.cpython-310` .. `-314t`, `cvcuda_rocm10_2.libs/libcvcuda-<hash>.so.0.19.0` and `libnvcv_types-<hash>.so.0.19.0`, RPATHs `$ORIGIN/../cvcuda_rocm10_2.libs` / `$ORIGIN` / none (no build-machine path), no ROCm library; METADATA `Name: cvcuda-rocm10.2`, `Version: 0.19.0+rocm10.2.amd0`, `Requires-Python: >=3.10, <3.15`, `Requires-Dist: rocm[libraries]<10.3,>=10.2`; tag `py3-none-manylinux_2_38_x86_64`. Build tree, `env -i PATH=/usr/bin:/bin ldd` on every ELF in `lib/` and `bin/`: nothing unresolved (build-tree `libcvcuda.so.0.19.0` RUNPATH starts with the SDK's `lib`).

### C++ (every `run_tests.sh` binary, each `utils/timeit.sh CV-CUDA-0.19 test -- env NVCV_LEAK_DETECTION=abort <job>/build-rel/bin/<t>`, `LD_LIBRARY_PATH` unset)
```
cvcuda_test_cuda_architecture_policy   # Ran 14 tests, OK
cvcuda_test_package_config             # Ran 2 tests, OK ($ROCM_PATH/bin on PATH)
nvcv_test_types_system                 # 2248 run: 2247 passed, 1 skipped (TensorLayoutMakeExecTests.from_range/8c2fe60e), 0 failed
nvcv_test_types_system_version_commit  # 1/1 passed
nvcv_test_types_unit                   # 700/700 passed
nvcv_test_cudatools_system             # 1188 run: 1179 passed, 9 failed
cvcuda_test_system_smoke               # 14/14 passed
cvcuda_test_system                     # 7967 run: 7930 passed, 18 skipped, 19 failed, 492 s
cvcuda_test_system_hqresize_env        # 195 run: 193 passed, 2 skipped (three sub-runs, same counts) + 1/1
cvcuda_test_unit                       # 80 run: 79 passed, 1 skipped (StreamIdTest.HandleReuse), 0 failed
```
No binary needed `LD_LIBRARY_PATH` (at `23363732` the last four failed to start without it on this host).
- cvcuda_test_system: the same 18 skips as at `23363732`. All 19 failures are copy-race members (CVCUDA/CV-CUDA#309) or the GammaContrast case, each name in an earlier record of its family: `OpColorTwistPlanarVarShape/{0,3}`, `OpPadAndStack.integer_planar_interleaved_parity`, `_/OpGammaContrast.varshape_correct_output/d1d45083`, `_/OpPadAndStackF16.correct_output/{13201701,2a17f1d7,30d50c81,74f61ec4,7e210ef2,93e396c0,c7767b43}`, `_/OpPadAndStackPlanar.varshape_matches_interleaved/{21ebbdc9,69fb71be,733015be,7ad6e0fc,86eb4c90,8ba5f8fc,b42abf91,bed91630}` (`69fb71be` in the gfx942 `b0ee10e7` record). OSD/BndBox/BoxBlur (`--gtest_filter='*OSD*:*Osd*:*BndBox*:*BoxBlur*'`): 134/134 passed. No crash, hang or leak abort.
- cudatools: `InterpolationVarShapeWrapTest/{0,5,6,7,10,11,12,17}.correct_shift` and `TypeTraitsMakeTypeVectorTest/3`. `/10` is in no earlier record. Checked:
  - Same family shape. Every mismatch is a byte the gold image leaves at 0 against a nonzero device value (`/10`: indices 120, 124, 376, 377, 564, 565). The fixture uploads the zero `dstVec` with `cudaMemcpy2DAsync` from a pageable `std::vector` that goes out of scope each loop iteration (`TestInterpolationVarShapeWrap.cpp:153-156`), so the device buffer can receive freed host memory. That is the copy race of CVCUDA/CV-CUDA#309. Only `cudatools_system` is affected.
  - Depends on what ran first. The whole family, 3 runs at `26b161bd`: `{0,5,6,7,10,11,12,17}`, `{...,10,...,17,19}`, `{...,10,...,17,19}`. `--gtest_filter='InterpolationVarShapeWrapTest/10.*'` alone: passed 3 of 3.
  - Not at the previous head. `23363732` built C++-only from a worktree on this host (`build.sh ... -DBUILD_PYTHON=0`), the family 3 runs: `{0,5,6,7,11,12,15,17,19}`, `{0,5,6,7,11,12,17}`, `{0,5,6,7,11,12,17,19}`; `/10` passed every time.
  - Reading: the test calls `cudaStreamSynchronize`, which `f0bbc5a8` routes through an event drain in `cmake/hip/CvCudaHipCompat.h`. The changed timing moves which members of this upstream race lose on gfx1100. The drain still covers every byte the kernel writes; the failing bytes are ones only the racy upload writes. Not a port regression, and no source changed for it. For jeff: one more name in the known family on this card.

### Python, build tree (real runner)
Test venvs `$FLEET_VENV/pyenvs/run-3.12`, `run-3.14`, `run-3.14t` (uv, the job's uv Pythons): `rocm[libraries,device-gfx1100]==10.2.0`, the cupy-14.2 release wheel at `8783b15e1` for that ABI from `/var/lib/jenkins/fleet/shared/manylinux/cupy-8783b15e1/` (cp312 `992427e7...`, cp314 `c6d7b7f5...`, cp314t `904c5f5a...`), `tests/requirements.tests.common.txt` (pytest 9.1.1, pillow 12.3.0), `cuda-python==12.9.4`, scipy 1.16.3, numpy 2.5.5; no `rocm[devel]`. Each run had a PATH holding only that version's wrapper (`<job>/testbin-<v>`) and an empty `CUPY_CACHE_DIR`.
```
env -u PYTHONPATH -u LD_LIBRARY_PATH PATH=<job>/testbin-3.12:/usr/local/bin:/usr/bin:/bin NVCV_LEAK_DETECTION=abort \
  utils/timeit.sh CV-CUDA-0.19 test -- bash <job>/build-rel/bin/run_tests.sh cvcuda,python
    # 3.12: 13365 passed, 450 skipped, 0 failed, 190 s; HIPRTC_ERROR_COMPILATION 0
# same with testbin-3.14
    # 3.14: 13365 passed, 450 skipped, 0 failed, 191 s; HIPRTC_ERROR_COMPILATION 0
env -u PYTHONPATH -u LD_LIBRARY_PATH PATH=<job>/testbin-3.14t:/usr/local/bin:/usr/bin:/bin NVCV_LEAK_DETECTION=abort \
  utils/timeit.sh CV-CUDA-0.19 test -- bash <job>/build-rel/bin/cvcuda_test_python <src>/tests/cvcuda/python -rfEs \
  -o faulthandler_timeout=900 --deselect projects/CV-CUDA-0.19/src/tests/cvcuda/python/test_multi_threading.py::test_parallel_resource_submit
    # 3.14t: 13467 passed, 347 skipped, 0 failed, 1 deselected, 356 s; HIPRTC_ERROR_COMPILATION 0
```
3.12 and 3.14 ran the whole suite through `run_tests.sh`, including `test_parallel_resource_submit` (GIL builds, 64 threads, passed). 3.14t ran through `cvcuda_test_python`, which preloads the free-threading probe, because `run_tests.sh` does not forward pytest arguments. This host has 64 CPUs, so `test_parallel_resource_submit` was deselected there: it runs one thread per CPU and does not finish at high thread counts on NVIDIA either (primary's H100 comparison above). Run alone at 32 threads instead (`taskset -c 0-31`, 3.14t, build tree): passed in 21.9 s. 3.14t equals gfx942 at `1a59c862` (13467/347/0). Free-threading file inside it: 123 collected, **120 passed, 3 skipped** (`requires at least 2 CUDA devices`), 0 failed. Skips: torch 261, torchvision 45, multi-GPU 15 + 3 + 2 + 1 + 1, the upstream free-threaded-only 12 + 5.

### Installed release wheel, clean venvs, from outside the tree, plain import order
Each venv exactly as the installation guide says (`uv venv --seed -p <job>/pythons/.../python3.12` or `.../python3.14t`, `$FLEET_VENV/pyenvs/wheel-<v>`):
```
python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,device-gfx1100]==10.2.*"   # rocm, sdk-core, sdk-libraries, sdk-device-gfx1100 10.2.0
python -m pip install <job>/build-rel/python3/repaired_wheels/cvcuda_rocm10_2-*.whl                                         # cvcuda-rocm10.2 0.19.0+rocm10.2.amd0
```
Test-only additions: the matching cupy-14.2 release wheel (cp312 or cp314t, above), `tests/requirements.tests.common.txt`, `cuda-python==12.9.4`, scipy 1.16.3. No `rocm[devel]`, no source-built CuPy. Every run under `env -i HOME PATH=$T/bin:/usr/local/bin:/usr/bin:/bin VIRTUAL_ENV=$T HIP_VISIBLE_DEVICES=3 CVCUDA_VERSION=0.19.0 NVCV_LEAK_DETECTION=abort CUPY_CACHE_DIR=<empty>`: no `LD_LIBRARY_PATH`, no `PYTHONPATH`, no ROCm on PATH. Tests copied to `<job>/wheeltest/python`; `python -X faulthandler -m pytest -q -rfEs -p no:cacheprovider ...` from `<job>/wheeltest`. No CuPy-first import (the J2 check).

Smoke (cwd `/tmp`): 3.12 dist `0.19.0+rocm10.2.amd0`, `cvcuda.__version__` `0.19.0`, `cvcuda.__file__` in the venv's site-packages, `cvcuda.flip` of a CuPy array correct, `__dlpack_device__()` = `(10, 0)`, `osd`/`bndbox`/`boxblur` present; 3.14t `sys._is_gil_enabled()` False, the `-314t` module loaded, flip correct.
```
# 3.12: python --ignore=python/test_nvtx_markers.py
    # 13357 passed, 458 skipped, 0 failed, 187 s; HIPRTC_ERROR_COMPILATION 0; 66 kernels compiled into the empty cache
# 3.14t: python --ignore=python/test_nvtx_markers.py --ignore=python/test_free_threading_acceptance.py \
#        --deselect python/test_multi_threading.py::test_parallel_resource_submit
    # 13339 passed, 352 skipped, 0 failed, 1 deselected, 153 s; HIPRTC_ERROR_COMPILATION 0; 64 kernels compiled
# 3.14t, the free-threading file with the probe (harness below):
    # python/test_free_threading_acceptance.py: 120 passed, 3 skipped, 0 failed, 202 s; HIPRTC_ERROR_COMPILATION 0
```
Accounting. 3.12: the 8 extra skips are `test_samples_common.py` (an out-of-tree copy has no `samples/`); run in place against the same venv (cwd `/tmp`) it passes 8/8, so 13357 + 8 = 13365, the build tree exactly. 3.14t: the build tree without the free-threading file is 13347 passed / 344 skipped; the wheel gives 13339 / 352, the same 8 `test_samples_common.py` cases moved to skipped.

The free-threading file needs the probe, which is a test library and not part of the wheel. The probe finds CV-CUDA with `dlopen("libcvcuda.so.0", RTLD_NOLOAD)`, and auditwheel renames the libraries, so the run used the earlier rounds' harness: `<job>/wheeltest/solinks/libcvcuda.so.0` and `libnvcv_types.so.0` as symlinks to the wheel's hashed libraries, `LD_LIBRARY_PATH=<solinks>:$T/.../_rocm_sdk_core/lib:$T/.../_rocm_sdk_libraries/lib`, `CVCUDA_FREE_THREADING_PROBE=<job>/build-rel/lib/libcvcuda_free_threading_probe.so`. That harness is for the probe only; every other wheel run had no `LD_LIBRARY_PATH`.

J2: plain order with the release CuPy wheels on 3.12 and 3.14t, 0 `HIPRTC_ERROR_COMPILATION` in every run, as at `23363732`.

### Comparison with this platform's `23363732` record
Python: same counts (3.12 build tree 13365/450/0 = 3.11 then; wheel 13357/458/0 = gfx90a's out-of-tree wheel run). 3.14/3.14t are new at this head and equal gfx942's `1a59c862` results. C++: same skips. Failures stay within the copy-race, GammaContrast and cudatools families (cvcuda_test_system 19 vs 17, members vary per run), with the one new cudatools member covered above. New at this head: the build tree and every C++ binary run without `LD_LIBRARY_PATH`.

### Other gates
- CUDA no-regression: not rerun. The nvcc 12.8 compile at `26b161bd` (entry above) is PASS. No CUDA toolkit on this host.
- Jargon: `python3 utils/jargon.py --port CV-CUDA-0.19` -> `jargon: clean`.
- Docs: `docs/sphinx/installation.rst` "Building for AMD GPUs (ROCm)" gives the 3.10-3.14t build command and the wheel install lines. Both were used as written, with `gfx1100` as the target and the googletest prefix added.
- Integrity: `git -C projects/CV-CUDA-0.19/src status --porcelain --untracked-files=no` empty at `26b161bd` (the `23363732` worktree was removed after use).

State: linux-gfx1100 -> `completed` at `26b161bd`.
## Validation 2026-12-09 (linux-gfx90a, revalidate, head `26b161bd` on release/0.19.0.amd0)

RESULT: **completed** at `26b161bdb96a5283b35c47e9398d7560e59473b0`. The release head adds, since this platform's validation at `23363732`: Python 3.14 and free-threaded 3.14t, the free-threading probe on rocprofiler-sdk, the driver-API mappings for the 3.14t bindings, the event-based stream drain in the compat header, the seeded handoff stream from a per-device pool, and the ROCm lib directory in the build RPATH. Fresh fork clone; documented build for gfx90a with Python 3.10-3.14t and tests on. Every `run_tests.sh` C++ binary ran with `LD_LIBRARY_PATH` unset; only the known families fail. Python suite through the real runner: 3.12 and 3.14 13364 passed / 450 skipped, 3.14t 13467 passed / 347 skipped (free-threading file 120 passed, 3 skipped), 0 failed. Installed release wheel (py3-none, six modules) in clean 3.12 and 3.14t venvs per the installation guide with the cupy-14.2 release wheels, plain order from outside the tree: 0 failed, 0 `HIPRTC_ERROR_COMPILATION`. `classify 23363732 26b161bd` = `mixed` (6 source/CMake files), so a full run, no carry-forward.

Host: MI250X (gfx90a, wave64), 128 CPUs, `HIP_VISIBLE_DEVICES=3` (dispatcher pin; `amd-smi process` idle on all four GPUs at start). Every GPU run under `ulimit -c 0`, one GPU process at a time. ROCm: `rocm[libraries,devel,device-gfx90a]==10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/` into the job venv over the image's 10.1, `rocm-sdk init`, `ROCM_PATH=$(rocm-sdk path --root)` (`_rocm_sdk_devel`), AMD clang 24.0.0. Fork: `GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/AMD-Ecosystem/CV-CUDA.git projects/CV-CUDA-0.19/src`, detached at `26b161bd` (`ls-remote` of `release/0.19.0.amd0` = `26b161bd`), lfs `pre-push` moved aside, `protect-fork` installed, local `mirror-v0.19` and `release/0.19.0.amd0` refs for the jargon range. googletest v1.14.0 into `<job>/deps/prefix`. Interpreters: `uv python install --no-bin 3.10 3.12 3.13 3.14 3.14t` into `<job>/pythons`, one `$FLEET_VENV/pyenvs/build-3.X` venv each with `nanobind==3.0.1`, numpy, typing_extensions, exposed as `python3.X` wrapper scripts in `<job>/pybin`; 3.11 = the job venv (`nanobind==3.0.1 numpy==2.4.6 patchelf auditwheel build wheel`).

### Build (documented command, from an empty directory, `PYTHONPATH` and `LD_LIBRARY_PATH` unset)
```
PATH=<job>/pybin:$FLEET_VENV/bin:$ROCM_PATH/bin:/usr/local/bin:/usr/bin:/bin
CVCUDA_BUILD_JOBS=128 utils/timeit.sh CV-CUDA-0.19 compile -- <src>/build.sh release <job>/build-rel -DUSE_HIP=1 \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a -DCMAKE_PREFIX_PATH="$ROCM_PATH;<job>/deps/prefix" \
  -DPYTHON_VERSIONS="3.10;3.11;3.12;3.13;3.14;3.14t"
# rc=0, 449/449, 372 s (host ccache warm), no error; warnings: -Wunused-value 406, -Wunused-result 153 (nodiscard HIP calls),
#   93 amdgpu-waves-per-eu occupancy remarks, -Wimplicit-const-int-float-conversion 12, -Wswitch 10, -Wbraced-scalar-init 4,
#   -Winstantiation-after-specialization 4, -Wdangling-else 2
# -> build-rel/python3/repaired_wheels/cvcuda_rocm10_2-0.19.0+rocm10.2.amd0-py3-none-manylinux_2_38_x86_64.whl
#    22,654,914 bytes, sha256 032c92726564df2b71836fc9102b1a0331507cef3ae1326ae3ce31f33dc17ac0 (job-local, gfx90a only, not a release asset)
```
Six modules `_cvcuda.cpython-310/311/312/313/314/314t-x86_64-linux-gnu.so`, `cvcuda_rocm10_2.libs/libcvcuda-2abc824f.so.0.19.0`, `libnvcv_types-ebf15fdf.so.0.19.0`. METADATA `Name: cvcuda-rocm10.2`, `Version: 0.19.0+rocm10.2.amd0`, `Requires-Python: >=3.10, <3.15`, `Requires-Dist: rocm[libraries]<10.3,>=10.2`. The wheel step's stubgen ran without `LD_LIBRARY_PATH` (earlier rounds set `LD_LIBRARY_PATH=$ROCM_PATH/lib` for it; the build RPATH from `1a59c862` makes that unnecessary). `env -i PATH=/usr/bin:/bin ldd` on every ELF in `build-rel/lib` and `build-rel/bin`: no unresolved library.

### C++ (every `run_tests.sh` binary, each `utils/timeit.sh CV-CUDA-0.19 test -- env -u LD_LIBRARY_PATH NVCV_LEAK_DETECTION=abort <job>/build-rel/bin/<t>`)
```
cvcuda_test_cuda_architecture_policy   # Ran 14 tests, OK
cvcuda_test_package_config             # Ran 2 tests, OK
nvcv_test_types_system                 # 2248 run: 2247 passed, 1 skipped (TensorLayoutMakeExecTests.from_range/8c2fe60e), 0 failed
nvcv_test_types_system_version_commit  # 1/1 passed
nvcv_test_types_unit                   # 700/700 passed
nvcv_test_cudatools_system             # 1188 run: 1178 passed, 10 failed
cvcuda_test_system_smoke               # 14/14 passed
cvcuda_test_system                     # 7967 run: 7937 passed, 18 skipped, 12 failed, 628 s
cvcuda_test_system_hqresize_env        # 195 run: 193 passed, 2 skipped (three sub-runs, same counts) + 1/1, rc=0
cvcuda_test_unit                       # 80 run: 79 passed, 1 skipped (StreamIdTest.HandleReuse), 0 failed
```
- cudatools: `InterpolationVarShapeWrapTest/{0,5,6,7,10,11,12,15,17}.correct_shift` (fixture copy race, CVCUDA/CV-CUDA#309; members vary per run, `/10` is a new member of the same family) and `TypeTraitsMakeTypeVectorTest/3`.
- cvcuda_test_system: the same 18 skips as at `23363732`. The 12 failures are all copy-race members or the GammaContrast case, every name in this platform's `23363732` list: `OpColorTwistPlanarVarShape/{0,3}`, `OpPadAndStack.integer_planar_interleaved_parity`, `_/OpGammaContrast.varshape_correct_output/d1d45083`, `_/OpPadAndStackF16.correct_output/{74f61ec4,7e210ef2}`, `_/OpPadAndStackPlanar.varshape_matches_interleaved/{21ebbdc9,733015be,7ad6e0fc,8ba5f8fc,b42abf91,bed91630}`. No crash, hang or leak abort.
- All ten ran with `LD_LIBRARY_PATH` unset (at `23363732` the last four needed `LD_LIBRARY_PATH=$ROCM_PATH/lib`, exit 127 without it): the build RPATH works on gfx90a.

### Python, build tree (real runner, `cvcuda_test_python`, which `run_tests.sh cvcuda,python` runs and which preloads the free-threading probe)
Test venvs `$FLEET_VENV/pyenvs/run-3.X` (uv CPython 3.12.15, 3.14.8, 3.14.8t): `rocm[libraries,device-gfx90a]==10.2.0`, the cupy-14.2 release wheels at `8783b15e1` from `/var/lib/jenkins/fleet/shared/manylinux/cupy-8783b15e1/` (cp312 sha256 `992427e7...`, cp314 `c6d7b7f5...`, cp314t `904c5f5a...`), `pytest==9.1.1 pillow==12.3.0 typing-extensions cuda-python==12.9.4 scipy 1.16.3`, numpy 2.5.5. No `rocm[devel]`: a JIT smoke with an empty `CUPY_CACHE_DIR` (ElementwiseKernel) passes in all three. Each version ran with a PATH holding only its own `python3.X` wrapper:
```
env -u PYTHONPATH -u LD_LIBRARY_PATH PATH=<job>/testbin-<v>:/usr/local/bin:/usr/bin:/bin NVCV_LEAK_DETECTION=abort \
  utils/timeit.sh CV-CUDA-0.19 test -- bash <job>/build-rel/bin/cvcuda_test_python <src>/tests/cvcuda/python -rfEs \
  -o faulthandler_timeout=900 --deselect projects/CV-CUDA-0.19/src/tests/cvcuda/python/test_multi_threading.py::test_parallel_resource_submit
# 3.12:  13364 passed, 450 skipped, 1 deselected, 0 failed, 240 s; HIPRTC_ERROR_COMPILATION 0
# 3.14:  13364 passed, 450 skipped, 1 deselected, 0 failed, 243 s; HIPRTC_ERROR_COMPILATION 0
# 3.14t: 13467 passed, 347 skipped, 1 deselected, 0 failed, 436 s; HIPRTC_ERROR_COMPILATION 0
#        test_free_threading_acceptance.py: 123 collected, 3 skipped ("requires at least 2 CUDA devices"), 0 failed -> 120 passed
```
`cvcuda_test_python` was called directly because `run_tests.sh` does not forward pytest arguments. `test_parallel_resource_submit` was deselected because this host has 128 CPUs: the test starts one thread per CPU in the affinity set and does not finish at high thread counts on NVIDIA either (primary's H100 comparison above). The result equals the gfx942 records at this line's fix round (3.12 13365/450 with that test included; 3.14t 13467/347 with it deselected). The NVTX marker test was skipped by the runner (no probe under HIP), as before.

### Installed release wheel, clean venvs, from outside the tree, plain order
Each venv exactly as the installation guide says, `uv venv --seed -p <job>/pythons/<cpython-3.12.15 | cpython-3.14.8+freethreaded>/bin/python3.X $FLEET_VENV/pyenvs/wheel-<v>`, then in a clean environment (`env -i HOME PATH=$T/bin:/usr/bin:/bin`):
```
python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,device-gfx90a]==10.2.*"   # rocm, rocm-sdk-core, rocm-sdk-libraries, rocm-sdk-device-gfx90a 10.2.0
python -m pip install <job>/build-rel/python3/repaired_wheels/cvcuda_rocm10_2-*.whl                                       # cvcuda-rocm10.2 0.19.0+rocm10.2.amd0
```
Test-only: the matching cupy-14.2 release wheel (cp312 / cp314t above), `pytest==9.1.1 pillow==12.3.0 typing-extensions cuda-python==12.9.4 scipy 1.16.3` (numpy 2.5.5 from the wheel's dependency). No `rocm[devel]`, no `LD_LIBRARY_PATH`, `PYTHONPATH`, `ROCM_PATH`. Tests copied to `<job>/wheeltest/python`; each run first prints `cvcuda.__file__` and `cupy.__file__` (both the venv's site-packages; cvcuda imported first), then plain `pytest`, no CuPy-first import, an empty `CUPY_CACHE_DIR`:
```
utils/timeit.sh CV-CUDA-0.19 test -- env -i HOME PATH=$T/bin:/usr/local/bin:/usr/bin:/bin VIRTUAL_ENV=$T HIP_VISIBLE_DEVICES=3 \
  CUPY_CACHE_DIR=<empty> CVCUDA_VERSION=0.19.0 NVCV_LEAK_DETECTION=abort bash -c "cd <job>/wheeltest && \
  python -X faulthandler -m pytest -q -rfEs -p no:cacheprovider python --ignore=python/test_nvtx_markers.py \
  --deselect python/test_multi_threading.py::test_parallel_resource_submit [--ignore=python/test_free_threading_acceptance.py]"
# 3.12:  13356 passed, 458 skipped, 1 deselected, 0 failed, 237 s, rc=0; 66 kernels compiled into the empty cache; HIPRTC_ERROR_COMPILATION 0
# 3.14t (free-threading file ignored, below): 13339 passed, 352 skipped, 1 deselected, 0 failed, 200 s, rc=0; 64 kernels compiled; HIPRTC_ERROR_COMPILATION 0
```
Accounting: 3.12 = the build tree's 13364/450 with the 8 `test_samples_common.py` cases skipped out of tree (they load the source tree's `samples/`), as at `23363732` (13357 + 8 then, with `test_parallel_resource_submit` included). 3.14t = the build tree's 13467/347 minus the free-threading file (120/3) = 13347/344, with the same 8 moved to skipped: 13339/352.

The free-threading file needs the probe, which the wheel does not ship, and the probe resolves CV-CUDA by its unhashed sonames. So it ran separately against the installed wheel, as in the gfx942 rounds: `<job>/wheeltest/solinks/libcvcuda.so.0` and `libnvcv_types.so.0` are symlinks to the wheel's hashed libraries.
```
env -i ... LD_LIBRARY_PATH=<job>/wheeltest/solinks:$T/.../_rocm_sdk_core/lib:$T/.../_rocm_sdk_libraries/lib \
  CVCUDA_FREE_THREADING_PROBE=<job>/build-rel/lib/libcvcuda_free_threading_probe.so \
  python -X faulthandler -m pytest -q -rfEs -p no:cacheprovider python/test_free_threading_acceptance.py
# 120 passed, 3 skipped (requires at least 2 CUDA devices), 241 s, rc=0
```

A discarded first 3.12 wheel attempt aborted (SIGABRT, `test_cai_input_stream_race.py::test_seeded_default_sentinel_synchronizes_consumer[1]`, at the first `cvcuda.cvtcolor_into`). That was my harness error. The venv-setup step still running in parallel ended with `rm -rf <job>/wheeltest` and a fresh copy, at 09:45:14, while the run was using that directory, and the abort came at 09:45:23. In the untouched tree the file then passed alone (8 passed, 1 skipped), and the full rerun above passed. Not a port finding.

### Other gates
- CUDA no-regression: not rerun. The primary's nvcc 12.8 compile at `26b161bd` (above, PASS) covers this head; no CUDA toolkit on this host.
- Jargon: `python3 utils/jargon.py --port CV-CUDA-0.19` -> `jargon: clean`.
- Docs: `docs/sphinx/installation.rst` "Building for AMD GPUs (ROCm)" names `PYTHON_VERSIONS="3.10;3.11;3.12;3.13;3.14;3.14t"` and the install lines; used as written, with this GPU's target and the googletest prefix.
- Integrity: `git -C projects/CV-CUDA-0.19/src status --porcelain --untracked-files=no` empty at `26b161bd`.

State: linux-gfx90a -> `completed` at `26b161bd`.

## Release build 2026-12-09 (manylinux_2_28 container, head `26b161bd`)

J1 ruling: the release wheel is built in the manylinux_2_28 container (`quay.io/pypa/manylinux_2_28_x86_64@sha256:d325f4e0...`, AlmaLinux 8.10, glibc 2.28, gcc-toolset-14 14.2.1) on the mi300c build host, as the host user, with no GPU. Script: primary's `agent_space/manylinux/cvcuda_build.sh`. It follows the guide's all-targets command: a tools venv (CPython 3.12) with `rocm[libraries,devel]==10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/`, plus `ninja patchelf auditwheel>=6.4 build wheel`, then `rocm-sdk init`. Each `PYTHON_VERSIONS` entry is a venv from the image's `/opt/python` (3.10.22, 3.11.18, 3.12.16, 3.13.18, 3.14.10, 3.14.10t with the GIL disabled) holding `nanobind==3.0.1 numpy typing_extensions`, exposed as `python3.<minor>`. The image sets `AUDITWHEEL_PLAT=manylinux_2_28_x86_64`. `CC`/`CXX` are the toolset's gcc/g++, because `build.sh` looks for `/usr/bin/gcc-1*`, which the image does not have.
```
ROCM_PATH=$R PATH=<pybin>:<tools>/bin:$R/bin:$PATH CVCUDA_BUILD_JOBS=160 src/build.sh release build-rel -DUSE_HIP=1 \
  -DCMAKE_HIP_ARCHITECTURES="$(rocm-sdk targets)" -DCMAKE_PREFIX_PATH="$R" \
  -DPYTHON_VERSIONS="3.10;3.11;3.12;3.13;3.14;3.14t" -DBUILD_TESTS=0
# 25 targets: gfx1010-1012, gfx1030-1036, gfx1100-1103, gfx1200, gfx1201, gfx1150-1153, gfx908, gfx90a, gfx942, gfx950, gfx1250
# rc=0, 61 min
```
Asset: `cvcuda_rocm10_2-0.19.0+rocm10.2.amd0-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl`, 95,580,972 bytes, sha256 `ff0c7dde078d8e4ccf3617fe769ec52324503657dbfdca8bbedb8d600f2dca13`.
- Six `_cvcuda` modules (cp310 through cp314t), with RUNPATH `$ORIGIN/../cvcuda_rocm10_2.libs`.
- `libcvcuda-f1dbebb4.so.0.19.0` and `libnvcv_types-d741df30.so.0.19.0`.
- Highest symbol `GLIBC_2.27`, no `GLIBCXX` symbols, no ROCm library bundled.
- NEEDED from ROCm: `libamdhip64.so.7`, `libhipsolver.so.1`, `librocprofiler-sdk-roctx.so.1`.
- METADATA: `Name: cvcuda-rocm10.2`, `Version: 0.19.0+rocm10.2.amd0`, `Requires-Python: >=3.10, <3.15`, `Requires-Dist: numpy>=1.23.5`, `rocm[libraries]<10.3,>=10.2`.

### Driver-only gates (mi300c, gfx942, GPU 7)
Throwaway distro containers with no ROCm at all, only `/dev/kfd` and `/dev/dri`. Script: primary's `agent_space/manylinux/driver_only_cvcuda.sh`. Setup in each container:
- Install as the guide says: `rocm[libraries,device-gfx942]==10.2.*`, then the wheel, then the matching cupy-14.2 release wheel (`8783b15e1`).
- No `rocm-sdk-devel`. Clean environment (`env -i`, PATH = venv plus `/usr/bin:/bin`), empty `CUPY_CACHE_DIR`.
- The smoke test imports cvcuda first, then cupy. It runs `flip` against the CuPy reference, nearest `resize`, and a CuPy JIT sum, then prints the libraries loaded.

| Container | Python | Smoke | Python suite (out of tree, plain order) |
|---|---|---|---|
| almalinux:8 (glibc 2.28) | 3.12.16 | flip exact, JIT sum 135 | 13356 passed, 335 skipped, 1 deselected, 0 failed, 257 s; HIPRTC errors 0 |
| manylinux_2_28 image (no ROCm) | 3.14.10t, GIL disabled | flip exact, JIT sum 135 | 13339 passed, 352 skipped, 1 deselected, 0 failed, 247 s; HIPRTC errors 0 |
| ubuntu:22.04 (glibc 2.35) | 3.10.12 | flip exact, JIT sum 135 | not run |
| ubuntu:24.04 (glibc 2.39) | 3.12.3 | flip exact, JIT sum 135 | not run |

Suite command: `pytest -q python --ignore=python/test_nvtx_markers.py --ignore=python/test_free_threading_acceptance.py --deselect python/test_multi_threading.py::test_parallel_resource_submit`. The test deps were `pytest==9.1.1 pillow==12.3.0 typing-extensions cuda-python==12.9.4 scipy<1.17`.

Results against the validators' installed-wheel runs:
- 3.14t equals them exactly (13339/352).
- 3.12 is their 13356/458 minus the free-threading file, which skips all 123 of its tests under a GIL build: 458 - 123 = 335.

Every container loaded `libamdhip64`, `libhsa-runtime64` and `libhipsolver` from the venv's `_rocm_sdk_core`/`_rocm_sdk_libraries`, and libcvcuda from the wheel.

The smoke test's nearest-resize comparison against `a[:, ::2, ::2]` printed False, because my expected offset was wrong. A follow-up check on ubuntu:24.04 matched `a[:, 1::2, 1::2]` exactly and no other offset. CV-CUDA's nearest resize samples pixel centers (`floor((dst + 0.5) * scale)`), and the resize tests in the suite above pass against their references.

## NVIDIA comparison 2026-12-09: the C++ failures the release line ships with (primary, H100)

jeff's rule for release lines: a failure is release-noted only if upstream's CUDA build fails the same way on real NVIDIA hardware; if NVIDIA passes, find and fix our problem. The release head still fails three C++ families on every AMD platform. This entry checks each one on upstream.

Setup: upstream v0.19.0 (`3c06df7feb75`, unmodified) built for CUDA on an H100 80GB HBM3. The machine had driver 590.48.01, nvcc 13.3 and gcc 13.2, and googletest v1.14.0 was built job-local. Build flags: `-DCMAKE_CUDA_ARCHITECTURES=90 -DENABLE_COMPAT_OLD_GLIBC=OFF -DBUILD_PYTHON=OFF -DBUILD_TESTS=ON -DBUILD_TESTS_CPP=ON`. Upstream's standalone `nvcv_standalone*` test sub-projects fail to configure there (`FindPackageHandleStandardArgs`), so after `build.sh` only the targets `cvcuda_test_system` and `nvcv_test_cudatools_system` were built. Script: primary's `agent_space/nv-cvcuda-cpp.sh`, one bounded Slurm job.

| Test set | ROCm release line (every AMD platform) | H100, upstream |
|---|---|---|
| `*GammaContrast*` (114 tests, includes `varshape_correct_output/d1d45083`) | `d1d45083` fails every run (one pixel, device 96 vs gold 95) | 114/114 passed, 5 of 5 runs |
| `*PadAndStack*:*ColorTwist*` (132 tests; the pageable-upload family of CVCUDA/CV-CUDA#309) | 10-18 members fail, varying per run | 132/132 passed, 3 of 3 runs |
| cudatools `*InterpolationVarShapeWrapTest*:*TypeTraitsMakeTypeVectorTest*` (45 tests) | 6-15 `correct_shift` members (fixture copy race) plus `TypeTraitsMakeTypeVectorTest/3` (char vs signed char) | 45/45 passed, 3 of 3 runs |
| whole `cvcuda_test_system` | 12-19 failed (the families above) | 7949 passed, 18 skipped, 0 failed |

Every one of these passes on NVIDIA, so under the rule none of them can be release-noted and all three are ours to fix. A porter round is dispatched for them.

## Porting 2026-12-09 (porter, linux-gfx942): the three C++ families the H100 passes (jeff's release-line rule)

WHY: the primary's H100 comparison above: upstream v0.19.0 passes every C++ test the release line fails, so under jeff's rule none can be release-noted and each family is ours to fix. `set-state CV-CUDA-0.19 linux-gfx942 porting` took the lock (no holder; the selector offered nothing on linux-gfx942 because the head is `review-passed`, and the dispatch named the porter).

Host: MI300X (gfx942), `HIP_VISIBLE_DEVICES=4` (dispatcher pin; `amd-smi process` idle on every GPU at start), every GPU run under `ulimit -c 0`, one GPU process at a time. Toolchain and test venvs reused read-only from the finished r5 job directory, as the R1/R2 round did (its `rocm[libraries,devel,device-gfx942]==10.2.0` venv as `ROCM_PATH`, googletest prefix, `pybin`, `testbin-3.12`/`testbin-3.14t` with the cp312 CuPy release wheel and the source-built cp314t CuPy). Fresh fork clone (`GIT_LFS_SKIP_SMUDGE=1`, lfs `pre-push` removed, `protect-fork`, local `mirror-v0.19`). clang-format 14.0.6 (the version upstream's pre-commit pins) run from another job's venv read-only; installing it into the job venv was refused by the fleet guard.

### Family 1: `_/OpGammaContrast.varshape_correct_output/d1d45083`

The earlier records describe this as "U8, single channel". It is not: `GetParam() = (17, 9, 2, 1133871300737, 1.2, false)`, the **U16** row (`NVCV_IMAGE_FORMAT_U16`, base gamma 1.2, per-sample gamma). The test compares `testVec` and `goldVec` as byte vectors, so "index 218, 96 vs 95" is byte 218, the low byte of U16 element 109. That is why the development line's analysis (U8 inputs, gamma `0x1.eda552p-1`, no input near a .5 boundary) could not reconcile it.

Dump (temporary print in the test, reverted; `agent_space/gamma/`):
```
DBG img 1 w 16 h 7 srcW 16 gamma 0x1.eda552p-1 (0.964151919) srcRowStride 32 imgRowStride 32
DBG elem 109 src 18313 dev 15712 gold 15711 tmp 0x1.1f4344p+6 powd*255 15711.498606730 powf*255 15711.499023438
```
Image 0 (13x7) has no mismatch. The image's gamma, its width and pitch, and the per-image gamma indexing agree on both sides (gamma[1] is the value above; the device row pitch 32 equals the packed host stride 32 for width 16). The input is the right pixel.

Device evaluation of that element (`gamma_tie.cu`/`powprobe.hip`, same flags as the library: `-O3 -ffp-contract=on --offload-arch=gfx942`):
```
x=18313 gamma=0x1.eda552p-1 tmp dev 0x1.1f4344p+6 host 0x1.1f4344p+6
exact pow (double)     61.613720026392  *255 = 15711.498606730
float(exact pow)       0x1.ece8e6p+5  *255f = 15711.499023438
__powf                 0x1.ece8e8p+5 (61.613723755)  ulps from exact +0.977  *255f = 15711.500000000 -> rint 15712
powf                   0x1.ece8e8p+5 (61.613723755)  ulps from exact +0.977  *255f = 15711.500000000 -> rint 15712
exp2f(g*log2f)         0x1.ece8ep+5 (61.613708496)  ulps from exact -3.023  *255f = 15711.496093750 -> rint 15711
native exp2(g*log2)    0x1.ece8ep+5 (61.613708496)  ulps from exact -3.023  *255f = 15711.496093750 -> rint 15711
```
Cause: the library computes `SaturateCast<ushort>(cuda::pow(x / 255, gamma) * 255.0f)` in float, and `DevicePowImpl` maps `pow` to `__powf` for x >= 0. HIP's `__powf` is `__ocml_pow_f32` (clang `__clang_hip_math.h:329`), the full-accuracy powf. For this element it returns the upper neighbor of the exact result (0.98 ULP). Multiplied by 255 in float that is exactly 15711.5, and round-to-nearest-even makes it 15712. The exact result is 15711.4986, so the test's double-precision reference gives 15711. The division, the gamma, the indexing and the saturation are all correct. CUDA's `__powf` is `ex2.approx(y * lg2.approx(x))`, a different approximation; emulated here with the native `v_log_f32`/`v_exp_f32` it lands 3 ULPs below and gives 15711, which is consistent with the H100 passing.

Where the defect is: in the test. The device result is within the precision of the formula the operator specifies (float `__powf`, an approximate intrinsic on CUDA too), and HIP's value is closer to exact than the one the CUDA-style evaluation gives. What the reference relies on is CUDA-specific: exact equality with a correctly rounded double result for U16 outputs, which holds only while the particular `__powf` implementation's error never crosses a .5 tie for the seeded inputs (here the exact result is 0.0014 from the tie, 1.4 float ULPs of the product). The same file's tensor tests already allow a difference of 1 for integer outputs "when host and device power approximations reach the cast boundary" (`ExpectTensorNear`). The library is unchanged.

Fix (`86ef60fa`): the var-shape integer comparison now checks each element in the image's own type (U16 elements, not bytes), exactly, except where the exact result lies within 2^-20 (relative) of a tie, where either neighbor passes. Platform-neutral, stricter than `ExpectTensorNear` (every element away from a tie stays exact), CUDA results unchanged (they matched exactly before).

For the primary (optional confirmation of the CUDA side; not needed for the fix): `agent_space/gamma/gamma_tie.cu` builds with nvcc as is (`nvcc -O3 -arch=sm_90 gamma_tie.cu`) and prints CUDA's `__powf` for this element:
```cpp
// The element OpGammaContrast.varshape_correct_output/d1d45083 checks: input 18313 (U16), gamma 0x1.eda552p-1.
// Prints the device's __powf and powf results and what the operator's formula stores.
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define cudaMalloc hipMalloc
#define cudaMemcpy hipMemcpy
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#else
#include <cuda_runtime.h>
#endif
#include <cmath>
#include <cstdio>

__global__ void k(unsigned short v, float g, float *o)
{
    const float tmp = (v + 0.0f) / 255.0f;
    o[0]            = tmp;
    o[1]            = __powf(tmp, g);
    o[2]            = powf(tmp, g);
    o[3]            = __powf(tmp, g) * 255.0f;
    o[4]            = rintf(__powf(tmp, g) * 255.0f);
}

int main()
{
    float *d = nullptr, h[5];
    (void)cudaMalloc(reinterpret_cast<void **>(&d), sizeof h);
    const unsigned short v = 18313;
    const float          g = 0x1.eda552p-1f;
    k<<<1, 1>>>(v, g, d);
    (void)cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
    const double exact = std::pow(static_cast<double>(h[0]), static_cast<double>(g));
    std::printf("tmp %a, exact pow %.12f (*255 = %.9f)\n", h[0], exact, exact * 255.0);
    std::printf("__powf %a  powf %a  __powf*255 %.9f  stored %.0f (reference 15711)\n", h[1], h[2], h[3], h[4]);
    return 0;
}
```
gfx942 output: `__powf 0x1.ece8e8p+5  powf 0x1.ece8e8p+5  __powf*255 15711.500000000  stored 15712 (reference 15711)`.

### Family 2: pageable uploads (CVCUDA/CV-CUDA#309)

#### a. Reproducer

`pageable_async.hip` fills a pageable `std::vector` with 0xAB, issues one host-to-device copy, overwrites the buffer with 0xCD at once, synchronizes and counts device bytes holding 0xCD (read after the call returned). Each shape runs with an idle stream and with a stream busy behind a ~0.1 s spin kernel. `pageable_async.cu` is the same file with the HIP names replaced by the CUDA ones (`sed`, nothing else changed).

```cpp
// Pageable host-to-device async copies: is the source read before the call returns?
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(x)                                                                          \
    do                                                                                    \
    {                                                                                     \
        hipError_t e = (x);                                                               \
        if (e != hipSuccess)                                                              \
        {                                                                                 \
            std::printf("%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e)); \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

// Keeps the stream busy so the copy is queued behind earlier work, as in a real pipeline.
__global__ void Spin(long long cycles)
{
    const long long start = clock64();
    while (clock64() - start < cycles)
    {
    }
}

// Fill a pageable buffer with 0xAB, enqueue the copy, overwrite the buffer with 0xCD at once,
// then synchronize: count the device bytes that hold the overwritten value.
static size_t Run(bool twoD, bool busy, size_t width, size_t height, hipStream_t stream)
{
    const size_t   bytes = width * height;
    std::vector<unsigned char> host(bytes, 0xAB);
    unsigned char *dev   = nullptr;
    size_t         pitch = 0;
    CHECK(hipMallocPitch(reinterpret_cast<void **>(&dev), &pitch, width, height));
    CHECK(hipMemset2D(dev, pitch, 0, width, height));
    CHECK(hipDeviceSynchronize());
    if (busy)
        Spin<<<1, 1, 0, stream>>>(200000000LL);
    if (twoD)
        CHECK(hipMemcpy2DAsync(dev, pitch, host.data(), width, width, height, hipMemcpyHostToDevice, stream));
    else
        CHECK(hipMemcpyAsync(dev, host.data(), bytes, hipMemcpyHostToDevice, stream));
    std::memset(host.data(), 0xCD, bytes);
    CHECK(hipStreamSynchronize(stream));
    std::vector<unsigned char> back(bytes);
    CHECK(hipMemcpy2D(back.data(), width, dev, twoD ? pitch : width, width, height, hipMemcpyDeviceToHost));
    size_t late = 0, other = 0;
    for (unsigned char b : back)
    {
        late += b == 0xCD;
        other += b != 0xCD && b != 0xAB;
    }
    if (other)
        std::printf("    (%zu bytes neither value)\n", other);
    CHECK(hipFree(dev));
    return late;
}

int main()
{
    hipStream_t stream;
    CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    const size_t shapes[][2] = {{9, 1}, {64, 1}, {4096, 1}, {64, 64}, {1024, 1024}, {4096, 4096}};
    for (bool busy : {false, true})
        for (bool twoD : {false, true})
            for (const auto &s : shapes)
            {
                const size_t w = twoD ? s[0] : s[0] * s[1], h = twoD ? s[1] : 1;
                const size_t late = Run(twoD, busy, w, h, stream);
                std::printf("%-13s %-4s %8zu x %-4zu: %8zu of %8zu bytes read after the call returned%s\n",
                            twoD ? "Memcpy2DAsync" : "MemcpyAsync", busy ? "busy" : "idle", w, h, late, w * h,
                            late ? "  <-- FAIL" : "");
            }
    CHECK(hipStreamDestroy(stream));
    return 0;
}
```

The CUDA file is generated from it with this one command (every HIP name the file uses mapped to its CUDA name); build with `nvcc -O2 pageable_async.cu -o pageable_async`:
```
sed -e 's/hip\/hip_runtime.h/cuda_runtime.h/' -e 's/hipError_t/cudaError_t/g' -e 's/hipSuccess/cudaSuccess/g' \
    -e 's/hipGetErrorString/cudaGetErrorString/g' -e 's/hipMallocPitch/cudaMallocPitch/g' -e 's/hipMemset2D/cudaMemset2D/g' \
    -e 's/hipDeviceSynchronize/cudaDeviceSynchronize/g' -e 's/hipMemcpy2DAsync/cudaMemcpy2DAsync/g' \
    -e 's/hipMemcpyAsync/cudaMemcpyAsync/g' -e 's/hipMemcpyHostToDevice/cudaMemcpyHostToDevice/g' \
    -e 's/hipMemcpyDeviceToHost/cudaMemcpyDeviceToHost/g' -e 's/hipStreamSynchronize/cudaStreamSynchronize/g' \
    -e 's/hipMemcpy2D(/cudaMemcpy2D(/g' -e 's/hipFree/cudaFree/g' -e 's/hipStream_t/cudaStream_t/g' \
    -e 's/hipStreamCreateWithFlags/cudaStreamCreateWithFlags/g' -e 's/hipStreamNonBlocking/cudaStreamNonBlocking/g' \
    -e 's/hipStreamDestroy/cudaStreamDestroy/g' pageable_async.hip > pageable_async.cu
```

gfx942, ROCm 10.2 (`hipcc -O2 --offload-arch=gfx942 pageable_async.hip`):
```
MemcpyAsync   idle|busy  every size (9 B .. 16 MiB):           0 bytes read after the call returned
Memcpy2DAsync idle        9 x 1   :        9 of        9 bytes read after the call returned  <-- FAIL
Memcpy2DAsync idle       64 x 1   :       64 of       64 bytes read after the call returned  <-- FAIL
Memcpy2DAsync idle     4096 x 1   :     4096 of     4096 bytes read after the call returned  <-- FAIL
Memcpy2DAsync idle       64 x 64  :     4096 of     4096 bytes read after the call returned  <-- FAIL
Memcpy2DAsync idle     1024 x 1024:  1048576 of  1048576 bytes read after the call returned  <-- FAIL
Memcpy2DAsync idle     4096 x 4096: 16777216 of 16777216 bytes read after the call returned  <-- FAIL
Memcpy2DAsync busy       (same six shapes): every byte read after the call returned            <-- FAIL
# AMD_SERIALIZE_COPY=3: every row 0
```
(An earlier run without the busy rows gave 988992 of 1048576 for the idle 1024x1024 case: the copy started partway through the overwrite.) So on HIP the linear `hipMemcpyAsync` stages a pageable source before it returns, even behind a busy stream, as CUDA does, and `hipMemcpy2DAsync` reads it when it executes, at every size. For the primary: run `pageable_async.cu` on the H100; the expectation from the upstream tests passing is 0 in every row.

The ROCm issue: **not drafted as a new issue**, because jeff already filed it: ROCm/rocm-systems#16190 "[HIP] Async 2D/3D copies read a pageable host source after returning" (open, labels `bug`, `project: clr`, 2026-11-19, gfx1100, ROCm 10.1 to 10.3 nightly, root cause in `KernelBlitManager::writeBufferRect`/`writeImage` pinning the caller's pages, plus a Windows gfx1151 reproduction by another user). A new issue would duplicate it. If jeff wants the gfx942 data on it, a comment draft (his call to post):

====
Also reproduced on gfx942 (MI300X) with ROCm 10.2.0 (TheRock Python packages). `hipMemcpy2DAsync` from a pageable `std::vector`, overwritten right after the call, delivers the overwritten bytes at every size from 9 B (9x1) to 16 MiB (4096x4096), with the stream idle and with it busy behind a running kernel; `hipMemcpyAsync` of the same buffers delivers the original bytes in every case, and `AMD_SERIALIZE_COPY=3` makes every 2D case correct. In CV-CUDA this shows up as intermittent test failures where a test frees its upload buffer before synchronizing (CVCUDA/CV-CUDA#309), all of which pass on CUDA.
====

#### b. Audit of shipped code (`src/`, `python/`)

Every `cudaMemcpy*Async` call site (50 lines; `cudaMemcpyAsync`, `cudaMemcpy2DAsync`, `cudaMemcpy3DAsync`; no `ToArray`/`ToSymbol`/peer async copies exist; the compat header maps them one to one to the HIP calls):

| direction | sites | verdict |
|---|---|---|
| H2D, `cudaMemcpyAsync` (1D) | `nvcv/src/priv/ImageBatchVarShape.cpp:240,244` (host buffers from `allocHostMem`), `TensorBatch.cpp:128` (pinned), `OpBoxBlur.cu:769` (`cudaMallocHost`), `OsdContext.hpp:87` (`cudaMallocHost`), `OpHQResizeKernel.cuh:3599` (pinned allocator), `OpHQResizeBatchWrap.cuh:393`, `OpRandomResizedCrop.cu:1021,1177` (`std::malloc`, reused per call), `OpPillowResize.cu:3116` (`ws.hostMem`), `OpInpaint.cu:894` (stack array `K[9]` that dies on return) | safe on HIP: the reproducer shows a 1D pageable upload is staged before the call returns, idle or busy, from 9 bytes up, so freeing or reusing the source afterwards is fine, as on CUDA. Pinned sources are only reused after the next call, as on CUDA. |
| H2D, 2D or 3D | none | -- |
| D2H into pageable, 1D or 2D | `OpAdaptiveThreshold.cu:855`, `OpMedianBlur.cu:886`, `OpErase.cu:336,338,349`, `OpInpaint.cu:886`, `OpFindHomography.cu:1424` | safe: each destination is a local that the same function reads only after `cudaStreamSynchronize` |
| D2H, Python `Image.cpu()` (`python/mod_cvcuda/nvcv/Image.cpp:1372`) | pinned staging, drained before the `memcpy` out, kept alive if the drain fails | safe |
| D2D (`OpBndBox`, `OpBoxBlur`, `OpCenterCrop`, `OpCustomCrop`, `OpCvtColor`, `OpErase`, `OpGammaContrast`, `OpGaussianNoise`, `OpInpaint`, `OpMorphology`, `OpReformat`, `OpStack`, `OpWarpAffine`, `OpWarpPerspective`) | 25 | not affected (no host memory) |

No shipped site is affected, so no library change. The Python bindings call no async host-to-device copy at all.

#### c. Tests (`863bc240`)

Each upload source now lives in a container declared before the upload loop, so it outlives the `cudaStreamSynchronize`: `RunPadAndStackPlanarParity` (interleaved source and planar temporary, `hostSrc` with `reserve`), `OpPadAndStackF16.correct_output` (`srcHalfVec`), `OpColorTwistPlanarVarShape` (`srcPlanes`), `InterpolationVarShapeWrapTest.correct_shift` (`dstVec` per image). No synchronization added, data unchanged. Other tests in the same files were checked: `RunPadAndStackConstantGold` (`source[b]` persists), `OpPadAndStack.correct_output`, the ColorTwist interleaved uploads (`srcHwc[z]` persists), `TestBorderVarShapeWrap.cpp` (`srcVec[i]` persists) and the GammaContrast var-shape uploads (`srcVec[i]` persists) were already correct. The repeated runs below showed no other member of the family.

### Family 3: `TypeTraitsMakeTypeVectorTest/3` (signed char)

HIP's headers (`amd_hip_vector_types.h` in the 10.2 SDK): `using char1 = HIP_vector_type<char, 1>;` .. `char4` (lines 1259-1262), so the members are plain `char`, while `make_char1`..`make_char4` take `signed char` arguments (`DECLOP_MAKE_ONE_COMPONENT(signed char, char1)`, line 1535). CUDA's `vector_types.h` declares `char1`..`char4` with `signed char` members. Measured (`agent_space/charvec/char_vec.hip`, builds with nvcc too): HIP prints `char1 char, char2 char, char3 char, char4 char`; `signed char *p = &v.x;` for a `char4 v` fails to compile on HIP (`cannot initialize a variable of type 'signed char *' with an rvalue of type 'char *'`), and it compiles with CUDA. HIP's C++ language extensions page names `char1`..`char4` only through the `<type>i` naming rule and does not say whether the element is `char` or `signed char`, nor list a difference from CUDA. No existing issue in ROCm/rocm-systems, ROCm/HIP or ROCm/clr (searched "char4", "signed char vector", "HIP_vector_type char", "make_char4 signed char").

Decision: change the test, not the traits. The port's `BaseType<char1..4> = char` is the only correct trait on HIP: `GetElement` returns a `BaseType<T>&` bound to `.x`, and with `signed char` it does not compile (the reason the port chose it). `MakeType<signed char, N>` must name a type that exists, and HIP has no vector type with `signed char` members, so the round trip `signed char -> char4 -> signed char` the test asserts cannot hold on HIP, whatever the traits say. The library's own S8 paths (`OpConvertTo`, `OpNormalize`, `OpCopyMakeBorder`, `OpReformat`, `OpPillowResize` with `signed char`) already compile and pass on HIP with these traits. `6f863a0e` makes the test expect `char` for a `signed char` vector type under `__HIP_PLATFORM_AMD__ || USE_HIP` (the same guard the traits use), with a comment stating why; scalar `signed char` and every other type keep the original expectation, and the CUDA branch is the original line.

It does look like a HIP compatibility defect (CUDA source that takes `&v.x` as `signed char *`, overloads or specializes on the element type, or uses `decltype(v.x)` behaves differently or fails to compile), so a draft for jeff (his to file; not filed):

Title: `[HIP] char1-char4 have char members, not signed char as in CUDA`

Labels: `bug`, `project: clr` (the header is `hipamd/include/hip/amd_detail/amd_hip_vector_types.h`; `project: hip` also exists if jeff prefers it)

Body:
====
My agent came up with this analysis, but I've read and approved it.

**Versions:** ROCm 10.2.0 (TheRock Python packages, `hip/amd_detail/amd_hip_vector_types.h`), gfx942; the header is target-independent.

**Problem:** HIP declares `char1` to `char4` as `HIP_vector_type<char, N>`, so their members are plain `char`. CUDA's `vector_types.h` declares them with `signed char` members. HIP's own `make_char1` to `make_char4` take `signed char` arguments. CUDA code that depends on the element type behaves differently or fails to compile under HIP: `signed char *p = &v.x;` for a `char4 v` is rejected (`cannot initialize a variable of type 'signed char *' with an rvalue of type 'char *'`), and templates or traits keyed on `decltype(v.x)` see `char` where CUDA gives `signed char`. CV-CUDA's type-trait tests hit this: `MakeType<signed char, 4>` is `char4`, whose base type is `signed char` under CUDA and `char` under HIP. The HIP documentation does not mention the difference.

**Reproducer:** `hipcc char_vec.hip && ./a.out` (the same file builds with nvcc)
```cpp
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif
#include <cstdio>
#include <type_traits>

template<class V>
static const char *ElementName()
{
    using E = std::remove_reference_t<decltype(V{}.x)>;
    return std::is_same_v<E, signed char> ? "signed char" : std::is_same_v<E, char> ? "char" : "other";
}

int main()
{
    std::printf("char1 %s, char2 %s, char3 %s, char4 %s\n", ElementName<char1>(), ElementName<char2>(),
                ElementName<char3>(), ElementName<char4>());
    return 0;
}
```
**Expected (CUDA):** `char1 signed char, char2 signed char, char3 signed char, char4 signed char`. **Actual (HIP):** `char1 char, char2 char, char3 char, char4 char`.

**Suggested fix:** declare `char1` to `char4` as `HIP_vector_type<signed char, N>` (matching CUDA and HIP's own `make_charN` signatures), or document the difference if it is intended.
====

The CUDA expectation in the draft comes from CUDA's `vector_types.h`, not from a run; the primary can confirm it by building the same file with nvcc on the H100 before jeff files it.

### Commits (on `release/0.19.0.amd0`, on top of `26b161bd`)

| sha | title |
|---|---|
| `86ef60fa` | Accept either rounding at gamma ties in the var-shape integer test |
| `863bc240` | Keep pageable upload sources alive until the stream syncs in tests |
| `6f863a0e` | [ROCm] Expect HIP's char vector base type in the MakeType test |

The first two touch shared test code and name no HIP API, so no `[ROCm]` prefix; the third adds a HIP-only branch. All three are test-only, standard C++ (the first uses `std::pow`, `std::abs`, `std::floor` and a C++17 hex-float literal; the file already needs C++20 for `std::ranges`), AI disclosure, fenced Test Plan, no trailer. CUDA path: the CUDA build compiles the first two exactly as on HIP and the `#else` branch of the third is the original line. The primary runs the nvcc compile check.

### Build (documented command, from an empty directory, `LD_LIBRARY_PATH` and `PYTHONPATH` unset)
```
CVCUDA_BUILD_JOBS=96 utils/timeit.sh CV-CUDA-0.19 compile -- <src>/build.sh release <job>/build-rel -DUSE_HIP=1 \
  -DCMAKE_HIP_ARCHITECTURES=gfx942 -DCMAKE_PREFIX_PATH="$ROCM_PATH;<r5>/deps/prefix" -DPYTHON_VERSIONS="3.12;3.14t"
# rc=0, 417/417 at 6f863a0e (host ccache warm); repaired wheel cp312.cp314-cp312.cp314t (job-local, not a release asset)
```
An iteration tree (`<job>/build-it`, same command at `26b161bd`) reproduced the three families before the edits: `d1d45083` failed (element 109, 15712 vs 15711), and gave the dump above.

### Tests (`build-rel` at `6f863a0e`, `LD_LIBRARY_PATH` unset)
C++, every `run_tests.sh` binary, each `NVCV_LEAK_DETECTION=abort utils/timeit.sh CV-CUDA-0.19 test -- env -u LD_LIBRARY_PATH NVCV_LEAK_DETECTION=abort <job>/build-rel/bin/<t>`:
```
cvcuda_test_cuda_architecture_policy   # Ran 14 tests, OK
cvcuda_test_package_config             # Ran 2 tests, OK
nvcv_test_types_system                 # 2248 run: 2247 passed, 1 skipped, 0 failed
nvcv_test_types_system_version_commit  # 1/1 passed
nvcv_test_types_unit                   # 700/700 passed
nvcv_test_cudatools_system             # 1188/1188 passed (was 1178 passed, 10 failed at 1a59c862)
cvcuda_test_system_smoke               # 14/14 passed
cvcuda_test_system                     # 7967 run: 7947 passed, 20 skipped, 0 failed, 486 s (was 7933/20/14 at 1a59c862)
cvcuda_test_system_hqresize_env        # 195 run: 193 passed, 2 skipped (three sub-runs) + 1/1
cvcuda_test_unit                       # 80 run: 79 passed, 1 skipped (StreamIdTest.HandleReuse)
```
The families, repeated:
```
for r in 1 2 3 4 5; do <job>/build-rel/bin/cvcuda_test_system --gtest_filter='*GammaContrast*:*PadAndStack*:*ColorTwist*'; done
    # each run: 247 run, 246 passed, 1 skipped (OpGammaContrast.ada_planar_u8_tensor_launch, "Requires SM89"), 0 failed
for r in 1 2 3; do <job>/build-rel/bin/nvcv_test_cudatools_system; done
    # each run: 1188/1188 passed
```
The same loops on `build-it` after the edits: 5 of 5 and 3 of 3 clean as well. The 20 skips of `cvcuda_test_system` are the count of every gfx942 record; no failure outside the families appeared, so nothing was stopped or skipped.

Python, release tree, real runner (r5 test venvs read-only, empty per-version `CUPY_CACHE_DIR`):
```
env -u PYTHONPATH -u LD_LIBRARY_PATH PATH=<r5>/testbin-3.12:/usr/local/bin:/usr/bin:/bin NVCV_LEAK_DETECTION=abort \
  utils/timeit.sh CV-CUDA-0.19 test -- bash <job>/build-rel/bin/run_tests.sh cvcuda,python
    # 13365 passed, 450 skipped, 0 failed, 224 s; HIPRTC_ERROR_COMPILATION 0
env -u PYTHONPATH -u LD_LIBRARY_PATH PATH=<r5>/testbin-3.14t:/usr/local/bin:/usr/bin:/bin NVCV_LEAK_DETECTION=abort \
  utils/timeit.sh CV-CUDA-0.19 test -- bash <job>/build-rel/bin/cvcuda_test_python <src>/tests/cvcuda/python -rfEs \
  -o faulthandler_timeout=900 --deselect projects/CV-CUDA-0.19/src/tests/cvcuda/python/test_multi_threading.py::test_parallel_resource_submit
    # 13467 passed, 347 skipped, 1 deselected, 0 failed, 480 s; HIPRTC_ERROR_COMPILATION 0
PYTHONPATH=<job>/build-rel/python3 CVCUDA_FREE_THREADING_PROBE=<job>/build-rel/lib/libcvcuda_free_threading_probe.so NVCV_LEAK_DETECTION=abort \
  utils/timeit.sh CV-CUDA-0.19 test -- <r5>/testbin-3.14t/python3.14t -X faulthandler -m pytest -q -rfEs -p no:cacheprovider <src>/tests/cvcuda/python/test_free_threading_acceptance.py
    # 120 passed, 3 skipped (requires 2 GPUs), 257 s
```
All three equal the gfx942 records at `1a59c862`/`26b161bd` exactly. `test_parallel_resource_submit` deselected for the reason recorded there (384 threads on this host).

### Gates
`jargon.py --port CV-CUDA-0.19`: clean. `check.py commits`: ok. `prose.py` on the three bodies: clean. `git diff --check 26b161bd..HEAD` clean, no non-ASCII; clang-format 14.0.6 `--dry-run` on the five changed files: no diagnostic. Titles 65/66/62. Integrity: `git -C projects/CV-CUDA-0.19/src status --porcelain --untracked-files=no` empty. Pushed `26b161bd..6f863a0e` to `release/0.19.0.amd0` (plain push; `ls-remote` shows `6f863a0e`); `advance-head CV-CUDA-0.19 6f863a0e791bd5f3aa4a57d3505c9e7d288e5b65`; stage `delta-ported` for the reviewer.

Still owed: the CUDA compile check of the three test files (primary, nvcc); optionally `gamma_tie.cu`, `pageable_async.cu` and `char_vec.hip` (as `.cu`) on the H100 to confirm the CUDA side of each reading; the re-review; revalidation on gfx90a and gfx1100 at the new head. For jeff: the #16190 comment draft and the HIP `char1`-`char4` issue draft above (neither posted).

## Lesson for cuda-to-rocm: HIP's __powf is the accurate powf, so integer outputs can land on the other side of a rounding tie
On ROCm, `__powf` is `__ocml_pow_f32`, the same full-accuracy routine as `powf` (faithfully rounded, not correctly rounded), while CUDA's `__powf` is the approximate `ex2.approx(y * lg2.approx(x))`. A kernel that computes an integer output as `round(powf(x, g) * scale)` in float can therefore produce a different integer on AMD for an input whose exact result lies within a float ULP or two of a .5 tie, even though the AMD value is closer to exact. A test that compares such outputs bit-exactly against a double-precision host reference passes on CUDA only while CUDA's error happens not to cross a tie for its seeded inputs. To diagnose a one-element integer mismatch in a pow-based op, dump the element's input, parameters, the device `powf` result in hex and the exact value in double: if the device product is exactly a .5 tie (or within float error of it) and the reference rounds the exact value the other way, the fix belongs in the test's comparison (accept either neighbor near a tie), not the kernel. Also check the element size before reading a "pixel index" in a byte-vector comparison: a U16 image compared as bytes reports byte indices and byte values.

## NVIDIA side of the fix round's reproducers (primary, H100, 2026-12-09)

The porter's three files (`pageable_async.cu` generated from the `.hip` file with the porter's `sed` command, `char_vec.cu`, `gamma_tie.cu`), each built with `nvcc -O2 -arch=sm_90 -std=c++17` (CUDA 13.3) and run on an H100 80GB HBM3 (driver 590.48.01) in one bounded Slurm job. Script: primary's `agent_space/nvchk/run.sh`.
- `pageable_async`: **0 bytes read after the call returned in every row**. That covers `MemcpyAsync` and `Memcpy2DAsync`, idle and busy, from 9 B up to 16 MiB. CUDA reads a pageable 2D source before returning; gfx942 reads it later at every size (porter's table). This matches ROCm/rocm-systems#16190.
- `char_vec`: `char1 signed char, char2 signed char, char3 signed char, char4 signed char`, which confirms the CUDA expectation in the porter's HIP issue draft. HIP prints `char` for all four.
- `gamma_tie` (input 18313, gamma `0x1.eda552p-1`; exact result x255 = 15711.4986):
  - CUDA `__powf` = `0x1.ece8e2p+5`, which is 2 ULPs below the correctly rounded `0x1.ece8e6p+5`. Times 255 that is 15711.497, stored as 15711.
  - CUDA `powf` = `0x1.ece8e6p+5`, correctly rounded.
  - HIP's `__powf` and `powf` (OCML) both give `0x1.ece8e8p+5`, 1 ULP above. Times 255 that is exactly 15711.5, stored as 15712.
  - So the CUDA operator stays on the reference's side of the tie through an approximate intrinsic that errs downward, and HIP crosses it with a value closer to exact. The device results differ only at this tie, which is what the porter's tie-tolerant comparison allows.

## CUDA no-regression compile at 6f863a0e (job-local nvcc 12.8, 2026-12-09)
RESULT: **PASS, no regression on the CUDA path.** The release-line head `6f863a0e` (`release/0.19.0.amd0`; the round `26b161bd..6f863a0e` is `86ef60fa` gamma tie tolerance, `863bc240` pageable upload sources kept alive, `6f863a0e` HIP-guarded MakeType expectation) and the baseline `3c06df7f` (`mirror-v0.19` tip; `git ls-remote` of upstream gives the same sha for `refs/tags/v0.19.0`) both configure, compile, link and build the repaired `cvcuda_cu12-0.19.0-cp312.cp314-cp312.cp314t-manylinux_2_38_x86_64.whl` with nvcc 12.8, `-DPYTHON_VERSIONS="3.12;3.14t"` and tests on, so the free-threading probe and both binding sub-builds compile for CUDA. `cvcuda_test_system` and `nvcv_test_cudatools_system` (the two binaries holding the changed tests) compile and link at the head. Both trees give the same diagnostics and neither has a compiler warning; all 712 build commands are identical. All 79 CUDA objects and `libcvcuda.so.0.19.0` have identical normalized SASS. The wheels have identical METADATA, WHEEL and member list. Host code differs in 16 objects: the 12 earlier entries explain (same per-file counts) and exactly the 4 test objects this round edited; recompiling the 5 changed test files at `26b161bd` with the identical commands shows the CUDA branch of the type-trait test compiles to the same code (only `__LINE__` immediates move, +8) and the other four change only in the edited test functions plus GCC inlining knock-on inside the same objects. Compile and link only, no GPU of any kind. Not a pipeline role: no lock, stage or platform state touched, nothing pushed to the fork, no `gh` writes. Host: the mi355 fleet host (nvcc needs no GPU).

Source check first: `git diff --stat 26b161bd 6f863a0e` lists only `tests/cvcuda/system/TestOp{ColorTwist,GammaContrast,PadAndStack}.cpp`, `tests/nvcv_types/cudatools_system/TestInterpolationVarShapeWrap.cpp` and `tests/nvcv_types/cudatools_system/TestTypeTraits.cpp`. `unifdef -UUSE_HIP -U__HIPCC__ -U__HIP_PLATFORM_AMD__` of each: the four behavior changes are visible to CUDA as intended (no HIP guard; shared test code); for `TestTypeTraits.cpp` the only CUDA-visible change from `26b161bd` is line 237 `EXPECT_TRUE((std::is_same_v<typename TestFixture::BaseType, ...>))` becoming `using ExpectedBaseType = typename TestFixture::BaseType;` plus `EXPECT_TRUE((std::is_same_v<ExpectedBaseType, ...>))` (lines 243 and 245 at the head). That is a type alias of the same type, not the textually original line; preprocessing the head file with the CUDA build's exact command (`-E`) confirms the `#else` branch is the one compiled (no `__HIP_PLATFORM_AMD__` or HIP header in the output).

Toolchain (all job-local, the `26b161bd` entry's setup repeated in this job). The CUDA 12.8.1 runfile `cuda_12.8.1_570.124.06_linux.run` was hard-linked from the earlier nvcc job's download directory on this host into `<job>/dl` (md5 `e281945bf4ea42788db29457ebc1e6ae`, NVIDIA's value) and unpacked with `sh <runfile> --extract=<job>/cudax --tmpdir=<job>/tmp` only (no install step, no `--toolkitpath`). 25 components were merged with `cp -al` into `<job>/cuda` (every `cuda_*` and `lib*` tree except `cuda_documentation`, `cuda_demo_suite`, `cuda_gdb`, `cuda_nsight`, `cuda_nvvp`, `cuda_sandbox_dev`), with `include`/`lib64` links to `targets/x86_64-linux`. nvcc `V12.8.93` (`cuda_12.8.r12.8/compiler.35583870_0`), with its own `cuobjdump`. `ls -la /usr/local` was identical before the extract and at the end of the job, and `/usr/local/cuda` still resolves to the image's `/usr/local/cuda-12.8`; neither build's `CMakeCache.txt` or `build.ninja` mentions `/usr/local/cuda`. No driver: `LIBRARY_PATH=<job>/cuda/lib64/stubs`, and `LD_LIBRARY_PATH=<job>/cv/cudastub` (`libcuda.so.1` -> the stub) for the wheel step's `nanobind.stubgen` import. gcc 13.3.0, cmake 3.31.6, ninja 1.13.0. Python 3.12.15 and 3.14.8t (GIL disabled) from `uv python install --no-bin 3.12 3.14t` (uv 0.12.23) with `UV_PYTHON_INSTALL_DIR=<job>/pythons`, each with a venv under `$FLEET_VENV/pyenvs/build-<v>` holding `nanobind==3.0.1`, numpy 2.5.5 and typing_extensions, exposed as `python3.12`/`python3.14t` wrappers in `<job>/pybin`. `python3` (used by `build_wheels.sh`) wraps the job venv's 3.11.17 with `nanobind==3.0.1`, `build` 1.5.0, `auditwheel` 6.8.2, `patchelf` 0.19.3, setuptools 79.0.1 and `wheel` 0.48.0. googletest v1.14.0 with gmock built into `<job>/cv/gtest`. `git lfs pull` in each clone for `src/nvcv/util/stubs/*_stub.so`. Trees: `<job>/cv/head` detached at `6f863a0e791bd5f3aa4a57d3505c9e7d288e5b65` and `<job>/cv/base` detached at `3c06df7feb75510c3e4a80dfd6da30b8fbed0dd6`, neither with modified tracked files.

Commands: the `26b161bd` entry's, unchanged (sm_80 only, 32 jobs per tree, both trees concurrently):
```
unset PYTHONPATH VIRTUAL_ENV
export PATH=<job>/pybin:<job>/venv/bin:<job>/cuda/bin:/usr/bin:/bin
export CUDAToolkit_ROOT=<job>/cuda CUDACXX=<job>/cuda/bin/nvcc CMAKE_PREFIX_PATH=<job>/cv/gtest GTEST_ROOT=<job>/cv/gtest
export LIBRARY_PATH=<job>/cuda/lib64/stubs LD_LIBRARY_PATH=<job>/cv/cudastub CCACHE_DISABLE=1 TMPDIR=<job>/tmp
cmake -S <tree> -B <tree>/build-cuda -G Ninja -DUSE_HIP=OFF -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CUDA_COMPILER=<job>/cuda/bin/nvcc -DCUDAToolkit_ROOT=<job>/cuda \
  -DCMAKE_PREFIX_PATH=<job>/cv/gtest -DGTest_DIR=<job>/cv/gtest/lib/cmake/GTest \
  -DBUILD_PYTHON=ON "-DPYTHON_VERSIONS=3.12;3.14t" -DBUILD_TESTS=ON -DBUILD_TESTS_CPP=ON -DBUILD_TESTS_PYTHON=ON \
  -DBUILD_TESTS_WHEELS=OFF -DBUILD_BENCH=OFF -DBUILD_DOCS=OFF -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DPUBLIC_API_COMPILERS= -DCVCUDA_BUILD_JOBS=32
MOAT_PYTHON=<wrapper> utils/timeit.sh CV-CUDA-0.19 cuda-compile -- cmake --build <tree>/build-cuda -j32 -- -k 0
```
Isolating the round: the five changed test sources were also compiled at `26b161bd` (a worktree of the head clone) with the head tree's exact `ninja -t commands <obj>` line, run from a scratch directory so the relative `-o` path is the same, and the head sources the same way; the head recompile is instruction-identical to the build's objects.

Results:
- Configure: rc=0 on both. The log differences are line numbers only, as at `26b161bd`: `ConfigCompiler.cmake` "gcc-11 not found" warnings at `:114` from `CMakeLists.txt:214` (head) vs `:108` from `:110` (base); `BuildPython.cmake` dev warnings at `268/282/289/302` vs `202/216/223/236`, from `:268` vs `:145`. "Manually-specified variables were not used by the project: USE_HIP" on the base only, as expected.
- Build: rc=0 on both, first attempt, 438 steps (216.4 s head, 214.8 s base), wheel step included. Both repaired wheels: `Python Tag: cp312.cp314`, `ABI Tag: cp312.cp314t`. The same 14 entries in `bin/`, including `cvcuda_test_system` (53,192,456 bytes head, 53,175,872 base) and `nvcv_test_cudatools_system` (22,293,400 head, 22,280,968 base).
- Diagnostics: `grep -iE 'warning|error'` over each build log, paths normalized and ninja progress lines dropped, gives the same 10 lines on both (the two `CMake Warning (dev) at CMakeLists.txt:24 (find_package)` sub-configure warnings with their CMP0144 text, plus the setuptools `install_requires`/`license` overwrite lines). **No compiler warning on either tree**, so the new test code (`std::pow`/`std::abs`/`std::floor`, the hex-float literal, `emplace_back` references) compiles clean under g++ 13 with the project's `-Wall` set.
- Build graph and flags: `ninja -t commands all` for the top level and both Python sub-builds, tree path normalized and `-MD`/`-MF` dropped: all 712 commands identical.
- Device code: `cuobjdump -sass` (12.8) on all 79 `.cu.o` and on `libcvcuda.so.0.19.0`, normalizing the path-derived `_GLOBAL__N__`, `_cu_<hash>`, `__nv_static_` and `_INTERNAL_` name parts: **80 identical, 0 different, 0 unmatched**; 25,585,727 SASS lines across the objects, 29,168,892 lines and 19,383 functions in the library, the same counts as the four earlier entries. The test changes are host-only `.cpp` files, so no device code could move.
- Host objects (`.text*`, `.rodata*`, `.nv_fatbin` of all 745 `.o`, both sub-builds included, path and path-derived names normalized): 671 identical, 58 `cvcuda_priv` `.cu.o` differ only in raw `.nv_fatbin` bytes (path-derived module hash), 16 differ in host code. 12 are the earlier entries' set with the same changed-instruction counts (`OpFindHomography.cu.o` 2, `TestOpFindHomography.cpp.o` 101, `TestOpMedianBlur.cpp.o` 240, `TestOpMerge.cpp.o` 2, `TestOpPosterize.cpp.o` 99, `TestOpSolarize.cpp.o` 80, `TestOpSplit.cpp.o` 2, `DeviceFullTensorWrap.cu.o` 32, `DeviceTensorWrap.cu.o` 128, `TestCheckError.cpp.o` 1, each 0 after normalizing immediates; `TestMathOps.cpp.o` 51,850 vs 51,854 with the documented `346c50e7` residue; `TestTypeTraits.cpp.o` 70,379 on both). The other 4 are this round's edits: `TestOpColorTwist.cpp.o` (138,188 vs 138,349 instructions), `TestOpGammaContrast.cpp.o` (95,457 vs 94,765), `TestOpPadAndStack.cpp.o` (77,558 vs 75,606), `TestInterpolationVarShapeWrap.cpp.o` (65,002 vs 64,010).
- The round in isolation (`26b161bd` vs `6f863a0e` recompiles; each `26b161bd` object is instruction-identical to the baseline build's, so the baseline equals the previous head for these files):
  - `TestTypeTraits.cpp.o`: 533 functions on both, **0 changed after normalization**. The 210 raw instruction differences are all `mov`/`movl` of `__LINE__` immediates moving by 8 (`$0x201` -> `$0x209`, ...), from the 8 lines the HIP block adds; the one differing `.rodata` section differs only in the embedded source path. The `EXPECT_TRUE` text never reaches the object (the condition is a compile-time `true`). So the CUDA branch compiles exactly as the original line did.
  - `TestOpGammaContrast.cpp.o`: the changed body is `OpGammaContrast_varshape_correct_output_Test::TestBody()` (2,130 -> 2,955 instructions, the new `ExpectGammaVarShapeIntegerOutput<uint8_t/uint16_t>` inlined into it), plus `.cold` clones, gtest helper clones and a `basic_string::replace` out-of-line copy that GCC now inlines.
  - `TestOpPadAndStack.cpp.o`: `RunPadAndStackPlanarParity<T>` for all five `T` (+310 to +365 instructions each) and `OpPadAndStackF16_correct_output_Test::TestBody()` (1,907 -> 2,058), plus head-only `vector<vector<...>>::reserve`/`emplace_back` and the inlining knock-on in the file's other helpers.
  - `TestOpColorTwist.cpp.o`: the four `RunColorTwistVarShapePlanarParity<...>` instantiations (+3 to +8 instructions), plus inlining/clone knock-on in the file's other test bodies and upload helpers (same 515 functions on both).
  - `TestInterpolationVarShapeWrap.cpp.o`: every `InterpolationVarShapeWrapTest_correct_shift_Test<...>::TestBody()` instantiation (the `TYPED_TEST` body changed), plus head-only `vector<vector<uint8_t>>(n)` and `vector<uint8_t>::_M_fill_assign`.
  These are the commits' documented intent; nothing outside the four test objects moved.
- Outputs: `libcvcuda.so.0.19.0` exports the same 217 dynamic symbols; `libnvcv_types.so.0.19.0`, `libcvcuda_free_threading_probe.so`, `cvcuda-config.cmake` and `cvcuda-config-version.cmake` byte-identical.
- Wheel: same name. `METADATA` (`Name: cvcuda-cu12`, `Version: 0.19.0`, `Requires-Python: >=3.10, <3.15`) and `WHEEL` (four tags `cp312/cp314 x cp312/cp314t`) byte-identical. Same 22 members with the same sizes, apart from auditwheel's content hash in the `libcvcuda-<hash>.so.0.19.0` name (`8636a43e` head, `68166659` base). Four members differ in bytes: both `_cvcuda.cpython-{312,314t}-...so` have identical `.text`, `.rodata` and `.data.rel.ro` (path-normalized) and identical NEEDED/RUNPATH (hash-normalized); `RECORD` differs only in the lines of those three files; the hashed `libcvcuda` has identical normalized SASS (29,168,892 lines). Wheel sizes 52,456,505 bytes (head, sha256 `d52d8594...`) and 52,452,919 bytes (base, sha256 `0ce31691...`), job-local and unpublished.

No port regression, so no fix is proposed. One wording point for jeff, not a regression: the porter's note for `6f863a0e` says the `#else` branch "is the original line"; it is an equivalent alias (`using ExpectedBaseType = typename TestFixture::BaseType;` then the original assertion on `ExpectedBaseType`), which compiles to the same code as shown above. If the literal original line is wanted, the `#else` branch could carry the original `EXPECT_TRUE` verbatim and the `#if` branch its own assertion; nothing was changed or pushed. Scratch (job directory, not committed): `<job>/cv/scripts/{build.sh,sass.sh,cmp.py,immcheck.sh,secs.py,recompile.sh,fdiff.py,moatpy}`, logs `<job>/cv/{head,base}.{configure,build}.log`, `cmp.out`, SASS dumps `<job>/cv/sass-{head,base}`, isolated recompiles `<job>/cv/rc-{head,prev}`, unpacked wheels `<job>/cv/whl-{head,base}`. The two `cuda-compile` lines this job added to `stats.jsonl` are the two builds.
## Review 2026-12-09 (reviewer, linux-gfx1100): release-line delta 26b161bd..6f863a0e

VERDICT: **review-passed** at `6f863a0e791bd5f3aa4a57d3505c9e7d288e5b65`. No blocking finding. All three commits are test-only, the library and Python sources are unchanged, and each fix matches its cause, which I reproduced on gfx1100.

Host: Radeon RX 7900-class gfx1100 (wave32), `HIP_VISIBLE_DEVICES=1` (dispatcher pin, every GPU idle at start), every GPU run under `ulimit -c 0`. ROCm 10.2.0 TheRock venv from the earlier val2 job on this host (`rocm-sdk-devel` 10.2.0, `rocm-sdk-device-gfx1100` 10.2.0) used read-only as `ROCM_PATH`, plus its googletest prefix. Fresh fork clone (`GIT_LFS_SKIP_SMUDGE=1`, `release/0.19.0.amd0` at `6f863a0e`). Build: `build.sh release <job>/work/build-rel -DUSE_HIP=1 -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_PREFIX_PATH="$ROCM_PATH;<val2>/deps/prefix" -DBUILD_PYTHON=OFF -DBUILD_PYTHON_WHEEL=OFF`, rc=0. Python was off because the delta touches only C++ tests.

### 86ef60fa (GammaContrast tie)
- I re-ran the cause on gfx1100 (`hipcc -O3 -ffp-contract=on --offload-arch=gfx1100`, the porter's `gamma_tie` from notes plus a `powprobe` that also calls `__ocml_pow_f32` and the native `v_log`/`v_exp` chain). Results were identical to gfx942: for x = 18313/255 and gamma `0x1.eda552p-1`, `__powf`, `powf` and `__ocml_pow_f32` all return `0x1.ece8e8p+5` (+0.977 ULP from exact), `*255f` = 15711.5 exactly, and rint gives 15712. The native exp2(g*log2) chain gives `0x1.ece8ep+5` (-3.0 ULP), and rint gives 15711. The SDK's `__clang_hip_math.h:329` defines `__powf` as `__ocml_pow_f32`. Input 18313 exceeds 255, so the failing case is the U16 row (`{17, 9, 2, U16, 1.2, false}`; it is the only U16 row in the suite).
- The operator (`OpGammaContrast.cu:278` and the others) computes `SaturateCast<D>(cuda::pow(tmp, gamma) * 255.0f)`, and `DevicePowImpl` (`MathWrappersImpl.hpp:347`) maps it to `__powf`, CUDA's approximate intrinsic. The public header promises bit-exactness only between the scalar and tensor gamma device paths (`OpGammaContrast.h:150`), never against a correctly rounded reference. The tensor tests already accept a difference of 1 for integer outputs. A test fix is therefore right. A library change that imitated CUDA's `ex2.approx`/`lg2.approx` would only move which elements land near a tie.
- Tolerance: `nearTie` is `|frac(exact) - 0.5| <= exact * 2^-20`, and only then is +-1 accepted. Every other element is still compared exactly, so an off-by-one away from a tie (truncation instead of rint, a wrong gamma index, a stride error) still fails on most elements. The window is about 8 to 16 float ULPs of the product. At large U16 outputs (about 65535, window 0.06) that matches the error scale of CUDA's `__powf` (an absolute error of about 2^-20 in `y*lg2(x)` near log2 8 becomes a relative error of about 2^-20.5 in the result), so the window is not looser than the intrinsic the operator uses. The comparator's `exact` uses the gold's own input conversion (`(src + 0.0f) / 255.0f`). Both vectors are packed with no row padding (`srcRowStride` = `dstRowStride` = width * pixel stride), so the element index lines up with `srcVec[i]`. Per-channel gamma indexing matches `GammaContrastVarShapeCpuOp`. CUDA results stay exact everywhere outside the near-tie band, and CUDA already matched exactly there.

### 863bc240 (pageable 2D uploads)
- I ran the notes reproducer on gfx1100 with ROCm 10.2. Every 1D `hipMemcpyAsync` row (9 B to 16 MiB, idle and busy) reads 0 bytes late. Every 2D `hipMemcpy2DAsync` row (9x1 to 4096x4096, idle and busy) reads every byte late. This confirms the porter's 1D-staged, 2D-not reading on a second architecture.
- Coverage: I checked every `cudaMemcpy2DAsync`/`cudaMemcpy3DAsync` call site in `tests/` (27 files). Outside the four fixed sites, each host source is a container declared before its loop or a function-scope local that lives past the `cudaStreamSynchronize` (`srcVec[i]`, `transMatrixHostVec[i]`, `ksizeVecs`, `shiftVecs`, `transforms[i]`, `matrix`, `samples.inCpu`, `srcVec[z] + planeStride * p`, and the like). `FreeThreadingProbe.cpp` only names the callback IDs. My full `cvcuda_test_system` run (below) matches the H100 run exactly.
- Shipped code: `src/` and `python/` have no 2D or 3D host-to-device async copy. The three `cudaMemcpy3DAsync` sites set `kind = cudaMemcpyDeviceToDevice`. The 2D sites are device-to-device, or device-to-host into a buffer read after a sync (`OpErase.cu:336,338`, `OpMedianBlur.cu:886`, `OpAdaptiveThreshold.cu:855`, `Image.cpp:1372`). The 1D host-to-device sites rely on the staging confirmed above, and they are all small (descriptors and kernels), well inside the measured 16 MiB range. The audit holds.
- Note for anyone re-running `pageable_async.hip` on gfx11 (not a code finding): its `Spin` kernel uses `clock64()`. On gfx1100 that counter does not reach 200M cycles before wrapping, so the busy rows never finish (I killed it after more than 10 minutes). Use `wall_clock64()` (100 MHz on this card) with `20000000LL` for about 0.2 s. With that change the output is the table above. The gfx942 results in the notes are unaffected.

### 6f863a0e (char vector base type)
- `char_vec.hip` on gfx1100 prints `char1 char, char2 char, char3 char, char4 char`. The test guard `__HIP_PLATFORM_AMD__ || USE_HIP` is the one the traits use (`Metaprogramming.hpp:97`), and the `#else` line is the original assertion. `MakeTypeSupportedVectorTypes` combines the base types with `Values<0, 4>`, and the `NumComponents != 0` condition keeps the scalar `signed char` check original. No traits-side alternative exists: HIP has no vector type with `signed char` members, so `MakeType<signed char, 4>` can only be `char4`, and `BaseType<char4>` must be `char` for `GetElement`'s reference to bind.

### Commits and gates
- Titles are 66, 66 and 62 characters. Only `6f863a0e` carries `[ROCm]`, and it is the only commit that adds a HIP branch. Each body discloses the AI agent and has a fenced Test Plan. There is no `Co-Authored-By` or noreply trailer.
- `jargon.py --port CV-CUDA-0.19`: clean (after fetching `mirror-v0.19` into the clone). `check.py commits`: ok. `prose.py` on all three bodies: clean. `git diff --check 26b161bd..HEAD`: clean, ASCII only. `git -C src status --porcelain --untracked-files=no`: empty.

### Tests (gfx1100, own build at `6f863a0e`, `LD_LIBRARY_PATH` unset, `NVCV_LEAK_DETECTION=abort`)
```
for r in 1 2 3 4 5; do build-rel/bin/cvcuda_test_system --gtest_filter='*GammaContrast*:*PadAndStack*:*ColorTwist*'; done
    # each run: 247 run, 246 passed, 1 skipped (OpGammaContrast.ada_planar_u8_tensor_launch), 0 failed
for r in 1 2 3; do build-rel/bin/nvcv_test_cudatools_system; done
    # each run: 1188/1188 passed
build-rel/bin/cvcuda_test_system
    # 7967 run: 7949 passed, 18 skipped, 0 failed, 490 s (H100 upstream: 7949 passed, 18 skipped, 0 failed)
```
This host's `26b161bd` record failed these families on every run. Now none fails. Still owed outside this review: the nvcc compile check of the three test files (primary), and revalidation on gfx1100 and gfx90a at `6f863a0e`.

## Validation 2026-12-09 (linux-gfx90a, revalidate, head `6f863a0e` on release/0.19.0.amd0)

RESULT: **completed** at `6f863a0e791bd5f3aa4a57d3505c9e7d288e5b65`, **zero failures**. The delta since this platform's `26b161bd` record is the three test-only commits of the fix round above (`86ef60fa` GammaContrast tie-tolerant compare, `863bc240` pageable upload sources kept alive, `6f863a0e` HIP char vector expectation). `classify 26b161bd 6f863a0e` = `mixed` (5 test files), so a full run, no carry-forward. The copy-race, GammaContrast and cudatools families that failed every run at `26b161bd` now pass on every run, and the whole `cvcuda_test_system` equals upstream on the H100 (7949 passed, 18 skipped, 0 failed).

Host: MI250X (gfx90a, wave64), 128 CPUs, `HIP_VISIBLE_DEVICES=3` (dispatcher pin; `amd-smi process` idle on all four GPUs at start). Every GPU run under `ulimit -c 0`, one GPU process at a time. Toolchain reused read-only from this host's val2 job (the `26b161bd` record above): its `rocm[libraries,devel,device-gfx90a]==10.2.0` venv as `ROCM_PATH` (`_rocm_sdk_devel`), googletest v1.14.0 prefix, uv CPython 3.12.15 and 3.14.8t build venvs (`nanobind==3.0.1`, numpy, typing_extensions) exposed as `python3.12`/`python3.14t` wrappers in `<job>/pybin`, and its test venvs `run-3.12`/`run-3.14t` (`rocm[libraries,device-gfx90a]==10.2.0`, the cupy-14.2 release wheels `cupy_rocm_10_2-14.2.0+rocm10.2.amd0` from `/var/lib/jenkins/fleet/shared/manylinux/cupy-8783b15e1/`, pytest 9.1.1, numpy 2.5.5). Fork: fresh `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/0.19.0.amd0 https://github.com/AMD-Ecosystem/CV-CUDA.git projects/CV-CUDA-0.19/src` at `6f863a0e` (`ls-remote` = `6f863a0e`), lfs `pre-push` moved aside, `protect-fork` installed, local `mirror-v0.19`.

### Build (documented command, empty directory, `PYTHONPATH` and `LD_LIBRARY_PATH` unset)
```
PATH=<job>/pybin:<val2>/venv/bin:$ROCM_PATH/bin:/usr/local/bin:/usr/bin:/bin
CVCUDA_BUILD_JOBS=128 utils/timeit.sh CV-CUDA-0.19 compile -- <src>/build.sh release <job>/build-rel -DUSE_HIP=1 \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a -DCMAKE_PREFIX_PATH="$ROCM_PATH;<val2>/deps/prefix" -DPYTHON_VERSIONS="3.12;3.14t"
# rc=0, 316 s, no compile error (warnings only, as at 26b161bd)
# -> cvcuda_rocm10_2-0.19.0+rocm10.2.amd0-cp312.cp314-cp312.cp314t-manylinux_2_38_x86_64.whl (job-local; the two-version subset gets a cp tag, not a release asset)
## Validation 2026-12-09 (linux-gfx1100, revalidate, head `6f863a0e` on release/0.19.0.amd0)

RESULT: **completed** at `6f863a0e791bd5f3aa4a57d3505c9e7d288e5b65`. **Zero failures** in every C++ binary `run_tests.sh` runs and in the Python suite on 3.12 and 3.14t. The copy-race, GammaContrast and cudatools families that this platform's `26b161bd` record shipped with (19 + 9 failures) all pass, on the full runs and on every repeat. `cvcuda_test_system` equals upstream on the H100 exactly: 7949 passed, 18 skipped, 0 failed.

Host: AMD Radeon Pro W7800 48GB (gfx1100, wave32), 64 CPUs, `HIP_VISIBLE_DEVICES=3` (dispatcher pin; `amd-smi process` idle on GPU 3 before each GPU phase), every GPU run under `ulimit -c 0`, one GPU process at a time. ROCm: `rocm[libraries,devel,device-gfx1100]==10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/` into the job venv, `rocm-sdk init`, `ROCM_PATH=$(rocm-sdk path --root)` (`rocm_version.h` 10.2.0). Fresh fork clone: `GIT_LFS_SKIP_SMUDGE=1 git clone --branch release/0.19.0.amd0 https://github.com/AMD-Ecosystem/CV-CUDA.git projects/CV-CUDA-0.19/src` at `6f863a0e`, git-lfs `pre-push` moved aside, `protect-fork` installed, local `mirror-v0.19`. googletest v1.14.0 into `<job>/deps/prefix`. Interpreters: `uv python install --no-bin 3.12 3.14t` into `<job>/pythons` (3.12.15, 3.14.8 free-threading), build venvs `$FLEET_VENV/pyenvs/build-3.12` and `build-3.14t` with `nanobind==3.0.1`, numpy, typing_extensions, exposed as `python3.12`/`python3.14t` wrappers in `<job>/pybin`; job venv `nanobind==3.0.1`, `auditwheel` 6.8.2, `patchelf`, `build`, `wheel`.

### Build (documented command, from an empty directory, `LD_LIBRARY_PATH` and `PYTHONPATH` unset)
```
PATH=<job>/pybin:$FLEET_VENV/bin:$ROCM_PATH/bin:/usr/local/bin:/usr/bin:/bin CVCUDA_BUILD_JOBS=32 \
utils/timeit.sh CV-CUDA-0.19 compile -- <src>/build.sh release <job>/build-rel -DUSE_HIP=1 \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_PREFIX_PATH="$ROCM_PATH;<job>/deps/prefix" -DPYTHON_VERSIONS="3.12;3.14t"
# rc=0, 417/417, about 220 s (host ccache warm); warnings only the known classes (unused-value/-result, switch, etc.)
# -> cvcuda_rocm10_2-0.19.0+rocm10.2.amd0-cp312.cp314-cp312.cp314t-manylinux_2_38_x86_64.whl (job-local, gfx1100 only, not a release asset)
```

### C++ (every `run_tests.sh` binary, each `utils/timeit.sh CV-CUDA-0.19 test -- env -u LD_LIBRARY_PATH NVCV_LEAK_DETECTION=abort <job>/build-rel/bin/<t>`)
```
cvcuda_test_cuda_architecture_policy   # Ran 14 tests, OK
cvcuda_test_package_config             # Ran 2 tests, OK
nvcv_test_types_system                 # 2248 run: 2247 passed, 1 skipped (TensorLayoutMakeExecTests.from_range/8c2fe60e), 0 failed
nvcv_test_types_system_version_commit  # 1/1 passed
nvcv_test_types_unit                   # 700/700 passed
nvcv_test_cudatools_system             # 1188/1188 passed
cvcuda_test_system_smoke               # 14/14 passed
cvcuda_test_system                     # 7967 run: 7949 passed, 18 skipped, 0 failed, 630 s
cvcuda_test_system_hqresize_env        # 195 run: 193 passed, 2 skipped (three sub-runs, same counts) + 1/1, rc=0
cvcuda_test_unit                       # 80 run: 79 passed, 1 skipped (StreamIdTest.HandleReuse), 0 failed
```
The 18 `cvcuda_test_system` skips are the same list as at `23363732` and `26b161bd`. Repeats, same environment:
```
for r in 1..5: cvcuda_test_system --gtest_filter='*GammaContrast*:*PadAndStack*:*ColorTwist*'
    # each run: 247 run, 246 passed, 1 skipped (OpGammaContrast.ada_planar_u8_tensor_launch), 0 failed
for r in 1..3: nvcv_test_cudatools_system
    # each run: 1188/1188 passed
```
No crash, hang or leak abort; every binary rc=0 with `LD_LIBRARY_PATH` unset.

### Python, build tree (real runner `cvcuda_test_python`, which preloads the free-threading probe)
```
env -u PYTHONPATH -u LD_LIBRARY_PATH PATH=<job>/testbin-<v>:/usr/local/bin:/usr/bin:/bin NVCV_LEAK_DETECTION=abort \
  utils/timeit.sh CV-CUDA-0.19 test -- bash <job>/build-rel/bin/cvcuda_test_python <src>/tests/cvcuda/python -rfEs \
  -o faulthandler_timeout=900 --deselect projects/CV-CUDA-0.19/src/tests/cvcuda/python/test_multi_threading.py::test_parallel_resource_submit
# 3.12:  13364 passed, 450 skipped, 1 deselected, 0 failed, 201 s; HIPRTC_ERROR_COMPILATION 0
# 3.14t: 13467 passed, 347 skipped, 1 deselected, 0 failed, 401 s; HIPRTC_ERROR_COMPILATION 0
#        test_free_threading_acceptance.py: 123 collected, 3 skipped ("requires at least 2 CUDA devices, found 1"), 0 failed -> 120 passed
```
`test_parallel_resource_submit` deselected because this host has 128 CPUs (one thread per CPU; does not finish at high thread counts on NVIDIA either, primary's H100 comparison). Both counts equal this platform's `26b161bd` record. The NVTX marker test was skipped by the runner (no probe under HIP), as before. The installed release wheel was not rerun: nothing it contains changed (the delta is test-only), and the container-built release wheel already passed the no-ROCm gates.

### Other gates
- CUDA no-regression: not rerun here; the primary's nvcc 12.8 compile at `6f863a0e` (above) covers this head; no CUDA toolkit on this host.
- Jargon: `python3 utils/jargon.py --port CV-CUDA-0.19` -> `jargon: clean`.
- Docs: `docs/sphinx/installation.rst` "Building for AMD GPUs (ROCm)" command used as written, with this GPU's target, the googletest prefix and the two Python versions.
- Integrity: `git -C projects/CV-CUDA-0.19/src status --porcelain --untracked-files=no` empty at `6f863a0e`.

State: linux-gfx90a -> `completed` at `6f863a0e`.
nvcv_test_cudatools_system             # 1188/1188 passed (26b161bd: 1179 passed, 9 failed)
cvcuda_test_system_smoke               # 14/14 passed
cvcuda_test_system                     # 7967 run: 7949 passed, 18 skipped, 0 failed, 495 s (26b161bd: 7930/18/19; H100 upstream 7949/18/0)
cvcuda_test_system_hqresize_env        # 195 run: 193 passed, 2 skipped (three sub-runs, same counts) + 1/1
cvcuda_test_unit                       # 80 run: 79 passed, 1 skipped (StreamIdTest.HandleReuse), 0 failed
```
The 18 `cvcuda_test_system` skips are the same set as the `26b161bd` record. No crash, hang or leak abort. Repeats, same wrapping:
```
for r in 1 2 3 4 5; do <job>/build-rel/bin/cvcuda_test_system --gtest_filter='*GammaContrast*:*PadAndStack*:*ColorTwist*'; done
    # each run: 247 run, 246 passed, 1 skipped (OpGammaContrast.ada_planar_u8_tensor_launch), 0 failed
for r in 1 2 3; do <job>/build-rel/bin/nvcv_test_cudatools_system; done
    # each run: 1188/1188 passed
```

### Python, build tree (real runner)
Test venvs `$FLEET_VENV/pyenvs/run-3.12` and `run-3.14t` (uv, the job's uv Pythons): `rocm[libraries,device-gfx1100]==10.2.0`, the cupy-14.2 release wheel for that ABI from `/var/lib/jenkins/fleet/shared/manylinux/cupy-8783b15e1/` (cp312 `992427e7...`, cp314t `904c5f5a...`), `tests/requirements.tests.common.txt` (pytest 9.1.1, pillow 12.3.0), `cuda-python==12.9.4`, scipy 1.16.3, numpy 2.5.5; no `rocm[devel]`. Each run had a PATH holding only that version's wrapper and an empty `CUPY_CACHE_DIR`.
```
env -u PYTHONPATH -u LD_LIBRARY_PATH PATH=<job>/testbin-3.12:/usr/local/bin:/usr/bin:/bin NVCV_LEAK_DETECTION=abort \
  utils/timeit.sh CV-CUDA-0.19 test -- bash <job>/build-rel/bin/run_tests.sh cvcuda,python
    # 3.12: 13365 passed, 450 skipped, 0 failed, 189 s; HIPRTC_ERROR_COMPILATION 0
env -u PYTHONPATH -u LD_LIBRARY_PATH PATH=<job>/testbin-3.14t:/usr/local/bin:/usr/bin:/bin NVCV_LEAK_DETECTION=abort \
  utils/timeit.sh CV-CUDA-0.19 test -- bash <job>/build-rel/bin/cvcuda_test_python <src>/tests/cvcuda/python -rfEs \
  -o faulthandler_timeout=900 --junitxml=<job>/logs/py314t.xml \
  --deselect projects/CV-CUDA-0.19/src/tests/cvcuda/python/test_multi_threading.py::test_parallel_resource_submit
    # 3.14t: 13467 passed, 347 skipped, 0 failed, 1 deselected, 354 s; HIPRTC_ERROR_COMPILATION 0
```
3.14t ran through `cvcuda_test_python`, which preloads the free-threading probe. `test_free_threading_acceptance.py` inside it (from the junit XML): 123 collected, **120 passed, 3 skipped** (`requires at least 2 CUDA devices, found 1`: `test_default_stream_readers_remain_device_specific_across_threads`, `test_dlpack_export_selects_the_buffer_device_across_gpus`, `test_dlpack_import_requests_legacy_stream_on_the_producer_device`), 0 failed. Both runs print the runner's "Skipping NVTX marker test ... probe not found" line, as in every earlier record.

`test_parallel_resource_submit`: this host has 64 CPUs, so it was deselected above (one thread per CPU; it does not finish at high thread counts on NVIDIA either, per the primary's H100 comparison). It was then run under `taskset -c 0-31` (same env and wrapper, `cvcuda_test_python <src>/tests/cvcuda/python -rfEs <file>::test_parallel_resource_submit`). The wrapper passes its first argument as the test directory and pytest collected the whole directory plus the named node, so this became a full 3.14t suite at 32 CPUs including the test: **13468 passed, 347 skipped, 0 failed**, 341 s, HIPRTC_ERROR_COMPILATION 0.

Not rerun, by the dispatch: the installed release wheel in clean venvs (no library, binding or packaging change since `26b161bd`, and the container-built release wheel passed the no-ROCm gates).

### Comparison with this platform's `26b161bd` record
Every family recorded there is gone: the 19 `cvcuda_test_system` failures (ColorTwist planar var-shape, PadAndStack, GammaContrast `d1d45083`) and the 9 cudatools failures (`InterpolationVarShapeWrapTest/*` and `TypeTraitsMakeTypeVectorTest/3`). Skips and Python counts are unchanged (3.12 build tree 13365/450/0 and 3.14t 13467/347/0 as at `26b161bd`), as expected for a test-only delta.

### Other gates
- CUDA no-regression: not rerun here; the nvcc 12.8 compile at `6f863a0e` (entry above) is PASS. No CUDA toolkit on this host.
- Jargon: `python3 utils/jargon.py --port CV-CUDA-0.19` -> `jargon: clean`.
- Docs: unchanged by the delta; `docs/sphinx/installation.rst` "Building for AMD GPUs (ROCm)" command used as written with `gfx1100`, `PYTHON_VERSIONS` 3.12;3.14t and the googletest prefix.
- Integrity: `git -C projects/CV-CUDA-0.19/src status --porcelain --untracked-files=no` empty at `6f863a0e`.

State: linux-gfx1100 -> `completed` at `6f863a0e`.

## Release build 2026-12-09 at the head `6f863a0e` (manylinux_2_28 container) and its driver-only gates

This is the same script, container and command as the `26b161bd` build above. That build is kept on the build host as `cvcuda/build-rel-26b161bd`; it is superseded and not a release asset. The rebuild finished in 61 min.

Asset: `cvcuda_rocm10_2-0.19.0+rocm10.2.amd0-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl`, 95,580,020 bytes, sha256 `22c46ca0db1c6804daaa7be8637ad0a4605b45c3dc502b7c5ae134bb4305565b`.
- Contents: six modules, highest symbol `GLIBC_2.27`, no `GLIBCXX`, no ROCm library, and METADATA as before.
- `libcvcuda` gets a new auditwheel hash (`libcvcuda-40ed4752`), because the library embeds the source commit. `libnvcv_types-d741df30` is unchanged.

The driver-only gates were rerun with the same four containers, on MI300X GPU 7:

| Container | Python | Result |
|---|---|---|
| almalinux:8 | 3.12.16 | suite 13356 passed, 335 skipped, 1 deselected, 0 failed (257 s), 0 HIPRTC errors |
| manylinux_2_28 image | 3.14.10t, GIL disabled | suite 13339 passed, 352 skipped, 1 deselected, 0 failed (239 s), 0 HIPRTC errors |
| ubuntu:22.04 | 3.10.12 | smoke: flip exact, CuPy JIT sum 135 |
| ubuntu:24.04 | 3.12.3 | smoke: flip exact, CuPy JIT sum 135 |

The counts equal those of the `26b161bd` wheel. The smoke's nearest-resize line still compared against the wrong offset. That offset is explained above, and the script now compares pixel centers.

Release state: completed on linux-gfx90a and linux-gfx1100 at `6f863a0e` with zero failures, reviewed at `6f863a0e`, nvcc clean, windows waived, `pr-ready` True. The release review PR waits on jeff's approval of its draft.
