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
