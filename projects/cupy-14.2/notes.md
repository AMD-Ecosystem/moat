# cupy-14.2 notes

Release line of the `cupy` project, ruled by jeff 2026-12-04 (ROCm wheel
hosting program). Upstream cuts releases only as tags, so the pristine mirror
`mirror-v14.2` on https://github.com/ROCm/cupy copies tag `v14.2.0` (`upstream_tag`), and the port lives
on `release/14.2.0.amd0`. The port is the `cupy` development line's own commits (its
moat-port delta over upstream, not upstream's later commits) replayed onto
`v14.2.0`; build matrix and wheel stage per the hosting plan.

## Planner 2026-12-04 (linux-gfx942, planner)

plan.md and surface.json written against tag `v14.2.0` (`dc1552a32`). The fork clone is at `projects/cupy-14.2/src` (ROCm/cupy, with `v14.2.0`, upstream `main` and upstream `v14` fetched). Findings the porter needs that plan.md states in full:

- Trial replay of the dev line onto the tag: `git cherry-pick -x` of the 18 commits in `18b54de..a6e01258f` in a scratch worktree at `v14.2.0`, nothing pushed. 17 commits apply and 1 is dropped. Two conflicts, both trivial: `_features.py` (context only; insert just the win32 `if` block) and `cupy/__init__.py` (keep `_setup_win32_hip_dll_directory()` then the tag's `_setup_win32_dll_directory()`). `4ccded519` is skipped because the tag has no `as_mdspan` friend. The per-file patch-id check matches for all other 17 files. All replayed `.py` files parse under the Python 3.10 grammar.
- v14.2-specific blocker for Windows (release commit R1): at the tag, `cupy/__init__.py` calls `_setup_win32_dll_directory()`, which imports `cuda.pathfinder` through `get_cuda_path()`. A HIP build does not depend on cuda-pathfinder (setup.py adds it only for CUDA), so `import cupy` on a Windows HIP build fails. Upstream `main` removed that function, which is why the dev line never met this.
- Pip-SDK root discovery (R2): at the tag (and on `main`), every hiprtc compile runs `hipcc -x hip -E -v` and passes `-I<rocm>/include`. On Linux the root heuristic `realpath(which hipcc)` lands on the venv's console-script launcher, or on nothing when the venv is not activated. `rocm-sdk path --root` refuses without `rocm[devel]`, while `_rocm_sdk_core` alone carries `bin/hipcc`, `lib/llvm` and `include/hip` (checked on the image's 10.1 base env). hipCUB, rocPRIM and rocThrust headers exist only in devel (`_rocm_sdk_devel/include`).
- ROCm 10.2 Windows wheels (read remotely from `stable.repo.amd.com/rocm/whl-next`, central directory only): core has `hiprtc0717.dll` (so the dev line's name formula holds), `amdhip64_7.dll`, `amd_comgr.dll`, `hipcc.exe` and `hipconfig.exe`, and no roctracer, roctx or rccl. The libraries wheel puts `hipblas.dll`, `rocblas.dll`, `hipfft.dll`, `rocfft.dll`, `hiprand.dll`, `hipsparse.dll`, `rocsparse.dll` and `rocsolver.dll` in `_rocm_sdk_libraries/bin`, so a non-devel install needs two DLL directories (R3). Targets: Linux `dist_amdgpu_targets` has 25 entries and Windows has 22 (no gfx942, gfx950 or gfx1250).
- `rocm` 10.2.0 is an sdist: its extras are `libraries`, `devel`, `device` (resolved to the installing host's GPU and dropped when resolution fails) and `device-<gfx>`.
- cupy-release-tools `v14.2.0`: the ROCm Linux config (`rocm-7.0`) builds in `rocm/dev-almalinux-8:7.0-complete` with 9 targets, empty preloads and `CUPY_INSTALL_NO_RPATH=1`, and renames the wheel to `manylinux2014`. The Windows flow is CUDA-only. Build pins: cython 3.2.4; numpy 2.0.2 (<= 3.12), 2.1.3 (3.13), 2.3.5 (3.14).
- cupy/cupy#10467: OPEN, mergeStateStatus BLOCKED, head `a6e01258f`, last activity 2026-11-20 (jeffdaily). ROCm/cupy has no releases. v14.2.0 is the newest v14 tag.

Six open questions for jeff are in plan.md (hosting on ROCm/cupy, where the release-tools patch lives, whether the wheel requires devel, target fallout, 3.14t, dev-line parity).

## Release ruling 2026-12-04: tags and versions carry no ROCm version

jeff, 2026-12-04: a release tag changes only when the source changes; a new ROCm minor never by itself cuts a new release. For this line:
- The tag format is `v{version}-amd{rev}` (re-recorded with `set-delivery`; it replaces the earlier `v{version}+rocm10.2.{rev}` and the briefly recorded `v{version}+rocm.{rev}`). The first release is `v<ver>-amd0`, a later fix release `v<ver>-amd1`, matching the port branch `release/<ver>.amd<rev>`. The ROCm version never goes in the tag.
- The GitHub release title is plain English with no revision: "<Project> <ver> for AMD GPUs"; a fix release adds ", update N".
- Only the wheel/package version names ROCm, and it always carries the port revision: `<ver>+rocm<X.Y>.amd<rev>` (e.g. `+rocm10.2.amd0` for the first release, `+rocm10.2.amd1` for the fix release tagged `-amd1`), never `+rocm10.2.0`. The build stamps `rocm<X.Y>` from the ROCm actually used; `<rev>` is an integer constant in the port's source that a fix release increases. pip orders `rocm10.2.amd0 < rocm10.2.amd1 < rocm10.3.amd0`, every package maps to exactly one tag, and a published file is never replaced by a same-named rebuild (jeff 2026-12-04; main 09e44bae).
- Non-Python artifacts (archives, conda packages) use the same `<ver>+rocm<X.Y>.amd<rev>` string wherever the version appears in the file name.
- No ROCm version in the source. Keep upstream's version string in the tree; stamp the `rocm<X.Y>` part of the wheel's local version label (`+rocm<X.Y>.amd<rev>`, below) and the ROCm requirement pin (`rocm...>=X.Y,<X.(Y+1)`) at build time from the ROCm actually used, and never make the build refuse a ROCm that differs from a hard-coded label. ROCm-specific package names (`cvcuda-rocm10.2`, `cupy-rocm-10-2`) and archive names are likewise derived at build time, so each ROCm's assets get distinct names and can sit side by side on one release.
- When a new ROCm minor comes out (tooling on main since cabeea6f; AGENTS.md and the moat-checkup skill have the procedure): validate the released commit under that ROCm on every required gate and record each pass with `moatlib.py record-rocm-validation <name> <platform> --rocm X.Y --sha <released sha> --evidence "<notes section>"` (it refuses any other commit); build that ROCm's assets from the same commit and bring jeff their names and sha256s; his approval is recorded with `moatlib.py approve-rocm-assets <name> --rocm X.Y --asset <file>=<sha256>... --by jeffdaily` (refused while a required gate lacks a pass under that ROCm); then `upstream.py --release-assets --apply --name <name> --asset <file>... --via <host> --container <name>` attaches them to the existing release. On a fail, a sync-style fix round tags the next revision (`+rocm.1`).
- Record per platform whether the binary is coupled to the ROCm minor (Warp's Windows DLL imports `hiprtc0717.dll` by name, so Windows needs a rebuild per minor; Linux imports only major-version sonames).
## Porter 2026-12-04/05 (linux-gfx942, porter)

Host: MI300X (gfx942, `HIP_VISIBLE_DEVICES=2` pinned by the dispatcher), Ubuntu 24.04 (glibc 2.39, GCC 13). ROCm: TheRock 10.2.0 Python packages (`rocm[libraries,devel]==10.2.0` + `rocm-sdk-device-gfx942==10.2.0`, HIP 7.17.26434) in the job venv (Python 3.11.17; numpy 2.0.2, Cython 3.2.4, scipy 1.17.1, pytest-xdist, pytest-timeout, hypothesis 6.56.4). The job venv inherits the image's 10.1 device packages for the other targets; nothing here uses them.

### Fork branch

`release/14.2.0.amd0` on https://github.com/ROCm/cupy, pushed `dc1552a32..cc1891cc3` (25 commits over `v14.2.0`):

- 17 replayed dev-line commits (`git cherry-pick -x` of `18b54de..a6e01258f`, dropping one), exactly as the plan's trial predicted. Conflict 1 (`_features.py`): inserted only the win32 block (`3d34b63ad`). Conflict 2 (`cupy/__init__.py`): kept both calls, HIP first (`3b8289113`). Each conflicted commit's body says what was adapted. `4ccded519` (the `as_mdspan` friend) skipped with `git cherry-pick --skip`: the tag has no `as_mdspan` (`git grep as_mdspan v14.2.0` empty) and no GUFuncLike tests. Patch-id check over the 20 dev-line files: identical for 17, different for exactly `cupy/__init__.py`, `carray.cuh` (dropped) and `_features.py`, as planned.
- Release-only commits:
  - R1 `08d71df6d` Skip the CUDA DLL setup for a ROCm build on Windows.
  - R2 `787f325dd` Find the ROCm Python packages when ROCM_HOME is unset (`hipconfig --rocmpath` from the interpreter's scripts dir on Linux, PATH then scripts on Windows; build side too).
  - R3 `b33221117` Load the ROCm libraries from the ROCm Python packages (`rocm_sdk.initialize_process(preload_shortnames=[amdhip64, hiprtc, hipblas, hipfft, hiprand, hipsparse, roctx64, roctracer64, rccl], check_version='10.2.*')` when `cupy/.data/_rocm_sdk.json` exists; Windows also `os.add_dll_directory` for each library's directory). `rocm_sdk` has no short names for rocblas, rocsolver, rocsparse, rocfft or rocrand; they load as DT_NEEDED of hipblas/hipsparse/hipfft/hiprand from the same directory (checked with `readelf -d`), and hiprtc is dlopened by CuPy as `libhiprtc.so.7`, which matches the preloaded SONAME.
  - R4 `1bdb31dff` Version and package the ROCm 10.2 build (`14.2.0+rocm10.2.0`; `rocm[libraries,device]>=10.2,<10.3` and the `_rocm_sdk.json` record only when the ROCm root's realpath basename starts with `_rocm_sdk_`; `cupy-rocm-10-2` in the duplicate list).
  - R5 `2487b7dd7` Document installing the ROCm 10.2 wheels, corrected by `cc1891cc3` (below).
  - Conditional, found here: `2a1edfad9` Do not pass hipcc's clang header directories to hiprtc; `393022994` Run the hipcc include probe without the device library; `cc1891cc3` Install the ROCm development and device packages with the wheels (docs).
- `python3 utils/jargon.py --port cupy-14.2`: clean (after `git branch -f mirror-v14.2 origin/mirror-v14.2` in the clone; jargon needs the mirror branch locally). Lint against the tag: `ruff@0.14.9 check` clean and `autopep8@2.3.2 --diff` empty on the 10 changed `.py` files; `mypy==2.3.0` with numpy, types-setuptools and types-PyYAML (the pre-commit set), `--platform linux` and `win32` on `install/`: the same single error on `v14.2.0` and on the head; `cupy/_environment.py cupy/__init__.py setup.py`: clean.
- One local, never-pushed commit was amended once to correct a wrong claim in its message (`2a1edfad9`'s first version said the filter changed nothing for a single installation; the test below proved it fixes failures there).

### Finding 1: hiprtc and hipcc from different copies of the LLVM tree (fixed, `2a1edfad9`)

With R3 active and `rocm[devel]` installed, every kernel including `carray.cuh` failed: `no template named 'initializer_list' in namespace 'std'`. Reproduced outside CuPy (a script loading hiprtc via ctypes, kernel including `<initializer_list>` with CuPy's `-I` list): the byte-identical, hardlinked `libhiprtc.so.7` compiles it when dlopened from `_rocm_sdk_devel/lib` and fails when dlopened from `_rocm_sdk_core/lib`. comgr's verbose log (`AMD_COMGR_EMIT_VERBOSE_LOGS=1 AMD_COMGR_REDIRECT_LOGS=<file>`) shows it takes its clang resource dir from the library's location (`_rocm_sdk_core/lib/llvm/lib/clang/24` vs `_rocm_sdk_devel/llvm/lib/clang/24`), while CuPy's include probe ran devel's hipcc and passed `-I.../_rocm_sdk_devel/lib/llvm/lib/clang/24/include/cuda_wrappers` and `.../include`. Bisected over the `-I` list: the foreign `cuda_wrappers` alone triggers it. Fix: drop `<llvm>/lib/clang/<ver>/include` and its `cuda_wrappers` from the probe's list (comgr adds its own). It also fixes a failure upstream has with these packages even when both come from devel: `cupy.random.choice(10000, 500, replace=False)` on the baseline fails with `unknown type name 'uint64_t'` and passes with the filter (monkeypatched check on the baseline build). This is generic (a ROCm with two LLVM copies, or a distro hipcc whose clang differs from comgr's); dev-line parity is open question 6.

### Finding 2: core-only installs (fixed in part, `393022994`; the rest is open question 3)

- `hipcc -x hip -E -v /dev/null` from `_rocm_sdk_core` fails: "cannot find ROCm device library" (core has no `amdgcn/bitcode`). `-nogpulib` fixes it; on devel the include list is byte-identical with and without it.
- Even then, no kernel compiles without devel: `cupy/complex.cuh` (in nearly every kernel's preamble) includes `<thrust/detail/config/namespace.h>`, and rocThrust's headers are only in `rocm[devel]`. The plan's premise for open question 3's default ("CuPy's default paths work without devel") is false. Installing `rocm[devel]` into the environment is enough: devel expands itself (6.6 GB) on the first `hipconfig --rocmpath`, so no `rocm-sdk init` step is needed.

### Finding 3: `rocm[device]` resolves to gfx1010 in a fresh install (TheRock defect)

Installing the wheel into a new venv resolved `rocm[device]` to `rocm-sdk-device-gfx1010` on this gfx942 host, and hipRAND then failed with `CURAND_STATUS_LAUNCH_FAILURE`. Cause (read from the `rocm-10.2.0` sdist, `ROCM_SDK_VERBOSE=1 pip wheel -v --no-deps rocm==10.2.0`): `setup.py` resolves the `device` extra at build time by running `offload-arch` from the scripts dir; in pip's isolated build that launcher cannot import `rocm_sdk_core` (`ModuleNotFoundError`; on a machine without any ROCm it does not exist at all), `discover_current_target_family()` returns None, and `determine_target_family()` silently falls back to `DEFAULT_TARGET_FAMILY = 'gfx1010'` instead of raising, so the code that should drop the `device` extra never runs. `offload-arch` run directly prints gfx942. Workarounds: name the target (`rocm[device-gfx942]`) or set `ROCM_SDK_TARGET_FAMILY=gfx942` during the install. Draft for jeff below; not filed (headless worker, no GitHub writes).

### Decisions taken on open questions (plan defaults; jeff to confirm)

- Q2 (where the release-tools changes live): the default, a patch kept in `notes-release-tools.md`.
- Q3 (devel): the code keeps the plan's default dependency `rocm[libraries,device]>=10.2,<10.3` (R4). Because Findings 2 and 3 make that dependency insufficient on its own, the docs (`cc1891cc3`) install `rocm[devel,device-<gfx>]==10.2.*` with the wheel, which is what was validated. **Question for jeff:** should the wheel itself depend on `rocm[libraries,devel]>=10.2,<10.3` (works out of the box apart from the device package, about 7 GB more), keep `device` in it (it installs the gfx1010 package on every machine until TheRock fixes the fallback), or ship a `[devel]` extra? Each is a one-line change in `setup.py` plus the docs line.
- Q4 (targets): no target fails. All 25 Linux `dist_amdgpu_targets` compile for the three device files.
- Q1, Q5, Q6: not needed for this round. Package name: `cupy-rocm-10-2` per the task, set only in the release-tools config (`dist_config.py`) and the docs line; CuPy's duplicate check knows both it and `amd-cupy` (already in upstream's list).

### Development build (both trees, same command, gfx942)

```bash
export ROCM_HOME=$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel PATH=$FLEET_VENV/bin:$ROCM_HOME/bin:$PATH
export CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx942 CUPY_NUM_BUILD_JOBS=96
utils/timeit.sh cupy-14.2 compile -- bash -c "cd <tree> && python setup.py build_ext --inplace -v"
```

Baseline `v14.2.0` (`dc1552a32`, unmodified, same submodule pins): EXIT 0, 208 s. Release head (`2487b7dd7`, then pulled to `2a1edfad9`, Python-only change): EXIT 0, 209 s; it writes `cupy/.data/_rocm_sdk.json` = `{"version": "10.2.0"}`. Smoke (elementwise, ElementwiseKernel, RawKernel, hipRAND, rocSOLVER eigvalsh/solve, hipFFT, hipBLAS matmul, hipSPARSE csr@vec, rocThrust sort, nvtx, profiler) at `2a1edfad9`: all pass, every ROCm library mapped from `_rocm_sdk_core/lib` or `_rocm_sdk_libraries/lib` (`/proc/self/maps`). The baseline fails the same smoke at `cupyx.scipy.sparse.random` (the `uint64_t` failure of Finding 1).

### Test comparison: v14.2.0 versus the release head, ROCm 10.2, gfx942

Every subdirectory of `tests/cupy_tests` and `tests/cupyx_tests` (and of `cupyx_tests/scipy_tests`) plus each top-level `test_*.py`: 53 targets, each its own pytest process, the two trees run concurrently on the one GPU:

```bash
ulimit -c 0
export CUPY_TEST_GPU_LIMIT=1 CUPY_TEST_FULL_COMBINATION=0 CUPY_CACHE_DIR=<per-tree dir> PYTHONPATH=<tree>
cd <tree> && timeout --signal INT --kill-after 60 14400 python -m pytest -n 12 -rfEX --timeout 600 -p no:cacheprovider -q --junitxml=<out>.xml <target>
```

Release tree at `2a1edfad9` (the later `393022994` and `cc1891cc3` change the probe flag, whose output is identical with devel, and docs). Totals over junit records (one per test id, worst outcome):

| tree | ids | passed | failed | error | skipped | xfail | wall (sum) |
|---|---|---|---|---|---|---|---|
| base v14.2.0 | 108618 | 95919 | 360 | 1 | 7597 | 4741 | 5053 s |
| release 2a1edfad9 | 108618 | 96079 | 201 | 1 | 7596 | 4741 | 5050 s |

- Same test-id set. **No test fails on the release head that passes on the baseline.**
- 159 fail on the baseline and pass on the release head: sparse_tests 104, random_tests 37 (`choice(replace=False)`), special_tests 16, `test_cusparse.py` 2. All are hiprtc compile failures of the C integer types (`unknown type name 'uint64_t'`, `no member named 'uint8_t' in the global namespace`) that `2a1edfad9` fixes. One baseline skip passes (`TestLabelOverflow::test_label_int32_overflow_error`, a memory-dependent self-skip). Per-target rc identical except `test_cusparse.py` (base 1, release 0).
- 201 identical failures (same ids, both trees): interpolate_tests 141, sparse_tests 40, special_tests 9 (xsf complex overloads: `no matching function for call to 'digamma'/'sici'/'shichi'/'lambertw'`, the dev line's known upstream issue), linalg_tests 4, core_tests 2, one each in binary (`test_bitwise_count`), cuda (`test_pointer_get_memory_type`), math, random, statistics and testing tests. Plus the 1 identical collection error. Upstream's on ROCm 10.2; not in this delta.
- Preload versus `LD_LIBRARY_PATH`: a hardlinked copy of the release tree with `_rocm_sdk.json` removed and `LD_LIBRARY_PATH=<devel>/lib:<devel>/hipfft/lib`, targets cuda, linalg, random, fft, sorting and scipy linalg (8025 ids): identical to the preloaded run except one `TestPoisson_param_1::test_poisson_large` mismatch (62/1e6 elements between two same-seed draws) under full GPU contention; alone it passes 2/2 on the copy, the release tree and the baseline. Intermittent, not a difference.
- `tests/install_tests tests/import_tests` (`CUPY_INSTALL_USE_HIP=1`): 13 passed, 1 skipped on both trees.

### Draft TheRock issue (for jeff; not filed)

```
====
Title: rocm sdist: device extra silently resolves to gfx1010 under pip build isolation

Installing a package that depends on `rocm[device]` (for example `rocm[libraries,device]>=10.2,<10.3`) into a new virtual environment on a gfx942 machine installs `rocm-sdk-device-gfx1010`. The `rocm` 10.2.0 sdist resolves the `device` extra in `setup.py` by running `offload-arch` from the scripts directory. Under pip's build isolation that launcher cannot import `rocm_sdk_core` (`ModuleNotFoundError: No module named 'rocm_sdk_core'`, seen with `ROCM_SDK_VERBOSE=1`), and on a machine with no ROCm it does not exist. `discover_current_target_family()` then returns None and `determine_target_family()` falls back to `DEFAULT_TARGET_FAMILY = 'gfx1010'` without raising, so the code meant to drop the generic `device` extra on failure never runs. Libraries then fail on the real GPU (rocRAND: `CURAND_STATUS_LAUNCH_FAILURE`).

Expected: drop the `device` extra (or fail) when the target cannot be discovered, instead of picking gfx1010.

Reproduce: python -m venv v && v/bin/python -m pip install "rocm[device]==10.2.0" --index-url https://stable.repo.amd.com/rocm/whl-next/ on any non-gfx1010 GPU, then v/bin/python -m pip list | grep device
====
```

### Linux wheels with the release-tools configuration (test builds, not release assets)

Built natively with `native_build.py` from `notes-release-tools.md` (this host has no Docker), from a fresh `git clone --recurse-submodules -b release/14.2.0.amd0 https://github.com/ROCm/cupy.git` at `cc1891cc3` (submodule pins identical to the tag), each wheel from its own fresh copy, build venvs with the release pins (numpy 2.0.2, Cython 3.2.4, setuptools 84.2.1, build), `ROCM_SDK_ROOT` = the 10.2.0 devel root, all 25 Linux targets, `CUPY_NUM_BUILD_JOBS=96`:

```bash
utils/timeit.sh cupy-14.2 compile -- wheel.sh 3.12 <venv>/bin/python <clone>   # wheel.sh: exports ROCM_SDK_ROOT, HCC_AMDGPU_TARGET=<25 targets>, then runs native_build.py --cuda rocm-10.2
```

| wheel | size | sha256 | build wall |
|---|---|---|---|
| `cupy_rocm_10_2-14.2.0+rocm10.2.0-cp312-cp312-manylinux_2_28_x86_64.whl` | 54034078 | `6244a271e2e936969416599b7637231798402c7b9e694282fdb9d9f3bee8b1bc` | 3476 s |
| `cupy_rocm_10_2-14.2.0+rocm10.2.0-cp310-cp310-manylinux_2_28_x86_64.whl` | 56608495 | `0e54186bc5e128612484adbb7b73af46aff43d472958e95cc7d76a0c3b7aa3b0` | 3478 s (concurrently with cp312) |

- Wall time is the device code: one clang process per device file compiling 25 offload targets one after another (`cupy_thrust.cu` the longest, about 55 min). All 25 targets compile, no target failure. Device code is compressed (`.hip_fatbin` starts with `CCOB`; cub 6.9 MB, thrust 10.2 MB for 25 targets), so `HIPCC_COMPILE_FLAGS_APPEND=--offload-compress` reaches the build.
- METADATA: `Name: cupy-rocm-10-2`, `Version: 14.2.0+rocm10.2.0`, `Requires-Dist: numpy<2.6,>=2.0`, `Requires-Dist: rocm[device,libraries]<10.3,>=10.2`. `cupy/.data/_rocm_sdk.json` = `{"version": "10.2.0"}`, `_wheel.json` = `{"cuda": "rocm-10.2", "packaging": "pip"}`. 2435 files; no ROCm library inside; no RPATH/RUNPATH in any module; DT_NEEDED of `cub.so` is only `libamdhip64.so.7` plus the C/C++ runtime.
- **Not manylinux_2_28 honest, as expected for a build on this host**: `auditwheel show` says `manylinux_2_39_x86_64` (GLIBC_2.38, GLIBCXX_3.4.32 from Ubuntu 24.04). The release wheels must come from the manylinux_2_28 container (next step). auditwheel also lists libamdhip64, libroctracer64 and libroctx64 as external, which is intended; never `auditwheel repair`. The WHEEL file's `Tag:` stays `linux_x86_64` while the file name says manylinux, exactly as upstream's own rename-only flow produces.
- An earlier cp312 wheel from `2a1edfad9` (sha256 `df643469bf59...`, 3434 s) found Findings 2 and 3; it is superseded.

Install test of the `cc1891cc3` wheels, each in a new venv (`uv venv --seed`, real pip 26.3) under the job venv directory, run with `env -i HOME=$HOME PATH=/usr/bin:/bin HIP_VISIBLE_DEVICES=2`, `<venv>/bin/python -I`, from a cwd outside any source tree, no `ROCM_HOME`/`LD_LIBRARY_PATH`, venv not activated:

```bash
<venv>/bin/python -m pip install <wheel> "rocm[devel,device-gfx942]==10.2.*" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
```

- cp312 (Python 3.12.3): install 72 s; resolved `rocm 10.2.0`, `rocm-sdk-core`, `rocm-sdk-libraries`, `rocm-sdk-devel`, `rocm-sdk-device-gfx942` and (from the `device` extra, Finding 3) `rocm-sdk-device-gfx1010`, numpy 2.5.5. Smoke (elementwise, ElementwiseKernel, RawKernel, hipRAND, rocSOLVER eigvalsh/solve, hipFFT, hipBLAS matmul, hipSPARSE, rocThrust sort, nvtx, profiler): all pass. `/proc/self/maps`: libamdhip64, libhiprtc, libroctx64 from the venv's `_rocm_sdk_core/lib`; hipblas, hipblaslt, hipfft, hiprand, hipsparse, rccl, rocblas, rocfft, rocsolver from `_rocm_sdk_libraries/lib`; nothing from `/opt` or the job venv. `cupy.show_config()`: CuPy 14.2.0+rocm10.2.0, AMD ROCm, root `_rocm_sdk_devel`, runtime 71726434, NCCL 23203, MI300X gfx942. cupy-release-tools `release-tests/common release-tests/sparse` (pytest and scipy added to the venv afterwards): **9 passed**. `CUPY_ACCELERATORS=cub`: reduction accelerator active, CUB path `<ROCm>`, sum of 1000003 elements matches NumPy; `cupyx.jit.cub` imports.
- cp310 (uv-managed CPython 3.10.22 installed under the job directory): same install command; smoke all pass, libraries from the venv's packages. The replayed code runs on 3.10 (plan risk 8).
- Without devel (only `rocm[libraries,device]`, as the wheel's own dependency installs): first kernel compile fails (Finding 2). With devel but only the default device package (gfx1010): hipRAND `CURAND_STATUS_LAUNCH_FAILURE` (Finding 3).

Build tools and venvs used here, for reproduction: the build and test venvs live under the job venv directory because the fleet guard allows package installs only there; real pip from `uv venv --seed` (the system 3.12 has no ensurepip).

### What the remaining steps need

1. **Release Linux wheels (manylinux_2_28 container)**: apply the patch in `notes-release-tools.md` to a fresh cupy-release-tools `v14.2.0`. With Docker: `HCC_AMDGPU_TARGET=<25 targets> ./dist.py --action build --target wheel-linux --cuda rocm-10.2 --python 3.1X --source <clone> --output <dir>` for 3.10-3.14 (`Dockerfile.rocm-sdk` installs `rocm[libraries,devel]==10.2.0` into `/opt/rocm-sdk-venv`). Without Docker, inside the container: a venv per `/opt/python/cp31X-cp31X` with `builder/requirements.cupy-build.txt`, `build`, `tomli`, `tomli_w`; `rocm[libraries,devel]==10.2.0` in a separate venv, `rocm-sdk init`, `ROCM_SDK_ROOT=$(rocm-sdk path --root)`; then `native_build.py` per Python. Plan for about 58 min per wheel (device code; the five can run in parallel, each needs about 3 cores during device compile). Check each with `auditwheel show` (expect manylinux_2_28 or lower) and record name, size, sha256, METADATA and `unzip -l`. Then install-test all five on a Linux gate host as above.
2. **Windows wheels**: the release-tools Windows config is not written yet; `notes-release-tools.md` lists what it needs (kind `rocm`, HIP runtime version check, no CUDA steps, 22 targets). R1 and R3's Windows branch (two DLL directories via `rocm_sdk.find_libraries`) are untested; the laptop runs come last, after both Linux gates pass at the same head.
3. **CUDA compile gate (standing rule)**: on the mi355 host, build `v14.2.0` and `cc1891cc3` for CUDA Linux and compare as the dev line did (module summary, extension list, normalized compile/link lines). R4 changes `setup.py` only under `ctx.use_hip`; the CUDA wheel's METADATA should differ only in the version string (`14.2.0+rocm10.2.0`, which this line's source carries for every build). Not run here (no nvcc on this host).
4. **wave32 validation** (gfx1100/gfx1201) of `cc1891cc3`, same baseline comparison.
5. jeff's answers to open question 3 (above) and to the package name; either changes one line.


## Lesson for cuda-to-rocm: hiprtc takes its clang headers from where it was loaded

For `libraries.md` (runtime compilation with hiprtc). comgr, which hiprtc drives, picks its clang resource directory (`<llvm>/lib/clang/<ver>/include` and `cuda_wrappers`) relative to the location the library was loaded from. A project that also passes hiprtc the include list reported by `hipcc -x hip -E -v` hands it a second copy of those directories whenever the hiprtc it loaded and the hipcc it ran belong to different trees: with the ROCm Python packages, hiprtc from the core package and hipcc from the devel package, which carry separate copies of the LLVM tree. clang does not merge the two paths, one `cuda_wrappers` forwards to the other copy, and C++ standard headers break (`no template named 'initializer_list' in namespace 'std'`, `expected '{'` at `namespace std _GLIBCXX_VISIBILITY(default)`). Even with a single tree, passing the resource directories ahead of the libstdc++ ones broke `<cstdint>` types (`unknown type name 'uint64_t'`). Leave clang's resource directories out of what you pass to hiprtc, and run the probe with `-nogpulib` so it does not need the device library bitcode, which a runtime-only install may lack. Diagnose with `AMD_COMGR_EMIT_VERBOSE_LOGS=1 AMD_COMGR_REDIRECT_LOGS=<file>`, which prints the clang command comgr runs.

## Lesson for cuda-to-rocm: `rocm[device]` as a dependency installs the gfx1010 device package

For `libraries.md` (depending on the ROCm Python packages). The `rocm` meta package is an sdist that resolves its `device` extra at build time with `offload-arch`. In a fresh environment pip builds it in isolation before any ROCm tool is importable, discovery fails, and it falls back silently to the default target family (gfx1010 in 10.2). Libraries then fail to launch on the real GPU (rocRAND `CURAND_STATUS_LAUNCH_FAILURE`). Tell users to install `rocm[device-<gfx>]`, or to set `ROCM_SDK_TARGET_FAMILY=<gfx>` while installing; do not rely on the generic `device` extra in a published dependency. A runtime that compiles kernels with rocThrust or hipCUB headers also needs `rocm[devel]`, since the core package carries only the HIP headers and the toolchain.

## Review 2026-12-05 (linux-gfx942, reviewer)

Port Review: cupy-14.2 (`release/14.2.0.amd0` at `cc1891cc3` vs `mirror-v14.2` `dc1552a32`). Scope: the whole delta, with the 17 replayed dev-line commits taken as validated on the dev line (replay fidelity per the planner's patch-id check, which the porter repeated) and the release-only commits (R1-R5, `2a1edfad9`, `393022994`, `cc1891cc3`) read line by line. `jargon.py --port cupy-14.2`: clean. Commit messages: titles within 72, `[ROCm]` on each, AI disclosure, Test Plans, no trailer.

**Summary.** The round replays the dev line onto `v14.2.0` and adds packaging and loader commits for wheels that run on the ROCm Python packages; it predates the 2026-12-04 release ruling and still carries ROCm 10.2 in the source, plus one runtime behavior change for system-ROCm builds. **Request Changes.**

### Against the release ruling (no ROCm version in the source)

1. `cupy/_version.py:3`: `__version__ = '14.2.0+rocm10.2.0'` hard-codes the ROCm minor (and a build counter, which the ruled tag format `v{version}+rocm.{rev}` now carries instead). `pyproject.toml:54` reads the wheel version from this attribute, so every build of this source, CUDA included, is versioned `+rocm10.2.0`, and a ROCm 10.3 asset built from the released commit would carry the 10.2 label. Restore upstream's `14.2.0` and stamp the local label (`+rocm<X.Y>` from the ROCm used, per the ruling) at build time: the release tooling already rewrites `project.name` in the copied tree's `pyproject.toml` (`notes-release-tools.md`), and the same step can rewrite `cupy/_version.py` there so `cupy.__version__` and the METADATA agree. Fix the R4 title and body accordingly ("Version and package the ROCm 10.2 build" states the coupling the ruling removes).
2. `cupy/_environment.py:768`: `'cupy-rocm-10-2'` is a ROCm-specific package name hard-coded in the source. Under the ruling, the 10.3 asset of the same commit is named `cupy-rocm-10-3`, which this list will never contain, so `cupy-rocm-10-2` and `cupy-rocm-10-3` installed together are not reported (both write the `cupy` package). Derive it instead, e.g. also match any installed distribution whose name matches `cupy-rocm-<major>-<minor>` (via `importlib.metadata.distributions()`), so every ROCm's asset is covered without a source change.
3. `docs/source/install.rst:464-473` hard-codes `cupy-rocm-10-2==14.2.0+rocm10.2.0`, `rocm[...]==10.2.*` and a release URL for tag `v14.2.0+rocm10.2.0`, which is no longer the ruled tag (`v14.2.0+rocm.0`), so the link and `--find-links` URL point at a tag that will not exist. It also says Windows wheels are available (none built or validated yet) and that the devel package expands "the first time CuPy compiles a kernel": it expands at the first `import cupy`, because `cupy/_core/_cub_reduction.pyx:261` calls `get_rocm_path()` at module init, which now runs `hipconfig --rocmpath` on Linux, and `rocm_sdk_core._cli.hipconfig` expands devel (`_exec(..., expand_devel=True)`, then `rocm_sdk init --quiet`, silent; stderr is also discarded at `cupy/_environment.py:258`). Write the section without a ROCm version (name pattern `cupy-rocm-<X>-<Y>`, the one release tag, one asset set per ROCm), list only platforms that ship, and tell users to run `rocm-sdk init` after installing so the multi-GB expansion is not a silent stall inside `import cupy`. Measured expanded size in the porter's venv: `du -sh _rocm_sdk_devel` = 9.1G (with the gfx942 device links), not "about 7 GB".

### Backward Compatibility (upstream)

4. `cupy/_environment.py:221-225` (R2): on Linux, the runtime root lookup now asks `hipconfig` in the interpreter's scripts dir before `which hipcc` and `/opt/rocm`, for every HIP build. A CuPy built from source against a system ROCm (no `_rocm_sdk.json`) in an environment that also has the ROCm Python packages (any TheRock-based framework wheel pulls `rocm-sdk-core`, which installs `hipconfig`; this host's image env is such an env) now resolves its ROCm root to the packages' devel or core tree: runtime compilation then gets that tree's HIP headers and `hipcc` include list while loading the system `libhiprtc.so.7` the build linked, a header/compiler version mismatch, and the commit body's claim "a system ROCm is still found through `hipcc` and `/opt/rocm` as before" holds only when no packages are installed. Gate the Linux lookup on the build record (`_get_json_data('_rocm_sdk.json') is not None`), which is exactly the case R3 already keys on; a system-ROCm build then behaves as at the tag. (Windows keeps the dev-line order.)

### Records

5. The ruling asks to record per platform whether the binary is coupled to the ROCm minor; notes.md does not say. Facts for that entry, from the code: Linux extension modules link only major sonames (`libamdhip64.so.7`, `libhipblas.so.3`, ...) and `_cnvrtc.pxi:149` dlopens `libhiprtc.so.7`; Windows computes the hiprtc DLL name at run time from the HIP runtime version (`_cnvrtc.pxi:144-145`), so neither binary names a minor. The coupling is declared only: the `rocm[...]>=X.Y,<X.(Y+1)` requirement (`setup.py:82-89`) and `check_version` in `_setup_rocm_sdk` (warning only, `initialize_process` defaults `fail_on_version_mismatch=False`, so nothing refuses a different ROCm, as the ruling requires). Record that, and that a new minor's assets still need a rebuild because both stamps come from the build.

### Facts behind open question 3 (the wheel's ROCm dependency; jeff's choice, not reviewed)

Checked independently:
- Kernels need rocThrust headers at run time: `cupy/_core/include/cupy/complex/namespace.h:1` includes `<thrust/detail/config/namespace.h>` and `carray.cuh:76-78` include `<thrust/swap.h>`, `tuple.h`, `pair.h`; `complex.cuh` is in the default preamble (`core.pyx:2456`). `_rocm_sdk_core/include` has only `CL amd_comgr aqlprofile-sdk hip hsa hsakmt rocprofiler-register roctracer`; `_rocm_sdk_libraries` has no `include` at all; `thrust` and `hipcub` exist only in `_rocm_sdk_devel/include`. So Finding 2 holds: `rocm[libraries,device]` alone cannot compile any kernel.
- Finding 3 holds: in the `rocm-10.2.0` sdist, `_dist_info.py:469` reassigns `DEFAULT_TARGET_FAMILY = 'gfx1010'` (over `"DEFAULT"` at :385), `determine_target_family()` (:250-258) falls back to it when `discover_current_target_family()` returns None, and `setup.py:73-78` drops the `device` extra only if that call raises, which it then never does. The published dependency as committed (`rocm[libraries,device]`) therefore installs `rocm-sdk-device-gfx1010` on every machine that installs from a fresh environment.
- `hipconfig` expands devel on first use (see item 3); `rocm_sdk.find_libraries` skips libraries with no Windows DLL pattern (roctx64, roctracer64, rccl), so R3's Windows branch does not raise on them.

Not findings, for the validators: `2a1edfad9`'s clang-resource-dir filter and `393022994`'s `-nogpulib` also apply to the Windows dev-line path (backslash paths handled at `_environment.py:681`) and are untested there; the laptop run covers them.
