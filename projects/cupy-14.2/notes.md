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

## Porter 2026-12-05, round 2 (linux-gfx942, porter): review items 1-5

Host as in round 1 (MI300X gfx942, `HIP_VISIBLE_DEVICES=2`), new job venv with `rocm[libraries,devel]==10.2.0` + `rocm-sdk-device-gfx942==10.2.0` (HIP 7.17.26434), devel expanded with `rocm-sdk init`. Fork `release/14.2.0.amd0` pushed `cc1891cc3..461c8e29a`, four new commits on top (no amend, no force):

| commit | item | change |
|---|---|---|
| `9569b36a3` | 1 | `[ROCm] Leave the ROCm version out of the CuPy version`: `cupy/_version.py` back to upstream's `'14.2.0'`; the body says the label is written by the wheel build (R4's title and body cannot be rewritten without a force push; this commit states the correction). |
| `7af63f2dd` | 2 | `[ROCm] Detect duplicate installations of any ROCm CuPy package`: besides upstream's list, every installed distribution whose normalized name matches `cupy-rocm-[0-9]+-[0-9]+` (`importlib.metadata.distributions()`); the `cupy-rocm-10-2` list entry removed. |
| `5c5da4026` | 4 | `[ROCm] Ask the ROCm Python packages for the root only for their builds`: on Linux `_get_rocm_path()` asks `hipconfig` only when `_rocm_sdk.json` exists (the record R3 keys on); Windows keeps the dev-line order. |
| `461c8e29a` | 3 | `[ROCm] Describe the ROCm wheels without a fixed ROCm version` (docs only). |

Build side unchanged on purpose: at the tag, `install_build.get_rocm_path()` is `ROCM_HOME` only, and a Linux build without it gets no HIP include or library dirs, so R2's build-side fallback only fills a case that failed at the tag; a system build with `ROCM_HOME` set behaves as at the tag (checked below: no record, no `rocm` requirement).

`jargon.py --port cupy-14.2`: clean. `prose.py` on the four commit bodies: clean. Lint of the 10 changed `.py` files against the tag: `ruff@0.14.9 check` clean, `autopep8@2.3.2 --diff` empty; `mypy==2.3.0 --platform linux` (numpy, types-setuptools, types-PyYAML) on `cupy/_environment.py cupy/__init__.py setup.py`: no issues.

### Item 1: the version label is written by the release tooling

`notes-release-tools.md` is revised (config `rocm-sdk`, cumulative patch against cupy-release-tools `v14.2.0` regenerated and checked to apply to a fresh `61a014b` worktree with an identical result). `native_build.py` reads `X.Y` from `$ROCM_SDK_ROOT/.info/version` and derives the package name (`cupy-rocm-{major}-{minor}`), the label written into the copied tree's `cupy/_version.py` (`dist_utils.set_local_version`: `14.2.0` -> `14.2.0+rocm10.2`), the `_wheel.json` `cuda` field (`rocm-10.2`) and the long description; nothing in the source or the config names 10.2. The Docker flow (`dist.py`) does the same from `ROCM_SDK_VERSION`, which it also passes as the builder image's `rocm_sdk_version` build arg (no default); untested (no Docker here). Release tooling lint: `ruff@0.14.9 check .` clean; `mypy==2.3.0` (the repo's strict config, with tomli, tomli_w, types-PyYAML): no issues in 11 files (round 1's `native_build.py` had 4 errors, fixed: import the configs from `dist_config`, `main()` returns None).

Test wheel (not a release asset), from a copy of the fork at `5c5da4026` (the later `461c8e29a` changes only `docs/`, which the wheel does not contain), all 25 Linux targets, `CUPY_NUM_BUILD_JOBS=64`, `--offload-compress`:

```bash
utils/timeit.sh cupy-14.2 compile -- scripts/wheel.sh 3.12 <b312 venv>/bin/python <copy of the fork>   # exports ROCM_SDK_ROOT=<10.2.0 devel root>, HCC_AMDGPU_TARGET=<25 targets>; runs native_build.py --cuda rocm-sdk
```

- `cupy_rocm_10_2-14.2.0+rocm10.2-cp312-cp312-manylinux_2_28_x86_64.whl`, 54072038 bytes, sha256 `0ce7c799a5d61ebf5d9666e7a9cc823286beda5828e153eb1da14b16f2285617`, build wall 3388 s (build venv: CPython 3.12.3, numpy 2.0.2, Cython 3.2.4, setuptools 84.2.1, build 1.6.1). Same host caveat as round 1: built on Ubuntu 24.04, so not manylinux_2_28 honest; release wheels come from the manylinux_2_28 container.
- METADATA `Name: cupy-rocm-10-2`, `Version: 14.2.0+rocm10.2`, `Requires-Dist: numpy<2.6,>=2.0`, `Requires-Dist: rocm[device,libraries]<10.3,>=10.2` (dependency left as committed, see the open question). `cupy/_version.py` in the wheel: `'14.2.0+rocm10.2'`; `_rocm_sdk.json` `{"version": "10.2.0"}`; `_wheel.json` `{"cuda": "rocm-10.2", "packaging": "pip"}`; 2435 files, no ROCm library inside.

### Clean-venv test of the wheel (gfx942, `ulimit -c 0`)

New venv (`uv venv --seed`, real pip 26.3, CPython 3.12.3) under the job venv, run with `env -i HOME=$HOME PATH=/usr/bin:/bin HIP_VISIBLE_DEVICES=2`, `<venv>/bin/python -I`, cwd `/tmp`, no `ROCM_HOME`/`LD_LIBRARY_PATH`:

```bash
<venv>/bin/python -m pip install <wheel> "rocm[devel,device-gfx942]==10.2.*" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
```

- Install 55 s; resolved rocm 10.2.0, core, libraries, devel, device-gfx942 and (Finding 3, unchanged) device-gfx1010; numpy 2.5.5. site-packages 9.4G with both device packages (9.1G in a venv with only `rocm[devel,device-gfx942]`, measured before and after `rocm-sdk init`: the devel wheel ships `_devel.tar`, which init unpacks and deletes, so disk use stays about the same; `_rocm_sdk_devel` is 9.0G apparent, 3.1G not shared with core/libraries).
- Devel unpacking happens at the first `import cupy` (item 3 confirmed): `_rocm_sdk_devel` absent after install, first `import cupy` 8.4 s and the directory then exists; second import 0.4 s. Unpacking alone by `rocm-sdk init`: 8.9 s on this host.
- `cupy.show_config()`: CuPy 14.2.0+rocm10.2, AMD ROCm, root and hipcc in the venv's `_rocm_sdk_devel`, runtime 71726434. Smoke (`scripts/smoke.py`: reduction, ElementwiseKernel, RawKernel, hipRAND incl. `choice(replace=False)`, rocSOLVER eigvalsh/solve, hipFFT, hipBLAS matmul, hipSPARSE csr@vec, rocThrust sort, nvtx, profiler): all pass; `/proc/self/maps`: libamdhip64, libhiprtc, libroctx64 from the venv's `_rocm_sdk_core/lib`, hipblas, hipfft, hiprand, hipsparse, rocblas, rocsolver from `_rocm_sdk_libraries/lib`. `CUPY_ACCELERATORS=cub`: float64 sum of 1000003 elements matches NumPy.
- cupy-release-tools `release-tests` (pytest 9.2.0, scipy 1.17.1 added afterwards), run from the patched crt clone: **common 8 passed, sparse 1 passed, nccl 1 passed**. Upstream's `build.sh` verifies ROCm wheels with `release-tests/common` only; `pkg_wheel` (2 tests, `KeyError: 'nccl'`/`'cutensor'`) checks the CUDA wheels' pip preload config, which ROCm wheels do not have, and is not applicable.
- Affected unit tests (`scripts/unit.sh`: `tests/install_tests tests/import_tests tests/cupy_tests/test_init.py tests/cupyx_tests/test_runtime.py` and `core_tests/test_raw.py test_include.py test_cub_reduction.py`, `cuda_tests/test_compiler.py test_nvrtc.py`, from a copy of the tests outside the source tree, `-n 8 --timeout 600`, `CUPY_INSTALL_USE_HIP=1`): **117 passed, 214 skipped, 0 failed** (skips are CUDA-only cases). The first run had 5 collection errors in `install_tests` (`No module named 'distutils'` on Python 3.12 without setuptools in the test venv); with `setuptools==84.2.1` added they pass.

### Item 4: source build against a system-style ROCm with the packages present

System-style tree: `cp -al` of the expanded 10.2 devel root to `<job>/sysrocm/rocm-10.2.0` (outside any site-packages, basename not `_rocm_sdk_*`). Build venv `sys312` (CPython 3.12.3) with `rocm[libraries,devel]==10.2.0` installed, so its scripts dir has `hipconfig`, as in a TheRock-based framework environment:

```bash
export ROCM_HOME=<sysrocm>/rocm-10.2.0 PATH=$ROCM_HOME/bin:/usr/bin:/bin CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx942
<sys312>/bin/python -m build --no-isolation --wheel    # scripts/sysbuild.sh <commit> <name>, fresh copy per commit
```

Then installed into the venv that has the packages and run with `ROCM_HOME` unset, `PATH=<sysrocm>/bin:/usr/bin:/bin`, venv not activated:

| build | wheel METADATA | `_rocm_sdk.json` | run-time `get_rocm_path()` / `get_hipcc_path()` |
|---|---|---|---|
| `5c5da4026` (220 s) | `cupy` `14.2.0`, no `rocm` requirement | absent | `<sysrocm>/rocm-10.2.0`, its `bin/hipcc` |
| `cc1891cc3` (219 s, separate venv `sys312old`, same packages) | `14.2.0+rocm10.2.0`, no `rocm` requirement | absent | the venv's `_rocm_sdk_devel` and its hipcc (the reviewer's item 4) |

With `5c5da4026` every ROCm library maps from `<sysrocm>/rocm-10.2.0/lib` (RPATH), the smoke passes, and the affected unit tests give **117 passed, 214 skipped, 0 failed**. The duplicate check (item 2), with dummy `dist-info` directories on `PYTHONPATH` in that venv (whose own CuPy is `cupy`): `cupy-rocm-10-2` (dash spelling) plus `cupy_rocm_10_3` (underscore spelling) -> warning lists `cupy, cupy-rocm-10-2, cupy-rocm-10-3`; only `cupy_rocm_10_3` -> `cupy, cupy-rocm-10-3`; none -> no warning.

### Item 5: is the binary coupled to the ROCm minor? (per platform)

- **linux**: no. Extension modules link only major sonames: `readelf -d` over `cupy_backends/cuda/libs/*.so` gives `libamdhip64.so.7 libhipblas.so.3 libhiprand.so.1 libhipsparse.so.4 librccl.so.1 librocblas.so.5 librocfft.so.0 librocsolver.so.0 libroctx64.so.4` (plus libc/libstdc++/libgcc_s), and hiprtc is dlopened as `libhiprtc.so.7` (`_cnvrtc.pxi:149`). A different 10.x minor with the same sonames loads.
- **windows**: no by name. The hiprtc DLL name is computed at run time from the HIP runtime version (`_cnvrtc.pxi:144-147`, `hiprtc{MM}{mm}.dll`, so 10.2 -> `hiprtc0717.dll`, a later minor -> its own name), and the modules link `amdhip64_7.dll` and unversioned library DLLs. Untested on the laptop yet.
- The coupling is declared only, on both: the `rocm[...]>=X.Y,<X.(Y+1)` requirement (`setup.py`, from the build's ROCm) and `check_version='X.Y.*'` in `_setup_rocm_sdk` (from `_rocm_sdk.json`; a mismatch warns, since `initialize_process` defaults to `fail_on_version_mismatch=False`, so nothing refuses another ROCm, as the ruling requires). Both stamps, plus the package name and the `+rocmX.Y` label, come from the build, so a new minor's assets still need a rebuild from the released commit (with no source change).

### Open question for jeff (unchanged, not acted on)

The wheel's own ROCm dependency (`setup.py`, `rocm[libraries,device]>=X.Y,<X.(Y+1)`) is left as committed, and the docs keep the validated install line (wheel file plus `rocm[devel,device-<gfx>]==X.Y.*`), per the task. Options as in round 1's Q3: depend on `rocm[libraries,devel]` (works without the docs' extra package except for the device package), keep `device` (installs gfx1010 everywhere until TheRock fixes its fallback), or ship a `[devel]` extra. Each is one line in `setup.py` plus the docs paragraph. The package name (`cupy-rocm-<X>-<Y>` vs `amd-cupy`) is still his choice too; it is now one line in the release-tools config.

### Next

Reviewer for `cc1891cc3..461c8e29a` (and the revised release-tools patch). Remaining steps as in round 1 ("What the remaining steps need"), with `--cuda rocm-sdk` and wheel names `cupy_rocm_10_2-14.2.0+rocm10.2-...`: release wheels in the manylinux_2_28 container, the CUDA compile gate on mi355, wave32, then Windows.

## Review 2026-12-05, round 2 (linux-gfx942, reviewer)

Port Review: cupy-14.2 (`release/14.2.0.amd0`, delta `cc1891cc3..461c8e29a`, plus the revised release-tools patch in `notes-release-tools.md`). Items 2 (duplicate check by name pattern), 3 (docs without a fixed ROCm), 4 (`hipconfig` only for builds with `_rocm_sdk.json`, `cupy/_environment.py:225`) and 5 (coupling record) are addressed; the fork source carries no ROCm version (`git diff mirror-v14.2...HEAD` adds no `10.2`, `rocm10`, `10-2` or `0717`). `jargon.py --port cupy-14.2`: clean. Commit titles within 72, `[ROCm]` on each, AI disclosure, Test Plans, no trailer. The test wheel `cupy_rocm_10_2-14.2.0+rocm10.2-cp312-...whl` in the porter's job directory matches the recorded size, sha256 and METADATA.

**Summary.** The round removes the ROCm version from the source and derives package name and version label in the release tooling, but the label omits the port revision that jeff's refined ruling requires (main `09e44bae`). **Request Changes.**

### Against the release ruling

1. The wheel version is `14.2.0+rocm10.2`; the ruling (notes "Release ruling 2026-12-04", third bullet; main `09e44bae`, moat-checkup "Names") requires `<ver>+rocm<X.Y>.amd<rev>`, i.e. `14.2.0+rocm10.2.amd0` for this line, with `<rev>` an integer constant in the port's source that a fix release increases and the build stamping only the `rocm<X.Y>` part. Today the fork has no revision constant and the release tooling builds the label from the ROCm version alone (`notes-release-tools.md:154` in `dist.py` and `:401` in `native_build.py`, `local_version = f'rocm{platform_version}'`). Fix: add the revision as an integer constant in the fork source (kept out of `__version__`, so a source build and a CUDA build still report upstream's `14.2.0`), set to `0` to match the branch `release/14.2.0.amd0` and the tag `v14.2.0-amd0`; have both `dist.py` and `native_build.py` read it from the copied tree and pass `rocm{X.Y}.amd{rev}` to `set_local_version`. Also update `docs/source/install.rst:466` (versioned ``<CuPy version>+rocm<X>.<Y>``) and the wheel file name at `:469` to the `.amd<rev>` form, the `WHEEL_LONG_DESCRIPTION_ROCM_SDK` text if it names the label, and the notes' wheel names. `9569b36a3`'s body says the build writes a `+rocm<X.Y>` label; the commit adding the constant should state the corrected `+rocm<X.Y>.amd<rev>` form (no amend). Rebuild one test wheel and check `Version: 14.2.0+rocm10.2.amd0` in METADATA and in `cupy.__version__`.

### Backward Compatibility (upstream)

2. `cupy/_environment.py:804` (`7af63f2dd`): `dist.metadata['Name']` on a distribution whose metadata has no `Name` (an empty or broken `*.dist-info` left by an interrupted install) returns `None` with `DeprecationWarning: Implicit None on return values is deprecated and will raise KeyErrors` on Python 3.12 and 3.14 (checked with CPython 3.12.3 and 3.14.8 on a dummy `noname-1.0.dist-info`; 3.10 is silent), and will raise `KeyError` once importlib.metadata drops the fallback. This loop runs unguarded at every `import cupy` (`cupy/__init__.py:12`), so such an environment would then fail to import CuPy, and under CuPy's own pytest config (`pyproject.toml:84`, `error::DeprecationWarning`) the warning is already an error. Use `dist.metadata.get('Name', '')`, which returns `''` with no warning on 3.10, 3.12 and 3.14 under `-W error` (checked).

### Facts behind the open question (the wheel's ROCm dependency; jeff's choice, not reviewed)

Re-checked in the round-2 job venv (ROCm 10.2.0): `_rocm_sdk_core/include` holds only `CL amd_comgr aqlprofile-sdk hip hsa hsakmt rocprofiler-register roctracer` (plus `hip_prof_str.h`), `_rocm_sdk_libraries` has no `include`, and `thrust`, `hipcub` and `rocprim` exist only in `_rocm_sdk_devel/include`; so `rocm[libraries,device]` alone still cannot compile a kernel (Finding 2). The test wheel still declares `Requires-Dist: rocm[device,libraries]<10.3,>=10.2`, so the published dependency would install the gfx1010 device package (Finding 3) and no devel. The devel wheel ships `rocm_sdk_devel/_devel.tar` (3323381760 bytes per its RECORD), which `rocm_sdk/_devel.py:500` unlinks after expansion, consistent with the porter's measurement that `rocm-sdk init` leaves disk use about the same. `_rocm_sdk_devel/.info/version` reads `10.2.0`, the file `native_build.py` derives `X.Y` from.

## Porter 2026-12-05, round 3 (linux-gfx942, porter): review round 2 items 1-2

Host as before (MI300X gfx942, `HIP_VISIBLE_DEVICES=2`). Fork `release/14.2.0.amd0` pushed `461c8e29a..5555733b0`, two new commits (no amend, no force):

| commit | item | change |
|---|---|---|
| `72b68aa45` | 1 | `[ROCm] Add the release revision to the ROCm wheel version`: `_amd_revision = 0` in `cupy/_version.py`, outside `__version__` (a source or CUDA build still reports `14.2.0`); install guide's version and wheel file name now `<CuPy version>+rocm<X>.<Y>.amd<revision>`. The body states that the wheel version is `+rocm<X.Y>.amd<revision>`, not the `+rocm<X.Y>` that `9569b36a3` says. |
| `5555733b0` | 2 | `[ROCm] Read a distribution name without the implicit None`: `dist.metadata.get('Name', '')` in the duplicate check. |

`WHEEL_LONG_DESCRIPTION_ROCM_SDK` does not name the label (it says `cupy_rocm_{wheel_suffix}-*.whl`), so it is unchanged. `jargon.py --port cupy-14.2`: clean. `prose.py` on both bodies: clean. Lint: `ruff@0.14.9 check` and `autopep8@2.3.2 --diff` clean on `cupy/_version.py cupy/_environment.py`; `mypy==2.3.0 --platform linux` (numpy, types-setuptools, types-PyYAML) on `cupy/_environment.py cupy/_version.py cupy/__init__.py setup.py`: no issues.

Release tooling (`notes-release-tools.md`, patch regenerated against `61a014b` and checked by round trip: extracted from the notes, applied to a fresh `v14.2.0` worktree, identical to the build clone): new `dist_utils.get_amd_revision_from_source_tree` (execs `cupy/_version.py` as `get_version_from_source_tree` does, asserts a non-negative int); `native_build.py` (from `--source`) and `dist.py` (from `source`, the tree it copies) both build `local_version = f'rocm{X.Y}.amd{revision}'`, which `set_local_version` writes into the copied tree. `ruff@0.14.9 check .` clean; `mypy==2.3.0` (repo strict config, tomli, tomli_w, types-PyYAML): no issues in 11 files. The Docker path is still untested (no Docker here).

### Test wheel (not a release asset)

ROCm 10.2.0 packages in a job venv (`rocm[libraries,devel]==10.2.0`, `rocm-sdk-device-gfx942==10.2.0`, `rocm-sdk init`), build venv CPython 3.12.3 with numpy 2.0.2, Cython 3.2.4, setuptools 84.2.1, build 1.6.1. From a copy of the fork at `5555733b0`, all 25 Linux targets, `CUPY_NUM_BUILD_JOBS=192` (physical cores):

```bash
utils/timeit.sh cupy-14.2 compile -- scripts/wheel.sh 3.12 <b312>/bin/python <copy of the fork>   # ROCM_SDK_ROOT=<10.2.0 devel root>; native_build.py --cuda rocm-sdk
```

- `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp312-cp312-manylinux_2_28_x86_64.whl`, 54072672 bytes, sha256 `1d206cf978fa879664805bc16df576f45677b027d47c7dce560f673cb78d750f`, 3401 s. Built on Ubuntu 24.04 as before, so the manylinux tag is not honest; release wheels come from the manylinux_2_28 container.
- METADATA `Name: cupy-rocm-10-2`, **`Version: 14.2.0+rocm10.2.amd0`**, `Requires-Dist: rocm[device,libraries]<10.3,>=10.2` (left as committed, open question). Wheel's `cupy/_version.py`: `__version__ = '14.2.0+rocm10.2.amd0'`, `_amd_revision = 0`; `_rocm_sdk.json` `{"version": "10.2.0"}`; `_wheel.json` `{"cuda": "rocm-10.2", "packaging": "pip"}`; 2435 files, no ROCm library inside.

### Clean venv on gfx942 (`ulimit -c 0`)

New venv (`uv venv --seed`, real pip, CPython 3.12.3), `env -i HOME PATH=<venv>/bin:/usr/bin:/bin HIP_VISIBLE_DEVICES=2`, cwd `/tmp`, no `ROCM_HOME`/`LD_LIBRARY_PATH`:

```bash
<venv>/bin/python -I -m pip install <wheel> "rocm[devel,device-gfx942]==10.2.*" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
<venv>/bin/rocm-sdk init
```

- Install 60 s including the test deps; resolved rocm 10.2.0 core/libraries/devel/device-gfx942 and still device-gfx1010 (Finding 3), numpy 2.5.5.
- `cupy.__version__` and `importlib.metadata.version('cupy-rocm-10-2')`: both `14.2.0+rocm10.2.amd0`; `show_config()`: CuPy 14.2.0+rocm10.2.amd0, AMD ROCm, root and hipcc in the venv's `_rocm_sdk_devel`, build version 71726434. Smoke (`scripts/smoke.py`, as round 2): all pass, every ROCm library mapped from the venv's `_rocm_sdk_core/lib` / `_rocm_sdk_libraries/lib`.
- Item 2: a `noname-1.0.dist-info` with `Metadata-Version: 2.1` only on `PYTHONPATH`: `python -W error -c "import cupy"` imports (the old `dist.metadata['Name']` raises `DeprecationWarning: Implicit None on return values is deprecated` under `-W error` on 3.12.3, checked with the same dist-info); with that plus a dummy `cupy_rocm_10_3` the warning lists `cupy-rocm-10-2, cupy-rocm-10-3`; with neither, no warning. `tests/cupy_tests/test_init.py tests/import_tests` under CuPy's pytest config (DeprecationWarning is an error) with the no-name dist-info on the path: 18 passed, 1 skipped.
- cupy-release-tools `release-tests` from the patched clone: **common 8 passed, sparse 1 passed, nccl 1 passed** (`pkg_wheel` not applicable to ROCm wheels, as in round 2).
- Affected unit tests (`scripts/unit.sh`, same set as round 2, from a copy of the tests outside the tree, `-n 8 --timeout 600`, `CUPY_INSTALL_USE_HIP=1`, setuptools 84.2.1 in the venv): **117 passed, 214 skipped, 0 failed**.

### Open question for jeff (unchanged, not acted on)

The wheel's ROCm dependency (`rocm[libraries,device]>=X.Y,<X.(Y+1)`) is left as committed; options as in round 2.

### Next

Reviewer for `461c8e29a..5555733b0` and the revised release-tools patch. Then as before: release wheels in the manylinux_2_28 container (`cupy_rocm_10_2-14.2.0+rocm10.2.amd0-...`), the CUDA compile gate on mi355, wave32, then Windows.

## Review 2026-12-05, round 3 (linux-gfx942, reviewer)

Port Review: cupy-14.2 (`release/14.2.0.amd0`, delta `461c8e29a..5555733b0`, plus the revised release-tools patch in `notes-release-tools.md`). Round-2 item 1 (port revision in the wheel version) and item 2 (`dist.metadata.get('Name', '')`) are addressed. `jargon.py --port cupy-14.2`: clean. Both commit titles are 57 characters, `[ROCm]`, AI disclosure by prose, Test Plans, no trailer. `git diff mirror-v14.2...HEAD` still adds no `10.2`, `rocm10`, `10-2` or `0717`. The fork clone is clean at `5555733b0`.

What was checked independently:
- Ruling ("Release ruling 2026-12-04", main `09e44bae`): `_amd_revision = 0` sits in `cupy/_version.py` outside `__version__`, so a source build or a CUDA build reports `14.2.0`. It matches branch `release/14.2.0.amd0` and tag `v14.2.0-amd0`. Only the build stamps `rocm<X.Y>`. The release-tools patch (lines 47-472 of `notes-release-tools.md`) applies cleanly to a fresh cupy-release-tools `v14.2.0` (`61a014b`). Run against a copy of the fork, `get_amd_revision_from_source_tree` returns `0` and `set_local_version(..., 'rocm10.2.amd0')` rewrites `_version.py` to `'14.2.0+rocm10.2.amd0'`; the `rocm-sdk` name formats to `cupy-rocm-10-2`. In `dist.py`, `source` is the method argument and is already used for `get_version_from_source_tree`, so the revision comes from the same tree. `packaging.version` orders `+rocm10.2.amd0 < +rocm10.2.amd1 < +rocm10.3.amd0 < +rocm10.10.amd0`.
- Test wheel in the round-3 job directory: 54072672 bytes, sha256 `1d206cf9...750f`, METADATA `Name: cupy-rocm-10-2`, `Version: 14.2.0+rocm10.2.amd0`. The wheel's `_version.py` has the same version with `_amd_revision = 0`. All of this matches the porter's record.
- Item 2: an empty `*.dist-info` (no METADATA) and one with no `Name`: `dist.metadata.get('Name', '')` returns `''` with no warning under `-W error` on CPython 3.10.22, 3.12.3 and 3.14.8.

No findings. **Approve.**

### Facts behind the open question (the wheel's ROCm dependency; jeff's choice, not reviewed)

Re-checked in the porter's round-3 clean venv (`rocm` 10.2.0). `_rocm_sdk_core/include` holds only `CL amd_comgr aqlprofile-sdk hip hip_prof_str.h hsa hsakmt rocprofiler-register roctracer`. `_rocm_sdk_libraries` has no `include`. `thrust`, `hipcub` and `rocprim` exist only in `_rocm_sdk_devel/include`, and `_rocm_sdk_devel/.info/version` is `10.2.0`. That venv on this gfx942 host has both `rocm_sdk_device_gfx942` and `rocm_sdk_device_gfx1010` installed (Finding 3). `setup.py:88` still declares `rocm[libraries,device]>=X.Y,<X.(Y+1)`, and so does the test wheel's METADATA. As published, that dependency would compile no kernel without devel (Finding 2) and would install the gfx1010 device package.

For the validators, not findings: the Docker path (`dist.py` with `ROCM_SDK_VERSION`, `Dockerfile.rocm-sdk`) is still untested, and the release wheels must come from the manylinux_2_28 container.

## Validation 2026-12-05 (linux-gfx1100, validator)

Host: Radeon PRO W7900-class gfx1100 (wave32, 45 GB, MES), `HIP_VISIBLE_DEVICES=0` pinned by the dispatcher, Ubuntu 24.04 (glibc 2.39). ROCm: TheRock 10.2.0 Python packages in the job venv (`rocm[libraries,devel]==10.2.0` + `rocm-sdk-device-gfx1100==10.2.0`, `rocm-sdk init`; HIP 7.17.26434), Python 3.11.17, numpy 2.0.2, Cython 3.2.4, setuptools 84.2.1, scipy 1.17.1, pytest 7.3.2, pytest-xdist 3.3.1, pytest-timeout, hypothesis 6.56.4. Fork: fresh `git clone --recurse-submodules -b release/14.2.0.amd0 https://github.com/ROCm/cupy.git` at **`5555733b0`** (submodule pins identical to the tag). Baseline: a worktree at `v14.2.0` (`dc1552a32`), unmodified.

### Development build (both trees, same command)

```bash
export ROCM_HOME=$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel PATH=$FLEET_VENV/bin:$ROCM_HOME/bin:$PATH
export CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx1100 CUPY_NUM_BUILD_JOBS=16
utils/timeit.sh cupy-14.2 compile -- bash -c "cd <tree> && python setup.py build_ext --inplace -v"
```

Both EXIT 0 (release 208 s, the two built concurrently). The release tree writes `cupy/.data/_rocm_sdk.json` = `{"version": "10.2.0"}`.

### Full test suite: v14.2.0 versus the release head, ROCm 10.2, gfx1100

Same 53 targets as the porter's comparison (every subdirectory of `tests/cupy_tests`, `tests/cupyx_tests` and `cupyx_tests/scipy_tests`, plus each top-level `test_*.py`), each its own pytest process, one target at a time alternating release then baseline (`agent_space/suite2.sh`):

```bash
ulimit -c 0
export CUPY_TEST_GPU_LIMIT=1 CUPY_TEST_FULL_COMBINATION=0 GPU_MAX_HW_QUEUES=1 CUPY_CACHE_DIR=<per-tree dir> PYTHONPATH=<tree>
cd <tree> && timeout --signal INT --kill-after 60 14400 python -m pytest -n 6 -rfEX --timeout 600 -p no:cacheprovider -q --junitxml=<out>.xml <target>
```

| tree | ids | passed | failed | error | skipped | xfail | wall (sum) |
|---|---|---|---|---|---|---|---|
| base v14.2.0 | 108618 | 95911 | 365 | 1 | 7601 | 4740 | 5999 s |
| release 5555733b0 | 108618 | 96070 | 206 | 1 | 7601 | 4740 | 5949 s |

- Same test-id set. **No test fails on the release head that passes on the baseline.**
- 159 fail on the baseline and pass on the release head, exactly the gfx942 set by target: sparse_tests 104, random_tests 37 (`choice(replace=False)`), special_tests 16, `test_cusparse.py` 2 (the hiprtc C integer type failures `2a1edfad9` fixes). Per-target rc identical except `test_cusparse.py` (base 1, release 0).
- 207 identical failures (206 failed + the collection error `statistics_tests/test_histogram.py::TestCubHistogram`): interpolate 141, sparse 41, special 9 (xsf complex overloads), linalg 4 (`TestSVD` rank3/rank4 loop), jit 3, core 2 (`test_pow_python_scalar_fastpath[3|3.0]`), and one each in binary (`test_bitwise_count`), cuda (`test_pointer_get_memory_type`), math (`TestUfuncSlow::test_casting_dtype_unsafe_ignore_warnings`), random (`TestRandomState::test_methods`), sorting, testing (`TestPackageRequirements::test_installed`). Differences from gfx942's identical set, all the same on both trees here: `jit_tests/test_cub.py::TestCubWarpReduce` `test_reduce_max`/`test_reduce_sum`/`test_sum` (AssertionError, wave32), `sorting_tests/test_search.py::TestSearch::test_argmax_int32_overflow` (`OutOfMemoryError` allocating 34359738880 bytes on this 45 GB card), and one more sparse id. Upstream's on ROCm 10.2 gfx1100; not in this delta.
- First attempt hung (not counted): both trees concurrently with `-n 6` each (12 HIP processes on the one GPU, default `GPU_MAX_HW_QUEUES=4`). After about 8 minutes no test completed in either `core_tests` run for 20 minutes: every worker at 100 % CPU, GPU busy, no pytest-timeout firing. Stopping it did not wedge the card (a reduction ran in 1.8 s right after). Rerun as above, one tree at a time with one hardware queue per process (6 queues in total, both trees under identical settings): no stall. Lesson below.

### Test wheel with the release-tools patch (not a release asset)

`notes-release-tools.md` patch extracted and applied with `git apply` to a fresh `git clone -b v14.2.0 https://github.com/cupy/cupy-release-tools.git` (`61a014b`): applies cleanly. Source: a second fresh recursive clone of `release/14.2.0.amd0` at `5555733b0`. Build venv: CPython 3.12.3 (uv venv under the job venv) with `requirements.cupy-build.txt` (numpy 2.0.2, Cython 3.2.4), setuptools 84.2.1, build 1.6.1, wheel 0.48.0, tomli, tomli_w. All 25 Linux targets:

```bash
export ROCM_SDK_ROOT=$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel HCC_AMDGPU_TARGET=<the 25 targets in notes-release-tools.md> CUPY_NUM_BUILD_JOBS=16
utils/timeit.sh cupy-14.2 compile -- <b312>/bin/python native_build.py --cuda rocm-sdk --python 3.12 --python-exe <b312>/bin/python --source <clone> --output <dir>
```

- `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp312-cp312-manylinux_2_28_x86_64.whl`, 54031181 bytes, sha256 `96aa9f6ad1d1153641458cd98ca2a9a9d9ce1e3c085c8d19419e1f9d567f65ab`, 3414 s. Built on Ubuntu 24.04, so the manylinux tag is not honest (as on gfx942); release wheels come from the manylinux_2_28 container.
- METADATA `Name: cupy-rocm-10-2`, `Version: 14.2.0+rocm10.2.amd0`, `Requires-Dist: rocm[device,libraries]<10.3,>=10.2` (open question unchanged). Wheel's `cupy/_version.py`: `'14.2.0+rocm10.2.amd0'`, `_amd_revision = 0`; `_rocm_sdk.json` `{"version": "10.2.0"}`; `_wheel.json` `{"cuda": "rocm-10.2", "packaging": "pip"}`; 2435 files, no ROCm library inside. The clone stayed clean.
- The first build attempt failed at `python -m build --no-isolation`: `Unmet dependencies ... wheel: not installed` (CuPy's `build-system.requires` lists `wheel`; the build venv lacked it). Environment, not the port; the porter's build venvs had it. The release container's build venvs need `wheel` alongside `requirements.cupy-build.txt`, `build`, `tomli` and `tomli_w` (native_build.py's docstring names only the first two).

### Clean-venv install of the wheel on gfx1100 (`ulimit -c 0`)

New venv (`uv venv --seed`, real pip, CPython 3.12.3), `env -i HOME=$HOME PATH=<venv>/bin:/usr/bin:/bin HIP_VISIBLE_DEVICES=0`, `python -I`, cwd `/tmp`, no `ROCM_HOME`/`LD_LIBRARY_PATH`; the docs' install line with this GPU's ISA:

```bash
<venv>/bin/python -I -m pip install <wheel> "rocm[devel,device-gfx1100]==10.2.*" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
<venv>/bin/rocm-sdk init
```

- Install 49 s; resolved `rocm` 10.2.0 core/libraries/devel/device-gfx1100, plus device-gfx1010 (Finding 3, unchanged), numpy 2.5.5.
- `cupy.__version__` and `importlib.metadata.version('cupy-rocm-10-2')`: both `14.2.0+rocm10.2.amd0`. `show_config()`: AMD ROCm, root and hipcc in the venv's `_rocm_sdk_devel`, build/driver/runtime 71726434.
- Smoke (`agent_space/smoke.py`: float64 reduction of 1000003 elements, ElementwiseKernel, RawKernel, hipRAND normal and `choice(replace=False)`, rocSOLVER eigvalsh/solve, hipFFT, hipBLAS matmul, hipSPARSE csr@vec, rocThrust sort, nvtx, profiler): **all pass**. `/proc/self/maps`: libamdhip64, libhiprtc, libroctx64 from the venv's `_rocm_sdk_core/lib`; hipblas, hipblaslt, hipfft, hiprand, hipsparse, rocblas, rocfft, rocsolver from `_rocm_sdk_libraries/lib`. `CUPY_ACCELERATORS=cub`: the CUB reduction accelerator is active and a sum of 1000003 elements matches NumPy.
- cupy-release-tools `release-tests` (pytest 9.2.0, scipy 1.18.1 added afterwards), run from the patched clone: **common 8 passed, sparse 1 passed, nccl 1 passed**. `pkg_wheel` 2 failed (`KeyError` on `nccl`/`cutensor`: CUDA wheels' preload config, not applicable to ROCm wheels, as on gfx942).
- Affected unit tests against the installed wheel (the porter's set: `tests/install_tests tests/import_tests tests/cupy_tests/test_init.py tests/cupyx_tests/test_runtime.py`, `core_tests/test_raw.py test_include.py test_cub_reduction.py`, `cuda_tests/test_compiler.py test_nvrtc.py`, from a copy of `tests/`, `install/` and `pyproject.toml` outside any source tree, `-n 4 --timeout 600`, `CUPY_INSTALL_USE_HIP=1 CUPY_TEST_GPU_LIMIT=1 GPU_MAX_HW_QUEUES=1`, setuptools 84.2.1 in the venv): **117 passed, 214 skipped, 0 failed**, the gfx942 counts. (A first run without `CUPY_TEST_GPU_LIMIT=1` and without `install/` gave 19 `hipErrorInvalidDevice` failures in the two-GPU `test_context_switch_*` cases and 5 `No module named 'cupy_builder'` collection errors: harness setup.)

### Other gates

- CUDA compile gate: not run here (no CUDA toolkit on this host). Not recorded at `5555733b0` yet; it lands on the mi355 host.
- `python3 utils/jargon.py --port cupy-14.2`: clean. Docs: `docs/source/install.rst` documents the ROCm wheels and the Windows ROCm source build where upstream documents its builds.
- Integrity: `git -C projects/cupy-14.2/src status --porcelain` shows only untracked build output at `5555733b0`.

Verdict for linux-gfx1100 (wave32): **pass** at `5555733b0`, same failure set as unmodified v14.2.0 minus the 159 the port fixes.

## Lesson for cuda-to-rocm: many test processes on one RDNA GPU can hang for good

For the validation reference (running a project's test suite in parallel). On a gfx1100 (RDNA3, MES-scheduled) GPU, two pytest-xdist runs of `-n 6` each (12 HIP processes, default `GPU_MAX_HW_QUEUES=4`, so up to 48 compute queues requested) stopped making progress after a few minutes: every worker at 100 % CPU in a HIP wait, the GPU busy, no test finishing, and pytest-timeout never firing because the workers spin inside native code. The same suite ran to completion with one run at a time and `GPU_MAX_HW_QUEUES=1` per process (6 queues in total). This is the same shape as a gfx1201 report in which two processes holding 10 compute queues stall for good while 6 pass. When a parallel GPU run on RDNA stops progressing with workers spinning, suspect queue oversubscription before the code under test: cap the processes per GPU times `GPU_MAX_HW_QUEUES` (6 is known good), and run the baseline with identical settings so the comparison stays fair. `GPU_MAX_HW_QUEUES=1` makes all of a process's streams share one queue, so it cannot test a project whose correctness depends on two streams running concurrently. Detect the stall with a watchdog on log growth, since per-test timeouts do not fire.

## Validation 2026-12-05 (linux-gfx942, validator)

Host: MI300X (gfx942, wave64, 192 GB), `HIP_VISIBLE_DEVICES=0` pinned by the dispatcher, Ubuntu 24.04 (glibc 2.39). ROCm: TheRock 10.2.0 Python packages in the job venv (`rocm[libraries,devel]==10.2.0` + `rocm-sdk-device-gfx942==10.2.0`, `rocm-sdk init`; HIP 7.17.26434), Python 3.11.17, numpy 2.0.2, Cython 3.2.4, scipy 1.17.1, pytest 7.3.2, pytest-xdist 3.3.1, pytest-timeout 2.4.0, hypothesis 6.56.4. Fork: fresh `git clone --recurse-submodules -b release/14.2.0.amd0 https://github.com/ROCm/cupy.git` into `projects/cupy-14.2/src`, at **`5555733b0`**. Baseline: a fresh recursive clone of `mirror-v14.2` (`dc1552a32` = `v14.2.0`), unmodified; submodule pins identical.

### Development build (both trees, same command)

```bash
export ROCM_HOME=$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel PATH=$FLEET_VENV/bin:$ROCM_HOME/bin:$PATH
export CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx942 CUPY_NUM_BUILD_JOBS=96
utils/timeit.sh cupy-14.2 compile -- bash -c "cd <tree> && python setup.py build_ext --inplace -v"
```

Both EXIT 0 (built concurrently). The release tree writes `cupy/.data/_rocm_sdk.json` = `{"version": "10.2.0"}`.

### Full test suite: v14.2.0 versus the release head, ROCm 10.2, gfx942

The porter's 53 targets and command (`-n 12 -rfEX --timeout 600 -p no:cacheprovider`, `CUPY_TEST_GPU_LIMIT=1 CUPY_TEST_FULL_COMBINATION=0`, per-tree `CUPY_CACHE_DIR`, `ulimit -c 0`), both trees concurrently, while the 25-target test wheel built on the CPU. That first pass was noisy on **both** trees (base 718 failed + 11 errors, release 3614 + 35, against the porter's 360 / 201): release `fft_tests` 261 `CUFFT_INTERNAL_ERROR` at plan creation, `signal_tests` 46 `hipErrorNoBinaryForGpu` plus a worker spinning at 100 % CPU for over 20 minutes in `TestSosFiltFilt::test_sosfiltfilt_1d[constant-1-11]` (pytest-timeout never fired; killed by hand, xdist named the test), `sparse_tests` 2899 failed, nearly all `hipErrorInvalidSource` returned by `hipGetDevice`, i.e. HIP's sticky error after an earlier fault in that worker; the baseline's `sparse_tests` had 2 workers spinning the same way for 45 minutes (killed). Each of these was load-dependent, not the port: `fft_tests` on the release tree alone gave the baseline's result; the SosFiltFilt test passes serially on both trees, with fresh or shared kernel cache; a `-n 12` rerun of the signal subset passed 3192/3192 on the baseline alone, and the same subset stalled on **both** trees when run concurrently with another `-n 12` session (both killed at 560 s).

So the 16 targets with any failure in either tree were rerun one tree at a time (release first, then baseline), nothing else on the GPU, fresh `CUPY_CACHE_DIR`, same pytest command with a 1800 s per-target kill (`agent_space/suite2.sh`). Totals: the 37 clean first-pass targets plus the 16 reruns, one record per test id, worst outcome:

| tree | ids | passed | failed | error | skipped | xfail |
|---|---|---|---|---|---|---|
| base v14.2.0 | 108618 | 95900 | 362 | 1 | 7614 | 4741 |
| release 5555733b0 | 108618 | 96055 | 204 | 1 | 7617 | 4741 |

- Same test-id set. 159 fail on the baseline and pass on the release head, exactly the porter's set: sparse_tests 104, random_tests 37, special_tests 16, `test_cusparse.py` 2 (the hiprtc C integer type failures `2a1edfad9` fixes).
- 204 identical failures + the identical collection error (`TestCubHistogram`): interpolate 141, sparse 40, special 9, linalg 4, core 2, sorting 2, and one each in binary, cuda, math (`TestUfuncSlow::test_casting_dtype_unsafe_ignore_warnings`, 600 s timeout), random, statistics, testing. Against the porter's 201 the only addition is sorting's `TestSearch::test_argmax_int32_overflow` / `test_argmin_int32_overflow` (`OutOfMemoryError` allocating 34359738880 bytes while other workers hold memory), failing on both trees.
- One id failed on the release tree and passed on the baseline in the merged set: `math_tests/test_sumprod.py::TestCumprod::test_cumprod_huge_array`, `OutOfMemoryError` allocating 4294967296 bytes with 320 KB allocated (memory held by other xdist workers on the shared GPU). The baseline failed the same test in its first pass; run alone it passes 2/2 on the release tree and 2/2 on the baseline. Load-dependent, not a regression.
- **No test fails on the release head that passes on the baseline.**
- `tests/install_tests tests/import_tests` (`CUPY_INSTALL_USE_HIP=1`): 13 passed, 1 skipped on both trees.

### Test wheel with the release-tools patch (not a release asset)

Patch extracted from `notes-release-tools.md` and applied with `git apply` to a fresh `git clone -b v14.2.0 https://github.com/cupy/cupy-release-tools.git` (`61a014b`): applies cleanly. Source: a second fresh recursive clone of `release/14.2.0.amd0` at `5555733b0` (stayed clean). Build venv: uv-managed CPython 3.12.15 with `requirements.cupy-build.txt` (numpy 2.0.2, Cython 3.2.4), setuptools 84.2.1, build 1.6.1, wheel, tomli, tomli_w. All 25 Linux targets:

```bash
export ROCM_SDK_ROOT=$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel HCC_AMDGPU_TARGET=<the 25 targets in notes-release-tools.md> CUPY_NUM_BUILD_JOBS=192
utils/timeit.sh cupy-14.2 compile -- <b312>/bin/python native_build.py --cuda rocm-sdk --python 3.12 --python-exe <b312>/bin/python --source <clone> --output <dir>
```

- `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp312-cp312-manylinux_2_28_x86_64.whl`, 57862723 bytes, sha256 `db278501ed915deb53a95e313cb5bdd96fed14bce493d33747fcf20b2286af7c`, about 55 min. Built on Ubuntu 24.04, so the manylinux tag is not honest; release wheels come from the manylinux_2_28 container.
- 3.8 MB larger than the porter's and gfx1100's wheels only because uv's standalone CPython compiles extensions with `-g` (`.debug_info` etc. in the host `.so` files); device code matches: `.hip_fatbin` compressed (`CCOB`), cub 6960205 bytes, thrust 10215488 bytes. A release build with a Python whose `CFLAGS` carry `-g` should be checked for this (or stripped).
- METADATA `Name: cupy-rocm-10-2`, `Version: 14.2.0+rocm10.2.amd0`, `Requires-Dist: numpy<2.6,>=2.0`, `Requires-Dist: rocm[device,libraries]<10.3,>=10.2` (open question unchanged). Wheel's `cupy/_version.py`: `'14.2.0+rocm10.2.amd0'`, `_amd_revision = 0`; `_rocm_sdk.json` `{"version": "10.2.0"}`; `_wheel.json` `{"cuda": "rocm-10.2", "packaging": "pip"}`; 2435 files, no ROCm library inside; `cub.so` DT_NEEDED only `libamdhip64.so.7` plus the C/C++ runtime, no RPATH/RUNPATH.
- First attempt failed at `python -m build --no-isolation` with `Unmet dependencies ... wheel: not installed`, as on gfx1100 (build venv setup; `wheel` added).

### Clean-venv install of the wheel on gfx942 (`ulimit -c 0`)

New venv (`uv venv --seed`, real pip, CPython 3.12.15), `env -i HOME=$HOME PATH=<venv>/bin:/usr/bin:/bin HIP_VISIBLE_DEVICES=0`, `python -I`, cwd `/tmp`, no `ROCM_HOME`/`LD_LIBRARY_PATH`; the docs' install line:

```bash
<venv>/bin/python -I -m pip install <wheel> "rocm[devel,device-gfx942]==10.2.*" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
<venv>/bin/rocm-sdk init
```

- Install 59 s; resolved `rocm` 10.2.0 core/libraries/devel/device-gfx942 plus device-gfx1010 (Finding 3, unchanged), numpy 2.5.5. `rocm-sdk init` 5 s.
- `cupy.__version__` and the installed distribution: `cupy-rocm-10-2` `14.2.0+rocm10.2.amd0`. `show_config()`: AMD ROCm, root and hipcc in the venv's `_rocm_sdk_devel`, build/driver/runtime 71726434.
- Smoke (`agent_space/smoke.py`: float64 reduction of 1000003 elements, ElementwiseKernel, RawKernel, hipRAND normal and `choice(replace=False)`, rocSOLVER eigvalsh/solve, hipFFT, hipBLAS matmul, hipSPARSE csr@vec, rocThrust sort, nvtx, profiler): **all pass**. `/proc/self/maps`: libamdhip64, libhiprtc, libroctx64 from the venv's `_rocm_sdk_core/lib`; hipblas, hipblaslt, hipfft, hiprand, hipsparse, rccl, rocblas, rocfft, rocrand, rocsolver, rocsparse from `_rocm_sdk_libraries/lib`; nothing from the job venv or `/opt`. `CUPY_ACCELERATORS=cub`: reduction accelerators `[1]`, sum matches NumPy; `cupyx.jit.cub` imports.
- cupy-release-tools `release-tests` (pytest 9.2.0, scipy 1.18.1 added afterwards), from the patched clone: **common 8 passed, sparse 1 passed, nccl 1 passed** (`pkg_wheel` not applicable to ROCm wheels, as recorded before).

### Other gates

- CUDA compile gate: not run here (no CUDA toolkit on this host); not yet recorded at `5555733b0`, it lands on the mi355 host.
- `python3 utils/jargon.py --port cupy-14.2`: clean. Docs: `docs/source/install.rst` documents the ROCm wheels (versioned `+rocm<X>.<Y>.amd<revision>`, the validated install line) and the ROCm source builds.
- Integrity: `git -C projects/cupy-14.2/src status --porcelain --untracked-files=no` empty at `5555733b0`.
- The parallel-run stall in the gfx1100 lesson above also shows on gfx942 (CDNA3, not MES): three `-n 12` sessions on one MI300X (36 HIP processes, default queues) gave workers spinning at 100 % CPU with no pytest-timeout, and faults that left HIP's sticky error in a worker (every later call, even `hipGetDevice`, returned `hipErrorInvalidSource`), on both trees alike. One `-n 12` session at a time with default queues ran clean. On CDNA the porter's two concurrent sessions (24 processes) did complete, so the threshold is load-dependent.

Verdict for linux-gfx942 (wave64): **pass** at `5555733b0`, same failure set as unmodified v14.2.0 minus the 159 the port fixes; the wheel installs with the docs' line and passes the smoke test and upstream's release-tests.

## Container-built wheels 2026-12-05 (gfx942)

Evidence only. I took no lock and changed no stage or platform state. The wheels were built by jeff in a manylinux_2_28 container with the `notes-release-tools.md` patch (`native_build.py`, all 25 Linux targets) from ROCm/cupy `release/14.2.0.amd0` at `5555733b0`, the validated head. They were staged at `/var/lib/jenkins/fleet/shared/manylinux/cupy-5555733b0/` and used in place, never rebuilt or modified (`sha256sum -c` still OK at the end). Host: MI300X partition with 24 GB VRAM, `HIP_VISIBLE_DEVICES=2` pinned by the dispatcher, Ubuntu 24.04. Everything below ran under `ulimit -c 0` with no `PYTHONPATH`.

| wheel | size | sha256 |
|---|---|---|
| `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp310-cp310-manylinux_2_28_x86_64.whl` | 58380535 | `97bfb564a882b2dcceccb5ae9f7ee6f87ea947d1291bac613056a53fab807ca5` |
| `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp311-cp311-manylinux_2_28_x86_64.whl` | 60071592 | `5efba344cfca26f27055aa0792d09fa13a1e83928dd0100b2837023616758515` |
| `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp312-cp312-manylinux_2_28_x86_64.whl` | 60196196 | `1252a27f5b72937f114b369979e2131ffc5191901945d76b59d3416a7beee9f6` |
| `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp313-cp313-manylinux_2_28_x86_64.whl` | 59810816 | `65f0b5242afc7ca9667efe546b29c4533b851ca5fe90f256b5d96d32b1a66458` |
| `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp314-cp314-manylinux_2_28_x86_64.whl` | 59281590 | `01b359682b3ae7528c4d273dd1bca8aa48fbe5e01fa0613d6beebf12a98aec8b` |

### Inspection (all five)

- `auditwheel show` (auditwheel 6.8.2, in a separate tools venv): each one is constrained to `manylinux_2_24_x86_64` by its versioned symbols, so the `manylinux_2_28` file name is honest. auditwheel lists libamdhip64, libroctracer64 and libroctx64 as external, which is intended. The WHEEL `Tag:` is `cp3XX-cp3XX-linux_x86_64`, as with upstream's rename-only flow.
- METADATA: `Name: cupy-rocm-10-2`, `Version: 14.2.0+rocm10.2.amd0`, `Requires-Dist: numpy<2.6,>=2.0`, `Requires-Dist: rocm[device,libraries]<10.3,>=10.2` (open question unchanged). Each wheel has 2435 files and no ROCm library inside. `cupy/.data/_rocm_sdk.json` is `{"version": "10.2.0"}` and `_wheel.json` is `{"cuda": "rocm-10.2", "packaging": "pip"}`.
- The long description's install line is the one tested below (`pip install cupy_rocm_10_2-*.whl "rocm[devel,device-gfx942]==10.2.*" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/` then `rocm-sdk init`).
- Compared with the gfx942 validator's Ubuntu-built cp312 test wheel, the cp312 file list is identical. Among files other than `.so`, only `RECORD` differs. `core.so` DT_NEEDED: `librocfft.so.0` plus the C/C++ runtime in both. `cub.so` and `thrust.so`: `libamdhip64.so.7` plus the C/C++ runtime, with no RPATH/RUNPATH. The compiler `.comment` reads `GCC 14.2.1 (Red Hat 14.2.1-11)`.
- The files are about 6 MB larger than the porter's 54 MB test wheel because the host `.so` files carry DWARF (`.debug_info` and related sections in `core`, `cub` and `thrust`). The manylinux `/opt/python` interpreters build extensions with `-g`, the same cause the validator found with uv's CPython. Whether to strip before release is jeff's call. It does not affect behavior.

### Clean venvs with the documented install line, Python 3.10-3.14

The interpreters are uv-managed CPython 3.10.22, 3.11.17, 3.12.15, 3.13.16 and 3.14.8, installed with `uv python install --no-bin` into the job directory. Each one got a new venv (`uv venv --seed`, real pip) under `$FLEET_VENV/testenvs/cp3XX`. The install ran with `env -i HOME PATH=<venv>/bin:/usr/bin:/bin`, `python -I`, cwd `/tmp`, no `ROCM_HOME`/`LD_LIBRARY_PATH`, and the venv not activated:

```bash
<venv>/bin/python -I -m pip install <wheel> "rocm[devel,device-gfx942]==10.2.*" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
<venv>/bin/rocm-sdk init
```

- All five: pip rc 0 in 95-101 s, and `rocm-sdk init` rc 0 in 6 s. Each resolved `rocm`, `rocm-sdk-core`, `rocm-sdk-libraries`, `rocm-sdk-devel` and `rocm-sdk-device-gfx942` at 10.2.0, plus `rocm-sdk-device-gfx1010` (Finding 3, unchanged). numpy resolved to 2.2.6 on 3.10, 2.4.6 on 3.11 and 2.5.5 on 3.12-3.14.
- The smoke is the validators' script (`agent_space/smoke.py`, copied unchanged from the gfx942 validation job). It covers a float64 reduction of 1000003 elements, ElementwiseKernel, RawKernel, hipRAND normal and `choice(replace=False)`, rocSOLVER eigvalsh/solve, hipFFT, hipBLAS matmul, hipSPARSE csr@vec, rocThrust sort, nvtx and the profiler. It ran with `env -i ... HIP_VISIBLE_DEVICES=2 <venv>/bin/python -I` from `/tmp`. Result: **SMOKE OK on all five**. `show_config()` reports CuPy `14.2.0+rocm10.2.amd0` and the device as AMD Instinct MI300X.
- `/proc/self/maps` on every Python: each mapped hip/roc library comes from that venv's own `site-packages/_rocm_sdk_core` or `_rocm_sdk_libraries`, with **0 mappings from anywhere else**. From core: libamdhip64, libhiprtc, libamd_comgr, libhsa-runtime64, libroctracer64, libroctx64 and rocm_sysdeps. From libraries: hipblas, hipblaslt with its gfx942 kernels, hipfft, hiprand, hipsparse, rccl, rocblas, rocfft, rocrand, rocsolver and rocsparse.

### Upstream tests against the installed cp312 wheel

The test tree is a fresh `git clone --depth 1 -b v14.2.0 https://github.com/cupy/cupy.git` (`dc1552a32`). `tests/` and `pyproject.toml` were copied to a directory with no `cupy/` package, and `import cupy` there resolves to the venv's site-packages. The cp312 venv also got pytest 7.3.2, pytest-xdist 3.3.1, pytest-timeout 2.4.0, hypothesis 6.56.4, scipy 1.17.1 and mpmath, matching the validator's test pins. numpy stayed at 2.5.5 as installed, while the validator used 2.0.2. The two trees ran one at a time with nothing else on the GPU:

```bash
cd <test tree>
env -i HOME=$HOME PATH=<venv>/bin:/usr/bin:/bin HIP_VISIBLE_DEVICES=2 GPU_MAX_HW_QUEUES=1 CUPY_TEST_GPU_LIMIT=1 CUPY_TEST_FULL_COMBINATION=0 CUPY_CACHE_DIR=<fresh> \
  timeout --signal INT --kill-after 30 3600 <venv>/bin/python -m pytest -n 12 -rfEX --timeout 600 -p no:cacheprovider -q --junitxml=<out>.xml tests/<target>
```

Counts below are from junit, one record per test id with its worst outcome. They are compared with the junit of "Validation 2026-12-05 (linux-gfx942, validator)", from its serial reruns of the same targets:

| target | run | ids | passed | failed | skipped | xfail | wall |
|---|---|---|---|---|---|---|---|
| core_tests | this wheel | 3304 | 2812 | 5 | 475 | 12 | 389 s |
| core_tests | validator, release `5555733b0` | 3304 | 2815 | 2 | 475 | 12 | 471 s |
| core_tests | validator, base v14.2.0 | 3304 | 2815 | 2 | 475 | 12 | |
| sparse_tests | this wheel | 25445 | 20922 | 40 | 776 | 3707 | 123 s |
| sparse_tests | validator, release `5555733b0` | 25445 | 20922 | 40 | 776 | 3707 | 103 s |
| sparse_tests | validator, base v14.2.0 | 25445 | 20818 | 144 | 776 | 3707 | |

- sparse_tests: **identical** to the validator's release run, with the same id set and the same 40 failures. No id changes outcome.
- core_tests: same id set. The validator's 2 failures (`test_pow_python_scalar_fastpath[3]` and `[3.0]`, complex64 `-124.99995-2.98e-06j` versus `-125`) fail here too. Three more fail here, and all three come from NumPy 2.5.5, not from the wheel. The two `TestNdarrayTakeErrorTypeMismatch_param_{0,1}::test_output_type_mismatch` fail with `DID NOT RAISE <class 'TypeError'>` in the `xp=numpy` iteration. `TestFusionRounding::test_rounding[fix]` fails with `DeprecationWarning: numpy.fix is deprecated`, which CuPy's pytest config turns into an error. To check, the three ids were rerun in the same venv: **3 failed with numpy 2.5.5, 3 passed after `pip install numpy==2.0.2`**. numpy was then put back to 2.5.5. These are upstream v14.2.0 test incompatibilities with a NumPy that the wheel's own `numpy<2.6,>=2.0` allows. They are not a port or packaging difference.
- Verdict: the container-built cp312 wheel reproduces the validated results on core_tests and sparse_tests. The cp310-cp314 wheels install with the documented line and pass the smoke with every ROCm library coming from the venv.

### Only `pip install <wheel>` plus the ROCm index (devel question, jeff's open decision 6)

A new cp312 venv (`$FLEET_VENV/testenvs/cp312-bare`) got the same environment as above with no extra packages:

```bash
<venv>/bin/python -I -m pip install <cp312 wheel> --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
```

- pip rc 0 in 15 s, 3.7 GB on disk. It resolved `rocm` 10.2.0, `rocm-sdk-core`, `rocm-sdk-libraries` and **`rocm-sdk-device-gfx1010`**, plus numpy 2.5.5. That is no devel, and the wrong device package for this gfx942 (Finding 3).
- `import cupy` and `show_config()` work. The CUDA root and hipcc are taken from `_rocm_sdk_core`.
- The smoke fails on its first kernel: `cupy/complex/namespace.h:1:10: fatal error: 'thrust/detail/config/namespace.h' file not found ... when compiling for gfx942` (Finding 2: rocThrust headers exist only in devel). Elementwise ops and reductions therefore do not work at all.
- hipBLAS (precompiled, needs no hiprtc): `cp.asarray(rand(64,64)) @ m` aborts the process inside rocBLAS with `Cannot read .../_rocm_sdk_libraries/lib/rocblas/library/TensileLibrary.dat: Illegal seek for GPU arch : gfx942`, and the only Tensile file available is `TensileLibrary_lazy_gfx1010.dat`. It is a SIGABRT, and no core file was written under `ulimit -c 0`.
- `rocm-sdk init` refuses: `rocm_sdk_devel module for the ROCm SDK development package is not installed ... installing rocm[devel]`. `rocm-sdk path --root` refuses the same way.
- So with the wheel's current `Requires-Dist`, a bare `pip install` gives a CuPy that imports but can neither compile a kernel nor run a BLAS call on a non-gfx1010 GPU. Both failures go away with the documented line above. The options for the decision are unchanged from the porter's round 2 (put devel in the dependency, drop or replace `device`, or keep the documented two-package line).

For reproduction: the five test venvs plus `cp312-bare` remain under `$FLEET_VENV/testenvs`. The scripts are `agent_space/install.sh`, `smoke.sh`, `tests.sh` and `count.py` in this job's checkout, and the junit and logs are in `agent_space/junit/`.


## Release build in the manylinux_2_28 container (2026-12-05, primary)

The Linux release artifacts are built in jeff's manylinux_2_28 build container (ruling 2026-12-04, decision 3): container `jdaily-manylinux` on the mi300c fleet host, image `quay.io/pypa/manylinux_2_28_x86_64@sha256:d325f4e0a9735c2dd2f37e20ebd5e3c062ad21de0f33cdb8b932d094662f0c05` (AlmaLinux 8.10, glibc 2.28, gcc-toolset-14), created with `docker run -dt --name jdaily-manylinux --network host --ulimit core=0 -v /home/jdaily/manylinux:/work -e HOME=/work <image> bash`, no GPU devices. Root-only image additions, once: `dnf install java-17-openjdk-devel perl-core`, `dnf module enable nodejs:20 && dnf install nodejs`, `npm install -g yarn`. Builds run as the host user so the output is not root-owned: copy the script to `/work/<dir>/build.sh` and run `docker exec -d -u $(id -u):$(id -g) -e HOME=/work jdaily-manylinux bash -c "/work/<dir>/build.sh <sha> > /work/<dir>/build.log 2>&1"`. ROCm 10.2's amdclang selects `/opt/rh/gcc-toolset-14/root/usr/lib/gcc/x86_64-redhat-linux/14` by itself (`-v`: Selected GCC installation). `/work/check_artifacts.sh` (below the scripts in the hosting plan; it prints each ELF file's highest GLIBC_/GLIBCXX_ version, RUNPATH and NEEDED, plus `auditwheel show`) is the symbol check. The release build reruns this at the approved release commit; the run recorded here is the recipe's proof at the validated head.

Run 2026-12-05 at 5555733b0 (about 57 min, five wheels in parallel at 32 build jobs each; `crt-rocm-sdk.patch` is the patch in notes-release-tools.md, extracted to `/work/cupy/`): `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp31X-cp31X-manylinux_2_28_x86_64.whl` for 3.10-3.14, every extension at most GLIBC_2.17 / GLIBCXX_3.4.21 (auditwheel: manylinux_2_24 would do), no RUNPATH, ROCm libraries external, METADATA identical across the five. CPython 3.12+ venvs carry no setuptools, so the build venvs install it explicitly (in the script). The image's CPython builds compile extensions with `-g` (CPython's default OPT), so these wheels are about 6 MB larger than job-venv builds; left as is. GPU evidence of those exact files: "Container-built wheels 2026-12-05 (gfx942)" above.

```bash
#!/bin/bash
# cupy-14.2 Linux release wheels in the manylinux_2_28 container: cupy-release-tools
# v14.2.0 with the ROCm patch (crt-rocm-sdk.patch beside this script), native_build.py
# per Python 3.10-3.14, all 25 Linux targets. Run as the host user with HOME=/work.
set -euo pipefail
SHA=${1:?usage: cupy_build.sh <sha> [jobs per wheel]}
J=${2:-32}
IDX=https://stable.repo.amd.com/rocm/whl-next/
PYS="3.10 3.11 3.12 3.13 3.14"
W=/work/cupy
mkdir -p $W && cd $W
log() { echo "[$(date +%T)] $*"; }
unset PYTHONPATH

if [ ! -d src/.git ]; then
  git clone --quiet --recurse-submodules -b release/14.2.0.amd0 https://github.com/ROCm/cupy.git src
fi
git -C src fetch --quiet origin release/14.2.0.amd0
git -C src checkout --quiet --detach "$SHA"
git -C src submodule update --init --recursive --quiet
[ -z "$(git -C src status --porcelain)" ] || { log "source tree not clean"; exit 1; }
log "src at $(git -C src rev-parse HEAD)"

if [ ! -d crt/.git ]; then
  git clone --quiet -b v14.2.0 https://github.com/cupy/cupy-release-tools.git crt
  git -C crt apply $W/crt-rocm-sdk.patch
fi
log "crt at $(git -C crt rev-parse --short HEAD), patched files: $(git -C crt status --porcelain | wc -l)"

if [ ! -x sdk/bin/rocm-sdk ]; then
  /opt/python/cp312-cp312/bin/python -m venv sdk
  sdk/bin/pip install -q --extra-index-url $IDX "rocm[libraries,devel]==10.2.0"
  sdk/bin/rocm-sdk init
fi
export ROCM_SDK_ROOT=$(sdk/bin/rocm-sdk path --root)
export HCC_AMDGPU_TARGET=$(sdk/bin/python -c "import json,sys;print(json.load(open(sys.argv[1]))['dist_amdgpu_targets'].replace(';',','))" $ROCM_SDK_ROOT/share/therock/dist_info.json)
export CUPY_NUM_BUILD_JOBS=$J
log "ROCm $(cat $ROCM_SDK_ROOT/.info/version) at $ROCM_SDK_ROOT; targets $HCC_AMDGPU_TARGET"

for v in $PYS; do
  t=${v/./}
  if [ ! -x py$t/bin/python ]; then
    /opt/python/cp$t-cp$t/bin/python -m venv py$t
    py$t/bin/pip install -q -r crt/builder/requirements.cupy-build.txt setuptools build wheel tomli tomli_w
  fi
done

rm -rf out logs && mkdir -p out logs
cd crt
for v in $PYS; do
  t=${v/./}
  ( $W/py$t/bin/python native_build.py --cuda rocm-sdk --python $v --python-exe $W/py$t/bin/python \
      --source $W/src --output $W/out > $W/logs/wheel$t.log 2>&1 \
    && log "cp$t wheel built" || log "cp$t wheel FAILED (logs/wheel$t.log)" ) &
done
wait
cd $W
log "checks"
/work/check_artifacts.sh $W/out/*.whl
for f in out/*.whl; do unzip -p "$f" '*.dist-info/METADATA' | grep -E '^(Name|Version|Requires-Dist):' | sed "s|^|   $(basename $f | cut -c1-40) |"; done
log "done"
```

## CUDA no-regression compile at 5555733b (job-local nvcc 12.8, 2026-12-05)

Evidence job on linux-gfx942 (MI300X host, no NVIDIA GPU), not a pipeline role: no lock, stage or platform state touched. The mi355 nvcc host was unavailable, so the CUDA path was compiled with a job-local toolkit. Result: **no CUDA regression at the head.** Configure, compile and link succeed on both trees with the same module summary, the same compile and link lines, the same warnings, and identical device code.

### Toolchain and trees

- CUDA 12.8.1 runfile `cuda_12.8.1_570.124.06_linux.run` (sha256 `228f6bcaf5b7618d032939f431914fc92d0e5ed39ebe37098a24502f26a19797`), installed only into the job directory: `sh <runfile> --silent --toolkit --toolkitpath=<job>/cuda --no-man-page --override --no-drm --tmpdir=<job>/nv/tmp` (rc 0). `nvcc --version`: release 12.8, V12.8.93. Nothing installed system-wide.
- Host compiler GCC 13.3.0 (Ubuntu 24.04). Build venv: `/usr/bin/python3.11 -m venv` under the job venv, Python 3.11.17, pip 24.0, `numpy==2.0.2 Cython==3.2.4 setuptools==84.2.1` plus wheel 0.48.0 and build 1.6.1. No cuDNN, NCCL, cuTENSOR or cuSPARSELt (optional modules; both trees configure them as No).
- Head: `git clone --recurse-submodules -b release/14.2.0.amd0 https://github.com/ROCm/cupy.git head` at `5555733b0` (31 commits over the tag). Baseline: `git clone --recurse-submodules -b mirror-v14.2 https://github.com/ROCm/cupy.git base` at `dc1552a32` (the clone cannot use `-b v14.2.0`: the fork carries no tag). Submodule pins identical in both (cccl `4ee3a7b00` v3.1.2, dlpack `cd0d5e4ff`, jitify `1a0ca0e83`, xsf `fcbcbc5be`). `pyproject.toml` identical.

### Command (same for both trees, run concurrently)

```bash
cd <tree>
env -i HOME=$HOME LANG=C.UTF-8 PATH=<job>/cuda/bin:<venv>/bin:/usr/bin:/bin \
  CUDA_PATH=<job>/cuda LIBRARY_PATH=<job>/cuda/lib64/stubs LD_LIBRARY_PATH=<job>/cuda/lib64 \
  CUPY_NVCC_GENERATE_CODE=arch=compute_80,code=sm_80 CUPY_NUM_BUILD_JOBS=64 \
  <venv>/bin/python -m pip wheel --no-build-isolation --no-deps -v -w <out> .
```

The clean `env -i` keeps the image's `hipcc` launcher (on the default PATH) and any ROCM_HOME out of the build. A first attempt without `LIBRARY_PATH` configured `jitify` as No on both trees (`cannot find -lcuda`, there is no driver on this host) and then refused with "Your CUDA environment is invalid"; NVIDIA's devel images put the driver stubs on `LIBRARY_PATH`, which is what the second attempt does. The dlpack compute-capability probe warns "Cannot execute a stub file" on both (no GPU), as expected.

### Results

| tree | configure | compile | link | wall | wheel | nvcc invocations | host C++ compiles | warning lines |
|---|---|---|---|---|---|---|---|---|
| base `dc1552a32` | OK | OK | OK | 127 s | `cupy-14.2.0-cp311-cp311-linux_x86_64.whl` (38637617 B) | 5 | 62 | 285 |
| head `5555733b0` | OK | OK | OK | 127 s | `cupy-14.2.0-cp311-cp311-linux_x86_64.whl` (38640910 B) | 5 | 62 | 285 |

- Module summary (both): cuda, cusolver, nvtx, cub (300102), jitify, random, thrust (300102), dlpack Yes; nccl, cutensor, cusparselt No (headers absent).
- Build logs, normalized (source root, temp paths, `CUPY_CACHE_KEY`, sha1s) and sorted to absorb the parallel build order: **identical except the wheel's sha256 line.** That covers every nvcc and g++ compile line and every link line.
- Warnings: the sorted warning lines are identical; **no warning is new at the head.** They are upstream's (cuSPARSE deprecated types in `cusparse.cpp`, the NumPy deprecated-API `#warning`, `thrust::less` deprecated in `cupy_thrust.cu`, Cython `nogil` placement and maybe-uninitialized notes).
- Device code: `cuobjdump -sass` of `cupy/cuda/thrust` (1127012 lines) and `cupy/cuda/cub` (1458533 lines) identical between the trees after normalizing the source root. The remaining byte differences in the 62 `.so` files are the embedded cache key and nvcc module ids; `DT_NEEDED` is the same.
- Wheel contents: same 2434-file list; METADATA byte-identical (`Name: cupy`, `Version: 14.2.0`, `Requires-Dist: cuda-pathfinder==1.*,>=1.3.4` and `numpy<2.6,>=2.0`, the `ctk` extra unchanged); no `rocm[...]` requirement and no `cupy/.data/_rocm_sdk.json` (R4 and R3 apply only under `ctx.use_hip`). The non-binary files that differ are exactly the head's Python and header edits: `cupy/__init__.py`, `cupy/_environment.py`, `cupy/_version.py`, `cupy/cuda/compiler.py`, `cupy/_core/include/cupy/hip_workaround.cuh` (plus RECORD).
- Version: the built `cupy/_version.py` gives `__version__ == '14.2.0'` on both, with no local label; `_amd_revision = 0` sits outside it. The wheel name is upstream's source-build name, identical to the baseline. In the release-tools patch the `+rocm<X.Y>.amd<rev>` label and the `cupy-rocm-<X>-<Y>` name are set only in the `rocm-sdk` branch (`notes-release-tools.md`, `dist.py` hunk at lines 151-159 and `native_build.py`), so the `cupy-cuda12x` CUDA configs keep upstream's names and version.
- CUDA-path code reading, for the head's edits the compile cannot exercise: `hip_workaround.cuh` is appended to the NVRTC header list only when `_is_hip` (`cupy/_core/core.pyx:2460`), and its new block is under `__HIPCC_RTC__ && _MSC_VER`; the `cupy_lapack.h` `rocblas_stride` alias is in the `#else` of `#if !defined(CUPY_USE_HIP)`; the `_cnvrtc.pxi` change is inside the ROCm 7.x branch; `_setup_rocm_sdk()` returns when `_rocm_sdk.json` is absent (it is, in the CUDA wheel) and `_setup_win32_hip_dll_directory()` returns off Windows or for a non-HIP `_depends.json`; the `compiler.py` changes are guarded by `runtime.is_hip and _win32` or live in the HIP-only hipcc functions.

No port regression on the CUDA path, so no fix is proposed. Not covered: Windows CUDA (MSVC) and CUDA runtime behavior (no NVIDIA GPU here).

## Ruling 2026-12-07: the wheel's ROCm dependency (open question 3)

jeff ruled option (c): the wheel carries the rocThrust headers its runtime-compiled kernels need (with rocPRIM and hipCUB, which they include), copied from the ROCm used for the build at wheel-build time, so a user needs no `rocm[devel]` (about 7 GB). CuPy's CUDA wheels already carry NVIDIA's equivalent headers (CCCL). The wheel's dependency becomes `rocm[libraries]>=10.2,<10.3`; `device` is dropped too, because the `rocm` 10.2.0 sdist resolves it to gfx1010 on every fresh install (Finding 3), so the install line names the GPU's device package (`rocm[device-<gfx>]==10.2.*`). The headers' license files ship in the wheel. No ROCm version goes into tracked source. Until a porter round proves it, this is unvalidated; options (a) (depend on devel) and (b) (devel plus device) were the fallbacks offered.

## Porter 2026-12-07, round 4 (linux-gfx942, porter): the ruling on open question 3

Host: MI300X (gfx942), `HIP_VISIBLE_DEVICES=7` pinned by the dispatcher, Ubuntu 24.04 (glibc 2.39, GCC 13). ROCm: TheRock 10.2.0 Python packages (HIP 7.17.26434) in job venvs under `$FLEET_VENV/r5`. Build ROCm: `sdk` venv (`uv venv --seed -p /usr/bin/python3.12`) with `rocm[libraries,devel]==10.2.0` + `rocm-sdk-device-gfx942==10.2.0`, `rocm-sdk init`. Build venv `b312`: CPython 3.12.3, numpy 2.0.2, Cython 3.2.4, setuptools 84.2.1, build, wheel, tomli, tomli_w. Entered from `review-passed` with `set-state cupy-14.2 linux-gfx942 porting`.

Fork `release/14.2.0.amd0` pushed `5555733b0..0847f0d1b`, three new commits (no amend, no force):

| commit | change |
|---|---|
| `cd29672b5` | `[ROCm] Ship the rocThrust, rocPRIM and hipCUB headers in ROCm wheels`: a build against the ROCm Python packages (the same condition that writes `_rocm_sdk.json`) copies `<root>/include/{thrust,rocprim,hipcub}` of the ROCm it builds with into `cupy/.data/rocm/{rocthrust,rocprim,hipcub}/include/`, and each component's files from `<root>/share/doc/<component>` beside them (`rocthrust/LICENSE`, `rocprim/LICENSE.md`, `hipcub/LICENSE.txt`), like CCCL's `cupy/_core/include/cupy/_cccl/LICENSE`. The build fails if a component has no license file. At run time `assemble_cupy_compiler_options` (`core.pyx`) prepends `-I` for each `cupy/.data/rocm/*/include` on HIP, ahead of every other option, as it prepends the bundled CCCL on CUDA; `_get_cub_path()` reports `<ROCm>` when the bundled hipCUB exists. Builds against a system ROCm copy nothing (no record, no headers), as before. Nothing ROCm-versioned is tracked: the files land in the gitignored `cupy/.data/` at build time. |
| `29566e92a` | `[ROCm] Find the device library for hipcc in the ROCm Python packages`: found by this round's test (below). The CUB block reductions compile with `hipcc` (the `_cub_reduction.pyx` backend); core's `hipcc` looks for the device library in `<root>/amdgcn/bitcode`, which only devel has, while core keeps it in `<root>/lib/llvm/amdgcn/bitcode`, so every CUB reduction failed with `cannot find ROCm device library`. `_get_hipcc_command` now adds `--rocm-device-lib-path=<root>/lib/llvm/amdgcn/bitcode` when the root lacks `amdgcn/bitcode` and the LLVM tree has it (Linux and Windows). On Linux, for a `_rocm_sdk.json` build only, it also runs `get_hipcc_path()` (the root's `bin/hipcc`) instead of a bare `hipcc` from PATH, so the CUB path works without activating the venv; other Linux builds still run `hipcc` from PATH. |
| `0847f0d1b` | `[ROCm] Depend on the ROCm runtime libraries without the device extra`: `setup.py` writes `rocm[libraries]>={X.Y},<{X.Y+1}` (from the build's ROCm, as before); `docs/source/install.rst` installs the wheel file with `"rocm[device-gfx942]==<X>.<Y>.*"` (replace with the GPU's ISA) and drops devel, `rocm-sdk init` and the 9 GB paragraph (now "about 6 GB"). |

Docs line: jeff's instruction gave `pip install cupy-rocm-10-2 "rocm[device-<gfx>]==10.2.*"`. The committed guide keeps its wheel-file form and the `<X>.<Y>` placeholders, because the release ruling keeps ROCm versions out of tracked source and `cupy-rocm-10-2` is on no package index (the wheels are GitHub release assets, so a by-name install finds nothing). Only the package spec changed, to `rocm[device-<gfx>]` with no devel. The build-time long description (release tools, below) names the real version: `pip install cupy_rocm_10_2-*.whl "rocm[device-gfx942]==10.2.*" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/`. If jeff wants the literal by-name line in the guide, it is a one-line docs change.

Release tools (`notes-release-tools.md`): the patch is regenerated against `61a014b` and checked by round trip (the patch block extracted from the notes, applied with `git apply` to a fresh `v14.2.0` clone, `diff -r` identical to the build clone apart from caches). The only code change is `WHEEL_LONG_DESCRIPTION_ROCM_SDK` (the install line above; it says the wheel carries the three header sets). The build still installs `rocm[libraries,devel]` (the headers are copied from devel), so `Dockerfile.rocm-sdk`, `build-wrapper` and `native_build.py` are unchanged. `ruff@0.14.9 check dist_config.py`: clean.

Gates: `python3 utils/jargon.py --port cupy-14.2`: clean. `python3 utils/check.py commits`: ok. `utils/prose.py` on the three bodies: clean. Titles 68 characters each, `[ROCm]`, "Authored with Claude.", Test Plans, no trailer. Lint against the head: `ruff@0.14.9 check` and `autopep8@2.3.2 --diff` clean on `cupy/_environment.py cupy/cuda/compiler.py install/cupy_builder/cupy_setup_build.py setup.py`; `cython-lint@0.18.1 cupy/_core/core.pyx` output identical to `5555733b0`; `mypy==2.3.0 --platform linux` on `cupy/_environment.py setup.py`: no issues; on `install/`: the same single pre-existing `_command.py:249` error as at `5555733b0`. A first build attempt failed in Cython (`closures inside cpdef functions not yet supported` for a generator expression in the new `cpdef`); fixed before committing with a list comprehension.

### Test wheels (gfx942 only, not release assets)

Patched cupy-release-tools as above, one cp312 wheel per tree, `HCC_AMDGPU_TARGET=gfx942`, `CUPY_NUM_BUILD_JOBS=64`/`96`:

```bash
export ROCM_SDK_ROOT=$($FLEET_VENV/r5/sdk/bin/rocm-sdk path --root) HCC_AMDGPU_TARGET=gfx942 CUPY_NUM_BUILD_JOBS=96
utils/timeit.sh cupy-14.2 compile -- <b312>/bin/python native_build.py --cuda rocm-sdk --python 3.12 --python-exe <b312>/bin/python --source <tree> --output <dir>
```

| tree | wheel size | files | sha256 | build |
|---|---|---|---|---|
| before: fresh clone at `5555733b0` | 38141308 | 2435 | `ef328603f8819194846116f230e380879b6eebff84eebdce8c64b269838ada38` | 242 s |
| after: `0847f0d1b` | 40779682 | 3748 | `80ed09ee00f6cac2c12ae7408d9368b652cabe81adea287142d1cca1837fac6b` | 225 s |

- The headers add 2638374 bytes compressed (+6.9 % on this one-target wheel); they do not depend on the target count, so the 25-target cp312 release wheel (60196196 bytes at `5555733b0`, container-built) should grow by the same amount, about 62.8 MB. That is an estimate; the 25-target wheels come later from the manylinux_2_28 container. Installed, the three trees are 15.6 MB (1310 files: thrust 914, rocprim 222, hipcub 174) plus 3 license files.
- METADATA: `Name: cupy-rocm-10-2`, `Version: 14.2.0+rocm10.2.amd0`, `Requires-Dist: numpy<2.6,>=2.0`, **`Requires-Dist: rocm[libraries]<10.3,>=10.2`**. Long description: the install line above. `cupy/.data/`: `_rocm_sdk.json`, `_wheel.json`, `rocm/{hipcub,rocprim,rocthrust}/include/...` and the three license files. No ROCm library inside.

### Clean venvs on gfx942 (`ulimit -c 0`)

Each a new venv (`uv venv --seed -p /usr/bin/python3.12`, CPython 3.12.3, real pip) under `$FLEET_VENV/r5`, installed and run with `env -i HOME=$HOME PATH=/usr/bin:/bin HIP_VISIBLE_DEVICES=7`, `python -I`, cwd `/tmp`; no `PYTHONPATH`, `LD_LIBRARY_PATH` or `ROCM_HOME`, venv not activated:

```bash
<v>/bin/python -I -m pip install <after wheel> "rocm[libraries]==10.2.*" "rocm[device-gfx942]==10.2.*" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/         # t-nodevel
<v>/bin/python -I -m pip install <after wheel> "rocm[libraries,devel]==10.2.*" "rocm[device-gfx942]==10.2.*" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/   # t-devel
```

- **t-nodevel**: install 25 s; `rocm`, `rocm-sdk-core`, `rocm-sdk-libraries`, `rocm-sdk-device-gfx942` at 10.2.0, numpy 2.5.5; no gfx1010 package (Finding 3 gone with the `device` extra). **`rocm-sdk-devel` is not installed**: `pip show rocm-sdk-devel` -> `WARNING: Package(s) not found: rocm-sdk-devel`, no `*devel*` in site-packages, `rocm-sdk path --root` -> `ERROR: rocm_sdk_devel module ... is not installed`. ROCm packages 6.0 GB on disk (site-packages 6.2 GB). `show_config()`: CuPy 14.2.0+rocm10.2.amd0, root and hipcc in `_rocm_sdk_core`, runtime 71726434, CUB build version 400700, NCCL 23203, AMD Instinct MI300X.
- **t-devel**: install 33 s; the same plus `rocm-sdk-devel` (ROCm packages 9.1 GB); root and hipcc in `_rocm_sdk_devel`. The bundled `-I` options come first in `assemble_cupy_compiler_options`, ahead of `-I<_rocm_sdk_devel>/include`.
- Smoke (validators' coverage; their script was not kept, recreated as `smoke.py` below): **SMOKE OK in both**. `/proc/self/maps`: every hip/roc library from the venv's own `_rocm_sdk_core/lib` or `_rocm_sdk_libraries/lib`, nothing outside the venv (asserted by the script).
- `CUPY_ACCELERATORS=cub` (`cub_check.py` below: accelerators `[1]`, CUB path `<ROCm>`, float64/float32/int64 sums of 1000003 elements, axis sum/max of 513x1031, min) and a `cupyx.jit.cub` `BlockReduce[float32, 256]` kernel over 32x256: **both pass in both venvs**, in t-nodevel with and without the venv's `bin` on PATH. Before `29566e92a` (wheel from the uncommitted first version), t-nodevel failed the CUB reductions with `cannot find ROCm device library` (venv `bin` on PATH) and `No such file or directory: 'hipcc'` (not on PATH); `hipcc --genco ... --rocm-device-lib-path=<core>/lib/llvm/amdgcn/bitcode` compiled a hipCUB kernel by hand, which is what the commit does.
- cupy-release-tools `release-tests` (pytest 7.3.2 etc. added to both venvs afterwards; t-nodevel still had no devel), from the patched clone: **common 8 passed, sparse 1 passed, nccl 1 passed** in both.

### Test trees: no devel versus devel (`ulimit -c 0`, one tree at a time)

Test tree: `git clone --depth 1 -b v14.2.0 https://github.com/cupy/cupy.git` (`dc1552a`), `tests/` and `pyproject.toml` copied to a directory with no `cupy/` package. Test packages in each venv: pytest 7.3.2, pytest-xdist 3.3.1, pytest-timeout 2.4.0, hypothesis 6.56.4, scipy 1.17.1, mpmath; numpy 2.5.5 as installed. All twelve runs serial, nothing else on the GPU (the CUDA compile below ran on the CPU at the same time):

```bash
cd <test tree> && env -i HOME=$HOME PATH=/usr/bin:/bin HIP_VISIBLE_DEVICES=7 GPU_MAX_HW_QUEUES=1 CUPY_TEST_GPU_LIMIT=1 CUPY_TEST_FULL_COMBINATION=0 CUPY_CACHE_DIR=<fresh> \
  timeout --signal INT --kill-after 60 5400 <v>/bin/python -m pytest -n 12 -rfEX --timeout 600 -p no:cacheprovider -q --junitxml=<out>.xml tests/<tree>
```

Junit, one record per test id with its worst outcome:

| tree | venv | ids | passed | failed | skipped | xfail | wall |
|---|---|---|---|---|---|---|---|
| cupy_tests/core_tests | no devel | 3304 | 2809 | 8 | 475 | 12 | 502 s |
| | devel | 3304 | 2812 | 5 | 475 | 12 | 523 s |
| cupy_tests/random_tests | no devel | 2072 | 2042 | 1 | 27 | 2 | 161 s |
| | devel | 2072 | 2042 | 1 | 27 | 2 | 149 s |
| cupy_tests/sorting_tests | no devel | 529 | 510 | 2 | 16 | 1 | 161 s |
| | devel | 529 | 510 | 2 | 16 | 1 | 153 s |
| cupy_tests/linalg_tests | no devel | 1549 | 1507 | 10 | 32 | 0 | 93 s |
| | devel | 1549 | 1507 | 10 | 32 | 0 | 96 s |
| cupy_tests/fft_tests | no devel | 2914 | 1559 | 0 | 1355 | 0 | 313 s |
| | devel | 2914 | 1559 | 0 | 1355 | 0 | 295 s |
| cupyx_tests/scipy_tests/sparse_tests | no devel | 25445 | 20922 | 40 | 776 | 3707 | 135 s |
| | devel | 25445 | 20922 | 40 | 776 | 3707 | 122 s |

- Per id, the two venvs differ in exactly 3 ids: `core_tests/test_raw.py::TestRaw::test_load_hsaco[NVRTC (no-jitify)]`, `[NVRTC (in-memory cache, no-jitify)]` and `[NVCC (no-jitify)]`, failed without devel and passed with it. The test makes its fixture by running `cupy._environment.get_hipcc_path()` itself (`hipcc -v --genco <file>.cu`, `test_raw.py:608-641`), outside CuPy's compile path, and core's hipcc has no device library (`cannot find ROCm device library`); the code under test (`RawModule(path=...)`) is never reached. Rerun in t-nodevel with `HIPCC_COMPILE_FLAGS_APPEND=--rocm-device-lib-path=<core>/lib/llvm/amdgcn/bitcode` (hipcc's own variable, which the fixture's command honors): **3 passed**. A test-environment difference, not a port defect: a user who runs `hipcc` by hand without devel needs that flag.
- **Devel does not regress**: core_tests 2812 / 5 and sparse_tests 20922 / 40 equal the 2026-12-05 runs of the `5555733b0` cp312 wheel ("Container-built wheels 2026-12-05 (gfx942)"; same ids). The 5 core failures are the 2 `test_pow_python_scalar_fastpath` (known on both trees) and 3 from numpy 2.5.5 (`TestNdarrayTakeErrorTypeMismatch` x2, `TestFusionRounding::test_rounding[fix]`), as recorded then. random: `TestRandomState::test_methods` (hipRAND now implements MT19937, so the expected `KeyError` is not raised; in both trees' identical set). sorting: `TestSearch::test_argmax/argmin_int32_overflow` (in the 2026-12-05 gfx942 validator's identical set). linalg: 4 `TestSVD::test_svd_rank{3,4}_loop` (the "linalg 4" of the identical set) and 6 `TestCrossProductDeprecated::test_cross` ("Only numpy raises error": numpy 2.5.5 raises where CuPy computes; the validators ran linalg with numpy 2.0.2), the same in both venvs.
- Extra, `CUPY_ACCELERATORS=cub` over `core_tests/test_cub_reduction.py` and `cupyx_tests/jit_tests` (`-n 8`): 164 passed, 1 failed, 19 skipped, 19 xfailed in **both** venvs; the failure is `jit_tests/test_raw.py::TestRaw::test_device_cache`, which uses `Device(1)` (one GPU visible).

### CUDA no-regression compile at `0847f0d1b` (job-local nvcc 12.8)

The toolkit the 2026-12-05 CUDA gate installed (`<nvcc job>/cuda`, nvcc V12.8.93), used read-only; baseline a copy of the `5555733b0` clone, head a copy of the fork clone at `0847f0d1b`; build venv `b312` (CPython 3.12.3, numpy 2.0.2, Cython 3.2.4, setuptools 84.2.1); both concurrently:

```bash
cd <tree> && env -i HOME=$HOME LANG=C.UTF-8 PATH=<cuda>/bin:<b312>/bin:/usr/bin:/bin CUDA_PATH=<cuda> LIBRARY_PATH=<cuda>/lib64/stubs LD_LIBRARY_PATH=<cuda>/lib64 \
  CUPY_NVCC_GENERATE_CODE=arch=compute_80,code=sm_80 CUPY_NUM_BUILD_JOBS=32 <b312>/bin/python -m pip wheel --no-build-isolation --no-deps -v -w <out> .
```

Both EXIT 0: `cupy-14.2.0-cp312-cp312-linux_x86_64.whl`, 39905826 (base) and 39913983 (head) bytes. METADATA byte-identical (`Name: cupy`, `Version: 14.2.0`, `cuda-pathfinder` and numpy requirements, no `rocm`); file lists identical, no `cupy/.data/` files; non-binary files that differ: `cupy/_environment.py`, `cupy/cuda/compiler.py` (and RECORD). 285 warning lines in each; the normalized, sorted logs (nvcc, g++ and warning lines) differ only in `core.pyx`/`core.cpp` line numbers shifted by the new lines. The CUDA path never calls the new code: the `core.pyx` branch is `else` of `if not _is_hip`, the copy runs only for `_rocm_sdk.json` builds under `ctx.use_hip`, and the `compiler.py` and `_get_cub_path` changes sit in HIP-only functions or branches.

### Not done here

- The 25-target wheels (cp310-cp314) in the manylinux_2_28 container, and their sizes; then install tests on the Linux gates.
- wave32 (gfx1100/gfx1201) and Windows. On Windows, `29566e92a` adds the same `--rocm-device-lib-path` when the root lacks `amdgcn/bitcode`; whether the Windows core package keeps the bitcode under `lib/llvm/amdgcn/bitcode` is unchecked. The "Building CuPy for ROCm on Windows" docs still say devel must stay installed; left as is (untested without devel on Windows).

### Scripts (scratch copies are in the job's `agent_space/`, wiped with the job)

`smoke.py` (recreated from the validators' recorded coverage):

```python
import os, sys
import numpy as np
import cupy as cp
import cupyx.scipy.sparse as sp
from cupy.cuda import nvtx
from cupyx.profiler import profile
x = cp.arange(1000003, dtype=cp.float64)
assert float(x.sum()) == float(np.arange(1000003, dtype=np.float64).sum())
k = cp.ElementwiseKernel('T a, T b', 'T c', 'c = a * b + 1', 'smoke_ew')
a = cp.arange(10, dtype=cp.float32); assert cp.allclose(k(a, a), a * a + 1)
rk = cp.RawKernel(r'''extern "C" __global__ void smoke_raw(const float* x, float* y, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x; if (i < n) y[i] = 2 * x[i]; }''', 'smoke_raw')
y = cp.empty_like(a); rk((1,), (32,), (a, y, cp.int32(10))); assert cp.allclose(y, 2 * a)
cp.random.seed(0); assert abs(float(cp.random.standard_normal(100000).mean())) < 0.05
assert len(cp.unique(cp.random.choice(10000, 500, replace=False))) == 500
m = cp.random.rand(64, 64); s = m @ m.T + 64 * cp.eye(64)
assert cp.allclose(cp.linalg.eigvalsh(s), np.linalg.eigvalsh(cp.asnumpy(s)))
b = cp.random.rand(64); assert cp.allclose(s @ cp.linalg.solve(s, b), b)
f = cp.random.rand(1024); assert cp.allclose(cp.fft.fft(f), np.fft.fft(cp.asnumpy(f)))
assert cp.allclose(m @ m, cp.asnumpy(m) @ cp.asnumpy(m))
csr = sp.random(200, 200, density=0.05, format='csr', dtype=cp.float64); v = cp.random.rand(200)
assert cp.allclose(csr @ v, csr.toarray() @ v)
assert bool((cp.diff(cp.sort(cp.random.rand(100000))) >= 0).all())
nvtx.RangePush('smoke'); nvtx.RangePop()
with profile():
    cp.ones(10).sum()
libs = {l.split()[-1] for l in open('/proc/self/maps') if '.so' in l and os.path.basename(l.split()[-1]).startswith(('libamdhip64', 'libhiprtc', 'libhip', 'libroc', 'librccl', 'libamd_comgr'))}
assert not [p for p in libs if sys.prefix not in p], libs
print('SMOKE OK')
```

`cub_check.py` (run with `CUPY_ACCELERATORS=cub`): asserts `ACCELERATOR_CUB in get_reduction_accelerators()`, sums of `cp.random.rand(1000003) * 100` as float64/float32/int64 against NumPy (`rtol=1e-5`), `m.sum(axis=1)`, `m.max(axis=1)`, `m.min()` of a 513x1031 array, then a `@jit.rawkernel()` with `BlockReduce = jit.cub.BlockReduce[cp.float32, 256]`, `temp_storage = jit.shared_memory(dtype=BlockReduce.TempStorage, size=1)`, `y[i] = BlockReduce(temp_storage[0]).Sum(x[i, j])` launched `[32, 256]` on a 32x256 float32 array and checked against NumPy's row sums.

## Lesson for cuda-to-rocm: runtime compilation with the ROCm Python packages but no development package

For `libraries.md` (runtime compilation, depending on the ROCm Python packages). Without `rocm[devel]`, the core package carries hiprtc, `hipcc`, the HIP headers and the device library bitcode, but not rocThrust, rocPRIM or hipCUB, so any runtime-compiled kernel that includes them fails with a missing header. A wheel can carry those three header trees, copied at build time from the ROCm it is built with (`include/{thrust,rocprim,hipcub}`, about 15.6 MB, 2.6 MB compressed, with their licenses from `share/doc/<component>`), and put them first on the compiler's include path; the device-independent headers then always match the build's ROCm. Separately, core's `hipcc` looks for the device library under `<root>/amdgcn/bitcode`, which only devel provides, while core keeps it under `<root>/lib/llvm/amdgcn/bitcode`: pass `--rocm-device-lib-path=<root>/lib/llvm/amdgcn/bitcode` (hiprtc does not need it). Running hipcc by its path in the ROCm root, not from PATH, avoids needing the Python environment activated.

## Review 2026-12-07 (linux-gfx942, reviewer)

Port Review: cupy-14.2 (`release/14.2.0.amd0`, delta `5555733b0..0847f0d1b`, plus the revised release-tools patch in `notes-release-tools.md`): the wheel carries rocThrust, rocPRIM and hipCUB headers, core's hipcc gets the device library path, and the dependency becomes `rocm[libraries]` (the 2026-12-07 ruling). `jargon.py --port cupy-14.2`: clean. `check.py commits`: ok. `prose.py` on the three bodies: clean. Titles `[ROCm]`, "Authored with Claude.", Test Plans (the paths they name exist), no trailer. No `10.2`, `rocm10`, `10-2` or `10_2` in the added lines. Fresh fork clone clean at `0847f0d1b`.

What was checked independently:
- Leak and commit safety: `cupy/.data/` is in `.gitignore:27`. `prepare_wheel_libs` (`install/cupy_builder/cupy_setup_build.py:512-516`) wipes `cupy/.data` on every `setup.py` run before anything is copied, so a later system-ROCm or CUDA build in the same tree drops the headers. The copy runs only when `build.get_rocm_sdk_version()` is not None under `ctx.use_hip`. The run-time `-I` list comes from a glob of the installed package's own `.data/rocm/*/include`, empty in CUDA and system-ROCm wheels, and is only used in the `_is_hip` branch of `assemble_cupy_compiler_options` (`core.pyx:2597-2599`) and the HIP branch of `_get_cub_path`.
- Precedence: both compile paths go through `assemble_cupy_compiler_options`, which prepends the bundled dirs ahead of the caller's options (`_cub_reduction.pyx:60` adds `-I<root>/include` before that call) and before the appended `-I<root>/include` and `_get_hipcc_include_dirs()` (`compiler.py:1062-1066`). In the porter's t-nodevel and t-devel venvs the first three options are the bundled `hipcub`, `rocprim`, `rocthrust` dirs. With devel installed, `hipcc -M` of `#include <hipcub/hipcub.hpp>` + `<thrust/complex.h>` using that option order resolves all 593 header dependencies into `cupy/.data/rocm`, none into `_rocm_sdk_devel/include`.
- License files: `share/doc/{rocthrust,rocprim,hipcub}` in the 10.2.0 devel package hold exactly `LICENSE` (Apache-2.0), `LICENSE.md`, `LICENSE.txt`; the installed wheel has each beside its `include`.
- hipcc: Linux system-ROCm builds (no `_rocm_sdk.json`) still get `['hipcc']`. The option is added only when `<root>/amdgcn/bitcode` is missing and `<root>/lib/llvm/amdgcn/bitcode` exists; the devel root has `amdgcn/bitcode`, so t-devel gets no flag, and t-nodevel gets core's `bin/hipcc` plus the flag. On Windows the helper returns `[]` for any root that has `amdgcn/bitcode`, so it can only add the correct path; untested there (as the porter recorded).
- The docs' exact command, `pip install <after wheel> "rocm[device-gfx942]==10.2.*" --extra-index-url ...` in a fresh venv (wheel sha256 `80ed09ee...ac6b`, the porter's), resolves to `rocm`, `rocm-sdk-core`, `rocm-sdk-libraries`, `rocm-sdk-device-gfx942` 10.2.0, no devel, no gfx1010. There, with `env -i PATH=/usr/bin:/bin`, `CUPY_ACCELERATORS=cub`: CUB accelerator active, axis sum/max of 513x1031 and a `cupyx.jit.cub` `BlockReduce[float32, 256]` kernel all correct on gfx942.
- `test_load_hsaco` (3 ids): a test-fixture dependency, not a user-facing CuPy gap. `_generate_file` (`tests/cupy_tests/core_tests/test_raw.py:607-641`) runs `get_hipcc_path()` itself to make the `.hsaco`; CuPy's own hipcc calls go through `_get_hipcc_command`, and no CuPy API or doc page tells users to run `hipcc --genco`. The cause is a TheRock packaging defect, reproduced here: core's `bin/hipcc --genco --offload-arch=gfx942 k.hip` fails with `cannot find ROCm device library` and succeeds with `--rocm-device-lib-path=<core>/lib/llvm/amdgcn/bitcode`. Registered as `therock-core-hipcc-no-device-lib` (rocm-bug-report) in `deferred.json`; the validators should expect these 3 ids to fail without devel.
- CUDA: the `setup.py` change is inside `if ctx.use_hip`; the porter's nvcc 12.8 build at `0847f0d1b` shows byte-identical METADATA and file lists against `5555733b0`.
- Release tools: the patch block in `notes-release-tools.md` applies with `git apply` to a fresh cupy-release-tools `v14.2.0` (`61a014b`); `WHEEL_LONG_DESCRIPTION_ROCM_SDK` names `rocm[device-gfx942]=={version}.*` without devel, and `Dockerfile.rocm-sdk` still installs `rocm[libraries,devel]` for the build-time copy.
- Lesson "runtime compilation with the ROCm Python packages but no development package": consistent with the above (`_rocm_sdk_core/include` has no thrust, rocprim or hipcub; the bitcode path is as stated).

No findings. **Approve.**

## rocm[device] reproduce check (gfx942, 2026-12-07)

Evidence for the draft TheRock issue (Finding 3); no state changed, no lock taken. Host gfx942 (MI300X), `HIP_VISIBLE_DEVICES=3`, every case under `ulimit -c 0` in its own new venv made with `<job venv>/bin/python -m venv <job venv>/<name>` (Python 3.11.17, pip 24.0, setuptools 79.0.1, nothing else), run with `env -i HOME=$HOME PATH=<venv>/bin:/usr/bin:/bin HIP_VISIBLE_DEVICES=3` from `/tmp`: `which offload-arch hipcc` finds nothing, `LD_LIBRARY_PATH` and `PYTHONPATH` unset. The host's fleet guard refuses a bare `python -m pip install` in a command line, so each command was spelled `<venv>/bin/python -m pip ...`; with that venv first on `PATH` it is the interpreter `python` resolves to, so it is the issue's command as written. sdist: `https://stable.repo.amd.com/rocm/core/whl-next/rocm/rocm-10.2.0.tar.gz`, sha256 `1ed367cf6fcaeb183ac2cb930605320c6486888881b7d523c998f521f328f027`.

**(1) `--index-url`** (venv r1):

```bash
python -m pip install "rocm[device]==10.2.0" --index-url https://stable.repo.amd.com/rocm/whl-next/
python -m pip list | grep -i device
```

Installs, rc 0. The isolated build gets its `setuptools>=70.2.0` from the AMD index itself (`setuptools-81.0.0-py3-none-any.whl` is the only setuptools there; confirmed with `pip wheel -v --index-url`: `Using cached https://stable.repo.amd.com/rocm/core/whl-next/setuptools/setuptools-81.0.0-py3-none-any.whl`), so no setuptools failure. Output:

```
Collecting rocm-sdk-device-gfx1010==10.2.0 (from rocm[device]==10.2.0)
Successfully installed rocm-10.2.0 rocm-sdk-core-10.2.0 rocm-sdk-device-gfx1010-10.2.0 rocm-sdk-libraries-10.2.0
rocm-sdk-device-gfx1010 10.2.0
```

**(2) `--extra-index-url`** (venv r2, `Looking in indexes: https://pypi.org/simple, https://stable.repo.amd.com/rocm/whl-next/`): identical result, rc 0, `rocm-sdk-device-gfx1010 10.2.0`; the build's setuptools came from PyPI (84.2.1).

**(3) why discovery fails** (venv r3):

```bash
ROCM_SDK_VERBOSE=1 python -m pip wheel -v --no-deps --no-binary rocm rocm==10.2.0 --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
```

rc 0. In a fresh venv (the issue's case) there is no launcher at all; each of the three hooks prints:

```
  [rocm_sdk] offload-arch not found
  Loaded rocm dist_info: version=10.2.0, suffix_nonce='', default_target_family='gfx1010', available_target_families=['gfx1010', ..., 'gfx942', 'gfx950'], ...
  install_requires=['rocm-sdk-core==10.2.0']
  extras_require={'libraries': ['rocm-sdk-libraries==10.2.0'], 'device': ['rocm-sdk-device-gfx1010==10.2.0'], ...
```

The same command (plus `--no-cache-dir`) in venv r2, which already has `rocm-sdk-core` and its `offload-arch` launcher, finds the launcher but it cannot import its package under build isolation; this is the message Finding 3 quoted:

```
  [rocm_sdk] offload-arch failed with return code 1
  [rocm_sdk] output: Traceback (most recent call last):
  ModuleNotFoundError: No module named 'rocm_sdk_core'
  extras_require={... 'device': ['rocm-sdk-device-gfx1010==10.2.0'], ...
```

Source (sdist): `_dist_info.py:189-242` `discover_current_target_family()` prepends `sysconfig.get_path("scripts")` to PATH, runs `offload-arch`, and returns None on `FileNotFoundError` or `CalledProcessError`; `determine_target_family()` (:250-271) then takes `DEFAULT_TARGET_FAMILY`, which :385 sets to `"DEFAULT"` and :469 reassigns to `'gfx1010'`. New detail: `setup.py:50` calls `determine_target_family()` unguarded (`TARGET_FAMILY = dist_info.determine_target_family()`), and the result is cached, so the `try: determine_target_family() except Exception: EXTRAS_REQUIRE.pop("device")` at `setup.py:73-78` can never take its except branch: a failure would already have raised at :50, and a success (including the gfx1010 fallback) is returned from the cache.

**Outside the isolated build discovery works**: `offload-arch` from venv r2 (`rocm-sdk-core` installed normally, launcher `#!<venv>/bin/python`) prints `gfx942` eight times (one per agent; `HIP_VISIBLE_DEVICES` does not limit it), rc 0.

**(4) `ROCM_SDK_TARGET_FAMILY`** with the command of (2). `AVAILABLE_TARGET_FAMILIES` in the 10.2.0 sdist (`_dist_info.py:470-494`): `gfx1010 gfx1011 gfx1012 gfx1030 gfx1031 gfx1032 gfx1033 gfx1034 gfx1035 gfx1036 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1200 gfx1201 gfx1250 gfx908 gfx90a gfx942 gfx950`; no family names such as `gfx94X-dcgpu`.

- `ROCM_SDK_TARGET_FAMILY=gfx942 python -m pip install --no-cache-dir "rocm[device]==10.2.0" --extra-index-url ...` (venv r4a): rc 0, `Collecting rocm-sdk-device-gfx942==10.2.0`, `pip list` -> `rocm-sdk-device-gfx942 10.2.0` (2051 MB wheel). The name that works is the bare ISA, `gfx942`.
- `ROCM_SDK_TARGET_FAMILY=gfx94X-dcgpu` (venv r4c): the build fails, rc 1, at `setup.py:50`: `ValueError: Requested ROCM_SDK_TARGET_FAMILY=gfx94X-dcgpu is not available in the distribution (available: gfx1010, ..., gfx942, gfx950)`.
- **Cache trap**: the same `gfx942` command **without** `--no-cache-dir` (venv r4b), after cases (1)-(3) had run, prints `Using cached rocm-10.2.0-py3-none-any.whl` and installs `rocm-sdk-device-gfx1010 10.2.0`. pip 24.0 caches the wheel it built from the sdist (`Stored in directory: ~/.cache/pip/wheels/6a/42/45/...`) and reuses it regardless of the environment, so the env-var workaround only takes effect on a cold cache or with `--no-cache-dir`; a user who first hit the bug and retries with the variable still gets gfx1010. `rocm[device-gfx942]` does not depend on the build and is immune.

**(5) newest sdist**: the index's `rocm/` page lists only `rocm-10.0.0.tar.gz`, `rocm-10.1.0.tar.gz` and `rocm-10.2.0.tar.gz`, so 10.2.0 is the newest and (2) is already that check.

Corrections for the draft TheRock issue (not applied to the draft above; jeff's call): (a) for the reproduce command as written (fresh venv) the verbose cause is `offload-arch not found`, and `ModuleNotFoundError: No module named 'rocm_sdk_core'` only when `rocm-sdk-core` is already in the environment; the draft should name both. (b) Add that `setup.py:50` evaluates `determine_target_family()` unguarded before the drop logic, so that guard is dead code. (c) Workarounds: `rocm[device-gfx942]`, or `ROCM_SDK_TARGET_FAMILY=gfx942` together with `--no-cache-dir` (or a cold pip cache). (d) The reproduce command works as written with both `--index-url` and `--extra-index-url`; its output line to quote is `rocm-sdk-device-gfx1010 10.2.0`.

Filed 2026-12-07: https://github.com/ROCm/TheRock/issues/10557 (rocm[device] installs gfx1010 when the GPU is not detected; Finding 3, reproduce check above). When TheRock fixes it, the wheel could depend on rocm[device] again in a later source release.
## Validation 2026-12-08 (linux-gfx1100, validator): `0847f0d1b`

Host: Radeon Pro W7800 48GB (gfx1100, wave32), `HIP_VISIBLE_DEVICES=1` pinned by the dispatcher, Ubuntu 24.04. ROCm: TheRock 10.2.0 Python packages installed into the job venv with `$FLEET_VENV/bin/pip install "rocm[libraries,devel]==10.2.0" "rocm-sdk-device-gfx1100==10.2.0" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/`, then `rocm-sdk init` (HIP runtime 71726434); Python 3.11.17, numpy 2.0.2, Cython 3.2.4, setuptools 84.2.1, scipy 1.17.1, pytest 7.3.2, pytest-xdist 3.3.1, pytest-timeout 2.4.0, hypothesis 6.56.4. Fork: fresh `git clone --recurse-submodules -b release/14.2.0.amd0 https://github.com/ROCm/cupy.git projects/cupy-14.2/src` at **`0847f0d1b`** (submodule pins as at the tag). Delta from the validated `5555733b0`: `classify` says `mixed`, not arch-independent (core.pyx, _environment.py, compiler.py, cupy_setup_build.py, setup.py), so this is a full run, with no carry-forward.

### Development build

The same command as the 2026-12-05 gfx1100 validation (`ROCM_HOME=<job venv>/_rocm_sdk_devel`, `CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx1100 CUPY_NUM_BUILD_JOBS=32`, `python setup.py build_ext --inplace -v`, under `utils/timeit.sh cupy-14.2 compile`): EXIT 0, 192 s. The tree now has `cupy/.data/_rocm_sdk.json` `{"version": "10.2.0"}` and `cupy/.data/rocm/{hipcub,rocprim,rocthrust}`, so the suite below ran with the bundled headers first on the include path (devel installed).

### Full test suite at `0847f0d1b` versus the 2026-12-05 run at `5555733b0`, gfx1100

The same 53 targets, one at a time, one tree only (the `5555733b0` and `v14.2.0` junit files from the 2026-12-05 job were still on this host, so the comparison is per test id):
## Validation 2026-12-08 (linux-gfx942, validator)

Host: MI300X partition (gfx942, wave64, 24 GB VRAM), `HIP_VISIBLE_DEVICES=7` pinned by the dispatcher, Ubuntu 24.04 (glibc 2.39). ROCm: TheRock 10.2.0 Python packages installed into the job venv with `$FLEET_VENV/bin/pip install "rocm[libraries,devel]==10.2.0" "rocm-sdk-device-gfx942==10.2.0" numpy==2.0.2 Cython==3.2.4 scipy==1.17.1 pytest-timeout==2.4.0 setuptools==84.2.1 --extra-index-url https://stable.repo.amd.com/rocm/whl-next/`, then `rocm-sdk init` (HIP 7.17.26434); Python 3.11.17, pytest 7.3.2, pytest-xdist 3.3.1, hypothesis 6.56.4. Fork: fresh `git clone --recurse-submodules -b release/14.2.0.amd0 https://github.com/ROCm/cupy.git` into `projects/cupy-14.2/src`, at **`0847f0d1b`** (submodule pins identical to the tag). `classify 5555733b0 0847f0d1b`: `mixed`, so a full run.

### Development build

```bash
export ROCM_HOME=$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel PATH=$FLEET_VENV/bin:$ROCM_HOME/bin:$PATH
export CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx942 CUPY_NUM_BUILD_JOBS=64
utils/timeit.sh cupy-14.2 compile -- bash -c "cd <tree> && python setup.py build_ext --inplace -v"
```

EXIT 0. `cupy/.data/` gets `_rocm_sdk.json` (`{"version": "10.2.0"}`) and `rocm/{hipcub,rocprim,rocthrust}` (the bundled headers of `cd29672b5`).

### Full test suite at 0847f0d1b versus the 5555733b0 validation (gfx942)

The same 53 targets, each its own pytest process, one at a time with nothing else on the GPU (the 25-target wheel below built on the CPU at the same time):

```bash
ulimit -c 0
export CUPY_TEST_GPU_LIMIT=1 CUPY_TEST_FULL_COMBINATION=0 GPU_MAX_HW_QUEUES=1 CUPY_CACHE_DIR=<fresh> PYTHONPATH=<tree>
cd <tree> && timeout --signal INT --kill-after 60 14400 python -m pytest -n 6 -rfEX --timeout 600 -p no:cacheprovider -q --junitxml=<out>.xml <target>
```

| tree | ids | passed | failed | error | skipped | xfail | wall (sum) |
|---|---|---|---|---|---|---|---|
| base v14.2.0 (2026-12-05) | 108618 | 95911 | 365 | 1 | 7601 | 4740 | 5999 s |
| release 5555733b0 (2026-12-05) | 108618 | 96070 | 206 | 1 | 7601 | 4740 | 5949 s |
| release 0847f0d1b | 108618 | 96071 | 206 | 1 | 7600 | 4740 | 5546 s |

- Same test-id set. **The failure set is identical to `5555733b0`'s: 0 new failures, 207 identical (206 failed plus the `TestCubHistogram` collection error), same per-target rc for all 53 targets.** Against v14.2.0: 0 new, the same 159 fixed. The only outcome changes are 3 memory-dependent self-skips in `sparse_tests/test_sparse_int64_indices.py` (`TestInt64FormatConversion::test_csr_tocsc_int64` passed then and skipped now, "requires ~17 GB ... skipped if OOM"; `TestInt64Toarray::test_toarray_int64_no_overflow_error` and `test_toarray_order_f_no_overflow_error` skipped then and pass now).
- No stall with one tree, `-n 6` and `GPU_MAX_HW_QUEUES=1`.

### Test wheel with the release-tools patch (not a release asset)

Patch block extracted from `notes-release-tools.md` (lines 47-471) and applied with `git apply` to a fresh `git clone -b v14.2.0 https://github.com/cupy/cupy-release-tools.git` (`61a014b`): applies cleanly. Source: a second fresh recursive clone of `release/14.2.0.amd0` at `0847f0d1b` (stayed clean). Build venv: CPython 3.12.3 (`uv venv --seed`) with `requirements.cupy-build.txt` (numpy 2.0.2, Cython 3.2.4), setuptools 84.2.1, build 1.6.1, wheel 0.48.0, tomli, tomli_w. One target, like the porter's round-4 test wheels:

```bash
export ROCM_SDK_ROOT=$($FLEET_VENV/bin/rocm-sdk path --root) HCC_AMDGPU_TARGET=gfx1100 CUPY_NUM_BUILD_JOBS=16
utils/timeit.sh cupy-14.2 compile -- <b312>/bin/python native_build.py --cuda rocm-sdk --python 3.12 --python-exe <b312>/bin/python --source <clone> --output <dir>
```

- `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp312-cp312-manylinux_2_28_x86_64.whl`, 40854106 bytes, 3748 files, sha256 `68a6a0c9f45c5af7572c039e213d98e4bfb61c667c08e9164c3a15b3967cc0b4`, 225 s. (A first attempt exited at once because I passed a wrong `--source` path: my error, not the port.)
- METADATA `Name: cupy-rocm-10-2`, `Version: 14.2.0+rocm10.2.amd0`, `Requires-Dist: numpy<2.6,>=2.0`, **`Requires-Dist: rocm[libraries]<10.3,>=10.2`**. `cupy/.data/`: `_rocm_sdk.json`, `_wheel.json`, `rocm/{hipcub,rocprim,rocthrust}/include/...` (1313 entries under `cupy/.data/rocm/`) with `hipcub/LICENSE.txt`, `rocprim/LICENSE.md` and `rocthrust/LICENSE`. `_amd_revision = 0`.

### Clean venv with only the wheel, `rocm[libraries]` and `rocm[device-gfx1100]` (`ulimit -c 0`)

New venv (`uv venv --seed -p /usr/bin/python3.12`, CPython 3.12.3, real pip) under the job venv. Every command ran with `env -i HOME=$HOME PATH=/usr/bin:/bin HIP_VISIBLE_DEVICES=1`, `python -I`, cwd `/tmp`, no `ROCM_HOME`/`LD_LIBRARY_PATH`/`PYTHONPATH`, venv not activated:

```bash
<v>/bin/python -I -m pip install <wheel> "rocm[libraries]==10.2.*" "rocm[device-gfx1100]==10.2.*" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
```

- Install 18 s: `cupy-rocm-10-2`, numpy 2.5.5, `rocm`, `rocm-sdk-core`, `rocm-sdk-libraries`, `rocm-sdk-device-gfx1100`, all 10.2.0. No gfx1010 package. **`rocm-sdk-devel` is absent**: `pip show rocm-sdk-devel` -> `WARNING: Package(s) not found: rocm-sdk-devel`, no `*devel*` in site-packages, `rocm-sdk path --root` -> `ERROR: rocm_sdk_devel module ... is not installed`. site-packages 4.2 GB. Still absent after the test packages were added (pytest 7.3.2, pytest-xdist 3.3.1, pytest-timeout, hypothesis 6.56.4, scipy 1.17.1, mpmath).
- `cupy.__version__` and `importlib.metadata.version('cupy-rocm-10-2')`: both `14.2.0+rocm10.2.amd0`. `show_config()`: AMD ROCm, root and hipcc in the venv's `_rocm_sdk_core`, runtime 71726434, CUB build version 400700, NCCL 23203, AMD Radeon Pro W7800 48GB, gfx1100.
- Smoke (`smoke.py` from the round-4 notes, including the assertion that every hip/roc library maps from the venv): **SMOKE OK**.
- `CUPY_ACCELERATORS=cub` (`cub_check.py` as described in round 4; CUB path from `cupy._environment._get_cub_path()`): accelerator active, CUB path `<ROCm>`, float64/float32/int64 sums of 1000003 elements, axis sum/max of 513x1031, min, and a `cupyx.jit.cub` `BlockReduce[float32, 256]` kernel: **CUB OK**, both with `PATH=/usr/bin:/bin` and with the venv's `bin` on PATH.
- cupy-release-tools `release-tests` from the patched clone: **common 8 passed, sparse 1 passed, nccl 1 passed**. `pkg_wheel` 2 failed (`KeyError: 'nccl'`/`'cutensor'` in `test_preload.py`: the CUDA wheels' preload config, as on 5555733b0 and on gfx942).
- Upstream tests against the installed wheel (copy of `tests/` and `pyproject.toml` with no `cupy/` package, `GPU_MAX_HW_QUEUES=1 CUPY_TEST_GPU_LIMIT=1`, `-n 6 --timeout 600`):
  - `CUPY_ACCELERATORS=cub` over `core_tests/test_cub_reduction.py` and `cupyx_tests/jit_tests`: 161 passed, 3 failed, 20 skipped, 19 xfailed. The 3 are `jit_tests/test_cub.py::TestCubWarpReduce::test_sum`/`test_reduce_sum`/`test_reduce_max`, the wave32 failures in the identical set of both trees on 2026-12-05 (and above).
  - `core_tests/test_raw.py test_include.py`, `cuda_tests/test_compiler.py`: 55 passed, 212 skipped, 3 failed, namely the 3 `TestRaw::test_load_hsaco` ids the review expects without devel (the fixture's own `hipcc --genco`: `cannot find ROCm device library`). With `HIPCC_COMPILE_FLAGS_APPEND=--rocm-device-lib-path=<core>/lib/llvm/amdgcn/bitcode`: 3 passed. This is the `therock-core-hipcc-no-device-lib` defect already registered in `deferred.json`.

### Other gates

- CUDA compile gate: already recorded at `0847f0d1b` ("CUDA no-regression compile at `0847f0d1b`" above); not rerun (no CUDA toolkit on this host).
- `python3 utils/jargon.py --port cupy-14.2`: clean (after `git branch -f mirror-v14.2 origin/mirror-v14.2` in the clone). Docs: `docs/source/install.rst` installs the wheel with `rocm[device-<gfx>]` and no devel (checked by the review).
- Integrity: `git -C projects/cupy-14.2/src status --porcelain` shows only untracked build output at `0847f0d1b`.

Verdict for linux-gfx1100 (wave32): **pass** at `0847f0d1b`. The suite's failure set is the same as at `5555733b0`, and the test wheel works in a venv with no devel package.
cd <tree> && timeout --signal INT --kill-after 60 7200 python -m pytest -n 12 -rfEX --timeout 600 -p no:cacheprovider -q --junitxml=<out>.xml <target>
```

One record per test id (worst outcome), from junit:

| tree | ids | passed | failed | error | skipped | xfail | wall (sum) |
|---|---|---|---|---|---|---|---|
| release 5555733b0 (Validation 2026-12-05) | 108618 | 96055 | 204 | 1 | 7617 | 4741 | |
| release 0847f0d1b (this run) | 108618 | 96060 | 204 | 1 | 7612 | 4741 | 4804 s |

- Same id set. Failures by target: interpolate 141, sparse 40, special 9, linalg 4 (`TestSVD` rank3/rank4 loop), core 2 (`test_pow_python_scalar_fastpath[3|3.0]`), sorting 2 (`test_argmax/argmin_int32_overflow`, OOM), math 2, and one each in binary (`test_bitwise_count`), cuda (`test_pointer_get_memory_type`), random (`TestRandomState::test_methods`) and testing (`TestPackageRequirements::test_installed`), plus the same collection error (`TestCubHistogram`). All are in the 5555733b0 identical set except one.
- The 5555733b0 set's statistics failure does not fail here (statistics_tests: only the collection error).
- One id differs: `math_tests/test_arithmetic.py::TestUfuncSlow::test_casting_out[unsafe]` failed with `Timeout (>600.0s)`, next to the known 600 s timeout of `test_casting_dtype_unsafe_ignore_warnings`. It is compile-bound, and it is not a regression: run serially with a cold `CUPY_CACHE_DIR`, nothing else on the GPU, `--timeout 1200`, it passes on **0847f0d1b in 533 s** and on a fresh build of **5555733b0 in 524 s** (same command, built here with the same recipe). Both TestUfuncSlow tests also pass on 0847f0d1b in a rerun of the class with `-n 12` (348 s and 32 s, warm cache). It sits close to the 600 s limit on either tree with a cold cache, and in the suite it ran while the wheel build loaded the CPU. Not a finding.
- **No new failure against the 5555733b0 validation.** Verdict for the suite: same set or better.

### Test wheel with the release-tools patch (not a release asset)

The patch block of `notes-release-tools.md` (lines 47-471) applied with `git apply` to a fresh `git clone -b v14.2.0 https://github.com/cupy/cupy-release-tools.git` (`61a014b`) cleanly. Source: a second fresh recursive clone of `release/14.2.0.amd0` at `0847f0d1b` (stayed clean). Build venv: `uv venv --seed -p /usr/bin/python3.12` (CPython 3.12.3) with `requirements.cupy-build.txt` (numpy 2.0.2, Cython 3.2.4), setuptools 84.2.1, build, wheel, tomli, tomli_w. All 25 Linux targets (`dist_amdgpu_targets` of the 10.2.0 devel package):

```bash
export ROCM_SDK_ROOT=$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel HCC_AMDGPU_TARGET=<the 25 targets in notes-release-tools.md> CUPY_NUM_BUILD_JOBS=64
utils/timeit.sh cupy-14.2 compile -- <b312>/bin/python native_build.py --cuda rocm-sdk --python 3.12 --python-exe <b312>/bin/python --source <clone> --output <dir>
```

- `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp312-cp312-manylinux_2_28_x86_64.whl`, 56660155 bytes, sha256 `b65c2b25b5bbd38bad14457425309865cbdb38753b5d52587a0232c3ab6c7812`, about 62 min (CPU shared with the suite and other jobs). Built on Ubuntu 24.04, so the manylinux tag is not honest; release wheels come from the manylinux_2_28 container.
- METADATA `Name: cupy-rocm-10-2`, `Version: 14.2.0+rocm10.2.amd0`, `Requires-Dist: numpy<2.6,>=2.0`, **`Requires-Dist: rocm[libraries]<10.3,>=10.2`** (no devel, no device). 3748 files; `cupy/.data/` has `_rocm_sdk.json`, `_wheel.json`, `rocm/{hipcub,rocprim,rocthrust}/include` and `hipcub/LICENSE.txt`, `rocprim/LICENSE.md`, `rocthrust/LICENSE` (installed: 1313 files, 16 MB). No ROCm library inside; `cub.so`/`thrust.so` DT_NEEDED only `libamdhip64.so.7` plus the C/C++ runtime, `core.so` `librocfft.so.0`, no RPATH/RUNPATH. Against the 5555733b0 Ubuntu-built 25-target wheels (54.07 MB with a non-`-g` Python) it is 2.6 MB larger, the header payload the porter estimated.

### Clean venv with only the wheel, `rocm[libraries]` and `rocm[device-gfx942]` (`ulimit -c 0`)

New venv (`uv venv --seed -p /usr/bin/python3.12`, CPython 3.12.3, real pip), every command under `env -i HOME=$HOME PATH=/usr/bin:/bin HIP_VISIBLE_DEVICES=7`, `python -I`, cwd `/tmp`, no `ROCM_HOME`/`LD_LIBRARY_PATH`/`PYTHONPATH`, venv not activated:

```bash
<venv>/bin/python -I -m pip install <wheel> "rocm[libraries]==10.2.*" "rocm[device-gfx942]==10.2.*" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/
```

- Install 25 s: `cupy-rocm-10-2 14.2.0+rocm10.2.amd0`, `rocm`, `rocm-sdk-core`, `rocm-sdk-libraries`, `rocm-sdk-device-gfx942` 10.2.0, numpy 2.5.5; no gfx1010 package. **`rocm-sdk-devel` is absent**: `pip show rocm-sdk-devel` -> `WARNING: Package(s) not found: rocm-sdk-devel`; no `*devel*` in site-packages; `rocm-sdk path --root` -> `ERROR: rocm_sdk_devel module for the ROCm SDK development package is not installed`. site-packages 6.2 GB.
- `show_config()`: CuPy 14.2.0+rocm10.2.amd0, CUDA Root and HIPCC in the venv's `_rocm_sdk_core`, runtime 71726434, CUB build 400700, NCCL 23203, AMD Instinct MI300X.
- Smoke (`smoke.py` from "Porter 2026-12-07, round 4", unchanged): **SMOKE OK**; its assertion that every hip/roc library maps from inside the venv holds. `/proc/self/maps`: libamdhip64, libhiprtc, libamd_comgr, libhsa-runtime64, libroctracer64, libroctx64 and rocm_sysdeps from `_rocm_sdk_core/lib`; hipblas, hipblaslt, hipfft, hiprand, hipsparse, rccl, rocblas, rocfft, rocrand, rocsolver, rocsparse from `_rocm_sdk_libraries/lib`.
- `CUPY_ACCELERATORS=cub` (`cub_check.py` as described in round 4: CUB accelerator active, `_get_cub_path()` = `<ROCm>`, float64/float32/int64 sums of 1000003 elements, axis sum/max and min of 513x1031, a `cupyx.jit.cub` `BlockReduce[float32, 256]` kernel over 32x256): **CUB OK**. With the fork's `tests/` and `pyproject.toml` copied outside any tree, `CUPY_ACCELERATORS=cub GPU_MAX_HW_QUEUES=1 CUPY_TEST_GPU_LIMIT=1 pytest -n 8 --timeout 600 tests/cupy_tests/core_tests/test_cub_reduction.py tests/cupyx_tests/jit_tests`: **164 passed, 20 skipped, 19 xfailed, 0 failed** (round 4's single failure, the two-GPU `test_device_cache`, is skipped here by `CUPY_TEST_GPU_LIMIT=1`).
- cupy-release-tools `release-tests` (pytest 7.3.2, pytest-xdist, pytest-timeout, hypothesis 6.56.4, scipy 1.17.1, mpmath added afterwards; still no devel), from the patched clone: **common 8 passed, sparse 1 passed, nccl 1 passed**. `pkg_wheel` 2 failed (`KeyError` on `nccl`/`cutensor`: the CUDA wheels' preload config, not applicable to ROCm wheels, as recorded before).

### Other gates

- CUDA compile gate: already recorded at `0847f0d1b` ("CUDA no-regression compile at `0847f0d1b`", porter round 4); not repeated.
- `python3 utils/jargon.py --port cupy-14.2`: clean. Docs: `docs/source/install.rst` installs the wheel with `rocm[device-<gfx>]` and no devel, matching what was tested.
- Integrity: `git -C projects/cupy-14.2/src status --porcelain --untracked-files=no` empty at `0847f0d1b`.

Verdict for linux-gfx942 (wave64): **pass** at `0847f0d1b`. The suite has the 5555733b0 failure set or better (the one differing id is a cold-cache timeout that 5555733b0 shares). The wheel works without devel: the smoke test, the CUB reductions and upstream's release-tests pass.

## Release wheels in the manylinux_2_28 container at 0847f0d1b, and the driver-only gate (2026-12-08, primary)

Container build (`agent_space/manylinux/cupy_build.sh 0847f0d1b`, fresh cupy-release-tools v14.2.0 with the regenerated patch from notes-release-tools.md): all five wheels built, `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp31X-cp31X-manylinux_2_28_x86_64.whl`, 61.0 to 62.8 MB (sha256 cp310 7bf3ae3e..., cp311 d925d949..., cp312 64857ac3..., cp313 110188b7..., cp314 f14b84fc...), every ELF at most GLIBC_2.17 / GLIBCXX_3.4.21, no absolute RUNPATH, `Requires-Dist: rocm[libraries]<10.3,>=10.2`, and each carries 1310 rocThrust/rocPRIM/hipCUB header files plus `cupy/.data/rocm/{hipcub/LICENSE.txt,rocprim/LICENSE.md,rocthrust/LICENSE}`.

Driver-only gate: throwaway `docker run --rm --device=/dev/kfd --device=/dev/dri` distro containers with no ROCm on the system, the wheel for the distro's Python plus `rocm[device-gfx942]==10.2.*` from the ROCm index (no devel; `rocm-sdk-devel` confirmed absent, no gfx1010 package), MI300X GPU 7, steps script `agent_space/manylinux/cupy_steps.py` (reduction, complex, ElementwiseKernel, plain RawKernel, RawKernel including `<thrust/swap.h>`, sort, eigvalsh, FFT, matmul, axis max):

| System | Result |
|---|---|
| AlmaLinux 8.10, nothing extra | import and device query work; every kernel compile fails: CuPy's `hipcc -nogpulib -x hip -E -v /dev/null` include probe exits 1 (`cuda_wrappers/cmath: Could not find standard C++ header 'cmath'`, `'cstdlib' file not found`) |
| AlmaLinux 8.10 + libstdc++-devel | same failure (clang finds the libstdc++ headers through the GCC installation, which comes with gcc) |
| AlmaLinux 8.10 + gcc-c++ | all steps pass except the RawKernel that includes `<thrust/swap.h>` |
| Ubuntu 22.04 (cp310 wheel), nothing extra | every kernel compile fails at the same probe |
| Ubuntu 22.04 + g++ | all steps pass except the RawKernel that includes `<thrust/swap.h>` |
| AlmaLinux 8.10 + gcc-c++ + rocm[devel] | the `<thrust/swap.h>` RawKernel fails the same way |

Findings:
1. Runtime kernel compilation needs the system C++ toolchain (g++ / gcc-c++) for the standard C++ headers the HIP compiler wrapper includes. This holds with or without devel (devel ships no libstdc++ headers), so it is not new with the bundled headers; the fleet hosts all had g++, which is why no validator saw it. The install docs and release notes must say so (question for jeff: document it, or also try to remove the requirement).
2. A user RawKernel that includes `<thrust/swap.h>` directly fails under hiprtc (`rocprim/detail/various.hpp:303: unknown type name 'hipError_t'`): rocPRIM's host code is not hiprtc-clean. Same with devel installed and the same header version, so a ROCm header limitation, not a port regression; CuPy's own kernels include only rocThrust's configuration headers and are unaffected.

## Driver-only finding 2 is upstream CuPy behavior on CUDA too (2026-12-08)
The `<thrust/swap.h>` RawKernel failure is not ROCm-specific. ROCm chain: `thrust/swap.h` -> `thrust/detail/alignment.h:38` -> `rocprim/detail/various.hpp`, which defines the host helper `memcpy_and_sync` returning `hipError_t` through `hipMemcpyWithStream` (line ~303); hiprtc compiles device code without the HIP host runtime API, so `hipError_t` is undeclared. CUDA comparison (H100, driver 590.48, `cupy-cuda13x[ctk]` 14.2.0, NVRTC 13.5, the same RawKernel through `backend='nvrtc'`): fails with `A function explicitly marked as a __host__ function is not allowed in JIT mode` in `thrust/system/cuda/detail/core/triple_chevron_launch.h(61)` and `cub/device/dispatch/dispatch_for.cuh(65,73)`. CuPy itself accounts for it: `cupy/_core/include/cupy/carray.cuh:74-87` includes the Thrust headers only under `CUPY_JIT_NVCC` and uses `std` (`<tuple>`) under hiprtc and NVRTC. So it is not a known limitation of this release; the driver-only step is an expected failure on both vendors.

## Free-threaded 3.14t added (jeff, 2026-12-08, CV-CUDA-0.19 J3)
jeff ruled J3 (2026-12-08): benchmarks (`BUILD_BENCH`), samples (`BUILD_SAMPLES`) and the NVTX probe stay out of the release. Python 3.14 joins the release build (the 2026-12-04 matrix ruling, 3.10-3.14; this line had used the earlier 3.10-3.13). Free-threaded 3.14t is added to both the CV-CUDA 0.19 and the cupy 14.2 release builds, as upstream ships it, and validated with the free-threading tests (they need the cupy cp314t wheel). If a 3.14t build or test fails, do not drop it: build upstream with 3.14t for CUDA and run the same tests on real NVIDIA hardware first. If it fails there too, the release notes say so; if it passes there, find and fix our problem. Container build: `agent_space/manylinux/cupy_build.sh` now builds 3.10-3.14 and 3.14t (`PYS`/`OUT` select a subset); cp314t started on mi300c at 0847f0d1b into `out314t`.

## No-compiler investigation (primary, 2026-12-08, jeff's system-packages ruling (a))
Throwaway containers on mi300c (gfx942, GPU 7), cp311 release wheel plus `rocm[device-gfx942]==10.2.*`, no devel. Result: kernels compile with no GCC and no glibc headers when hiprtc gets `-nostdinc++ -I<ROCm root>/lib/llvm/include/c++/v1 -I<device assert.h shim dir>` after the hipcc include probe fails. comgr already reaches rocm-sdk-core's libc++ but searches it after clang's builtin headers and /usr/include (libc++ `<cstddef>` then stops on clang's stddef.h; a plain `-I` is dropped as a duplicate system dir); `__config_site` comes from comgr's embedded headers; libc++ `<cassert>` needs an assert.h, supplied by a 9-line shim expanding to HIP's device `__assert_fail`. libhipcxx (devel `include/hipccl`) not needed. `cupy_steps.py`: minimal AlmaLinux 8.10 and Ubuntu 22.04, patched, no gcc: 9/9 (all but the expected thrust RawKernel) in default and cub modes; unpatched: 0/10; with gcc-c++/g++: 9/9. Test slice (test_raw, test_elementwise, test_reduction, test_userkernel, test_sumprod, test_ndarray_reduction, not slow): unpatched with gcc 1337 passed / 24 failed (multi-GPU cases, test_load_hsaco); patched without gcc 1296 / 65, the 41 extra all hipcc-only (32 TestCubReduction[block-*], 9 test_raw NVCC). Without a toolchain, CUB block reductions fall back to the regular kernels (hipcc compiles them) and `backend='nvcc'` is unavailable; kernels cannot include C library headers (`<cmath>`, `<cstdlib>`), as under NVRTC. Side finding: TheRock's ELF hipcc needs python3 on PATH to detect the GPU; with gcc-c++ but no python3, a CUB-mode sort failed with hipErrorInvalidImage (`-target-cpu gfx906`). Porter round r6 dispatched to implement it (mi300b-20261208-140748-r6-cupy-14-2).

## Porter 2026-12-08, round 6 (linux-gfx942, porter): no system compiler

jeff's ruling of 2026-12-08 (driver-only gate, finding 1): the ROCm wheel must not need a system compiler, as CuPy's CUDA wheels do not; documenting `g++`/`gcc-c++` was only the fallback. Removal works, so nothing is documented as a requirement. Host: MI300X (gfx942), `HIP_VISIBLE_DEVICES=5` pinned by the dispatcher, Ubuntu 24.04 (GCC 13). ROCm: TheRock 10.2.0 Python packages (HIP 7.17.26434) in two job venvs, CPython 3.11.17, numpy 2.0.2, Cython 3.2.4, setuptools 84.2.1, scipy 1.17.1, pytest 7.3.2, pytest-xdist 3.3.1, pytest-timeout 2.4.0, hypothesis 6.56.4: `v` with `rocm[libraries,devel]==10.2.0` + `rocm-sdk-device-gfx942==10.2.0` (`rocm-sdk init`), and `nd` with only `rocm[libraries]==10.2.0` + `rocm[device-gfx942]==10.2.*` (what a wheel user has). Entered from `review-passed` with `set-state cupy-14.2 linux-gfx942 porting`.

Fork `release/14.2.0.amd0` pushed `0847f0d1b..73aa9ce0d`, two new commits (no amend, no force):

| commit | change |
|---|---|
| `5d9ca24bc` | `[ROCm] Compile kernels with hiprtc without a system C++ compiler`: `_environment._hipcc_include_probe()` (cached) runs the old `hipcc -nogpulib -x hip -E -v /dev/null` probe and returns the filtered search list, or None on OSError, nonzero exit or no list. `_get_hipcc_include_dirs()` still raises when it fails ("hipcc needs the system C/C++ headers (install g++ or gcc-c++)"). New cached `_get_hiprtc_include_options()`: the probe's dirs as `-I` exactly as before when it works; when it fails on Linux, `('-stdlib=libc++', '-I<cupy>/_core/include/cupy/_hiprtc_libc')`, raising the old error if `<ROCm root>/lib/llvm/include/c++/v1` is missing; Windows keeps raising. `compiler.py`: the hiprtc backend uses it, the hipcc backend is unchanged. New `cupy/_core/include/cupy/_hiprtc_libc/assert.h` (the shim from the dispatch prompt, verbatim). `_cub_reduction.pyx`: on ROCm the CUB block reduction returns None (regular kernel) when the probe is None, inside the `else` (HIP) branch. Tests: `TestCubReduction` with backend `block` (core_tests/test_ndarray_reduction.py, math_tests/test_sumprod.py) and the test_raw `NVCC` params skip on HIP when the probe is None. `docs/source/install.rst`: one paragraph after the 6 GB line (no compiler: CUB block reductions use the regular kernels and `RawKernel(..., backend='nvcc')` is unavailable; `g++` or `gcc-c++` enables both). |
| `73aa9ce0d` | `[ROCm] Pass the GPU architecture to hipcc of the ROCm Python packages`: `_get_hipcc_offload_arch_options()` (shared with the Windows branch, same condition as before: none when `HCC_AMDGPU_TARGET` is set or an `--offload-arch` option is given) is now also appended for Linux `_rocm_sdk.json` builds. Linux system-ROCm builds still run plain `hipcc`. |

### Deviation from the dispatch: `-stdlib=libc++` instead of `-nostdinc++ -I<root>/lib/llvm/include/c++/v1`

The primary's option set works only while the ROCm root is the LLVM tree hiprtc's comgr runs from. With `rocm[devel]` installed, `get_rocm_path()` is the devel root, and libc++'s `#include <__config_site>` is not found (`__config:13: fatal error: '__config_site' file not found`); comgr supplies `__config_site` only for its own libc++. `-stdlib=libc++` makes clang put its own libc++ after `cuda_wrappers` and before its builtin headers and `/usr/include` (seen with `-v` in the hiprtc log), which is what `-nostdinc++ -I` was emulating, and needs no path. The libc++ directory check stays as the clear-error guard. Evidence, no Docker on this host, so a system with no GCC and no C library headers is simulated with `--sysroot=<empty dir>` (for the probe through `HIPCC_COMPILE_FLAGS_APPEND`, which reproduces the containers' `cuda_wrappers/cmath: Could not find standard C++ header 'cmath'` exactly; for hiprtc appended after CuPy's options), on a copy of the built tree with every RPATH removed (`patchelf --remove-rpath`; the in-place build's RPATH to devel otherwise changes comgr's install dir, unlike a wheel). `agent_space/r6/sim_nogcc.py`: sum, complex, ElementwiseKernel, RawKernel with `<cassert>` + `assert`, sort, eigvalsh, FFT, matmul, axis max, axis sum:

| hiprtc options, simulated no-GCC system | `nd` (core only) | `v` (with devel) |
|---|---|---|
| none (sysroot only, as unpatched) | fail (every compile) | fail |
| primary's `-nostdinc++ -I<root>/lib/llvm/include/c++/v1 -I<shim>` | 10/10 | fail (`__config_site`) |
| committed `-stdlib=libc++ -I<shim>` | 10/10 | 10/10 |

Same 10/10 with `CUPY_ACCELERATORS=cub` (block reductions fall back) in both venvs, and with the real probe (GCC present) in both. If jeff prefers the primary's exact flags, they would need comgr's own LLVM root rather than `get_rocm_path()`.

### Side finding 6: hipcc without python3 on PATH (reproduced, fixed)

TheRock's ELF `bin/hipcc` detects the GPU through `bin/rocm_agent_enumerator`, a `#!/usr/bin/env python3` script. `hipcc --genco` with `PATH=<empty dir>` builds `-target-cpu gfx906`; with `/usr/bin` on PATH, gfx942. Through CuPy (`nd` venv, RPATH-free tree, interpreter by full path, `CUPY_ACCELERATORS=cub`, axis sum/max of 513x1031): at `0847f0d1b` `CUDADriverError: hipErrorInvalidImage` with no python3 on PATH and OK with it; at `73aa9ce0d` OK both ways. Registered as `therock-hipcc-arch-detect-needs-python3` (rocm-bug-report, TheRock) in deferred.json.

### Build and checks

```bash
export ROCM_HOME=$FLEET_VENV/r6/v/lib/python3.11/site-packages/_rocm_sdk_devel PATH=$FLEET_VENV/r6/v/bin:$ROCM_HOME/bin:$PATH
export CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx942 CUPY_NUM_BUILD_JOBS=64
utils/timeit.sh cupy-14.2 compile -- bash -c "cd projects/cupy-14.2/src && python setup.py build_ext --inplace -v"
```

EXIT 0. A baseline tree (fresh clone at `0847f0d1b`) built the same way. `pip wheel --no-build-isolation --no-deps` of a clean clone at `73aa9ce0d` (one target): the wheel has `cupy/_core/include/cupy/_hiprtc_libc/assert.h` (the `setup.py` `cupy/_core/include/cupy/**` glob picks it up) beside the three `.data/rocm` license files. Lint: `ruff@0.14.9 check` and `autopep8@2.3.2 --diff` clean on the changed `.py` files; `cython-lint@0.18.1 cupy/_core/_cub_reduction.pyx` output identical to `0847f0d1b`; `mypy==2.3.0 --platform linux cupy/_environment.py`: no issues. Gates: `jargon.py --port cupy-14.2` clean, `check.py commits` ok, `prose.py` clean on both bodies; titles 64 and 69 characters, "Authored with Claude.", fenced Test Plans, no trailer. CUDA path: every change is in a HIP-only function, the hiprtc/hipcc branches of `_compile_with_cache_hip`, the HIP `else` of `_can_use_cub_block_reduction`, HIP-guarded test conditions (`is_hip` short-circuits before the probe), a new header only HIP hiprtc options name, and docs; the CUDA compile check runs from the primary.

### Full suite with the toolchain present (`v` venv, in-place build, `ulimit -c 0`)

The 53 targets, one at a time, the validators' command (`-n 12 -rfEX --timeout 600 -p no:cacheprovider`, `CUPY_TEST_GPU_LIMIT=1 CUPY_TEST_FULL_COMBINATION=0 GPU_MAX_HW_QUEUES=1`). Two targets stalled with workers spinning at 100 % CPU and the GPU idle, past pytest-timeout: `jit_tests` (10 ids, 23 min) and `math_tests` (46 min); both interrupted and rerun with creation_tests and testing_tests on the head and then the baseline tree, same command. The baseline's `jit_tests` stalled the same way on its rerun (9 workers spinning, interrupted after 122 passed) while the head's rerun passed, so the stall is this host's intermittent multi-process hang (as in the 2026-12-05 records), not the change; jit tests that stalled pass alone in 10 s on both trees. The 23-target tail ran in a second pass after the driver hit its time limit in `ndimage_tests` (whose rerun passed, 152 s). Merged per id, worst outcome:

| tree | ids | passed | failed | error | skipped | xfail |
|---|---|---|---|---|---|---|
| release 0847f0d1b (gfx942 validation 2026-12-08, other host) | 108618 | 96060 | 204 | 1 | 7612 | 4741 |
| release 73aa9ce0d (this run) | 108618 | 96073 | 207 | 1 | 7596 | 4741 |

- Failures by target: interpolate 141, sparse 40, special 9, linalg 4, core 2, binary 1, cuda 1, random 1, math 1 (`TestUfuncSlow::test_casting_dtype_unsafe_ignore_warnings`, the known cold-cache 600 s timeout), testing 7, plus the `TestCubHistogram` collection error. Against the record: sorting 0 (was 2, OOM-dependent), math 1 (was 2), testing 7 (was 1).
- **No new failure**: all 200 failing ids of the nine other targets fail on the baseline tree here too (rerun by id, `-n 6`); the rerun targets on the baseline: creation 0 failed, math the same single timeout, testing the same 7 (`TestPackageRequirements::test_installed` and 6 `test_parameterize_pytest_impl`, whose nested pytester sessions hit `INTERNALERROR` importing hypothesis: this venv's test environment).

### Forced probe failure, test slice (`ulimit -c 0`)

`tests/cupy_tests` `core_tests/test_raw.py core_tests/test_elementwise.py core_tests/test_reduction.py core_tests/test_userkernel.py math_tests/test_sumprod.py core_tests/test_ndarray_reduction.py -m "not slow"`, same environment, `-n 12`. The probe is forced to fail by a plugin outside the tree (`-p r6_noprobe`, `agent_space/r6/plug/r6_noprobe.py`: `cupy._environment._hipcc_include_probe = lambda: None`), so nothing uncommitted sits in the fork:

| probe | passed | skipped | failed |
|---|---|---|---|
| works | 1302 | 222 | 0 |
| forced to fail | 1176 | 348 | 0 |

Same 1524 ids; the only outcome changes are 112 `TestCubReduction[...block...]` (`CUB block reductions need hipcc and a system C++ compiler`) and 14 `TestRaw[NVCC (no-jitify)]` (`hipcc needs a system C++ compiler`), passed then skipped. Every hiprtc test passes with the fallback options. `test_load_hsaco` passes here because GCC and devel are present; on a real no-compiler system its fixture's own `hipcc --genco` would fail (outside CuPy's compile path, as recorded for the no-devel case), and it is not skipped, per the dispatch's scope.

### For the primary's container rerun

Rebuild the release wheels at `73aa9ce0d`; rerun the minimal AlmaLinux 8.10 and Ubuntu 22.04 containers, also once with `rocm[devel]` added and no gcc (the combination that broke the primary's flags), and once with no python3 if the image allows it.

## Lesson for cuda-to-rocm: hiprtc on a system with no C++ compiler

For `libraries.md` (runtime compilation). With the ROCm Python packages and no GCC installation, clang finds no libstdc++ and falls back to libc++ but searches it after its builtin headers and `/usr/include`, so `<cstddef>` stops on clang's `stddef.h`. Passing `-stdlib=libc++` to hiprtc puts the ROCm LLVM's own libc++ in the right place, and comgr supplies its `__config_site`; `-nostdinc++ -I<libc++ dir>` works only when that directory belongs to the LLVM comgr runs from (it breaks once a second ROCm tree, such as the development package, is the root you look up). libc++'s `<cassert>` still needs a C library `assert.h`: a three-line header expanding to HIP's device `__assert_fail` is enough. Kernels can then use the C++ library headers but not C library ones (`<cmath>`, `<cstdlib>`), as under NVRTC. hipcc itself still needs the system headers.

## Lesson for cuda-to-rocm: TheRock's hipcc needs python3 to find the GPU

For `linux-host-setup.md` or `diagnosis.md`. The `hipcc` of the ROCm Python packages detects the GPU through `rocm_agent_enumerator`, a `python3` script; with no `python3` on PATH it silently compiles for gfx906, and the code object fails to load with `hipErrorInvalidImage`. Pass `--offload-arch=<gcnArchName>` of the current device whenever a program runs hipcc at run time.

## Review 2026-12-09, round 6 (linux-gfx1100, reviewer)

Port Review: cupy-14.2 (`release/14.2.0.amd0`, delta `0847f0d1b..73aa9ce0d`): hiprtc falls back to `-stdlib=libc++` plus a device `assert.h` when the hipcc include probe fails, CUB block reductions and the hipcc test params step aside then, and Linux builds against the ROCm Python packages pass `--offload-arch` to hipcc. `jargon.py --port cupy-14.2`: clean. `check.py commits`: ok. Titles 69 and 64 characters, "Authored with Claude.", no trailer. Probe caching and conditions, the unchanged path when the probe works, the Windows raise, the shim (no license header, as CuPy's other headers; NDEBUG; `__assert_fail` matches `hip/amd_detail/hip_assert.h:26`), the CUB condition, the test-skip conditions (`is_hip` first, probe only on HIP), the `--offload-arch` condition (shared helper, `HCC_AMDGPU_TARGET` or an explicit `--offload-arch` suppresses it; the cache key already carries `arch`), and the CUDA path were checked with no finding.

Evidence setup: a copy of the 2026-12-07 gfx1100 validation build tree (0847f0d1b, in-place, devel venv) with the three changed run-time files of 73aa9ce0d overlaid (`cupy/_environment.py`, `cupy/cuda/compiler.py`, `_hiprtc_libc/assert.h`; the `_cub_reduction.pyx` change is not in this tree and not involved), RX 7900 (gfx1100), `ulimit -c 0`, empty `CUPY_CACHE_DIR`, the probe forced to fail by `cupy._environment._hipcc_include_probe = lambda: None` (scripts `agent_space/rv6/t.py`, `t2.py`, `t3.py`).

### Finding 1: cupyx.jit kernels, and the library functions built on them, still need the system compiler

On HIP every `cupyx.jit.rawkernel` compiles with hipcc: `cupyx/jit/_compile.py:178` sets `self.backend = 'nvcc' if runtime.is_hip else 'nvrtc'` (an old workaround for hiprtc ignoring `-D` on ROCm 4.1), and `cupy/cuda/compiler.py:648-649` maps it to hipcc, whose `elif not _win32` branch (`compiler.py:1071-1075`) calls `_get_hipcc_include_dirs()`, which raises when the probe fails. CuPy itself uses jit kernels in `cupyx.scipy.signal` (`_filter_design.py:649` `_gammatone_iir_kernel`, `_peak_finding.py:765` `_check_prominence_invalid`). So on a system with no compiler these fail on ROCm while CuPy's CUDA wheels (NVRTC) run them, which is the gap the round set out to close, and `docs/source/install.rst:475` ("CuPy still compiles kernels, but CUB block reductions ... and `RawKernel(..., backend='nvcc')` ... is unavailable") understates it. Measured, probe forced to fail:

| step | probe works | probe fails (73aa9ce0d) | probe fails, jit `Generated.backend` forced to `'nvrtc'` |
|---|---|---|---|
| ElementwiseKernel | OK | OK | OK |
| `@jit.rawkernel` (threadIdx, store) | OK | `RuntimeError: Could not find the default include directories of hipcc. hipcc needs the system C/C++ headers (install g++ or gcc-c++).` | OK (also with `jit.atomic_add`) |
| `cupyx.scipy.signal.gammatone(440, 'iir', fs=16000)` | OK | same RuntimeError | OK |

The forced-probe test slice of round 6 and the primary's slice contained no `cupyx_tests/jit_tests` or `scipy_tests/signal_tests`, so neither saw it. Fix, in a new commit on top: when on HIP and `_environment._hipcc_include_probe()` is None, make `Generated.__init__` choose `'nvrtc'` (hiprtc) instead of `'nvcc'`; `cupyx/jit/cub.py:25` and `cupyx/jit/thrust.py:16` still force `'nvcc'` because hipCUB and rocThrust host code are not hiprtc-clean, so those two stay hipcc-only. Then skip the jit cub and thrust tests (`tests/cupyx_tests/jit_tests/test_cub.py`, `test_thrust.py`) on HIP when the probe fails, as done for `TestCubReduction[block]` and `TestRaw[nvcc]`; run `tests/cupyx_tests/jit_tests` and `tests/cupyx_tests/scipy_tests/signal_tests` with the probe forced to fail (and with it working, to show no change); and extend the `install.rst` paragraph to name `cupyx.jit` kernels that use `cupyx.jit.cub` or `cupyx.jit.thrust` among what needs `g++`/`gcc-c++`. The 5d9ca24bc body's "the tests of hipcc-compiled kernels are skipped then" is then true; the new commit's body states the jit change and its Test Plan names the two test directories. When the probe works nothing may change (the jit backend stays `'nvcc'`).

### Recommendation
**Request Changes** (finding 1).

## CUDA no-regression compile at 73aa9ce0 (job-local nvcc 12.8, 2026-12-08)

Evidence job on linux-gfx950 (mi355 host, no NVIDIA GPU), not a pipeline role: no lock, stage or platform state touched. **Result: no CUDA regression at the head, so no fix is proposed.** Configure, compile and link succeed on both trees. The module summary, every compile and link line, and the warnings are the same (warnings differ only in line numbers). The device code is identical.

### Toolchain and trees

- The host's CUDA 12.8 toolkit at `/usr/local/cuda-12.8` (`nvcc --version`: release 12.8, V12.8.93). Nothing was installed. That toolkit has no `nvdisasm`, so the device code was compared as extracted cubins rather than as SASS (see Results). Host compiler: GCC 13.3.0 (Ubuntu 24.04).
- Build venv `<job>/cx/bv`: `/usr/bin/python3.11 -m venv`, Python 3.11, pip 24.0, `numpy==2.0.2 Cython==3.2.4 setuptools==84.2.1`, wheel 0.48.0. No cuDNN, NCCL, cuTENSOR or cuSPARSELt (optional; both trees configure them as No).
- Head: `git clone --recurse-submodules -b release/14.2.0.amd0 https://github.com/ROCm/cupy.git head`, checked out at `73aa9ce0d` (36 commits over the tag). Baseline: `git clone --recurse-submodules -b mirror-v14.2 https://github.com/ROCm/cupy.git base` at `dc1552a32`. Submodule pins are identical (cccl `4ee3a7b00` v3.1.2, dlpack `cd0d5e4ff`, jitify `1a0ca0e83`, xsf `fcbcbc5be`), and so is `pyproject.toml`.

### Command (same for both trees, run concurrently)

```bash
cd <tree>
env -i HOME=$HOME LANG=C.UTF-8 PATH=/usr/local/cuda-12.8/bin:<venv>/bin:/usr/bin:/bin \
  CUDA_PATH=/usr/local/cuda-12.8 LIBRARY_PATH=/usr/local/cuda-12.8/lib64/stubs LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64 \
  CUPY_NVCC_GENERATE_CODE=arch=compute_80,code=sm_80 CUPY_NUM_BUILD_JOBS=21 \
  <venv>/bin/python -m pip wheel --no-build-isolation --no-deps -v -w <out> .
```

`LIBRARY_PATH` points at the driver stubs so that jitify configures (this host has no driver), as in the 5555733b check. The build was not wrapped in `timeit.sh`.

### Results

| tree | configure | compile | link | wall | wheel | compile + link lines | warning lines |
|---|---|---|---|---|---|---|---|
| base `dc1552a32` | OK | OK | OK | 88 s | `cupy-14.2.0-cp311-cp311-linux_x86_64.whl` (38634754 B) | 62 + 62 | 285 |
| head `73aa9ce0d` | OK | OK | OK | 88 s | `cupy-14.2.0-cp311-cp311-linux_x86_64.whl` (38652402 B) | 62 + 62 | 285 |

- Module summary (identical): cuda (12080), cusolver, nvtx, cub (300102), jitify (1a0ca0e), random, thrust (300102), dlpack Yes; nccl, cutensor, cusparselt No (headers absent). The NVCC options are identical: `--generate-code=arch=compute_80,code=sm_80 -Xfatbin=-compress-all -O2 --expt-relaxed-constexpr --std=c++17 -t2`.
- Build logs: source root, temp paths and cache key were normalized, then sorted. Every `INFO:compilers` line (the 62 g++ compiles and the 62 links) is identical. The remaining differences are all explained by the head's own changes:
  - `core.pyx` is 10 lines longer (`cd29672b5`), which shifts its line numbers.
  - The include glob counts 2014 files against 2013.
  - `_hiprtc_libc/assert.h` is copied into the wheel.
  - The wheel's size and sha256 differ.
- Warnings: **no warning is new at the head.** With line numbers masked, the sorted warning lines are identical. The only changes are the `core.pyx`/`core.cpp` line shifts (+1 in `core.pyx` at 253-270 and 1529; +259 in `core.cpp` for the `__pyx_v_is_correct_contiguous` maybe-uninitialized warning).
- Device code: one sm_80 cubin each for `cupy/cuda/thrust` and `cupy/cuda/cub`, extracted with `cuobjdump -xelf all`. They are the same size (10858272 and 13287136 B). Every ELF section (1632 and 1517) has the same contents, except `.strtab`, which holds the nvcc module id. `DT_NEEDED` is the same for all 62 `.so` files.
- Wheel contents: the file list is the same plus `cupy/_core/include/cupy/_hiprtc_libc/assert.h`. METADATA is byte-identical (`Name: cupy`, `Version: 14.2.0`, `Requires-Dist: numpy<2.6,>=2.0` and `cuda-pathfinder==1.*,>=1.3.4`, the `ctk` extra unchanged). There is no `rocm[...]` requirement, no `cupy/.data/_rocm_sdk.json` and no `cupy/.data/rocm` headers. The non-binary files that differ are the head's edits: `cupy/__init__.py`, `_environment.py`, `_version.py`, `cuda/compiler.py` and `hip_workaround.cuh` (plus RECORD).
- Version: the built `cupy/_version.py` gives `__version__ == '14.2.0'` on both trees, with no local label (the head adds `_amd_revision = 0` outside it). The wheel name is upstream's source-build name, the same as the baseline's.
- Import smoke test: each wheel was installed in its own Python 3.11 venv with numpy 2.0.2 and imported from `/tmp` with only the driver stub as `libcuda.so.1`. `import cupy, cupy._core.core` works on both trees (`14.2.0`, `is_hip False`), so the new module-level `from cupy import _environment` in `core.pyx` does not create an import cycle.
- CUDA-path code reading of the delta since the last check (`5555733b0..73aa9ce0d`: `cd29672b5`, `29566e92a`, `0847f0d1b`, `5d9ca24bc`, `73aa9ce0d`):
  - `core.pyx` prepends the ROCm SDK include options only in the `else` branch of `if not _is_hip`.
  - `_get_cub_path` changes only its ROCm `else` branch, and `_cub_reduction.pyx` only the HIP `else` branch.
  - `cupy_setup_build.py` copies headers only when `rocm_sdk_version` is set (under `ctx.use_hip`), and `setup.py` changes only the `ctx.use_hip` dependency.
  - In `compiler.py`, `_get_hipcc_command` and `_compile_with_cache_hip` are HIP-only.
  - The new `_environment` functions are called only from those paths.
  - The test skips check `is_hip` before the probe.

Not covered: Windows CUDA (MSVC) and CUDA runtime behavior (no NVIDIA GPU here).

## Driver-only gate on the round-6 container wheels (primary, 2026-12-09)
Container build at 73aa9ce0d (`agent_space/manylinux/cupy_build.sh 73aa9ce0d 48` with `OUT=out-73aa9ce0d`; PYS now 3.10-3.14 and 3.14t): six wheels (cp310 ... cp314, cp314t), each 1310 bundled headers and the three license files, highest GLIBC_2.17 / GLIBCXX_3.4.21. Gate (`agent_space/manylinux/driver_only_cupy.sh` with `cupy_steps.py`, now with a `cupyx.jit` rawkernel step; throwaway containers with only /dev/kfd and /dev/dri, MI300X GPU 7; a literal `\n` in the script's step line had silently skipped the steps since an earlier edit and is fixed), each configuration in default and `CUPY_ACCELERATORS=cub` modes:

| Configuration | core steps (10) | thrust RawKernel | jit rawkernel |
|---|---|---|---|
| AlmaLinux 8.10, no gcc, no glibc headers, no devel (cp311) | all ok | FAIL (expected; libc++ `__mbstate_t.h` needs the C library) | FAIL (`_get_hipcc_include_dirs` raises) |
| Ubuntu 24.04, same (cp312) | all ok | FAIL (same) | FAIL (same) |
| AlmaLinux 8.10, no gcc, with `rocm[devel]` | all ok | FAIL (same) | FAIL (same) |
| AlmaLinux 8.10 + gcc-c++ | all ok | FAIL (rocPRIM `various.hpp:303`, as before) | ok |
| AlmaLinux 8.10 + gcc-c++, PATH without python3 | all ok (CUB sort included) | FAIL (rocPRIM) | ok |

Core steps: reduction, complex, ElementwiseKernel, plain RawKernel, sort, eigvalsh, FFT, matmul, axis max. The jit row is the round-6 review's finding, being fixed in round 7; the gate reruns on the round-7 wheels.
## Porter 2026-12-09, round 7 (linux-gfx1100, porter): cupyx.jit without a system compiler

Answers review round 6, finding 1. Host: RX 7900-class gfx1100 (wave32), `HIP_VISIBLE_DEVICES=3` pinned by the dispatcher, Ubuntu 24.04 (GCC 13). Job venv `$FLEET_VENV/cv`: CPython 3.11.17, `rocm[libraries,devel]==10.2.0` + `rocm-sdk-device-gfx1100==10.2.0` (`rocm-sdk init`), numpy 2.0.2, Cython 3.2.4, setuptools 84.2.1, scipy 1.17.1, pytest 7.3.2, pytest-xdist 3.3.1, pytest-timeout 2.4.0, hypothesis 6.56.4 (attrs 26.1.0 added later, see the full suite). Entered with `set-state cupy-14.2 linux-gfx1100 porting`.

Fork `release/14.2.0.amd0` pushed `73aa9ce0d..8783b15e1`, two new commits (no amend, no force):

| commit | change |
|---|---|
| `ee2e70618` | `[ROCm] Compile cupyx.jit kernels with hiprtc without a system compiler`: `cupyx/jit/_compile.py` `Generated.__init__`: when `runtime.is_hip and _environment._hipcc_include_probe() is None`, backend `'nvrtc'` (hiprtc, which then gets `_get_hiprtc_include_options()` in `_compile_with_cache_hip`) and options `('-DCUPY_JIT_MODE', '--std=c++20', '-DCUB_DISABLE_BF16_SUPPORT')`; otherwise unchanged (`'nvcc'` on HIP, `'nvrtc'` on CUDA). `cupyx/jit/cub.py` and `thrust.py` still set `'nvcc'` afterwards, so those kernels stay on hipcc and raise the existing "install g++ or gcc-c++" error. `carray.cuh`: `#include <utility>` beside `<tuple>` inside the existing `__HIPCC_RTC__ \|\| __HIPCC__` guard. `test_cub.py`, `test_thrust.py` (jit): module `pytestmark` skipif `runtime.is_hip and cupy._environment._hipcc_include_probe() is None`, reason `hipcc needs a system C++ compiler` (round 6's text). `install.rst`: the paragraph now names CUB block reductions, `RawKernel(..., backend='nvcc')` and `cupyx.jit` kernels using `cupyx.jit.cub`/`cupyx.jit.thrust`. |
| `8783b15e1` | `[ROCm] Skip the CUB block reduction tests when hipcc cannot run`: `tests/cupy_tests/core_tests/test_cub_reduction.py` fixture skips on HIP when the probe fails (`CUB block reductions need hipcc and a system C++ compiler`), beside its existing hipcc-missing skip. Found by the tree search below. |

### Beyond the dispatch: C++20 and `<utility>` on the hiprtc jit path

Switching the backend alone (the reviewer's measurement) leaves 5 of 59 `jit_tests/test_raw.py` tests failing under hiprtc with the probe forced off (`test_raw_gridsize_2D`, `test_raw_grid_2D`, `test_raw_multidimensional_array`, `..._with_attr`, `test_shape_strides`); the reviewer's three kernels used no tuples. Two causes, both libc++ (what hiprtc uses with `-stdlib=libc++`), not seen with hipcc because `CUPY_JIT_NVCC` makes `STD` thrust:
- `no member named 'make_pair' in namespace 'std'` / `implicit instantiation of undefined template 'std::pair<unsigned int, unsigned int>'`: libc++'s `<tuple>` does not provide `std::pair`/`make_pair` (libstdc++'s does). Fixed by `<utility>`.
- `shapes = arr.get_shape();` `no viable overloaded '='`, candidates `call to __host__ function from __global__ function` at libc++ `tuple:810..853`: libc++'s `std::tuple::operator=` is constexpr (so implicitly host-device in clang HIP) only from C++20. Fixed by `--std=c++20` on this path only.

Measured on `test_raw.py`, probe forced off: backend switch only, 5 failed; plus C++20, 4 failed (pair errors); C++17 plus `<utility>`, 1 failed (the `=` error); both, 59 passed / 1 skipped / 1 xfailed. CuPy's CUDA NVRTC path maps `std` onto libcu++ in `cuda_workaround.h`, so it has neither problem.

### Tree search for other unconditional hipcc use on HIP

`grep` for the hipcc backend, `_get_hipcc_command`, `compile_using_hipcc`, `backend='nvcc'`, `get_hipcc_path`, `'nvcc'` over `cupy`, `cupyx`, `cupy_backends` and `tests`:
- `cupy/_core/_cub_reduction.pyx:56-61` (CUB block reduction, hipcc on HIP): handled in round 6 (falls back when the probe fails); its test `test_cub_reduction.py` was not, fixed in `8783b15e1` (copy of the file at `73aa9ce0d`, probe forced off: 10 failed / 15 passed; at the head: 25 skipped; probe working: 25 passed).
- `cupy/_core/raw.pyx:402` sets `backend = 'nvcc'` only for a precompiled `path=` module (a label, nothing is compiled); `RawKernel/RawModule(backend='nvcc')` is the user's explicit choice, documented.
- `cupyx/jit/cub.py:25`, `thrust.py:16`: stay hipcc (hipCUB/rocPRIM and rocThrust headers include host code hiprtc cannot compile; the 2026-12-08 `<thrust/swap.h>` hiprtc finding), tests skipped, documented.
- `cupy/fft/_callback.pyx`: cuFFT callbacks raise `hipFFT does not support callbacks` on HIP before any compile.
- `cupyx/_runtime.py:144`: only reports the hipcc path in `show_config()`.
- `cupy/cuda/compiler.py`: `compile_using_hipcc`/`_preprocess_hipcc` run only for the hipcc backend; `compile_with_cache` defaults to `'nvrtc'`.
- Tests: `test_raw.py` `test_load_hsaco` runs `hipcc --genco` in its own fixture, outside CuPy's compile path; left as round 6 recorded.

### Build and checks

```bash
export ROCM_HOME=$FLEET_VENV/cv/lib/python3.11/site-packages/_rocm_sdk_devel PATH=$FLEET_VENV/cv/bin:$ROCM_HOME/bin:$PATH
export CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx1100 CUPY_NUM_BUILD_JOBS=16
utils/timeit.sh cupy-14.2 compile -- bash -c "cd projects/cupy-14.2/src && python setup.py build_ext --inplace -v"
```

EXIT 0, 196 s (fresh recursive clone at `73aa9ce0d`; the round's changes are Python and a header, read from the in-place tree). `ruff@0.14.9 check` and `autopep8@2.3.2 --diff` clean on the four changed `.py` files. `jargon.py --port cupy-14.2`: clean. `check.py commits`: ok. `prose.py` clean on both bodies. Titles 70 and 63 characters, "Authored with Claude.", fenced Test Plans, no trailer. CUDA path: the `_compile.py` condition short-circuits on `runtime.is_hip`, the header line is inside the HIP guard, the test skipifs check `is_hip` first, docs only; the new module-level `from cupy import _environment` in `cupyx/jit/_compile.py` is a module `cupy/__init__.py` already imports. The CUDA compile check runs from the primary.

### Tests (`ulimit -c 0`, `-n 6 -rfEX --timeout 600 -p no:cacheprovider`, `CUPY_TEST_GPU_LIMIT=1 CUPY_TEST_FULL_COMBINATION=0 GPU_MAX_HW_QUEUES=1`, empty `CUPY_CACHE_DIR` per run)

Probe forced to fail by a pytest plugin outside the tree (`-p r7_noprobe`, `agent_space/r7/plug/r7_noprobe.py`: `cupy._environment._hipcc_include_probe = lambda: None`), so nothing uncommitted sits in the fork. Quick check first (`agent_space/r7/smoke.py`): with the probe forced off, a `jit.rawkernel` with `atomic_add` and `cupyx.scipy.signal.gammatone(440, 'iir', fs=16000)` run (backend `nvrtc`), and a `jit.cub.WarpReduce` kernel raises the hipcc include-directory error; with the probe working, all three run (backend `nvcc`).

| run | probe | passed | failed | skipped | xfail |
|---|---|---|---|---|---|
| `tests/cupyx_tests/jit_tests` | works | 136 | 3 | 20 | 19 |
| `tests/cupyx_tests/jit_tests` | forced off | 64 | 0 | 113 | 1 |
| `tests/cupyx_tests/scipy_tests/signal_tests` | works | 9247 | 0 | 184 | 317 |
| `tests/cupyx_tests/scipy_tests/signal_tests` | forced off | 9247 | 0 | 184 | 317 |
| round 6 slice, `-m "not slow"` | works | 1302 | 0 | 222 | 0 |
| round 6 slice, `-m "not slow"` | forced off | 1176 | 0 | 348 | 0 |
| `core_tests/test_cub_reduction.py` | works / forced off | 25 / 0 | 0 / 0 | 0 / 25 | 0 |

- jit: same 178 ids; the only outcome changes are in `test_cub.py` (2 passed and the 3 known wave32 `TestCubWarpReduce` failures, now skipped) and `test_thrust.py` (70 passed and 18 xfailed, now skipped). Every other jit test passes through hiprtc.
- signal: identical per id, including `TestGammatone` 6, `TestPeakProminences` 14, `TestPeakWidths` 14 passed in both modes.
- Round 6 slice: same counts as round 6 on gfx942; the changes are 72 `test_ndarray_reduction` + 40 `test_sumprod` `TestCubReduction[block]` and 14 `test_raw` NVCC, passed then skipped.

### Full suite with the probe working versus the gfx1100 record at `0847f0d1b`

The 53 targets one at a time, `agent_space/r7/suite.sh` (the 2026-12-08 validator's `suite3.sh` with this venv), `-n 6`, compared per id with that run's junit files (still on this host):

| tree | ids | passed | failed | error | skipped | xfail |
|---|---|---|---|---|---|---|
| release 0847f0d1b (gfx1100 validation 2026-12-08) | 108618 | 96071 | 206 | 1 | 7600 | 4740 |
| release 8783b15e1 (this run) | 108618 | 96064 | 212 | 1 | 7601 | 4740 |

- Same id set. Every one of the record's 207 failures fails here too.
- 6 failed here and passed there, all `testing_tests/test_parameterized.py::test_parameterize_pytest_impl`: the nested pytester session hit `INTERNALERROR> ModuleNotFoundError: No module named 'attr'` (hypothesis's plugin; attrs was visible to this venv only through the job's PYTHONPATH, which the suite script replaces). Rerun after `pip install attrs==26.1.0` into the venv: 265 passed, 1 failed (`TestPackageRequirements::test_installed`, as in the record). Environment, not the change.
- Other differences, all environment: `TestSOSFreqz::test_sos_freqz_against_mp` skipped (`requires: mpmath`, not in this venv), and four `test_sparse_int64_indices` cases swap between passed and the memory-dependent skip.
- **No new failure.**

## Lesson for cuda-to-rocm: device code that assigns a std::tuple needs C++20 in clang HIP

For `libraries.md` (runtime compilation), next to the no-compiler hiprtc lesson. In clang's HIP mode, device code that assigns a `std::tuple` fails in C++17 with `no viable overloaded '='` / `call to __host__ function from __global__ function`, with libstdc++ and libc++ alike and under hipcc as well as hiprtc: clang treats constexpr functions as host-device, and both libraries make `tuple::operator=` constexpr only from C++20. Compile those kernels as C++20. Separately, libc++'s `<tuple>` does not provide `std::pair` or `std::make_pair` (libstdc++'s does through its own includes), so code compiled against libc++ (hiprtc with `-stdlib=libc++`, the no-GCC case) must include `<utility>` explicitly. Code that worked because it used a host-device tuple (thrust/rocThrust, libcu++) hits the first point when it is switched to `std::tuple`. (Reworded 2026-12-09 after the round-7 review measured the tuple failure with hipcc and libstdc++ too.)

## Review 2026-12-09, round 7 (linux-gfx1100, reviewer)

Port Review: cupy-14.2 (`release/14.2.0.amd0`, delta `73aa9ce0d..8783b15e1`: `ee2e70618`, `8783b15e1`). **Round-6 finding 1 is resolved.** I found no code defect. The one finding is the round's lesson. `jargon.py --port cupy-14.2`: clean. `check.py commits`: ok. Titles are 70 and 63 characters, the bodies say "Authored with Claude.", the Test Plans are fenced and there is no trailer. Checked with no finding:
- The C++20 option is scoped to `runtime.is_hip and _hipcc_include_probe() is None` only. CUDA short-circuits on `is_hip`. With the probe working, `Generated()` gives `nvcc` and `('-DCUPY_JIT_MODE', '--std=c++17', '-DCUB_DISABLE_BF16_SUPPORT')` as before. `assemble_cupy_compiler_options` keeps the caller's `--std=` (`use_default_std`). The probe is `functools.cache`d.
- If hipcc is missing entirely, the probe returns None and jit now uses hiprtc instead of failing.
- On Windows, a failing probe now makes jit raise the same `_get_hiprtc_include_options` error that every other hiprtc kernel already raises there.
- `<utility>` is reached only in `CUPY_JIT_MODE` without `CUPY_JIT_NVCC`. On HIP that means the hiprtc jit path, since the hipcc jit path maps `STD` to thrust. It is harmless on hiprtc with GCC 14's libstdc++ too (measured below).
- The cub/thrust exception: `_include_cub` and the thrust wrapper set `'nvcc'` after `__init__`, so those kernels still raise the clear "install g++ or gcc-c++" error.
- The three test skips check `is_hip` first, and both module-level `pytestmark`s have `pytest` imported. The `install.rst` sentence is accurate.

Evidence: a copy of the porter's round-7 in-place tree at `8783b15e1` (clean, `HEAD == origin`), run with the round-7 job venv (`rocm[libraries,devel]==10.2.0`). The run used the RX 7900 (gfx1100, `HIP_VISIBLE_DEVICES=3`), `ulimit -c 0`, an empty `CUPY_CACHE_DIR` per run and `-n 6`. The probe was forced to fail by a pytest plugin outside the tree (scripts `agent_space/rv7/`).

| run | probe works | probe forced off |
|---|---|---|
| `tests/cupyx_tests/jit_tests` | 136 passed, 3 failed (known wave32 `TestCubWarpReduce`), 20 skipped, 19 xfailed | 64 passed, 113 skipped, 1 xfailed |
| `core_tests/test_cub_reduction.py` | 25 passed | 25 skipped |
| signal `-k "Gammatone or Prominence or PeakWidths"` | not run | 35 passed |
| direct (`t.py`): jit rawkernel with `atomic_add`, `gammatone`, `peak_prominences`, a `jit.cub.WarpReduce` kernel | nvcc / c++17; all four run (cub sum 32) | nvrtc / c++20; first three run with the same results, cub raises the hipcc include-directory RuntimeError |

These counts match the porter's.

### Finding 1: the round's lesson attributes the `std::tuple` assignment failure to libc++ and hiprtc; it is neither

`## Lesson for cuda-to-rocm: libc++ under hiprtc needs C++20 for std::tuple in device code` says libc++ marks `tuple::operator=` constexpr only from C++20. It also says "Code that worked with hipcc and libstdc++ can hit both the first time it is compiled with hiprtc". The `<utility>`/`std::pair` half is right: it is libc++-specific. The tuple half is not, because libstdc++ behaves the same way, under hipcc as well as hiprtc. Measured:
- **hipcc, libstdc++, C++17.** A five-line `__global__` that assigns a `std::tuple<int,int>` (`agent_space/rv7/tup/t.hip`) was compiled with `hipcc --offload-arch=gfx1100 --std=c++17` (TheRock 10.2 devel hipcc, GCC 14 libstdc++). It fails with `error: no viable overloaded '='`. With `--std=c++20` it builds.
- **hiprtc, libstdc++, C++17.** With the probe working, I forced jit to hiprtc in C++17 (plugin `rv7_hiprtc_libstdcxx.py`). `jit_tests/test_raw.py` gave 58 passed and 1 failed (`test_shape_strides`). The error was `no viable overloaded '='`, with candidates `call to __host__ function from __global__ function` at `/usr/include/c++/14/tuple:1909..1942`. The pair tests passed.

CuPy's hipcc jit path worked because `CUPY_JIT_NVCC` maps `STD` to rocThrust's host-device `thrust::tuple` (the porter's own round-7 analysis says so), not because of libstdc++ or hipcc. As written, the lesson would steer a reader with libstdc++ or hipcc away from the cause.

Fix (notes only; no fork change, the head stays `8783b15e1`):
- Retitle and reword the lesson. In clang HIP, device code that assigns a `std::tuple` needs C++20 with libstdc++ and libc++ alike, under hipcc or hiprtc, because both libraries make `tuple::operator=` constexpr (implicitly host-device) only from C++20.
- Keep the libc++-only `<utility>` point.
- Replace the last sentence. Code that worked because it used a host-device tuple (thrust/rocThrust, libcu++) hits this when it is switched to `std::tuple`.

The code comment in `cupyx/jit/_compile.py` and the `ee2e70618` body describe the no-compiler path, where hiprtc does use libc++. They stay accurate.

### Recommendation
**Request Changes** (finding 1, notes only). The fork delta `73aa9ce0d..8783b15e1` needs no change. The next review can be limited to the lesson text at the same head.

## CUDA no-regression compile at 8783b15e (job-local nvcc 12.8, 2026-12-08)

Evidence job on linux-gfx950 (mi355 host, no NVIDIA GPU), not a pipeline role: no lock, stage or platform state touched. **Result: no CUDA regression at the head, so no fix is proposed.** Configure, compile and link succeed on both trees. The module summary, every compile and link line, and the warnings are the same (warnings differ only in line numbers). The prebuilt device code is identical, and so are the NVRTC cubins for cupyx.jit kernels, the path round 7 changed.

### Toolchain and trees

- The host's CUDA 12.8 toolkit at `/usr/local/cuda-12.8` (`nvcc --version`: release 12.8, V12.8.93); nothing was installed or extracted. Host compiler GCC 13.3.0 (Ubuntu 24.04).
- Build venv `<job>/cx/bv`: `/usr/bin/python3.11 -m venv`, Python 3.11, pip 24.0, `numpy==2.0.2 Cython==3.2.4 setuptools==84.2.1`, wheel 0.48.0. No cuDNN, NCCL, cuTENSOR or cuSPARSELt (optional; both trees configure them as No).
- Head: `git clone --recurse-submodules -b release/14.2.0.amd0 https://github.com/ROCm/cupy.git head`, checked out at `8783b15e1` (38 commits over the tag). Baseline: `git clone --recurse-submodules -b mirror-v14.2 https://github.com/ROCm/cupy.git base` at `dc1552a32`. Submodule pins are identical (cccl `4ee3a7b00` v3.1.2, dlpack `cd0d5e4ff`, jitify `1a0ca0e83`, xsf `fcbcbc5be`), and so is `pyproject.toml`.
- Delta since the last check (`73aa9ce0d..8783b15e1`): `ee2e70618` (`cupyx/jit/_compile.py`, `carray.cuh`, jit test skips, `install.rst`) and `8783b15e1` (`test_cub_reduction.py` skip).

### Command (same for both trees, run concurrently)

```bash
cd <tree>
env -i HOME=$HOME LANG=C.UTF-8 PATH=/usr/local/cuda-12.8/bin:<venv>/bin:/usr/bin:/bin \
  CUDA_PATH=/usr/local/cuda-12.8 LIBRARY_PATH=/usr/local/cuda-12.8/lib64/stubs LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64 \
  CUPY_NVCC_GENERATE_CODE=arch=compute_80,code=sm_80 CUPY_NUM_BUILD_JOBS=32 \
  <venv>/bin/python -m pip wheel --no-build-isolation --no-deps -v -w <out> .
```

`LIBRARY_PATH` points at the driver stubs so that jitify configures (this host has no driver). Not wrapped in `timeit.sh`.

### Results

| tree | configure | compile | link | wall | wheel | compile + link lines | warning lines |
|---|---|---|---|---|---|---|---|
| base `dc1552a32` | OK | OK | OK | 84 s | `cupy-14.2.0-cp311-cp311-linux_x86_64.whl` (38634578 B) | 62 + 62 | 285 |
| head `8783b15e1` | OK | OK | OK | 84 s | `cupy-14.2.0-cp311-cp311-linux_x86_64.whl` (38652302 B) | 62 + 62 | 285 |

- Module summary (identical): cuda (12080), cusolver, nvtx, cub (300102), jitify (1a0ca0e), random, thrust (300102), dlpack Yes; nccl, cutensor, cusparselt No (the only `error` lines in either log are those three header probes). NVCC options identical: `--generate-code=arch=compute_80,code=sm_80 -Xfatbin=-compress-all -O2 --compiler-options="-fPIC" --expt-relaxed-constexpr --std=c++17 -t2`.
- Compile and link lines: with the source root, temp paths and `CUPY_CACHE_KEY` normalized, all 124 `INFO:compilers` lines are identical.
- Warnings: **no warning is new at the head.** With line numbers masked the sorted warning lines are identical; the only changes are the known `core.pyx` (+1 at 253-270 and 1529) and `core.cpp` (+259, `__pyx_v_is_correct_contiguous` maybe-uninitialized) line shifts from `cd29672b5`.
- Device code: the sm_80 cubins in `cupy/cuda/thrust` and `cupy/cuda/cub` (`cuobjdump -xelf all`) are the same size (10858272 and 13287136 B), and every ELF section is identical except `.strtab` (nvcc module id). `DT_NEEDED` is the same for all 62 `.so` files.
- Wheel contents: the same file list plus `cupy/_core/include/cupy/_hiprtc_libc/assert.h`. METADATA is byte-identical (`Name: cupy`, `Version: 14.2.0`, `Requires-Dist: numpy<2.6,>=2.0` and `cuda-pathfinder==1.*,>=1.3.4`, the `ctk` extra unchanged); no `rocm[...]` requirement, no `cupy/.data`. Non-binary files that differ are the head's edits: `cupy/__init__.py`, `_environment.py`, `_version.py`, `cuda/compiler.py`, `hip_workaround.cuh`, `carray.cuh`, `cupyx/jit/_compile.py` (plus RECORD).
- Version: the built `cupy/_version.py` gives `__version__ == '14.2.0'` on both trees, no local label (`_amd_revision = 0` sits outside it). The wheel name is upstream's source-build name, the same as the baseline's.
- NVRTC check of the round-7 path (no GPU needed): each wheel installed in its own Python 3.11 venv with numpy 2.0.2, run from `/tmp` with only the driver stub as `libcuda.so.1`. `import cupy, cupyx.jit` works (`14.2.0`, `is_hip False`, NVRTC 12.8), so the new module-level `from cupy import _environment` in `cupyx/jit/_compile.py` creates no import cycle. The script (`<job>/cx/tools/nvrtc_check.py`) transpiles five jit kernels with `cupyx.jit._compile.transpile` -- the tuple-using `test_raw.py` kernels round 7 fixed on hiprtc (`multidimensional_array`, `..._with_attr`, `shape_strides`, `gridsize_2D`) plus an `atomic_add` -- and compiles each with `compiler.compile_using_nvrtc` for `-arch=sm_80` (the arch lookup patched to skip the device query), plus a hand kernel that assigns a `STD::tuple` from `carray.cuh` under `-DCUPY_JIT_MODE`. Every kernel reports backend `nvrtc` and options `('-DCUPY_JIT_MODE', '--std=c++17', '-DCUB_DISABLE_BF16_SUPPORT')` on both trees (the C++20 switch does not reach CUDA), and the generated source and the cubin are byte-identical between trees for all six (the `<utility>` include stays inside the HIP guard).
- CUDA-path reading of the delta: the `_compile.py` override is under `runtime.is_hip and ...`, which short-circuits on CUDA before the probe; the `carray.cuh` line is inside `#if defined(__HIPCC_RTC__) || defined(__HIPCC__)`; the test skipifs check `runtime.is_hip` first; `install.rst` is docs.

Not covered: Windows CUDA (MSVC) and CUDA runtime behavior (no NVIDIA GPU here).

## Review 2026-12-09, round 8 (linux-gfx90a, reviewer)

Scope: the reworded round-7 lesson (`## Lesson for cuda-to-rocm: device code that assigns a std::tuple needs C++20 in clang HIP`) at the unchanged head `8783b15e1`. The fork delta `73aa9ce0d..8783b15e1` passed the round-7 code review, and no fork commit has landed since (`head_sha` is still `8783b15e1`). **Round-7 finding 1 is resolved; no new finding.**

Each point of the lesson checked against the measurements:
- Tuple assignment in C++17 fails with libstdc++ and libc++ alike, under hipcc and hiprtc alike. The round-7 review measured hipcc with libstdc++ (gfx1100) and hiprtc with libstdc++ (`test_shape_strides`, `/usr/include/c++/14/tuple`). The porter measured hiprtc with libc++ (`tuple:810..853`). Rechecked here on gfx90a with a three-line `__global__` that assigns a `std::tuple<int,int>` (`agent_space/rv8/t.hip`), using TheRock 10.2 devel hipcc and GCC 14 libstdc++: `--std=c++17` fails with `no viable overloaded '='`, and the candidate note is `call to __host__ function from __global__ function` at `c++/14/tuple:2334`. `--std=c++20` builds. hipcc with `-stdlib=libc++` cannot be tried with this SDK (`'__config_site' file not found`). That does not weaken the lesson, because the libc++ case was measured through hiprtc.
- The cause sentence is accurate. GCC 14's `tuple::operator=` overloads carry `_GLIBCXX20_CONSTEXPR`, and the SDK's libc++ `tuple` (lines 809, 832) carries `_LIBCPP_CONSTEXPR_SINCE_CXX20`. Clang HIP treats constexpr functions as implicitly host-device, so both become device-callable only from C++20.
- The `<utility>` point is libc++-only, and the lesson now says so. libc++'s `<tuple>` includes only `<__fwd/pair.h>` (a declaration), which matches the porter's `implicit instantiation of undefined template 'std::pair<...>'` error. The pair tests passed on hiprtc with libstdc++ in round 7.
- The host-device tuple sentence matches the cause. CuPy's hipcc jit path maps `STD` to rocThrust and the CUDA NVRTC path maps it to libcu++, which is why neither hit the failure.
- The heading names neither libc++ nor hiprtc, and the wording is ASCII with no MOAT tool names, so it is ready for promotion to `libraries.md`.

The porter's round-7 section above still says the two causes are "both libc++". That is a dated round record, and the lesson's reword note and this review correct it, so it is not a finding.

### Recommendation
**Approve.** `review-passed` at `8783b15e1`.

## Release wheels and driver-only gate at 8783b15e1 (primary, 2026-12-09)
Container build at 8783b15e1 (`cupy_build.sh 8783b15e1 48`, `OUT=out-8783b15e1`): six wheels, each with the 1310 bundled rocThrust/rocPRIM/hipCUB headers and their three license files, highest GLIBC_2.17 / GLIBCXX_3.4.21:
- `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp310-cp310-manylinux_2_28_x86_64.whl`: `48edb246fcb2cb247538bf4895ce073bea8804c599cea68f7370be7fe550aed1`
- `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp311-cp311-manylinux_2_28_x86_64.whl`: `3d85ec286641ed1ac7882c72e2d979ff2996ce519af99bf53e0a4f2cd67bb6a2`
- `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp312-cp312-manylinux_2_28_x86_64.whl`: `992427e75a8099c7100e168f8c2994956091acea86fda47db60ceeef1067d3db`
- `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp313-cp313-manylinux_2_28_x86_64.whl`: `6d6d5db32908042110973294c90ef2115b798b5d917db2ad7fc158ad9281acc1`
- `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp314-cp314-manylinux_2_28_x86_64.whl`: `c6d7b7f51342012e1bc9cc2079d71a4cee3d9ae6984e991afcee9033eb74a01a`
- `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp314-cp314t-manylinux_2_28_x86_64.whl`: `904c5f5a9fd04e0982e3eed1b9916c83cd2758f59554138fbb5c10e36aa84b3b`

Gate (`driver_only_cupy.sh` + `cupy_steps.py`, throwaway containers with only /dev/kfd and /dev/dri, MI300X GPU 7), each in default and `CUPY_ACCELERATORS=cub` modes. All ten core steps and the `cupyx.jit` rawkernel pass in every configuration: AlmaLinux 8.10 with no gcc and no glibc headers (cp311); Ubuntu 24.04 the same (cp312); AlmaLinux 8.10 with `rocm[devel]` and no gcc; AlmaLinux 8.10 + gcc-c++; AlmaLinux 8.10 + gcc-c++ with no python3 on PATH. The `<thrust/swap.h>` RawKernel fails everywhere, as under NVRTC on CUDA (section above). Free-threaded: Ubuntu 24.04 with uv's CPython 3.14t (`sys._is_gil_enabled()` False), the cp314t wheel plus `rocm[device-gfx942]==10.2.*`, no compiler: the same results in both modes. Round 6's jit failure is gone.

## Validation 2026-12-09 (linux-gfx942, validator): `8783b15e1`

Host: MI300X (gfx942:sramecc+:xnack-, wave64, 192 GB), `HIP_VISIBLE_DEVICES=6` pinned by the dispatcher, Ubuntu 24.04 (GCC 13). `classify 0847f0d1b 8783b15e1`: `mixed`, so a full run. Fork: fresh `git clone --recurse-submodules -b release/14.2.0.amd0 https://github.com/ROCm/cupy.git` at **`8783b15e1`** (submodule pins identical to the tag).

Environment deviation: the host's root filesystem was full (10 GB free of 3.5 TB, shared by every job) and the 10.2 packages alone take 9.3 GB, so the venv, clone, build, `CUPY_CACHE_DIR`, `AMD_COMGR_CACHE_DIR` and `TMPDIR` lived in `/dev/shm/cupy-val3` (tmpfs, 410 GB free, removed after the run); `projects/cupy-14.2/src` was a symlink to that clone. The venv was a plain `python3.11 -m venv --without-pip` there, driven by the job's pip: `env -u PYTHONPATH "$FLEET_VENV/bin/pip" --python <venv>/bin/python install --no-cache-dir "rocm[libraries,devel]==10.2.0" "rocm-sdk-device-gfx942==10.2.0" numpy==2.0.2 Cython==3.2.4 scipy==1.17.1 pytest==7.3.2 pytest-xdist==3.3.1 pytest-timeout==2.4.0 hypothesis==6.56.4 setuptools==84.2.1 attrs==26.1.0 mpmath wheel --extra-index-url https://stable.repo.amd.com/rocm/whl-next/`, then `rocm-sdk init` (CPython 3.11.17). The first install ran with the job's `PYTHONPATH` (which carries attrs) still set, so pip skipped attrs; the nested pytester sessions of `testing_tests` then failed with `No module named 'attr'` (as in round 7), and that target was rerun after the reinstall.

### Development build

```bash
export ROCM_HOME=<venv>/lib/python3.11/site-packages/_rocm_sdk_devel PATH=<venv>/bin:$ROCM_HOME/bin:/usr/bin:/bin
export CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx942 CUPY_NUM_BUILD_JOBS=64
utils/timeit.sh cupy-14.2 compile -- bash -c "cd <clone> && python setup.py build_ext --inplace -v"
```

EXIT 0. `cupy/.data/` has `_rocm_sdk.json` and `rocm/`.

### Full test suite at `8783b15e1` versus the gfx942 validation at `0847f0d1b`

The same 53 targets (every subdirectory of `tests/cupy_tests`, `tests/cupyx_tests` and `cupyx_tests/scipy_tests`, plus each top-level `test_*.py`), each its own pytest process, one at a time, nothing else on the GPU:

```bash
ulimit -c 0
export CUPY_TEST_GPU_LIMIT=1 CUPY_TEST_FULL_COMBINATION=0 GPU_MAX_HW_QUEUES=1 CUPY_CACHE_DIR=<fresh per target> PYTHONPATH=<clone>
cd <clone> && timeout --signal INT --kill-after 60 7200 python -m pytest -n 12 -rfEX --timeout 600 -p no:cacheprovider -q --junitxml=<out>.xml tests/<target>
```

Two targets hit this host's multi-process stall (workers at 100 % CPU, no I/O, GPU idle, pytest-timeout not firing) and were interrupted by hand: `ndimage_tests` at 88 % (0 failures so far; rerun alone: 23546 passed, 0 failed, 533 s) and `math_tests` at 99 % (rerun stalled the same way in its last two tests, the compile-bound `TestUfuncSlow::test_casting_out[unsafe]` and `test_casting_dtype_unsafe_ignore_warnings`, which the first pass had already recorded; the 8 `TestMatmulAxes` ids neither pass recorded ran with `-n 2`: 8 passed). `testing_tests` was rerun after the attrs fix. One record per test id, worst outcome, the first pass with those three targets replaced by their reruns (math: both passes merged):

| tree | ids | passed | failed | error | skipped | xfail | wall (sum) |
|---|---|---|---|---|---|---|---|
| release 0847f0d1b (gfx942, 2026-12-08) | 108618 | 96060 | 204 | 1 | 7612 | 4741 | 4804 s |
| release 8783b15e1 (this run) | 108619 | 96080 | 201 | 1 | 7596 | 4741 | 5438 s + 2447 s reruns |

- Failures by target: interpolate 141, sparse 40, special 9 (digamma 6, lambertw 1, sici 2), linalg 4 (`TestSVD` rank3/rank4 loop), core 2 (`test_pow_python_scalar_fastpath[3|3.0]`), and one each in binary (`test_bitwise_count`, `HIPRTC_ERROR_COMPILATION`), cuda (`test_pointer_get_memory_type`), math (`TestUfuncSlow::test_casting_dtype_unsafe_ignore_warnings`, the known cold-cache 600 s timeout), random (`TestRandomState::test_methods`) and testing (`TestPackageRequirements::test_installed`), plus the `TestCubHistogram` collection error (reported once per xdist worker, one id). Every one is in the `0847f0d1b` set by target and count.
- Better than the record: sorting 0 (the two `int32_overflow` OOM failures pass with the whole 192 GB card) and math 1 (`test_casting_out[unsafe]` passed in 429 s this time).
- The one extra id is in `math_tests` (junit 10239 ids against 10238 collected; both passes merged), a reporting artifact of the merge, not a new test.
- **No new failure.** Verdict for the suite: same set or better.

### Forced probe failure (`ulimit -c 0`, same environment, `-n 8`)

`cupy._environment._hipcc_include_probe` replaced by `lambda: None` from a pytest plugin outside the tree (`-p noprobe`, `PYTHONPATH=<clone>:<plugin dir>`), so the fork stays clean. Compared per id with the probe-working results of the full suite above:

| run | probe works | probe forced off |
|---|---|---|
| `tests/cupyx_tests/jit_tests` | 139 passed, 20 skipped, 19 xfailed | 64 passed, 113 skipped, 1 xfailed, 0 failed |
| `tests/cupyx_tests/scipy_tests/signal_tests` | 9248 passed, 183 skipped, 317 xfailed | identical per id |
| `core_tests/test_raw.py test_elementwise.py test_reduction.py test_userkernel.py test_ndarray_reduction.py`, `math_tests/test_sumprod.py` (no `-m` filter) | 1316 passed, 321 skipped | 1190 passed, 447 skipped, 0 failed |

- jit: the only changes are 75 passed and 18 xfailed becoming skipped with `hipcc needs a system C++ compiler`, all in `test_cub.py` (5, including the wave64 `TestCubWarpReduce` tests that pass here with the probe) and `test_thrust.py` (100 skips in all). Every other jit test passes through hiprtc.
- slice: the only changes are 112 `TestCubReduction[...block...]` (`CUB block reductions need hipcc and a system C++ compiler`) and 14 `TestRaw` NVCC cases (`hipcc needs a system C++ compiler`), passed then skipped. Every hiprtc test passes with the `-stdlib=libc++` fallback.

### Other gates

- CUDA compile gate: already recorded at `8783b15e` ("CUDA no-regression compile at 8783b15e"); not rerun (no CUDA toolkit on this host).
- `python3 utils/jargon.py --port cupy-14.2`: clean. Docs: `docs/source/install.rst` carries the no-compiler paragraph the round-7 review checked.
- Integrity: `git -C projects/cupy-14.2/src status --porcelain --untracked-files=no` empty at `8783b15e1`.

Verdict for linux-gfx942 (wave64): **pass** at `8783b15e1`.
## Validation 2026-12-09 (linux-gfx1100, validator): `8783b15e1`

Host: Radeon Pro W7800 48GB (gfx1100, wave32), `HIP_VISIBLE_DEVICES=3` pinned by the dispatcher, Ubuntu 24.04. ROCm: TheRock 10.2.0 Python packages installed into the job venv with `$FLEET_VENV/bin/pip install "rocm[libraries,devel]==10.2.0" "rocm-sdk-device-gfx1100==10.2.0" numpy==2.0.2 Cython==3.2.4 scipy==1.17.1 pytest-timeout==2.4.0 setuptools==84.2.1 --extra-index-url https://stable.repo.amd.com/rocm/whl-next/`, then `rocm-sdk init` (runtime 71726434); Python 3.11.17, pytest 7.3.2, pytest-xdist 3.3.1, hypothesis 6.56.4 (attrs and mpmath present). Fork: fresh `git clone --recurse-submodules -b release/14.2.0.amd0 https://github.com/ROCm/cupy.git projects/cupy-14.2/src` at **`8783b15e1`** (submodule pins as at the tag). `classify 0847f0d1b 8783b15e1`: `mixed`, not arch-independent (rounds 6 and 7: `_environment.py`, `compiler.py`, `_cub_reduction.pyx`, `carray.cuh`, the hiprtc `assert.h`, `cupyx/jit/_compile.py`, tests, docs), so a full run.

### Development build

The same command as the 2026-12-08 gfx1100 validation (`ROCM_HOME=<job venv>/_rocm_sdk_devel`, `CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx1100 CUPY_NUM_BUILD_JOBS=16`, `python setup.py build_ext --inplace -v`, under `utils/timeit.sh cupy-14.2 compile`): EXIT 0. The first attempt was stopped by the harness's background time limit while the host was at load 55 from other jobs (not the port); the rerun reused the finished objects and completed (1539 s, `cupy_thrust.cu` alone about 25 min under that load). Smoke after the build, `CUPY_ACCELERATORS=cub`: float64 sum of 1000003 elements matches NumPy, `cp.sort`, `cp.histogram`, CUB and Thrust modules load.

### Full suite at `8783b15e1` versus the gfx1100 validation at `0847f0d1b`

The same 53 targets, one at a time, one tree, `-n 6`, junit compared per id with the 2026-12-08 run's files (still on this host):

```bash
ulimit -c 0
export CUPY_TEST_GPU_LIMIT=1 CUPY_TEST_FULL_COMBINATION=0 GPU_MAX_HW_QUEUES=1 CUPY_CACHE_DIR=<fresh> PYTHONPATH=<tree>
cd <tree> && timeout --signal INT --kill-after 60 14400 python -m pytest -n 6 -rfEX --timeout 600 -p no:cacheprovider -q --junitxml=<out>.xml <target>
```

| tree | ids | passed | failed | error | skipped | xfail | wall (sum) |
|---|---|---|---|---|---|---|---|
| release 0847f0d1b (2026-12-08) | 108618 | 96071 | 206 | 1 | 7600 | 4740 | |
| release 8783b15e1 (this run) | 108618 | 96072 | 206 | 1 | 7599 | 4740 | 6996 s |

- Same id set. **0 new failures; the 207 failures (206 plus the `TestCubHistogram` collection error) are identical**, and the per-target rc is identical for all 53 targets: interpolate 141, sparse 41, special 9, linalg 4, jit 3 (the wave32 `TestCubWarpReduce`), core 2, and one each in binary, cuda, math, random, sorting, statistics, testing.
- The only outcome changes are 3 memory-dependent self-skips in `sparse_tests/test_sparse_int64_indices.py` (2 skipped then and pass now, 1 the other way).
- No stall with one tree, `-n 6` and `GPU_MAX_HW_QUEUES=1`.

### Probe forced to fail (no-compiler code path)

A pytest plugin outside the tree (`-p v3_noprobe` on `PYTHONPATH`: `cupy._environment._hipcc_include_probe = lambda: None`), nothing uncommitted in the fork, an empty `CUPY_CACHE_DIR` per run, the same environment and `-n 6` (no `-m` filter, so slow tests are included). Compared per id with the probe-working full suite above:

| run | probe works | probe forced off |
|---|---|---|
| `tests/cupyx_tests/jit_tests` | 136 passed, 3 failed (wave32 `TestCubWarpReduce`), 20 skipped, 19 xfailed | 64 passed, 113 skipped, 1 xfailed |
| `core_tests/test_raw.py test_elementwise.py test_reduction.py test_userkernel.py test_ndarray_reduction.py`, `math_tests/test_sumprod.py` | 1315 passed, 322 skipped | 1189 passed, 448 skipped |
| `core_tests/test_cub_reduction.py` | 25 passed | 25 skipped |
| `tests/cupyx_tests/scipy_tests/signal_tests` | 9248 passed, 183 skipped, 317 xfailed | identical per id |

- **0 failures with the probe forced off.** Every outcome change is a skip carrying the hipcc reason: jit 93 (`test_thrust` 70 passed + 18 xfailed, `test_cub` 2 passed + 3 failed, all `hipcc needs a system C++ compiler`); the slice 126 (72 `test_ndarray_reduction` + 40 `test_sumprod` `TestCubReduction[block]`, `CUB block reductions need hipcc and a system C++ compiler`, and 14 `test_raw` NVCC-backend cases, `hipcc needs a system C++ compiler`); `test_cub_reduction.py` 25. Every other test, the hiprtc ones, passes in both modes. The jit counts are the round-7 porter's and reviewer's; the slice changes are round 6's.
- Direct check (`direct.py`, fresh cache): probe working, a `jit.rawkernel` with `atomic_add` gives 256, `gammatone(440, 'iir', fs=16000)` gives b0 1.31495e-06 and a1 -7.65646, a `jit.cub.WarpReduce` sum gives 32; probe forced off, the first two give the same values through hiprtc and the `WarpReduce` kernel raises `RuntimeError: Could not find the default include directories of hipcc. hipcc needs the system C/C++ headers (install g++ or gcc-c++).`

### Other gates

- CUDA compile gate: already recorded at `8783b15e` ("CUDA no-regression compile at 8783b15e" above); not rerun (no CUDA toolkit here).
- `python3 utils/jargon.py --port cupy-14.2`: clean (after `git branch -f mirror-v14.2 origin/mirror-v14.2` in the clone). Docs: `docs/source/install.rst` gains the no-compiler paragraph (what falls back, what needs `g++`/`gcc-c++`).
- Integrity: `git -C projects/cupy-14.2/src status --porcelain` shows only untracked build output at `8783b15e1`.
- No wheel built here: the dispatch scoped this run to the in-place build, and the primary runs the no-compiler containers on the release wheels.

Verdict for linux-gfx1100 (wave32): **pass** at `8783b15e1`. Same failure set as `0847f0d1b`; with the probe forced to fail, the hiprtc tests pass and only the hipcc-only cases skip.

Surface (primary, 2026-12-09): `release:linux wheels cp310-cp314 manylinux_2_28` covered by the container wheels at 8783b15e1 (cp310-cp314 and cp314t, section above) and `validation:cuda-linux-nvcc-no-regression` by the nvcc checks at 73aa9ce0d and 8783b15e1. Still owed: the Windows items (release-tools Windows config, win_amd64 wheels, the Windows test stages, the Windows CUDA compile), for the laptop.

## Porter 2026-12-14/15 (windows-gfx1151, porter): Windows release-tools config and the win_amd64 release wheels

Entered from `review-passed` with `set-state cupy-14.2 windows-gfx1151 porting`. No fork change: `head_sha` stays `8783b15e1`, so nothing is advanced and no arch's evidence moves. The change is to the cupy-release-tools patch only, recorded in `notes-release-tools.md` (section "Windows", and the regenerated patch block; the Linux part of the patch is byte-identical). Round trip: the patch block extracted from the notes and `git apply`'d to a fresh `v14.2.0` clone is `diff -r` identical to the build clone. `ruff@0.14.9 check` clean on `dist.py dist_config.py dist_utils.py native_build.py`; strict `mypy` (repository config) reports only the 4 `os.getuid`/`os.getgid` errors the unpatched tag also reports on Windows.

Host: the gfx1151 laptop (Windows 11), VS 2022 Build Tools x64 Native Tools environment, python.org CPython 3.10-3.14, a build venv per Python with `rocm[libraries,devel]==10.2.0` (HIP runtime and headers 7.17.26434, `HIP_VERSION` 71726434; the HIP check in `_check_windows_environment` passed) plus `-r builder/requirements.cupy-build.txt setuptools==84.2.1 build wheel tomli tomli_w`. Source: fresh recursive clone of `release/14.2.0.amd0` at `8783b15e1`. Command per Python (scripts `D:/Develop/winbuild/cupy_rel.bat`, `cupy_rel_all.sh`, `cupy_check.sh`; logs `D:/Develop/winbuild/cupy/logs/`):

```bat
set CUPY_NUM_BUILD_JOBS=16
python dist.py --action build --target wheel-win --cuda rocm-sdk --python 3.1X --source <clone> --output <dir>
```

Two environment notes, neither a patch change: Python 3.10's venv ships setuptools 65.5, which rejects CuPy's `project.license` (`invalid pyproject.toml config`), so the venv pins setuptools 84.2.1 as on Linux; and upstream's `build_windows` clean-up fails on the read-only `.git` pack files of the source copy (its own logged TODO), so `%TMP%\cupy-dist-*` is deleted after each wheel. Each wheel took 69-71 min (4126-4219 s), one at a time; build venvs, source and release-tools clones and temporary trees are deleted.

Release wheels (`D:/Develop/release-assets/cupy-14.2/win/` with `SHA256SUMS`):
- `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp310-cp310-win_amd64.whl`: `a9373f28c37c2a6c4fc1dc10d665b9a35abd00f6c7cc06d9ae52aa6b0e5db137`
- `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp311-cp311-win_amd64.whl`: `1f13995dd752988a69687dd2a54054b261e1771f2ab513825d9b961fb9d159eb`
- `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp312-cp312-win_amd64.whl`: `c06152411435829a857829a5f2d75ebb5e79f75306368014b5191596ff4ee529`
- `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp313-cp313-win_amd64.whl`: `316fd4ea01edf7f5475b7462e19b5ab4c5b211e6d423c51703a8cab159d91467`
- `cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp314-cp314-win_amd64.whl`: `001ea9841ce729b77d17a56477f2a661b62b7f25e8a31df5674f507685bcf727`

Checks, the same for all five (26.5-26.8 MB, 3749 files): METADATA `Name: cupy-rocm-10-2`, `Version: 14.2.0+rocm10.2.amd0`, `Requires-Dist: numpy<2.6,>=2.0`, `Requires-Dist: rocm[libraries]<10.3,>=10.2` (as on Linux); WHEEL `Tag: cp31X-cp31X-win_amd64`; the wheel's `cupy/_version.py` `'14.2.0+rocm10.2.amd0'`, `_amd_revision = 0`; `_rocm_sdk.json` `{"version": "10.2.0"}`; `_wheel.json` `{"cuda": "rocm-10.2", "packaging": "pip"}`; `cupy/.data/rocm` 1313 files (rocThrust/rocPRIM/hipCUB headers plus the three license files, the Linux count); no `.dll` of any kind inside; 60 `.pyd`, of which `cub`, `thrust` and `random/_generator_api` carry device code, each one CCOB-compressed bundle with 22 images for the 22 Windows targets, `scan_offload.py` `RESULT OK 0`. Smoke per wheel in a fresh venv of the matching Python with the documented install line (`pip install <wheel> "rocm[device-gfx1151]==10.2.*" --extra-index-url https://stable.repo.amd.com/rocm/whl-next/`; no devel installed, no `rocm-sdk init`, no ROCm variables), `ulimit -c 0`: `import cupy; cupy.arange(1000).sum()` gives 499500, `cupy.__version__` `14.2.0+rocm10.2.amd0`, device `gfx1151`.

Not done here (the validator's): the windows-gfx1151 validation and the Windows test stages (`test:windows Ruling-3 stages ii-iv`), and the Windows CUDA no-regression compile (`validation:cuda-windows-no-regression`), both still owed in `surface.json`.

## Review 2026-12-15, Windows release-tools delta (windows-gfx1151, reviewer)

Scope: the Windows part of the cupy-release-tools patch in `notes-release-tools.md` (section "Windows" and the regenerated patch block), the five win_amd64 release wheels, and this round's notes. No fork change (`head_sha` `8783b15e1` unchanged). Method: the patch block extracted from `notes-release-tools.md` at `89aa692a` and from the previous version at `545fa018`, `git apply` to a fresh `git clone -b v14.2.0 https://github.com/cupy/cupy-release-tools.git` (`61a014b`): applies cleanly; `diff` of old and new patch removes only `index` and hunk-header lines, so the reviewed Linux part is byte-identical. `py_compile` of `dist.py dist_config.py dist_utils.py native_build.py` clean; `check_version` of the Windows entry accepts 71726434 and refuses 69999999 and 80000000. No GPU work and no builds.

Verified, no finding: `_check_windows_environment` still runs the Python check first, then for `kind == 'rocm'` loads `<root>/bin/amdhip64_7.dll` by full path (so its dependencies resolve from that directory, not System32) and compares `hipRuntimeGetVersion` with the root's `HIP_VERSION` (MAJOR*10000000 + MINOR*100000 + PATCH, the header's own formula) in major and minor; clr's `hipRuntimeGetVersion` uses `HIP_INIT_API_NO_RETURN` and returns the compile-time `HIP_VERSION`, so the check also works on a build host with no AMD GPU. `HCC_AMDGPU_TARGET` falls back to `dist_amdgpu_targets` of `share/therock/dist_info.json`; all five build logs print the 22 Windows targets from it. CUDA configs (`12.x`, `13.x`) take the unchanged path: `cudart_lib` lookup, optional-library extraction and `setup_cuda_opt_lib.py` under `kind == 'cuda'`, `generate_wheel_metadata(preloads, cuda_version, ...)`, `local_version` None and `rocm_env` empty. `builder/agent.py` splits `--env` on the first `=` only. Wheels: `sha256sum -c SHA256SUMS` OK for all five; METADATA, WHEEL tag, `cupy/_version.py`, `_wheel.json`, 3749 files and no DLL confirmed in all five, including cp310 (whose checks have no `check310.log`; its `scan310.log` and `smoke310.log` exist). WHEEL `Generator: setuptools (84.2.1)` in all five, which matches the documented pin. The build logs show the `.git` pack-file clean-up failure (`[WinError 5] Access is denied ... .git\modules\third_party\cccl\objects\pack\*.idx`) from upstream's TODO block in `build_windows`, as the notes say. The documented environment (x64 Native Tools, `rocm-sdk init`, `CUDA_PATH`/`ROCM_HOME`/`ROCM_PATH`/`HIP_PATH` unset, `CUPY_NUM_BUILD_JOBS=16`) matches `D:/Develop/winbuild/cupy_rel.bat` and `cupy_rel_all.sh`.

Findings:

1. (non-blocking) `notes-release-tools.md:494` with `:672-674`: the Windows wheels reuse `WHEEL_LONG_DESCRIPTION_ROCM_SDK`, whose install line names `rocm[device-gfx942]`. gfx942 is not one of the 22 Windows targets, and the index has no Windows device package for it (`stable.repo.amd.com/rocm/whl-next/rocm-sdk-device-gfx942/` lists only `rocm_sdk_device_gfx942-10.2.0-py3-none-linux_x86_64.whl`; gfx1151 has `win_amd64` and `linux_x86_64`). The text says to replace `gfx942`, so the line is correct when followed, but a Windows user who pastes it verbatim gets a resolver failure. It is in the METADATA of the five built wheels, so it does not block them (fixing it means rebuilding all five). The release notes' Windows install line should name a Windows target (for example gfx1151 or gfx1100), and the next rebuild of the patch should give the Windows entry its own example target.

Verdict: review-passed. No blocking finding.

## Validation 2026-12-15 (windows-gfx1151, validator): `8783b15e1`, partial

Host: the gfx1151 laptop (Radeon 8060S, wave32, 112 GB visible), Windows 11. Head `8783b15e1` unchanged (no fork change). Verdict: **not recorded as completed.** The CUDA Windows gate passed and the suite ran on the release wheel with no regression, but 17 of the 301 test files (the compile-bound ones) did not fit the time budget, so the platform state is left as it was and the stages stay owed in `surface.json`.

### Install, the documented way

`py -3.12 -m venv D:/Develop/cupy-wintest/venv312`; `pip install "D:/Develop/release-assets/cupy-14.2/win/cupy_rocm_10_2-14.2.0+rocm10.2.amd0-cp312-cp312-win_amd64.whl" "rocm[device-gfx1151]==10.2.*" numpy==2.0.2 scipy==1.17.1 pytest==7.3.2 pytest-timeout==2.4.0 hypothesis==6.56.4 attrs mpmath --extra-index-url https://stable.repo.amd.com/rocm/whl-next/` (no devel package, no `rocm-sdk init`, no ROCm variables; setuptools 84.2.1 and Cython 3.2.4 added later for `tests/install_tests`). Smoke: `cupy.__version__` `14.2.0+rocm10.2.amd0`, `gcnArchName` `gfx1151`, `cupy.arange(1000).sum()` 499500. The wheel's cp310, cp311, cp313, cp314 siblings were smoke-tested by the porter (2026-12-14); only cp312 ran the suite here.

Tests ran from a copy of the fork's `tests/`, `examples/`, `install/` and `pyproject.toml` in `D:/Develop/cupy-wintest/suite` (not the source tree, so the installed wheel is what imports).

### Test command

One pytest process per file, one at a time, no xdist, `ulimit -c 0`, TEMP/TMP under D:/Develop, driver `D:/Develop/cupy-wintest/drive.py` (logs and junit in `D:/Develop/cupy-wintest/val`, one `.log` and `.xml` per file, `progress.tsv`):

```
CUPY_TEST_GPU_LIMIT=1 CUPY_GPU_MEMORY_LIMIT=2147483648 CUPY_TEST_FULL_COMBINATION=0 PYTHONIOENCODING=utf-8
python -m pytest -p no:cacheprovider -q -rfEX --timeout 1200 -m "not slow and not multi_gpu" --junitxml=<out> <file>
```

Files ordered by the dev line's recorded duration, shortest first (stages ii and iii interleaved, the texture file first, `ndimage_tests/test_interpolation.py` last). A file whose summary line printed and which then did not exit for 120 s would have been killed by the driver; none needed it.

Laptop-safety measures and deselections:
- `CUPY_GPU_MEMORY_LIMIT=2147483648` caps CuPy's pool at 2 GiB (the dev line used 25 percent of the card). Its only visible effect: `test_numpy_interop.py::TestAsnumpy::test_asnumpy_blocking[True|False]` allocate `4*128Mi` float64 = 4 GiB and fail with the pool's out-of-memory error. Those two are the laptop-safety deselections in effect; and `cuda_tests/test_memory.py::test_get_limit` fails because it expects no limit.
- `-m "not slow and not multi_gpu"` excludes every test marked `slow` (the ones with 2**31/2**32-element, 4-17 GiB or repeat designs: `core_tests/test_carray.py`, `test_core.py` 4 GiB, `sparse_tests` int64 slow cases, `ndimage` int32-overflow cases, `test_pinned_array.py` 2 GiB pinned) and `multi_gpu`. No test was deselected by name.
- `cuda_tests/test_texture.py` skips itself at module level (`HIP texture support is not yet ready`): 1 skipped. `ndimage_tests/test_interpolation.py`, the file with the only texture-backed class (skipped on HIP), is one of the 17 files not run.
- No stress or repeat loop was read in any selected file; no GPU hang, TDR or bugcheck occurred.

### Results (junit, one record per test id)

| stage | files run | note |
|---|---|---|
| ii (non-texture suites) | 216 of 229 | |
| iii (deferred cupyx suites) | 67 of 71 | |
| iv (texture) | 1 of 2 | `test_texture.py` 1 skipped; `ndimage_tests/test_interpolation.py` not run |
| other | `tests/install_tests` + `tests/import_tests` 12 passed 2 skipped; `tests/example_tests` 6 passed 5 skipped (kmeans, gmm need scikit-learn) | `typing_tests` not run (no mypy) |

Totals over everything run: **59192 passed, 214 failed, 9190 skipped (68596 ids)**, including the rerun records below. Files not run (17, none started or interrupted, listed by the dev line's duration of 313-3328 s): `core_tests/fusion_tests/{test_array,test_routines,test_ufunc}.py`, `core_tests/test_ndarray_{adv_indexing,copy_and_view,elementwise_op,reduction}.py`, `functional_tests/test_vectorize.py`, `math_tests/{test_arithmetic,test_misc,test_sumprod}.py`, `random_tests/test_distributions.py`, `sorting_tests/test_search.py`, `ndimage_tests/{test_filters,test_morphology,test_interpolation}.py`, `signal_tests/test_signaltools.py`.

Reruns that supersede first-pass records (harness, not code): `tests/install_tests` collected nothing until the venv had setuptools (the builder imports `distutils`) and `install/` was beside the tests: 12 passed 2 skipped after; `tests/example_tests` failed on a missing `examples/` directory, passed after copying it; `test_raw.py::test_load_hsaco[...]` x3, see below.

### Classification of the 214 failures

Compared per test id with the dev line's Windows record at `a6e01258f` (254 failures, 243 identical to the Linux upstream base) and with the Linux records of this line (gfx942 and gfx1100 at this head, same targets and counts):

- Identical on Linux at this head (202): interpolate 141 (`TestInterp1D` 105, `TestCubicSpline` 14, `TestNdBSpline` 21, `test_rgi` 1), sparse 41 (`TestSpsolveTriangular` 24, LOBPCG 1, `test_sparray` 11, int64 5), special 9 (digamma 6, lambertw 1, sici/shichi 2), `TestSVD` 4, wave32 `TestCubWarpReduce` 3 (gfx1100 has the same 3), `binary_tests` `TestElementwise` 1, `cuda_tests/test_runtime` `test_pointer_get_memory_type` 1, `random_tests` `TestRandomState` 1, and the `TestCubHistogram` collection error 1.
- Windows-specific, root-caused (9), the dev line's findings, reproduced here: seven double `nan("")` tests (`jit_tests/test_raw` `test_nan`, `special_tests` `test_zeta` x3 and `test_zetac` x1, `test_waveforms` sawtooth and square) from the `_WIN32` branch of `double nan(const char*)` in the SDK's `__clang_hip_math.h` (a shift of an int `0xFFF` by 51, undefined) -- a TheRock/clang header defect, not the port; `cuda_tests/test_memory.py::test_managed_memory_madvise_basic` (`hipErrorInvalidValue` from the managed-memory advise call on this APU runtime); `test_get_limit` (artifact of the memory cap, as above).
- New against the dev line's record, all environment (4 ids): `test_numpy_interop` `test_asnumpy_blocking` x2 (4 GiB against the 2 GiB cap, above); `lib_tests/test_polynomial.py` `test_poly1d_arithmetic[power, python_scalar, python_scalar]` x1: NumPy 2.0.2 on Windows returns `int32` for `numpy.power(5, 5)` (checked without CuPy: `np.power(5,5).dtype` is int32 on 2.0.2 and int64 on 2.5.4, which the dev line ran), so the test's dtype comparison sees int64 from CuPy against int32 from NumPy; Linux numpy 2.0.2 does not do this.
- Rerun, not a failure: `core_tests/test_raw.py::TestRaw::test_load_hsaco[NVCC|NVRTC (no-jitify)|NVRTC (in-memory cache, no-jitify)]` x3 failed with `hipErrorInvalidImage` when run with no environment. The fixture builds its hsaco with a bare `hipcc -v` (no `--offload-arch`) and TheRock's Windows hipcc then targets its default, not gfx1151. This is the recorded TheRock deferral `therock-core-hipcc-no-device-lib` / `therock-hipcc-arch-detect-needs-python3` family (the fixture, not CuPy's runtime paths, which pass the arch). With `HCC_AMDGPU_TARGET=gfx1151` the same 3 pass (`3 passed, 4 skipped`). The records in the totals above are the passing rerun.
- Failures from the dev line's list that now pass (improvements): `test_rfft_input_alignment` float32 x6, `TestChirp` complex x8, `test_ufunc_dispatch[wofz]`.

No new failure that is a Windows-only code fault. 0 TDR, hang or bugcheck; no teardown hang.

### CUDA Windows no-regression (`validation:cuda-windows-no-regression`)

Compile and link only, no NVIDIA GPU. Toolchain: `C:/Users/jdaily/cuda-win/cuda128/Library` (nvcc 12.8, conda-forge), MSVC 14.44.35207, CPython 3.13 venv `C:/Users/jdaily/cupy-work/cudavenv` (Cython 3.2.9, numpy 2.5.4, setuptools 84.2.1), `source agent_space/cupy_cuda_env.sh` (`CUPY_NVCC_GENERATE_CODE=arch=compute_90,code=sm_90`, `CUPY_LIBRARY_PATH`, `CUPY_NUM_BUILD_JOBS=8`, no HIP variables). Two clones under `D:/Develop/cupy-wintest` (`cuda-base` at `dc1552a32`, the tag; `cuda-head` at `8783b15e1`, submodules initialized), each built under `utils/timeit.sh cupy-14.2 cuda-compile`:

```
python -m pip wheel -v --no-build-isolation --no-deps -w <out> .
```

- Base: configure, compile and link rc=0, 229 s. Head: rc=0, 222 s. Same module summary (cuda 12080, cusolver, cub 300102, jitify, random, thrust 300102, dlpack Yes; nccl, nvtx No).
- All 127 compile and link lines (`INFO:compilers`, the 5 `nvcc` commands, MSVC) identical after normalising the tree path, temp names and `CUPY_CACHE_KEY` (`diff` empty); 1663 warning lines in each log.
- Wheel contents: the same 2434 files plus `cupy/_core/include/cupy/_hiprtc_libc/assert.h` at the head; METADATA identical (`Name: cupy`, `Version: 14.2.0`, no `rocm` requirement). The `.pyd` and `.cuh` differ as expected (`CUPY_CACHE_KEY` and the head's `carray.cuh` / `hip_workaround.cuh` / `compiler.py` / `_environment.py` / `_compile.py` edits). Device-code comparison and the NVRTC kernel check at this head are the Linux job's (section "CUDA no-regression compile at 8783b15e").
- **Result: no CUDA regression on Windows.**

### Other gates

`python3 utils/jargon.py --port cupy-14.2`: clean. Docs: `docs/source/install.rst` carries the Windows ROCm build section and the wheel install text checked by the earlier reviews. Integrity: `git -C projects/cupy-14.2/src status --porcelain --untracked-files=no` empty at `8783b15e1`. Scratch (`D:/Develop/cupy-wintest`) holds the venv, suite copy, CUDA clones and logs; the release wheels in `D:/Develop/release-assets/cupy-14.2/win/` were not touched.

Still owed on windows-gfx1151: the 17 files above (about 6 h of the dev line's cold timings, 1.5 h at the 3-hour budget used here). Re-run with `python D:/Develop/cupy-wintest/drive.py` (it skips files with a `.done` marker) and compare with `D:/Develop/cupy-wintest/cmp.py`.

## Ruling 2026-12-15: Windows wheels' long-description example

The five Windows wheels built at 8783b15e1 carry the shared ROCm long description, whose example install line names `rocm[device-gfx942]`; ROCm 10.2 has no Windows gfx942 device package. jeff ruled (2026-12-15) to ship the five wheels as built. The release notes' Windows install line names `rocm[device-gfx1151]` with the same "replace with your GPU" wording, and the release-tools patch gives the Windows config its own example target at the next rebuild (a new ROCm or a patch release).

### Validation 2026-12-16 (windows-gfx1151, validator): the remaining 17 files, final totals

The coordinator's driver run finished the 17 files left above; the laptop slept on and off and lost Wi-Fi during it. Two files were killed by the driver's wall clock (`ndimage_tests/test_interpolation.py` at 7219 s and `test_filters.py` at 62453 s of wall time, no junit written, logs kept in `D:/Develop/cupy-wintest/val-killed`). No log carries a 719, device-lost, hipErrorLaunchFailure or hipErrorLost message. Each of the two was rerun once with the same harness (`drive.py`, same environment, 2 GiB cap, one process, `ulimit -c 0`): `test_interpolation.py` 4624 passed, 392 skipped, 3 deselected, 68 xfailed (1245 s) and `test_filters.py` 7979 passed, 1032 skipped, 18 xfailed (2459 s), both rc=0. No other file was killed or timed out.

All 301 files have a record. Final totals over the cp312 release wheel (NumPy 2.0.2), one record per id:

| stage | files | passed | failed | skipped |
|---|---|---|---|---|
| ii | 229 | 48144 | 253 | 7760 |
| iii | 70 | 42176 | 143 | 3077 |
| iv (texture) | 2 | 4624 | 0 | 461 |
| install, import, example (reruns with the harness fixed) | 3 dirs | 12 | 0 | 5 |
| **total** | | **94956** | **396** | **11303** (106655 ids) |

The 396 failures, compared per id with the dev line's Windows record (`a6e01258f`) and with the Linux records at this head:
- 203 identical on Linux: the 202 listed above plus `TestArrayElementwiseOp::test_pow_python_scalar_fastpath[3|3.0]` (2, run in this batch) minus the collection error counted below.
- 1 `TestCubHistogram` collection error, as on Linux.
- 9 Windows-specific, root-caused above (7 double `nan("")` header defect, managed-memory madvise on the APU runtime, `test_get_limit` from the memory cap).
- 183 not in the dev line's failure list, all environment: 181 are the NumPy 2.0.2 Windows quirk (`numpy.power/floor_divide/fmod/remainder` with Python-int operands return `int32` where CuPy returns `int64`; `TestArithmeticBinary`/`Binary2`/`Binary3` 178 in `math_tests/test_arithmetic.py`, `test_pow_python_scalar_fastpath[2]` and `test_pow_python_scalar_negative_one` in `test_ndarray_elementwise_op.py`, and the `power` poly1d case). Proof: a second venv, identical but `numpy==2.5.4` (`D:/Develop/cupy-wintest/venv312n`), ran the arithmetic file filtered to the four affected functions (5053 passed, 0 failed) and `test_ndarray_elementwise_op.py` plus `test_polynomial.py` (707 passed, 56 skipped, 42 xfailed, 2 failed: only `test_pow_python_scalar_fastpath[3|3.0]`, the two Linux-identical failures). Junit in `val3/`. The other 2 are `test_asnumpy_blocking[True|False]` (4 GiB allocation against the 2 GiB cap).
- Failures from the dev line that now pass: `test_rfft_input_alignment`, `TestChirp` complex, `test_ufunc_dispatch[wofz]`, and the `TestHilbert2` round-off case.

No Windows-only port fault remains: every failure is identical on Linux, a documented toolchain or runtime defect, an environment quirk shown to vanish with NumPy 2.5.4, or the laptop-safety cap. No hang, TDR or bugcheck. Verdict for windows-gfx1151 (wave32, Windows): **pass** at `8783b15e1` on the release wheel (cp312), CUDA Windows no-regression passed above.
