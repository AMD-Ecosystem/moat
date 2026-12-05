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
- The tag format is `v{version}+rocm.{rev}` (re-recorded with `set-delivery`; it replaces the earlier `v{version}+rocm10.2.{rev}`).
- No ROCm version in the source. Keep upstream's version string in the tree; stamp the wheel's local version label (`+rocm<X.Y>`, e.g. `+rocm10.2`) and the ROCm requirement pin (`rocm...>=X.Y,<X.(Y+1)`) at build time from the ROCm actually used, and never make the build refuse a ROCm that differs from a hard-coded label. ROCm-specific package names (`cvcuda-rocm10.2`, `cupy-rocm-10-2`) and archive names are likewise derived at build time, so each ROCm's assets get distinct names and can sit side by side on one release.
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
