# catboost-1.2 notes

Release line of the `catboost` project, ruled by jeff 2026-12-03 (ROCm wheel
hosting program). Upstream cuts releases only as tags, so the pristine mirror
`mirror-v1.2` on https://github.com/AMD-Ecosystem/catboost-moat copies tag `v1.2.10` (`upstream_tag`), and the port lives
on `release/1.2.10.amd0`. The port is the `catboost` development line's own commits (its
moat-port delta over upstream, not upstream's later commits) replayed onto
`v1.2.10`; build matrix and wheel stage per the hosting plan.

## Planning 2026-12-04 (planner, linux-gfx1201)

- Fork refs at planning time (`git ls-remote`): `mirror-v1.2` = `release/1.2.10.amd0` = `b1bd2a6d7721` = `v1.2.10^{}`; dev line `moat-port` = `7c047b9b91`, base `a691fb75` (274 upstream commits past the tag; the tag is its ancestor).
- Dev-line port commits (`git log --oneline a691fb75..origin/moat-port`): `4f42ad5415` (backend, 84 files) and `7c047b9b91` (arch auto-detect). Both are replayed; none dropped.
- Trial replay in a scratch worktree at `b1bd2a6d` (`git cherry-pick 4f42ad5415 7c047b9b91`, nothing pushed): conflicts only in `catboost/cuda/cuda_util/kernel/reduce.cu` (hunk 1 guards a `<cuda/std/version>` block that upstream added after the tag: drop the hunk, keep the four `<<<` chevron hunks) and `catboost/docs/en/installation/build-native-artifacts.md` (insert only the "HIP/ROCm support" section). `7c047b9b91` applies cleanly. Per-file `git patch-id --stable` against the dev line: 82 of 84 identical, the two resolved files differ. Gotcha: `git checkout --ours reduce.cu` silently drops the auto-merged chevron hunks.
- Upstream changes to port files between tag and dev base: `CMakeLists.txt` (in-source guard), `cmake/cuda.cmake` (CUDA `--threads`), `dcg.cu` and `score_calcers.cuh` (`pow` casts for CUDA 13, 5f87627a43), `reduce.cu` (libcu++ include). The `pow` sites compile in their pre-cast form on HIP for the first time on this line (plan, release commit 5).
- `contrib/libs/cxxsupp/libcxxcuda11` and `libcxxmsvc` (the libraries the -cuda platform lists select) are identical between tag and dev base; the libcxx update in between (ca7e82d221) does not reach the GPU build.
- Python wheel path: upstream's release (`ci/build_all.py`) builds `_hnsw _catboost` with CMake in one tree, re-configured per Python (`-UCYTHON_* -DCython_ROOT=...`), then `setup.py bdist_wheel --plat-name ... --with-hnsw --prebuilt-widget --prebuilt-extensions-build-root-dir=<tree>`; upstream plat-name is `manylinux2014_x86_64` / `win_amd64`, Python 3.8-3.14. `CATBOOST_PACKAGE_VERSION` overrides only the wheel version, so the plan edits `version.py`.
- The dev line never built the Python extension on Windows (bindings pruned there) and never built against ROCm 10.2 or any of gfx908/gfx10xx/gfx1150-1153/gfx1200/gfx942/gfx950/gfx1250; both are in plan.md's risk list.
- TheRock `dist_info.json` `dist_amdgpu_targets` is already a `;`-separated list usable as `CMAKE_HIP_ARCHITECTURES` (checked on the 10.1 SDK on this host: 25 Linux targets).

## Porting 2026-12-04 (porter, linux-gfx942, MI300X, ROCm 10.2.0 pip SDK)

Fork `release/1.2.10.amd0` b1bd2a6d -> 66cd843a (pushed; `advance-head` recorded). Seven commits:

| Commit | Title |
|---|---|
| `ba4decd4` | [ROCm] Add HIP/ROCm GPU backend for AMD GPUs (replay of 4f42ad5415, `-x`) |
| `0fb57879` | [ROCm] Auto-detect the HIP architecture instead of pinning gfx90a (replay of 7c047b9b91, `-x`) |
| `712d94ff` | [ROCm] Declare a device std::isnan(long double) for host lambdas (new, ROCm 10.2 finding) |
| `dabe2bf3` | [ROCm] Version the AMD GPU build as 1.2.10+rocm10.2.0 (plan release commit 3) |
| `d5248e72` | [ROCm] Load the HIP runtime from the ROCm Python packages (plan release commit 4) |
| `1d7abccd` | [ROCm] Document installing the AMD GPU wheels |
| `66cd843a` | [ROCm] Point the ROCm wheel note at the renamed repository (docs only) |

### Replay
- `git cherry-pick -x 4f42ad54` onto `b1bd2a6d`: exactly the two conflicts the plan predicted, resolved as planned (reduce.cu: dropped only the `#if !defined(USE_HIP)` libcu++ hunk, the four `<<<` chevron hunks kept; build-native-artifacts.md: only the "HIP/ROCm support" section inserted). `7c047b9b` applied cleanly.
- Patch-id check (plan's verification): for every file of `git diff --name-only a691fb75 7c047b9b`, `git diff a691fb75 7c047b9b -- f | git patch-id --stable` equals the same on `b1bd2a6d..HEAD` except exactly `reduce.cu` and `build-native-artifacts.md`; 84 files, +1137/-181, same as the trial.
- Replayed body: added an "Adapted to the v1.2.10 release" paragraph and replaced the Test Plan with this line's ROCm 10.2 / MI300X commands and results (the ctrs-ut result is cited in the isnan commit, which it needs).
- Release commit 5 (pow casts) NOT needed: `dcg.cu` and `score_calcers.cuh` compile in their tag form under ROCm 10.2 clang for all 25 targets.

### New finding: ctrs-ut does not compile with ROCm 10.2 (fixed, 712d94ff)
- `catboost/cuda/ctrs/ut/test_ctrs.cpp:358: error: call to 'isnan' is ambiguous ... when compiling for gfx942`; candidates only HIP's device `isnan(float)`/`isnan(double)` from `__clang_hip_cmath.h`. `UNIT_ASSERT_DOUBLES_EQUAL` calls `std::isnan((long double)x)`; the failing call is inside an `NPar::ParallelFor` lambda (a plain loop with the same macro compiles; reduced to a 4-line repro). Clang checks the unannotated lambda body for the device too, where only the float/double overloads exist. No "called by" note: it is an immediate, not deferred, diagnostic.
- Why the host .cpp is compiled for the device at all: the port's cuda.cmake HIP branch links `hip::host hip::device` into every GPU executable/shared library and aliases `CUDA::toolkit` to them, and `hip::device` carries `-x hip --offload-arch=<GPU_TARGETS>` for CXX sources. In this tree 744 of 2400 host C++ objects compile as HIP (unit tests, `catboost` app, `flatc`, `catboost-cuda-cuda_lib`, `_catboost`). That is the dev line's design and was left alone (changing it is a wide behavior change), but note two consequences: (a) those 744 files also get a device pass per target, a large share of the all-target build time; (b) their `--offload-arch` comes from `GPU_TARGETS` (hip-config: auto-detected host GPU when unset), not `CMAKE_HIP_ARCHITECTURES`, so an all-target build must pass `-DGPU_TARGETS=<same list>` too.
- Fix: device-only `std::isnan(long double)` in `cuda_to_hip.h`, under the existing `__HIP_DEVICE_COMPILE__` block beside the device placement new. The test .cpp reaches the header through the `cuda_runtime.h` shim.
- Whether the dev line has the same gap is unverified: its recipe never built ctrs-ut, and there is no ROCm 7.2.1 on this host to try. If it does, it is a `moat-fix-3111` candidate (plan open question 3, jeff's call).

### Development build and GPU tests (gfx942 only)
Environment (job venv, all job-local): TheRock `rocm[libraries,devel]==10.2.0` plus every `rocm-sdk-device-*` at 10.2.0 into `$FLEET_VENV` (it carried 10.1); `conan` 2.35, `cython` 3.0.12 into `$FLEET_VENV`. conan needs clang 24 added to its settings: `printf 'compiler:\n  clang:\n    version: ["24"]\n' > $CONAN_HOME/settings_user.yml` (conan 2.35 knows clang up to 23; ROCm 10.2 clang reports 24).
```
R=$(rocm-sdk path --root)        # .../_rocm_sdk_devel
export CC=$R/lib/llvm/bin/clang CXX=$R/lib/llvm/bin/clang++
conan install . --output-folder=build_hip --build=missing -s build_type=Release -s compiler.cppstd=20
cmake -G Ninja -S . -B build_hip/cm -DCMAKE_BUILD_TYPE=Release -DHAVE_HIP=ON -DROCM_PATH="$R" -DCMAKE_PREFIX_PATH="$R" \
  -DCMAKE_C_COMPILER="$R/lib/llvm/bin/clang" -DCMAKE_CXX_COMPILER="$R/lib/llvm/bin/clang++" -DCMAKE_HIP_COMPILER="$R/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_ARCHITECTURES=gfx942 -DCMAKE_C_STANDARD_LIBRARIES="-lc -lm" -DCMAKE_CXX_STANDARD_LIBRARIES="-lc -lm" \
  -DCMAKE_HIP_STANDARD_LIBRARIES="-lc -lm" -DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=cmake/conan_provider.cmake
ninja -C build_hip/cm -j112 catboost-cuda-{cuda_util,gpu_data,methods,cuda_lib,ctrs,targets,train_lib}-ut catboost/app/catboost
```
- Run with `LD_LIBRARY_PATH=$R/lib` (the pip SDK has no ldconfig entry; without it every binary exits 127 on `libamdhip64.so.7`). All suites serially, `HIP_VISIBLE_DEVICES=0` (AMD Instinct MI300X HF, gfx942, "compute capability 9.4"), `--show-fails`:
  - cuda_util-ut: run 1 `[DONE] ok: 48` (596 s), run 2 `ok: 48` (539 s); sorted `[good]` sets identical.
  - gpu_data-ut: `ok: 20` (170 s).
  - methods-ut: `ok: 29, err: 1` (1281 s); the failure is `TAddingLangevinNoiseTest::LangevinTest` (test_langevin.cpp:92), the established pre-existing non-AMD failure. TExactLeavesEstimation 15/15, PairwiseHistogram 4/4, PointwiseHistogram 4/4, PointwiseMultiStatHistogram 6/6.
  - Newly run on this line: cuda_lib-ut `ok: 68` (652 s), ctrs-ut `ok: 4` (63 s), targets-ut `ok: 11` (695 s), train_lib-ut `ok: 1` (6 s).
  - e2e CLI (`catboost fit --task-type GPU --devices 0`, synthetic 4000/1000 rows, 10 features, numpy `default_rng(42)`, Logloss, 200 trees, depth 6, seed 42): two GPU runs bestTest 0.1337836914, `test_error.tsv` byte-identical; CPU run 0.1478509431 (close, not equal: GPU and CPU use different default border counts and scoring).
- Measured with the isnan commit in the tree (it rebuilds every .cu; the overload is device-only for long double and unused by the kernels).

### Release wheels (Linux x86_64, all 25 ROCm 10.2 targets)
- All 25 `dist_amdgpu_targets` (gfx1010-1012, gfx1030-1036, gfx1100-1103, gfx1150-1153, gfx1200, gfx1201, gfx908, gfx90a, gfx942, gfx950, gfx1250) compiled with no error and no source change: plan open question 2 (target-list fallout) did not arise on Linux.
- Pythons: uv-managed CPython 3.10.22 / 3.11.17 / 3.12.15 / 3.13.16 (`UV_PYTHON_INSTALL_DIR` in the job dir), one build venv each at `$FLEET_VENV/pyenvs/<v>` with numpy 2.2.6, cython 3.0.12, setuptools <83, wheel, cmake <4, conan, jupyterlab <3.6 (setup.py's setup_requires). The job guard refuses a pip/uv install that does not name `$FLEET_VENV`, so per-version venvs live under it. Unset `PYTHONPATH` for all of this: the job sets it to a 3.11 `pylib` that shadows the other versions' packages (symptom: `ModuleNotFoundError: rpds.rpds` from `jupyter labextension build`).
- Widget once: `setup.py build_widget` fails on a fresh directory because its `yarn clean` runs `rimraf` before `yarn install` installed it (exit 127). Recipe: run it once (it copies the sources to build/widget), `cd build/widget && yarn install`, run it again: OK. Upstream bug in the widget scripts, not ours.
- Release tree configure, per Python (`-UPython3_* -UCYTHON_*` and re-pointing): the dev configure plus `-DCMAKE_HIP_ARCHITECTURES="$ARCHS" -DGPU_TARGETS="$ARCHS" -DCMAKE_POSITION_INDEPENDENT_CODE=On -DCMAKE_SKIP_BUILD_RPATH=ON -DCMAKE_HIP_FLAGS="--offload-compress --offload-jobs=1" -DPython3_ROOT_DIR=<uv python> -DPython3_EXECUTABLE=<pyenv>/bin/python -DPython3_NumPy_INCLUDE_DIR=<numpy include> -DCython_ROOT=<pyenv>/bin`. PIC is required (upstream's build_native.py passes it for the Python targets; without it `lib_hnsw.so` fails `R_X86_64_TPOFF32 ... cannot be used with -shared`).
- Then `ninja -C build_rel/cm -j112 _catboost _hnsw` and `python setup.py bdist_wheel --plat-name manylinux_2_38_x86_64 --with-hnsw --prebuilt-widget --prebuilt-extensions-build-root-dir=<build_rel/cm>`.
- Times (112 jobs): first all-target build 2008 s; each further Python version about 940 s (the re-configure relinks the host tools, which regenerates sources, 557 steps).
- Wheels (job dir `wheels/`, not uploaded anywhere):

| Wheel | Bytes | sha256 |
|---|---|---|
| catboost-1.2.10+rocm10.2.0-cp310-cp310-manylinux_2_38_x86_64.whl | 33551232 | a3be4019d5faf84cea853f0dade0d8cde1592cecfcb70828e837a9851f32179d |
| catboost-1.2.10+rocm10.2.0-cp311-cp311-manylinux_2_38_x86_64.whl | 33554206 | 736e26a0f92897a9dc4940fbb184790f8a5627d4b91c6200db9b854cf1aaf841 |
| catboost-1.2.10+rocm10.2.0-cp312-cp312-manylinux_2_38_x86_64.whl | 33558458 | 8c52b81665887b52c62ea5c70b4028c9ac00a5ae164506a179959e3334de58f5 |
| catboost-1.2.10+rocm10.2.0-cp313-cp313-manylinux_2_38_x86_64.whl | 33552633 | 1d25809c79deff1363fc980d87c44ccc6dadd4c89d42a41f07bf390cc76a369e |

  Each: one `_catboost.so` (84.7 MB, compressed fat binary for 25 targets), one `hnsw/_hnsw.so`, `_rocm_build.txt` (`10.2.0`), widget data files; no `libamdhip64`, no `.libs/`. METADATA `Version: 1.2.10+rocm10.2.0`, `Requires-Dist: rocm<10.3,>=10.2`; WHEEL `Tag: cp3X-cp3X-manylinux_2_38_x86_64`. They were built from the tree of 1d7abccd; 66cd843a differs only in a doc page that is not in the package.
- **Platform tag is manylinux_2_38, not the planned manylinux_2_28.** `_catboost.so` needs `GLIBC_2.38` (`__isoc23_strtol`, `__isoc23_sscanf` and seven more C23 redirects from this host's glibc 2.39 headers); `_hnsw.so` needs 2.34. `auditwheel show` reports only `linux_x86_64` because it walks `libamdhip64` into the ROCm sysdeps libraries, and 6.8.2 has no `--exclude` for `show` (`repair --exclude` needs patchelf, not installed, and the plan says no repair). Checked against auditwheel's own policy table instead: every symbol version the extensions need (GLIBC up to 2.38, GLIBCXX up to 3.4.22, CXXABI 1.3.11, GCC 3.4) is inside `manylinux_2_38` and not inside 2_28/2_34/2_35, and libstdc++/libgcc_s are on its whitelist. The host has no container runtime, so plan risk 5's manylinux_2_28 build could not be done here. Getting 2_28 needs a glibc 2.28 build environment (a manylinux_2_28 container or a 2.28 sysroot given to clang). **For jeff:** accept 2_38 (excludes Ubuntu 22.04 / RHEL 9 users), or have the Linux wheels rebuilt on a host with a manylinux_2_28 container.
- RUNPATH leak (follow-up, not fixed): `CMAKE_SKIP_BUILD_RPATH` removed CMake's RPATH, but the ROCm clang driver still adds its compiler-runtime directories (and, for `_hnsw.so`, the SDK `lib`) as RUNPATH, so both extensions name this host's `/var/lib/jenkins/...` paths. Harmless at runtime (paths absent elsewhere; the runtime is preloaded first, see below) but a build-path leak in a published binary. Candidate fix for the next round: `-fno-rtlib-add-rpath` in the shared linker flags and finding the hip-config rpath, or a patchelf pass in the release recipe.
- Wheel artifact check, cp310 (clean venv `$FLEET_VENV/testenvs/3.10`, wheel installed with `--extra-index-url https://stable.repo.amd.com/rocm/whl-next/`, which pulled `rocm` and `rocm-sdk-core` 10.2.0; `LD_LIBRARY_PATH` and `PYTHONPATH` unset; cwd outside the source tree): `catboost.__version__` = `1.2.10+rocm10.2.0`, `get_gpu_device_count()` = 1; `CatBoostClassifier(task_type='GPU', devices='0')` 200 trees depth 6 twice: best Logloss 0.13393360900878906 both, predictions identical, acc 0.952; CPU 0.14244859098014784, acc 0.949; `/proc/self/maps` shows `libamdhip64.so.7` from the venv's `_rocm_sdk_core/lib`.

### Python package GPU suite (from the installed cp310 wheel)
Invocation established: the GPU parametrization lives in `ut/medium/gpu/conftest.py` and must not be combined with `ut/medium/conftest.py` (its `task_type` fixture makes pytest fail with "duplicate parametrization of 'task_type'"). Copy `gpu/conftest.py`, `gpu/canondata` and `medium/test.py` into one scratch directory and run there:
```
PYTHONPATH=<src>/catboost/pytest CMAKE_SOURCE_DIR=<src> CMAKE_BINARY_DIR=<src>/build_hip/cm TEST_OUTPUT_DIR=<out> \
  PYTHONHASHSEED=0 HIP_VISIBLE_DEVICES=0 python -m pytest -p lib.common.pytest_plugin -n 16 -q -rfE test.py
```
`PYTHONHASHSEED=0` is required with xdist (otherwise "Different tests were collected between gw2 and gwN"). 1089 tests collected.
- Do NOT run it with `-n 16` on one GPU: a 45-minute `-n 16` run reached about 89% with many `F` and six workers killed by `Fatal Python error: Aborted` (test_randomized_search_refit_model, test_cv_logging, test_cv_with_not_binarized_target among them). `test_cv_logging` alone passes (`-k test_cv_logging`: 1 passed). Each test reserves `gpu_ram_part=0.0625` (TEST_GPU_RAM_PART), so 16 workers claim the whole device; device-memory starvation is the likely cause (not confirmed). The serial run below has no such abort. Run serially.
- Also needed: the comparison tools from the CMake tree, which `binary_path()` resolves under `CMAKE_BINARY_DIR`: `ninja -C build_hip/cm catboost/tools/limited_precision_dsv_diff/limited_precision_dsv_diff catboost/tools/limited_precision_json_diff/limited_precision_json_diff catboost/tools/model_comparator/model_comparator`. They link `libamdhip64` (the `hip::device` propagation again), so the run needs `LD_LIBRARY_PATH=<venv>/site-packages/_rocm_sdk_core/lib` (the wheel's own runtime package).
- **Serial run, cp310 wheel, MI300X:** 845 s, `49 failed, 333 passed, 688 skipped, 19 xfailed` (1089). Classified from junit.xml:
  - 39 `Exception: Invalid custom diff-tool: not binary path` and 3 `test_convert_model_to_json` `TypeError ... NoneType`: the comparison tools were not built (harness). After building them, a rerun of these 42 plus the shap test: `1 failed, 42 passed` (all canonical-data comparisons against the GPU canondata pass within the tools' limits).
  - 6 `ModuleNotFoundError: numba` (test_custom_gpu_objective_metric, test_custom_gpu_eval_metric, test_eval_metric_correct_selection x4): these tests compile user objectives with `numba.cuda`, an NVIDIA-only JIT. With numba installed, test_custom_gpu_objective_metric aborts the process (core went to apport; the later commands ran under `ulimit -c 0`). Not applicable on AMD; a person may want these recorded as a known limitation of the ROCm wheel (numba has no HIP target here).
  - **1 open, unclassified: `test_shap_feature_multiclass_probability[GPU]`** (`assert 0.703... < 1e-06`). Standalone repro (`agent_space/shap_repro.py` logic: cloudness_small train, MultiClass, 50 iterations, seed 0): on a GPU-trained model the SHAP sums miss the prediction deterministically (IndependentTreeSHAP/Probability max error 0.7054 and plain TreeSHAP/RawFormulaVal 0.0951, identical over two trainings); on a CPU-trained model both are exact (about 1e-15). The binary Logloss SHAP tests pass on GPU. SHAP and predict both run on the CPU against the model, so the GPU-trained MultiClass model has some property the CPU SHAP code handles differently. The saved JSON of the GPU model has consistent leaf weights (3 values per leaf, weights summing to the row count, as for the CPU model). `get_leaf_weights()` asserts "wrong number of leaf weights" on the GPU model, but also on that model reloaded from JSON, and it was never tried on a CPU MultiClass model, so that is not evidence. Not established whether NVIDIA shows the same (the test carries no `fails_on_gpu` mark at the tag) or whether the HIP-guarded GPU fixes (split one-hot, exact leaves, histogram) are involved. **This must be classified before any platform completes**: next step is the same repro on an NVIDIA GPU at v1.2.10 (or the dev line at gfx90a), then a dump of both models' trees on the same data.

### Not done this round, and why
- Windows wheels: not attempted. This is a Linux host; risk 3 (`_catboost.pyd` with clang-cl) needs a Windows porter or validator round, and the laptop runs go last by standing rule.
- CUDA no-regression compile (nvcc on the mi355 host): not run; no nvcc here. The CUDA side of the replay is unchanged from the dev line except the dropped reduce.cu hunk (a `!USE_HIP` wrapper around an include absent at the tag), and the three new commits touch only HIP-guarded code, Python packaging and docs; still owed before this line is brought to jeff.
- Plan open question 1 (also ship the `catboost` CLI binary): not acted on; only wheels built. The same tree builds `catboost/app/catboost` if jeff wants it.
- Plan open question 3 (dev-line parity): the isnan fix and the release notes above are candidates for a `moat-fix-3111` round; not started (jeff's call).
- Wheels are local artifacts in the job directory; uploading them to a release is outside this round.

## Lesson for cuda-to-rocm: a long double math call in a lambda of host code compiled as HIP is ambiguous

Reference file: `references/build-headers-macros.md`, next to the entry on unattributed lambdas being `__host__ __device__`. Symptom: `error: call to 'isnan' is ambiguous ... when compiling for gfx942` in a plain host `.cpp` (a unit test), with only `__clang_hip_cmath.h`'s device `isnan(float)` and `isnan(double)` as candidates and no "called by" note. Cause: the file is compiled as HIP because its target links `hip::device` (whose interface adds `-x hip --offload-arch=...` to CXX sources), and the failing call (`std::isnan((long double)x)`, here inside a unit-test assertion macro) sits inside a lambda passed to a parallel-for helper. Clang treats the unattributed lambda as `__host__ __device__` and resolves its calls for the device too, where HIP declares no long double overloads, so the long double argument converts equally well to float and double. The same macro in a plain loop compiles. Fix: declare a device-only `__device__ inline bool isnan(long double x) { return __builtin_isnan(x); }` in `namespace std` under `#if defined(__HIP_DEVICE_COMPILE__)` in the port's compatibility header (long double is double on AMDGPU); or keep host-only translation units out of `-x hip` by not propagating `hip::device` to targets whose own sources are host C++. Seen with ROCm 10.2 (clang 24). (catboost-1.2)

## Classification 2026-12-04: test_shap_feature_multiclass_probability[GPU] is upstream behavior

Same check on NVIDIA with upstream's own CUDA wheel (PyPI `catboost==1.2.10`, Tesla V100-SXM2-32GB, Slurm `srun`, fresh venv): the test's logic (cloudness_small `train_small` + `train.cd` from the v1.2.10 tree, MultiClass, 50 iterations, `gpu_ram_part=0.0625`, `random_seed=0`, reference data = first quarter of the pool) gives

```
CPU run0: IndependentTreeSHAP/Probability max err 1.11e-15; TreeSHAP/RawFormulaVal max err 2.22e-15
CPU run1: IndependentTreeSHAP/Probability max err 1.11e-15; TreeSHAP/RawFormulaVal max err 2.22e-15
GPU run0: IndependentTreeSHAP/Probability max err 0.7054; TreeSHAP/RawFormulaVal max err 0.09512
GPU run1: IndependentTreeSHAP/Probability max err 0.7054; TreeSHAP/RawFormulaVal max err 0.09512
```

These are the gfx942 numbers to four digits (0.7054 and 0.0951). The mismatch is a property of GPU-trained MultiClass models in upstream catboost 1.2.10 on CUDA too, not of the HIP port. Validators: expect this test to fail on every GPU platform; it is not a port finding. Registered as deferred `catboost-gpu-multiclass-shap-mismatch` (whether to report upstream is jeff's call).
