# cupy-14.2 plan

## Project

- Name: `cupy-14.2`, release line of the `cupy` project. Jeff Daily ruled it on 2026-12-04 under the ROCm wheel hosting program. Upstream's only ROCm wheel is `cupy-rocm-7-0` (Linux only), and he wants current-ROCm wheels for both Linux and Windows.
- Upstream: https://github.com/cupy/cupy, tag `v14.2.0` (`upstream_tag`) = commit `dc1552a32f54` ("Merge pull request #10217 from kmaehashi/bump-docker-v14.2.0", 2026-08-20). It is the newest v14 tag. Upstream cuts releases as tags on its `v14` maintenance branch, which split from `main` at v14.0.0rc1 (`66a29e232`).
- Fork: https://github.com/ROCm/cupy. This is not an AMD-Ecosystem repository: it is the AMD team's staging fork for upstream CuPy PRs, and Jeff ruled it the fork. The pristine copy `mirror-v14.2` and the port branch `release/14.2.0.amd0` (`fork_branch`) both exist and both point at `dc1552a32` today.
- Delivery: `fork-release`, tag format `v{version}+rocm10.2.{rev}`. The first release is tag `v14.2.0+rocm10.2.0`, and its wheels are versioned `14.2.0+rocm10.2.0`. Sign-off is an in-fork review PR from `release/14.2.0.amd0` into `mirror-v14.2`, which is never merged.
- Source of the port: the `cupy` development line, ROCm/cupy `moat-port` at `a6e01258f`. It is the head of upstream PR cupy/cupy#10467 ("[ROCm] Support building and running CuPy for ROCm on Windows"): OPEN, BLOCKED (review required), last activity 2026-11-20. It is validated on linux-gfx90a, linux-gfx1201 and windows-gfx1151 against ROCm 10.1 (Linux) and TheRock 7.14.0a20260612 (Windows), and is based on upstream `main` `18b54de`. Its records: `git show origin/main:projects/cupy/{plan,notes}.md`.

## Existing AMD support

Upstream CuPy supports ROCm on Linux. It has a HIP backend selected with `CUPY_INSTALL_USE_HIP=1`, and publishes `cupy-rocm-7-0` 14.2.0 wheels built by cupy/cupy-release-tools (config `rocm-7.0`, image `rocm/dev-almalinux-8:7.0-complete`, 9 targets gfx908 ... gfx1201). Those wheels need a system ROCm 7.0 install. `cupy-rocm-4-3` and `-5-0` stopped at 13.3.0. Upstream ships no ROCm 10.x wheel and no Windows ROCm build of any kind: at the tag, `DeviceCompilerWin32` raises `ROCm is not supported on Windows`. The Windows support exists only in our development line (#10467).

Classification: **mature on Linux upstream, plus our authoritative Windows port. Both are reused; nothing is re-ported.** A CV-CUDA job built `v14.2.0` unmodified from source against TheRock ROCm 10.2 on Linux, on gfx942, gfx950, gfx90a, gfx1100 and gfx1201 (`git show origin/port/CV-CUDA:projects/CV-CUDA/notes.md`, "CuPy for ROCm 10.2"). Each build passed an import and reduction smoke, and CV-CUDA's CuPy-interop tests passed. So on Linux the tag needs no source change to compile and run against 10.2 for a single target. What this line adds:

1. The dev line's Windows commits, replayed onto the tag.
2. The packaging that turns a source build into a wheel which installs against the ROCm Python packages.
3. One binary for every target.

There are no CUTLASS or NVIDIA-tuned kernels here, so the port-versus-rewrite question does not arise. Device code compiled at build time is limited to three files (`cupy/cuda/cupy_cub.cu`, `cupy/cuda/cupy_thrust.cu`, `cupy/random/cupy_distributions.cu`; rocPRIM/hipCUB/rocThrust/hipRAND templates). Everything else is Cython-generated host C++ against the HIP and ROCm library headers. Kernels compile at run time through hiprtc.

Delivery vehicle: the dev line's PR stays the upstream route. This line is the self-hosted binary, per Jeff's ruling. Hosting the binary on ROCm/cupy is open question 1.

## Build classification

`setuptools-cuda` (already recorded as `ext_type`). Cython + setuptools through `install/cupy_builder/` (`setup.py` -> `cupy_setup_build.get_ext_modules`, the `_features.py` module table, `_compiler.py` device compilers, `install_build.py` toolchain discovery). No CMake and no torch. Neither Strategy A nor Strategy B applies. This is the "anything else" row: the project's own HIP switch already exists, and the work is build-script and runtime-loader changes.

## Port strategy: replay the development line, then add release-only commits

### The development line's commits onto `v14.2.0`

`git log --oneline 18b54de..origin/moat-port` gives 18 commits. Trial replay (scratch worktree at `v14.2.0`, `git cherry-pick -x` in order; nothing pushed):

| Dev-line commit | Title | Onto `v14.2.0` |
|---|---|---|
| `d83e33a75` | Find the ROCm installation on Windows | applies cleanly |
| `2d2388d10` | Build host code with clang-cl for HIP on Windows | applies cleanly |
| `cf9406db5` | Compile device code with hipcc on Windows | applies cleanly |
| `186c05c7a` | Build without roctracer and roctx on Windows | **conflict 1**, trivial (below) |
| `94fa86b01` | Export the HIP stubs that are resolved at run time on Windows | applies cleanly |
| `850bb2f43` | Load hiprtc by its Windows DLL name | applies cleanly |
| `a331ca0c0` | Run hipcc on Windows for runtime compilation | applies cleanly |
| `b2cb1b373` | Fix two HIP host headers for the Windows data model and STL | applies cleanly |
| `7eb7e3803` | Avoid arguments with spaces in hipcc commands on Windows | applies cleanly |
| `a82fe0d59` | Pass hiprtc a relative program name on Windows | applies cleanly |
| `6fd6150e1` | Add the ROCm DLL directory on Windows before import | **conflict 2**, trivial in text but needs release commit R1 |
| `f4f789030` | Document building for ROCm on Windows | applies cleanly |
| `4ccded519` | Declare the as_mdspan friend of CArray as __device__ | **does not apply: drop** (below) |
| `694db667f` | Supply MSVC STL device helpers for hiprtc on Windows | applies cleanly |
| `24a62ef95` | Find hipconfig without an activated environment on Windows | applies cleanly |
| `161d6e87e` | Restore the DLL dependency list for in-place builds on Windows | applies cleanly |
| `225236c47` | Copy the DLL dependency list once for editable builds on Windows | applies cleanly |
| `a6e01258f` | Annotate the Windows ROCm helpers for mypy | applies cleanly |

So 17 of the 18 commits are taken (19 files, +412/-61), and one is dropped as not applicable.

1. **`install/cupy_builder/_features.py` (186c05c7a).** The dev line inserted its `if sys.platform == 'win32':` block, which removes `roctx.h`, `roctracer64` and `roctx64` from `HIP_cuda_nvtx_cusolver`, just before a comment ("With CUDA Python, cuSOLVER is used via nvmath-python ...") that upstream added after the tag. **Resolution: insert only the five-line `if` block** after `HIP_cuda_nvtx_cusolver`'s closing brace, and do not import the comment. `sys` is already imported at the tag.
2. **`cupy/__init__.py` (6fd6150e1).** At the tag, line 13 calls `_environment._setup_win32_dll_directory()`, the CUDA DLL setup. Upstream removed that call on `main` (where cuda-pathfinder took over), and the dev line put its HIP call in the same place. **Resolution: keep both calls, the HIP one first:**
   ```python
   _environment._detect_duplicate_installation()  # NOQA
   _environment._setup_win32_hip_dll_directory()  # NOQA
   _environment._setup_win32_dll_directory()  # NOQA
   ```
   Keeping both is right for CUDA, but it is not enough for HIP. See R1: at the tag, the CUDA call breaks `import cupy` on a Windows HIP build.
3. **`cupy/_core/include/cupy/carray.cuh` (4ccded519).** That commit adds `__device__` to `CArray`'s `friend ... xsf::as_mdspan` declaration. The tag has no such friend and no `as_mdspan` anywhere (`git grep as_mdspan v14.2.0` is empty), and the GUFuncLike tests it fixed do not exist on v14. **Resolution: `git cherry-pick --skip`.** Record in notes that it was dropped and why.

Check the porter repeats after the replay: for every file in `git diff --name-only 18b54de a6e01258f`, `git diff 18b54de a6e01258f -- <f> | git patch-id --stable` equals `git diff v14.2.0 HEAD -- <f> | git patch-id --stable`. The exceptions are exactly `cupy/__init__.py` (resolution 2), `carray.cuh` (dropped) and `_features.py` (same added lines, different context). The trial got exactly that result. Python 3.10 compatibility of the replayed code: the tag supports Python >= 3.10, while the dev line's base requires 3.11. All 8 touched `.py` files parse with `ast.parse(..., feature_version=(3, 10))`, and the annotations sit under `from __future__ import annotations`. Runtime import on 3.10 is part of the wheel validation.

Use `git cherry-pick -x` so each commit names its dev-line source. Add a line to the body of each conflicted commit saying what was adapted. Keep the dev-line titles. Each replayed Test Plan names ROCm 7.14 and gfx1151. Do not rewrite 17 bodies. The release-only commits carry this line's test plan, and the in-fork review PR body states that the replayed commits were validated on the dev line and are revalidated here on ROCm 10.2.

### Release-only commits (new on this line)

Each one is guarded so that a CUDA build, and a Linux HIP source build against a system ROCm, behave exactly as at the tag. Where a fix is not specific to the release, notes record whether the dev line needs it too (open question 6).

- **R1. `[ROCm] Skip the CUDA DLL setup for a ROCm build on Windows`** (`cupy/_environment.py`). This one is required, not cosmetic. At the tag, `_setup_win32_dll_directory()` calls `get_cuda_path()` -> `_get_cuda_path()`, which runs `from cuda.pathfinder import load_nvidia_dynamic_lib` unconditionally (`cupy/_environment.py` around line 158 after the replay). `setup.py` adds `cuda-pathfinder` to the dependencies only `if not ctx.use_hip`, so `import cupy` from a Windows HIP wheel raises `ModuleNotFoundError: cuda`. If cuda-pathfinder happens to be installed, it warns "CUDA path could not be detected" instead. Fix: return early from `_setup_win32_dll_directory()` when `_get_json_data('_depends.json')` says HIP (`_is_win32_hip_build`, the helper the replay brings). That is the same marker the HIP setup uses. The CUDA path is unchanged. Not needed on the dev line, because `main` no longer has this function.
- **R2. `[ROCm] Find the ROCm Python packages when ROCM_HOME is unset`** (`cupy/_environment.py` and `install/cupy_builder/install_build.py`). The runtime finds the ROCm root in this order: `ROCM_HOME`, then `dirname(dirname(realpath(which('hipcc'))))`, then `/opt/rocm` (Windows uses `hipconfig --rocmpath` after the replay). With the pip SDK on Linux, `which hipcc` finds the venv's console-script launcher, so the root becomes the venv itself. If the venv is not activated, hipcc is not found at all and there is no `/opt/rocm`. Then every kernel compile fails: `_get_nvrtc_options` raises "Failed to auto-detect ROCm root directory", and `_get_hipcc_include_dirs()` runs a bare `hipcc` (Linux), which raises FileNotFoundError. Fix: after `ROCM_HOME`, ask the ROCm Python packages. That means the devel root when `rocm[devel]` is installed (the dev line's `hipconfig --rocmpath`, looked up on PATH and then in `sysconfig.get_path('scripts')`, extended from win32 to Linux), and otherwise the `_rocm_sdk_core` package directory. Without devel, the core directory carries `bin/hipcc`, `lib/llvm` and `include/hip`, enough for `hipcc -E -v` and hiprtc; `rocm-sdk path --root` refuses without devel. Also make `_get_hipcc_include_dirs()` use `get_hipcc_path()` on every OS, not only win32. The `which hipcc` and `/opt/rocm` fallbacks stay as they are for system installs. The dev line (`main`) has the same Linux gap.
- **R3. `[ROCm] Load the ROCm libraries from the ROCm Python packages`** (`cupy/_environment.py`, `cupy/__init__.py`). The wheel bundles no ROCm library, and release builds set `CUPY_INSTALL_NO_RPATH=1` as upstream's release tooling does. So the extension modules' DT_NEEDED entries (`libamdhip64.so.7`, `libhipblas.so.N`, `librocblas.so.N`, ...) must resolve from the installed `rocm-sdk-core` and `rocm-sdk-libraries` packages. Fix: before the first `cupy_backends` import, and only when the build marker from R4 is present, call `rocm_sdk.initialize_process(preload_shortnames=[...], check_version="10.2.*")`. That is TheRock's documented entry point, which Open3D-0.20 and catboost-1.2 also use. Derive the shortname list from the DT_NEEDED of the built extensions (`readelf -d cupy_backends/**/*.so | grep NEEDED`, mapped to `rocm_sdk._dist_info` `LibraryEntry` names). Expected: amdhip64, hiprtc, hipblas, rocblas, hipfft, rocfft, hiprand, hipsparse, rocsparse, rocsolver, roctx64, roctracer64, and rccl on Linux.

  On Windows, `_setup_win32_hip_dll_directory()` adds a single `<root>\bin`. A wheel install without devel has its DLLs split between `_rocm_sdk_core\bin` (`amdhip64_7.dll`, `hiprtc0717.dll`, `amd_comgr.dll`) and `_rocm_sdk_libraries\bin` (`hipblas.dll`, `rocblas.dll`, `hipfft.dll`, `rocfft.dll`, `hiprand.dll`, `hipsparse.dll`, `rocsparse.dll`, `rocsolver.dll`; read from the 10.2 Windows wheels). So it must register both, whether through `initialize_process` (check whether it calls `os.add_dll_directory`) or by adding each directory itself. The dev-line behavior is kept when `ROCM_HOME` or a devel root is set.
- **R4. `[ROCm] Version and package the ROCm 10.2 build`**:
  - `cupy/_version.py` becomes `__version__ = '14.2.0+rocm10.2.0'` (`+rocm10.2.N`: the ROCm minor the wheel is built for, then this fork's build counter, as on warp-1.14).
  - `setup.py`: for a HIP build against the ROCm Python packages, append `rocm[libraries,device]>=10.2,<10.3` to `dependencies`. Derive the version from the SDK's `.info/version`, never hard-code it. `dependencies` is already dynamic in setup.py, so the warp-1.14 static-pyproject trap does not arise. Write a marker into `cupy/.data/` (for example `_rocm_sdk.json` holding that version) so that R3 knows to preload. A HIP build against `/opt/rocm` writes neither the requirement nor the marker, so it stays as at the tag.
  - Add `'cupy-rocm-10-2'` to `_detect_duplicate_installation`'s `known` tuple.
- **R5. `[ROCm] Document installing the ROCm 10.2 wheels`** (`docs/source/install.rst`). A short subsection covering the release assets, `pip install cupy-rocm-10-2==14.2.0+rocm10.2.0 --extra-index-url https://stable.repo.amd.com/rocm/whl-next/`, the exact-version pin (pip otherwise prefers any higher version from another index), the optional `rocm[devel]` for CUB-accelerated reductions and the `cupyx.jit` cub/thrust paths (see risk 3), and Linux plus Windows. The URL must match the release once it exists.
- **Conditional**: whatever the all-target build (risk 2) or ROCm 10.2 on Windows (risk 1) needs, each as its own smallest guarded commit, recorded in notes with the error.

Nothing else is planned in the CuPy source. The wheel itself is built by upstream's release tooling, adapted outside the source tree (next section).

## Wheel build from upstream's release tooling

cupy/cupy-release-tools, tag `v14.2.0` (branch `v14`; `CUPY_MAJOR_VERSION = '14'`). Its Linux flow (`dist.py --action build --target wheel-linux --cuda <cfg> --python <ver> --source <cupy>`) does the following:

1. Copies a fresh source tree into `/tmp/cupy-dist-*`, which matters for the NumPy trap below.
2. Renames `project.name` in `pyproject.toml` to the config's `name`.
3. Writes `description.rst` and `_wheel.json` (`{'cuda': <cfg>, 'packaging': 'pip'}` when `preloads` is empty, as for ROCm).
4. Builds a Docker image from the config's base image with pyenv Pythons and `builder/requirements.cupy-build.txt` (cython 3.2.4; numpy 2.0.2 for <= 3.12, 2.1.3 for 3.13, 2.3.5 for 3.14).
5. Runs `builder/agent.py`, which calls `/build-wrapper python -m build --no-isolation --wheel` with `CUPY_INSTALL_NO_RPATH=1`, `CUPY_INSTALL_WHEEL_METADATA=../_wheel.json`, `CUPY_INSTALL_LONG_DESCRIPTION=../description.rst` and `HCC_AMDGPU_TARGET`. `build-wrapper` sets `ROCM_HOME=/opt/rocm` and `CUPY_INSTALL_USE_HIP=1` when `/opt/rocm` exists, and `LDFLAGS=-Wl,--as-needed`.
6. Renames the wheel to the `manylinux2014_x86_64` tag without running auditwheel.

Its Windows flow (`--target wheel-win`) is CUDA-only: `WHEEL_WINDOWS_CONFIGS` has `kind: Literal['cuda']`, `_check_windows_environment` reads the cudart version, and it installs optional libraries into `%CUDA_PATH%`.

Changes needed for this line. They stay outside the CuPy fork, because they are release tooling, not CuPy. Where to keep them is open question 2. The default is a patch against the tag, recorded in `projects/cupy-14.2/notes-release-tools.md` as fenced blocks the porter applies to a fresh clone:

- `dist_config.py`: a `'rocm-10.2'` entry in `WHEEL_LINUX_CONFIGS` with `name 'cupy-rocm-10-2'` (Jeff's ruling follows upstream's naming), `kind 'rocm'`, `platform_version '10.2'`, `libs/includes/preloads []` and `system_packages ''`. Base image `quay.io/pypa/manylinux_2_28_x86_64`, with a `builder_dockerfile` that pip-installs `rocm[libraries,devel]==10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/` into a build venv and points `ROCM_HOME` at `rocm-sdk path --root`. `WHEEL_LONG_DESCRIPTION_ROCM` gets a 10.2 variant saying the wheel installs the ROCm Python packages instead of needing a system ROCm.
- `dist_utils.wheel_linux_platform_tag`: `manylinux_2_28_x86_64` for this config (the ruling; upstream labels its ROCm wheels manylinux2014 although they are built on EL8). Check it with `auditwheel show`: the glibc symbol floor must be <= 2.28. auditwheel reports the external ROCm libraries, which is expected, so never run `auditwheel repair`.
- `builder/build-wrapper`: use the pip SDK's root when there is no `/opt/rocm`. Set `CUPY_NUM_BUILD_JOBS` from the host's physical cores, not 4.
- Windows: a `'rocm-10.2'` entry in `WHEEL_WINDOWS_CONFIGS` (`kind 'rocm'`). Its environment check reads the HIP runtime version (`hipRuntimeGetVersion` from `amdhip64_7.dll`, expecting 7.17.x for ROCm 10.2) instead of cudart. It skips `setup_cuda_opt_lib.py` and the `CUDA_PATH` install, and passes `CUPY_INSTALL_USE_HIP=1`, `ROCM_HOME` and `HCC_AMDGPU_TARGET`. Everything else (fresh tree copy, rename, description, `_wheel.json`, `python -m build --no-isolation --wheel`) is upstream's.
- Fleet workers have no Docker. On the approved manylinux_2_28 build container (Jeff's ruling of 2026-12-04, decision 3), the porter runs the image's steps natively instead: the image's `/opt/python/cp31X-cp31X` interpreters stand in for pyenv. If that container can run Docker, use `dist.py` itself. Either way the fresh-copy-per-wheel and pinned build requirements stay.

**All-target build.** `HCC_AMDGPU_TARGET` is the full `dist_amdgpu_targets` of TheRock 10.2 for the OS, read from `<root>/share/therock/dist_info.json`:
- 25 on Linux: gfx1010-1012, gfx1030-1036, gfx1100-1103, gfx1200, gfx1201, gfx1150-1153, gfx908, gfx90a, gfx942, gfx950, gfx1250.
- 22 on Windows: the same minus gfx942, gfx950 and gfx1250 (read from the 10.2 `rocm-sdk-core` win_amd64 wheel).

hipcc reads the comma list itself. Add `--offload-compress` through `HIPCC_COMPILE_FLAGS_APPEND` (the CUDA wheels already compress with `-Xfatbin=-compress-all`). Upstream's 7.0 wheel uses 9 targets. Record per wheel: file name, size, sha256, `unzip -l` (no `libamdhip64`, `amdhip64*.dll` or other ROCm library inside), METADATA (`Name: cupy-rocm-10-2`, `Version: 14.2.0+rocm10.2.0`, `Requires-Dist: rocm[device,libraries]<10.3,>=10.2`), the WHEEL tag, `auditwheel show` on Linux, and the build wall time.

**Matrix** (Jeff's rulings, 2026-12-03/04): CPython 3.10, 3.11, 3.12, 3.13, 3.14; Linux x86_64 (manylinux_2_28) and Windows x86_64. That makes 10 wheels: `cupy_rocm_10_2-14.2.0+rocm10.2.0-cp3{10..14}-cp3{10..14}-manylinux_2_28_x86_64.whl` and `...-win_amd64.whl`. Not built: 3.14t (upstream builds it for CUDA; outside the ruled range, open question 5), aarch64 (no ROCm target), and an sdist (upstream's `cupy` sdist already serves source builds).

**NumPy partial-rebuild trap** (CV-CUDA porter, 2026-12-04). A CuPy build that ran once with NumPy 1.x in the environment cythonizes part of the tree against 1.x headers. A later build with NumPy 2.x then reuses those generated `.cpp` files, and the import fails with "numpy.dtype size changed ... Expected 96 from C header, got 88". In every venv and container, install the pinned NumPy 2 (and Cython) before the first build. Build each wheel from a fresh copy of the tree, as `dist.py` does. Never build two Python versions in one tree. For development builds in a venv that already went wrong, delete the generated `.cpp` for every `.pyx` plus all objects before rebuilding. Related test-environment trap: a scipy built against NumPy 1.x (the fleet base env's 1.10.1) breaks `import cupyx`, so test venvs install `scipy>=1.14,<1.18` (setup.py's `all` extra).

## CUDA surface inventory

This line adds no CUDA surface to port: it is upstream's mature HIP backend plus the dev line's Windows build changes. `surface.py` census at `dc1552a32`: 62 CUDA files; markers device_code 574, kernel 20, launch 2, warp_intrinsic 9, texture 2, driver_api 13, runtime_ptx 13; libraries cusparse 2197, cusolver 1088, cublas 708, nccl 191, thrust 181, cufft 159, curand 122, cub 3. Every library maps through upstream's existing `cupy_backends/hip/*.h` stubs to hipBLAS/rocBLAS, rocSOLVER, hipSPARSE/rocSPARSE, hipFFT/rocFFT, hipRAND, rocThrust, hipCUB and RCCL. The runtime-PTX and driver-API hits are upstream's NVRTC/hiprtc and module-load paths (`cupy/cuda/compiler.py`, `cupy_backends/cuda/api/driver`), handled by hiprtc and `hipModule*`. `surface.json` lists, as components, the dev line's Windows surface (replayed), the release-only surface (R1-R5) and the wheel stage, and records what is scoped out.

## Risk list

1. **ROCm 10.2 on Windows has never built CuPy (high).** Every dev-line Windows build used TheRock 7.14.0a20260612 (HIP 7.14), and 10.2 carries HIP 7.17. Things to re-check:
   - hiprtc's DLL name: `hiprtc0717.dll`, confirmed in the 10.2 Windows core wheel, which matches the dev line's `hiprtc{MAJOR:02d}{MINOR:02d}.dll` formula.
   - The hipcc.exe argument-quoting and hiprtc absolute-name defects: keep the workarounds even if fixed.
   - The MSVC STL helpers.
   - The roctracer/roctx/rccl absence: still absent in the 10.2 Windows wheels.

   Classify a first-launch DLL or 719 error as environment first (AGENTS.md stop discipline).
2. **All-target build (medium risk, real cost).** The three device files have only ever been compiled for one target at a time on 10.2 (CV-CUDA) and for 9 targets upstream on 7.0. gfx1250 and the gfx10xx/gfx115x families are new for rocThrust/hipCUB template instantiation in `cupy_thrust.cu`. If a target fails because of a ROCm library bug rather than a CuPy bug, dropping it is Jeff's call (open question 4): record the error and stop on that question. Build time: 3 files x 25 targets per wheel x 5 Pythons (the device objects are rebuilt per wheel because each wheel starts from a fresh tree). Measure the first wheel and record it.
3. **Runtime needs hipcc and headers (medium).** At the tag (and on `main`), every hiprtc compile first runs `hipcc -x hip -E -v` to collect include directories (`_compile_with_cache_hip`, since upstream #9622) and passes `-I<rocm>/include`. A wheel install whose only ROCm is `rocm[libraries,device]` (core includes `bin/hipcc`, `lib/llvm`, `include/hip`) must compile ElementwiseKernel/ReductionKernel/RawKernel without devel; R2 makes that possible, and the validator proves it in a clean venv. CUB-accelerated reductions (`CUPY_ACCELERATORS=cub`, off by default on HIP), `cupyx.jit.cub` and `cupyx.jit.thrust` include hipCUB/rocThrust headers, which exist only in `rocm[devel]` (about 18 GB expanded). Whether the wheel requires devel is open question 3. Kernels that include C++ standard headers also need the host's libstdc++ headers on Linux, as with upstream's ROCm wheel.
4. **`rocm[device]` resolution on the installing machine (medium).** The `rocm` package is an sdist. Its `device` extra resolves to the installing host's GPU target at install time and is dropped when resolution fails. Without a device package, the first rocBLAS/rocSOLVER/rocFFT call gets `hipErrorInvalidKernelFile` (Open3D-0.20 lesson). Validators install exactly as a user would and run a library call. Windows resolution is unproven.
5. **Library loading from wheels (medium).** R1/R3. This must work from a clean venv with only the wheel and its dependencies, from a cwd outside any source tree, with no `ROCM_HOME`, `LD_LIBRARY_PATH` or activated venv. It must not bind a System32 `amdhip64_7.dll` (Windows) or an `/opt/rocm` runtime instead (`/proc/self/maps`; `GetModuleFileNameW` as in the dev-line notes).
6. **manylinux tag honesty (low).** Build in the manylinux_2_28 container and check `auditwheel show`. TheRock 10.2's own floor is glibc 2.28.
7. **ROCm 10.2 library behavior (low).** The warp-1.14 notes record a 10.2 rocPRIM radix-sort defect (64-bit keys, `end_bit` 64, `begin_bit` > 0). CuPy's thrust sort uses full-width keys, so it is not expected to hit this, but `tests/cupy_tests/sorting_tests` is the detector. The Linux test suite has never run on 10.2 for v14.2.0 (CV-CUDA ran only smokes), so the baseline comparison below decides.
8. **Python 3.10 (low).** The dev line never ran on 3.10 (its base requires 3.11). Syntax is checked; the cp310 wheels get the import and GPU smoke.

## File-by-file change list

- Replayed (17 commits): `cupy/__init__.py`, `cupy/_environment.py`, `cupy/_core/include/cupy/hip_workaround.cuh`, `cupy/cuda/compiler.py`, `cupy_backends/cuda/libs/_cnvrtc.pxi`, `cupy_backends/cupy_lapack.h`, `cupy_backends/hip/{cupy_hip.h,cupy_hip_common.h,cupy_hip_runtime.h,cupy_hipblas.h,cupy_hipsparse.h,cupy_profiler.h,cupy_roctx.h}`, `docs/source/install.rst`, `install/cupy_builder/{_command.py,_compiler.py,_features.py,cupy_setup_build.py,install_build.py}`, with the resolutions above.
- R1: `cupy/_environment.py` (`_setup_win32_dll_directory`).
- R2: `cupy/_environment.py` (`_get_rocm_path`, `_get_hipcc_include_dirs`), `install/cupy_builder/install_build.py` (`get_rocm_path`, Linux branch).
- R3: `cupy/_environment.py`, `cupy/__init__.py`.
- R4: `cupy/_version.py`, `setup.py` (and the marker writer, in `install/cupy_builder/cupy_setup_build.py` beside `_depends.json`/`_wheel.json` handling), `cupy/_environment.py` (`known`).
- R5: `docs/source/install.rst`.
- Release tooling (outside the fork): the cupy-release-tools patch above.

## Build commands

ROCm: TheRock 10.2 Python packages in the job's own venv: `$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel]==10.2.0" "rocm-sdk-device-<gfx>==10.2.0"` (moat-porting, "Installing TheRock wheels into a job"), then `rocm-sdk init`. Do not use the image's 10.1 base SDK for this line. `R=$(rocm-sdk path --root)`. Pre-install `"numpy==2.0.2" "Cython==3.2.4" setuptools wheel build fastrlock` (the release pins; numpy before the first build, per the trap).

### Development build and GPU tests (each validator, its own arch)

```bash
git clone --recurse-submodules -b release/14.2.0.amd0 https://github.com/ROCm/cupy.git cupy-rel    # cccl, dlpack, jitify, xsf
export ROCM_HOME="$R" PATH="$FLEET_VENV/bin:$R/bin:$PATH" CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=<gfx> CUPY_NUM_BUILD_JOBS=$MAX_JOBS
utils/timeit.sh cupy-14.2 compile -- bash -c "cd cupy-rel && python setup.py build_ext --inplace -v"
```

Baseline: the same command in a second clone at `v14.2.0` (unmodified upstream; on Linux it builds against 10.2, as CV-CUDA showed). Windows: the dev line's documented recipe (`git show origin/main:projects/cupy/notes.md`, "Install as a dependency"), with TheRock 10.2 Windows packages from the same index instead of the 7.14 nightly.

### Release wheels

Per the "Wheel build from upstream's release tooling" section: `dist.py --action build --target wheel-linux --cuda rocm-10.2 --python 3.1X --source <fresh --recursive clone of release/14.2.0.amd0>` (or its native-container equivalent) for each Python on the manylinux_2_28 container, and `dist.py --action build --target wheel-win --cuda rocm-10.2 --python 3.1X ...` on the Windows host for each Python. The wheels are built from the head that the gates validated, and identified by sha256.

## Test plan

GPU correctness on each gate platform (wave64, wave32, Windows), at this line's head:

- **Linux (wave64 and wave32), against the upstream baseline** (dev-line Ruling 7 applied to the tag). Build `v14.2.0` unmodified and the release head with the same ROCm 10.2 SDK and target, then run the full suite on both: every subdirectory of `tests/cupy_tests` and `tests/cupyx_tests` (and of `cupyx_tests/scipy_tests`), plus each top-level `test_*.py`, each as its own pytest process. Use the dev line's recipe: `ulimit -c 0`, `CUPY_TEST_GPU_LIMIT=1 CUPY_TEST_FULL_COMBINATION=0`, per-tree `CUPY_CACHE_DIR`, `python -m pytest -n <fits the GPU> -rfEX --timeout 600 -p no:cacheprovider`, with `rocm[devel]` installed so the CUB paths run. Classify every difference. On Linux the release commits change only root discovery, library preloading and packaging, so the expected result is identical failure sets. The release head with the preload active (marker present) must match a run with `LD_LIBRARY_PATH` instead.
- **Windows (gfx1151)**: the dev line's Ruling 3 stages at this head: (ii) all non-texture suites, (iii) the deferred cupyx suites, (iv) texture tests last, one file at a time under `ulimit -c 0`. Upstream cannot build a Windows HIP baseline, so classify against the Linux baselines and the dev line's Windows record (254 failures, 243 identical to Linux upstream). Laptop runs come last, after both Linux gates pass at the same head (standing rule).
- `tests/install_tests tests/import_tests` with `CUPY_INSTALL_USE_HIP=1` on every platform (dev line: 31 passed, 1 skipped).

**Release-artifact validation** (the wheels that will be uploaded, by sha256), on every gate platform:

1. Create a clean venv in the job directory with no ROCm preinstalled. Install the wheel for one Python with `--extra-index-url https://stable.repo.amd.com/rocm/whl-next/`; the dependency resolution itself is under test (risk 4).
2. From a cwd outside any source tree, with no `ROCM_HOME`, no `LD_LIBRARY_PATH` and the venv not activated (`<venv>/bin/python -I`), run `import cupy; cupy.show_config()`. Expect version `14.2.0+rocm10.2.0` and the venv's ROCm.
3. Run the dev line's smoke: elementwise and reduction, RawKernel, hipRAND, rocSOLVER eigvalsh/solve, hipFFT, hipBLAS matmul, hipSPARSE csr@vec, rocThrust sort, nvtx, and profiler start/stop.
4. Confirm the runtime and libraries load from the venv's `_rocm_sdk_core`/`_rocm_sdk_libraries`: `/proc/self/maps` on Linux, the loaded-module list on Windows.
5. Run `cupy-release-tools/release-tests` (upstream's pre-release check) against the installed wheel.
6. If open question 3 rules devel out, also install `rocm[devel]` and confirm `CUPY_ACCELERATORS=cub` reductions work and `R2` picks the devel root.

Each remaining Python version's wheel gets the import plus smoke on at least one platform per OS (all five Linux wheels on one Linux gate; all five Windows wheels on the laptop).

**Non-GPU and CUDA regression set.**
- `tests/install_tests` and `tests/import_tests` pass.
- A CUDA build is unchanged. On the mi355 host (nvcc), build `v14.2.0` and the release head for CUDA Linux (the dev line's comparison method: identical module summary, identical set of extension modules, compile and link command lines identical after path normalization) before the line is presented (standing rule). R4's setup.py change must leave the CUDA wheel's METADATA unchanged.
- The Windows CUDA comparison (dev-line Ruling 4, laptop, CUDA 12.8 no-admin toolkit) covers the replayed build-time changes at the tag. Run it with the Windows stage.

## Open questions

1. **Hosting on ROCm/cupy.** Release assets, the `v14.2.0+rocm10.2.0` tag and the in-fork review PR into `mirror-v14.2` all live on ROCm/cupy. That repository has no releases today. Its master README (gpinkert, 2026-01-31) says the fork exists only to push commits upstream, and Jeff has write access there, not admin. The hosting survey recorded that creating releases there is the fork owner's call. Does Jeff clear this with gpinkert, or should the wheels and tag go elsewhere (and where)? Nothing in this plan's port and validation work depends on the answer. Only `--finish-release` and the asset upload do.
2. **Where the cupy-release-tools changes live.** Options: (a) a patch against tag `v14.2.0` kept in this project's records (`notes-release-tools.md`), applied to a fresh clone at build time (default; nothing new to create); (b) a fork (`ROCm/cupy-release-tools` or AMD-Ecosystem) with a `v14-rocm` branch. Creating a fork is a person's action. (c) Send the ROCm 10.2 / Windows-ROCm configs upstream as a PR to cupy-release-tools after #10467 lands.
3. **Should the wheel require `rocm[devel]`?** Without it, CuPy's default paths work (R2: core carries hipcc, clang and the HIP headers that hiprtc and the include probe need), but CUB-accelerated reductions and `cupyx.jit` cub/thrust need hipCUB/rocThrust headers from devel (about 18 GB expanded). The plan's default: require `rocm[libraries,device]` only, and document `rocm[devel]` as the optional add-on (or offer it as an extra, `cupy-rocm-10-2[devel]`, mirroring upstream's `[ctk]` extra for CUDA).
4. **Target-list fallout.** If any of the 25 Linux or 22 Windows targets fails to compile or test for a reason that is not a CuPy bug, which targets to drop is Jeff's call. The porter records the error and stops on the question.
5. **3.14t.** Upstream's v14.2.0 release builds free-threaded 3.14t wheels for CUDA. The ruling says 3.10-3.14, so this plan builds none. Add it?
6. **Dev-line parity.** R2 (Linux root discovery for the pip SDK) and R3's Windows two-directory case also affect the dev line's users (a non-devel TheRock install). `moat-port` is the head of the open PR #10467 and frozen, so they would be a `moat-fix-10467` round. Whether to run one, and when, is Jeff's call.

## Delta plan

None yet. The Windows wheel build and its 22-target list are handled in the porter's single round. Laptop work is queued last.
