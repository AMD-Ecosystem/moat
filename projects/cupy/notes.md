# cupy notes

## Intake screen (2026-11-04, linux-gfx1100, intake role)

Scope, as ruled by jeffdaily: cupy/cupy already supports ROCm on Linux (HIP backend, `cupy-rocm-7-0` wheels), so this project covers ONLY the Windows ROCm build: TheRock ROCm SDK on Windows with clang-cl as the host compiler. gpu4pyscf's `windows` gate is blocked on it (its record carries an approved windows waiver and `blocked_reason` "cupy-rocm has no Windows distribution"). The port lives on ROCm/cupy, AMD's staging fork for upstream CuPy PRs (`fork_url`, ruled by jeffdaily). `moat-port` already exists there at `18b54de`, which is upstream `main` HEAD as cloned for this screen (2026-11-03 commit). Recommendation: **fork** (the fork exists, so state goes to `screened`).

### Licence

- `python3 utils/licenses.py check cupy/cupy`: `license=MIT tier=1`, cleared to contribute. LICENSE confirms MIT (Preferred Infrastructure / Preferred Networks).
- Submodules (`git clone --depth 1 --recurse-submodules`): `third_party/cccl` (Apache-2.0 with LLVM exception, plus Thrust's listed exceptions), `third_party/dlpack` (Apache-2.0), `third_party/jitify` (BSD-3-Clause, NVIDIA copyright), `third_party/xsf` (BSD-3-Clause, SciPy, plus compatible bundled licences in `LICENSES_bundled.txt`). All permissive.
- `python3 utils/licenses.py scan-nvidia agent_space/cupy-screen`: no NVIDIA proprietary licence text (submodules included).

### Duplicate effort

- cupy/cupy PRs and issues, searched `windows rocm` and `windows hip` (all states): nothing implements Windows ROCm. The only direct request is issue #8374 "need window support for cupy plz" (2024), closed as inactive after kmaehashi asked for the use case. cupy/cupy has no hip/rocm/amd/win branches.
- Upstream code says so outright: `install/cupy_builder/_compiler.py` `DeviceCompilerWin32` raises `RuntimeError('ROCm is not supported on Windows')` when `CUPY_INSTALL_USE_HIP` is set.
- ROCm/cupy, 135 branches: none is Windows work (no branch name matches `win`). The branches are ROCm Linux enablement, IFU and fix branches (`hip/*`, `rocm*`, `IFU-*`, MIOpen integration) plus `moat-port`. ROCm/cupy is the AMD team's own staging fork, so this port sits beside that team's Linux work and does not compete with it. Coordinating with whoever owns ROCm/cupy's upstream PR flow (recent HIP PRs upstream: gpinkert, e.g. #9622, #9746, #9748) is a human question, not a race.
- AMD-Ecosystem: not searched or recommended, per jeff's ruling.

### Viability: what the Windows HIP build needs

The build is Cython + setuptools (`install/cupy_builder/`); `ext_type` is recorded as `setuptools-cuda`. Device sources compiled by the device compiler on HIP are only `cupy/cuda/cupy_cub.cu`, `cupy/cuda/cupy_thrust.cu` and `cupy/random/cupy_distributions.cu`; everything else is Cython-generated C++ built by the host compiler against the HIP headers and the `cupy_backends/hip/*.h` stubs. No MOAT `depends_on`.

Build side (`install/cupy_builder/`):

1. `_compiler.py` `DeviceCompilerWin32.compile` raises for HIP. A Windows `_compile_*_hipcc` path is needed: `hipcc.exe` (TheRock ships it, marked "Legacy") or TheRock's `clang.exe -x hip`. Flags need to match the host CRT: `DeviceCompilerUnix._compile_unix_hipcc` passes `-fPIC`, which does not apply on Windows.
2. Host compiler: setuptools' `msvc` compiler drives `cl.exe` by default. The scope calls for clang-cl, so the planner has to choose how to swap it in (a compiler subclass, or the `CC`/`CXX`-style override that distutils' MSVC compiler does not honour). `install_build.get_compiler_setting` appends GNU `-std=c++14` for HIP on every OS; Windows needs `/std:c++17` (or `-std:c++17` for clang-cl), as the CUDA branch already does.
3. ROCm root: `install_build.get_rocm_path` reads only `ROCM_HOME` (empty string when unset, never `None`). Windows needs `HIP_PATH` and/or the TheRock `rocm-sdk` wheel layout. `get_hipcc_path` already knows `bin/hipcc.exe`.
4. Libraries (`_features.py` `HIP_cuda_nvtx_cusolver`, `HIP_random`, `HIP_cub`, `HIP_thrust`, `HIP_nccl`): link names are `amdhip64 hipblas hipfft hiprand hipsparse rocfft roctracer64 roctx64 rocblas rocsolver rocsparse` plus optional `rccl`. TheRock's `docs/development/windows_support.md` lists rocBLAS, hipBLAS, hipBLASLt, rocSOLVER, hipSOLVER, rocRAND, hipRAND, rocFFT, hipFFT, rocSPARSE, hipSPARSE, hipCUB, rocThrust, rocPRIM and MIOpen as Supported on Windows. RCCL is Unsupported (automatically disabled), and so is the whole rocprofiler family; roctracer and roctx are not listed at all. So:
   - `roctracer64` / `roctx64` are not expected on Windows. `cupy_backends/hip/cupy_profiler.h` (`roctracer_start/stop` for `cudaProfilerStart/Stop`) and `cupy_roctx.h` need a Windows no-op path. `CUPY_NO_NVTX` already exists for the CUDA Windows build without NVTX (`get_compiler_setting`), and roctx can reuse it; the profiler stub needs its own guard.
   - `HIP_nccl` is not `required`, so rccl should drop out when `rccl.h` is absent; confirm at port time.
   - Import-library names on Windows (`amdhip64.lib`, `hipblas.lib`, ...) and the `lib` directory need confirming against a TheRock install; `cupy_setup_build.py` also prepends the old `<rocm>/hipfft/{include,lib}` layout for ROCm >= 4.1, which is harmless when absent.
5. `check_hip_version` / `check_library` compile and run small probes with the host compiler; they have to find the HIP headers and DLLs at build time on Windows too.

Runtime side (`cupy/`, `cupy_backends/`):

6. hiprtc: `cupy_backends/cuda/libs/_cnvrtc.pxi` soft-links hiprtc by Linux soname (`libhiprtc.so.7` for ROCm 7.x, `libamdhip64.so.N` before that). Windows needs the hiprtc DLL name from TheRock (to be read off an install; the HIP runtime DLL is `amdhip64_7.dll`). Without this, no RawKernel, ElementwiseKernel or ReductionKernel compiles, so it is on the critical path for gpu4pyscf.
7. `cupy/_environment.py` `_get_hipcc_include_dirs` runs `hipcc -x hip -E -v /dev/null`, and `cupy/cuda/compiler.py` `_compile_with_cache_hip` calls it on every hiprtc compile (since PR #9622). `/dev/null` does not exist on Windows (`NUL` or a temp file is needed), and the regex expects hipcc's Linux `-v` output format.
8. `_environment._get_rocm_path` falls back from `ROCM_HOME` to `realpath(which hipcc)` to `/opt/rocm`; Windows needs `HIP_PATH` / rocm-sdk discovery. `cupy/_core/_cub_reduction.pyx` calls hipcc at runtime for CUB-based reductions (`-I<rocm>/include`), so hipcc has to be reachable at runtime on Windows, or that path disabled there.
9. DLL loading: Python 3.8+ on Windows does not search `PATH` for an extension module's dependent DLLs. The CUDA Windows build relies on `cuda.pathfinder`, which does not apply to HIP. The HIP build needs an `os.add_dll_directory` on the ROCm `bin` (or the TheRock rocm-sdk wheel's equivalent) before the first `cupy_backends` import. The skill's Windows notes apply: build and run against TheRock, never the Windows HIP SDK; stage `rocm_kpack.dll` alongside `amdhip64_7.dll`; and read a first-launch DLL or 719 error as environment before blaming the port.
10. HIP on Windows does not overlap kernels on separate streams (skill validation reference). Any cupy test that asserts multi-stream concurrency will fail on Windows for that reason alone.

Shared-code note for the planner: items 1-5 and 9 touch `install/cupy_builder` and `_environment.py`, which the CUDA Windows build also uses. The CUDA Windows path must stay unchanged, and the standing rule to compile the CUDA path with real nvcc before presenting applies.

### Questions for jeff (recorded, not decided)

- `fork_default_branch` is recorded as `main`, but ROCm/cupy has no `main` branch: its GitHub default is `master` (`6c4b343`). Upstream cupy/cupy's default is `main`. Whichever branch is the upstream mirror and PR base needs recording; this screen did not change it.
- Gates: the project scope is Windows-only, but `config/arches.toml` requires `wave64`, `wave32` and `windows`. The build-script and `_environment.py` changes are shared with the Linux HIP build, so Linux revalidation is still real evidence against a regression. Whether the Linux gates are owed (or a waiver is suggested) is jeff's call.
- Once cupy-rocm builds on Windows, gpu4pyscf's approved windows waiver and its `windows-gfx1101` block can be revisited, and a `depends_on: cupy` edge could be recorded on gpu4pyscf. That is gpu4pyscf's record and is not edited here.

## Ruling 2026-11-04 (jeff): PR base and mirror
The PR base is upstream cupy/cupy `main`. ROCm/cupy had no `main` (its default `master` stopped at 2026-01-31 when the fork became staging-only), so a `main` branch mirroring upstream was pushed to ROCm/cupy at 6efc0a4. ROCm/cupy's `master` and its default branch are left as they are (not ours to reconfigure). `fork_default_branch` stays `main`. moat-port was cut from upstream main at 18b54de.
- Gates (jeff 2026-11-04): all three gates stay required (wave64, wave32, windows). The Windows work touches code the Linux HIP build shares, so the Linux validations are the regression check for CuPy's existing Linux ROCm build.

## Planner 2026-11-04 (windows-gfx1151)

plan.md and surface.json written against upstream main 6efc0a4 (moat-port 18b54de is 4 commits behind; none touch planned files). Laptop probes against TheRock 7.14.0a20260612 (`rocm-sdk path --root`), no CuPy build:
- hiprtc DLL is `hiprtc0714.dll` (`hiprtc{MAJOR:02d}{MINOR:02d}.dll`); no roctracer/roctx/rccl libs or headers on Windows; all other import libs present.
- cl.exe cannot host-compile `hiprand/hiprand_kernel.h` (C2676/C3861/C2146); clang-cl can. clang-cl ignores setuptools' `/GL`, so only `compiler.cc` needs swapping.
- `hipcc -c` defaults to the static CRT (`RuntimeLibrary=MT_StaticRelease`); `-fms-runtime-lib=dll` gives `MD_DynamicRelease`.
- hipcc on Windows silently targets gfx906 without `--offload-arch`; `--offload-arch=native` fails here; `HCC_AMDGPU_TARGET` is honoured.
- HIP stubs resolved via `ctypes.CDLL(__file__)` need explicit export on Windows (plan risk 1).
- `hipconfig --rocmpath` prints the devel root; `which hipcc` finds the venv shim, so the Linux root heuristic is wrong on Windows.
Eight open questions for jeff are in plan.md.

## Porter round 2026-11-05 (windows-gfx1151, Radeon 8060S, TheRock ROCm 7.14.0a20260612, Python 3.13, MSVC 14.44)

moat-port 18b54de -> f4f78903 (12 commits, fast-forward push to ROCm/cupy). Plan commits 1-9 landed in order; three needed changes found while building got their own commits (8, 9, 10 below), and plan commit 8 (DLL directory) grew the editable-install case.

| # | sha | title |
|---|---|---|
| 1 | d83e33a | Find the ROCm installation on Windows (ROCM_HOME, then `hipconfig --rocmpath`; HIP_PATH NOT honoured, Ruling 1) |
| 2 | 2d2388d | Build host code with clang-cl for HIP on Windows (both compiler instances; `/std:c++17`) |
| 3 | cf9406d | Compile device code with hipcc on Windows (`-fms-runtime-lib=dll`, HCC_AMDGPU_TARGET required) |
| 4 | 186c05c | Build without roctracer and roctx on Windows (`CUPY_NO_NVTX`, `CUPY_NO_ROCTRACER`; profiler start/stop succeed as no-ops, Ruling 2) |
| 5 | 94fa86b | Export the HIP stubs resolved at run time (`CUPY_HIP_EXPORT`: 25 cu*, cudaRuntimeGetVersion, 12 cusparse) |
| 6 | 850bb2f | Load hiprtc by its Windows DLL name (`hiprtc0714.dll`) |
| 7 | a331ca0 | Run hipcc on Windows for runtime compilation (os.devnull, full hipcc path, `--offload-arch=<gcnArchName>`) |
| 8 | b2cb1b3 | NEW: Fix two HIP host headers (`<string>` for std::to_string in cupy_hipblas.h; `rocblas_stride` not `long int` for geqrf in cupy_lapack.h -- LLP64) |
| 9 | 7eb7e38 | NEW: hipcc.exe does not quote forwarded args: drop `-DCYTHON_EXTERN_C=extern "C"` from the Windows device compile; on Windows pass hipcc's default -I dirs only to hiprtc, not to the hipcc backend (MSVC dirs under `Program Files (x86)` split) |
| 10 | a82fe0d | NEW: hiprtc on Windows fails (HIPRTC_ERROR_COMPILATION, empty log) when the program name is an absolute path; use the base name on HIP+win32 |
| 11 | 6fd6150 | Add the ROCm DLL directory before import (keyed on amdhip64 in `_depends.json`; no preloading needed) + copy `_depends.json` into the source tree for in-place/editable HIP builds |
| 12 | f4f7890 | Document building for ROCm on Windows (install.rst subsection, Ruling 5) |

Every change is gated on win32 / `_WIN32` / `ctx.use_hip`, or is identical on Linux (`os.devnull`; `<string>` already transitive; `rocblas_stride` == `long` on LP64; `CUPY_HIP_EXPORT` empty off Windows). CUDA branches untouched except an inserted HIP-only line in `_command.build_extensions`.

### Build recipe (Git Bash inside the x64 Native Tools prompt)

```bash
PY=/c/Users/jdaily/AppData/Local/Programs/Python/Python313/python.exe
$PY -m venv C:/Users/jdaily/cupy-work/venv
C:/Users/jdaily/cupy-work/venv/Scripts/python.exe -m pip install --index-url https://rocm.nightlies.amd.com/v2/gfx1151/ "rocm[libraries,devel]==7.14.0a20260612"
C:/Users/jdaily/cupy-work/venv/Scripts/rocm-sdk.exe init
C:/Users/jdaily/cupy-work/venv/Scripts/python.exe -m pip install "setuptools>=77" wheel "Cython>=3.2,<3.3,!=3.2.6" "numpy>=2.0,<2.7" "scipy>=1.14,<1.19" pytest "hypothesis>=6.37.2,<6.55.0" mpmath packaging
source agent_space/cupy_rocm_env.sh   # venv Scripts + MSVC bin first on PATH, ROCM_HOME=<rocm-sdk path --root>, CUPY_INSTALL_USE_HIP=1, HCC_AMDGPU_TARGET=gfx1151, CUPY_NUM_BUILD_JOBS=12
utils/timeit.sh cupy compile -- python -m pip install -v --no-build-isolation projects/cupy/src      # ~6 min incremental; also -e (editable) verified
```

- `HIP_DEVICE_LIB_PATH` is NOT needed: `hipcc.exe -c` from `<root>/bin` found the device libs without it. `ROCM_HOME` can be omitted (hipconfig fallback); `DISTUTILS_USE_SDK` not set.
- Configure summary: cuda Yes (71460850), cub Yes (400400), nccl No (`rccl.h` absent, optional), random Yes, thrust Yes, dlpack Yes.
- Exports verified: `llvm-objdump -p driver.cp313-win_amd64.pyd` lists cuLaunchKernel/cuModuleLoad..., runtime pyd exports cudaRuntimeGetVersion, cusparse pyd 15 cusparse exports.
- Plan risk 4 (hiprtc fed MSVC STL include dirs) did NOT materialise: elementwise/reduction kernels compile with the full `hipcc -E -v` list. Risk 5: no preloading needed; `GetModuleFileNameW` shows amdhip64_7/hipblas/hiprtc0714/amd_comgr all loaded from `<root>/bin`, not System32. Risk 6: `_depends.json` lands for `pip install .`, NOT for `pip install -e .` (setuptools builds into a temp build_lib) -- fixed in commit 11 and verified (editable import + smoke).
- Build failures hit before commits 8-9 (build1.log): `std::to_string` (cupy_hipblas.h:92), geqrf `long` vs `rocblas_stride` (cupy_lapack.h:139-143), `clang: error: no such file or directory: 'C'` (hipcc.exe quoting). Runtime failure before commit 10: every ElementwiseKernel raised CompileException with an empty log; isolated with a direct hiprtc probe (`k.cu` OK, `C:\...\k.cu` and `C:/.../k.cu` FAIL). Before the -I change in commit 9, the CUB block reduction failed with `clang: error: no such file or directory: 'Files'`.

### Smoke (plan test-plan smoke, all pass, non-editable and editable)

elementwise+reduction, RawKernel, CUB block reduction via runtime hipcc (`set_reduction_accelerators(['cub'])`), hipRAND, rocSOLVER eigvalsh/solve, hipFFT, hipBLAS matmul, hipSPARSE csr@vec, rocThrust sort, nvtx Mark/RangePush/RangePop, profiler start/stop, `cupy.cuda.profile()`. hiprtc compile costs ~1 s per kernel on this laptop; a runtime-hipcc CUB kernel ~1-3 min.

### CUDA Windows no-regression (Ruling 4)

CUDA 12.8 no-admin toolkit (`CUDA_PATH=C:\Users\jdaily\cuda-win\cuda128\Library`, `CUPY_LIBRARY_PATH=...\Library\lib`, `CUPY_NVCC_GENERATE_CODE=arch=compute_90,code=sm_90`, MSVC 14.44, separate venv `C:/Users/jdaily/cupy-work/cudavenv`, `source agent_space/cupy_cuda_env.sh`), `pip wheel -v --no-build-isolation --no-deps` of upstream 18b54de and of moat-port f4f78903 in two clones under C:/Users/jdaily/cupy-work:
- both build (EXIT 0); identical module summary (cuda Yes 12080, cusolver Yes, cub/thrust Yes 300102, jitify Yes, random Yes, dlpack Yes; nccl/nvtx/cutensor/cusparselt No -- headers not in this toolkit);
- identical set of 64 `.pyd` in the wheels;
- all 134 compile/link command lines (`INFO:compilers.C.base`, nvcc `Command:`) identical after normalising the clone path, temp dirs and `CUPY_CACHE_KEY`;
- same warning count (1684) and the same 5 LNK4098 LIBCMT warnings in both.
No GPU run possible. The single-arch gencode is a choice for the comparison only.

### Windows stage (ii) subset run in this round (CUPY_TEST_GPU_LIMIT=1, CUPY_GPU_MEMORY_LIMIT=25%, ulimit -c 0, one pytest process, `-m "not slow and not multi_gpu"`, test_texture.py always --ignore'd)

- `tests/cupy_tests/cuda_tests` at f4f78903: **188 passed, 3 failed, 81 skipped, 28 deselected** (15 s). Failures, none in code this delta touches:
  - `test_memory.py::TestSingleDeviceMemoryPool::test_get_limit` -- artefact of the test's own memory cap (`CUPY_GPU_MEMORY_LIMIT=25%` sets a pool limit; the test expects 0). Passes with the cap unset (verified).
  - `test_memory.py::test_managed_memory_madvise_basic` -- `hipErrorInvalidValue` from the madvise call: HIP managed-memory advice on Windows/APU (plan risk 11). Compare with the linux-gfx1100 baseline.
  - `test_runtime.py::test_pointer_get_memory_type` -- `hostAlloc` pinned memory reports `type == 2` (device) instead of 1 (host) on this Windows APU runtime (plan risk 11). Compare with the linux-gfx1100 baseline.
- First cuda_tests attempt was killed by me before it reached test_texture.py: the `--ignore=tests/...` path was relative to the wrong cwd. The test script (agent_space/cupy_test.sh) now always ignores test_texture.py by absolute path.
- `tests/cupy_tests/core_tests` (minus `fusion_tests` and `test_cub_reduction.py`, see below) at f4f78903, **stopped at 51% for the time budget**: **1145 passed, 25 failed, 170 skipped, 2 xfailed** through `test_ndarray_elementwise_op.py` (`-v`, so per-test lines survive the stop; log C:/Users/jdaily/cupy-work/test-w1-core.log on the laptop). Not yet run: the rest of core_tests from `test_ndarray_elementwise_op.py::test_broadcasted_*` on, `fusion_tests`, `test_cub_reduction.py`.
  - 23 x `test_elementwise.py::TestElementwiseGUFuncLike::*`: the kernels `#include <cupy/xsf/cupy.h>`; hiprtc on Windows is handed the MSVC STL include dirs (from `hipcc -E -v`) and `<complex>` fails: `MSVC ...\include\complex:575: error: call to 'signbit' is ambiguous` (candidates: `hiprtc_runtime.h:1083/1084` device `signbit(float/double)`). **Plan risk 4 materialised** for kernels that include C++ standard headers (xsf special functions, mdspan GUFunc-like kernels). The plan's fallback (filter to clang resource dirs + `<root>/include`) cannot work on its own: xsf's `config.h` includes `<complex>`, `<cmath>`, ... when `__CUDACC__` is not defined, and TheRock ships no libc++ headers. Plain elementwise/reduction kernels are unaffected. NOT fixed in this round -- needs a decision (deferred `hiprtc-win-msvc-stl-complex-signbit`).
  - 2 x `test_ndarray_elementwise_op.py::test_pow_python_scalar_fastpath[3|3.0]`: complex64 `a ** 3` is off by 4.2e-7 relative (`-124.99995-2.98e-6j` vs `-125`), over the test's atol 2e-5 at |216|. Device complex pow accuracy in shared code, not this delta; compare with the linux-gfx1100 baseline.
  - Speed: hiprtc costs ~1 s per kernel here (another workload was compiling on the host at the time), so core_tests alone is a multi-hour run on this laptop; `fusion_tests` managed ~20 tests in 16 min and was stopped. Each runtime-hipcc CUB kernel takes 1-3 min, so `test_cub_reduction.py` was left out (the smoke covers the CUB hipcc path).
- Non-GPU: `tests/install_tests tests/import_tests` with `CUPY_INSTALL_USE_HIP=1`: 31 passed, 1 skipped.
- Stage (ii) is therefore incomplete: rest of W1, all of W2 and W3 are owed by the windows-gfx1151 validator (after the Linux gates, Ruling 3). The test script `agent_space/cupy_test.sh` (laptop) wraps the run.
- Three ROCm defects registered as deferred rocm-bug-report on this project: `hiprtc-win-absolute-program-name`, `hipcc-exe-unquoted-forwarded-args` (both worked around in the port), `hiprtc-win-msvc-stl-complex-signbit` (not worked around).

## Porter round 2026-11-05b (windows-gfx1151): hiprtc + MSVC STL workaround (deferral hiprtc-win-msvc-stl-complex-signbit, ruled `now` by jeff, bounded)

Result: **worked.** Two new commits on the fork clone, on top of f4f78903, **committed locally and NOT pushed** (see "Lock" below):

| # | sha | title |
|---|---|---|
| 13 | 4ccded519 | [ROCm] Declare the as_mdspan friend of CArray as __device__ (`cupy/_core/include/cupy/carray.cuh`, one line) |
| 14 | 694db667f | [ROCm] Supply MSVC STL device helpers for hiprtc on Windows (`cupy/_core/include/cupy/hip_workaround.cuh`, +94 lines guarded by `__HIPCC_RTC__ && _MSC_VER`) |

What was found, in order (each layer only visible once the previous one was fixed):
1. `MSVC complex:575: call to 'signbit' is ambiguous`: `_Ctraits<long double>::_Signbit` calls `std::signbit(long double)`; hiprtc_runtime.h declares only `signbit(float)` and `signbit(double)` (lines 1083/1084). Fix: `static __device__ bool signbit(long double)` forwarding to `__signbit(double)`, plus `namespace std { using ::signbit; }` (the earlier using-declaration in std does not see a later overload). Must precede the first `<complex>` include; `hip_workaround.cuh` is in `cupy_header_list`, which `compile_with_cache` prepends to every CuPy-generated kernel, before the user preamble (`#include <cupy/xsf/...>`). hiprtc on Windows defines `_WIN32`, `_MSC_VER`, `__HIPCC_RTC__`, `__HIP_DEVICE_COMPILE__` (probed); `__CUDACC__` is not defined.
2. `xsf/cupy.h: 'shape_' is a private member of 'CArray<...>'` (21 of 31 GUFuncLike tests). NOT Windows-specific: the friend declaration in carray.cuh lacks `__device__` while `xsf::as_mdspan` is `__device__`; the ROCm 7.14 clang (23) no longer matches them. A minimal standalone repro fails the same with offline `clang++ -x hip --cuda-device-only` for BOTH `--target=x86_64-unknown-linux-gnu` and `x86_64-pc-windows-msvc`, and with `-fno-ms-compatibility -fno-delayed-template-parsing`; adding `__device__` to the friend fixes it. CUDA: nvcc 12.8 `-c` compiles both forms; NVRTC 12.8 compiling the real cupy headers + an `xsf::as_mdspan` kernel FAILS without the change ("A function without execution space annotations ... host functions are not allowed in JIT mode", unless `-default-device`) and PASSES with it. So this is shared code, deliberately unconditional (correct on CUDA, Linux HIP, Windows HIP). It deviates from "Windows-HIP-only" in jeff's brief; it is a separate commit so it can be dropped or sent separately. The Linux validators should check GUFuncLike on Linux ROCm 7.14 (prediction: it fails there without this commit).
3. `ld.lld: error: undefined hidden symbol: _Exp` (voigt_profile): MSVC's complex exp/cosh/sinh call the UCRT helpers `_Exp`, `_Cosh`, `_Sinh`, `_FExp`, `_FCosh`, `_FSinh` (ymath.h), host-only. A plain `extern "C" __device__ short _Exp(...)` definition is refused: `__host__ __device__ function '_Exp' cannot overload __device__ function '_Exp'` (clang's `cuda_wrappers/complex` wraps the STL in `force_cuda_host_device`). Working form: `__device__ __attribute__((weak)) short __cupy_msvc_Exp(double*, double, short) __asm__("_Exp")` plus its definition; same for the other five. Semantics follow the UCRT (microsoft/STL `stl/src/xexp.cpp`, `xcosh.cpp`, `xsinh.cpp`, read for behaviour, not copied): `_Exp` = y*e^x*2^eoff with a power-of-two split for |x|>700 (two-step ln2 reduction with fma), returns 0/1/-1 (zero/inf/finite); `_Cosh`/`_Sinh` = y*cosh/sinh with the exp path for |x|>=22 and the UCRT's NaN/inf/zero cases; the float forms go through double. `weak` so a second definition (e.g. a future multi-program link) cannot collide. Long double helpers (`_LExp`, `_LCosh`, `_LSinh`, `_LDtest`) are not needed by anything instantiated and are not provided.
- Not workable: filtering include dirs (TheRock ships no libc++; xsf `config.h` includes `<complex>`, `<cmath>`, ... whenever `__CUDACC__` is undefined); an MSVC STL macro to avoid `_Ctraits` (none exists). `<cmath>` alone compiles under hiprtc with the MSVC dirs (probed: signbit/exp/cosh on double).
- Scope limit: user `RawKernel`/`RawModule` code is not prefixed with `cupy_header_list` and still hits the bug if it includes `<complex>`; including `<cupy/hip_workaround.cuh>` first is the user-side workaround.

Accuracy probe (`C:/Users/jdaily/cupy-work/msvc_complex_probe.py`, RawModule including hip_workaround.cuh then `<complex>`): std::exp/cosh/sinh of complex<double> and complex<float>, 4008 inputs (re in [-30,30] and [-750,750], im in [-10,10], plus edge values; float re clipped to +-100). 0 mismatches vs NumPy (rtol 1e-13 double, 2e-6 float) over all outputs whose reference is finite and normal (11717 double, 6722 float). Subnormal outputs differ by double rounding (double) or flush to 0 (float; f32 subnormals are flushed on the device here). Where NumPy overflows in an intermediate (cosh/sinh of 710.27-4.72j and 710.5+0.5j) the device result is finite and correct (~1.6e308), which is the point of the helpers.

Tests at the local tip 694db667f (`agent_space/cupy_test.sh`: CUPY_TEST_GPU_LIMIT=1, CUPY_GPU_MEMORY_LIMIT=25%, ulimit -c 0, `-m "not slow and not multi_gpu"`, one pytest process at a time, test_texture.py ignored, no texture tests run):
- `core_tests/test_elementwise.py -k TestElementwiseGUFuncLike`: **31 passed** (was 23 failed / 8 passed at f4f78903; with only the signbit shim: 21 failed / 10 passed).
- cupyx.scipy.special smoke, one file at a time: voigt_profile 1/1 passed, wright_bessel 1/1, ellipk 5/5, spfun_stats 2 passed 1 skipped, dawsn 1 passed 1 failed, sici 2 passed 2 failed, erfi 1 passed 1 failed, lambertw 0/1, digamma 1 passed 6 failed, wofz 0/1. Baseline without the change: every xsf kernel fails at signbit (spfun_stats re-run at baseline: 2 failed, both `signbit is ambiguous`).
- All 12 remaining failures are one error, `no matching function for call to '<fn>'` with `thrust::complex<T>` arguments against `cxx::complex<T>` (= `std::complex<T>`) candidates: xsf `config.h` maps `cxx::complex` to `thrust::complex` only `#if defined(__CUDACC__)`, and no HIP compile defines `__CUDACC__`, so complex-typed xsf functions cannot take CuPy's complex arrays under HIP on ANY OS. Not Windows-specific and not in this delta; expected to reproduce on the Linux gates (to be confirmed by the linux-gfx1100 baseline, Ruling 7). The real-valued digamma tests fail for the same reason (the ufunc's complex loop is compiled with the rest).
- Changing the header invalidates the kernel cache: the first run of each file recompiles (ellipk took ~3 min).

### Lock: commits not pushed (needs a person)

`set-state cupy windows-gfx1151 porting` refused: `illegal transition ported -> porting` (the stage table only allows `ported -> reviewing`). The fork-write lock is free (`port-lock cupy`: no lock held), but there is no porter entry from `ported`, and `port-lock --take` is documented as a person's decision, so the porter did not push moat-port, did not advance head and did not change state. To land it: a person takes the lock (`python3 utils/moatlib.py port-lock cupy --take windows-gfx1151`) or otherwise rules how a porter adds commits at `ported`; then fast-forward push moat-port f4f78903 -> 694db667f, `advance-head`, release. The two commits live only in the laptop clone `D:/Develop/moat/agent_space/wt-cupy/projects/cupy/src` (branch moat-port, 2 ahead of origin/moat-port). jargon.py: no hits in the two new commits (its existing hits are in upstream history). The CUDA Windows build comparison (Ruling 4) was not rerun: carray.cuh is a run-time header, not compiled at build time, and hip_workaround.cuh is HIP-only; NVRTC evidence above.

### ROCm bug report drafts (not filed)

Reproducer files on the laptop: `D:/Develop/moat/agent_space/cupy-rocm-bugs/` (hiprtc_repro.cpp, repro_signbit.cu, repro_exp.cu, repro_cmath.cu, k.cu, shim.h, hipcc_quote.py, q.cu, `dir with space/hdr.h`). All three confirmed on this laptop 2026-11-05 with TheRock ROCm 7.14.0a20260612 (pip `rocm[libraries,devel]`, gfx1151), HIP 7.14.60850-1b2a555677, AMD clang 23.0.0git (llvm-project 52226beb248f), comgr daab70a62bfc, MSVC 14.44.35207, Windows SDK 10.0.22621, Windows 11.

The host program shared by drafts 1 and 2 (`hiprtc_repro.cpp`), built with `clang-cl /EHsc /MD /std:c++17 -D__HIP_PLATFORM_AMD__ -I<rocm>\include hiprtc_repro.cpp hiprtc.lib`:

```cpp
// hiprtc_repro <source.cu> <program name> [hiprtc options...]
#include <hip/hiprtc.h>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
int main(int argc, char** argv) {
  std::ifstream f(argv[1]);
  std::stringstream ss;
  ss << f.rdbuf();
  std::string src = ss.str();
  hiprtcProgram prog;
  hiprtcCreateProgram(&prog, src.c_str(), argv[2], 0, nullptr, nullptr);
  std::vector<const char*> opts(argv + 3, argv + argc);
  hiprtcResult rc = hiprtcCompileProgram(prog, (int)opts.size(), opts.data());
  size_t n = 0;
  hiprtcGetProgramLogSize(prog, &n);
  std::string log(n, '\0');
  hiprtcGetProgramLog(prog, &log[0]);
  std::printf("hiprtcCompileProgram: %s\n%s\n", hiprtcGetErrorString(rc), log.c_str());
  return rc != HIPRTC_SUCCESS;
}
```

#### Draft 1: hiprtc on Windows cannot compile `<complex>` from the MSVC STL

Title: [hiprtc][Windows] `#include <complex>` fails: `call to 'signbit' is ambiguous` (MSVC STL), then `undefined hidden symbol: _Exp`

On Windows, hiprtc compiles device code against whatever C++ standard library the include path provides, and ROCm ships no libc++ headers there, so a kernel that includes `<complex>` is compiled against the MSVC STL (the include dirs `hipcc -x hip -E -v NUL` reports: clang `cuda_wrappers`, the clang resource dir, MSVC `include`, the Windows SDK `ucrt`, ...). That fails in two ways. Libraries that compile C++ kernels at run time (CuPy, through SciPy's xsf special-function headers and its mdspan-based kernels) hit this on every kernel that includes a standard header.

Kernel `repro_signbit.cu`:

```cpp
#include <complex>
extern "C" __global__ void k(double* a) { a[0] = std::abs(std::complex<double>(a[0], a[1])); }
```

Run with the MSVC include dirs as `-I` options (here the 12 unique dirs from `hipcc -x hip -E -v NUL`): `hiprtc_repro.exe repro_signbit.cu repro_signbit.cu --offload-arch=gfx1151 -I<dir1> ... -I<dir12>`

```
hiprtcCompileProgram: HIPRTC_ERROR_COMPILATION
In file included from ...\comgr-XXXX\input\repro_signbit.cu:1:
In file included from ...\_rocm_sdk_devel\lib\llvm\lib\clang\23\include\cuda_wrappers\complex:82:
C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\include\complex:575:16: error: call to 'signbit' is ambiguous
  575 |         return (::std:: signbit)(_Left);
...\comgr-XXXX\include\hiprtc_runtime.h:1083:75: note: candidate function
 1083 | static __attribute__((device)) inline __attribute__((always_inline)) bool signbit(float __x) { return ::__signbitf(__x); }
...\comgr-XXXX\include\hiprtc_runtime.h:1084:75: note: candidate function
 1084 | static __attribute__((device)) inline __attribute__((always_inline)) bool signbit(double __x) { return ::__signbit(__x); }
1 error generated when compiling for gfx1151.
```

The call is `_Ctraits<long double>::_Signbit`, i.e. `std::signbit(long double)`; hiprtc_runtime.h declares only the float and double overloads, so the long double argument is ambiguous. With that worked around (a `signbit(long double)` overload declared before `<complex>`, `shim.h`, passed as `-include shim.h`), the next failure is at link, from `repro_exp.cu`:

```cpp
#include <complex>
extern "C" __global__ void k(double* a) { auto z = std::exp(std::complex<double>(a[0], a[1])); a[0] = z.real(); a[1] = z.imag(); }
```

```
hiprtcCompileProgram: HIPRTC_ERROR_COMPILATION
ld.lld: error: undefined hidden symbol: _Exp
>>> referenced by ...\comgr-1844-1-15d9fb\input\repro_exp.o:(k)
```

MSVC's `std::exp`, `cosh` and `sinh` for `complex<float>` and `complex<double>` call the UCRT helpers `_Exp`, `_Cosh`, `_Sinh`, `_FExp`, `_FCosh`, `_FSinh` (declared in `ymath.h`), which have no device definition. `<cmath>` alone compiles (`repro_cmath.cu`: `std::signbit`, `std::exp`, `std::cosh` on double).

Expected: `<complex>` compiles and links for the device under hiprtc on Windows, as it does on Linux with libstdc++.

What a fix could look like: (a) in hiprtc_runtime.h (and the HIP clang wrapper headers, if offline compilation is affected the same way), when targeting the MSVC environment, add `signbit(long double)` and device definitions of the six UCRT helpers (`y * exp(x) * 2^eoff`, `y * cosh(x)`, `y * sinh(x)` with the UCRT's overflow avoidance and special-value handling), the way the clang CUDA/HIP wrapper headers already supply device versions of other C runtime functions; or (b) ship libc++ headers with ROCm on Windows and have hiprtc use them for device code. A user-side workaround that works today: a header included before `<complex>`, guarded by `__HIPCC_RTC__ && _MSC_VER`, providing the overload and the six helpers as `__device__ __attribute__((weak))` functions bound to the C names with `__asm__("_Exp")` etc. (a plain `extern "C" __device__ _Exp` definition is rejected, because `cuda_wrappers/complex` forces the STL declarations to `__host__ __device__`).

#### Draft 2: hiprtc on Windows fails with an empty log when the program name is an absolute path

Title: [hiprtc][Windows] `hiprtcCompileProgram` returns HIPRTC_ERROR_COMPILATION with an empty log when the program name is an absolute path

`hiprtcCreateProgram`'s `name` argument names the program (it is used in diagnostics). On Windows, an absolute path there makes the compile fail with no log; the same source compiles with a relative name. CuPy and similar libraries pass the full path of a cache file as the name.

Kernel `k.cu`:

```cpp
extern "C" __global__ void k(float* a) { a[threadIdx.x] += 1.0f; }
```

```
> hiprtc_repro.exe k.cu C:\Users\me\k.cu --offload-arch=gfx1151
hiprtcCompileProgram: HIPRTC_ERROR_COMPILATION

> hiprtc_repro.exe k.cu k.cu --offload-arch=gfx1151
hiprtcCompileProgram: HIPRTC_SUCCESS
```

`C:/Users/me/k.cu` fails the same way; `sub\k.cu` and `sub/k.cu` succeed. Same result with `AMD_COMGR_USE_VFS=0`. With `AMD_COMGR_EMIT_VERBOSE_LOGS=1 AMD_COMGR_REDIRECT_LOGS=stderr` the only signal is `AMD_COMGR_ACTION_COMPILE_SOURCE_TO_RELOCATABLE ... ReturnStatus: AMD_COMGR_STATUS_ERROR`, with no diagnostic. A successful compile reports its source as `...\comgr-XXXX\input\k.cu`, so the likely cause is joining comgr's temporary input directory with an absolute Windows name (a drive letter inside a path), which is harmless on Linux (`/tmp/x/input//home/...`) and invalid on Windows.

Expected: any name compiles, or at least an error says the name is invalid. A fix: use only the file name component (or a sanitized name) for the temporary file and keep the full name for diagnostics.

#### Draft 3: hipcc.exe does not quote the arguments it forwards to clang

Title: [hipcc][Windows] `hipcc.exe` splits forwarded arguments that contain spaces or quotes

`hipcc.exe` rebuilds the clang command line as one string without quoting the arguments it forwards, so an argument that contains a space or a double quote is split when clang parses its command line. A define such as `-DEXTERN_C=extern "C"` and an include directory under `C:\Program Files (x86)\...` (where the MSVC and Windows SDK headers live) both break.

`hipcc_quote.py` passes the same argument vector (a list, so each element is one argv entry) to `hipcc.exe` and to `clang++.exe`:

```python
args = ['-x', 'hip', '--offload-arch=gfx1151', '-c', 'q.cu', '-o', 'q.o',
        '-DEXTERN_C=extern "C"', '-I' + os.path.join(here, 'dir with space')]
```

with `q.cu` (and `dir with space/hdr.h` defining `HDR_OK`):

```cpp
#include <hip/hip_runtime.h>
#include "hdr.h"
EXTERN_C __global__ void k(float* a) { a[threadIdx.x] += HDR_OK; }
```

```
hipcc.exe rc 1
clang: error: no such file or directory: 'C'
clang: error: no such file or directory: 'with'
clang: error: no such file or directory: 'space'
failed to execute:""...\lib\llvm\bin\clang.exe"   --offload-arch=gfx1151 -O3  -x hip -c "q.cu" -o "q.o" -DEXTERN_C=extern "C" -IC:\Users\me\rtcbug\dir with space"

lib\llvm\bin\clang++.exe rc 0
```

Expected: hipcc forwards each argument unchanged, as clang++.exe receives it. A fix: quote each forwarded argument for the Windows command line (surround with `"` and escape embedded `"` and trailing backslashes per the CommandLineToArgvW rules), or start clang with an argument vector instead of a joined string.

## Review 2026-11-06 (linux-gfx1100, reviewer)

Scope: `git diff 18b54de...694db667f` on ROCm/cupy `moat-port` (14 commits), pr-review skill, with each finding re-checked against the code. Verdict: **changes requested** (1 finding).

### Port Correctness

1. **The Windows ROCm root is found only when `hipconfig` is on `PATH`.** See `cupy/_environment.py:240` and `install/cupy_builder/install_build.py:71`: both call `shutil.which('hipconfig')`. TheRock installs `hipconfig.exe` as a console script in the venv's `Scripts` directory (plan, feasibility probe), and that directory is on `PATH` only when the venv is activated. Suppose a user runs `C:\venv\Scripts\python.exe -c "import cupy"` without activating (an IDE, a scheduled task, a service) and has not set `ROCM_HOME`, which install.rst calls optional. Then `get_rocm_path()` returns None and `_setup_win32_hip_dll_directory` (`cupy/_environment.py:614-616`) returns silently without adding `<root>/bin`. The first extension import then fails with a bare `DLL load failed`, and nothing names ROCm or `ROCM_HOME`. hiprtc and runtime hipcc are left without a root as well. The same happens at build time with `--no-build-isolation` from an unactivated venv: it fails with `clang-cl could not be found: lib\llvm\bin\clang-cl.exe`. Fix, within Ruling 1 (still `ROCM_HOME`, then `hipconfig --rocmpath`): when `which` finds nothing on `PATH`, also look for `hipconfig` in `sysconfig.get_path('scripts')` of the running interpreter, in both helpers. Optionally, also make the HIP branch of the Windows DLL-load diagnostic (`_diagnose_win32_dll_load`) name `ROCM_HOME`. This was found by reading the code; it was not reproduced here, because this host has no Windows. The windows-gfx1151 porter should reproduce it with an unactivated venv before and after the fix.

### Checked, with no finding (evidence for the next stage)

- Every builder and runtime change is gated on win32, `_WIN32`, `ctx.use_hip` together with win32, or `__HIPCC_RTC__ && _MSC_VER`, or is identical on Linux: `os.devnull`; `CUPY_HIP_EXPORT` is empty off Windows; `rocblas_stride` is `int64_t`, which is `long` on LP64, and `cupy_lapack.h:136` sits inside the HIP-only branch; `<string>` was already pulled in transitively; adding the `cupy_hip_common.h` include to `cupy_hipsparse.h` leaves the build identical (below). The `_command.py` `_depends.json` copy sits inside `if sys.platform == 'win32'`. Every caller of `get_rocm_path` is HIP-gated, so the CUDA Windows build never runs `hipconfig`. The CUDA Windows branches (the nvcc `DeviceCompilerWin32.compile` path, the `/std:c++17` and NVTX logic) are byte-identical; the porter's laptop comparison at f4f78903 (134 identical command lines) covers every build-time change, and 4ccded519 and 694db667f touch only run-time headers (`carray.cuh` is read by NVRTC and hiprtc only; it is never compiled at build time).
- Export set compared against the lookups: every `.get()` name in `_driver_extern.pxi` and `_runtime_softlink.pxi`, and every name in `cusparse.pyx` that has a HIP stub, carries `CUPY_HIP_EXPORT`. The `cusparseSpGEAM*` names have no HIP stub on any OS, so behaviour is unchanged. The cuSOLVER and cuFFT SoftLinks do not resolve against `__file__` on HIP.
- The MSVC STL helpers in `hip_workaround.cuh` were compared with the UCRT behaviour (microsoft/STL `xexp.cpp`, `xcosh.cpp`, `xsinh.cpp`). The return codes are 0/1/-1 for zero, infinity and finite (as `_Dscale`). The ln2 hi/lo split constants are the fdlibm values. The NaN, infinity and zero cases of `_Cosh` and `_Sinh` match, and the switch to the exp path at |x| >= 22 adds error below double epsilon (e^-44). The block is inert on Linux and for CUDA (`__HIPCC_RTC__ && _MSC_VER`).
- Commit hygiene: all 14 titles start with `[ROCm]` and are at most 72 characters; no Co-Authored-By trailer; every body has an AI disclosure and a Test Plan; ASCII only; `python3 utils/jargon.py --port cupy` reports clean (it needs a local `main` ref in the clone: `git -C projects/cupy/src branch main origin/main`).

### Linux HIP no-change check (this host: TheRock pip ROCm, HIP 7.16.26385, AMD clang 24.0.0git, gfx1100 W7800, Python 3.11, Cython 3.2.9, numpy 2.4.6)

The commands below build the port and the baseline in-place, in two worktrees under `agent_space/` (`wt-port` at 694db667f and `wt-base` at 18b54de). The same command was run in each tree, with the job venv and `CUPY_NUM_BUILD_JOBS=16`:

```bash
export ROCM_HOME=/opt/python-3.11-venv/lib/python3.11/site-packages/_rocm_sdk_devel
export PATH="$ROCM_HOME/bin:$PATH" LD_LIBRARY_PATH="$ROCM_HOME/lib" CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx1100
utils/timeit.sh cupy compile -- bash -c "cd <wt> && python setup.py build_ext --inplace -v"
```

- Both trees build (EXIT 0) with the same configure summary: cuda Yes 71626385, cub Yes 400700, nccl Yes 23007, random Yes, thrust Yes, dlpack Yes. Both produce the same set of 128 `.so` files and the same warning count (472).
- All 132 compile and link command lines are identical, once the tree path and `CUPY_CACHE_KEY` (a source hash) are normalised. The dynamic symbol tables of all `.so` files are identical apart from the three path-derived `__hip_cuid_*` symbols.
- Smoke, run with `PYTHONPATH=<wt>` and `ulimit -c 0` on the pinned GPU: plan smoke (elementwise, reduction, RawKernel, CUB via runtime hipcc, hipRAND, rocSOLVER, hipFFT, hipBLAS, hipSPARSE, rocThrust, nvtx, profiler), plus complex exp at 700.5+0.5j against NumPy. **Pass on both.**
- `tests/install_tests tests/import_tests` with `CUPY_INSTALL_USE_HIP=1`: 31 passed, 1 skipped, on both.
- Shared commit 4ccded519, `python -m pytest tests/cupy_tests/core_tests/test_elementwise.py -k TestElementwiseGUFuncLike`: base **21 failed, 10 passed** (111 x `'data_'/'shape_' is a private member of 'CArray<...>'`), port **31 passed**. The porter's prediction is confirmed: the bug is not specific to Windows, and Linux ROCm needs the fix too. The full Linux baseline (Ruling 7) remains the validators' work.

## Porter round 2026-11-06 (windows-gfx1151): review finding 1 (hipconfig lookup without an activated venv)

moat-port 694db667f -> **24a62ef95** `[ROCm] Find hipconfig without an activated environment on Windows` (one new commit, fast-forward push, no amend). Files: `cupy/_environment.py`, `install/cupy_builder/install_build.py`, `docs/source/install.rst` (+40/-15).

Change (Ruling 1 kept: ROCM_HOME, then hipconfig; HIP_PATH still ignored): both `_get_win32_rocm_path` helpers fall back to `shutil.which('hipconfig', path=sysconfig.get_path('scripts'))` when hipconfig is not on PATH. When no root is found, a HIP build warns at import (`_setup_win32_hip_dll_directory`, text names ROCM_HOME and `rocm-sdk path --root`), `_diagnose_win32_dll_load` prints `ROCm Path:` plus the same hint for a HIP build (CUDA builds keep `CUDA Path:`), and `configure_msvc_for_hip` raises a ROCM_HOME-naming error instead of the relative clang-cl path. All in win32-only / HIP-only functions; Linux and CUDA builds unchanged (no CUDA compile-command change, so the nvcc comparison of Ruling 4 is not affected).

Reproduction (unactivated: `env -u ROCM_HOME -u VIRTUAL_ENV PATH="/c/Windows/System32:/c/Windows" C:/Users/jdaily/cupy-work/venv/Scripts/python.exe ...`; build PATH = MSVC bin + /usr/bin + Windows dirs):
- Symptom 1 differs from the review's prediction: there is no bare `DLL load failed` here. System32 carries the display driver's `amdhip64_7.dll` (HIP 7.12, runtime 71260602), so `import cupy` succeeds against that DLL and the first kernel fails with `RuntimeError: CuPy failed to load hiprtc0712.dll` (the hiprtc name is derived from the runtime version). Any machine with an AMD driver behaves this way, which is worse than a load failure: CuPy would run on the System32 runtime. After the fix: `amdhip64_7.dll` and `hiprtc0714.dll` load from `<root>\bin` (runtime 71460850), and kernels run.
- Symptom 2 reproduced exactly: `pip install -v --no-build-isolation --no-deps -e .` -> `RuntimeError: clang-cl could not be found: lib\llvm\bin\clang-cl.exe`. After: EXIT 0, clang-cl from `<root>\lib\llvm\bin` (log C:/Users/jdaily/cupy-work/build-unact-after.log).
- No-root path, checked by hiding hipconfig from `shutil.which` (C:/Users/jdaily/cupy-work/noroot_probe.py, noroot_build_probe.py): import warning shown, diagnostic prints `ROCm Path: None` + hint, the build helper raises the ROCM_HOME message.
- Gotcha: any setup.py run (even a failing build) clears `cupy/.data` (upstream `prepare_wheel_libs`), deleting `_depends.json` from an editable install's source tree. The HIP DLL directory is then silently not added and CuPy binds the System32 driver runtime (as above) until the next successful build. Seen here after the failed "before" build. Upstream behaviour, not changed.

Tests at 24a62ef95 (laptop, ulimit -c 0, one pytest process, no texture tests):
- smoke.py from the unactivated venv, ROCM_HOME unset: all pass (elementwise+reduction, RawKernel, CUB via runtime hipcc, random, eigvalsh/solve, FFT, matmul, sparse, sort, nvtx, profiler).
- `agent_space/cupy_test.sh cuda-hipconfig tests/cupy_tests/cuda_tests`: **188 passed, 3 failed, 81 skipped, 28 deselected**, same three known failures as at f4f78903 (test_get_limit from the memory cap, madvise, pointer memory type).
- `tests/install_tests tests/import_tests`: 31 passed, 1 skipped.
- flake8 on the two files: only pre-existing F824 in install_build.py.
- jargon.py --port cupy: clean, after pointing the clone's local `main` at the upstream base 18b54de. ROCm/cupy's own `main` is NOT an upstream mirror (32k commits off), so `git branch main origin/main`, as the review note suggests, gives 20 false hits from upstream history.

## Review 2026-11-06b (linux-gfx1201, reviewer)

Scope: `git diff 694db667f...24a62ef95` on ROCm/cupy `moat-port` (one commit, `[ROCm] Find hipconfig without an activated environment on Windows`), pr-review skill, each point re-checked against the code. Verdict: **review passed**, no findings. The commit resolves finding 1 of the 2026-11-06 review within Ruling 1: the lookup order is still ROCM_HOME, then `hipconfig --rocmpath`, and HIP_PATH is not read anywhere.

### Checked, with no finding

- Every behavioural change is Windows- or HIP-only:
  - `cupy/_environment.py`: `_get_win32_rocm_path` is called only under `_PLATFORM_WIN32` (`_get_rocm_path`, line 221). `_setup_win32_hip_dll_directory` returns early off win32, and the new warning sits after the `_is_win32_hip_build` check, so a CUDA Windows import is unchanged. `_diagnose_win32_dll_load` is reached only from `_diagnose_import_error` under `sys.platform == 'win32'`. For a CUDA build it emits the same lines as before (`''`, `''`, `CUDA Path: ...`, `DLL dependencies:`).
  - `install/cupy_builder/install_build.py`: `_get_win32_rocm_path` is reached only under `PLATFORM_WIN32` (line 63). `configure_msvc_for_hip` has two callers, `_command.py:221` (win32 MSVC and `ctx.use_hip`) and `cupy_setup_build.py:540` (`ctx.use_hip and PLATFORM_WIN32`). On every OS, the only new effect is `import sysconfig` (stdlib).
- `if not rocm_path` in `configure_msvc_for_hip` covers both the `''` the build helper returns and an empty ROCM_HOME. The runtime `get_rocm_path` caches None correctly: its sentinel is `''`.
- I exercised the logic on Linux with `sysconfig.get_path('scripts')` mocked to a directory holding a fake `hipconfig`, `PATH=/nonexistent` and ROCM_HOME unset (`agent_space/probe_lookup.py`):
  - Both helpers return the fake root.
  - With no scripts directory, the runtime helper returns None and the build helper returns `''`.
  - `configure_msvc_for_hip` raises the ROCM_HOME message.
  - `_setup_win32_hip_dll_directory`, forced to win32 with an `amdhip64_7.dll` depends list, emits the ROCM_HOME warning.
- `shutil.which(..., path=...)` applies PATHEXT on Windows. A venv's `sysconfig.get_path('scripts')` is `<venv>\Scripts`. Searching the current directory first is unchanged from the existing on-PATH lookup.
- Commit hygiene: the title is 65 characters with `[ROCm]`. There is no Co-Authored-By or noreply trailer. The body has an AI disclosure and a Test Plan with fenced commands. The body and the diff are ASCII. `python3 utils/jargon.py --port cupy` reports clean, with the clone's local `main` at 18b54de. That follows the porter's correction: ROCm/cupy's `main` is not an upstream mirror, so `branch main origin/main` is wrong.
- install.rst: the added sentence describes the lookup as the code implements it.

### Linux HIP no-change check (this host: gfx1201, TheRock pip ROCm, HIP 71626385, Python 3.11.17, Cython 3.2.9, numpy 2.4.6 in the job venv)

The same command was run in two worktrees, `agent_space/wt-base` (694db667f) and `agent_space/wt-port` (24a62ef95):

```bash
export ROCM_HOME=/opt/python-3.11-venv/lib/python3.11/site-packages/_rocm_sdk_devel
export PATH="$FLEET_VENV/bin:$ROCM_HOME/bin:$PATH" LD_LIBRARY_PATH="$ROCM_HOME/lib" CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx1201 CUPY_NUM_BUILD_JOBS=12
utils/timeit.sh cupy compile -- bash -c "cd <wt> && python setup.py build_ext --inplace -v"
```

- Both trees build (EXIT 0) with the same configure summary: cuda Yes 71626385, cub Yes 400700, nccl Yes 23007, random, thrust and dlpack Yes. Both have 455 warnings and 64 `.so` files.
- All 516 compile and link command lines are identical after normalising the tree path and `CUPY_CACHE_KEY`. The `nm -D --defined-only` output for every `.so` is identical (6930 lines), with `__hip_cuid_*` excluded.
- Smoke on the port tree, under `ulimit -c 0` with `HIP_VISIBLE_DEVICES=0`, importing cupy with warnings set to errors: **pass**. It covered elementwise, reduction, RawKernel, CUB, random, eigvalsh/solve, FFT, sparse matmul, sort, nvtx, profiler, and complex exp at 700.5+0.5j against NumPy.
- `tests/install_tests tests/import_tests`: 31 passed, 1 skipped.
- Host noise, unrelated to the port: when cupyx.scipy.sparse imports SciPy, the image's shared scipy 1.10 (built for numpy 1.x) prints `_ARRAY_API not found`. cupyx catches the error and carries on.
- No CUDA compile was run. The commit changes no compiled source and no CUDA build path, and the build helper's new branch is HIP-only, so the nvcc comparison of Ruling 4 still applies.

### Porter note: a failed setup.py run removes `cupy/.data/_depends.json`

Confirmed by reading the code. `prepare_wheel_libs` (`install/cupy_builder/cupy_setup_build.py:481-490`) runs from `setup.py:53` on every invocation, before any build, and runs `rmtree` on `cupy/.data`. The Windows-only copy in `_command.py:257-271` restores `_depends.json` only after a successful `build_ext`.

**The port should not guard against it** (no finding):
- It affects only a source tree used in place (editable or `--inplace` builds) after a failed run. Wheels and regular installs carry their own `cupy/.data` in site-packages, and the next successful build restores the file.
- This is upstream behaviour, and it already affects CUDA Windows the same way: with no `_depends.json`, the import diagnostic is silently dropped.
- A guard would need a HIP marker that survives the `rmtree`. Either another file outside `.data`, or importing a compiled module to ask `is_hip` before the DLL directory exists, which is the very load this function enables. That adds upstream-visible surface to fix a transient developer-tree state that upstream's own build creates.
- It is enough to keep this in notes as a gotcha for anyone validating on Windows: after a failed build, rebuild before testing, or CuPy binds the driver's System32 `amdhip64_7.dll`.

## CUDA compile check (Linux) at 24a62ef95

2026-11-06, linux-gfx950 fleet host, no role taken and no state changed (Ruling 4 no-regression evidence for the Linux CUDA path). CUDA 12.8 (`nvcc` V12.8.93, `/usr/local/cuda-12.8`), g++ 13.3.0, Python 3.11.17, Cython 3.2.9, numpy 2.4.6, setuptools 79.0.1 in the job venv. No NVIDIA driver or GPU on the host; nothing was run on a GPU.

Two worktrees of one ROCm/cupy clone, `wt-base` at upstream 18b54de and `wt-port` at moat-port 24a62ef95 (submodules cccl 4ee3a7b, dlpack cd0d5e4, jitify 1a0ca0e, xsf 2e1e697 in both), built in parallel with the same script:

```bash
export TMPDIR=<job>/cudachk/tmp-<wt>
export CUDA_PATH=/usr/local/cuda-12.8 PATH=$FLEET_VENV/bin:/usr/local/cuda-12.8/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64 LIBRARY_PATH=/usr/local/cuda-12.8/lib64/stubs
export CUPY_NVCC_GENERATE_CODE=arch=compute_80,code=sm_80 CUPY_NUM_BUILD_JOBS=48
unset CUPY_INSTALL_USE_HIP ROCM_HOME
cd <wt> && python -m pip wheel -v --no-build-isolation --no-deps -w <job>/cudachk/whl-<wt> .
```

- `LIBRARY_PATH=.../lib64/stubs` is needed on a host without the NVIDIA driver: without `libcuda.so` the jitify configure probe fails to link and the build aborts with `Your CUDA environment is invalid` (seen identically in both trees on the first attempt).
- Both build (EXIT 0, about 135 s each). Identical configure summary: cuda Yes (12080), cusolver Yes, nvtx Yes, cub Yes (300102), jitify Yes (1a0ca0e), random Yes, thrust Yes (300102), dlpack Yes; nccl, cutensor, cusparselt No (headers not in this toolkit).
- All 133 compile and link command lines are identical after normalising the tree path, the temp dir and `CUPY_CACHE_KEY` (sorted, byte-compared): 65 g++ compiles, 65 g++ links, 3 nvcc compiles (`cupy_cub.cu`, `cupy_thrust.cu`, `cupy_distributions.cu`). `CUPY_CACHE_KEY` differs as expected (c5550207 vs bad50f9b), since the port changes `carray.cuh` and `hip_workaround.cuh`.
- Same warning lines (255 each, identical after path normalisation).
- Wheels: identical file list (65 `.so`). `nm -D --defined-only` of every `.so` identical (2247 lines), and the `NEEDED` entries are identical. The only files that differ are the expected run-time sources: `cupy/__init__.py`, `cupy/_environment.py`, `cupy/cuda/compiler.py`, `carray.cuh`, `hip_workaround.cuh` (plus `RECORD`).
- Verdict: **no CUDA Linux build regression at 24a62ef95.** Build trees, wheels and worktrees under the job directory were deleted afterwards.
## Validation 2026-11-06 (linux-gfx90a, validator): full upstream baseline per Ruling 7

Port: ROCm/cupy `moat-port` at **24a62ef95**. Baseline: upstream **18b54de** (merge base). Host: MI210-class gfx90a (`gfx90a:sramecc+:xnack-`, wave64), TheRock pip ROCm (rocm-sdk 10.1.0, HIP runtime 71626385, hipconfig 7.16.26385), Python 3.11.17, Cython 3.2.9, numpy 2.4.6, scipy 1.17.1, pytest 7.3.2, pytest-xdist 3.3.1, pytest-timeout, hypothesis 6.54.6, optuna (all in the job venv).

### Build (same toolchain and flags for both trees)

```bash
export ROCM_HOME=<venv>/../_rocm_sdk_devel     # rocm-sdk devel root of the venv
export PATH="$VENV/bin:$ROCM_HOME/bin:$PATH" LD_LIBRARY_PATH="$ROCM_HOME/lib"
export CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx90a CUPY_NUM_BUILD_JOBS=32
utils/timeit.sh cupy compile -- bash -c "cd projects/cupy/src && python setup.py build_ext --inplace -v"   # port
(cd agent_space/wt-base && python setup.py build_ext --inplace -v)                                          # baseline worktree at 18b54de
```

Both EXIT 0, identical configure summary (cuda Yes 71626385, cub Yes 400700, nccl Yes 23007, random Yes, thrust Yes, dlpack Yes), 472 warnings each, the same 64 `.so` files. Plan smoke (elementwise, reduction, RawKernel, CUB, hipRAND, rocSOLVER, hipFFT, hipBLAS, hipSPARSE, rocThrust, nvtx, profiler) passes on both. `tests/install_tests tests/import_tests` (CUPY_INSTALL_USE_HIP=1): 31 passed, 1 skipped on both.

### Full test suite

Every subdirectory of `tests/cupy_tests` and `tests/cupyx_tests` (and of `cupyx_tests/scipy_tests`), plus each top-level `test_*.py`, as its own pytest process, one process at a time, alternating port and baseline per target. No marker filter (slow tests included; multi_gpu tests skip under the GPU limit). The GPU (64 GB) peaked near 8 GB with 16 workers, so `-n 16` was used (`-n auto` would have meant 128 contexts on one GPU). Environment as upstream's ROCm CI (`.pfnci/linux/tests/rocm-7-14.sh`):

```bash
ulimit -c 0
export CUPY_TEST_GPU_LIMIT=1 CUPY_TEST_FULL_COMBINATION=0 CUPY_CACHE_DIR=<per-tree dir>
utils/timeit.sh cupy test -- bash -c 'cd "$1" && shift && exec "$@"' _ <tree> \
  timeout --signal INT --kill-after 60 14400 python -m pytest -n 16 -rfEX --timeout 600 -p no:cacheprovider -q --junitxml=<out>.xml <target>
```

Totals over the junit records (one record per test id, worst outcome kept):

| tree | passed | failed | error | skipped | xfail |
|---|---|---|---|---|---|
| port 24a62ef95 | 98727 | 385 | 1 | 7768 | 4726 |
| base 18b54de | 98705 | 407 | 1 | 7768 | 4726 |

Same test-id set on both trees. Per-directory counts were identical on both trees except core_tests (port 130 failed / base 151), special_tests (13 / 15) and ndimage_tests (1 / 0). Skip counts in sparse_tests (port 2 fewer) and ndimage_tests (port 2 more) differ in opposite directions and cancel in the totals.

### Classification

- **Identical failures (upstream's): 385** (384 failures + the 1 collection error `statistics_tests/test_histogram.py::TestCubHistogram`, which xdist reports as 16 errors). By class: test_bfloat16 127; interpolate TestInterp1D 105, TestNdBSpline 21, TestCubicSpline 14, TestRegularGridInterpolator 1; sparse TestSpsolveTriangular 24, sparray/int64-index/LOBPCG 17; signal TestChirp 8; cupy fft 6 and cupyx.scipy fft 6; TestCumsum 6, TestCumprod 6, TestBatchScanSizeOverInt32Max 4; TestSVD 4; test_cusparse TestCheckAvailabilityVersionSkew 4; test_init 4; test_optimize 3; TestPolyval 2; TestUfuncSlow 2; TestArrayElementwiseOp 2; one each in binary TestElementwise (`std::is_signed` not found under hiprtc), dlpack, cuda_tests test_runtime, random TestRandomState, testing TestPackageRequirements; and the 13 complex xsf calls below.
- **New on the port: none.** One test failed on the port run only: `cupyx_tests/scipy_tests/ndimage_tests/test_interpolation.py::TestZoom::test_zoom_float[_param_19_{cval=1.0, mode='nearest', order=0, output=None, prefilter=True, zoom=10}]` (48 of 1e6 elements wrong, e.g. 1.49e-10 instead of 6.66). It did not reproduce: `-k "TestZoom and test_zoom_float"` serially, twice on each tree, 54 passed every time; the whole `test_interpolation.py` with `-n 16` on the port: 5203 passed. On Linux the port changes only the `__device__` friend in `carray.cuh` (no code generated) and an MSVC-only block in `hip_workaround.cuh`, and the build is identical to the baseline, so this is an intermittent on this host, not a port regression.
- **Fixed by the port: 23**, all from 4ccded519 (`__device__` on the `as_mdspan` friend of CArray):
  - `core_tests/test_elementwise.py::TestElementwiseGUFuncLike`: **21 fail on the baseline, pass on the port** (all 31 tests of the class pass on the port). Baseline error: 111 x `'data_'/'shape_'/'strides_' is a private member of 'CArray<...>'`; 0 in the port log. This confirms the gfx1100 reviewer's finding on gfx90a.
  - `special_tests/test_spfun_stats.py::TestPoissonBinomCDF::test_values` and `::test_scalar_k`: fail on the baseline with the same CArray private-member error, pass on the port. These are new here: no earlier record lists them.
- **The 12 complex xsf calls** (the Windows porter's 12 remaining special failures) fail identically on Linux, on both trees: TestErfi::test_complex, TestDawsn::test_complex, TestLambertW::test_values, TestDigamma x6 (test_complex, test_scalar, test_arange, test_linspace_positive, test_linspace_negative, test_inf_and_nan), TestSici::test_complex, TestShichi::test_complex, TestWofz::test_complex. A 13th test with the same cause, `test_ufunc_dispatch.py::TestUfunc::test_dispatch[wofz]`, also fails on both trees. Every error is `no matching function for call to '<dawsn|digamma|erfi|lambertw|sici|shichi|wofz>'`, with candidates `cxx::complex<T>` (= `std::complex<T>`) and arguments `thrust::complex<T>`: xsf maps `cxx::complex` to `thrust::complex` only when `__CUDACC__` is defined, and no HIP compile defines it. This is upstream's, not in this delta, and the same on every OS.

### Other gates

- CUDA compile gate: not run on this host (no CUDA toolkit here). No commit since the Ruling 4 nvcc comparison changes a build-time CUDA path (reviews 2026-11-06 and 2026-11-06b).
- Jargon: `python3 utils/jargon.py --port cupy` reports clean (local `main` at 18b54de). Docs: `docs/source/install.rst` has the Windows ROCm section; the Linux ROCm build docs are upstream's.
- Integrity: `git -C projects/cupy/src status --porcelain` shows no modified tracked files (only in-place build output).

**Verdict: linux-gfx90a completed at 24a62ef95.** The port behaves as upstream on Linux, apart from the 23 tests that 4ccded519 fixes.
## Validation 2026-11-06 (linux-gfx1201, validator): full upstream baseline (Ruling 7)

Verdict: **pass, no port regression on Linux.** Port: ROCm/cupy `moat-port` 24a62ef95. Baseline: upstream 18b54de. Host: gfx1201 (Radeon, 32 GiB VRAM, one GPU visible, `HIP_VISIBLE_DEVICES=0`), TheRock pip ROCm `_rocm_sdk_devel` (HIP 7.16.26385, runtime 71626385), Python 3.11.17, job venv with Cython 3.2.9, numpy 2.4.6, scipy 1.17.1, pytest 7.3.2, hypothesis 6.54.6, pytest-xdist 3.3.1, pytest-timeout. Same submodule pins in both trees.

### Build (both trees, same command, in-place, worktrees `agent_space/wt-port` and `agent_space/wt-base`)

```bash
export ROCM_HOME=/opt/python-3.11-venv/lib/python3.11/site-packages/_rocm_sdk_devel
export PATH="$FLEET_VENV/bin:$ROCM_HOME/bin:$PATH" LD_LIBRARY_PATH="$ROCM_HOME/lib"
export CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx1201 CUPY_NUM_BUILD_JOBS=12
utils/timeit.sh cupy compile -- bash -c "cd <wt> && python setup.py build_ext --inplace -v"
```

- Both EXIT 0. Same configure summary (cuda Yes 71626385, cub Yes 400700, nccl Yes 23007, random Yes, thrust Yes, dlpack Yes), same 640 compile/link lines after normalising the tree path and `CUPY_CACHE_KEY`, 474 warnings each. `nm -D --defined-only` symbol names identical for every `.so` (`__hip_cuid_*` excluded); only `cupy_backends/cuda/libs/nvrtc.so` differs, in the addresses of seven `std::vector` weak symbols, from the win32-gated program-name branch in `_cnvrtc.pxi`.
- Smoke (`agent_space/smoke.py`: elementwise + reduction, RawKernel, CUB, random, eigvalsh/solve, FFT, sparse matmul, sort, complex exp 700.5+0.5j vs NumPy): pass on both.

### Test command (one pytest process at a time; port then base, each suite)

```bash
ulimit -c 0; export CUPY_CACHE_DIR=agent_space/kcache-<t> PYTHONPATH=agent_space/wt-<t>; cd agent_space/wt-<t>
utils/timeit.sh cupy test -- python -m pytest tests/cupy_tests  -p no:cacheprovider -n 8 --dist loadfile --timeout 1800 -rfE -q --junitxml=...
utils/timeit.sh cupy test -- python -m pytest tests/cupyx_tests -p no:cacheprovider -n 8 --dist loadfile --timeout 1800 --timeout-method=thread -rfE -q --junitxml=...
```

`-n 8`, not `-n auto`: auto is 48 workers on this host, under 0.7 GiB of VRAM each, and several tests allocate 2-8 GiB. Even at 8 workers a few large-memory tests OOM or self-skip under contention (listed below; all pass when run alone). No marker filter: slow tests included; multi-GPU tests run and fail with `hipErrorInvalidDevice` on both trees because only one GPU is visible.

### Raw results

| run | passed | failed | errors | skipped | xfailed | xpassed | wall |
|---|---|---|---|---|---|---|---|
| port cupy_tests | 26586 | 216 | 8 | 2113 | 105 | 0 | 43 min |
| base cupy_tests | 23137 | 3626 | 9 | 2113 | 105 | 0 | 96 min (interrupted, below) |
| port cupyx_tests | 71594 | 576 | 456 | 5146 | 4622 | 192 | 24 min |
| base cupyx_tests | 71914 | 256 | 456 | 5146 | 4622 | 192 | 24 min |

Two runs were polluted by the same harness fault, one on each tree, so the affected files were rerun on that tree (the rerun result supersedes):
- **base cupy_tests**: about 3390 tests failed with `hipErrorNoBinaryForGpu` / `hipErrorInvalidSource: device kernel image is invalid` (precompiled CUB/Thrust kernels and cached kernels), in random, arithmetic, statistics, sorting and testing_tests files. Afterwards every worker sat at 0% CPU with the controller waiting, and an nccl `TestCommSplit::test_4_processes_2_subcomm` spawn child spun for 77 min where `--timeout 1800` (signal method) could not fire. I killed the spinning child, then sent SIGINT to the controller, which wrote the junit XML (1 h 36 min). Rerun of the 15 affected files on base: 12694 passed, 42 failed, 8 errors, no `NoBinaryForGpu`.
- **port cupyx_tests**: 323 tests in `ndimage_tests/test_filters.py` and `test_interpolation.py` failed with the same `hipErrorNoBinaryForGpu`. Rerun of those two files on port: 13183 passed, 0 failed. The base run had one such failure (`test_morphology` tophat); rerun of `test_morphology.py` on base: 5466 passed.
- So a worker sometimes loses its kernel images after a long xdist run on this host, on either tree; the symptom is `hipErrorNoBinaryForGpu` on every later kernel in that worker. It is not tied to the port. cupyx runs used `--timeout-method=thread` so a hang inside a HIP call kills the worker instead of wedging the run.

### Classification (per test id, after the reruns)

| suite | pass both | fail both | port fixes (fail base, pass port) | port-only fail | skip both | xfail both |
|---|---|---|---|---|---|---|
| cupy_tests | 26565 | 215 | 21 | 0 (2 contention, below) | 2108 | 105 |
| cupyx_tests | 72110 | 706 | 2 | 0 | 5146 | 4622 |

- **Port-only after reruns, contention, not regressions**: `cupy_tests/cuda_tests/test_memory.py::TestMemInfo::test_mem_info` (asserts free memory > 0 while the other workers had the GPU full) and `math_tests/test_sumprod.py::TestCumprod::test_cumprod_huge_array` (OOM allocating 4 GiB). Rerun alone on port: 2 passed. Likewise 5 `TestReductionSizeOverInt32Max` tests self-skipped on port ("out of memory in test") and passed in the base rerun, and the 3 `TestSplineFilter1dLargeArray` tests OOM'd in both full runs; rerun alone on base: 3 passed.
- **No new failure on the port.** Every failure on the port also fails on the baseline at 18b54de, with the same error.

### 4ccded519 effect (`__device__` on the CArray friend declaration)

- `pytest tests/cupy_tests/core_tests/test_elementwise.py -k TestElementwiseGUFuncLike`, alone: base **21 failed, 10 passed** (111 x `'data_'/'shape_'/'strides_' is a private member of 'CArray<...>'`), port **31 passed**. Matches the gfx1100 review.
- The full run found two more tests with the same cause: `cupyx_tests/scipy_tests/special_tests/test_spfun_stats.py::TestPoissonBinomCDF::test_values` and `::test_scalar_k`. Base: 2 failed (`HIPRTC_ERROR_COMPILATION`, `'data_'/'shape_'/'strides_' is a private member of 'CArray<float, 1, true, true>'`); port: 2 passed, 1 skipped.
- So 4ccded519 fixes 23 tests on Linux ROCm. It is the only Linux behaviour change in the port.

### The complex xsf calls (identical on both trees, upstream's)

The 12 xsf failures the Windows porter recorded fail the same way on Linux, at port and at baseline, plus a 13th test with the same error: `test_dawsn::TestDawsn::test_complex`, `test_digamma::TestDigamma::{test_arange,test_complex,test_inf_and_nan,test_linspace_negative,test_linspace_positive,test_scalar}`, `test_erfi::TestErfi::test_complex`, `test_lambertw::TestLambertW::test_values`, `test_sici::TestSici::test_complex`, `test_sici::TestShichi::test_complex`, `test_wofz::TestWofz::test_complex`, and on Linux also `test_ufunc_dispatch::TestUfunc::test_dispatch[wofz]`. Each is `error: no matching function for call to '<fn>'`, the candidate note being `no known conversion from 'const thrust::complex<float>' to 'cxx::complex<float>' (aka 'std::complex<float>')`: xsf `config.h` maps `cxx::complex` to `thrust::complex` only under `__CUDACC__`, which no HIP compile defines. The error sets match test by test between port and base. This is not Windows-specific and is not in the port's scope.

### Failures common to both trees (upstream's at 18b54de on this host)

cupy_tests, 215 ids (222 junit entries; the 8 `TestCubHistogram` setup errors share one id):
- 1 x `binary_tests.test_elementwise.TestElementwise`: `AssertionError: Only cupy raises error`
- 1 x `core_tests.fusion_tests.test_misc.TestFusionMultiDevice`: `AssertionError: Both cupy and numpy raise exceptions`
- 127 x `core_tests.test_bfloat16`: `AssertionError: Only cupy raises error` (113); `NVRTCError: HIPRTC_ERROR_COMPILATION (6)` (14)
- 1 x `core_tests.test_dlpack.TestNewDLPackConversion`: `NVRTCError: HIPRTC_ERROR_COMPILATION (6)`
- 2 x `core_tests.test_elementwise.TestElementwise`: `CUDARuntimeError: hipErrorInvalidDevice: invalid device ordinal`
- 2 x `core_tests.test_ndarray.TestNdarrayCopy`: `CUDARuntimeError: hipErrorInvalidDevice: invalid device ordinal`
- 5 x `core_tests.test_ndarray.TestNdarrayDeepCopy`: `CUDARuntimeError: hipErrorInvalidDevice: invalid device ordinal`
- 2 x `core_tests.test_ndarray_elementwise_op.TestArrayElementwiseOp`: `AssertionError:`
- 1 x `core_tests.test_ndarray_get.TestArrayGet`: `CUDARuntimeError: hipErrorInvalidDevice: invalid device ordinal`
- 1 x `core_tests.test_ndarray_get.TestArrayGetWithOut`: `CUDARuntimeError: hipErrorInvalidDevice: invalid device ordinal`
- 19 x `core_tests.test_raw.TestRaw`: `CUDARuntimeError: hipErrorInvalidDevice: invalid device ordinal`
- 1 x `core_tests.test_scan.TestScan`: `CUDARuntimeError: hipErrorInvalidDevice: invalid device ordinal`
- 3 x `creation_tests.test_from_data.TestFromData`: `CUDARuntimeError: hipErrorInvalidDevice: invalid device ordinal`
- 4 x `cuda_tests.test_device.TestDeviceSwitch`: `CUDARuntimeError: hipErrorInvalidDevice: invalid device ordinal` (3); `Failed: Timeout (>N.0s) from pytest-timeout.` (1)
- 2 x `cuda_tests.test_memory.TestUnownedMemory`: `CUDARuntimeError: hipErrorInvalidDevice: invalid device ordinal`
- 1 x `cuda_tests.test_nccl.TestCommSplit`: `Failed: Timeout (>N.0s) from pytest-timeout.`
- 1 x `cuda_tests.test_nccl.TestNCCL`: `NcclError: NCCL_ERROR_INVALID_ARGUMENT: invalid argument (run with NCCL_DEBUG=WAR`
- 1 x `cuda_tests.test_runtime`: `assertion`
- 3 x `cuda_tests.test_stream.TestStream`: `CUDARuntimeError: hipErrorInvalidDevice: invalid device ordinal`
- 2 x `fft_tests.test_cache.TestPlanCache`: `Failed: Timeout (>N.0s) from pytest-timeout.` (1); `CUDARuntimeError: hipErrorInvalidDevice: invalid device ordinal` (1)
- 6 x `fft_tests.test_fft`: `AssertionError:`
- 4 x `linalg_tests.test_decomposition.TestSVD`: `AssertionError:`
- 5 x `manipulation_tests.test_basic.TestBasic`: `CUDARuntimeError: hipErrorInvalidDevice: invalid device ordinal` (4); `AssertionError: Both cupy and numpy raise exceptions` (1)
- 1 x `manipulation_tests.test_join.TestJoin`: `CUDARuntimeError: hipErrorInvalidDevice: invalid device ordinal`
- 4 x `math_tests.test_sumprod.TestBatchScanSizeOverInt32Max`: `CUDADriverError: hipErrorInvalidValue: invalid argument`
- 6 x `math_tests.test_sumprod.TestCumprod`: `AssertionError: Only cupy raises error`
- 6 x `math_tests.test_sumprod.TestCumsum`: `AssertionError: Only cupy raises error`
- 1 x `random_tests.test_generator.TestRandomState`: `Failed: DID NOT RAISE <class 'KeyError'>`
- 8 x `statistics_tests.test_histogram`: `assertion`
- 1 x `testing_tests.test_helper.TestPackageRequirements`: `AssertionError: assert False`

cupyx_tests, 706 ids:
- 114 x `distributed_tests.test_array_nccl.TestDistributedArray2Devices`: `CUDARuntimeError: hipErrorInvalidDevice: invalid device ordinal`
- 114 x `distributed_tests.test_array_nccl.TestDistributedArray4Devices`: `CUDARuntimeError: hipErrorInvalidDevice: invalid device ordinal`
- 114 x `distributed_tests.test_array_no_nccl.TestDistributedArray2Devices`: `CUDARuntimeError: hipErrorInvalidDevice: invalid device ordinal`
- 114 x `distributed_tests.test_array_no_nccl.TestDistributedArray4Devices`: `CUDARuntimeError: hipErrorInvalidDevice: invalid device ordinal`
- 16 x `distributed_tests.test_linalg.TestDistributedMatMul`: `CUDARuntimeError: hipErrorInvalidDevice: invalid device ordinal`
- 3 x `jit_tests.test_cub.TestCubWarpReduce`: `AssertionError:`
- 1 x `jit_tests.test_raw.TestRaw`: `CUDARuntimeError: hipErrorInvalidDevice: invalid device ordinal`
- 1 x `profiler_tests.test_benchmark.TestBenchmark`: `CUDARuntimeError: hipErrorInvalidDevice: invalid device ordinal`
- 6 x `scipy_tests.fft_tests.test_fft`: `AssertionError:`
- 21 x `scipy_tests.interpolate_tests.test_ndbspline.TestNdBSpline`: `AssertionError: Only cupy raises error`
- 14 x `scipy_tests.interpolate_tests.test_polyint.TestCubicSpline`: `AssertionError: Only cupy raises error`
- 105 x `scipy_tests.interpolate_tests.test_polyint.TestInterp1D`: `AssertionError: Only cupy raises error` (97); `assertion` (8)
- 1 x `scipy_tests.interpolate_tests.test_rgi.TestRegularGridInterpolator`: `assertion`
- 8 x `scipy_tests.signal_tests.test_waveforms.TestChirp`: `AssertionError: Only cupy raises error` (6); `NVRTCError: HIPRTC_ERROR_COMPILATION (6)` (2)
- 13 x `scipy_tests.sparse_tests.test_csr.TestCsrMatrixScipyComparison`: `AssertionError:` (8); `AssertionError: Only cupy raises error` (4)
- 1 x `scipy_tests.sparse_tests.test_linalg.TestLOBPCG`: `XPASS(strict)`
- 24 x `scipy_tests.sparse_tests.test_linalg.TestSpsolveTriangular`: `AssertionError: Only cupy raises error`
- 3 x `scipy_tests.sparse_tests.test_sparray.TestBoolSum`: `assertion` (1); `AssertionError:` (1)
- 1 x `scipy_tests.sparse_tests.test_sparray.TestMeanEmpty`: `AssertionError: Different types of errors occurred`
- 1 x `scipy_tests.sparse_tests.test_sparray.TestSetdiag2DRejected`: `ValueError: hipSPARSE currently cannot handle sparse matrices with null ptrs`
- 1 x `scipy_tests.sparse_tests.test_sparray.TestSparseArray1D`: `AssertionError:`
- 3 x `scipy_tests.sparse_tests.test_sparray.TestSparseArrayTypeIdentity`: `ValueError: hipSPARSE currently cannot handle sparse matrices with null ptrs`
- 2 x `scipy_tests.sparse_tests.test_sparray.TestSpsolveArray`: `assertion`
- 1 x `scipy_tests.sparse_tests.test_sparse_int64_indices.TestInt64Helpers`: `assertion`
- 1 x `scipy_tests.sparse_tests.test_sparse_int64_indices.TestInt64LinalgGuards`: `assertion`
- 3 x `scipy_tests.sparse_tests.test_sparse_int64_indices.TestInt64SumAxis`: `assertion`
- 1 x `scipy_tests.special_tests.test_dawsn.TestDawsn`: `AssertionError: Only cupy raises error`
- 6 x `scipy_tests.special_tests.test_digamma.TestDigamma`: `AssertionError: Only cupy raises error`
- 1 x `scipy_tests.special_tests.test_erfi.TestErfi`: `AssertionError: Only cupy raises error`
- 1 x `scipy_tests.special_tests.test_lambertw.TestLambertW`: `AssertionError: Only cupy raises error`
- 1 x `scipy_tests.special_tests.test_sici.TestShichi`: `AssertionError: Only cupy raises error`
- 1 x `scipy_tests.special_tests.test_sici.TestSici`: `AssertionError: Only cupy raises error`
- 1 x `scipy_tests.special_tests.test_ufunc_dispatch.TestUfunc`: `AssertionError: Only cupy raises error`
- 1 x `scipy_tests.special_tests.test_wofz.TestWofz`: `AssertionError: Only cupy raises error`
- 4 x `test_cusparse.TestCheckAvailabilityVersionSkew`: `ValueError: No available version information specified for __test_version_skew__`
- 2 x `test_cusparse.TestSpmmLargeColumns`: `RuntimeError: parallel_for failed: hipErrorInvalidConfiguration: invalid configurati`
- 1 x `test_time.TestRepeat`: `CUDARuntimeError: hipErrorInvalidDevice: invalid device ordinal`

Plus, on the base full run only, 3 `TestSplineFilter1dLargeArray` OOMs (pass alone, above). The multi-GPU `hipErrorInvalidDevice` rows come from one visible GPU. bfloat16 is `no viable overloaded '/='` (and `+=`, `*=`) in hiprtc. The timeouts are `TestDeviceSwitch::test_thread_safe`, `TestCommSplit::test_4_processes_2_subcomm` and `TestPlanCache::test_LRU_cache5`. Per-test outcomes: `agent_space/res-{port,base}-{cupy,cupyx}_tests.xml` and `*_rerun.xml` on this host (scratch, not durable); classification scripts `agent_space/parse.py`, `cmp.py`.

### Other gates

- Jargon: `python3 utils/jargon.py --port cupy` clean (local `main` at 18b54de, per the porter's note).
- Docs: install.rst documents the Windows ROCm build next to the CUDA build (checked by both reviews); the Linux HIP docs are unchanged.
- Integrity: `git -C agent_space/wt-port status --porcelain --untracked-files=no` and the same for `projects/cupy/src` are empty; HEAD 24a62ef95.
- **CUDA gate: not run on this host (no CUDA toolkit, no conda).** cuda-not-validated here. The port changes no Linux CUDA compile command (reviews 2026-11-06 and 2026-11-06b). An nvcc 12.8 compile at 24a62ef95 is still owed on a host with the toolkit (mi355), per the standing rule to compile the CUDA path before presenting.

## Validation 2026-11-06 (windows-gfx1151, validator): Ruling 3 stages (ii), (iii), (iv) at 24a62ef95

Port: ROCm/cupy `moat-port` at **24a62ef95** (fast-forward; `git status --porcelain` empty at the end). Host: Windows 11, Radeon 8060S (gfx1151, wave32 APU), TheRock ROCm 7.14.0a20260612 (hipconfig 7.14.60850), Python 3.13 venv `C:/Users/jdaily/cupy-work/venv`, MSVC 14.44 (x64 Native Tools), Cython 3.2.9, numpy 2.5.4, scipy 1.18.1, pytest 9.2.0, pytest-timeout (installed for this run), hypothesis 6.54.6. No xdist: one pytest process at a time.

### Build

```bash
source agent_space/cupy_rocm_env.sh      # venv Scripts + MSVC bin on PATH, HCC_AMDGPU_TARGET=gfx1151, CUPY_INSTALL_USE_HIP=1
utils/timeit.sh cupy compile -- python -m pip install -v --no-build-isolation -e projects/cupy/src      # EXIT 0
```

- Gotcha confirmed: a `python setup.py build_ext --inplace -v` run (EXIT 0) cleared `cupy/.data` and did not put `_depends.json` back in the source tree, so the next import bound System32's amdhip64 and failed with `CuPy failed to load hiprtc0712.dll`. The editable `pip install -e` run restores it, and `install.rst` documents `pip install`. Porter note for commit 6fd6150: its source-tree copy of `_depends.json` is not reached by a plain `setup.py build_ext --inplace` here. Not a gate.
- Smoke (`cupy-work/smoke.py`: elementwise, reduction, RawKernel, CUB, hipRAND, rocSOLVER, hipFFT, hipBLAS, hipSPARSE, rocThrust, nvtx, profiler): OK.

### Test command (per file, one pytest process at a time; driver `agent_space/cupy_val.sh` on the laptop)

```bash
ulimit -c 0
export CUPY_TEST_GPU_LIMIT=1 CUPY_GPU_MEMORY_LIMIT=25% CUPY_TEST_FULL_COMBINATION=0 PYTHONUTF8=1
utils/timeit.sh cupy test -- timeout --signal INT --kill-after 60 7200 python -m pytest -p no:cacheprovider -q -rfEX --timeout 1200 -m "not slow and not multi_gpu" --junitxml=<file>.xml <test file>
```

`CUPY_TEST_FULL_COMBINATION=0` matches upstream's ROCm CI and the Linux validators. No file approached the 2 h cap (longest: `ndimage_tests/test_filters.py` 55 min, `test_interpolation.py` 55 min, `test_arithmetic.py` 25 min, `test_ndarray_elementwise_op.py` 24 min). The machine stayed responsive: no TDR, no GPU hang, no bugcheck. Counts are junit records (skipped includes xfail as junit reports it).

### Counts per stage

| Stage | Scope | Files | passed | failed | error | skipped |
|---|---|---|---|---|---|---|
| (ii) W1-W3 | cuda_tests (texture ignored), all core_tests incl. fusion_tests and test_cub_reduction, every cupy_tests dir of W2 plus testing_tests and the top-level test_*.py, cupyx linalg_tests, jit_tests, scipy linalg/sparse/special, cupyx test_*.py | 229 | 50521 | 96 | 0 | 7990 |
| (iii) deferred cupyx | distributed, profiler, signal, tools, scipy fft/fftpack/interpolate/ndimage (minus test_interpolation.py)/signal/spatial/stats, get_array_module, example_tests | 71 | 42346 | 158 | 0 | 3070 |
| (iv) texture, last, one file each | `cuda_tests/test_texture.py` (module-level `pytest.skip('HIP texture support is not yet ready')`, 1 skipped); `ndimage_tests/test_interpolation.py` (its texture-backed class is `skipif is_hip`) | 2 | 5200 | 0 | 0 | 461 |
| total | | 302 | 98067 | 254 | 0 | 11521 |

Per-test lists: `C:/Users/jdaily/cupy-work/val-stage-ii.txt`, `val-stage-iii.txt`, junit under `cupy-work/val/` (laptop scratch).

### Classification of the 254 failures against the Linux baselines (gfx90a and gfx1201 above)

Identical failures on upstream's Linux base (not ours): **243**
- stage ii (88): binary TestElementwise 1; TestArrayElementwiseOp pow fastpath 2; cupy fft test_rfft_input_alignment 6; TestSVD 4; TestCumsum 6 and TestCumprod 6; TestRandomState 1; jit TestCubWarpReduce 3; sparse TestSpsolveTriangular 24, LOBPCG 1, sparray 11, int64-index 5; the 13 complex xsf calls (dawsn, digamma x6, erfi, lambertw, sici, shichi, wofz, ufunc_dispatch[wofz]); test_cusparse VersionSkew 4; `cuda_tests/test_runtime::test_pointer_get_memory_type` 1 (also fails on Linux).
- stage iii (155): scipy fft test_rfft_input_alignment 6, interpolate TestNdBSpline 21 + test_polyint 119 (TestInterp1D 105, TestCubicSpline 14) + test_rgi 1, waveforms TestChirp 8 (6 + 2 hiprtc compile).

Windows/APU runtime behaviour or harness (not the port): 4
- `cuda_tests/test_memory.py::TestSingleDeviceMemoryPool::test_get_limit`: artefact of `CUPY_GPU_MEMORY_LIMIT=25%` (the test expects 0). Passes with the cap unset (re-verified).
- `cuda_tests/test_memory.py::test_managed_memory_madvise_basic`: `hipErrorInvalidValue` from the managed-memory advise call on this Windows APU runtime (passes on both Linux hosts).
- `statistics_tests/test_histogram.py::TestCubHistogram::test_bincount_gh7698`: asserts `cub.device_histogram` is called, but `cupy/_statistics/histogram.py` skips CUB under `runtime.is_hip`. Linux reports the class as a setup/collection error.
- `signal_tests/test_signaltools.py::TestHilbert2::test_quadrant_values[shape3]`: 1 of 25 elements, 5.5e-16 vs -6.7e-16 against `atol=1e-15` (FFT round-off around exact zero); reproduced in isolation; scipy 1.18.1 here vs 1.17.1 on Linux.

Toolchain defect, not the port: **7 tests** (all double `nan("")`): `jit_tests/test_raw::TestRaw::test_nan`, `special_tests/test_zeta` (test_arange, test_inf_and_nan, test_linspace), `test_zetac::test_inf_and_nan`, `signal_tests/test_waveforms.py::TestSawtooth::test_sawtooth[3.0]` and `TestSquare::test_square[3.0]`. They pass on both Linux hosts. Cause, read in the SDK header `lib/llvm/lib/clang/23/include/__clang_hip_math.h`: `double nan(const char*)` has an `#else` branch for `_WIN32` that does `__val |= 0xFFF << 51;` with an int-typed `0xFFF`, so the shift is undefined and double `nan("")` returns 0.0. A hiprtc probe (`cupy-work/nan_probe.py`) gives `nanf("")` = nan, `__builtin_nan("")` = nan, `nan("")` = 0.0. The fix is `0xFFFULL << 51`. Registered as `rocm-bug-report clang-hip-math-win-nan-double-shift` on this project. CuPy emits `nan("")` in `cupyx/jit/_cuda_types.py:340` and `cupyx/scipy/special/_zeta.py`. A port-side workaround was not made (validation does not modify the fork); because the header declares `nan` itself it would have to be a macro in the `__HIPCC_RTC__ && _MSC_VER` block of `hip_workaround.cuh`, which is the porter's call.

New on the port: none. The two Linux-proven fixes work on Windows hiprtc: `core_tests/test_elementwise.py` 45 passed (TestElementwiseGUFuncLike, commit 4ccded519 plus the MSVC signbit helpers in 694db667f) and the xsf TestPoissonBinomCDF tests pass.

Notable passes (the porter's earlier stops): all of `core_tests` (fusion_tests included; `test_cub_reduction.py` 25 passed), `math_tests/test_arithmetic.py` 8783, `ndimage_tests/test_filters.py` 7980, `test_interpolation.py` 5200 (the Linux intermittent TestZoom case did not appear).

### Windows runtime observation

`core_tests/test_ndarray_copy_and_view.py` printed its summary (54 passed, 7 skipped) and then did not exit for 23 min (process-teardown hang on this APU); the driver's watcher killed it (rc=137), results intact. One occurrence in 302 files. hiprtc costs about 1 s per kernel on a cold cache; the whole run took about 11 h wall including a restart that moved fusion_tests to the end of stage (ii) (its first `test_array.py` attempt was discarded and rerun).

### Other gates

- CUDA compile gate: not run on this host; the Linux nvcc comparison at 24a62ef95 passed and Ruling 4's Windows CUDA comparison stands (f4f78903; later deltas change no CUDA branch).
- Jargon: `python3 utils/jargon.py --port cupy` clean. Docs: `docs/source/install.rst` has "Building CuPy for ROCm on Windows". Integrity: fork tree clean.

**Verdict: windows-gfx1151 completed at 24a62ef95**, with the one toolchain defect above registered.

## Porter round 2026-11-09 (windows-gfx1151): `_depends.json` missing after `setup.py build_ext --inplace`

jeff ruled `now` on the Windows validator's observation (2026-11-06) and authorized a lock takeover from the validated stage (`port-lock cupy --take windows-gfx1151`). moat-port 24a62ef95 -> **161d6e87e** `[ROCm] Restore the DLL dependency list for in-place builds on Windows` (one new commit, plain fast-forward push, no amend). File: `install/cupy_builder/_command.py` (+22/-9).

Cause: setuptools' `build_ext.run` (`setuptools/command/build_ext.py:105-111`) saves `inplace`, sets it to False, builds into `build_lib`, then calls `copy_extensions_to_source()` if it was set. So `self.inplace` is always False inside `build_extensions`, and 6fd6150's source-tree copy ran only for `editable_mode`. With `prepare_wheel_libs` clearing `cupy/.data` on every setup.py run, `build_ext --inplace` always left the source tree without `_depends.json`.

**Note for the PR-prep squash:** 6fd6150's message says "In-place and editable installs ... `build_ext` also copies it there in those modes"; at 6fd6150 that was true only for editable installs. With 161d6e87e it holds for both; a squashed message can keep the sentence.

Change: the editable copy stays at the end of `build_extensions` (now `getattr(self, 'editable_mode', False)` only); a `copy_extensions_to_source` override (called by setuptools only for `--inplace`) does the same copy when `sys.platform == 'win32'` and `ctx.use_hip`. Shared helper `_copy_depends_json_to_source`. Linux and CUDA builds unchanged: the override calls `super()` and adds nothing off Windows-HIP; no compile command changes, so Ruling 4's CUDA comparison is unaffected.

Evidence (laptop, `source agent_space/cupy_rocm_env.sh`, x64 Native Tools env, `ulimit -c 0`; probe `C:/Users/jdaily/cupy-work/probe_inplace.py`, GetModuleFileNameW):
- Before, at 24a62ef95: `utils/timeit.sh cupy compile -- bash -c "cd projects/cupy/src && python setup.py build_ext --inplace"` EXIT 0, source `cupy/.data` empty; import -> `dirs []`, `amdhip64_7` = `C:\WINDOWS\SYSTEM32\amdhip64_7.dll`, runtime 71260602, first kernel `RuntimeError: CuPy failed to load hiprtc0712.dll`. Reproduced exactly as the validator described (log `cupy-work/build-inplace-before.log`).
- After, same command: EXIT 0, `cupy/.data/_depends.json` present; `amdhip64_7` and `hiprtc0714.dll` both from `<venv>\Lib\site-packages\_rocm_sdk_devel\bin`, runtime 71460850, kernel ok (log `build-inplace-after.log`).
- `smoke.py` after the in-place build (`CUPY_GPU_MEMORY_LIMIT=25%`): OK (elementwise+reduction, RawKernel, CUB, random, solvers, FFT, matmul, sparse, sort, nvtx, profiler).
- Editable route still works: removed the source `_depends.json`, `python -m pip install -v --no-build-isolation --no-deps -e projects/cupy/src` EXIT 0, file restored, same DLL bindings, kernel ok (log `build-editable-after.log`).
- `tests/install_tests tests/import_tests`: 31 passed, 1 skipped. flake8 on `_command.py`: clean. `jargon.py --port cupy`: clean.
- Not run: the full suite (the change touches only build-time file placement; the three validated platforms derive `revalidate` at the new head), Linux/CUDA builds (no change reachable there).

## Review 2026-11-09 (linux-gfx1100, reviewer): delta 24a62ef95..161d6e87e

Scope: `install/cupy_builder/_command.py` (+22/-9), one commit `[ROCm] Restore the DLL dependency list for in-place builds on Windows`. `moatlib.py classify cupy 24a62ef95 161d6e87e`: **class=mixed** (arch_independent=False, inert=False; `_command.py`: token count differs).

### Port Correctness

1. **Editable installs reach `copy_extensions_to_source` too, so the `editable_mode` branch at `install/cupy_builder/_command.py:264-265` is a second copy of the same file, and the stated mechanics are wrong.** setuptools' `build_ext.finalize_options` ends with `if self.editable_mode: self.inplace = True` (`setuptools/command/build_ext.py:223-224` in both 77.0.3, the `pyproject.toml` minimum, and 79.0.1), and `editable_wheel._set_editable_mode` sets `editable_mode` before the command is finalized. `run()` therefore calls `copy_extensions_to_source()` for `pip install -e` as well as for `--inplace` and legacy `setup.py develop`. A toy package whose `build_ext` subclass prints from both hooks shows: `build_ext` -> build_extensions only; `build_ext --inplace` -> both; `setup.py develop` -> both; an editable pip install with `--no-build-isolation` -> `build_extensions inplace=False editable=True`, then `copy_extensions_to_source` (same on 77.0.3 and 79.0.1). `custom_build_ext` overrides neither `finalize_options` nor `run`, so this applies to CuPy. On Windows HIP an editable install now copies `_depends.json` twice. That does no harm, but the code says it needs two hooks when it needs one. Fix: drop the `editable_mode` copy from `build_extensions` (lines 264-265) and keep only the `copy_extensions_to_source` override. Correct its comment (lines 268-270): setuptools calls it after the build for `--inplace` and editable builds, and `inplace` is cleared during the build. Correct the next commit body the same way. The current body says the hook is called "only for `--inplace`" and that "editable installs keep the copy at the end of `build_extensions`". For the PR-prep squash, the porter's note at the 2026-11-09 round still applies; the squashed sentence should not repeat the "only for `--inplace`" claim. Re-run the laptop evidence for both routes after the change (in-place: file restored and DLLs bound from `_rocm_sdk_devel\bin`; editable: the same).

### Verified, no finding (scope of the request)

- `build_ext.run` sets `inplace` to False around `_build_ext.run` and calls `copy_extensions_to_source()` only when it was set (`setuptools/command/build_ext.py:96-102`, 79.0.1). Confirmed. The only addition is finding 1 (editable implies `inplace`).
- The new copy runs only on Windows with `ctx.use_hip`: the override checks `sys.platform == 'win32' and get_context().use_hip`, and `build_lib/cupy/.data/_depends.json` is written only inside `build_extensions`' `if sys.platform == 'win32'` block, so the file the override copies always exists when it runs.
- Linux HIP build from both shas on this host (TheRock pip ROCm, HIP 7.16.26385, gfx1100, Python 3.11, setuptools 79.0.1, Cython 3.2.9, numpy 2.4.6, job venv; worktrees `agent_space/wt-<sha>`):
  ```bash
  export ROCM_HOME=/opt/python-3.11-venv/lib/python3.11/site-packages/_rocm_sdk_devel
  export PATH="$VENV/bin:$ROCM_HOME/bin:$PATH" LD_LIBRARY_PATH="$ROCM_HOME/lib" CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx1100 CUPY_NUM_BUILD_JOBS=5
  utils/timeit.sh cupy compile -- bash -c "cd agent_space/wt-<sha> && python setup.py build_ext --inplace -v"
  ```
  Both EXIT 0, same configure summary (cuda 71626385, cub 400700, nccl 23007, random, thrust, dlpack all Yes), 472 warnings each, and the same `.so` file list. All 131 command lines are **identical** once the tree path and `CUPY_CACHE_KEY` are normalised: 64 g++ compiles, 64 links, 3 hipcc device compiles. No `cupy/.data` is created on Linux.
- CUDA builds: the delta changes no compile or link code path. The override adds work only under win32 plus HIP, so the CUDA command lines cannot change and the nvcc comparison of Ruling 4 stands.
- Commit hygiene: the title has the `[ROCm]` prefix and is 69 characters. No Co-Authored-By trailer. The body discloses AI assistance and carries a Test Plan. ASCII only. `jargon.py --port cupy` is clean.

### Recommendation

**Request Changes** (finding 1).

## Porter round 2026-11-09b (windows-gfx1151): review finding 1 (editable builds reach `copy_extensions_to_source`)

moat-port 161d6e87e -> **225236c47** `[ROCm] Copy the DLL dependency list once for editable builds on Windows` (one new commit, plain fast-forward push, no amend). File: `install/cupy_builder/_command.py` (+3/-6): dropped the `editable_mode` copy at the end of `build_extensions` (old lines 264-265) and corrected the `copy_extensions_to_source` comment ("Called after the build for `--inplace` and editable builds"). Mechanism (reviewer's finding, accepted): `build_ext.finalize_options` sets `inplace = True` when `editable_mode` is set (setuptools 77.0.3 and 79.0.1), so `run()` calls `copy_extensions_to_source()` for `pip install -e`, `build_ext --inplace` and `setup.py develop`; the override is the single copy point.

**Note for the PR-prep squash:** 161d6e87e's message says `copy_extensions_to_source` is called "only for `--inplace`" and that editable installs keep the copy in `build_extensions`; both are wrong (see above). 225236c47's message states the mechanism correctly. A squashed message must not repeat the "only for `--inplace`" claim; 6fd6150's sentence ("In-place and editable installs ... `build_ext` also copies it there in those modes") holds at 225236c47.

Evidence (laptop, `source agent_space/cupy_rocm_env.sh`, x64 Native Tools env, `ulimit -c 0`, TheRock ROCm 7.14.0a20260612, Python 3.13, setuptools in venv):
- In-place: `rm -f cupy/.data/_depends.json; utils/timeit.sh cupy compile -- bash -c "cd projects/cupy/src && python setup.py build_ext --inplace"` EXIT 0, `_depends.json` (447 B) restored. `probe_inplace.py`: DLL dir `<venv>\Lib\site-packages\_rocm_sdk_devel\bin`; `amdhip64_7.dll` and `hiprtc0714.dll` both from that `bin`; runtime/driver 71460850; kernel sum 90.0 (log `cupy-work/build-inplace-r2.log`).
- Editable: `rm -f ...; python -m pip install -v --no-build-isolation --no-deps -e projects/cupy/src` EXIT 0, `_depends.json` restored; import from the source tree (cwd `C:/Users/jdaily`, no sys.path edit) binds the same two DLLs from `<root>\bin`, kernel sum 90.0 (log `build-editable-r2.log`).
- `tests/install_tests tests/import_tests`: 31 passed, 1 skipped. `smoke.py` (`CUPY_GPU_MEMORY_LIMIT=25%`): OK. flake8 7.5.0 on `_command.py`: clean. `jargon.py --port cupy`: clean. `prose.py` on the commit message: clean.
- Not run: Linux/CUDA builds (the delta only removes a win32+HIP branch; no compile command changes), full suite (validated platforms derive `revalidate` at the new head).

## Review 2026-11-09b (linux-gfx1201, reviewer): delta 161d6e87e..225236c47, and 24a62ef95..225236c47 as a whole

Scope: `install/cupy_builder/_command.py`, one new commit `[ROCm] Copy the DLL dependency list once for editable builds on Windows` (+3/-6), read with the surrounding unchanged `custom_build_ext` code, using the pr-review skill with an inline fact-check. Verdict: **review passed**, no findings. Finding 1 of the 2026-11-09 review is resolved: the `editable_mode` copy at the end of `build_extensions` is gone, and `_depends.json` is copied to the source tree only in the `copy_extensions_to_source` override. Its comment now says "`--inplace` and editable builds".

`moatlib.py classify cupy 24a62ef95 225236c47`: **class=mixed** (arch_independent=False, inert=False; `_command.py`: token count differs). `161d6e87e..225236c47` classifies the same way. This is expected for a build-script edit, and the validated platforms derive `revalidate`.

### Checked, with no finding

- Mechanism, re-read in the job venv's setuptools 79.0.1. `build_ext.finalize_options` sets `inplace = True` when `editable_mode` is set (`setuptools/command/build_ext.py:223-224`). `run()` clears `inplace` around `_build_ext.run` and then calls `copy_extensions_to_source()` when it was set (lines 97-102). `editable_wheel._set_editable_mode` sets `editable_mode` on the build sub-commands (`editable_wheel.py:230-239`). So the override is the single copy point for `pip install -e`, `build_ext --inplace` and `setup.py develop`, and a plain wheel or install (inplace False) never writes into the source tree. The new comment and commit message describe this correctly.
- `_copy_depends_json_to_source` reads `self.build_lib`, which `run()` leaves unchanged, so it reads the same path `build_extensions` wrote. The override runs only after a successful `_build_ext.run`, and only under `sys.platform == 'win32' and use_hip`, which is the same `win32` block that writes the file. The file therefore always exists when the override copies it. `os`, `shutil` and `json` are still used. No orphaned code is left: the old `self.inplace` test, which was always False there, is gone at 225236c47.
- CUDA and Linux paths: the override calls `super()` first and adds work only on win32 with HIP. The delta has no compile or link code, so the nvcc comparison of Ruling 4 (CUDA compile check at 24a62ef95) still holds.
- Commit hygiene: the title has the `[ROCm]` prefix and is 71 characters. No Co-Authored-By or noreply trailer. The body discloses AI assistance and has a Test Plan with fenced commands. The messages and diff for 24a62ef95..225236c47 are ASCII. `utils/prose.py` on the 225236c47 message: clean. `python3 utils/jargon.py --port cupy`: clean, with the clone's local `main` set to upstream base 18b54de, as in the 2026-11-06b review. flake8 7.x on `_command.py`: clean. The porter's PR-prep squash note (do not repeat 161d6e87e's "only for `--inplace`" claim) still applies.

### Linux HIP no-change check (gfx1201, TheRock pip ROCm, HIP 71626385, Python 3.11, setuptools 79.0.1, Cython 3.2.9, numpy 2.4.6 in the job venv)

The same script was run in two worktrees, `agent_space/wt-24a62ef95` and `agent_space/wt-225236c47` (submodules cccl 4ee3a7b, dlpack cd0d5e4, jitify 1a0ca0e, xsf 2e1e697), built in parallel:

```bash
export ROCM_HOME=/opt/python-3.11-venv/lib/python3.11/site-packages/_rocm_sdk_devel
export PATH="$FLEET_VENV/bin:$ROCM_HOME/bin:$PATH" LD_LIBRARY_PATH="$ROCM_HOME/lib" CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx1201 CUPY_NUM_BUILD_JOBS=12
utils/timeit.sh cupy compile -- bash -c "cd agent_space/wt-<sha> && python setup.py build_ext --inplace -v"
```

- Both builds: EXIT 0 (about 273 s each). The configure summary is the same (cuda 71626385, cub 400700, nccl 23007, random, thrust and dlpack Yes). Each has 472 warning lines, identical after path normalisation, and the same 64-entry `.so` list.
- All 131 command lines are **identical** once the tree path is normalised: 64 g++ compiles, 64 links and 3 hipcc device compiles. `CUPY_CACHE_KEY` is the same in both trees (bad50f9b), as expected because the delta touches no header. Extraction note: one link line in the base log was interleaved behind a diagnostic gutter (`      | INFO:root:...`), so match with `grep -o`, not an anchored `^` grep.
- The `nm -D --defined-only` output of every `.so` is identical (6930 lines), with `__hip_cuid_*` excluded. No `_depends.json` is written on Linux (`cupy/.data` is empty).
- Smoke on the 225236c47 tree, under `ulimit -c 0` with `HIP_VISIBLE_DEVICES=1` (gfx1201): pass. It covered an elementwise op and reduction (90.0), a RawKernel (100.0), random plus sort, and FFT against NumPy. The `_ARRAY_API not found` line is the known shared scipy 1.10 noise.
- `python -m pytest tests/install_tests tests/import_tests`, run from the worktree: 30 passed, 2 skipped. The skips are `test_build.py:138` ("For ROCm/HIP environment") and `test_features.py:23` ("For CUDA environment", because `CUPY_INSTALL_USE_HIP` was not exported at test time). The stats.jsonl `test` row with exit 4 is a wrong-cwd invocation through timeit.sh (no tests collected), not a failure.

- 2026-11-09: jeff filed the three Windows bug reports on ROCm/TheRock: #9845 (hiprtc + MSVC <complex>), #9848 (hiprtc absolute program name), #9849 (hipcc.exe argument quoting). The nan() fix goes to llvm/llvm-project as a PR (prepared and tested on mi355).
## Validation 2026-11-09 (linux-gfx1201, validator): revalidate at 225236c47 against this platform's 24a62ef95 results

Verdict: **pass, same outcomes as 24a62ef95.** The delta 24a62ef95..225236c47 is `install/cupy_builder/_command.py` only (Windows HIP builds). Host: gfx1201 (32 GiB, `HIP_VISIBLE_DEVICES=0`), TheRock pip ROCm `_rocm_sdk_devel` (runtime 71626385), Python 3.11.17. Fresh job venv with Cython 3.2.9, numpy 2.4.6, scipy 1.17.1, hypothesis 6.54.6, pytest 7.3.2, pytest-xdist 3.3.1, pytest-timeout and fastrlock installed, matching the 24a62ef95 run. Submodules: cccl 4ee3a7b, dlpack cd0d5e4, jitify 1a0ca0e, xsf 2e1e697. The 24a62ef95 references are the build log and junit XMLs from that validation, which are still on this host under the earlier job's `agent_space`. No 24a62ef95 rebuild was needed.

### Build

```bash
export ROCM_HOME=/opt/python-3.11-venv/lib/python3.11/site-packages/_rocm_sdk_devel
export PATH="$FLEET_VENV/bin:$ROCM_HOME/bin:$PATH" LD_LIBRARY_PATH="$ROCM_HOME/lib"
export CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx1201 CUPY_NUM_BUILD_JOBS=12
utils/timeit.sh cupy compile -- bash -c "cd projects/cupy/src && python setup.py build_ext --inplace -v"
```

- EXIT 0 in 264 s. The configure summary is the same as at 24a62ef95 (cuda 71626385, cub 400700, nccl 23007, random, thrust and dlpack Yes), with 472 warning lines in both logs.
- I extracted the command lines with `grep -oE "(g\+\+ |Command: \['/[^ ]*/bin/hipcc).*"` and normalised the tree path, the job venv path and `CUPY_CACHE_KEY`. All **131 compile/link command lines are byte-identical** to the 24a62ef95 validation build log: 64 g++ compiles, 64 links and 3 hipcc device compiles. `CUPY_CACHE_KEY` is bad50f9b in both.
- `nm -D --defined-only` of all 64 `.so` (excluding `__hip_cuid_*`) gives 6930 lines, the same set as the 24a62ef95 build from review 2026-11-09b. `cupy/.data` is empty because nothing is written on Linux.

### Tests (`ulimit -c 0`, one pytest process at a time, `CUPY_CACHE_DIR=agent_space/kcache`, `PYTHONPATH` = the source tree, run from the tree)

```bash
python -m pytest tests/install_tests tests/import_tests -p no:cacheprovider -rfE -q
python -m pytest <suite> -p no:cacheprovider -rfE -q -n 8 --dist loadfile --timeout 1800 --timeout-method=thread --junitxml=...
```

I compared outcomes per test id against the 24a62ef95 junit XMLs, filtered to the same suite prefix, with the 24a62ef95 `cupyx` rerun superseding as in that classification. For each failing id I also compared the first message line, after masking numbers and `/tmp/...` paths.

| suite | 225236c47 | 24a62ef95 | outcome changes | failing ids with a different message |
|---|---|---|---|---|
| install_tests + import_tests | 31 passed, 1 skipped | 31 passed, 1 skipped (reviews) | -- | -- |
| cupy_tests/core_tests | 2861 passed, 162 failed, 495 skipped, 15 xfailed (13 min 38 s) | 2861 / 162 / 495 / 15 | 0 | 0 |
| cupyx_tests/scipy_tests/ndimage_tests | 24126 passed, 1789 skipped, 114 xfailed, 0 failed | 24126 / 1789 / 114 / 0 (after the `hipErrorNoBinaryForGpu` rerun) | 0 | -- |
| cupyx_tests/scipy_tests/special_tests | 479 passed, 13 failed, 46 skipped | 479 / 13 / 46 | 0 | 0 |

- The 162 core_tests failures are the upstream-common set classified at 24a62ef95: bfloat16 hiprtc, `hipErrorInvalidDevice` with one GPU visible, and the rest. The 13 special failures are the xsf `cxx::complex`/`thrust::complex` calls recorded there. `TestElementwiseGUFuncLike` and `TestPoissonBinomCDF` (the 4ccded519 fixes) still pass.
- No `hipErrorNoBinaryForGpu` this time; ndimage needed no rerun.
- Harness notes, not results:
  - The first ndimage invocation used the wrong path, `tests/cupyx_tests/ndimage_tests`: pytest exit 5, no tests, which is the stats.jsonl row with exit 5.
  - A second, cold-kernel-cache invocation was killed by the agent harness's background time limit at about 95% with no failures shown. That run has no stats row; its log is `agent_space/res-ndimage-killed.log`.
  - The third run, with a warm cache, is the result above (117 s).
- Since nothing differed from 24a62ef95, the full-suite run and the upstream re-classification were not needed.

### Other gates

- Jargon: `python3 utils/jargon.py --port cupy` reports clean, with the clone's local `main` at upstream 18b54de and `moat-port` at origin/moat-port.
- Docs: unchanged since 24a62ef95 (install.rst, checked by the reviews).
- Integrity: `git -C projects/cupy/src status --porcelain --untracked-files=no` is empty, and HEAD is 225236c47.
- CUDA gate: not run (no CUDA toolkit on this host). The delta has no compile or link path, so the nvcc 12.8 compile check at 24a62ef95 (linux-gfx950, above) still applies, as both reviews of this delta concluded.
## Validation 2026-11-09 (linux-gfx90a, validator): revalidate at 225236c47 against 24a62ef95

Port: ROCm/cupy `moat-port` at **225236c47**, compared with this platform's 24a62ef95 record (Validation 2026-11-06 above). The delta 24a62ef95..225236c47 is `install/cupy_builder/_command.py` only (`classify`: mixed), and it adds work only under win32 with HIP. Host: gfx90a (MI210-class, wave64), TheRock pip ROCm (rocm-sdk 10.1.0, HIP 71626385, hipconfig 7.16.26385), Python 3.11.17, setuptools 79.0.1, Cython 3.2.9, numpy 2.4.6, scipy 1.17.1, pytest 7.3.2, pytest-xdist 3.3.1, pytest-timeout 2.4.0, hypothesis 6.56.4 (6.54.6 at 24a62ef95), optuna 5.0.0, all in the job venv. One GPU (`HIP_VISIBLE_DEVICES` pinned by the dispatcher).

### Build (both shas, same script, in parallel; 24a62ef95 in worktree `agent_space/wt-24a62ef95`, same submodules cccl 4ee3a7b, dlpack cd0d5e4, jitify 1a0ca0e, xsf 2e1e697)

```bash
export ROCM_HOME=$JOB/venv-base-links/_rocm_sdk_devel
export PATH="$FLEET_VENV/bin:$ROCM_HOME/bin:$PATH" LD_LIBRARY_PATH="$ROCM_HOME/lib"
export CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx90a CUPY_NUM_BUILD_JOBS=32
utils/timeit.sh cupy compile -- bash -c "cd projects/cupy/src && python setup.py build_ext --inplace -v"
(cd agent_space/wt-24a62ef95 && python setup.py build_ext --inplace -v)
```

- Both EXIT 0, with the same configure summary (cuda 71626385, cub 400700, nccl 23007, random, thrust and dlpack Yes).
- All 131 command lines are **byte-identical** after the tree path is normalised: 64 g++ compiles, 64 links and 3 hipcc device compiles (`Command: [...hipcc...]` lines). `CUPY_CACHE_KEY` is bad50f9b in both builds.
- Both builds have 472 warning lines, identical after normalisation, and the same 64 `.so` files. The `nm -D --defined-only` output of every `.so` is identical (6930 lines, `__hip_cuid_*` excluded). No `cupy/.data` is written on Linux.
- `utils/codeobj_diff.py` cannot run on this TheRock SDK: it hard-codes `/opt/rocm`, and the SDK ships no `roc-obj-ls`. The GPU runs below were done in its place, as the task asked.
- Smoke on 225236c47 passes: elementwise and reduction 90.0, RawKernel 45.0, `special.erf`, `ndimage.zoom`, FFT and SVD.

### Tests (225236c47 tree, the same pytest recipe as 24a62ef95)

```bash
ulimit -c 0
export CUPY_TEST_GPU_LIMIT=1 CUPY_TEST_FULL_COMBINATION=0 CUPY_CACHE_DIR=/dev/shm/<dir>/cache TMPDIR=/dev/shm/<dir>/tmp
utils/timeit.sh cupy test -- bash -c 'cd "$1" && shift && exec "$@"' _ projects/cupy/src \
  timeout --signal INT --kill-after 60 14400 python -m pytest -n 16 -rfEX --timeout 600 -p no:cacheprovider -q --junitxml=<out>.xml <target>
```

| target | 225236c47 | 24a62ef95 (this platform) |
|---|---|---|
| install_tests + import_tests | 31 passed, 1 skipped | 31 passed, 1 skipped |
| cupy_tests/core_tests | 130 failed, 2861 passed, 528 skipped, 14 xfailed | 130 failed |
| scipy_tests/special_tests | 13 failed, 479 passed, 46 skipped | 13 failed |
| scipy_tests/ndimage_tests | 1 failed (intermittent), 24128 passed, 1786 skipped, 114 xfailed | 1 failed (intermittent) |

- core_tests: 127 test_bfloat16, 1 test_dlpack TestNewDLPackConversion and 2 TestArrayElementwiseOp. These are the upstream failures classified at 24a62ef95. All 31 TestElementwiseGUFuncLike tests pass, so the 4ccded519 fix still holds.
- special_tests: the same 13 complex xsf calls as at 24a62ef95 (the TestDigamma x6, TestErfi, TestDawsn, TestLambertW, TestSici, TestShichi and TestWofz complex cases, plus `test_ufunc_dispatch[wofz]`).
- ndimage_tests: `test_interpolation.py::TestZoom::test_zoom_int[_param_7_{cval=1.0, mode='constant', order=0, output='empty', prefilter=True, zoom=10}]` failed with 107 of 1e6 elements wrong (max abs diff 9). This is the same intermittent as at 24a62ef95 (`TestZoom::test_zoom_float`, zoom=10, 48 of 1e6), on a different param. It did not reproduce:
  - `-k TestZoom -n 16`, 3 times on each tree: 352 passed, 4 skipped every time.
  - The whole `test_interpolation.py` under `-n 16`, once on each tree: 5203 passed on both.
  - The build is identical, so this is a host intermittent, not a port regression.
- **Host disk-full incident.** The host's root filesystem (shared by every job) reached 0 bytes free during the first run. That run produced:
  - core_tests: 1598 failed, 40 errors, from `OSError: [Errno 28] No space left on device: '/tmp/tmp...'`.
  - ndimage: a `TestMapCoordinates::test_map_coordinates_int[_param_187_...]` failure, raised as `HIPRTC_ERROR_COMPILATION (6)` with an empty log. hiprtc writes temp files, so an empty-log compile failure is the ENOSPC fingerprint here.
  - The counted run above was repeated with `TMPDIR` and `CUPY_CACHE_DIR` on `/dev/shm`, and `PYTHONDONTWRITEBYTECODE=1` for the side runs. It had no ENOSPC. `test_map_coordinates_int` passes in the full `test_interpolation.py` rerun. The first run's special_tests (13 failed) matches the rerun exactly.
- Verdict: **same outcomes as 24a62ef95** on every requested suite, so the full suite was not re-run.

### Other gates

- CUDA compile gate: not run here (no CUDA toolkit). The delta changes no compile or link code. Ruling 4's nvcc comparison at 24a62ef95 stands (reviews 2026-11-09 and 2026-11-09b).
- Jargon: `python3 utils/jargon.py --port cupy` reports clean (local `main` at 18b54de). Docs are unchanged since 24a62ef95.
- Integrity: `git -C projects/cupy/src status --porcelain` shows no modified tracked files (only in-place build output).

**Verdict: linux-gfx90a completed at 225236c47.**

- 2026-11-09: the Windows nan() bug is upstream clang's (__clang_hip_math.h _WIN32 branch); jeff opened llvm/llvm-project#240615 with the one-token fix and a test. TheRock #9849 reply (ScottTodd): hipcc is deprecated in TheRock; projects should call amdclang++ directly (docs/development/hipcc_migration.md). jeff: migrating CuPy from hipcc to amdclang++ is its own task, separate from the Windows port.

## Validation 2026-11-10 (windows-gfx1151, validator): revalidate at 225236c47 against 24a62ef95

Port: ROCm/cupy `moat-port` at **225236c47**, fork tree `git status --porcelain` empty. Same host and toolchain as the 24a62ef95 run (Radeon 8060S gfx1151, TheRock ROCm 7.14.0a20260612, Python 3.13 venv, MSVC 14.44).

Build (the path the delta touched, editable install): `source agent_space/cupy_rocm_env.sh; utils/timeit.sh cupy compile -- python -m pip install -v --no-build-isolation -e projects/cupy/src` EXIT 0, `cupy/.data/_depends.json` present afterwards, `smoke.py` OK.

Tests: same procedure as the 24a62ef95 section (driver `agent_space/cupy_val_all.sh` -> `cupy_val.sh`, per file, one pytest process at a time, `ulimit -c 0`, `CUPY_TEST_GPU_LIMIT=1 CUPY_GPU_MEMORY_LIMIT=25% CUPY_TEST_FULL_COMBINATION=0`, `-m "not slow and not multi_gpu" --timeout 1200`, stages ii, iii, iv in the same file order, texture last). 302 files.

Counts: **98067 passed, 254 failed, 0 error, 11521 skipped** (109842 junit records). These equal the 24a62ef95 totals. Per-test comparison of the junit records (`agent_space/cupy_sum.py`): 0 new failures, 0 tests that failed before and now do not, same set of 109842 test ids. The 254 failures are therefore the same list classified at 24a62ef95 (243 identical on the Linux upstream base, 4 Windows/APU runtime or harness, 7 double `nan("")` toolchain defect). Nine files return pytest rc=5 (nothing collected), as before. No hang, TDR or bugcheck; the machine stayed responsive. The warm hiprtc cache made the run much shorter than the 11 h of the first run.

Other gates: CUDA compile gate not run on this host (Linux validators carry it; the delta changes no CUDA branch). `jargon.py --port cupy` clean. Docs: install.rst Windows ROCm section unchanged and present.

**Verdict: windows-gfx1151 completed at 225236c47.** No new port defects.

## Review PR 2026-11-10

Review PR opened by jeff's approval of the exact title and body: https://github.com/ROCm/cupy/pull/76 (`moat-port` -> `main`, 17 commits, 20 files, head `225236c47`, mergeable). Title: `[ROCm] Support building and running CuPy for ROCm on Windows`. Before approving, jeff asked about three points, answered in the session: the Windows SDK is TheRock 7.14.0a20260612 (the laptop pin, not a chosen trade-off; the Linux hosts run rocm-sdk 10.1.0, which reports HIP 7.16); device code uses hipcc to mirror upstream's Linux HIP build (deferral `cupy-hipcc-to-amdclang` still awaits a ruling); and b2cb1b3 goes upstream only through this PR. Not run: a Windows validation on a 10.x SDK. After the PR publishes, jeff notifies the ROCm/cupy owners (Ruling 6).

## Fix round 2026-11-10 (porter, windows-gfx1151): mypy annotations

Trigger: review PR https://github.com/ROCm/cupy/pull/76 CI job static-checks failed in the pre-commit `mypy` hook: `cupy/_environment.py:601: error: Need type annotation for "_win32_dll_directories"  [var-annotated]`. Upstream runs the same pre-commit, so it would fail there too.

Running the hooks locally on Windows (`pre-commit run mypy --all-files`, mypy 2.3.0 as pinned in `.pre-commit-config.yaml`, PRE_COMMIT_HOME under agent_space) also showed the `mypy (install)` hook failing, which Linux CI does not see because mypy skips `sys.platform == 'win32'` branches on Linux: `_features.py:202-204` (`"object" has no attribute "remove"` on the HIP feature dict, from 186c05c7a) and `_command.py:221` (`Call to untyped function "configure_msvc_for_hip"`, from 2d2388d10). Both are our code, so they are fixed in the same commit.

Commit **a6e01258f** `[ROCm] Annotate the Windows ROCm helpers for mypy` (on top of 225236c47, fast-forward push to `moat-port`; no upstream PR exists): `_win32_dll_directories: list[Any]` (typeshed defines `os.add_dll_directory` only for win32, so `Any`), `HIP_cuda_nvtx_cusolver: dict[str, Any]` (matches `_from_dict`), `configure_msvc_for_hip(compiler: Any) -> None` plus `from typing import Any` in install_build.py. No behavior change.

Checks: `pre-commit run mypy --all-files` both hooks Passed; pre-commit env mypy `--platform linux --ignore-missing-imports cupy cupyx cupy_backends .github .pfnci` Success (350 files); `--config-file install/mypy.ini install` Success on `--platform linux` and `--platform win32`; `pre-commit run --files` on the three files all Passed (autopep8, ruff). Note: a plain venv mypy with `packaging` installed reports `cupy/testing/_helper.py:44 [arg-type]` (upstream code); the pre-commit env lacks packaging, so CI does not. flake8 F824 hits in install_build.py are upstream code (the repo lints with ruff).

Sanity on windows-gfx1151 (`source agent_space/cupy_rocm_env.sh`, editable install, `ulimit -c 0`): `cupy.arange(10, float32)*2 .sum()` = 90.0; `pytest tests/install_tests tests/import_tests`: 31 passed, 1 skipped. `jargon.py --port cupy` clean, `prose.py` clean.

State: review-passed -> porting -> ported; `advance-head` a6e01258f. `classify 225236c47 a6e01258f`: mixed (not arch-independent), so linux-gfx90a, linux-gfx1201 and windows-gfx1151 (validated at 225236c47) owe revalidation after review. CUDA nvcc gate: the delta is Python type annotations only.

## Review 2026-11-10 (windows-gfx1151, reviewer): delta 225236c47..a6e01258f

Verdict: review-passed. No findings.

Scope: one commit, a6e01258f `[ROCm] Annotate the Windows ROCm helpers for mypy` (cupy/_environment.py:601, install/cupy_builder/_features.py:165, install/cupy_builder/install_build.py:17,214). All three files already carry `from __future__ import annotations` and Python is >= 3.11 (pyproject.toml:32), so the annotations are never evaluated at runtime: no behaviour change on any platform, and the CUDA build path (which never enters the HIP feature dict or `configure_msvc_for_hip`) is untouched. `_win32_dll_directories` is only appended to (_environment.py:633); `configure_msvc_for_hip` returns nothing on every path, so `-> None` is right; both callers (_command.py:221, cupy_setup_build.py:540) pass a distutils compiler, so `Any` is the honest type. Commit message: title 50 chars with `[ROCm]`, prose rationale, "Authored with Claude.", no Co-Authored-By, Test Plan with literal commands, ASCII only. `python utils/jargon.py --port cupy`: clean.

Reproduced, with the pre-commit hook's own mypy 2.3.0 env (PRE_COMMIT_HOME=agent_space/cupy_precommit_cache):
- base 225236c47 (temp worktree, since removed): `mypy --platform {linux,win32} --ignore-missing-imports cupy cupyx cupy_backends .github .pfnci` fails with the CI error `_environment.py:601 [var-annotated]`; `mypy --platform win32 --config-file install/mypy.ini install` fails 3 errors (`_features.py:203,204 [attr-defined]`, `_command.py:221 [no-untyped-call]`); linux install passes.
- head a6e01258f: all four (main/install x linux/win32) `Success`.
- `PYTHONUTF8=1 pre-commit run --all-files`: every hook Passed (check-illegal-windows-names Skipped, no files). Without PYTHONUTF8=1 the local `ci-generate` hook dies on Windows with `UnicodeDecodeError: 'charmap'` in .pfnci/generate.py:760 reading a CI file as cp1252; host locale issue, upstream code, Linux CI unaffected.
- Plain lint-venv mypy also reports `cupy/testing/_helper.py:44 [arg-type]`; upstream file (cc41928ce, not in the port diff), seen only because that venv has `packaging` installed. Matches the porter's note.

Revalidation advice (moatlib: `mixed`). The delta changes no executed code, so a full re-run of the suites on any host would buy nothing. What is proportionate is evidence that the head builds and imports on each platform, and that the touched code paths still run:
- linux-gfx90a, linux-gfx1201: rebuild/reinstall at a6e01258f with the recorded Linux procedure (this runs install/cupy_builder, including the edited `_features.py`), then `pytest tests/install_tests tests/import_tests` plus one short core GPU file (for example `tests/cupy_tests/core_tests/test_ndarray_elementwise_op.py`), and record completed at a6e01258f. No baseline re-run (Ruling 7 is already met at 18b54de).
- windows-gfx1151: a clean rebuild with the documented Windows command, because that is what exercises `configure_msvc_for_hip` and the win32 branch of the HIP feature dict. Then `import cupy` in a fresh process (this runs the `_win32_dll_directories` code), `pytest tests/install_tests tests/import_tests` (the porter's editable-install sanity has already passed: 31 passed, 1 skipped), and one short non-texture GPU file. The Ruling 3 four-stage order, texture stage included, was satisfied at 225236c47 and nothing on those paths changed, so I see no case for repeating it. Whether this light evidence is enough for the windows gate at the new head is jeff's call; moatlib has no carry-forward for a content change, so a validator still has to record completed at a6e01258f.
- CUDA nvcc no-regression: no new compile needed for annotation-only Python.

## Validation 2026-11-10 (linux-gfx1201, validator): revalidate at a6e01258f against this platform's 225236c47 results

Verdict: **pass, same outcomes as 225236c47.** The delta 225236c47..a6e01258f is the mypy annotation commit (cupy/_environment.py, install/cupy_builder/_features.py, install/cupy_builder/install_build.py, all under `from __future__ import annotations`); this follows the reviewer's revalidation advice above, with the full core_tests instead of one file. Host: gfx1201 (`HIP_VISIBLE_DEVICES=1`, dispatcher pin), TheRock pip ROCm `_rocm_sdk_devel` (runtime 71626385), Python 3.11.17. Job venv brought to the 225236c47 run's versions: Cython 3.2.9, numpy 2.4.6, scipy 1.17.1, hypothesis 6.54.6, pytest 7.3.2, pytest-xdist 3.3.1, pytest-timeout 2.4.0, fastrlock 0.8.4. Fork clone at a6e01258f (origin/moat-port), submodules cccl 4ee3a7b, dlpack cd0d5e4, jitify 1a0ca0e, xsf 2e1e697. References: the 225236c47 build log and junit XMLs, still on this host in the previous job's `agent_space`.

### Build

Same command as the 225236c47 validation (env.sh: `ROCM_HOME=.../_rocm_sdk_devel`, `CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx1201 CUPY_NUM_BUILD_JOBS=12`):

```bash
utils/timeit.sh cupy compile -- bash -c "cd projects/cupy/src && python setup.py build_ext --inplace -v"
```

- EXIT 0. Configure summary unchanged (cuda 71626385, cub 400700, nccl 23007, random, thrust, dlpack Yes); 474 warning lines in both logs; `CUPY_CACHE_KEY` bad50f9b in both.
- Command lines extracted with `grep -oE "(g\+\+ |Command: \['/[^ ]*/bin/hipcc).*"`, tree path, venv path and cache key normalised: **131 lines (64 g++ compiles, 64 links, 3 hipcc device compiles), identical as a sorted set** to the 225236c47 build; only the emission order differs, from the parallel build.
- `nm -D --defined-only` names of all 64 `.so` (excluding `__hip_cuid_*`): byte-identical to the 225236c47 build tree.

### Tests (`ulimit -c 0`, one pytest process at a time, run from the tree with `PYTHONPATH` = the tree)

```bash
python -m pytest tests/install_tests tests/import_tests -p no:cacheprovider -rfE -q
python -m pytest tests/cupy_tests/core_tests -p no:cacheprovider -rfE -q -n 8 --dist loadfile --timeout 1800 --timeout-method=thread --junitxml=...
```

| suite | a6e01258f | 225236c47 | outcome changes | failing ids with a different message |
|---|---|---|---|---|
| install_tests + import_tests | 31 passed, 1 skipped | 31 passed, 1 skipped | 0 | -- |
| cupy_tests/core_tests | 2861 passed, 162 failed, 495 skipped, 15 xfailed (13 min 16 s) | 2861 / 162 / 495 / 15 | 0 | 0 |

- Per test id comparison of the junit XMLs; for each failing id the first message line compared after masking numbers and `/tmp` paths. The 162 failures are the upstream-common set classified at 24a62ef95 (bfloat16 hiprtc, `hipErrorInvalidDevice` with one GPU visible, ...). `TestElementwiseGUFuncLike` (the 4ccded519 fix) still passes.
- Nothing differed, so no full-suite run or upstream re-classification was needed.

### Other gates

- Jargon: `python3 utils/jargon.py --port cupy` clean (local `main` at upstream 18b54de).
- Docs: unchanged by the delta.
- Integrity: `git -C projects/cupy/src status --porcelain --untracked-files=no` empty, HEAD a6e01258f.
- CUDA gate: not run (no CUDA toolkit on this host); the delta is Python annotations only, never evaluated at runtime, per the review above.
## Validation 2026-11-10 (linux-gfx90a, validator): revalidate at a6e01258f against 225236c47

Port: ROCm/cupy `moat-port` at **a6e01258f**, compared with this platform's 225236c47 record (Validation 2026-11-09 above). The delta is a6e01258f only (mypy annotations in `cupy/_environment.py`, `install/cupy_builder/_features.py`, `install/cupy_builder/install_build.py`, all under `from __future__ import annotations`). Fresh fork clone, same submodules (cccl 4ee3a7b, dlpack cd0d5e4, jitify 1a0ca0e, xsf 2e1e697). Same host and toolchain: gfx90a (MI210-class, wave64), TheRock pip ROCm (rocm-sdk 10.1.0, HIP 71626385, hipconfig 7.16.26385), Python 3.11.17, setuptools 79.0.1, Cython 3.2.9, numpy 2.4.6, scipy 1.17.1, pytest 7.3.2, pytest-xdist 3.3.1, pytest-timeout 2.4.0, hypothesis 6.56.4, optuna 5.0.0, fastrlock 0.8.4 in the job venv. One GPU (`HIP_VISIBLE_DEVICES` pinned by the dispatcher).

### Build (the recorded procedure)

```bash
export ROCM_HOME=$JOB/venv-base-links/_rocm_sdk_devel
export PATH="$FLEET_VENV/bin:$ROCM_HOME/bin:$PATH" LD_LIBRARY_PATH="$ROCM_HOME/lib"
export CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx90a CUPY_NUM_BUILD_JOBS=32
utils/timeit.sh cupy compile -- bash -c "cd projects/cupy/src && python setup.py build_ext --inplace -v"
```

- EXIT 0, same configure summary (cuda 71626385, cub 400700, nccl 23007, random, thrust and dlpack Yes).
- Compared with the 225236c47 build log of this platform (tree and job paths normalised): the 128 g++ compile and link lines and the 3 hipcc `Command: [...]` lines are **byte-identical**. `CUPY_CACHE_KEY` is bad50f9b in both. The warning lines are identical (474 lines matching `warning`). The same 64 `.so` files. `nm -D --defined-only` of every `.so` is identical (6930 lines, `__hip_cuid_*` excluded).

### Tests (same pytest recipe as 225236c47; `ulimit -c 0`, `CUPY_TEST_GPU_LIMIT=1 CUPY_TEST_FULL_COMBINATION=0`, `CUPY_CACHE_DIR` and `TMPDIR` on `/dev/shm`, `-n 16 -rfEX --timeout 600 -p no:cacheprovider`)

| target | a6e01258f | 225236c47 (this platform) |
|---|---|---|
| install_tests + import_tests | 31 passed, 1 skipped | 31 passed, 1 skipped |
| cupy_tests/core_tests | 130 failed, 2861 passed, 528 skipped, 14 xfailed (524 s) | 130 failed, 2861 passed, 528 skipped, 14 xfailed |

- core_tests failures: 127 test_bfloat16, 1 test_dlpack TestNewDLPackConversion, 2 TestArrayElementwiseOp (`test_pow_python_scalar_fastpath[3]`, `[3.0]`). The same classes and counts as 225236c47, all classified as upstream's at 24a62ef95. All 31 TestElementwiseGUFuncLike tests pass (the 4ccded519 fix holds).
- The 225236c47 counted rerun kept no junit file, so this comparison is by class and count from that record, not per test id. Every one of the 130 failing ids is also a failure in the surviving junit file of that job's first (disk-full) run.
- Same outcomes, so the full suite was not re-run.

### Other gates

- CUDA compile gate: not run here (no CUDA toolkit); the delta is Python type annotations only, and no compile or link line changed.
- Jargon: `python3 utils/jargon.py --port cupy` clean (fork `main` 6efc0a448 fetched locally). Docs unchanged by the delta.
- Integrity: `git -C projects/cupy/src status --porcelain` shows no modified tracked files (only in-place build output).

**Verdict: linux-gfx90a completed at a6e01258f.**

## Validation 2026-11-10 (windows-gfx1151, validator): revalidate at a6e01258f against 225236c47

Port: ROCm/cupy `moat-port` at **a6e01258f** (the mypy annotation commit), fork tree `git status --porcelain` shows no modified tracked files. Host: Radeon 8060S gfx1151, TheRock ROCm 7.14.0a20260612, Python 3.13 venv, MSVC 14.44 x64 (`source agent_space/cupy_rocm_env.sh`). Full procedure of the 225236c47 run, not the reviewer's lighter option.

Build: `git -C projects/cupy/src clean -fdxq` first (the first install skipped every extension as up-to-date, so it was discarded), then `utils/timeit.sh cupy compile -- python -m pip install -v --no-build-isolation -e projects/cupy/src` EXIT 0 in about 9 min (log `C:/Users/jdaily/cupy-work/build-a6e.log`); `cupy/.data/_depends.json` present; `smoke.py` OK. This exercised the edited `configure_msvc_for_hip` and the Windows HIP feature dict.

Tests: `agent_space/cupy_val_all.sh` -> `cupy_val.sh` (302 files, stages ii, iii, iv, texture last, one pytest process at a time, `ulimit -c 0`, `CUPY_TEST_GPU_LIMIT=1 CUPY_GPU_MEMORY_LIMIT=25% CUPY_TEST_FULL_COMBINATION=0`, `-m "not slow and not multi_gpu" --timeout 1200`), teardown watcher `agent_space/cupy_teardown_watch.sh` alongside. test_ndarray_copy_and_view.py printed its summary (54 passed, 7 skipped) and hung in teardown as known; the watcher's kill reached the child but not the venv launcher parent, which I killed by hand (taskkill), so that file records rc=1 and all junit results are intact.

Counts: **98067 passed, 254 failed, 0 error, 11521 skipped** (109842 junit records), equal to 225236c47. `agent_space/cupy_sum_a6e.py` per-test comparison against the 225236c47 junit set: 0 new failures, 0 old failures now passing, 0 missing, 0 extra test ids. Per-file rc identical (9 files rc=5 nothing collected, 31 rc=1 from test failures plus the teardown-killed file as before). The 254 failures are the list already classified (243 identical on the Linux upstream base, 4 Windows/APU runtime or harness, 7 double `nan("")` toolchain defect). No TDR, bugcheck or instability.

Other gates: CUDA compile gate not run on this host (the delta is Python annotations only). `jargon.py --port cupy` clean. Docs unchanged.

**Verdict: windows-gfx1151 completed at a6e01258f.** No new port defects.

## Completeness audit round 2026-12-22 (porter, linux-gfx942)

Asked for by jeff after cuCIM's planner found `Device().attributes` and `cudaDevAttr*` wrong on ROCm 10.2: compare every value CuPy's HIP build hard-codes with ROCm's own headers, fix the mismatches, test values and not types, and account for every test the suite skips on HIP. Fork ROCm/cupy, branch `moat-fix-10467`, 21 commits on a6e01258f, tip **761155aac**. The upstream PR and `moat-port` are untouched, and so is the `cupy-14.2` release line, which takes the same commits later for v14.2.0-amd1. The deferral is `hip-device-attribute-enum` here; cucim's `cupy-hip-device-attribute-enum` is closed as moved.

### Results

- 58 of 478 hard-coded values were wrong or missing at a6e01258f. All are fixed; the tip has 503 values and no mismatch. The full table is at the end of this section.
- The suite found worse than wrong constants. `A @ x` and `A.sum()` gave wrong numbers without an error for sparse matrices with 64-bit indices, and fourteen public functions did not compile for some or all inputs on HIP.
- Full suite, a6e01258f against the tip, compared per test id: 450 failures became 182, 3869 xfails and 300 skips became passes, and no test regressed. This platform had no earlier validation of cupy, so the baseline is a6e01258f run here.

### Mismatches found and fixed

| family | what was wrong at a6e01258f | commit |
|---|---|---|
| device attributes (44) | all but 2 of the 46 `cudaDevAttr*` values used an old numbering: `MaxThreadsPerBlock` read 0, `WarpSize` 1. They come from the HIP header now, and 25 attributes were added | 01a504e26 |
| pointer memory type (2) | pinned host memory reported as device (2, now 1), ordinary host memory as pinned (1, now 0) | 07572d682 |
| runtime error (1) | `cudaErrorContextIsDestroyed` was 999, HIP's unknown error; now 709 | d408c2649 |
| status tables (8) | hipBLAS 10 and 11, rocBLAS 13 to 15, hipRAND 1000, RCCL 7 and 8 had no name, so raising the error was a `KeyError` | 019bb9e75 |
| hipBLAS datatypes (3) | `CUDA_R_16BF`, `CUDA_R_32I` and `CUDA_C_32I` threw a C++ exception that ended the interpreter | f00db3aaa, 14ade418d |

### Other defects fixed

| defect on HIP | commit |
|---|---|
| Products of CSR or CSC matrices with 64-bit indices and dense arrays, and `sum()`, silently wrong: the legacy `csrmv` and `csrmm2` read the indices as 32-bit | cff6c8d49 |
| Dense arrays without non-zeros could not be converted to sparse and back | 5a4eec0d3 |
| `spsolve_triangular` raised `AttributeError` for COO input | 65e1adbe4 |
| `bitwise_and.at`, `bitwise_or.at` and `bitwise_xor.at` did not compile for int64 | a34fd01f5 |
| `bitwise_count`, `wofz` and complex linear `chirp` did not compile | 0260a7e03 |
| `digamma`, `dawsn`, `erfi`, `lambertw`, `sici` and `shichi` did not compile for complex input | 761155aac |
| `cumsum` and `cumprod` along an axis longer than 512 did not compile (upstream 55748ada6) | 6ad1ba963 |
| bfloat16 kernels did not compile (upstream 87d84d41c; also dabe4f9e9 above) | ec7b8601c |
| Kernels that include C++ standard headers did not compile with the ROCm 10.2 Python packages, `random.choice` among them. Our own fix 2a1edfad9 from the release line; it was not part of the request, and 216 tests failed without it | 3aaa1ad93 |

The rest are test-only: 71e823139, f181762b8, de66682d8, 66c627e19, 11eb84994, 3badd9f53.

### Build

gfx942 (MI300X, wave64), TheRock pip ROCm 10.2.0 (HIP 7.17.26434), Python 3.11, setuptools 84.2.1, Cython 3.2.4, numpy 2.0.2, scipy 1.17.1.

```bash
export ROCM_HOME=$JOB/venv-base-links/_rocm_sdk_devel
export PATH="$FLEET_VENV/bin:$ROCM_HOME/bin:$PATH" LD_LIBRARY_PATH="$ROCM_HOME/lib"
export CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=gfx942 CUPY_NUM_BUILD_JOBS=64 CUPY_NUM_NVCC_THREADS=2
utils/timeit.sh cupy compile -- bash -c "cd projects/cupy/src && python setup.py build_ext --inplace -v"
```

**Build clean, or `touch` every `.pyx` first.** Cython does not see that `_runtime_enum.pxd` changed, and an incremental build kept the old constants in 57 of 65 modules. A clean copy built 64 extensions, and the audit against it gives the same table.

Unset `LD_LIBRARY_PATH` before running MOAT's own tools: with it set, `git push` from inside `moatlib.py` and `deferred.py` failed three times without a reason.

### Tests

`ulimit -c 0`, one GPU pinned, a timeout around every run, `PYTHONPATH` = the tree, `CUPY_TEST_GPU_LIMIT=1 CUPY_TEST_FULL_COMBINATION=0 GPU_MAX_HW_QUEUES=1`:

```bash
python -m pytest -n 6 -rfEX --timeout 600 -p no:cacheprovider -q --junitxml=<out>.xml <file or directory>
```

| | a6e01258f | tip |
|---|---|---|
| passed | 98457 | 102888 |
| failed | 450 | 205, of which 23 pass since the last two commits |
| skipped | 7842 | 7547 |
| xfailed | 4725 | 856 |

The full run was at 11eb84994. The three commits after it change `_routines_math.pyx`, seven files in `cupyx/scipy/special` and two test files; every test file they touch, and `special_tests`, `math_tests` except `test_arithmetic.py`, `cuda_tests`, `stats_tests` and `test_cusparse.py`, ran again at the tip (6614 passed; the 4 failures are the launch-size ones below).

`test_bfloat16.py` skips itself with numpy 2.0. With numpy 2.2.6 and ml_dtypes 0.5.4 it gives 132 passed and 2 xfailed; a6e01258f gives 127 failed.

New tests, each failing at a6e01258f: `test_device_attributes_values`, `test_constants_match_hip_header` (compares with the header through a hipcc kernel), the pointer type test, `test_hip_status_names`, `test_status_names`, `test_hip_gemm_ex_int8` (ends the interpreter there), `TestInt64DenseProduct`. `cudaErrorContextIsDestroyed` has no test because Python cannot reach it.

The 182 failures left, all present at a6e01258f:

| count | tests | reason |
|---|---|---|
| 145 | spline interpolation, `spsolve` | CuPy has no HIP path for `csrlsvqr`, which hipSOLVER 10.2 has |
| 12 | `test_rfft_input_alignment` | hipFFT's float32 error, 1.5e-3 against a tolerance of 1e-3 |
| 7 | `TestRotate` | rounding |
| 4 | `TestSVD` loop | 2.29e-13 against 2.27e-13 |
| 4 | `TestBatchScanSizeOverInt32Max` | more than 2^32 work items in one dimension, which HIP refuses |
| 2 | `test_pow_python_scalar_fastpath` | complex64 `pow`, relative error 4e-7 |
| 2 | `TestUfuncSlow` | the 600 s timeout |
| 5 | `test_optimize`, `test_installed`, `TestCubHistogram` | this environment: no optuna, CuPy not installed as a package, pytest 7.3 |
| 1 | `TestEigsh::test_clustered_large_k_gaussian` | intermittent: failed 3 of 6 repeats on each tree, once with an eigenvalue of 56.4 instead of 50. It passed in the baseline's full run and failed in the tip's. One baseline repeat crashed the interpreter |

### Skip and xfail inventory

Every HIP condition in the tests was switched off and the tests run on ROCm 10.2. A skip raised inside a dtype loop counts as a pass in the report, so the reports alone do not show them. The port's own commits had added no skip. Against v14.2.0, five conditions came from upstream's main: `TestInt8Tensordot`, `TestMatmulInt8`, `test_lsqr_rejects_complex`, the CSC xfail of `TestEigshSM`, and `test_spsm_reuse`.

Removed because the tests pass:

| group | reason it gave |
|---|---|
| CSR, CSC and DIA arithmetic, transposed products, empty matrices (about 3,500 xfails) | "may be buggy", null pointers |
| generic hipSPARSE products and `spsm` in `test_cusparse.py` | "may be buggy" |
| int8 `matmul` and `tensordot` | "NVIDIA-only"; only the fallback warning test is |
| float16 `atomicAdd`, int64 bitwise `at` | "not supported in HIP"; the first is, the second is now |
| 32-bit boundary arrays, managed memory in DLPack, indexing, `tobytes` | old ROCm errors |
| median and percentile filters, `extrema`, `fftconvolve`, `oaconvolve` | old ROCm errors |
| `polyfit` of degree 0, complex `roots`, `delete`, `broadcast_arrays`, `dgmm` with a negative increment | "may have a bug" |
| Thrust sorts, `equal`, `mismatch`, `swap_ranges` | compile errors |
| chi-square, Poisson and binomial distributions | "failures observed on HIP" |

Kept, with the reason as checked:

| group | reason |
|---|---|
| `eig`, `eigvals` | rocSOLVER 10.2 has no `geev` |
| `lsqr`, `csrlsvqr`, `spsolve`, splines | no HIP path in CuPy; hipSOLVER 10.2 has `csrlsvqr` |
| cooperative groups, `channelize_poly` | CuPy raises "not supported on HIP" |
| textures (four places, one a whole module) | CuPy's HIP stubs do nothing |
| async allocator, memory pools, graphs | CuPy's HIP stubs return an error; graph capture partly works |
| hipFFT callbacks, multi-GPU FFT | CuPy raises on HIP |
| `PlanNd` for C2R | CuPy uses `Plan1d` on HIP |
| `PlanNd` with axes (0, 1) | passes now, but `_default_fft_func` still avoids it because of ROCm 3.5; left, since it only costs speed |
| Thrust set operations | do not compile |
| `csrgemm` transposed | hipSPARSE returns NOT_SUPPORTED |
| `csrsm2` with `'H'` | not supported for CSC and complex data |
| `affine_transform`, `shift` and `rotate` to integers | off by 1 to 3 in under 1% of the elements |
| `lfilter_zi` with zeros `(1, 2)` | GPU memory fault in the SVD; the skip still says SIGABRT |
| `delaunay` pathological data | hangs |
| `LOBPCG::test_maxit_None` | still fails |
| mdspan, Jitify, cubin and ptx, context API, stream 0 in DLPack, CUDA warnings, dynamic parallelism, name expression cache, cuSPARSE version table | CUDA only |
| hiprtc `#error`, "clearing memo" | pass now; left because the reasons describe order-dependent failures |
| conditions on ROCm before 5 | never true on a supported ROCm; dead code left alone |
| managed memory DLPack to CPU | HIP makes a copy, CUDA shares the memory |

HIP has these functions, but CuPy's stubs still return `hipErrorUnknown`: host register and unregister, `DeviceSetLimit`, `MallocAsync` and memory pools, arrays and 2D and 3D copies, `GraphUpload`, `cuLink*`, occupancy, cooperative launch. The texture object stubs return success and do nothing.

### What the review must check

1. **nvcc compile on the mi355 host is owed.** Files CUDA also compiles: `_runtime_enum.pxd`, `_routines_binary.pyx`, `_routines_math.pyx`, `atomics.cuh`, `bfloat16.cuh`, `cublas.pyx`, `curand.pyx`, `cusolver.pyx`, `nccl.pyx`, `_waveforms.py`, `cupyx/scipy/special/_xsf.py` and the seven functions using it. Run `test_special`, `test_waveforms` and `test_elementwise.py -k bitwise_count` there. The CUDA constants were not edited.
2. **Random streams change on HIP.** The generators size their state from `MaxThreadsPerBlock` and others, which now read correctly (XORWOW: 622592 states, was 2048). `default_rng(0)` gives the same first 2048 values and different ones after that. The legacy `RandomState` is unchanged.
3. **The removed conditions were checked only on gfx942 with ROCm 10.2.** Wave32 and ROCm 7 are not covered.
4. **3aaa1ad93 is an addition to the request.** It can be left out without touching the other commits, but 216 tests then fail with the ROCm Python packages.
5. For the squash list: f00db3aaa, ec7b8601c and 6ad1ba963 are upstream commits with upstream's messages, so the commit gate reports the first two (no disclosure, no Test Plan, no prefix). 71e823139 is titled `lint` and removes an unused import, which the gate accepts only for whitespace. f181762b8 says that the conditions left name a function or a ROCm before 5; `test_maxit_None` is a third kind.
6. Texture limits in `Device().attributes` differ between processes on MI300X (0, 32767, 2147483647). The enum values are right, so HIP seems to return uninitialized memory.
7. GitHub reports that the fork moved from `ROCm/cupy` to `AMD-Ecosystem/cupy`. The push went through the redirect; `fork_url` in `status.json` still has the old name.
8. `GPUDirectRDMA*` attributes are left out: ROCm 10.2 has them and ROCm 7.0 does not.

### Full table

The comparison reads the values from the built modules and from a program compiled against the ROCm 10.2 headers. "absent" means that side had no entry.

| family | CuPy name | value at a6e01258f | value now | ROCm 10.2 header name | header value | match at a6e01258f | match now |
|---|---|---|---|---|---|---|---|
| runtime | CUDA_C_16F | 6 | 6 | HIP_C_16F | 6 | yes | yes |
| runtime | CUDA_C_32F | 4 | 4 | HIP_C_32F | 4 | yes | yes |
| runtime | CUDA_C_32I | 11 | 11 | HIP_C_32I | 11 | yes | yes |
| runtime | CUDA_C_64F | 5 | 5 | HIP_C_64F | 5 | yes | yes |
| runtime | CUDA_C_8I | 7 | 7 | HIP_C_8I | 7 | yes | yes |
| runtime | CUDA_C_8U | 9 | 9 | HIP_C_8U | 9 | yes | yes |
| runtime | CUDA_R_16BF | 14 | 14 | HIP_R_16BF | 14 | yes | yes |
| runtime | CUDA_R_16F | 2 | 2 | HIP_R_16F | 2 | yes | yes |
| runtime | CUDA_R_32F | 0 | 0 | HIP_R_32F | 0 | yes | yes |
| runtime | CUDA_R_32I | 10 | 10 | HIP_R_32I | 10 | yes | yes |
| runtime | CUDA_R_64F | 1 | 1 | HIP_R_64F | 1 | yes | yes |
| runtime | CUDA_R_8I | 3 | 3 | HIP_R_8I | 3 | yes | yes |
| runtime | CUDA_R_8U | 8 | 8 | HIP_R_8U | 8 | yes | yes |
| runtime | cudaAddressModeBorder | 3 | 3 | hipAddressModeBorder | 3 | yes | yes |
| runtime | cudaAddressModeClamp | 1 | 1 | hipAddressModeClamp | 1 | yes | yes |
| runtime | cudaAddressModeMirror | 2 | 2 | hipAddressModeMirror | 2 | yes | yes |
| runtime | cudaAddressModeWrap | 0 | 0 | hipAddressModeWrap | 0 | yes | yes |
| runtime | cudaArrayDefault | 0 | 0 | hipArrayDefault | 0 | yes | yes |
| runtime | cudaArraySurfaceLoadStore | 2 | 2 | hipArraySurfaceLoadStore | 2 | yes | yes |
| runtime | cudaChannelFormatKindFloat | 2 | 2 | hipChannelFormatKindFloat | 2 | yes | yes |
| runtime | cudaChannelFormatKindNone | 3 | 3 | hipChannelFormatKindNone | 3 | yes | yes |
| runtime | cudaChannelFormatKindSigned | 0 | 0 | hipChannelFormatKindSigned | 0 | yes | yes |
| runtime | cudaChannelFormatKindUnsigned | 1 | 1 | hipChannelFormatKindUnsigned | 1 | yes | yes |
| runtime | cudaCpuDeviceId | -1 | -1 | hipCpuDeviceId | -1 | yes | yes |
| device attributes | cudaDevAttrAsyncEngineCount | absent | 2 | hipDeviceAttributeAsyncEngineCount | 2 | absent | yes |
| device attributes | cudaDevAttrCanMapHostMemory | 40 | 3 | hipDeviceAttributeCanMapHostMemory | 3 | NO | yes |
| device attributes | cudaDevAttrCanUseHostPointerForRegisteredMem | absent | 4 | hipDeviceAttributeCanUseHostPointerForRegisteredMem | 4 | absent | yes |
| device attributes | cudaDevAttrClockRate | 11 | 5 | hipDeviceAttributeClockRate | 5 | NO | yes |
| device attributes | cudaDevAttrComputeMode | 15 | 6 | hipDeviceAttributeComputeMode | 6 | NO | yes |
| device attributes | cudaDevAttrComputePreemptionSupported | absent | 7 | hipDeviceAttributeComputePreemptionSupported | 7 | absent | yes |
| device attributes | cudaDevAttrConcurrentKernels | 20 | 8 | hipDeviceAttributeConcurrentKernels | 8 | NO | yes |
| device attributes | cudaDevAttrConcurrentManagedAccess | 49 | 9 | hipDeviceAttributeConcurrentManagedAccess | 9 | NO | yes |
| device attributes | cudaDevAttrCooperativeLaunch | 26 | 10 | hipDeviceAttributeCooperativeLaunch | 10 | NO | yes |
| device attributes | cudaDevAttrCooperativeMultiDeviceLaunch | 27 | 11 | hipDeviceAttributeCooperativeMultiDeviceLaunch | 11 | NO | yes |
| device attributes | cudaDevAttrDirectManagedMemAccessFromHost | 48 | 13 | hipDeviceAttributeDirectManagedMemAccessFromHost | 13 | NO | yes |
| device attributes | cudaDevAttrEccEnabled | 41 | 0 | hipDeviceAttributeEccEnabled | 0 | NO | yes |
| device attributes | cudaDevAttrGlobalL1CacheSupported | absent | 14 | hipDeviceAttributeGlobalL1CacheSupported | 14 | absent | yes |
| device attributes | cudaDevAttrGlobalMemoryBusWidth | 13 | 59 | hipDeviceAttributeMemoryBusWidth | 59 | NO | yes |
| device attributes | cudaDevAttrGpuOverlap | absent | 12 | hipDeviceAttributeDeviceOverlap | 12 | absent | yes |
| device attributes | cudaDevAttrHostNativeAtomicSupported | absent | 15 | hipDeviceAttributeHostNativeAtomicSupported | 15 | absent | yes |
| device attributes | cudaDevAttrHostRegisterSupported | absent | 90 | hipDeviceAttributeHostRegisterSupported | 90 | absent | yes |
| device attributes | cudaDevAttrIntegrated | 25 | 16 | hipDeviceAttributeIntegrated | 16 | NO | yes |
| device attributes | cudaDevAttrIsMultiGpuBoard | 24 | 17 | hipDeviceAttributeIsMultiGpuBoard | 17 | NO | yes |
| device attributes | cudaDevAttrKernelExecTimeout | 39 | 18 | hipDeviceAttributeKernelExecTimeout | 18 | NO | yes |
| device attributes | cudaDevAttrL2CacheSize | 16 | 19 | hipDeviceAttributeL2CacheSize | 19 | NO | yes |
| device attributes | cudaDevAttrLocalL1CacheSupported | absent | 20 | hipDeviceAttributeLocalL1CacheSupported | 20 | absent | yes |
| device attributes | cudaDevAttrManagedMemory | 47 | 24 | hipDeviceAttributeManagedMemory | 24 | NO | yes |
| device attributes | cudaDevAttrMaxBlockDimX | 1 | 26 | hipDeviceAttributeMaxBlockDimX | 26 | NO | yes |
| device attributes | cudaDevAttrMaxBlockDimY | 2 | 27 | hipDeviceAttributeMaxBlockDimY | 27 | NO | yes |
| device attributes | cudaDevAttrMaxBlockDimZ | 3 | 28 | hipDeviceAttributeMaxBlockDimZ | 28 | NO | yes |
| device attributes | cudaDevAttrMaxBlocksPerMultiprocessor | absent | 25 | hipDeviceAttributeMaxBlocksPerMultiProcessor | 25 | absent | yes |
| device attributes | cudaDevAttrMaxGridDimX | 4 | 29 | hipDeviceAttributeMaxGridDimX | 29 | NO | yes |
| device attributes | cudaDevAttrMaxGridDimY | 5 | 30 | hipDeviceAttributeMaxGridDimY | 30 | NO | yes |
| device attributes | cudaDevAttrMaxGridDimZ | 6 | 31 | hipDeviceAttributeMaxGridDimZ | 31 | NO | yes |
| device attributes | cudaDevAttrMaxPitch | 36 | 58 | hipDeviceAttributeMaxPitch | 58 | NO | yes |
| device attributes | cudaDevAttrMaxRegistersPerBlock | 10 | 71 | hipDeviceAttributeMaxRegistersPerBlock | 71 | NO | yes |
| device attributes | cudaDevAttrMaxRegistersPerMultiprocessor | absent | 72 | hipDeviceAttributeMaxRegistersPerMultiprocessor | 72 | absent | yes |
| device attributes | cudaDevAttrMaxSharedMemoryPerBlock | 7 | 74 | hipDeviceAttributeMaxSharedMemoryPerBlock | 74 | NO | yes |
| device attributes | cudaDevAttrMaxSharedMemoryPerBlockOptin | absent | 75 | hipDeviceAttributeSharedMemPerBlockOptin | 75 | absent | yes |
| device attributes | cudaDevAttrMaxSharedMemoryPerMultiprocessor | 23 | 76 | hipDeviceAttributeSharedMemPerMultiprocessor | 76 | NO | yes |
| device attributes | cudaDevAttrMaxSurface1DWidth | absent | 32 | hipDeviceAttributeMaxSurface1D | 32 | absent | yes |
| device attributes | cudaDevAttrMaxSurfaceCubemapWidth | absent | 37 | hipDeviceAttributeMaxSurfaceCubemap | 37 | absent | yes |
| device attributes | cudaDevAttrMaxTexture1DLinearWidth | absent | 41 | hipDeviceAttributeMaxTexture1DLinear | 41 | absent | yes |
| device attributes | cudaDevAttrMaxTexture1DMipmappedWidth | absent | 42 | hipDeviceAttributeMaxTexture1DMipmap | 42 | absent | yes |
| device attributes | cudaDevAttrMaxTexture1DWidth | 28 | 39 | hipDeviceAttributeMaxTexture1DWidth | 39 | NO | yes |
| device attributes | cudaDevAttrMaxTexture2DHeight | 30 | 44 | hipDeviceAttributeMaxTexture2DHeight | 44 | NO | yes |
| device attributes | cudaDevAttrMaxTexture2DWidth | 29 | 43 | hipDeviceAttributeMaxTexture2DWidth | 43 | NO | yes |
| device attributes | cudaDevAttrMaxTexture3DDepth | 33 | 51 | hipDeviceAttributeMaxTexture3DDepth | 51 | NO | yes |
| device attributes | cudaDevAttrMaxTexture3DHeight | 32 | 50 | hipDeviceAttributeMaxTexture3DHeight | 50 | NO | yes |
| device attributes | cudaDevAttrMaxTexture3DWidth | 31 | 49 | hipDeviceAttributeMaxTexture3DWidth | 49 | NO | yes |
| device attributes | cudaDevAttrMaxTextureCubemapWidth | absent | 53 | hipDeviceAttributeMaxTextureCubemap | 53 | absent | yes |
| device attributes | cudaDevAttrMaxThreadsPerBlock | 0 | 56 | hipDeviceAttributeMaxThreadsPerBlock | 56 | NO | yes |
| device attributes | cudaDevAttrMaxThreadsPerMultiProcessor | 17 | 57 | hipDeviceAttributeMaxThreadsPerMultiProcessor | 57 | NO | yes |
| device attributes | cudaDevAttrMemoryClockRate | 12 | 60 | hipDeviceAttributeMemoryClockRate | 60 | NO | yes |
| device attributes | cudaDevAttrMemoryPoolSupportedHandleTypes | absent | 91 | hipDeviceAttributeMemoryPoolSupportedHandleTypes | 91 | absent | yes |
| device attributes | cudaDevAttrMemoryPoolsSupported | 0 | 88 | hipDeviceAttributeMemoryPoolsSupported | 88 | NO | yes |
| device attributes | cudaDevAttrMultiGpuBoardGroupID | absent | 62 | hipDeviceAttributeMultiGpuBoardGroupID | 62 | absent | yes |
| device attributes | cudaDevAttrMultiProcessorCount | 14 | 63 | hipDeviceAttributeMultiprocessorCount | 63 | NO | yes |
| device attributes | cudaDevAttrPageableMemoryAccess | 50 | 65 | hipDeviceAttributePageableMemoryAccess | 65 | NO | yes |
| device attributes | cudaDevAttrPageableMemoryAccessUsesHostPageTables | 51 | 66 | hipDeviceAttributePageableMemoryAccessUsesHostPageTables | 66 | NO | yes |
| device attributes | cudaDevAttrPciBusId | 21 | 67 | hipDeviceAttributePciBusId | 67 | NO | yes |
| device attributes | cudaDevAttrPciDeviceId | 22 | 68 | hipDeviceAttributePciDeviceId | 68 | NO | yes |
| device attributes | cudaDevAttrPciDomainId | absent | 69 | hipDeviceAttributePciDomainId | 69 | absent | yes |
| device attributes | cudaDevAttrReservedSharedMemoryPerBlock | absent | 73 | hipDeviceAttributeReservedSharedMemPerBlock | 73 | absent | yes |
| device attributes | cudaDevAttrSingleToDoublePrecisionPerfRatio | absent | 77 | hipDeviceAttributeSingleToDoublePrecisionPerfRatio | 77 | absent | yes |
| device attributes | cudaDevAttrStreamPrioritiesSupported | absent | 78 | hipDeviceAttributeStreamPrioritiesSupported | 78 | absent | yes |
| device attributes | cudaDevAttrSurfaceAlignment | absent | 79 | hipDeviceAttributeSurfaceAlignment | 79 | absent | yes |
| device attributes | cudaDevAttrTccDriver | absent | 80 | hipDeviceAttributeTccDriver | 80 | absent | yes |
| device attributes | cudaDevAttrTextureAlignment | 37 | 81 | hipDeviceAttributeTextureAlignment | 81 | NO | yes |
| device attributes | cudaDevAttrTexturePitchAlignment | 38 | 82 | hipDeviceAttributeTexturePitchAlignment | 82 | NO | yes |
| device attributes | cudaDevAttrTotalConstantMemory | 8 | 83 | hipDeviceAttributeTotalConstantMemory | 83 | NO | yes |
| device attributes | cudaDevAttrUnifiedAddressing | absent | 85 | hipDeviceAttributeUnifiedAddressing | 85 | absent | yes |
| device attributes | cudaDevAttrWarpSize | 9 | 87 | hipDeviceAttributeWarpSize | 87 | NO | yes |
| runtime | cudaFilterModeLinear | 1 | 1 | hipFilterModeLinear | 1 | yes | yes |
| runtime | cudaFilterModePoint | 0 | 0 | hipFilterModePoint | 0 | yes | yes |
| runtime | cudaGraphDebugDotFlagsConditionalNodeParams | 32768 | 32768 | hipGraphDebugDotFlagsConditionalNodeParams | - | n/a: no such name in the headers | n/a: no such name in the headers |
| runtime | cudaGraphDebugDotFlagsEventNodeParams | 64 | 64 | hipGraphDebugDotFlagsEventNodeParams | 64 | yes | yes |
| runtime | cudaGraphDebugDotFlagsExtSemasSignalNodeParams | 128 | 128 | hipGraphDebugDotFlagsExtSemasSignalNodeParams | 128 | yes | yes |
| runtime | cudaGraphDebugDotFlagsExtSemasWaitNodeParams | 256 | 256 | hipGraphDebugDotFlagsExtSemasWaitNodeParams | 256 | yes | yes |
| runtime | cudaGraphDebugDotFlagsHandles | 1024 | 1024 | hipGraphDebugDotFlagsHandles | 1024 | yes | yes |
| runtime | cudaGraphDebugDotFlagsHostNodeParams | 32 | 32 | hipGraphDebugDotFlagsHostNodeParams | 32 | yes | yes |
| runtime | cudaGraphDebugDotFlagsKernelNodeAttributes | 512 | 512 | hipGraphDebugDotFlagsKernelNodeAttributes | 512 | yes | yes |
| runtime | cudaGraphDebugDotFlagsKernelNodeParams | 4 | 4 | hipGraphDebugDotFlagsKernelNodeParams | 4 | yes | yes |
| runtime | cudaGraphDebugDotFlagsMemcpyNodeParams | 8 | 8 | hipGraphDebugDotFlagsMemcpyNodeParams | 8 | yes | yes |
| runtime | cudaGraphDebugDotFlagsMemsetNodeParams | 16 | 16 | hipGraphDebugDotFlagsMemsetNodeParams | 16 | yes | yes |
| runtime | cudaGraphDebugDotFlagsVerbose | 1 | 1 | hipGraphDebugDotFlagsVerbose | 1 | yes | yes |
| runtime | cudaInvalidDeviceId | -2 | -2 | hipInvalidDeviceId | -2 | yes | yes |
| runtime | cudaIpcMemLazyEnablePeerAccess | 1 | 1 | hipIpcMemLazyEnablePeerAccess | 1 | yes | yes |
| runtime | cudaLimitDevRuntimePendingLaunchCount | 4 | 4 | hipLimitDevRuntimePendingLaunchCount | - | n/a: no such name in the headers | n/a: no such name in the headers |
| runtime | cudaLimitDevRuntimeSyncDepth | 3 | 3 | hipLimitDevRuntimeSyncDepth | - | n/a: no such name in the headers | n/a: no such name in the headers |
| runtime | cudaLimitMallocHeapSize | 2 | 2 | hipLimitMallocHeapSize | 2 | yes | yes |
| runtime | cudaLimitMaxL2FetchGranularity | 5 | 5 | hipLimitMaxL2FetchGranularity | - | n/a: no such name in the headers | n/a: no such name in the headers |
| runtime | cudaLimitPrintfFifoSize | 1 | 1 | hipLimitPrintfFifoSize | 1 | yes | yes |
| runtime | cudaLimitStackSize | 0 | 0 | hipLimitStackSize | 0 | yes | yes |
| runtime | cudaMemAdviseSetAccessedBy | 5 | 5 | hipMemAdviseSetAccessedBy | 5 | yes | yes |
| runtime | cudaMemAdviseSetPreferredLocation | 3 | 3 | hipMemAdviseSetPreferredLocation | 3 | yes | yes |
| runtime | cudaMemAdviseSetReadMostly | 1 | 1 | hipMemAdviseSetReadMostly | 1 | yes | yes |
| runtime | cudaMemAdviseUnsetAccessedBy | 6 | 6 | hipMemAdviseUnsetAccessedBy | 6 | yes | yes |
| runtime | cudaMemAdviseUnsetPreferredLocation | 4 | 4 | hipMemAdviseUnsetPreferredLocation | 4 | yes | yes |
| runtime | cudaMemAdviseUnsetReadMostly | 2 | 2 | hipMemAdviseUnsetReadMostly | 2 | yes | yes |
| runtime | cudaMemAllocationTypePinned | 1 | 1 | hipMemAllocationTypePinned | 1 | yes | yes |
| runtime | cudaMemAttachGlobal | 1 | 1 | hipMemAttachGlobal | 1 | yes | yes |
| runtime | cudaMemAttachHost | 2 | 2 | hipMemAttachHost | 2 | yes | yes |
| runtime | cudaMemAttachSingle | 4 | 4 | hipMemAttachSingle | 4 | yes | yes |
| runtime | cudaMemHandleTypeNone | 0 | 0 | hipMemHandleTypeNone | 0 | yes | yes |
| runtime | cudaMemHandleTypePosixFileDescriptor | 1 | 1 | hipMemHandleTypePosixFileDescriptor | 1 | yes | yes |
| runtime | cudaMemLocationTypeDevice | 1 | 1 | hipMemLocationTypeDevice | 1 | yes | yes |
| runtime | cudaMemLocationTypeHost | 2 | 2 | hipMemLocationTypeHost | 2 | yes | yes |
| runtime | cudaMemLocationTypeHostNuma | 3 | 3 | hipMemLocationTypeHostNuma | 3 | yes | yes |
| runtime | cudaMemLocationTypeHostNumaCurrent | 4 | 4 | hipMemLocationTypeHostNumaCurrent | 4 | yes | yes |
| runtime | cudaMemLocationTypeInvalid | 0 | 0 | hipMemLocationTypeInvalid | 0 | yes | yes |
| runtime | cudaMemPoolAttrReleaseThreshold | 4 | 4 | hipMemPoolAttrReleaseThreshold | 4 | yes | yes |
| runtime | cudaMemPoolAttrReservedMemCurrent | 5 | 5 | hipMemPoolAttrReservedMemCurrent | 5 | yes | yes |
| runtime | cudaMemPoolAttrReservedMemHigh | 6 | 6 | hipMemPoolAttrReservedMemHigh | 6 | yes | yes |
| runtime | cudaMemPoolAttrUsedMemCurrent | 7 | 7 | hipMemPoolAttrUsedMemCurrent | 7 | yes | yes |
| runtime | cudaMemPoolAttrUsedMemHigh | 8 | 8 | hipMemPoolAttrUsedMemHigh | 8 | yes | yes |
| runtime | cudaMemPoolReuseAllowInternalDependencies | 3 | 3 | hipMemPoolReuseAllowInternalDependencies | 3 | yes | yes |
| runtime | cudaMemPoolReuseAllowOpportunistic | 2 | 2 | hipMemPoolReuseAllowOpportunistic | 2 | yes | yes |
| runtime | cudaMemPoolReuseFollowEventDependencies | 1 | 1 | hipMemPoolReuseFollowEventDependencies | 1 | yes | yes |
| runtime | cudaMemoryTypeDevice | 2 | 2 | hipMemoryTypeDevice | 2 | yes | yes |
| runtime | cudaMemoryTypeHost | 1 | 1 | hipMemoryTypeHost | 1 | yes | yes |
| runtime | cudaReadModeElementType | 0 | 0 | hipReadModeElementType | 0 | yes | yes |
| runtime | cudaReadModeNormalizedFloat | 1 | 1 | hipReadModeNormalizedFloat | 1 | yes | yes |
| runtime | cudaResourceTypeArray | 0 | 0 | hipResourceTypeArray | 0 | yes | yes |
| runtime | cudaResourceTypeLinear | 2 | 2 | hipResourceTypeLinear | 2 | yes | yes |
| runtime | cudaResourceTypeMipmappedArray | 1 | 1 | hipResourceTypeMipmappedArray | 1 | yes | yes |
| runtime | cudaResourceTypePitch2D | 3 | 3 | hipResourceTypePitch2D | 3 | yes | yes |
| runtime | eventBlockingSync | 1 | 1 | hipEventBlockingSync | 1 | yes | yes |
| runtime | eventDefault | 0 | 0 | hipEventDefault | 0 | yes | yes |
| runtime | eventDisableTiming | 2 | 2 | hipEventDisableTiming | 2 | yes | yes |
| runtime | eventInterprocess | 4 | 4 | hipEventInterprocess | 4 | yes | yes |
| runtime | hostAllocDefault | 0 | 0 | hipHostMallocDefault | 0 | yes | yes |
| runtime | hostAllocMapped | 2 | 2 | hipHostMallocMapped | 2 | yes | yes |
| runtime | hostAllocPortable | 1 | 1 | hipHostMallocPortable | 1 | yes | yes |
| runtime | hostAllocWriteCombined | 4 | 4 | hipHostMallocWriteCombined | 4 | yes | yes |
| runtime | memcpyDefault | 4 | 4 | hipMemcpyDefault | 4 | yes | yes |
| runtime | memcpyDeviceToDevice | 3 | 3 | hipMemcpyDeviceToDevice | 3 | yes | yes |
| runtime | memcpyDeviceToHost | 2 | 2 | hipMemcpyDeviceToHost | 2 | yes | yes |
| runtime | memcpyHostToDevice | 1 | 1 | hipMemcpyHostToDevice | 1 | yes | yes |
| runtime | memcpyHostToHost | 0 | 0 | hipMemcpyHostToHost | 0 | yes | yes |
| runtime | memoryTypeDevice | 2 | 2 | hipMemoryTypeDevice | 2 | yes | yes |
| runtime | memoryTypeHost | 1 | 1 | hipMemoryTypeHost | 1 | yes | yes |
| runtime | memoryTypeManaged | 3 | 3 | hipMemoryTypeManaged | 3 | yes | yes |
| runtime | memoryTypeUnregistered | 0 | 0 | hipMemoryTypeUnregistered | 0 | yes | yes |
| runtime | streamCaptureModeGlobal | 0 | 0 | hipStreamCaptureModeGlobal | 0 | yes | yes |
| runtime | streamCaptureModeRelaxed | 2 | 2 | hipStreamCaptureModeRelaxed | 2 | yes | yes |
| runtime | streamCaptureModeThreadLocal | 1 | 1 | hipStreamCaptureModeThreadLocal | 1 | yes | yes |
| runtime | streamCaptureStatusActive | 1 | 1 | hipStreamCaptureStatusActive | 1 | yes | yes |
| runtime | streamCaptureStatusInvalidated | 2 | 2 | hipStreamCaptureStatusInvalidated | 2 | yes | yes |
| runtime | streamCaptureStatusNone | 0 | 0 | hipStreamCaptureStatusNone | 0 | yes | yes |
| runtime | streamDefault | 0 | 0 | hipStreamDefault | 0 | yes | yes |
| runtime | streamLegacy | 1 | 1 | - | - | n/a: no such name in the headers | n/a: no such name in the headers |
| runtime | streamNonBlocking | 1 | 1 | hipStreamNonBlocking | 1 | yes | yes |
| runtime | streamPerThread | 2 | 2 | hipStreamPerThread | 2 | yes | yes |
| device attributes | cudaDevAttrComputeCapabilityMajor (stub) | 23 | 23 | hipDeviceAttributeComputeCapabilityMajor | 23 | yes | yes |
| device attributes | cudaDevAttrComputeCapabilityMinor (stub) | 61 | 61 | hipDeviceAttributeComputeCapabilityMinor | 61 | yes | yes |
| runtime errors | cudaErrorInvalidValue | 1 | 1 | hipErrorInvalidValue | 1 | yes | yes |
| runtime errors | cudaErrorMemoryAllocation | 2 | 2 | hipErrorMemoryAllocation | 2 | yes | yes |
| runtime errors | cudaErrorInvalidResourceHandle | 400 | 400 | hipErrorInvalidResourceHandle | 400 | yes | yes |
| runtime errors | cudaErrorContextIsDestroyed | 999 | 709 | hipErrorContextIsDestroyed | 709 | NO | yes |
| runtime errors | cudaErrorPeerAccessAlreadyEnabled | 704 | 704 | hipErrorPeerAccessAlreadyEnabled | 704 | yes | yes |
| runtime errors | CUDA_ERROR_INVALID_VALUE (driver) | 1 | 1 | hipErrorInvalidValue | 1 | yes | yes |
| hipBLAS status | HIP_STATUS[0] HIPBLAS_STATUS_SUCCESS | 0 | 0 | HIPBLAS_STATUS_SUCCESS | 0 | yes | yes |
| hipBLAS status | HIP_STATUS[1] HIPBLAS_STATUS_NOT_INITIALIZED | 1 | 1 | HIPBLAS_STATUS_NOT_INITIALIZED | 1 | yes | yes |
| hipBLAS status | HIP_STATUS[2] HIPBLAS_STATUS_ALLOC_FAILED | 2 | 2 | HIPBLAS_STATUS_ALLOC_FAILED | 2 | yes | yes |
| hipBLAS status | HIP_STATUS[3] HIPBLAS_STATUS_INVALID_VALUE | 3 | 3 | HIPBLAS_STATUS_INVALID_VALUE | 3 | yes | yes |
| hipBLAS status | HIP_STATUS[4] HIPBLAS_STATUS_MAPPING_ERROR | 4 | 4 | HIPBLAS_STATUS_MAPPING_ERROR | 4 | yes | yes |
| hipBLAS status | HIP_STATUS[5] HIPBLAS_STATUS_EXECUTION_FAILED | 5 | 5 | HIPBLAS_STATUS_EXECUTION_FAILED | 5 | yes | yes |
| hipBLAS status | HIP_STATUS[6] HIPBLAS_STATUS_INTERNAL_ERROR | 6 | 6 | HIPBLAS_STATUS_INTERNAL_ERROR | 6 | yes | yes |
| hipBLAS status | HIP_STATUS[7] HIPBLAS_STATUS_NOT_SUPPORTED | 7 | 7 | HIPBLAS_STATUS_NOT_SUPPORTED | 7 | yes | yes |
| hipBLAS status | HIP_STATUS[8] HIPBLAS_STATUS_ARCH_MISMATCH | 8 | 8 | HIPBLAS_STATUS_ARCH_MISMATCH | 8 | yes | yes |
| hipBLAS status | HIP_STATUS[9] HIPBLAS_STATUS_HANDLE_IS_NULLPTR | 9 | 9 | HIPBLAS_STATUS_HANDLE_IS_NULLPTR | 9 | yes | yes |
| hipBLAS status | HIP_STATUS[10] HIPBLAS_STATUS_INVALID_ENUM | absent | 10 | HIPBLAS_STATUS_INVALID_ENUM | 10 | absent | yes |
| hipBLAS status | HIP_STATUS[11] HIPBLAS_STATUS_UNKNOWN | absent | 11 | HIPBLAS_STATUS_UNKNOWN | 11 | absent | yes |
| rocBLAS status | ROC_STATUS[0] rocblas_status_success | 0 | 0 | rocblas_status_success | 0 | yes | yes |
| rocBLAS status | ROC_STATUS[1] rocblas_status_invalid_handle | 1 | 1 | rocblas_status_invalid_handle | 1 | yes | yes |
| rocBLAS status | ROC_STATUS[2] rocblas_status_not_implemented | 2 | 2 | rocblas_status_not_implemented | 2 | yes | yes |
| rocBLAS status | ROC_STATUS[3] rocblas_status_invalid_pointer | 3 | 3 | rocblas_status_invalid_pointer | 3 | yes | yes |
| rocBLAS status | ROC_STATUS[4] rocblas_status_invalid_size | 4 | 4 | rocblas_status_invalid_size | 4 | yes | yes |
| rocBLAS status | ROC_STATUS[5] rocblas_status_memory_error | 5 | 5 | rocblas_status_memory_error | 5 | yes | yes |
| rocBLAS status | ROC_STATUS[6] rocblas_status_internal_error | 6 | 6 | rocblas_status_internal_error | 6 | yes | yes |
| rocBLAS status | ROC_STATUS[7] rocblas_status_perf_degraded | 7 | 7 | rocblas_status_perf_degraded | 7 | yes | yes |
| rocBLAS status | ROC_STATUS[8] rocblas_status_size_query_mismatch | 8 | 8 | rocblas_status_size_query_mismatch | 8 | yes | yes |
| rocBLAS status | ROC_STATUS[9] rocblas_status_size_increased | 9 | 9 | rocblas_status_size_increased | 9 | yes | yes |
| rocBLAS status | ROC_STATUS[10] rocblas_status_size_unchanged | 10 | 10 | rocblas_status_size_unchanged | 10 | yes | yes |
| rocBLAS status | ROC_STATUS[11] rocblas_status_invalid_value | 11 | 11 | rocblas_status_invalid_value | 11 | yes | yes |
| rocBLAS status | ROC_STATUS[12] rocblas_status_continue | 12 | 12 | rocblas_status_continue | 12 | yes | yes |
| rocBLAS status | ROC_STATUS[13] rocblas_status_check_numerics_fail | absent | 13 | rocblas_status_check_numerics_fail | 13 | absent | yes |
| rocBLAS status | ROC_STATUS[14] rocblas_status_excluded_from_build | absent | 14 | rocblas_status_excluded_from_build | 14 | absent | yes |
| rocBLAS status | ROC_STATUS[15] rocblas_status_arch_mismatch | absent | 15 | rocblas_status_arch_mismatch | 15 | absent | yes |
| hipSPARSE status | HIP_STATUS[0] HIPSPARSE_STATUS_SUCCESS | 0 | 0 | HIPSPARSE_STATUS_SUCCESS | 0 | yes | yes |
| hipSPARSE status | HIP_STATUS[1] HIPSPARSE_STATUS_NOT_INITIALIZED | 1 | 1 | HIPSPARSE_STATUS_NOT_INITIALIZED | 1 | yes | yes |
| hipSPARSE status | HIP_STATUS[2] HIPSPARSE_STATUS_ALLOC_FAILED | 2 | 2 | HIPSPARSE_STATUS_ALLOC_FAILED | 2 | yes | yes |
| hipSPARSE status | HIP_STATUS[3] HIPSPARSE_STATUS_INVALID_VALUE | 3 | 3 | HIPSPARSE_STATUS_INVALID_VALUE | 3 | yes | yes |
| hipSPARSE status | HIP_STATUS[4] HIPSPARSE_STATUS_ARCH_MISMATCH | 4 | 4 | HIPSPARSE_STATUS_ARCH_MISMATCH | 4 | yes | yes |
| hipSPARSE status | HIP_STATUS[5] HIPSPARSE_STATUS_MAPPING_ERROR | 5 | 5 | HIPSPARSE_STATUS_MAPPING_ERROR | 5 | yes | yes |
| hipSPARSE status | HIP_STATUS[6] HIPSPARSE_STATUS_EXECUTION_FAILED | 6 | 6 | HIPSPARSE_STATUS_EXECUTION_FAILED | 6 | yes | yes |
| hipSPARSE status | HIP_STATUS[7] HIPSPARSE_STATUS_INTERNAL_ERROR | 7 | 7 | HIPSPARSE_STATUS_INTERNAL_ERROR | 7 | yes | yes |
| hipSPARSE status | HIP_STATUS[8] HIPSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED | 8 | 8 | HIPSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED | 8 | yes | yes |
| hipSPARSE status | HIP_STATUS[9] HIPSPARSE_STATUS_ZERO_PIVOT | 9 | 9 | HIPSPARSE_STATUS_ZERO_PIVOT | 9 | yes | yes |
| hipSPARSE status | HIP_STATUS[10] HIPSPARSE_STATUS_NOT_SUPPORTED | 10 | 10 | HIPSPARSE_STATUS_NOT_SUPPORTED | 10 | yes | yes |
| hipSPARSE status | HIP_STATUS[11] HIPSPARSE_STATUS_INSUFFICIENT_RESOURCES | 11 | 11 | HIPSPARSE_STATUS_INSUFFICIENT_RESOURCES | 11 | yes | yes |
| hipRAND status | STATUS[0] CURAND_STATUS_SUCCESS | 0 | 0 | HIPRAND_STATUS_SUCCESS | 0 | yes | yes |
| hipRAND status | STATUS[100] CURAND_STATUS_VERSION_MISMATCH | 100 | 100 | HIPRAND_STATUS_VERSION_MISMATCH | 100 | yes | yes |
| hipRAND status | STATUS[101] CURAND_STATUS_NOT_INITIALIZED | 101 | 101 | HIPRAND_STATUS_NOT_INITIALIZED | 101 | yes | yes |
| hipRAND status | STATUS[102] CURAND_STATUS_ALLOCATION_FAILED | 102 | 102 | HIPRAND_STATUS_ALLOCATION_FAILED | 102 | yes | yes |
| hipRAND status | STATUS[103] CURAND_STATUS_TYPE_ERROR | 103 | 103 | HIPRAND_STATUS_TYPE_ERROR | 103 | yes | yes |
| hipRAND status | STATUS[104] CURAND_STATUS_OUT_OF_RANGE | 104 | 104 | HIPRAND_STATUS_OUT_OF_RANGE | 104 | yes | yes |
| hipRAND status | STATUS[105] CURAND_STATUS_LENGTH_NOT_MULTIPLE | 105 | 105 | HIPRAND_STATUS_LENGTH_NOT_MULTIPLE | 105 | yes | yes |
| hipRAND status | STATUS[106] CURAND_STATUS_DOUBLE_PRECISION_REQUIRED | 106 | 106 | HIPRAND_STATUS_DOUBLE_PRECISION_REQUIRED | 106 | yes | yes |
| hipRAND status | STATUS[201] CURAND_STATUS_LAUNCH_FAILURE | 201 | 201 | HIPRAND_STATUS_LAUNCH_FAILURE | 201 | yes | yes |
| hipRAND status | STATUS[202] CURAND_STATUS_PREEXISTING_FAILURE | 202 | 202 | HIPRAND_STATUS_PREEXISTING_FAILURE | 202 | yes | yes |
| hipRAND status | STATUS[203] CURAND_STATUS_INITIALIZATION_FAILED | 203 | 203 | HIPRAND_STATUS_INITIALIZATION_FAILED | 203 | yes | yes |
| hipRAND status | STATUS[204] CURAND_STATUS_ARCH_MISMATCH | 204 | 204 | HIPRAND_STATUS_ARCH_MISMATCH | 204 | yes | yes |
| hipRAND status | STATUS[999] CURAND_STATUS_INTERNAL_ERROR | 999 | 999 | HIPRAND_STATUS_INTERNAL_ERROR | 999 | yes | yes |
| hipRAND status | STATUS[1000] HIPRAND_STATUS_NOT_IMPLEMENTED | absent | 1000 | HIPRAND_STATUS_NOT_IMPLEMENTED | 1000 | absent | yes |
| hipFFT result | RESULT[0] CUFFT_SUCCESS | 0 | 0 | HIPFFT_SUCCESS | 0 | yes | yes |
| hipFFT result | RESULT[1] CUFFT_INVALID_PLAN | 1 | 1 | HIPFFT_INVALID_PLAN | 1 | yes | yes |
| hipFFT result | RESULT[2] CUFFT_ALLOC_FAILED | 2 | 2 | HIPFFT_ALLOC_FAILED | 2 | yes | yes |
| hipFFT result | RESULT[3] CUFFT_INVALID_TYPE | 3 | 3 | HIPFFT_INVALID_TYPE | 3 | yes | yes |
| hipFFT result | RESULT[4] CUFFT_INVALID_VALUE | 4 | 4 | HIPFFT_INVALID_VALUE | 4 | yes | yes |
| hipFFT result | RESULT[5] CUFFT_INTERNAL_ERROR | 5 | 5 | HIPFFT_INTERNAL_ERROR | 5 | yes | yes |
| hipFFT result | RESULT[6] CUFFT_EXEC_FAILED | 6 | 6 | HIPFFT_EXEC_FAILED | 6 | yes | yes |
| hipFFT result | RESULT[7] CUFFT_SETUP_FAILED | 7 | 7 | HIPFFT_SETUP_FAILED | 7 | yes | yes |
| hipFFT result | RESULT[8] CUFFT_INVALID_SIZE | 8 | 8 | HIPFFT_INVALID_SIZE | 8 | yes | yes |
| hipFFT result | RESULT[9] CUFFT_UNALIGNED_DATA | 9 | 9 | HIPFFT_UNALIGNED_DATA | 9 | yes | yes |
| hipFFT result | RESULT[10] CUFFT_INCOMPLETE_PARAMETER_LIST | 10 | 10 | HIPFFT_INCOMPLETE_PARAMETER_LIST | 10 | yes | yes |
| hipFFT result | RESULT[11] CUFFT_INVALID_DEVICE | 11 | 11 | HIPFFT_INVALID_DEVICE | 11 | yes | yes |
| hipFFT result | RESULT[12] CUFFT_PARSE_ERROR | 12 | 12 | HIPFFT_PARSE_ERROR | 12 | yes | yes |
| hipFFT result | RESULT[13] CUFFT_NO_WORKSPACE | 13 | 13 | HIPFFT_NO_WORKSPACE | 13 | yes | yes |
| hipFFT result | RESULT[14] CUFFT_NOT_IMPLEMENTED | 14 | 14 | HIPFFT_NOT_IMPLEMENTED | 14 | yes | yes |
| hipFFT result | RESULT[15] CUFFT_LICENSE_ERROR | 15 | 15 | HIPFFT_LICENSE_ERROR | - | n/a: no such name in the headers | n/a: no such name in the headers |
| hipFFT result | RESULT[16] CUFFT_NOT_SUPPORTED | 16 | 16 | HIPFFT_NOT_SUPPORTED | 16 | yes | yes |
| RCCL status | ERROR2[0] NCCL_ERROR_SUCCESS | 0 | 0 | ncclSuccess | 0 | yes | yes |
| RCCL status | ERROR2[1] NCCL_ERROR_UNHANDLED_CUDA_ERROR | 1 | 1 | ncclUnhandledCudaError | 1 | yes | yes |
| RCCL status | ERROR2[2] NCCL_ERROR_SYSTEM_ERROR | 2 | 2 | ncclSystemError | 2 | yes | yes |
| RCCL status | ERROR2[3] NCCL_ERROR_INTERNAL_ERROR | 3 | 3 | ncclInternalError | 3 | yes | yes |
| RCCL status | ERROR2[4] NCCL_ERROR_INVALID_ARGUMENT | 4 | 4 | ncclInvalidArgument | 4 | yes | yes |
| RCCL status | ERROR2[5] NCCL_ERROR_INVALID_USAGE | 5 | 5 | ncclInvalidUsage | 5 | yes | yes |
| RCCL status | ERROR2[6] NCCL_ERROR_REMOTE_ERROR | 6 | 6 | ncclRemoteError | 6 | yes | yes |
| RCCL status | ERROR2[7] NCCL_ERROR_IN_PROGRESS | absent | 7 | ncclInProgress | 7 | absent | yes |
| RCCL status | ERROR2[8] NCCL_ERROR_TIMEOUT | absent | 8 | ncclTimeout | 8 | absent | yes |
| driver | CU_AD_FORMAT_FLOAT | 32 | 32 | HIP_AD_FORMAT_FLOAT | 32 | yes | yes |
| driver | CU_AD_FORMAT_HALF | 16 | 16 | HIP_AD_FORMAT_HALF | 16 | yes | yes |
| driver | CU_AD_FORMAT_SIGNED_INT16 | 9 | 9 | HIP_AD_FORMAT_SIGNED_INT16 | 9 | yes | yes |
| driver | CU_AD_FORMAT_SIGNED_INT32 | 10 | 10 | HIP_AD_FORMAT_SIGNED_INT32 | 10 | yes | yes |
| driver | CU_AD_FORMAT_SIGNED_INT8 | 8 | 8 | HIP_AD_FORMAT_SIGNED_INT8 | 8 | yes | yes |
| driver | CU_AD_FORMAT_UNSIGNED_INT16 | 2 | 2 | HIP_AD_FORMAT_UNSIGNED_INT16 | 2 | yes | yes |
| driver | CU_AD_FORMAT_UNSIGNED_INT32 | 3 | 3 | HIP_AD_FORMAT_UNSIGNED_INT32 | 3 | yes | yes |
| driver | CU_AD_FORMAT_UNSIGNED_INT8 | 1 | 1 | HIP_AD_FORMAT_UNSIGNED_INT8 | 1 | yes | yes |
| driver | CU_FUNC_ATTRIBUTE_BINARY_VERSION | 6 | 6 | HIP_FUNC_ATTRIBUTE_BINARY_VERSION | 6 | yes | yes |
| driver | CU_FUNC_ATTRIBUTE_CACHE_MODE_CA | 7 | 7 | HIP_FUNC_ATTRIBUTE_CACHE_MODE_CA | 7 | yes | yes |
| driver | CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES | 2 | 2 | HIP_FUNC_ATTRIBUTE_CONST_SIZE_BYTES | 2 | yes | yes |
| driver | CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES | 3 | 3 | HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES | 3 | yes | yes |
| driver | CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES | 8 | 8 | HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES | 8 | yes | yes |
| driver | CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK | 0 | 0 | HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK | 0 | yes | yes |
| driver | CU_FUNC_ATTRIBUTE_NUM_REGS | 4 | 4 | HIP_FUNC_ATTRIBUTE_NUM_REGS | 4 | yes | yes |
| driver | CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT | 9 | 9 | HIP_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT | 9 | yes | yes |
| driver | CU_FUNC_ATTRIBUTE_PTX_VERSION | 5 | 5 | HIP_FUNC_ATTRIBUTE_PTX_VERSION | 5 | yes | yes |
| driver | CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES | 1 | 1 | HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES | 1 | yes | yes |
| driver | CU_JIT_CACHE_MODE | 14 | 14 | HIPRTC_JIT_CACHE_MODE | 14 | yes | yes |
| driver | CU_JIT_ERROR_LOG_BUFFER | 5 | 5 | HIPRTC_JIT_ERROR_LOG_BUFFER | 5 | yes | yes |
| driver | CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES | 6 | 6 | HIPRTC_JIT_ERROR_LOG_BUFFER_SIZE_BYTES | 6 | yes | yes |
| driver | CU_JIT_FALLBACK_STRATEGY | 10 | 10 | HIPRTC_JIT_FALLBACK_STRATEGY | 10 | yes | yes |
| driver | CU_JIT_FAST_COMPILE | 16 | 16 | HIPRTC_JIT_FAST_COMPILE | 16 | yes | yes |
| driver | CU_JIT_FMA | 24 | 24 | HIPRTC_JIT_FMA | 24 | yes | yes |
| driver | CU_JIT_FTZ | 21 | 21 | HIPRTC_JIT_FTZ | 21 | yes | yes |
| driver | CU_JIT_GENERATE_DEBUG_INFO | 11 | 11 | HIPRTC_JIT_GENERATE_DEBUG_INFO | 11 | yes | yes |
| driver | CU_JIT_GENERATE_LINE_INFO | 13 | 13 | HIPRTC_JIT_GENERATE_LINE_INFO | 13 | yes | yes |
| driver | CU_JIT_GLOBAL_SYMBOL_ADDRESSES | 18 | 18 | HIPRTC_JIT_GLOBAL_SYMBOL_ADDRESS | 18 | yes | yes |
| driver | CU_JIT_GLOBAL_SYMBOL_COUNT | 19 | 19 | HIPRTC_JIT_GLOBAL_SYMBOL_COUNT | 19 | yes | yes |
| driver | CU_JIT_GLOBAL_SYMBOL_NAMES | 17 | 17 | HIPRTC_JIT_GLOBAL_SYMBOL_NAMES | 17 | yes | yes |
| driver | CU_JIT_INFO_LOG_BUFFER | 3 | 3 | HIPRTC_JIT_INFO_LOG_BUFFER | 3 | yes | yes |
| driver | CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES | 4 | 4 | HIPRTC_JIT_INFO_LOG_BUFFER_SIZE_BYTES | 4 | yes | yes |
| driver | CU_JIT_INPUT_CUBIN | 0 | 0 | HIPRTC_JIT_INPUT_CUBIN | 0 | yes | yes |
| driver | CU_JIT_INPUT_FATBINARY | 2 | 2 | HIPRTC_JIT_INPUT_FATBINARY | 2 | yes | yes |
| driver | CU_JIT_INPUT_LIBRARY | 4 | 4 | HIPRTC_JIT_INPUT_LIBRARY | 4 | yes | yes |
| driver | CU_JIT_INPUT_NVVM | 5 | 5 | HIPRTC_JIT_INPUT_NVVM | 5 | yes | yes |
| driver | CU_JIT_INPUT_OBJECT | 3 | 3 | HIPRTC_JIT_INPUT_OBJECT | 3 | yes | yes |
| driver | CU_JIT_INPUT_PTX | 1 | 1 | HIPRTC_JIT_INPUT_PTX | 1 | yes | yes |
| driver | CU_JIT_LOG_VERBOSE | 12 | 12 | HIPRTC_JIT_LOG_VERBOSE | 12 | yes | yes |
| driver | CU_JIT_LTO | 20 | 20 | HIPRTC_JIT_LTO | 20 | yes | yes |
| driver | CU_JIT_MAX_REGISTERS | 0 | 0 | HIPRTC_JIT_MAX_REGISTERS | 0 | yes | yes |
| driver | CU_JIT_NEW_SM3X_OPT | 15 | 15 | HIPRTC_JIT_NEW_SM3X_OPT | 15 | yes | yes |
| driver | CU_JIT_NUM_OPTIONS | 25 | 25 | - | - | n/a: a count of the options; cuLink is a not-supported stub on HIP | n/a: a count of the options; cuLink is a not-supported stub on HIP |
| driver | CU_JIT_OPTIMIZATION_LEVEL | 7 | 7 | HIPRTC_JIT_OPTIMIZATION_LEVEL | 7 | yes | yes |
| driver | CU_JIT_PREC_DIV | 22 | 22 | HIPRTC_JIT_PREC_DIV | 22 | yes | yes |
| driver | CU_JIT_PREC_SQRT | 23 | 23 | HIPRTC_JIT_PREC_SQRT | 23 | yes | yes |
| driver | CU_JIT_TARGET | 9 | 9 | HIPRTC_JIT_TARGET | 9 | yes | yes |
| driver | CU_JIT_TARGET_FROM_CUCONTEXT | 8 | 8 | HIPRTC_JIT_TARGET_FROM_HIPCONTEXT | 8 | yes | yes |
| driver | CU_JIT_THREADS_PER_BLOCK | 1 | 1 | HIPRTC_JIT_THREADS_PER_BLOCK | 1 | yes | yes |
| driver | CU_JIT_WALL_TIME | 2 | 2 | HIPRTC_JIT_WALL_TIME | 2 | yes | yes |
| driver | CU_TRSA_OVERRIDE_FORMAT | 1 | 1 | HIP_TRSA_OVERRIDE_FORMAT | 1 | yes | yes |
| driver | CU_TRSF_NORMALIZED_COORDINATES | 2 | 2 | HIP_TRSF_NORMALIZED_COORDINATES | 2 | yes | yes |
| driver | CU_TRSF_READ_AS_INTEGER | 1 | 1 | HIP_TRSF_READ_AS_INTEGER | 1 | yes | yes |
| driver | CU_TRSF_SRGB | 16 | 16 | HIP_TRSF_SRGB | 16 | yes | yes |
| driver | CU_TR_ADDRESS_MODE_BORDER | 3 | 3 | HIP_TR_ADDRESS_MODE_BORDER | 3 | yes | yes |
| driver | CU_TR_ADDRESS_MODE_CLAMP | 1 | 1 | HIP_TR_ADDRESS_MODE_CLAMP | 1 | yes | yes |
| driver | CU_TR_ADDRESS_MODE_MIRROR | 2 | 2 | HIP_TR_ADDRESS_MODE_MIRROR | 2 | yes | yes |
| driver | CU_TR_ADDRESS_MODE_WRAP | 0 | 0 | HIP_TR_ADDRESS_MODE_WRAP | 0 | yes | yes |
| driver | CU_TR_FILTER_MODE_LINEAR | 1 | 1 | HIP_TR_FILTER_MODE_LINEAR | 1 | yes | yes |
| driver | CU_TR_FILTER_MODE_POINT | 0 | 0 | HIP_TR_FILTER_MODE_POINT | 0 | yes | yes |
| hipBLAS | CUBLAS_COMPUTE_16F | 64 | 64 | - | - | n/a: not passed to hipBLAS (stub ignores it or selects the default) | n/a: not passed to hipBLAS (stub ignores it or selects the default) |
| hipBLAS | CUBLAS_COMPUTE_16F_PEDANTIC | 65 | 65 | - | - | n/a: not passed to hipBLAS (stub ignores it or selects the default) | n/a: not passed to hipBLAS (stub ignores it or selects the default) |
| hipBLAS | CUBLAS_COMPUTE_32F | 68 | 68 | - | - | n/a: not passed to hipBLAS (stub ignores it or selects the default) | n/a: not passed to hipBLAS (stub ignores it or selects the default) |
| hipBLAS | CUBLAS_COMPUTE_32F_FAST_16BF | 75 | 75 | - | - | n/a: not passed to hipBLAS (stub ignores it or selects the default) | n/a: not passed to hipBLAS (stub ignores it or selects the default) |
| hipBLAS | CUBLAS_COMPUTE_32F_FAST_16F | 74 | 74 | - | - | n/a: not passed to hipBLAS (stub ignores it or selects the default) | n/a: not passed to hipBLAS (stub ignores it or selects the default) |
| hipBLAS | CUBLAS_COMPUTE_32F_FAST_TF32 | 77 | 77 | - | - | n/a: not passed to hipBLAS (stub ignores it or selects the default) | n/a: not passed to hipBLAS (stub ignores it or selects the default) |
| hipBLAS | CUBLAS_COMPUTE_32F_PEDANTIC | 69 | 69 | - | - | n/a: not passed to hipBLAS (stub ignores it or selects the default) | n/a: not passed to hipBLAS (stub ignores it or selects the default) |
| hipBLAS | CUBLAS_COMPUTE_32I | 72 | 72 | - | - | n/a: not passed to hipBLAS (stub ignores it or selects the default) | n/a: not passed to hipBLAS (stub ignores it or selects the default) |
| hipBLAS | CUBLAS_COMPUTE_32I_PEDANTIC | 73 | 73 | - | - | n/a: not passed to hipBLAS (stub ignores it or selects the default) | n/a: not passed to hipBLAS (stub ignores it or selects the default) |
| hipBLAS | CUBLAS_COMPUTE_64F | 70 | 70 | - | - | n/a: not passed to hipBLAS (stub ignores it or selects the default) | n/a: not passed to hipBLAS (stub ignores it or selects the default) |
| hipBLAS | CUBLAS_COMPUTE_64F_PEDANTIC | 71 | 71 | - | - | n/a: not passed to hipBLAS (stub ignores it or selects the default) | n/a: not passed to hipBLAS (stub ignores it or selects the default) |
| hipBLAS | CUBLAS_DEFAULT_MATH | 0 | 0 | - | - | n/a: not passed to hipBLAS (stub ignores it or selects the default) | n/a: not passed to hipBLAS (stub ignores it or selects the default) |
| hipBLAS | CUBLAS_DIAG_NON_UNIT | 131 | 131 | HIPBLAS_DIAG_NON_UNIT | 131 | yes | yes |
| hipBLAS | CUBLAS_DIAG_UNIT | 132 | 132 | HIPBLAS_DIAG_UNIT | 132 | yes | yes |
| hipBLAS | CUBLAS_FILL_MODE_LOWER | 122 | 122 | HIPBLAS_FILL_MODE_LOWER | 122 | yes | yes |
| rocSOLVER | CUBLAS_FILL_MODE_LOWER | 122 | 122 | rocblas_fill_lower | 122 | yes | yes |
| hipBLAS | CUBLAS_FILL_MODE_UPPER | 121 | 121 | HIPBLAS_FILL_MODE_UPPER | 121 | yes | yes |
| rocSOLVER | CUBLAS_FILL_MODE_UPPER | 121 | 121 | rocblas_fill_upper | 121 | yes | yes |
| hipBLAS | CUBLAS_GEMM_DEFAULT | -1 | -1 | - | - | n/a: not passed to hipBLAS (stub ignores it or selects the default) | n/a: not passed to hipBLAS (stub ignores it or selects the default) |
| hipBLAS | CUBLAS_GEMM_DEFAULT_TENSOR_OP | 99 | 99 | - | - | n/a: not passed to hipBLAS (stub ignores it or selects the default) | n/a: not passed to hipBLAS (stub ignores it or selects the default) |
| hipBLAS | CUBLAS_GEMM_DFALT | -1 | -1 | - | - | n/a: not passed to hipBLAS (stub ignores it or selects the default) | n/a: not passed to hipBLAS (stub ignores it or selects the default) |
| hipBLAS | CUBLAS_GEMM_DFALT_TENSOR_OP | 99 | 99 | - | - | n/a: not passed to hipBLAS (stub ignores it or selects the default) | n/a: not passed to hipBLAS (stub ignores it or selects the default) |
| hipBLAS | CUBLAS_OP_C | 113 | 113 | HIPBLAS_OP_C | 113 | yes | yes |
| rocSOLVER | CUBLAS_OP_C | 113 | 113 | rocblas_operation_conjugate_transpose | 113 | yes | yes |
| hipBLAS | CUBLAS_OP_N | 111 | 111 | HIPBLAS_OP_N | 111 | yes | yes |
| rocSOLVER | CUBLAS_OP_N | 111 | 111 | rocblas_operation_none | 111 | yes | yes |
| hipBLAS | CUBLAS_OP_T | 112 | 112 | HIPBLAS_OP_T | 112 | yes | yes |
| rocSOLVER | CUBLAS_OP_T | 112 | 112 | rocblas_operation_transpose | 112 | yes | yes |
| hipBLAS | CUBLAS_POINTER_MODE_DEVICE | 1 | 1 | HIPBLAS_POINTER_MODE_DEVICE | 1 | yes | yes |
| hipBLAS | CUBLAS_POINTER_MODE_HOST | 0 | 0 | HIPBLAS_POINTER_MODE_HOST | 0 | yes | yes |
| hipBLAS | CUBLAS_SIDE_LEFT | 141 | 141 | HIPBLAS_SIDE_LEFT | 141 | yes | yes |
| rocSOLVER | CUBLAS_SIDE_LEFT | 141 | 141 | rocblas_side_left | 141 | yes | yes |
| hipBLAS | CUBLAS_SIDE_RIGHT | 142 | 142 | HIPBLAS_SIDE_RIGHT | 142 | yes | yes |
| rocSOLVER | CUBLAS_SIDE_RIGHT | 142 | 142 | rocblas_side_right | 142 | yes | yes |
| hipBLAS | CUBLAS_TENSOR_OP_MATH | 1 | 1 | - | - | n/a: not passed to hipBLAS (stub ignores it or selects the default) | n/a: not passed to hipBLAS (stub ignores it or selects the default) |
| hipBLAS | gemmEx algorithm literal | 160 | 160 | HIPBLAS_GEMM_DEFAULT | 160 | yes | yes |
| hipBLAS | CUDA_C_16F (matrix type) | 6 | 6 | HIP_C_16F | 6 | yes | yes |
| hipBLAS | CUDA_C_32F (matrix type) | 4 | 4 | HIP_C_32F | 4 | yes | yes |
| hipBLAS | CUDA_C_32I (matrix type) | throws | 11 | HIP_C_32I | 11 | NO | yes |
| hipBLAS | CUDA_C_64F (matrix type) | 5 | 5 | HIP_C_64F | 5 | yes | yes |
| hipBLAS | CUDA_C_8I (matrix type) | 7 | 7 | HIP_C_8I | 7 | yes | yes |
| hipBLAS | CUDA_C_8U (matrix type) | 9 | 9 | HIP_C_8U | 9 | yes | yes |
| hipBLAS | CUDA_R_16BF (matrix type) | throws | 14 | HIP_R_16BF | 14 | NO | yes |
| hipBLAS | CUDA_R_16F (matrix type) | 2 | 2 | HIP_R_16F | 2 | yes | yes |
| hipBLAS | CUDA_R_32F (matrix type) | 0 | 0 | HIP_R_32F | 0 | yes | yes |
| hipBLAS | CUDA_R_32I (matrix type) | throws | 10 | HIP_R_32I | 10 | NO | yes |
| hipBLAS | CUDA_R_64F (matrix type) | 1 | 1 | HIP_R_64F | 1 | yes | yes |
| hipBLAS | CUDA_R_8I (matrix type) | 3 | 3 | HIP_R_8I | 3 | yes | yes |
| hipBLAS | CUDA_R_8U (matrix type) | 8 | 8 | HIP_R_8U | 8 | yes | yes |
| hipBLAS | compute type from cudaDataType 2 | 2 | 2 | HIPBLAS_COMPUTE_32F | 2 | yes | yes |
| hipBLAS | compute type from cudaDataType 14 | 2 | 2 | HIPBLAS_COMPUTE_32F | 2 | yes | yes |
| hipBLAS | compute type from cudaDataType 0 | 2 | 2 | HIPBLAS_COMPUTE_32F | 2 | yes | yes |
| hipBLAS | compute type from cudaDataType 4 | 2 | 2 | HIPBLAS_COMPUTE_32F | 2 | yes | yes |
| hipBLAS | compute type from cudaDataType 1 | 7 | 7 | HIPBLAS_COMPUTE_64F | 7 | yes | yes |
| hipBLAS | compute type from cudaDataType 5 | 7 | 7 | HIPBLAS_COMPUTE_64F | 7 | yes | yes |
| hipBLAS | compute type from cudaDataType 10 | 9 | 9 | HIPBLAS_COMPUTE_32I | 9 | yes | yes |
| hipBLAS | compute type from cudaDataType 11 | 9 | 9 | HIPBLAS_COMPUTE_32I | 9 | yes | yes |
| hipSPARSE | CUDA_C_16F (value type) | 6 | 6 | HIP_C_16F | 6 | yes | yes |
| hipSPARSE | CUDA_C_32F (value type) | 4 | 4 | HIP_C_32F | 4 | yes | yes |
| hipSPARSE | CUDA_C_64F (value type) | 5 | 5 | HIP_C_64F | 5 | yes | yes |
| hipSPARSE | CUDA_R_16F (value type) | 2 | 2 | HIP_R_16F | 2 | yes | yes |
| hipSPARSE | CUDA_R_32F (value type) | 0 | 0 | HIP_R_32F | 0 | yes | yes |
| hipSPARSE | CUDA_R_64F (value type) | 1 | 1 | HIP_R_64F | 1 | yes | yes |
| rocSOLVER | svect 'A' | 191 | 191 | rocblas_svect_all | 191 | yes | yes |
| rocSOLVER | svect 'S' | 192 | 192 | rocblas_svect_singular | 192 | yes | yes |
| rocSOLVER | svect 'O' | 193 | 193 | rocblas_svect_overwrite | 193 | yes | yes |
| rocSOLVER | svect 'N' | 194 | 194 | rocblas_svect_none | 194 | yes | yes |
| rocSOLVER | CUSOLVER_EIG_MODE_NOVECTOR | 213 | 213 | rocblas_evect_none | 213 | yes | yes |
| rocSOLVER | CUSOLVER_EIG_MODE_VECTOR | 211 | 211 | rocblas_evect_original | 211 | yes | yes |
| rocSOLVER | CUSOLVER_EIG_TYPE_1 | 1 | 1 | - | - | n/a: sygvd is a not-supported stub | n/a: sygvd is a not-supported stub |
| rocSOLVER | CUSOLVER_EIG_TYPE_2 | 2 | 2 | - | - | n/a: sygvd is a not-supported stub | n/a: sygvd is a not-supported stub |
| rocSOLVER | CUSOLVER_EIG_TYPE_3 | 3 | 3 | - | - | n/a: sygvd is a not-supported stub | n/a: sygvd is a not-supported stub |
| hipSPARSE | CUSPARSE_ACTION_NUMERIC | 1 | 1 | HIPSPARSE_ACTION_NUMERIC | 1 | yes | yes |
| hipSPARSE | CUSPARSE_ACTION_SYMBOLIC | 0 | 0 | HIPSPARSE_ACTION_SYMBOLIC | 0 | yes | yes |
| hipSPARSE | CUSPARSE_COOMM_ALG1 | 1 | 1 | HIPSPARSE_COOMM_ALG1 | 1 | yes | yes |
| hipSPARSE | CUSPARSE_COOMM_ALG2 | 2 | 2 | HIPSPARSE_COOMM_ALG2 | 2 | yes | yes |
| hipSPARSE | CUSPARSE_COOMM_ALG3 | 3 | 3 | HIPSPARSE_COOMM_ALG3 | 3 | yes | yes |
| hipSPARSE | CUSPARSE_COOMV_ALG | 1 | 1 | HIPSPARSE_COOMV_ALG | 1 | yes | yes |
| hipSPARSE | CUSPARSE_CSR2CSC_ALG1 | 1 | 1 | HIPSPARSE_CSR2CSC_ALG1 | 1 | yes | yes |
| hipSPARSE | CUSPARSE_CSR2CSC_ALG2 | 2 | 2 | HIPSPARSE_CSR2CSC_ALG2 | 2 | yes | yes |
| hipSPARSE | CUSPARSE_CSRMM_ALG1 | 4 | 4 | HIPSPARSE_CSRMM_ALG1 | 4 | yes | yes |
| hipSPARSE | CUSPARSE_CSRMV_ALG1 | 2 | 2 | HIPSPARSE_CSRMV_ALG1 | 2 | yes | yes |
| hipSPARSE | CUSPARSE_CSRMV_ALG2 | 3 | 3 | HIPSPARSE_CSRMV_ALG2 | 3 | yes | yes |
| hipSPARSE | CUSPARSE_DENSETOSPARSE_ALG_DEFAULT | 0 | 0 | HIPSPARSE_DENSETOSPARSE_ALG_DEFAULT | 0 | yes | yes |
| hipSPARSE | CUSPARSE_DIAG_TYPE_NON_UNIT | 0 | 0 | HIPSPARSE_DIAG_TYPE_NON_UNIT | 0 | yes | yes |
| hipSPARSE | CUSPARSE_DIAG_TYPE_UNIT | 1 | 1 | HIPSPARSE_DIAG_TYPE_UNIT | 1 | yes | yes |
| hipSPARSE | CUSPARSE_DIRECTION_COLUMN | 1 | 1 | HIPSPARSE_DIRECTION_COLUMN | 1 | yes | yes |
| hipSPARSE | CUSPARSE_DIRECTION_ROW | 0 | 0 | HIPSPARSE_DIRECTION_ROW | 0 | yes | yes |
| hipSPARSE | CUSPARSE_FILL_MODE_LOWER | 0 | 0 | HIPSPARSE_FILL_MODE_LOWER | 0 | yes | yes |
| hipSPARSE | CUSPARSE_FILL_MODE_UPPER | 1 | 1 | HIPSPARSE_FILL_MODE_UPPER | 1 | yes | yes |
| hipSPARSE | CUSPARSE_FORMAT_COO | 3 | 3 | HIPSPARSE_FORMAT_COO | 3 | yes | yes |
| hipSPARSE | CUSPARSE_FORMAT_COO_AOS | 4 | 4 | HIPSPARSE_FORMAT_COO_AOS | 4 | yes | yes |
| hipSPARSE | CUSPARSE_FORMAT_CSC | 2 | 2 | HIPSPARSE_FORMAT_CSC | 2 | yes | yes |
| hipSPARSE | CUSPARSE_FORMAT_CSR | 1 | 1 | HIPSPARSE_FORMAT_CSR | 1 | yes | yes |
| hipSPARSE | CUSPARSE_INDEX_16U | 1 | 1 | HIPSPARSE_INDEX_16U | 1 | yes | yes |
| hipSPARSE | CUSPARSE_INDEX_32I | 2 | 2 | HIPSPARSE_INDEX_32I | 2 | yes | yes |
| hipSPARSE | CUSPARSE_INDEX_64I | 3 | 3 | HIPSPARSE_INDEX_64I | 3 | yes | yes |
| hipSPARSE | CUSPARSE_INDEX_BASE_ONE | 1 | 1 | HIPSPARSE_INDEX_BASE_ONE | 1 | yes | yes |
| hipSPARSE | CUSPARSE_INDEX_BASE_ZERO | 0 | 0 | HIPSPARSE_INDEX_BASE_ZERO | 0 | yes | yes |
| hipSPARSE | CUSPARSE_MATRIX_TYPE_GENERAL | 0 | 0 | HIPSPARSE_MATRIX_TYPE_GENERAL | 0 | yes | yes |
| hipSPARSE | CUSPARSE_MATRIX_TYPE_HERMITIAN | 2 | 2 | HIPSPARSE_MATRIX_TYPE_HERMITIAN | 2 | yes | yes |
| hipSPARSE | CUSPARSE_MATRIX_TYPE_SYMMETRIC | 1 | 1 | HIPSPARSE_MATRIX_TYPE_SYMMETRIC | 1 | yes | yes |
| hipSPARSE | CUSPARSE_MATRIX_TYPE_TRIANGULAR | 3 | 3 | HIPSPARSE_MATRIX_TYPE_TRIANGULAR | 3 | yes | yes |
| hipSPARSE | CUSPARSE_MM_ALG_DEFAULT | 0 | 0 | HIPSPARSE_MM_ALG_DEFAULT | 0 | yes | yes |
| hipSPARSE | CUSPARSE_MV_ALG_DEFAULT | 0 | 0 | HIPSPARSE_MV_ALG_DEFAULT | 0 | yes | yes |
| hipSPARSE | CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE | 2 | 2 | HIPSPARSE_OPERATION_CONJUGATE_TRANSPOSE | 2 | yes | yes |
| hipSPARSE | CUSPARSE_OPERATION_NON_TRANSPOSE | 0 | 0 | HIPSPARSE_OPERATION_NON_TRANSPOSE | 0 | yes | yes |
| hipSPARSE | CUSPARSE_OPERATION_TRANSPOSE | 1 | 1 | HIPSPARSE_OPERATION_TRANSPOSE | 1 | yes | yes |
| hipSPARSE | CUSPARSE_ORDER_COL | 1 | 1 | HIPSPARSE_ORDER_COL | 1 | yes | yes |
| hipSPARSE | CUSPARSE_ORDER_ROW | 2 | 2 | HIPSPARSE_ORDER_ROW | 2 | yes | yes |
| hipSPARSE | CUSPARSE_POINTER_MODE_DEVICE | 1 | 1 | HIPSPARSE_POINTER_MODE_DEVICE | 1 | yes | yes |
| hipSPARSE | CUSPARSE_POINTER_MODE_HOST | 0 | 0 | HIPSPARSE_POINTER_MODE_HOST | 0 | yes | yes |
| hipSPARSE | CUSPARSE_SOLVE_POLICY_NO_LEVEL | 0 | 0 | HIPSPARSE_SOLVE_POLICY_NO_LEVEL | 0 | yes | yes |
| hipSPARSE | CUSPARSE_SOLVE_POLICY_USE_LEVEL | 1 | 1 | HIPSPARSE_SOLVE_POLICY_USE_LEVEL | 1 | yes | yes |
| hipSPARSE | CUSPARSE_SPARSETODENSE_ALG_DEFAULT | 0 | 0 | HIPSPARSE_SPARSETODENSE_ALG_DEFAULT | 0 | yes | yes |
| hipSPARSE | CUSPARSE_SPGEAM_ALG1 | 1 | 1 | - | - | n/a: HIPSPARSE_SPGEAM_ALG1 is 0, but SpGEAM is a not-supported stub on HIP | n/a: HIPSPARSE_SPGEAM_ALG1 is 0, but SpGEAM is a not-supported stub on HIP |
| hipSPARSE | CUSPARSE_SPGEAM_ALG_DEFAULT | 0 | 0 | HIPSPARSE_SPGEAM_ALG_DEFAULT | - | n/a: no such name in the headers | n/a: no such name in the headers |
| hipSPARSE | CUSPARSE_SPGEMM_ALG1 | 3 | 3 | HIPSPARSE_SPGEMM_ALG1 | 3 | yes | yes |
| hipSPARSE | CUSPARSE_SPGEMM_ALG2 | 4 | 4 | HIPSPARSE_SPGEMM_ALG2 | 4 | yes | yes |
| hipSPARSE | CUSPARSE_SPGEMM_ALG3 | 5 | 5 | HIPSPARSE_SPGEMM_ALG3 | 5 | yes | yes |
| hipSPARSE | CUSPARSE_SPGEMM_CSR_ALG_DETERMINITIC | 1 | 1 | HIPSPARSE_SPGEMM_CSR_ALG_DETERMINITIC | - | n/a: no such name in the headers | n/a: no such name in the headers |
| hipSPARSE | CUSPARSE_SPGEMM_CSR_ALG_NONDETERMINITIC | 2 | 2 | HIPSPARSE_SPGEMM_CSR_ALG_NONDETERMINITIC | - | n/a: no such name in the headers | n/a: no such name in the headers |
| hipSPARSE | CUSPARSE_SPGEMM_DEFAULT | 0 | 0 | HIPSPARSE_SPGEMM_DEFAULT | 0 | yes | yes |
| hipSPARSE | CUSPARSE_SPMAT_DIAG_TYPE | 1 | 1 | HIPSPARSE_SPMAT_DIAG_TYPE | 1 | yes | yes |
| hipSPARSE | CUSPARSE_SPMAT_FILL_MODE | 0 | 0 | HIPSPARSE_SPMAT_FILL_MODE | 0 | yes | yes |
| hipSPARSE | CUSPARSE_SPSM_ALG_DEFAULT | 0 | 0 | HIPSPARSE_SPSM_ALG_DEFAULT | 0 | yes | yes |
| hipRAND | CURAND_ORDERING_PSEUDO_BEST | 100 | 100 | HIPRAND_ORDERING_PSEUDO_BEST | 100 | yes | yes |
| hipRAND | CURAND_ORDERING_PSEUDO_DEFAULT | 101 | 101 | HIPRAND_ORDERING_PSEUDO_DEFAULT | 101 | yes | yes |
| hipRAND | CURAND_ORDERING_PSEUDO_SEEDED | 102 | 102 | HIPRAND_ORDERING_PSEUDO_SEEDED | 102 | yes | yes |
| hipRAND | CURAND_ORDERING_QUASI_DEFAULT | 201 | 201 | HIPRAND_ORDERING_QUASI_DEFAULT | 201 | yes | yes |
| hipRAND | CURAND_RNG_PSEUDO_DEFAULT | 400 | 400 | HIPRAND_RNG_PSEUDO_DEFAULT | 400 | yes | yes |
| hipRAND | CURAND_RNG_PSEUDO_MRG32K3A | 402 | 402 | HIPRAND_RNG_PSEUDO_MRG32K3A | 402 | yes | yes |
| hipRAND | CURAND_RNG_PSEUDO_MT19937 | 404 | 404 | HIPRAND_RNG_PSEUDO_MT19937 | 404 | yes | yes |
| hipRAND | CURAND_RNG_PSEUDO_MTGP32 | 403 | 403 | HIPRAND_RNG_PSEUDO_MTGP32 | 403 | yes | yes |
| hipRAND | CURAND_RNG_PSEUDO_PHILOX4_32_10 | 405 | 405 | HIPRAND_RNG_PSEUDO_PHILOX4_32_10 | 405 | yes | yes |
| hipRAND | CURAND_RNG_PSEUDO_XORWOW | 401 | 401 | HIPRAND_RNG_PSEUDO_XORWOW | 401 | yes | yes |
| hipRAND | CURAND_RNG_QUASI_DEFAULT | 500 | 500 | HIPRAND_RNG_QUASI_DEFAULT | 500 | yes | yes |
| hipRAND | CURAND_RNG_QUASI_SCRAMBLED_SOBOL32 | 502 | 502 | HIPRAND_RNG_QUASI_SCRAMBLED_SOBOL32 | 502 | yes | yes |
| hipRAND | CURAND_RNG_QUASI_SCRAMBLED_SOBOL64 | 504 | 504 | HIPRAND_RNG_QUASI_SCRAMBLED_SOBOL64 | 504 | yes | yes |
| hipRAND | CURAND_RNG_QUASI_SOBOL32 | 501 | 501 | HIPRAND_RNG_QUASI_SOBOL32 | 501 | yes | yes |
| hipRAND | CURAND_RNG_QUASI_SOBOL64 | 503 | 503 | HIPRAND_RNG_QUASI_SOBOL64 | 503 | yes | yes |
| hipFFT | CUFFT_C2C | 41 | 41 | HIPFFT_C2C | 41 | yes | yes |
| hipFFT | CUFFT_C2R | 44 | 44 | HIPFFT_C2R | 44 | yes | yes |
| hipFFT | CUFFT_CB_LD_COMPLEX | 0 | 0 | HIPFFT_CB_LD_COMPLEX | 0 | yes | yes |
| hipFFT | CUFFT_CB_LD_COMPLEX_DOUBLE | 1 | 1 | HIPFFT_CB_LD_COMPLEX_DOUBLE | 1 | yes | yes |
| hipFFT | CUFFT_CB_LD_REAL | 2 | 2 | HIPFFT_CB_LD_REAL | 2 | yes | yes |
| hipFFT | CUFFT_CB_LD_REAL_DOUBLE | 3 | 3 | HIPFFT_CB_LD_REAL_DOUBLE | 3 | yes | yes |
| hipFFT | CUFFT_CB_ST_COMPLEX | 4 | 4 | HIPFFT_CB_ST_COMPLEX | 4 | yes | yes |
| hipFFT | CUFFT_CB_ST_COMPLEX_DOUBLE | 5 | 5 | HIPFFT_CB_ST_COMPLEX_DOUBLE | 5 | yes | yes |
| hipFFT | CUFFT_CB_ST_REAL | 6 | 6 | HIPFFT_CB_ST_REAL | 6 | yes | yes |
| hipFFT | CUFFT_CB_ST_REAL_DOUBLE | 7 | 7 | HIPFFT_CB_ST_REAL_DOUBLE | 7 | yes | yes |
| hipFFT | CUFFT_D2Z | 106 | 106 | HIPFFT_D2Z | 106 | yes | yes |
| hipFFT | CUFFT_FORWARD | -1 | -1 | HIPFFT_FORWARD | -1 | yes | yes |
| hipFFT | CUFFT_INVERSE | 1 | 1 | HIPFFT_BACKWARD | 1 | yes | yes |
| hipFFT | CUFFT_R2C | 42 | 42 | HIPFFT_R2C | 42 | yes | yes |
| hipFFT | CUFFT_Z2D | 108 | 108 | HIPFFT_Z2D | 108 | yes | yes |
| hipFFT | CUFFT_Z2Z | 105 | 105 | HIPFFT_Z2Z | 105 | yes | yes |
| RCCL | NCCL_AVG | 4 | 4 | ncclAvg | 4 | yes | yes |
| RCCL | NCCL_BFLOAT16 | 9 | 9 | ncclBfloat16 | 9 | yes | yes |
| RCCL | NCCL_CHAR | 0 | 0 | ncclChar | 0 | yes | yes |
| RCCL | NCCL_DOUBLE | 8 | 8 | ncclDouble | 8 | yes | yes |
| RCCL | NCCL_FLOAT | 7 | 7 | ncclFloat | 7 | yes | yes |
| RCCL | NCCL_FLOAT16 | 6 | 6 | ncclFloat16 | 6 | yes | yes |
| RCCL | NCCL_FLOAT32 | 7 | 7 | ncclFloat32 | 7 | yes | yes |
| RCCL | NCCL_FLOAT64 | 8 | 8 | ncclFloat64 | 8 | yes | yes |
| RCCL | NCCL_HALF | 6 | 6 | ncclHalf | 6 | yes | yes |
| RCCL | NCCL_INT | 2 | 2 | ncclInt | 2 | yes | yes |
| RCCL | NCCL_INT32 | 2 | 2 | ncclInt32 | 2 | yes | yes |
| RCCL | NCCL_INT64 | 4 | 4 | ncclInt64 | 4 | yes | yes |
| RCCL | NCCL_INT8 | 0 | 0 | ncclInt8 | 0 | yes | yes |
| RCCL | NCCL_MAX | 2 | 2 | ncclMax | 2 | yes | yes |
| RCCL | NCCL_MIN | 3 | 3 | ncclMin | 3 | yes | yes |
| RCCL | NCCL_PROD | 1 | 1 | ncclProd | 1 | yes | yes |
| RCCL | NCCL_SUM | 0 | 0 | ncclSum | 0 | yes | yes |
| RCCL | NCCL_UINT32 | 3 | 3 | ncclUint32 | 3 | yes | yes |
| RCCL | NCCL_UINT64 | 5 | 5 | ncclUint64 | 5 | yes | yes |
| RCCL | NCCL_UINT8 | 1 | 1 | ncclUint8 | 1 | yes | yes |
| pointer memory type | pointerGetMemoryType(device memory) | 2 | 2 | hipMemoryTypeDevice | 2 | yes | yes |
| pointer memory type | pointerGetMemoryType(pinned host memory) | 2 | 1 | hipMemoryTypeHost | 1 | NO | yes |
| pointer memory type | pointerGetMemoryType(managed memory) | 3 | 3 | hipMemoryTypeManaged | 3 | yes | yes |
| pointer memory type | pointerGetMemoryType(ordinary host memory) | 1 | 0 | hipMemoryTypeUnregistered | 0 | NO | yes |

## CUDA 12.8 compile check at 761155aac (2026-12-22, linux-gfx950, no NVIDIA GPU)

Asked for by jeff: a CUDA no-regression check of the completeness audit round, `moat-fix-10467` **761155aac** against **a6e01258f** (21 commits). No work lock taken, no state changed, nothing pushed to the fork.

**Verdict: no CUDA build or code-generation regression. Run-time behavior is `cuda-not-validated`: no kernel ran, because this host has no NVIDIA GPU or driver.** The tests that "What the review must check" item 1 asks for (`test_special`, `test_waveforms`, `test_elementwise.py -k bitwise_count`) were not run; their kernels were compiled instead.

What can change on CUDA:

1. `NcclError(7)` and `NcclError(8)` raised `KeyError` at a6e01258f. They now read `NCCL_ERROR_IN_PROGRESS` and `NCCL_ERROR_TIMEOUT`, which are `ncclInProgress = 7` and `ncclTimeout = 8` in NVIDIA's `nccl.h` (2.32.7). Seen by constructing the exception on both trees.
2. A user kernel compiled with the nvcc backend can use `+=`, `-=`, `*=` and `/=` on `bfloat16`. At a6e01258f nvcc refuses it ("calling a __host__ function"). NVRTC accepted it already, because CuPy passes `--device-as-default-execution-space`.
3. `CUPY_CACHE_KEY` changes (bad50f9b to 757860b1), so cached kernels are compiled once more.

### Build

CUDA 12.8 (`nvcc` and NVRTC 12.8.93, `/usr/local/cuda-12.8`), g++ 13.3.0, Python 3.11, Cython 3.1.6 (`pyproject.toml` asks for `>=3.1,<3.2`), numpy 2.2.6, setuptools 79.0.1, ml_dtypes 0.5.4, in `$FLEET_VENV`. Two trees of one clone, with the same submodules (cccl 4ee3a7b, dlpack cd0d5e4, jitify 1a0ca0e, xsf 2e1e697), built in parallel in 3 min 43 s:

```bash
export CUDA_PATH=/usr/local/cuda-12.8 PATH=$FLEET_VENV/bin:/usr/local/cuda-12.8/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64 LIBRARY_PATH=/usr/local/cuda-12.8/lib64/stubs
export CUPY_NVCC_GENERATE_CODE="arch=compute_80,code=sm_80;arch=compute_90,code=sm_90" CUPY_NUM_BUILD_JOBS=16
unset CUPY_INSTALL_USE_HIP ROCM_HOME ROCM_PATH HIP_PATH
python setup.py build_ext --inplace -v
```

- Both exit 0 with the same configure summary and the same number of warning lines (278). All 133 compile and link commands are identical after normalizing the tree path, temp dir and `CUPY_CACHE_KEY`.
- This toolkit has no NCCL header, so the first build skipped `nccl.pyx`, which the round edits. A second pass with the header and library of the `nvidia-nccl-cu12` 2.32.7 wheel (unpacked in the job directory) built it on both trees. cuTENSOR and cuSPARSELt were not built; the round does not touch them.

### Generated C++ and extensions

65 generated C++ files per tree in the first build, compared without comments and Cython metadata:

| files | difference |
|---|---|
| 59 | none |
| `_runtime_enum.cpp` | only line numbers in tracebacks: the HIP block above the CUDA block has a different length |
| `_routines_binary.cpp`, `_routines_math.cpp` | only the kernel source strings (`_cupy_bitcount`, the scan kernel) |
| `cublas.cpp`, `cusolver.cpp` | new entries in `HIP_STATUS` and `ROC_STATUS`, which only HIP builds read |
| `curand.cpp` | the `if runtime._is_hip_environment` block, not entered on CUDA |
| `nccl.cpp` (second pass) | the two new `ERROR2` entries, which CUDA reads (item 1 above) |

So the request's "must be identical" holds for the CUDA values, not for the generated files byte for byte.

- Of the 65 extensions, only the six named above differ in `.text`. The others differ in the build id, debug info, the embedded tree path or `CUPY_CACHE_KEY`, and `cub`, `thrust` and `_generator_api` also in symbol names with nvcc's per-build hash. Dynamic symbol names are the same in all 65.
- The device code embedded in `cub` and `thrust` (sm_80 and sm_90) disassembles to identical SASS.
- **CUDA enum values are identical.** `import cupy` and the `cupyx` modules of the round work on both trees. 626 integer constants and dicts of `runtime`, `driver`, `_runtime_enum`, `_driver_enum` and `cupy_backends.cuda.libs.*` were printed from each and compare equal, all `cudaDevAttr*` included. `nccl` was compared after the second pass: its constants are equal too.

### Kernels with NVRTC 12.8 for sm_80 and sm_90

CuPy generated the sources and options itself. In a private copy of each tree, `runtime.so` was relinked against a stub of the CUDA runtime (host memory, launches do nothing, compute capability 8.0 or 9.0), next to a stub `libcuda.so.1`. NVRTC is the real one. 260 calls per tree and arch:

- `cumsum` and `cumprod` for 9 dtypes, axes below and above 512, both memory orders, and one axis above 2^31 elements for 64-bit indexing
- `bitwise_count` for 10 dtypes
- `wofz`, `dawsn`, `erfi`, `digamma`, `sici`, `shichi` and `lambertw`, real and complex where they exist
- `chirp`, four methods, real and complex
- `add`, `subtract`, `maximum`, `minimum` and `bitwise_and`, `bitwise_or`, `bitwise_xor` with `.at`
- 76 `bfloat16` operations

| | sm_80 | sm_90 |
|---|---|---|
| distinct programs, each commit | 287 | 287 |
| compile errors, either commit | 0 | 0 |
| same source, cubin identical | 213 of 213 | 213 of 213 |
| changed source, cubin identical (scan, linear `chirp`) | 41 | 41 |
| changed source, SASS identical (`bitwise_count`, special functions) | 33 | 33 |

- The first row of identical cubins covers `atomics.cuh` and `bfloat16.cuh`: those sources include the edited headers.
- The 33 cubins that are not byte-identical differ in symbol names, which contain a hash of the kernel's source. `bitwise_count` also drops the unused one-byte constants of `std::is_signed`. Constant tables are equal otherwise.
- 15 calls stop at the same point on both trees: 14 are dtypes that `ufunc.at` rejects, and `bfloat16` `matmul` needs a cuBLAS handle, which needs a GPU.

### Python changes, by reading

- `cupyx/cusparse.py`, `_csr.py`, `_csc.py`: the int64 checks guard `csrmv`, `csrmm` and `csrmm2`, which the (unchanged) CUDA availability table ends at cuSPARSE 11.0. CUDA 12 takes `spmv` and `spmm` as before. The rest is behind `is_hip`.
- `spsolve_triangular`: CUDA takes the `spsm` branch, which is unchanged.
- `cupy/_environment.py`: only the hipcc include search, called only for HIP.
## Review 2026-12-22 (linux-gfx942, reviewer): delta a6e01258f..761155aac

Verdict: **changes requested**. One finding must be fixed in the code (1) and one must be handled before the round is published (2). 21 commits read one by one; a child agent checked both findings and its corrections are included. Everything ran on a separate clean build of 761155aac made for this review (ROCm 10.2 Python packages, one MI300X). Nothing was run on CUDA. Nothing was pushed to the fork.

### Findings

1. **`cupyx/scipy/special/_xsf.py:7-30` breaks `cupy.fuse` of two special functions (761155aac).** The text defines `to_xsf` and `from_xsf` with no include guard, and four different preambles contain it: digamma; erfi, dawsn and wofz (identical text); lambertw; sici and shichi. Fusion drops a repeated preamble only when the whole string is identical (`cupy/_core/fusion.pyx:604`, `cupy/_core/_fusion_kernel.pyx:91`), so a fused kernel that uses two of the four defines the functions twice. Measured on HIP:

   | body given to `cupy.fuse` | parent 6ad1ba963 | 761155aac | 761155aac with a guard |
   |---|---|---|---|
   | `digamma(v[:,None]) + erfi(v[:,None])` (new fusion) | matches SciPy | `redefinition of 'to_xsf'` | matches SciPy |
   | `digamma(x) + wofz(z)`, z complex (old fusion) | matches SciPy | `redefinition of 'to_xsf'` | matches SciPy |
   | `lambertw(z) + wofz(z)` | fails (`no matching function for call to 'lambertw'`) | `redefinition of 'to_xsf'` | matches SciPy |

   The four templates are outside the `__HIPCC__` block, so CUDA compiles the same text and should fail the same way; that is from reading, not from a CUDA run. Fix: put `#ifndef CUPY_XSF_COMPLEX_DEFINED`, `#define CUPY_XSF_COMPLEX_DEFINED` and `#endif` around the block, as `_gamma.py` does with `chbevl_defined`. With that change the three bodies above pass and so do the 17 tests of the commit. Add the first two bodies as tests, and compile them with NVRTC on the mi355 host: the CUDA 12.8 check above compiled each special function in its own kernel, never two in one fused kernel, so its "no regression" does not cover this case.

2. **The staged round conflicts with upstream `main`, and resolving it by taking upstream's side loses the int64 fix (cff6c8d49).** a6e01258f merges cleanly into upstream 684bed93e; 761155aac conflicts in `cupyx/scipy/sparse/_csc.py`, `cupyx/scipy/sparse/_csr.py`, `tests/cupy_tests/core_tests/test_ndarray_scatter.py` and `tests/cupyx_tests/test_cusparse.py`. Upstream moved the sparse times dense dispatch to `_matmul_dense` (`cupyx/scipy/sparse/_compressed.py:598`), which picks the int32-only `csrmv` and `csrmm2` without looking at the index type and excludes `spmv` for CSC on HIP. The resolution must add `self.indices.dtype != cupy.int64` to both legacy branches there and drop the CSC exclusion. With upstream's side alone, int64 products on HIP should raise `ValueError` from the guards this branch adds in `cupyx/cusparse.py`, and `TestInt64DenseProduct` should catch it (read from the merged tree, not run). Publishing the round as it stands would put conflicts on the open PR.

### What was run

- **Constants.** An independent script took 1207 names from the ROCm 10.2 headers and compared them with the built modules. At a6e01258f exactly the 44 device attributes the porter lists are wrong. The stub conversion functions were also executed: 3 of 50 conversions are wrong at a6e01258f (`CUDA_R_32I`, `CUDA_C_32I`, `CUDA_R_16BF` raise) and none at the tip; `cudaErrorContextIsDestroyed` was 999 and is 709. No value in the porter's table differs from this run, and no constant found here is missing from the table. The names that still differ from the headers at the tip are the ones the stubs translate, and `CU_JIT_NUM_OPTIONS`, which is a count.
- **New tests.** At a6e01258f 22 fail and `test_hip_gemm_ex_int8` aborts the interpreter; at 761155aac all 23 pass. The newly enabled groups also fail at a6e01258f: bitwise_count 1, `ufunc.at` 3, SpsolveTriangular 24, kron 1008, special functions 16, waveforms 8.
- **Full suite at 761155aac** (8 lanes of 6 workers, 1085 s): 102911 passed, 182 failed, 7547 skipped, 856 xfailed. 181 of the failures also fail in the porter's a6e01258f run. `TestEigsh::test_clustered_large_k_gaussian`, which the porter saw fail, passed here.
- **One new failure, cause not found.** A worker aborted in `core_tests/fusion_tests/test_misc.py::TestFusionTuple::test_tuple`, inside `cupy.asarray` while it made the inputs, before any fusion. No other log of this run or of the porter's two full runs has such an abort. The file then passed 4 of 4 times on each tree, and the test alone 20 of 20 times on each tree. It may or may not come from this round; validators should report any worker abort instead of only rerunning it.
- **Sparse int64 against SciPy.** At a6e01258f 2040 of 3120 checks with int64 indices are wrong; at 761155aac all 3120 match, and so do the 3120 with int32 indices (csr and csc, matrix and array, four dtypes, five shapes, empty rows, duplicates, products, transposes, sums).
- **Random streams.** `default_rng(0)` is unchanged for the first 2048 values and differs from index 2048 on, for XORWOW, MRG32k3a and Philox. The state count is 8 * 256 * `MultiProcessorCount` (`cupy/random/_bit_generator.pyx:78-81`), and that attribute read 1 instead of 304, so 2048 states became 622592. State memory grows from about 0.1 MB to 25 MB (40 MB for Philox). `RandomState` is unchanged. The CUDA enum block has the same sha256 at both commits, so CUDA streams do not change.
- **3aaa1ad93** has the same diff as 2a1edfad9. `cupy.random.choice(10000, 500, replace=False)` fails to compile without it and works with it, with hiprtc from either ROCm package. The elementwise command in the message worked here even without the commit, in both setups.
- **CUDA paths.** The CUDA constants are unchanged. The CUDA 12.8 compile check above found no build or code-generation regression; it ran no kernel and compiled no fused pair of special functions. By reading, finding 1 is the only change to CUDA behavior that needs correcting.
- **Not covered.** Tests that need two GPUs (one was pinned), wave32, ROCm 7, Windows, and flake8 (it would not start; `ruff check` on the changed Python files passes). `jargon.py --port cupy` is clean; `prose.py` flags only the three upstream messages.

### Squash list (messages only, not blocking)

- 761155aac says that the conversion changes nothing on CUDA. That holds for a function in its own kernel (identical SASS in the check above) but not for fused kernels (finding 1); correct it with the fix.
- f181762b8 leaves `test_maxit_None` out of the conditions that remain.
- 3aaa1ad93: drop or qualify the elementwise reproducer; `random.choice` is the one that shows the failure.
- 71e823139 (`lint`) removes an import that 019bb9e75 left unused; squash it into 019bb9e75.
- f00db3aaa, ec7b8601c and 6ad1ba963 have the same diffs as their upstream originals, which are now in upstream `main`. They drop out once `main` is merged; keep upstream's authorship and messages.

### Corrections to the porter's section

- "What the review must check" item 2 names `MaxThreadsPerBlock`; the attribute that changed the stream is `MultiProcessorCount`.
- The skip inventory leaves out `tests/cupy_tests/core_tests/test_ndarray.py:274` (asynchronous copy between two GPUs, an expected failure on HIP) and `test_distance.py` (cuVS, CUDA only).

### The porter's eight items

1. nvcc run: done at 761155aac by the CUDA 12.8 check above, compile only. Repeat it for the new commit, with the two fuse bodies from finding 1. The CUDA tests themselves still need an NVIDIA GPU.
2. Random streams: accept. The old state count was a bug, and the change is limited to HIP. Say so in the PR text.
3. Coverage: validate the final commit on gfx90a, a wave32 host and Windows before publishing. The skips were removed on gfx942 evidence only.
4. 3aaa1ad93: keep it. Without it `random.choice` does not compile with the ROCm Python packages.
5. Squash list: agree, with the additions above.
6. Texture limits: agree that the enum values are right. Limits vary between processes, but the attribute and the property agree within one process, so this is not a CuPy defect. Check a newer ROCm, then report it; not blocking.
7. `fork_url`: it is a recorded ruling, so jeff should change it. Recommend `AMD-Ecosystem/cupy`.
8. `GPUDirectRDMA*`: agree with leaving them out while ROCm 7.0 is supported.

### Questions for jeff

1. Merge upstream `main` into `moat-fix-10467` in this same fix round? Recommended: yes. Finding 1 moves the commit anyway, every platform has to validate again, and the conflicts must be resolved before publishing.
2. Change `fork_url` to `AMD-Ecosystem/cupy`? Recommended: yes.
3. Report the varying texture limits to ROCm? Recommended: yes, if a newer ROCm still shows them.

## Fix round 2 of the completeness audit 2026-12-22 (porter, linux-gfx942)

Answers finding 1 of the review above, and only that. One commit on `moat-fix-10467`: 761155aac..**736e805b4**. `moat-port` stays at a6e01258f, nothing was posted upstream, and upstream `main` was not merged (finding 2 is jeff's question).

### Change

`cupyx/scipy/special/_xsf.py`: `#ifndef CUPY_XSF_COMPLEX_DEFINED`, `#define` and `#endif` around the conversion functions, as `chbevl_defined` in `_gamma.py`. The new `tests/cupyx_tests/scipy_tests/special_tests/test_xsf.py` compares six fused bodies with SciPy:

| test id | body | covers |
|---|---|---|
| `digamma_erfi_indexing` | `digamma(x[:, None]) + erfi(x[:, None])` | the review's first body, new fusion |
| `digamma_wofz` | `digamma(x) + wofz(z)` | the review's second body, old fusion |
| `lambertw_wofz` | `lambertw(z) + wofz(z)` | the review's third body |
| `digamma_lambertw` | `digamma(z) + lambertw(z)` | digamma and lambertw, complex |
| `dawsn_sici` | `dawsn(z) + sici(z)[0]` | `erf.h` and `sici`, complex |
| `erfi_shichi` | `erfi(x) + shichi(x)[1]` | `erf.h` and `shichi`, real |

### Tests

MI300X (gfx942), ROCm 10.2.0 Python packages, Python 3.11, numpy 2.0.2, scipy 1.17.1, pytest 7.3.2. The change is Python only, so nothing was rebuilt: the tree is a copy of the audit job's built tree at 761155aac. `ulimit -c 0`, `HIP_VISIBLE_DEVICES=6`, a timeout around every run, a new kernel cache for each run, `PYTHONPATH` = the tree, `CUPY_TEST_GPU_LIMIT=1 CUPY_TEST_FULL_COMBINATION=0 GPU_MAX_HW_QUEUES=1`.

```bash
python -m pytest -p no:cacheprovider -q --timeout 600 -rfE -n <workers> <target>
```

| target | workers | result |
|---|---|---|
| `test_xsf.py`, 761155aac plus the test only | none | 6 failed, all `redefinition of 'to_xsf'` |
| `test_xsf.py`, with the guard | none | 6 passed |
| the 17 tests of 761155aac (`test_digamma`, `test_dawsn`, `test_erfi`, `test_lambertw`, `test_sici`, `test_wofz`) | 4 | 17 passed |
| `tests/cupyx_tests/scipy_tests/special_tests` | 16 | 507 passed, 37 skipped (the review had 501 and 37; the 6 more are the new tests) |
| `tests/cupy_tests/core_tests/fusion_tests` | 12 | 576 passed, 35 skipped, 1 xfailed |
| `fusion_tests/test_misc.py`, 20 times | 6 | 20 times 31 passed, 2 skipped |

**No worker aborted in any run**, so the abort in `TestFusionTuple::test_tuple` that the review saw once was not reproduced and its cause is still unknown. The 20 repeats ran five at a time, the first ones beside the other three targets. That is less load than the review's 48 workers.

`jargon.py --port cupy` and `prose.py` on the commit message are clean, and so are `ruff` and `flake8` on both files. The suite outside these directories was not run again.

### What the review must check

1. **Repeat the CUDA 12.8 check on the mi355 host at 736e805b4, with fused special functions compiled by NVRTC.** Nothing in this round ran on CUDA. Use the method of the section "CUDA 12.8 compile check at 761155aac" for sm_80 and sm_90, and compile the six bodies of `test_xsf.py`. Expected: all six fail at 761155aac with the redefinition and compile at 736e805b4. Compile them at a6e01258f too, to learn which ones worked on CUDA before the round. `digamma`, `dawsn`, `erfi`, `wofz`, `lambertw`, `sici` and `shichi`, each in its own kernel, should give the same SASS as before.
2. The guard is in the text all four preambles share, so the first copy in a kernel is the one that counts. It uses only `xsf::cxx::complex`, which each of the xsf headers in front of it provides.
3. Report any worker abort in `test_misc.py`; do not only rerun it.
4. Finding 2, the conflicts with upstream `main`, is still open.
5. Every platform has to validate 736e805b4. Wave32 and Windows have not run any commit of this round.

### Squash list (messages only; adds to the review's list, which still holds)

- 761155aac: replace "On CUDA both types are the same and the conversion changes nothing." with "On CUDA both types are the same, so the conversion only copies the value." With 736e805b4 squashed into it, the claim about fused kernels is no longer wrong, and the guard needs one sentence there.
- f181762b8: name `test_maxit_None` among the conditions that remain.
- 3aaa1ad93: use `cupy.random.choice(10000, 500, replace=False)` as the reproducer instead of the elementwise command.
- 71e823139 (`lint`): squash into 019bb9e75.
- f00db3aaa, ec7b8601c, 6ad1ba963: upstream's own commits; they drop out once upstream `main` is merged.
- 736e805b4: `audit-commits` asks for the `[ROCm]` prefix because a comment line that was wrapped again contains the word "HIP". The guard is shared code, so the title has no prefix on purpose. The message disappears if this is squashed into 761155aac.

### Questions for jeff

1. Merge upstream `main` into `moat-fix-10467` before the platforms validate? Recommended: yes, as the next porter round. The conflicts must be resolved before publishing, and merging after validation means validating every platform twice. The resolution must keep the int64 checks (finding 2).
2. Record `AMD-Ecosystem/cupy` as `fork_url`? Recommended: yes. The recorded ruling is `ROCm/cupy`, but GitHub now answers each push with "This repository moved" to `AMD-Ecosystem/cupy`; pushes work only through the redirect.
3. Report the texture limits that vary between processes to ROCm? Recommended: yes, if a newer ROCm still shows them. Not checked in this round.

## CUDA 12.8 compile check at 736e805b4 (2026-12-22, linux-gfx950, no NVIDIA GPU)

Asked for by jeff: the CUDA no-regression check repeated for the completeness audit round with its include guard, `moat-fix-10467` **736e805b4** against **a6e01258f** (22 commits). No work lock taken, no state changed, nothing pushed to the fork.

**Verdict: no CUDA build or code-generation regression, and the fused special functions compile. Run-time behavior is `cuda-not-validated`: no kernel ran, because this host has no NVIDIA GPU or driver.**

What can change on CUDA:

1. **Fusing functions from two different xsf headers now compiles.** Five of the six bodies of `test_xsf.py` already failed on CUDA at a6e01258f, for another reason than at 761155aac (see "Fused special functions").
2. `NcclError(7)` and `NcclError(8)` raised `KeyError`; they now read `NCCL_ERROR_IN_PROGRESS` and `NCCL_ERROR_TIMEOUT`.
3. A user kernel compiled with the nvcc backend can use `+=`, `-=`, `*=` and `/=` on `bfloat16`. nvcc refuses it at a6e01258f.
4. `CUPY_CACHE_KEY` changes (bad50f9b to 757860b1, as at 761155aac), so cached kernels are compiled once more.

### Build

Both commits were built again from a new clone, with the commands and versions of the section "CUDA 12.8 compile check at 761155aac" (nvcc and NVRTC 12.8.93, sm_80 and sm_90, g++ 13.3.0, Python 3.11, Cython 3.1.6, numpy 2.2.6). Both exit 0 with the same configure summary and 278 warning lines each. All 133 compile and link commands are identical after normalizing paths and `CUPY_CACHE_KEY`. A second pass with the header of the `nvidia-nccl-cu12` 2.32.7 wheel built `nccl` on both trees. cuTENSOR and cuSPARSELt were not built; the round does not touch them.

### Generated C++, extensions and constants

The requested "must be identical" holds for the CUDA values, not for the generated files byte for byte. 736e805b4 changes no compiled file, so the differences are those of 761155aac:

| generated C++ | difference (comments and Cython metadata removed) |
|---|---|
| 59 of 65 files | none |
| `_runtime_enum.cpp` | only line numbers: the HIP block above the CUDA block has a different length |
| `_routines_binary.cpp`, `_routines_math.cpp` | only kernel source strings |
| `cublas.cpp`, `cusolver.cpp` | new entries in `HIP_STATUS` and `ROC_STATUS`, which only HIP builds read |
| `curand.cpp` | the `if runtime._is_hip_environment` block, not entered on CUDA |
| `nccl.cpp` (second pass) | the two new error names (item 2) |

- Of the 65 extensions, only the first six named above differ in `.text`. Dynamic symbol names are the same in all 65. The SASS of `cub` and `thrust` is identical.
- The CUDA branch of `_runtime_enum.pxd` is identical text. `import cupy` and the `cupyx` modules of the round work on both trees, and 626 constants and dicts, all `cudaDevAttr*` included, compare equal. The `nccl` constants are equal too.

### Kernels with NVRTC 12.8 for sm_80 and sm_90

The method is the one of the 761155aac section: CuPy generates sources and options, NVRTC is real, and the CUDA runtime and driver are stubs. The same 260 calls per tree and arch cover long-axis `cumsum` and `cumprod`, `bitwise_count`, `wofz`, `dawsn`, `erfi`, `digamma`, `sici`, `shichi`, `lambertw`, `chirp`, `ufunc.at` and `bfloat16`.

| | sm_80 | sm_90 |
|---|---|---|
| distinct programs, each commit | 287 | 287 |
| compile errors, either commit | 0 | 0 |
| same source, cubin identical | 213 of 213 | 213 of 213 |
| changed source, cubin identical (scan, linear `chirp`) | 41 | 41 |
| changed source, SASS identical (`bitwise_count`, special functions) | 33 | 33 |

15 calls stop at the same point on both trees: 14 dtypes that `ufunc.at` rejects, and `bfloat16` `matmul`, which needs a cuBLAS handle.

### Fused special functions

The six bodies of `test_xsf.py`, for both archs. The old fusion joins the preambles in the order of a Python `set`, so each body was compiled with `PYTHONHASHSEED` 1 to 8, which gave both include orders for every body. The result does not depend on the order.

| body | a6e01258f | 761155aac | 736e805b4 |
|---|---|---|---|
| `digamma_erfi_indexing` | compiles | `to_xsf` and `from_xsf` "has already been defined" | compiles |
| `digamma_wofz`, `lambertw_wofz`, `digamma_lambertw`, `dawsn_sici`, `erfi_shichi` | `namespace "xsf" has no member ...` | the same redefinition | compiles |

- 761155aac was tested as the 736e805b4 tree with the `_xsf.py` of 761155aac; the two commits differ only in that file and the new test.
- **Why five fail at a6e01258f:** `_emit_submodules_code` in `cupy/_core/fusion.pyx` joins the preambles with `''.join(...)`, and these preambles had no newline at the end. The kernel then starts with `#include <cupy/xsf/digamma.h>#include <cupy/xsf/erf.h>`, and the compiler ignores the second include. This is an upstream bug, not specific to ROCm. The conversion text starts and ends with a newline, so the round fixes it for these functions. Other preambles without a final newline can still fail.
- `digamma_erfi_indexing` uses the new fusion, which puts each preamble on its own line. Its SASS is identical at a6e01258f and 736e805b4.
- Three more fusions that need one xsf header, and so compiled before the round: `wofz(z) + erfi(z)` and `sici(z)[0] + shichi(z)[1]` have identical SASS. `digamma(z) * x` does not, but computes the same. In its PTX only register names differ, and which of two registers is set to 0 before it is copied to the other. In SASS that gives other registers on sm_90, and on sm_80 also two moves in place of two `NOP`s.

So 761155aac did regress CUDA for `digamma_erfi_indexing`, and 736e805b4 repairs it. This answers item 1 of "What the review must check" in fix round 2, except for running the tests, which needs an NVIDIA GPU.
## Review 2026-12-23 (linux-gfx942, reviewer): delta 761155aac..736e805b4

Verdict: **review passed at 736e805b4**. No blocking finding. Finding 1 of the review of 761155aac is fixed. The rest of that review stands for 761155aac, and finding 2 (conflicts with upstream `main`) is still open for jeff. Nothing was pushed to the fork or posted upstream. A child agent checked the statements about the preambles, and its corrections are included.

### The guard

- `to_xsf` and `from_xsf` are defined only in `cupyx/scipy/special/_xsf.py`. All users (`_dawsn`, `_digamma`, `_erfi`, `_lambertw`, `_sici` twice, `_wofz`) take the guarded text from there. The guard starts on its own line in each preamble, and `xsf::cxx::complex` is declared before it in any order.
- `test_xsf.py`: 6 of 6 fail with the `_xsf.py` of 761155aac (`redefinition of 'to_xsf'`) and 6 of 6 pass at 736e805b4.
- The tests cover all four preambles on the old fusion, but only two (`digamma.h`, `erf.h`) on the new fusion. The pair run below covered the other two there, and they pass.

### Fusing pairs from every family

A script fused `a(...) + b(...)` for functions with different preambles (61 of them) and compared the result with the same expression without fusion.

| tree | pairs that use one of the seven functions of this round, by order of the two preambles | compile and match | fail to compile |
|---|---|---|---|
| a6e01258f versions of the six files | 673 | 358 | 315 |
| 736e805b4 | 703 | 541 | 162 |

- No pair that worked with the old files fails at 736e805b4, 162 that failed now work, and no result differs. All pairs among the seven functions pass, on both fusion paths.
- The order of the preambles depends on string hashing, so this ran with several hash seeds. 335 of the 368 pairs ran in both orders. The old files ran on the binaries of the new tree, because the round's other changes do not matter for this question.
- 9 of the 162 failures did not come up in the same order with the old files. They have the same errors and the same partner functions as the others.

**The remaining failures are older than this round and do not block it.** The files that cause them are unchanged since a6e01258f:

1. Other preambles repeat names without a guard: `MACHEP` (`_beta.py:32`, `_expn.py:37`, `_gammainc.py:49`, `_zeta.py:37`), `MAXLOG` (`_beta.py:30`, `_expn.py:38`, `_gammainc.py:50`, and a macro in `_gamma.py:105`), `polevl`, `Gamma`, `lgam`, `A`, `EUL` and others. In one run over all 61 preambles, 579 of the 1867 fused bodies it compiled fail (item 2 included), for example `beta` with `gammainc`.
2. Four preambles are an `#include` with no newline at the end (`_voigt_profile.py:9`, `_wright_bessel.py:6`, `_ellip.py:239-240`). The old fusion joins preambles without a separator (`cupy/_core/fusion.pyx:604`), so an `#include` that follows one of them lands on the same line and is ignored: `no member named 'digamma' in namespace 'xsf'`. It happens only in one of the two orders. The round made this less common, because its preambles now end with a newline.

### Tests at 736e805b4

MI300X, ROCm 10.2 Python packages, numpy 2.0.2, scipy 1.17.1, on a copy of the porter's tree. `HIP_VISIBLE_DEVICES=6`, `ulimit -c 0`, a timeout around every run.

| target | result |
|---|---|
| `special_tests` | 507 passed, 37 skipped |
| `core_tests/fusion_tests` | 576 passed, 35 skipped, 1 xfailed |
| `fusion_tests/test_misc.py`, 20 times | 20 times 31 passed, 2 skipped |
| full suite, 8 lanes of 6 workers | 102915 passed (192 of them xpassed), 183 failed, 6 errors, 7547 skipped, 856 xfailed |

- **No worker aborted.** The 20 repeats ran four at a time with 6 workers each, beside the full suite (48 workers), at a load average of 131 to 168. The suite ran the file once more and it passed. The abort seen once at 761155aac did not come back, and its cause is still unknown.
- Against the suite run of the review of 761155aac, `TestFusionTuple::test_tuple` no longer fails and three tests are new. None of them uses the changed file, and each passed 9 of 9 repeats on both commits.
  - `test_generator_api.py::TestLarge::test_large`: out of memory for 8.6 GB while the other runs shared the GPU.
  - `TestEigsh::test_clustered_large_k_gaussian`: already known as intermittent on both trees.
  - `test_linalg.py::TestRng::test_eigsh`: 2 of 6 eigenvalues wrong, once. Not seen before; it may be the same `eigsh` problem, which was not investigated.

`ruff`, `jargon.py --port cupy` and `prose.py` on the message are clean.

### Not covered

- **CUDA run time.** Nothing ran on CUDA. The section "CUDA 12.8 compile check at 736e805b4", pushed by the linux-gfx950 host during this review, answers the porter's item 1: all six bodies of `test_xsf.py` compile at 736e805b4 with NVRTC, and there is no build or code-generation regression. It also found the missing newline (item 2 above). Running the tests needs an NVIDIA GPU.
- Wave32 and Windows have not run any commit of this audit round.

### Squash list

No addition. The porter's list and the list of the review of 761155aac both hold.

### Questions for jeff

1. Merge upstream `main` into `moat-fix-10467` before the platforms validate? Recommended: yes, as the next porter round, keeping the int64 checks (finding 2 of the review of 761155aac). The CUDA compile check, clean at 736e805b4, then has to be repeated on the merged commit. Validating first means doing every platform twice.
2. Fix the older fusion failures (repeated names, missing newlines) in this pull request? Recommended: no. They affect CUDA too and have nothing to do with ROCm; a separate small upstream pull request fits better.
3. Record `AMD-Ecosystem/cupy` as `fork_url`? Recommended: yes. Pushes to `ROCm/cupy` work only through GitHub's redirect.
4. Report the texture limits that vary between processes to ROCm? Recommended: yes, if the newest ROCm still shows them. Not checked in this review.

## Lesson for cuda-to-rocm: compare hard-coded enum values with the installed header

HIP renumbered `hipDeviceAttribute_t`, and a project that had copied the numbers kept compiling and returned values of other attributes. Declare such enums `extern` in Cython (`cdef extern from *: enum: NAME "hipDeviceAttributeName"`) so the C compiler supplies the value. Test the values against the header, for example with a small kernel compiled by hipcc that returns them; a test of the type passes with any number.

## Lesson for cuda-to-rocm: legacy library calls that ROCm keeps and CUDA dropped

Code that asks "is the legacy call available?" first takes the legacy path only on ROCm. hipSPARSE still has `csrmv` and `csrmm2`, which are 32-bit only, so 64-bit index arrays were read as 32-bit ones and the product was wrong without an error. Look for such dispatches and check what the generic path had been relied on to handle.

## Lesson for cuda-to-rocm: Cython does not rebuild after a conditionally cimported .pxd changes

With `from x cimport *` inside a conditional block, an incremental `build_ext` keeps the old constants in most modules. Build clean after such a change, or `touch` all `.pyx` files.

## Lesson for cuda-to-rocm: std::complex kernels under hiprtc need clang's complex builtins

Products and quotients of `std::complex` call `__muldc3` and `__divdc3`. hipcc defines them for the device, hiprtc fails to link with `undefined symbol: __muldc3`. Include `<__clang_cuda_complex_builtins.h>` in the kernel source.

## Install as a dependency

Written 2026-11-18 from this project's validated builds (Porter round 2026-11-05 "Build recipe", and the windows-gfx1151 validations at 24a62ef95, 225236c47 and a6e01258f). First dependent: MONAI on Windows (jeff's ruling of 2026-11-18: its CuPy-backed transform paths run on Windows against this port, they do not skip).

**Linux: nothing from this port is needed.** Upstream cupy/cupy already supports ROCm on Linux; a dependent installs the upstream ROCm wheel or builds upstream from source. This project covers only the Windows ROCm build.

**Windows (TheRock ROCm SDK, clang-cl/MSVC host): build from the port branch.** No Windows ROCm wheel exists until cupy/cupy#10467 merges and upstream publishes one.

Source: `ROCm/cupy`, branch `moat-port`, validated at `a6e01258f` (clone with `--recurse-submodules`; the build needs the cccl, dlpack and jitify submodules).

Prerequisites, in the dependent's own Python venv (the one the dependent will run in; CuPy installs into it):

```bash
<venv>/Scripts/python.exe -m pip install --index-url https://rocm.nightlies.amd.com/v2/<gfx>/ "rocm[libraries,devel]==<version>"
<venv>/Scripts/rocm-sdk.exe init
<venv>/Scripts/python.exe -m pip install "setuptools>=77" wheel "Cython>=3.2,<3.3,!=3.2.6" "numpy>=2.0,<2.7"
```

Build and install, from Git Bash inside the x64 Native Tools prompt (MSVC 14.44 was used), with the venv's `Scripts` directory and the MSVC `HostX64/x64` bin directory first on `PATH`:

```bash
export ROCM_HOME="$(cygpath -w "<venv>/Lib/site-packages/_rocm_sdk_devel")"
export CUPY_INSTALL_USE_HIP=1
export HCC_AMDGPU_TARGET=<gfx>          # e.g. gfx1151
export CUPY_NUM_BUILD_JOBS=<physical cores>
unset CUDA_PATH
python -m pip install -v --no-build-isolation <cupy clone>
```

A clean build took about 9 minutes on the gfx1151 host with 12 jobs. Use `pip install` (plain or `-e`), which is what `install.rst` documents; both leave `cupy/.data/_depends.json` in place, and that file is what makes CuPy load the SDK's `amdhip64`, `hiprtc` and `amd_comgr` DLLs instead of the copies in System32.

What a dependent sets to consume it: nothing beyond importing `cupy` from the same venv. There is no `find_package` and no include or link flag; CuPy is a Python dependency. At run time on an integrated GPU keep `CUPY_GPU_MEMORY_LIMIT` modest (the validations here used `25%`).

Check that the install works before running the dependent's tests:

```bash
python -c "import cupy; x = cupy.arange(10, dtype='f4'); print(float((x * 2).sum())); print(cupy.cuda.runtime.runtimeGetVersion())"
```

Expected: `90.0` and the HIP runtime version of the SDK in the venv (71460850 for ROCm 7.14.0a20260612), not System32's.

Known limits a dependent should not mistake for its own failures (see the windows-gfx1151 validation sections): 254 of about 98 thousand tests fail on Windows, 243 of them identically on the Linux upstream base; `rccl` is absent, so `cupy.cuda.nccl` is unavailable; one test file hangs in teardown after printing its summary.
