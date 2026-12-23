# CubbyFlow notes

## Port complete 2026-06-11 (linux-gfx90a)

Strategy A (compat header + modern CMake HIP language). ROCm 7.2.1, gfx90a.
The earlier "blocked: __CUDA_ARCH__ return-type selection" determination was
wrong; the real fix is below.

### The __CUDA_ARCH__ host/device return-type blocker (resolved)

CUDAArrayBase / CUDAStdVector select between a device accessor (returns T&) and
a host accessor (returns a copy-back wrapper / value) via `#ifdef __CUDA_ARCH__`.
This is NOT impossible on HIP; the prior attempt mis-diagnosed it.

Root cause of the failure: nvcc does NOT parse `__host__` function BODIES during
its device pass, so a host function calling `arr[i]` is never type-checked in the
device pass. clang (HIP) parses ALL bodies in BOTH passes and defers the
cross-space-call diagnostic. With the original `#ifdef __CUDA_ARCH__` the host
overloads are entirely ABSENT in the device pass, so when clang parses a `__host__`
function body during the device pass, `operator[]` resolves to the only visible
(device) overload and errors "call to __device__ function from __host__ function".
Confirmed: the error fires in the DEVICE-ONLY compile, not the host pass.

Fix (CUDAArrayBase.hpp/-Impl, CUDAStdVector.hpp/-Impl): under `__HIP__`, declare
and define BOTH the device and host accessor overloads at once, distinguished by
`__host__`/`__device__` attributes, and let clang resolve by call context in each
pass. CUDA path kept byte-identical with `#elif defined(__CUDA_ARCH__) / #else`.
Pattern used everywhere: `#if defined(__HIP__) || defined(__CUDA_ARCH__)` (device)
paired with `#if defined(__HIP__) || !defined(__CUDA_ARCH__)` (host). The shim
also defines `__CUDA_ARCH__` only in the HIP device pass (guarded by
`__HIP_DEVICE_COMPILE__`) so the remaining intra-body `#ifdef __CUDA_ARCH__` device
selections resolve correctly per pass.

### Other faults fixed

- __CUDACC__ vs __HIPCC__: project gates kernels/attribute macros on `__CUDACC__`
  (hipcc does not define it). Do NOT `#define __CUDACC__` -- rocThrust keys its
  backend on it and would pick the CUDA backend (missing CUB header). Instead
  extend each guard to `defined(__CUDACC__) || defined(__HIPCC__)` (Macros.hpp,
  CUDAArray-Impl.hpp, CUDAAlgorithms.hpp). Also force `-DTHRUST_DEVICE_SYSTEM=5`
  (HIP) belt-and-suspenders.
- -Impl.hpp definitions omitted the `__host__ __device__` their declarations
  carry; nvcc merges, clang requires the match. Added CUBBYFLOW_CUDA_HOST_DEVICE
  to every shared definition in CUDAStdArray-Impl, CUDAArrayBase-Impl,
  CUDAArrayView-Impl, CUDASPHKernels2/3-Impl.
- HIP nodiscard: hipError_t and hipDeviceReset are nodiscard (cudaError_t /
  cudaDeviceReset are not). Bound the result to a typed local in
  _CUBBYFLOW_CUDA_CHECK and `static_cast<void>` the reset; one test discarded
  cudaDeviceSynchronize -> cast to void.
- HIP vector types provide arithmetic/compound/equality operators for floatN, so
  CUDAUtils.hpp's CUDA-side floatN operators are ambiguous -> guard them out with
  `#if !defined(__HIP__)`; kept the named helpers (Dot/Length/To*).
- clang -Werror flags nvcc tolerates: -Wno-class-memaccess is GNU-only (scope to
  C/CXX language); -Wno-reorder-ctor / -Wno-unused-private-field / -Wno-unused-
  variable must come AFTER -Werror (clang honours a later -Wno-* over -Werror),
  so appended as `$<$<COMPILE_LANGUAGE:HIP>:...>` at the end of
  DEFAULT_COMPILE_OPTIONS, not in CMAKE_HIP_FLAGS.
- cuda_runtime.h includes -> `#if defined(__HIP__) #include <Core/CUDA/cuda_to_hip.h>
  #else #include <cuda_runtime.h> #endif` (9 sites).
- CMake: USE_HIP option, enable_language(HIP), CMAKE_HIP_ARCHITECTURES default
  gfx90a, force-include the shim via CMAKE_HIP_FLAGS `-include`, mark the CUDA
  directory's .cu AND its .cpp (they touch device types/thrust) as LANGUAGE HIP.
  Tests/CUDATests and Examples/CUDASPHSim: same .cu->HIP marking; the example's
  source glob was CUDA-only -> now `USE_CUDA OR USE_HIP`. Python bindings stay
  excluded on GPU builds (USE_GPU).

### Build

```
cd projects/CubbyFlow/src
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DUSE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build build -j$(nproc)
```

`git submodule update --init --recursive` first. CMake wants clang directly for
HIP, NOT the hipcc wrapper (CMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++).

### Validation (gfx90a, real GPU)

- CUDATests: 35/35 cases, 3168/3168 assertions PASS (CUDA array/vector/stdarray,
  particle system data, particle system solver, point hash grid searcher; the
  hash-grid test cross-checks Keys/Start/End/SortedIndices and nearby-point
  callbacks against the CPU searcher).
- UnitTests (CPU regression): 722/722 PASS.
- CUDASPHSim example: runs the full GPU pipeline end-to-end (512 particles), all
  kernels execute, densities verified sane (~350 vs target 1000).
- WCSPH solver with a container set: 5 frames on GPU, all positions finite,
  particles settle to the floor (y-range [0, 0.205]) -- confirms neighbor search,
  density, EOS pressure, viscosity, integration, and boundary collision are all
  numerically correct on ROCm/gfx90a.

### Known non-issue: CUDASPHSim x,y = FLT_MAX in output

The shipped CUDASPHSim example never calls SetContainer(), so the solver's
m_container is the default-empty BoundingBox3F (lowerCorner=+FLT_MAX,
upperCorner=-FLT_MAX, from BoundingBox::Reset). The integration kernels clamp
x.x/x.y to [lower, upper]; with the empty box every finite coordinate is
`< lowerCorner` so it gets set to +FLT_MAX. This is pure CPU-side float math in
unmodified upstream code, identical on CUDA and HIP (the solver .cu files and
Geometry/BoundingBox are untouched by the port) -- NOT a port defect, an upstream
example-config detail. PCISPH's integration clamps only x,y (no z), so z shows
correct free-fall while x,y saturate; setting a container makes all axes finite
and physical (verified above). Not deferred/blocking.

### Files changed

Compat header: Includes/Core/CUDA/cuda_to_hip.h (new).
Host/device overload restructure: CUDAArrayBase.hpp, CUDAArrayBase-Impl.hpp,
CUDAStdVector.hpp, CUDAStdVector-Impl.hpp.
Attribute matching: CUDAStdArray-Impl.hpp, CUDAArrayView-Impl.hpp,
CUDASPHKernels2-Impl.hpp, CUDASPHKernels3-Impl.hpp.
Macros/guards: Includes/Core/Utils/Macros.hpp, CUDAAlgorithms.hpp,
CUDAArray-Impl.hpp, CUDAUtils.hpp, and the 9 cuda_runtime.h include sites.
CMake: CMakeLists.txt, Sources/Core/CMakeLists.txt, Tests/CUDATests/CMakeLists.txt,
Examples/CUDASPHSim/CMakeLists.txt, Builds/CMake/CompileOptions.cmake.
Test cast: Tests/CUDATests/CUDAArray2Tests.cu.

## Validation 2026-06-12 (linux-gfx90a, validator)

Platform: linux-gfx90a (AMD Instinct MI250X, gfx90a). HIP_VISIBLE_DEVICES=0,1.
Fork HEAD: 83ee5063a0 ([ROCm] Add AMD ROCm/HIP support for the CUDA SPH solvers).
Source tree clean (no uncommitted tracked files).

### Build

```
cd projects/CubbyFlow/src
git submodule update --init --recursive
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DUSE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build build -j$(nproc)
```

Build: PASS (all targets built cleanly, 100%).

### GPU tests

```
./build/bin/CUDATests
```

Result: 35/35 test cases, 3168/3168 assertions PASS.

```
./build/bin/CUDASPHSim -f 5
```

Result: 5 frames written, 13824 particles, no crash (GPU end-to-end PASS).

### CPU regression tests

```
./build/bin/UnitTests
```

Result: 722/722 PASS (no non-GPU regression).

### CUDA no-regression gate

Compiled the CUDA path (`USE_CUDA=ON`) with nvcc 12.8 from
/opt/conda/envs/cuda-12.8 and host gcc 13, `-DCMAKE_CUDA_ARCHITECTURES=80`.
Required adding `/opt/conda/envs/cuda-12.8/nvvm/bin` to PATH for `cicc`.
Build: PASS (warnings only, no errors). No type aliases or deleted code caused
CUDA regressions; the port's `#if defined(__HIP__)` guards are cleanly
CUDA-inert.

### Verdict: PASS -> completed

## Review 2026-06-12 (linux-gfx90a, reviewer)

review-passed. Read-only review of the moat-port branch (HEAD 83ee5063 vs base
5b786fee61) with the /pr-review skill, ROCm-fault-class aware. No blocking
problems found; no changes requested.

Non-blocking observation (not a defect, recorded for completeness): under
`#if defined(__HIP__) || defined(__CUDA_ARCH__)` the CUDAStdVector device
`operator[]` declaration (CUDAStdVector.hpp) and definition
(CUDAStdVector-Impl.hpp) gain an explicit `__device__` that the base lacked
(base was unannotated, body calls `__device__ At`). This is a strict
generalization: the block is only visible in nvcc's device pass, so it makes
the existing device-context-only function explicit rather than changing CUDA
numerics or runtime behavior. Acceptable under the additive-and-guarded
"strict generalization" clause; flagged only so a future CUDA-path diff review
knows it is intentional.

Verified: Strategy A correct for a pure-CMake project; single compat header
(cuda_to_hip.h) is a no-op on NVIDIA (guarded by CUBBYFLOW_USE_CUDA && __HIP__,
and CUBBYFLOW_USE_CUDA is defined on both backends). CUDA path preserved
byte-identical via `#elif defined(__CUDA_ARCH__)` / `#else` in CUDAArrayBase.hpp
and the StdVector headers. No fault-class hazards: no warp intrinsics, no
hardcoded 32/warpSize, no atomics, no __shared__, no textures/surfaces, no
streams/events -- kernels are warp-size-agnostic 1D decomposition, so wave64 is
safe and a future wave32 follower needs no per-arch delta. No kernel body logic
changed (only attribute/include edits plus one test `static_cast<void>`).
`.cu` marked LANGUAGE HIP (not renamed); CUDATests main.cpp stays host C++
(touches no device types). Build gates HIP behind USE_HIP (default OFF),
enable_language(HIP), arch default gfx90a not hardcoded over
-DCMAKE_HIP_ARCHITECTURES. THRUST_DEVICE_SYSTEM=5 pins rocThrust HIP backend;
__CUDACC__ correctly NOT defined. __align__ is provided by HIP runtime header.
Commit hygiene clean: `[ROCm]` title 56 chars, names Claude, Test Plan present,
no noreply trailer, the author's own public account, no MOAT jargon in the diff, no
AMD-internal account references. GPU validation already recorded (CUDATests
35/35, UnitTests 722/722, WCSPH end-to-end) -- the validator stage re-runs it.

## Validation 2026-06-12 (linux-gfx1100, validator)

Platform: linux-gfx1100 (AMD Radeon Pro W7800, gfx1100, RDNA3). HIP_VISIBLE_DEVICES=0.
Fork HEAD: 83ee5063a0 ([ROCm] Add AMD ROCm/HIP support for the CUDA SPH solvers).
Source tree clean (no uncommitted tracked files).

### Build

```
cd projects/CubbyFlow/src
git submodule update --init --recursive
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DUSE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build build -j$(nproc)
```

Build: PASS (all targets built cleanly).

### GPU tests

```
HIP_VISIBLE_DEVICES=0 ./build/bin/CUDATests
```

Result: 35/35 test cases, 3168/3168 assertions PASS.

```
HIP_VISIBLE_DEVICES=0 ./build/bin/CUDASPHSim -f 5
```

Result: 5 frames written, 13824 particles, no crash (GPU end-to-end PASS).

### CPU regression tests

```
HIP_VISIBLE_DEVICES=0 ./build/bin/UnitTests
```

Result: 722/722 PASS (no non-GPU regression).

### Verdict: PASS -> completed

## Validation 2026-06-12 (windows-gfx1201, RX 9070 XT, RDNA4)

Platform: windows-gfx1201 (AMD Radeon RX 9070 XT, gfx1201, RDNA4).
HIP_VISIBLE_DEVICES=1 (gfx1101 HARD-WEDGED at device 0; always pin =1 for gfx1201).
Fork HEAD: 3700598eff ([ROCm] Suppress -Wnontrivial-memcall on Windows+Clang).
Source tree clean (no uncommitted tracked files).
Toolchain: TheRock clang 23.0.0 (all-clang, MSVC-ABI target), Ninja.

### Windows build fix

Clang on Windows fires -Werror,-Wnontrivial-memcall on memset/memcpy calls in
the bundled Flatbuffers-generated header (pre-existing upstream code, not the HIP
port). Added a Clang+WIN32-guarded -Wno-nontrivial-memcall in CompileOptions.cmake.
This change is unreachable on Linux (WIN32 is false there), so Linux device code
is byte-identical to the gfx90a/gfx1100 validated state.
Committed as a new commit on top of the HIP port commit (3700598eff).

### Build

```
ROCM=B:/develop/TheRock/external-builds/pytorch/.venv/Lib/site-packages/_rocm_sdk_devel
cd projects/CubbyFlow/src
git submodule update --init --recursive
cmake -B build -S . -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DCMAKE_HIP_COMPILER=${ROCM}/lib/llvm/bin/clang++.exe \
  -DCMAKE_CXX_COMPILER=${ROCM}/lib/llvm/bin/clang++.exe \
  -DCMAKE_C_COMPILER=${ROCM}/lib/llvm/bin/clang.exe \
  -DCMAKE_PREFIX_PATH=${ROCM} \
  -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build build --target CubbyFlow CUDATests UnitTests CUDASPHSim -j64
```

Copy TheRock runtime DLLs into build/bin/ to override System32's Adrenalin amdhip64:
  amdhip64_7.dll, amd_comgr.dll, rocm_kpack.dll, hiprtc0714.dll, hiprtc-builtins0714.dll
from _rocm_sdk_core/bin.

Build: PASS (334 targets, all built cleanly).

### GPU tests

```
HIP_VISIBLE_DEVICES=1 ./build/bin/CUDATests.exe
```

Result: 35/35 test cases, 3168/3168 assertions PASS.

```
HIP_VISIBLE_DEVICES=1 ./build/bin/CUDASPHSim.exe -f 5
```

Result: 5 frames written, 13824 particles, no crash (GPU end-to-end PASS).

### CPU regression tests

```
./build/bin/UnitTests.exe
```

Result: 722/722 PASS (no non-GPU regression).

### Verdict: PASS -> completed

### Linux revalidation note

The Windows-only CompileOptions.cmake fix advances fork HEAD from 83ee5063 to
3700598eff, flipping linux-gfx90a and linux-gfx1100 to revalidate. The new code
is guarded by WIN32, making the Linux device code byte-identical. Linux validators
should binary-equiv carry-forward (codeobj_diff IDENTICAL -> carry-forward).

## Validation 2026-06-19 (windows-gfx1101, Radeon PRO V710, RDNA3)

Platform: windows-gfx1101 (AMD Radeon PRO V710, gfx1101, RDNA3).
HIP_VISIBLE_DEVICES=1 (verified: hipInfo reports AMD Radeon PRO V710 at mask 1).
Fork HEAD: 9c901552588ecba6bf28d609a3e07aee1689f90e ([ROCm] Sync after the second resize-with-fill in CUDAArray2 test).
Source tree clean (no uncommitted tracked files).
Toolchain: TheRock clang 23.0.0 (all-clang, MSVC-ABI target), Ninja.

### Build

Used a fresh build_gfx1101/ directory (separate from the existing gfx1201 build/).

```
ROCM=B:/develop/TheRock/external-builds/pytorch/.venv/Lib/site-packages/_rocm_sdk_devel
cmake -B build_gfx1101 -S . -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1101 \
  -DCMAKE_HIP_COMPILER=${ROCM}/lib/llvm/bin/clang++.exe \
  -DCMAKE_CXX_COMPILER=${ROCM}/lib/llvm/bin/clang++.exe \
  -DCMAKE_C_COMPILER=${ROCM}/lib/llvm/bin/clang.exe \
  -DCMAKE_PREFIX_PATH=${ROCM} \
  -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build build_gfx1101 --target CubbyFlow CUDATests UnitTests CUDASPHSim -j64
```

Copy TheRock runtime DLLs into build_gfx1101/bin/ to override System32's Adrenalin amdhip64:
  amdhip64_7.dll, amd_comgr.dll, rocm_kpack.dll, hiprtc0714.dll, hiprtc-builtins0714.dll
from _rocm_sdk_core/bin.

Build: PASS (334/334 targets, all built cleanly).

### GPU tests

```
HIP_VISIBLE_DEVICES=1 ./build_gfx1101/bin/CUDATests.exe
```

Result: 35/35 test cases, 3170/3170 assertions PASS.
(3170 vs 3168 on gfx1201: the head commit 9c90155 adds a cudaDeviceSynchronize assertion, consistent with carry-forward note.)

```
HIP_VISIBLE_DEVICES=1 ./build_gfx1101/bin/CUDASPHSim.exe -f 5
```

Result: 5 frames written, 13824 particles, no crash (GPU end-to-end PASS).

### CPU regression tests

```
./build_gfx1101/bin/UnitTests.exe
```

Result: 722/722 PASS (no non-GPU regression).

### Verdict: PASS -> completed

## Fix round 2026-08-20 (linux-gfx1100, porter): merge upstream main

PR #145 is OPEN and was `CONFLICTING` / `mergeStateStatus: DIRTY`. Upstream moved
far ahead of the PR base (~422 files): C++17 -> C++23 project-wide, vendored git
submodules under `Libraries/` replaced by a vcpkg manifest (`vcpkg.json` +
`vcpkg-configuration.json` with a `Libraries` overlay port for cnpy), a rewritten
README/ARCHITECTURE.md, and a new `CUBBYFLOW_REQUIRES` concepts macro in
`Includes/Core/Utils/Macros.hpp`.

Thread traffic on #145 is bots only -- no maintainer comment. coderabbitai posted
a review-stack comment and eventually approved; codacy-production reports "Not up
to standards" with 9 medium ErrorProne issues (Codacy's own static analysis on the
merged diff, not a maintainer request). Not chased in this round.

### Staged on moat-fix-145 (branched from published tip 62f4604c)

- `e506244969` `[ROCm] Merge upstream main into the AMD/HIP branch`
  (merge of `upstream/main` 8f774f6a4f)
- `2c51f93ecd` `[ROCm] Correct the AMD GPU docs and a stale build comment`

### The one conflict

Root `CMakeLists.txt`. Upstream deleted `add_subdirectory(Libraries/pybind11)`
(pybind11 now comes from `find_package(pybind11 CONFIG REQUIRED)` via vcpkg) right
next to the block the port edits. Resolution = upstream's new structure with the
port delta reapplied verbatim: the `USE_HIP` option + `enable_language(HIP)` block,
`USE_CUDA OR USE_HIP` on Tests/CUDATests and Examples/CUDASPHSim, and
`NOT (USE_CUDA OR USE_HIP)` on the Python bindings. Verified by diffing the
resolution against `upstream/main:CMakeLists.txt` -- the only delta is the port's.

### Auto-merged seams, verified by hand

- `Builds/CMake/CompileOptions.cmake`: upstream's `CXX_STANDARD 23` /
  `CXX_STANDARD_REQUIRED ON` and its removal of `-std=c++1z` sit next to the port's
  HIP-only warning suppressions; those stay `$<$<COMPILE_LANGUAGE:HIP>:...>`-scoped.
- `Sources/Core/CMakeLists.txt`: upstream's tinyobjloader/flatbuffers wiring merged
  with the port's `USE_HIP` glob that marks `CUDA/*.cu` and `CUDA/*.cpp` `LANGUAGE HIP`.
- `Tests/CUDATests/CMakeLists.txt`: upstream's doctest linkage plus the port's
  `LANGUAGE HIP` marking, both present.
- `Includes/Core/Utils/Macros.hpp`: upstream's `CUBBYFLOW_REQUIRES` and the port's
  `__HIPCC__` additions to the host/device and alignment guards, both present.
- `Includes/Core/CUDA/CUDAPointHashGridSearcher{2,3}.hpp`: upstream's member-init
  cleanups plus the port's include swap to the compatibility header (the
  copy/move members there are upstream's, not this branch's -- corrected per
  the 2026-08-20 review).

### C++23 and CUBBYFLOW_REQUIRES under HIP: no change needed

Anticipated hazard that did not materialize. `CUBBYFLOW_REQUIRES` is guarded
`#if !defined(__CUDACC__) && defined(__cpp_concepts) && __cpp_concepts >= 201907L`,
and `cuda_to_hip.h` deliberately does NOT define `__CUDACC__` (that would flip
rocThrust to its CUDA backend). So the `requires(...)` clauses DO reach hipcc.
They compile clean: CMake propagates `CXX_STANDARD 23` to the HIP language, HIP
TUs get `-std=c++23`, and ROCm 7.2 clang 22.0.0 accepts constrained templates in
device compilation. Verified in `build/compile_commands.json`:

```
/opt/rocm/llvm/bin/clang++ ... -std=c++23 --offload-arch=gfx1100 -Werror ...
```

The macro's guard was left exactly as upstream wrote it. Do not add `__HIPCC__` to
it -- that would silently disable concepts on the AMD path for no reason.

### Build procedure (UPDATED -- supersedes the pre-vcpkg recipe above)

`git submodule update --init --recursive` is obsolete; `.gitmodules` is gone.
A bootstrapped vcpkg checkout and `VCPKG_ROOT` are now required, and CMake
installs `vcpkg.json`'s dependencies during configure.

```
git clone https://github.com/microsoft/vcpkg.git ~/vcpkg
~/vcpkg/bootstrap-vcpkg.sh -disableMetrics
sudo apt-get install -y autoconf autoconf-archive automake libtool pkg-config \
    python3-dev zip unzip curl
export VCPKG_ROOT=~/vcpkg

cd projects/CubbyFlow/src
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DUSE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build build -j$(nproc)
```

`autoconf-archive` is REQUIRED and is not in the project's documented apt list:
vcpkg pulls python3 (for pybind11), whose libb2 dependency fails `autoreconf` with
`BUILD_FAILED` without it. First configure ~137 s (vcpkg builds python3, pybind11,
gtest, benchmark, doctest, flatbuffers 1.7.1, pystring, tinyobjloader[double],
cnpy from the overlay port); afterwards it is cached.

TBB is not installed on this host, so CMake falls back to
`-DCUBBYFLOW_TASKING_OPENMP` (OpenMP 4.5). Not a port concern; the same fallback
applies to the CUDA path.

CMake still wants clang directly for HIP, NOT the hipcc wrapper
(`-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++`).

### Build result (linux-gfx1100, Radeon Pro W7800, ROCm 7.2.3, clang 22.0.0)

PASS. All 15 binaries built. Zero errors AND zero warnings under `-Werror` --
none of the port's HIP warning suppressions became stale, and the C++23 move
introduced no new hipcc diagnostics.

### GPU tests at the staging tip 2c51f93ecd

```
HIP_VISIBLE_DEVICES=0 ./build/bin/CUDATests
```

35/35 test cases, 3170/3170 assertions PASS.

```
cd <scratch>; HIP_VISIBLE_DEVICES=0 <src>/build/bin/CUDASPHSim -f 5
```

5 frames written, 13824 particles, exit 0 (GPU end-to-end PASS). Matches the
2026-06-12 gfx1100 validation exactly.

### CPU regression tests

```
HIP_VISIBLE_DEVICES=0 ./build/bin/UnitTests
```

814/814 PASS in 168 suites. (Was 722 before the merge; upstream added tests --
MPM system data / SnowMPMSolver among them. No failures.)

### CUDA no-regression gate

nvcc 12.8 from /opt/conda/envs/cuda-12.8, host gcc 13, `CMAKE_CUDA_ARCHITECTURES=80`.
The conda toolkit does not have the legacy-FindCUDA layout, so
`CUDA_TOOLKIT_ROOT_DIR` must point at the `targets/x86_64-linux` subtree or
`find_package(CUDA)` reports `missing: CUDA_INCLUDE_DIRS` and silently turns
`USE_CUDA` back OFF (configure still succeeds -- check the `Using CUDA:` line):

```
export VCPKG_ROOT=~/vcpkg
export PATH=/opt/conda/envs/cuda-12.8/bin:/opt/conda/envs/cuda-12.8/nvvm/bin:$PATH
cmake -B build-cuda -S . -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCUDA_TOOLKIT_ROOT_DIR=/opt/conda/envs/cuda-12.8/targets/x86_64-linux \
  -DCUDA_TOOLKIT_INCLUDE=/opt/conda/envs/cuda-12.8/targets/x86_64-linux/include \
  -DCUDA_CUDART_LIBRARY=/opt/conda/envs/cuda-12.8/lib/libcudart.so \
  -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build build-cuda -j32 --target CubbyFlow
cmake --build build-cuda -j32 --target CUDATests CUDASPHSim
```

Build: PASS, no errors. The port's `#if defined(__HIP__)` guards remain
CUDA-inert across upstream's C++23 move. No GPU run (no NVIDIA GPU on this host).

### Follow-up commit 2c51f93ecd: three text-only corrections

1. `Documents/Install.md` still claimed `CMAKE_HIP_ARCHITECTURES` "defaults to
   gfx90a". Commit 62f4604c removed that default in favor of CMake's host-GPU
   detection and did not update the doc. Fixed.
2. Upstream's new README carries a Quick Start whose prerequisite list names a
   CUDA toolkit for the optional GPU backend. Added the parallel one-line ROCm
   prerequisite there. Deliberately NOT a build block: the README defers the
   step-by-step GPU build to `Documents/Install.md`, which already has the
   `USE_HIP` section.
3. The comment above the Thrust backend pin in `CMakeLists.txt` claimed the compat
   header defines `__CUDACC__`. It does not (and `cuda_to_hip.h`'s own comment
   explains why it must not). Reworded without the false premise; the pin stays.

### jargon.py

`--port CubbyFlow` clean. `--commits moat-port..moat-fix-145` clean.
`--diff moat-port..moat-fix-145` reports 2 hits, BOTH false positives: the strings
`MOaT` and `OsrB` occur inside the base64 payload of `Medias/Logos/Logo.svg`,
added by upstream commit a1b680f3de ("docs: update project logo", Chris Ohk). Not
our text. A diff-range jargon scan over a merge sees all of upstream's delta;
check `--commits` and `--port` for our own text.

### NOT DONE -- push is blocked on a token scope

The merge carries upstream's `.github/workflows/*` changes and this host's gh
token lacks the `workflow` scope, so pushing `moat-fix-145` is known-blocked.
The branch is committed LOCALLY at `2c51f93ecd` and is unpushed; `head_sha`
therefore still reads 62f4604c and `advance-head` was deliberately NOT run.

Remaining steps, in order, after `gh auth refresh -s workflow`:

1. `git -C projects/CubbyFlow/src push origin moat-fix-145`
2. `python3 utils/moatlib.py advance-head CubbyFlow 2c51f93ecd...` (full sha
   `2c51f93ecdda50b320c2190f723ef26dd02d008e`) -- flips the four completed
   platforms to `revalidate`
3. delta review of the round
4. revalidation on the required gates (wave64, wave32, windows)
5. fix review PR (`upstream.py --fix-review`), person approves, then
   `upstream.py --merge-fix --apply`

## Review 2026-08-20 (linux-gfx1100, reviewer): fix round delta

changes-requested. Scope: `moat-port..moat-fix-145` (e506244969 merge of
upstream/main 8f774f6a4f, 2c51f93ecd text corrections), reviewed locally with
the /pr-review skill. Both problems are in upstream-visible TEXT, both are
cheap to fix now because the branch is still unpushed, and both become frozen
once `moat-port` is fast-forwarded into PR #145.

### 1. Merge commit body claims a change this branch never made

`e506244969` body, last "seams worth calling out" bullet:

> Includes/Core/CUDA/CUDAPointHashGridSearcher{2,3}.hpp: main's
> member-initializer cleanups landed alongside the explicit copy/move members
> this branch added.

This branch added no copy/move members to those files. Its entire delta there,
then and now, is the `cuda_runtime.h` -> `cuda_to_hip.h` include swap
(`Includes/Core/CUDA/CUDAPointHashGridSearcher2.hpp:19-23`,
`CUDAPointHashGridSearcher3.hpp:19-23`). The copy/move declarations at
`CUDAPointHashGridSearcher2.hpp:115-129` are upstream's and predate the port
(present at 5b786fee61). Checks: `git diff 5b786fee61...moat-port` and
`git diff upstream/main...moat-fix-145` on both files show only the include
hunk, and `git diff upstream/main...moat-fix-145 | grep '^+.*= \(default\|delete\)'`
is empty for the whole branch. Upstream's delta on those files is default
member initializers only (`m_gridSpacing = 1.0f`, `make_uint2(1, 1)`,
`uint1 m_dummy{}`).

Fix: drop or correct that bullet (the honest version is "main's member-
initializer cleanups landed next to this branch's include swap"), and fix the
matching sentence in this file's "Auto-merged seams, verified by hand" list
(notes.md, `## Fix round 2026-08-20`).

### 2. The replacement Thrust-pin comment names the wrong trigger

`CMakeLists.txt:88-90` (the comment 2c51f93ecd rewrote):

```
# rocThrust auto-detects its backend, and a build that defines
# CUBBYFLOW_USE_CUDA can end up on its CUDA backend, which then includes a
# CUDA-only CUB header. Pin Thrust to its HIP backend explicitly.
```

rocThrust never inspects `CUBBYFLOW_USE_CUDA`. It picks its backend in
`thrust/detail/config/compiler.h:111` (`#if defined(__CUDACC__) ... NVCC`) and
`thrust/detail/config/device_system.h:29-36` (HIP when the device compiler is
HIP, CUDA otherwise, i.e. also for a plain g++ TU). The old comment was wrong
about the shim defining `__CUDACC__`; the replacement swaps that for a
different non-mechanism, in a commit whose whole point was comment accuracy.

For the record, in this tree the pin is purely defensive: every TU that reaches
a thrust header (`Sources/Core/CUDA/*.cu`, `CUDAPointHashGridSearcher{2,3}-Impl.hpp`
via `Sources/Core/CUDA/*.cpp`) is compiled clang + `__HIP__`, and the three
non-HIP TUs under the CUDA directories (`Tests/CUDATests/main.cpp`,
`Examples/CUDASPHSim/{main,SPHSimExample}.cpp`) include no thrust.

Fix: state the real trigger, e.g. "rocThrust selects its backend from the
compiler it sees (`__CUDACC__`, else the host compiler); pin it to HIP so any
translation unit that reaches a thrust header cannot land on the CUDA backend
and its CUDA-only CUB header."

### Verified clean (no action)

Merge fidelity: `git merge-base upstream/main moat-fix-145` == `upstream/main`
(8f774f6a4f) and `git diff upstream/main...moat-fix-145 --name-status` is 28 M
plus `A Includes/Core/CUDA/cuda_to_hip.h` -- no upstream file lost, nothing
extra added, no conflict markers anywhere in tracked files. Diffing that delta
against the pre-merge `git diff 5b786fee61...moat-port` leaves exactly four
content differences: the reworded Thrust comment, the Install.md gfx90a
sentence, the new README line, and upstream's removal of
`add_subdirectory(Libraries/pybind11)` from the block the port conditions. The
root CMakeLists resolution is upstream's structure with only the port's
`USE_HIP` / `USE_CUDA OR USE_HIP` / `NOT (USE_CUDA OR USE_HIP)` deltas.

`CUBBYFLOW_REQUIRES` left untouched is the right call, and the reasoning holds:
`cuda_to_hip.h` defines `__CUDA_ARCH__` in the device pass but never
`__CUDACC__` (cuda_to_hip.h:18-33), so `Macros.hpp:85` is live under hipcc;
HIP TUs really do get `-std=c++23` (`build/compile_commands.json`, all 35 HIP
entries carry `-std=c++23 --offload-arch=gfx1100 -Werror`); and the only
`CUBBYFLOW_REQUIRES` users are the CPU searchers
(`Includes/Core/Searcher/Point*.hpp`), where the clauses disambiguate
`Serialize`/`Deserialize` overloads that already differ in parameter type -- no
header depends on the macro being empty for device correctness. Same shape at
`Includes/Core/Utils/Parallel.hpp:226,249` and `Parallel-Impl.hpp:522,536`,
which upstream added in this merge: `#ifdef __CUDACC__` selects an
unconstrained template, so the HIP build takes the `std::random_access_iterator`
branch, consistently in every TU of a HIP build (only the nvcc build is
internally split, which is upstream's own property).

Install.md correction is accurate: with `CMAKE_HIP_ARCHITECTURES` unset, CMake
runs `rocm_agent_enumerator` and fatal-errors if it finds nothing
(`CMakeDetermineHIPCompiler.cmake:296-334`); confirmed with a throwaway
`enable_language(HIP)` project, which reported `HIP arch: gfx1100;...` and
picked `/opt/rocm/lib/llvm/bin/clang++` unaided.

Evidence reproduced on this host at the staging tip: `./build/bin/CUDATests`
35/35 cases, 3170/3170 assertions; `./build/bin/UnitTests` 814/814 in 168
suites. The nvcc gate did not fail open -- `build-cuda/CMakeCache.txt` has
`USE_CUDA:BOOL=ON`, `CUDA_VERSION:STRING=12.8`,
`CUDA_NVCC_EXECUTABLE=/opt/conda/envs/cuda-12.8/targets/x86_64-linux/bin/nvcc`,
and `*_generated_*.cu.o` objects exist for CubbyFlow, CUDATests and CUDASPHSim.

Fault classes: no warp intrinsics, `warpSize`, hardcoded 32, `__shared__`,
atomics or `__syncthreads` anywhere under `Sources/Core/CUDA`,
`Includes/Core/CUDA`, `Tests/CUDATests`, `Examples/CUDASPHSim`; kernels remain
1D `blockIdx.x * blockDim.x + threadIdx.x`, so wave32/wave64 are equivalent.
Upstream's delta to the CUDA-adjacent sources is `std::make_shared` cleanups
and doctest include/link changes, and it added no new `.cu` files, so the
unchanged 35-case count is expected rather than a silently excluded test file.
Both source globs still enumerate the same set on the HIP and CUDA paths
(`Sources/Core/CMakeLists.txt:16-33`, `Tests/CUDATests/CMakeLists.txt:5-18`).

jargon: `--commits moat-port..moat-fix-145` clean; `--diff` reports `MOaT` and
`OsrB`, both confirmed inside the base64 payload of `Medias/Logos/Logo.svg`
(`git grep -l` on the branch finds them in that file only, and the file is
byte-identical to upstream). `--port CubbyFlow` cannot run from a worktree
without the clone; run it from /var/lib/jenkins/moat.

Commit hygiene: both titles `[ROCm]`-prefixed and under 72 chars (52 and 49),
both bodies disclose AI assistance and carry a Test Plan in fenced blocks, no
`Co-Authored-By`, no AMD-internal account references.

Skill lessons on this branch are accurate and generalizable: the
`!defined(__CUDACC__)` inversion entry in `fault-classes.md` matches
rocThrust's real backend keying and this build's `-std=c++23` HIP lines, and
both `validation.md` entries (legacy FindCUDA failing open on a conda toolkit,
`autoconf-archive` for a vcpkg manifest) match what the cache and build here
show.

### Bookkeeping, not a defect

`head_sha` still reads 62f4604c because the push is blocked, so `fix-ready`
correctly answers `no-delta ... nothing is staged` and no fix review PR can be
opened prematurely. After the push, `advance-head 2c51f93ecdda50b320c2190f723ef26dd02d008e`
is still required before revalidation; this review is recorded against the
staging tip, not against what status.json currently names.

## Porter response to Review 2026-08-20

Both findings fixed by recreating the two local-only commits (branch had
never been pushed; trees otherwise identical):
- Merge commit is now 40927ee55b: the seam bullet for
  CUDAPointHashGridSearcher{2,3}.hpp says "this branch's include swap to the
  compatibility header" -- the copy/move members are upstream's. The same
  correction is applied to the seam list above.
- Tip is now 29bac0b9b1: the Thrust-pin comment in CMakeLists.txt names the
  real mechanism (rocThrust keys on compiler detection, never project macros;
  every Thrust-reaching TU compiles as HIP, so the pin is defensive), and the
  commit body describes the comment it actually installs. Only the comment
  changed vs the previous tip (git diff 2c51f93e..29bac0b9b1 = 1 file,
  comment-only), so build/test evidence carries: comment text cannot affect
  compilation.
After gh auth refresh: push moat-fix-145, advance-head CubbyFlow
29bac0b9b1a..., then revalidation and the fix-review PR.

## Review 2026-08-20 (linux-gfx1100, reviewer): re-review of the fix round

review-passed at `29bac0b9b1e8981d9921446829f9c0df1b97f2fe`. Both findings from
the review above are fixed and nothing else moved. No new problems.

Scope check first: `git rev-parse 40927ee55b^{tree}` equals
`git rev-parse e5062449^{tree}` (7514c67ec5) and the recreated merge carries the
same two parents (62f4604c, 8f774f6a4f), so the merge commit changed by message
only. `git diff 2c51f93e..29bac0b9b1` is one file, four comment lines in
`CMakeLists.txt:88-91`. `git ls-remote origin moat-fix-145` is empty, so nothing
published was rewritten. The earlier verification of merge fidelity, the
`CUBBYFLOW_REQUIRES` judgment, the fault-class sweep, and the reproduced test
evidence (CUDATests 35/35 3170 assertions, UnitTests 814/814, nvcc gate with
real `*_generated_*.cu.o` objects) therefore carry unchanged.

Finding 1: the merge body bullet now reads "main's member-initializer cleanups
landed alongside this branch's include swap to the compatibility header", which
is what the code shows -- the branch's whole delta in those files is
`CUDAPointHashGridSearcher2.hpp:19-23` / `CUDAPointHashGridSearcher3.hpp:19-23`,
and the copy/move declarations at `CUDAPointHashGridSearcher2.hpp:115-129` are
upstream's. The seam list in this file is corrected to match.

Finding 2: the installed comment at `CMakeLists.txt:88-91` now reads "rocThrust
picks its backend from compiler detection (`__CUDACC__` under nvcc, the host
compiler otherwise), never from this project's macros. Every Thrust-reaching
source here compiles as HIP, so this pin is defensive: it keeps the backend
explicit rather than inferred." Both claims check out against
`thrust/detail/config/compiler.h:111` (NVCC when `__CUDACC__`/`_NVHPC_CUDA`,
else the host-compiler chain, with clang splitting on `__CUDA__`/`__HIP__`) and
`device_system.h:29-36` (HIP device compiler -> HIP, clang -> CPP, else CUDA),
and against this tree, where every thrust includer (`Sources/Core/CUDA/*.cu`,
`CUDAPointHashGridSearcher{2,3}-Impl.hpp` reached from `Sources/Core/CUDA/*.cpp`)
is marked LANGUAGE HIP and the three non-HIP TUs in the CUDA directories include
no thrust. The tip commit body describes the comment it installs.

Hygiene rechecked at the new tip: titles `[ROCm]`-prefixed at 57 and 50 chars,
both bodies disclose AI assistance and carry a Test Plan, no `Co-Authored-By`;
`jargon.py --commits moat-port..moat-fix-145` clean and `--diff` still reports
only the two `Medias/Logos/Logo.svg` base64 strings adjudicated above; the fork
clone has no modified tracked files (untracked `build-cuda/` and two test logs
only).

Bookkeeping unchanged: `head_sha` still names 62f4604c while the push waits on
the token scope, so `fix-ready` answers `no-delta` and no fix review PR can open
early. After the push, `advance-head 29bac0b9b1e8981d9921446829f9c0df1b97f2fe`
is required before revalidation on wave64/wave32/windows.

## Revalidation linux-gfx1100 2026-08-20 (fix round, tip 29bac0b9b1)

Full real-GPU revalidation at `29bac0b9b1e8981d9921446829f9c0df1b97f2fe`
(`moat-fix-145`, Radeon Pro W7800, ROCm 7.2.3, clang 22.0.0). Fork clone
verified at that exact commit, no modified tracked files (untracked
`build-cuda/`, `UnitTests.log`, `cuda_tests.log` only). Ran the real tests at
the tip rather than carrying forward, since they are fast; the earlier
reviewer note that `git diff 2c51f93e..29bac0b9b1` is comment-only in
`CMakeLists.txt` is corroborated by the rebuild doing zero recompilation
(every target reported "Built target X" with no compile lines).

Build (`export VCPKG_ROOT=/var/lib/jenkins/vcpkg`):

```
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DUSE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build build -j$(nproc)
```

PASS, all 15 targets built, no compile invocations needed (incremental,
object files unaffected by the comment-only change), consistent with zero
errors/warnings recorded for this tree in the fix-round build above.

GPU tests:

```
HIP_VISIBLE_DEVICES=0 ./build/bin/CUDATests
```

35/35 test cases, 3170/3170 assertions PASS.

```
HIP_VISIBLE_DEVICES=0 ./build/bin/UnitTests
```

814/814 PASS in 168 suites.

```
HIP_VISIBLE_DEVICES=0 <src>/build/bin/CUDASPHSim -f 5
```

5 frames written, 13824 particles, exit 0. All three counts match the
fix-round evidence recorded above exactly.

CUDA no-regression gate: re-ran at this head_sha too (previously recorded
only at `2c51f93ecd`), using the existing `build-cuda/` tree and the same
recipe as above (`CMAKE_CUDA_ARCHITECTURES=80`, nvcc 12.8 from
`/opt/conda/envs/cuda-12.8`). PASS, `CubbyFlow`, `CUDATests`, `CUDASPHSim`
all build cleanly. Note: this project's own CMake picks
`-gencode;arch=compute_75,code=sm_75` for the actual nvcc invocation
regardless of the `-D` pin (legacy `FindCUDA` path, not
`CMAKE_CUDA_ARCHITECTURES`-driven); sm_75 is a real modern architecture
(Turing) with native `atomicAdd(double*)`, so this is not the "arch pin did
not take, silently degraded to an ancient arch" fingerprint -- just a
different fixed target than requested, and irrelevant to a compile-only
passthrough check. No NVIDIA GPU on this host, no runtime claim made.

`python3 utils/jargon.py --port CubbyFlow` (run from `/var/lib/jenkins/moat`,
not the worktree) is clean. Documentation: `Documents/Install.md` already
carries the corrected HIP/ROCm build section (`USE_HIP=ON`,
`CMAKE_HIP_ARCHITECTURES`) reviewed in the fix round above; unchanged by this
revalidation.

Commands: `bash utils/timeit.sh CubbyFlow compile -- bash agent_space/build_hip.sh`,
`bash utils/timeit.sh CubbyFlow test -- bash agent_space/run_cudatests.sh`,
`bash utils/timeit.sh CubbyFlow test -- bash agent_space/run_unittests.sh`,
`bash utils/timeit.sh CubbyFlow test -- bash agent_space/run_sphsim.sh`,
`bash utils/timeit.sh CubbyFlow cuda-compile -- bash agent_space/build_cuda.sh`.
All exit 0. Result: PASS, `completed` at `29bac0b9b1e8981d9921446829f9c0df1b97f2fe`.

## Revalidation linux-gfx90a 2026-08-20 (fix round, tip 29bac0b9b1)

Platform: linux-gfx90a (AMD Instinct MI250X, gfx90a, ROCm 7.14 TheRock SDK via
conda env `py_3.12`, clang 23.0.0 -- `/opt/conda/envs/py_3.12/lib/python3.12/
site-packages/_rocm_sdk_devel`; this host has no `/opt/rocm`). HIP_VISIBLE_DEVICES=0
(4 GCDs present, all idle). `classify` returned `class=unknown
arch_independent=False (classification failed -> revalidate)`, so a full
rebuild + real-GPU run was required (not a carry-forward candidate).

No local fork clone existed on this host; cloned fresh
(`git clone --branch moat-fix-145 --single-branch
https://github.com/AMD-Ecosystem/CubbyFlow.git projects/CubbyFlow/src`,
plus `git fetch origin main:main` afterward for jargon.py's diff range).
`git rev-parse HEAD` = `29bac0b9b1e8981d9921446829f9c0df1b97f2fe`, matching
`head_sha` exactly. Installed the protect-fork pre-push hook
(`python3 utils/moatlib.py protect-fork CubbyFlow`). Tree clean throughout
(`git status --porcelain` empty; only untracked `build/`).

Bootstrapped a fresh vcpkg (this host had none): a `--depth 1` shallow clone
of vcpkg FAILS `cmake --build` at configure time (`vcpkg install failed`,
"vcpkg was cloned as a shallow repository... failed to git show
versions/baseline.json" for every manifest port) because vcpkg's versioned
baseline resolution needs full history, not just the tip tree. Full clone
(`git clone https://github.com/microsoft/vcpkg.git`, no `--depth`) plus
`./bootstrap-vcpkg.sh -disableMetrics` fixed it. Also needed `apt-get install
autoconf-archive` (matches the gfx1100 note; libtool/zip/unzip/curl were
already present on this host).

### Build

```
export ROCM=/opt/conda/envs/py_3.12/lib/python3.12/site-packages/_rocm_sdk_devel
export VCPKG_ROOT=/var/lib/jenkins/vcpkg
cd projects/CubbyFlow/src
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DUSE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=${ROCM}/lib/llvm/bin/clang++ \
  -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build build -j$(nproc)
```

PASS, 100%, all targets built cleanly (`bash utils/timeit.sh CubbyFlow
compile -- bash agent_space/cubbyflow_gfx90a_build.sh`).

### GPU tests

```
HIP_VISIBLE_DEVICES=0 ./build/bin/CUDATests
```

35/35 test cases, 3170/3170 assertions PASS -- exact match to the gfx1100
fix-round evidence.

```
HIP_VISIBLE_DEVICES=0 ./build/bin/CUDASPHSim -f 5
```

5 frames written, 13824 particles, exit 0 -- exact match.

### CPU regression tests

```
HIP_VISIBLE_DEVICES=0 ./build/bin/UnitTests
```

814/814 PASS in 168 suites -- exact match, no non-GPU regression.

### CUDA no-regression gate

Not re-run: already recorded PASS at this exact head_sha
(`29bac0b9b1e8981d9921446829f9c0df1b97f2fe`) in the linux-gfx1100
revalidation above (nvcc 12.8, `CMAKE_CUDA_ARCHITECTURES=80`, CubbyFlow/
CUDATests/CUDASPHSim all build cleanly). The gate is per-head_sha, not
per-platform.

### jargon / documentation

`python3 utils/jargon.py --port CubbyFlow` (from `/var/lib/jenkins/moat`,
after `git fetch origin main:main` in the fork clone so the diff range
resolves): clean. `Documents/Install.md:104-113` documents the ROCm/HIP
build (`USE_HIP=ON`, `CMAKE_HIP_ARCHITECTURES`) in the same section as the
CUDA build; unchanged by this revalidation.

### Verdict: PASS -> completed at `29bac0b9b1e8981d9921446829f9c0df1b97f2fe`

## Validation 2026-08-20 (windows-gfx1151, validator) -- FAILED at build

Platform: windows-gfx1151 (AMD Radeon 8060S, RDNA3.5 APU, 20 CUs, wave32),
Windows 11. Fix round tip 29bac0b9b1e8981d9921446829f9c0df1b97f2fe
(moat-fix-145). Fresh clone (no prior local checkout on this host):
`git clone --branch moat-fix-145 --single-branch
https://github.com/AMD-Ecosystem/CubbyFlow.git projects/CubbyFlow/src`.
`git rev-parse HEAD` matched head_sha exactly. protect-fork installed
(the upstream PR #145 is open; moat-port stays untouched throughout).
62f4604c834e0c25ec8f5a829fc1670db23d3cb0 (the sha windows-gfx1101/gfx1201
validated) still exists as the tip of moat-port on the fork (git ls-remote
confirms). Tree stayed clean (git status --porcelain only ever showed the
untracked build_gfx1151/); no fork source or build file was edited during
this session.

### Toolchain prerequisites fixed locally (validator-side only, no fork edits)

- D:/vcpkg was a shallow clone (git rev-list --count HEAD == 1); a manifest
  install fails at configure with "vcpkg was cloned as a shallow
  repository ... failed to git show versions/baseline.json" for every port
  (same fault class the linux-gfx90a validator hit and fixed the same way).
  Fixed with `git fetch --unshallow origin` (30161 commits after).
- CubbyFlow's CMakeLists.txt line 2 requires cmake_minimum_required(VERSION
  3.31.6); the system CMake (3.31.0, both the PATH one and vcpkg's own
  bundled tool) is below that floor. Used vcpkg's cached
  cmake-3.31.10-windows tool
  (C:/Users/jdaily/AppData/Local/vcpkg/downloads/tools/cmake-3.31.10-windows/...)
  explicitly for both configure and build.

### Attempt 1: all-clang-cl (CMAKE_C/CXX/HIP_COMPILER = clang-cl.exe)

Per the general Windows-ROCm house style (clang-cl as host compiler).
vcpkg install succeeded (22 min cold, this host's first CubbyFlow vcpkg
build). CMake configure failed at HIP language detection:

CMake Error at .../Windows-MSVC.cmake:69 (message):
  MSVC compiler version not detected properly:
Call Stack: .../Windows-Clang-HIP.cmake:1, CMakeHIPInformation.cmake:35,
  CMakeLists.txt:81 (enable_language)
CMake Error at .../CMakeDetermineCompilerABI.cmake:74 (try_compile):
  Failed to configure test project build system.
-- Configuring incomplete, errors occurred!

This is the recorded CMake-3.31-vs-clang-cl-as-HIP-compiler ABI-detection
wall (this host has no newer CMake). Environmental, not project-specific.

### Attempt 2: all-clang++ (GNU-driver, matching the project's own prior
Windows recipe from the 2026-06-12/2026-06-19 windows-gfx1201/gfx1101
validations: CMAKE_HIP_COMPILER=CMAKE_CXX_COMPILER=clang++.exe,
CMAKE_C_COMPILER=clang.exe)

vcpkg restored the whole dependency set from the now-warm binary cache in
under 5s (the compiler-hash cache key differs per compiler, but package
contents matched, so vcpkg served every port from
C:\Users\jdaily\AppData\Local\vcpkg\archives). CMake configure succeeded,
including HIP language ABI detection (-- Using HIP: arch gfx1151). Build
failed compiling the first HIP translation unit:

[149/326] Building HIP object Tests/CUDATests/.../CUDAArray1Tests.cu.obj
D:\...\amdclang++.exe ... -std=c++23 --offload-arch=gfx1151 ... -x hip -c
  .../Tests/CUDATests/CUDAArray1Tests.cu
.../__clang_cuda_math_forward_declares.h:93:17: error: __device__ function
  'isfinite' cannot overload __host__ __device__ function 'isfinite'
C:\...\VC\Tools\MSVC\14.44.35207\include\cmath:672:17: note: previous
  declaration is here
  672 | _CLANG_BUILTIN1(isfinite)

19 such errors (isfinite/isinf/isnan/isnormal for float/double/long double
plus related overloads), all in the first HIP TU compiled -- every HIP TU
in the project would fail identically, since they all pull the same
__clang_hip_runtime_wrapper.h chain.

### Attempt 3 (diagnostic, not a fix): amdclang.exe/amdclang++.exe

Same GNU-driver family as attempt 2 (CuRast's Windows recipe uses
amdclang++.exe specifically). Ran to confirm the failure is not an
artifact of using plain clang++.exe instead of the amdclang wrapper.
vcpkg restored again from cache (408 ms). Configure succeeded identically.
Build hit the exact same 19 errors on the same file (CUDAArray1Tests.cu.obj,
isfinite/isinf/isnan/isnormal), confirming the fault is independent of
which GNU-driver clang binary is used.

### Root cause and the fix, precisely (not applied -- validator role, no fork edits)

CubbyFlow's CMake sets CXX_STANDARD 23 project-wide (upstream's C++23
move, Builds/CMake/CompileOptions.cmake), and per the 2026-08-20 fix-round
review, this propagates to the HIP language too -- there is no HIP-scoped
override. On Linux with ROCm's own libc++/libstdc++, -std=c++23 on a HIP
TU is fine (confirmed on linux-gfx1100/gfx90a: -std=c++23
--offload-arch=gfx1100 compiles clean). On Windows, an all-GNU-driver HIP
TU still targets the MSVC CRT (-D_DLL -D_MT -Xclang
--dependent-lib=msvcrt), so it still includes the MSVC C++23 STL <cmath>,
which marks isfinite/isinf/isnan/isnormal __host__ __device__ via
_CLANG_BUILTIN1(...). HIP's own __clang_cuda_math_forward_declares.h
declares the same names __device__-only. A __device__-only redeclaration
of an existing __host__ __device__ overload is an error, not a merge --
hence every HIP TU fails at TU #1.

This is the same fault class CuRast's Windows port hit and fixed (its fix
#2, projects/CuRast/notes.md): pin HIP translation units to -std=c++20
(via target_compile_options($<$<COMPILE_LANGUAGE:HIP>:-std=c++20>),
WIN32-scoped so Linux/macOS keep C++23 unchanged) so the HIP TU never
reaches the C++23 STL branch of <cmath> that carries the conflicting
builtin markers. CubbyFlow's CMake has no such HIP-scoped standard pin
today -- this is a genuine, describable, porter-actionable build gap, not
a toolchain/environment wall and not a candidate for a Windows waiver (the
give-away: a fix a porter could ship, already proven on a sibling project
on this exact host today).

Attempt 1's failure is a separate, environmental issue (CMake 3.31 cannot
ABI-probe clang-cl as a HIP-language compiler on this host; no newer CMake
installed) -- unrelated to attempt 2/3's cmath conflict. Not verified
whether a newer CMake would let clang-cl reach the same cmath conflict
(clang-cl also targets the MSVC CRT, so it looks at least as exposed);
attempt 1 never got past configure so this was not directly confirmed.

### No GPU tests run

The build never produced CUDATests.exe, UnitTests.exe, or CUDASPHSim.exe
for this arch/toolchain combination, so no GPU or CPU-regression evidence
was collected on windows-gfx1151 this round. USE_HIP=ON marks only
Sources/Core/CUDA, Tests/CUDATests, and Examples/CUDASPHSim sources as HIP
language, so the CPU-only UnitTests target compiles no HIP TUs and would
likely build independently of this fault -- not verified this round
(stopped after confirming the root cause, per the revised time budget).

### CUDA no-regression gate

Not applicable/not re-run on this host (no CUDA toolkit; already recorded
PASS at this exact head_sha by linux-gfx1100, the gate is per-head_sha,
not per-platform).

### Host stability

Kernel_141 GPU-engine-timeout report count: 18 before this session, 18
after (unchanged) -- no new GPU timeouts or crashes from this session's
failed builds.

### Verdict: FAIL -> validation-failed at 29bac0b9b1e8981d9921446829f9c0df1b97f2fe

Sent back to the porter. Needed fix: pin HIP-language translation units to
-std=c++20 on Windows (WIN32-scoped, mirroring CuRast's fix in
Sources/Core/CMakeLists.txt or the shared HIP compile-options block),
leaving the CXX-language CXX_STANDARD 23 and the Linux/macOS HIP build
unchanged. After that fix, this platform needs a full re-run; vcpkg deps
are already warm in this host's binary cache from this session, so the
next attempt should reconfigure/build in well under 5 minutes before
reaching GPU tests.

## Porter round 2026-11-20 (windows-gfx1151): HIP sources at C++20 on Windows

Answers the 2026-08-20 windows-gfx1151 build failure. Fresh clone of
moat-fix-145 at 29bac0b9b1 into projects/CubbyFlow/src (protect-fork run;
PR #145 open, moat-port untouched at 62f4604c). New commit on the staging
branch: `cc41a8056aae1f334bf68628b137e1a3c7dd7297`
`[ROCm] Compile HIP sources as C++20 on Windows` (pushed; moat-fix-145
is a strict descendant of moat-port).

### The fix

`Builds/CMake/CompileOptions.cmake`, after `DEFAULT_PROJECT_OPTIONS`:

```
if (USE_HIP AND WIN32)
    list(APPEND DEFAULT_PROJECT_OPTIONS
        HIP_STANDARD              20
        HIP_STANDARD_REQUIRED     ON
    )
endif ()
```

The target property `HIP_STANDARD` is the clean override: CMake falls back to
`CXX_STANDARD` for HIP only when `HIP_STANDARD` is unset, which is how HIP TUs
got `-std=c++23`. A `$<$<COMPILE_LANGUAGE:HIP>:-std=c++20>` compile option would
instead leave two `-std=` flags on the line. Every HIP-bearing target
(CubbyFlow, CUDATests, CUDASPHSim) already applies `DEFAULT_PROJECT_OPTIONS`.
Verified in build.ninja: 35 HIP objects at `-std=c++20`, 734 CXX objects at
`-std=c++23` (no other `-std=` value).

Hypothesis check (C++23-only constructs in HIP code): grep over Includes/,
Sources/, Tests/CUDATests, Examples/CUDASPHSim for std::expected/print/mdspan/
ranges::to/to_underlying/unreachable/byteswap, `if consteval`, deducing this,
`uz` literals, multi-arg operator[], [[assume]] -- none (the only hits were
pybind11 `kwargs.contains` in the Python API, which is not built under HIP).
`CUBBYFLOW_REQUIRES` concepts are C++20, so they still apply under HIP. The
build compiling every HIP TU confirms it.

CUDA path: the block is inside `USE_HIP AND WIN32`; a CUDA build has USE_HIP
OFF, so the CUDA (and Linux HIP) build sees an identical property list. No
Windows CUDA configure was run (it would need a fresh MSVC/nvcc vcpkg
configure; not cheap). The change cannot reach nvcc.

### Build (windows-gfx1151, TheRock ROCm SDK 7.14 clang 23, CMake 3.31.10)

Script `agent_space/build_cf.sh` (worktree), the GNU-driver recipe:

```
unset INCLUDE LIB LIBPATH EXTERNAL_INCLUDE VCINSTALLDIR VSINSTALLDIR
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -vi 'visual studio' | paste -sd:)
export VCToolsInstallDir='C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC\14.50.35717\'
export ROCM_ROOT=D:/Develop/TheRock/.venv/Lib/site-packages/_rocm_sdk_devel
export HIP_DEVICE_LIB_PATH=$ROCM_ROOT/lib/llvm/amdgcn/bitcode
export VCPKG_ROOT=D:/Develop/vcpkg
cmake-3.31.10 -B build_gfx1151_b -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DCMAKE_HIP_COMPILER=$ROCM_ROOT/lib/llvm/bin/clang++.exe \
  -DCMAKE_CXX_COMPILER=$ROCM_ROOT/lib/llvm/bin/clang++.exe \
  -DCMAKE_C_COMPILER=$ROCM_ROOT/lib/llvm/bin/clang.exe \
  -DCMAKE_PREFIX_PATH=$ROCM_ROOT -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake-3.31.10 --build build_gfx1151_b --target CubbyFlow CUDATests UnitTests CUDASPHSim -j 12
```

Result: PASS, 633/633 steps, no errors or warnings under -Werror.

Host-environment trap (not a port issue): the first attempt ran in a shell
with the VS 2022 BuildTools developer environment loaded (INCLUDE/LIB/
EXTERNAL_INCLUDE at MSVC 14.44). With that, every HIP TU compiled (the fix
works against the 14.44 STL, the exact headers the validator failed on), but
linking UnitTests.exe failed: `lld-link: error: undefined symbol:
__std_find_last_not_of_trivial_pos_1`, referenced from vcpkg's
tinyobjloader_double.lib, which the binary cache had built with MSVC 14.50
(VS 18). Clang's MSVC detection follows INCLUDE/LIB/EXTERNAL_INCLUDE and
VCToolsInstallDir, so scrubbing the VS 2022 environment and pointing
VCToolsInstallDir at 14.50 matched the toolchain to the cached libs. A
validator on this host must do the same (or build vcpkg deps with 14.44).
The final build is entirely 14.50 headers + libs, so the fix is proven
against both the 14.44 and 14.50 C++23 <cmath>.

clang-cl (validator attempt 1): not retried. Its failure is inside CMake's own
Windows-Clang-HIP / Windows-MSVC modules ("MSVC compiler version not detected
properly" during enable_language(HIP)), before any project code runs, so no
project-side build-file workaround belongs here; the GNU-driver clang++ path
the Install.md command uses works.

### Smoke tests (porter evidence, single runs, ulimit -c 0)

TheRock amdhip64_7.dll, amd_comgr.dll, hiprtc*.dll, rocm_kpack.dll copied
next to the exes in build_gfx1151_b/bin.

- `CUDATests.exe`: 35/35 test cases, 3170/3170 assertions PASS.
- `CUDASPHSim.exe -f 5`: 5 frames, 13824 particles, exit 0, no NaN; x,y =
  FLT_MAX (the known empty-container non-issue above), mean z 0.205.
- `UnitTests.exe` (CPU): 814/814 PASS (count grew from 722 with upstream's
  merge).

Docs: Documents/Install.md already carries the USE_HIP block; this
build-file fix needs no doc change. jargon.py --port CubbyFlow: clean.

## Review 2026-11-20 (windows-gfx1151, reviewer): fix round tip cc41a805

changes-requested at `cc41a8056aae1f334bf68628b137e1a3c7dd7297` (moat-fix-145).

Scope. `reviewed_sha` was unset when the lock was taken (the 2026-08-20 pass was
recorded while `head_sha` still named 62f4604c, and the later `advance-head`
cleared it), so a pass here stamps the whole staged delta 62f4604c..cc41a805.
The history is linear: `git log 62f4604c..HEAD` ends 40927ee55b (merge),
29bac0b9b1 (docs/comment), cc41a8056a, and 29bac0b9b1 is the exact commit the
2026-08-20 re-review passed, so that review's verification of the merge, docs and
fault-class sweep carries; this review read the new commit
(`git diff 29bac0b9..cc41a805`, one file, `Builds/CMake/CompileOptions.cmake:36-45`)
in full and re-read the delta's readability as a whole.

What checks out (not findings):
- Guard: `USE_HIP` is an option set at `CMakeLists.txt:74`, before
  `include(Builds/CMake/CompileOptions.cmake)` at `CMakeLists.txt:163`. A CUDA
  build has `USE_HIP` OFF and a Linux HIP build has `WIN32` false, so both see the
  identical property list; even if the block were entered, `HIP_STANDARD` only
  affects HIP-language sources and cannot reach nvcc (CUDA keeps
  `CMAKE_CUDA_STANDARD 17`, `CMakeLists.txt:102`). The Windows CUDA configure the
  porter skipped therefore does not matter for this change, and the nvcc gate at
  29bac0b9 is untouched by it.
- Coverage: only `Sources/Core/CMakeLists.txt:29`, `Tests/CUDATests/CMakeLists.txt:12`
  and `Examples/CUDASPHSim/CMakeLists.txt:24` mark sources `LANGUAGE HIP`, and all
  three targets apply `${DEFAULT_PROJECT_OPTIONS}` (`:48`, `:23`, `:33`).
  `build_gfx1151_b/build.ninja`: 35 HIP objects (26 CubbyFlow, 8 CUDATests,
  1 CUDASPHSim) all at `-std=c++20`, 734 at `-std=c++23`, no other value; C++20
  keeps `__cpp_concepts >= 201907L`, so `CUBBYFLOW_REQUIRES` stays live on the HIP
  path as on Linux.
- Commit: title 46 chars with `[ROCm]`, ASCII, prose AI disclosure, fenced Test
  Plan, no `Co-Authored-By`; `python utils/jargon.py --port CubbyFlow`: clean.

### Finding 1: the comment names the wrong cause, so nobody will know when to drop the pin

`Builds/CMake/CompileOptions.cmake:36-39` says the MSVC STL's C++23 `<cmath>`
"declares isfinite/isinf/isnan/isnormal `__host__ __device__`". It does not. In
14.50 `cmath:602-604` the `_CLANG_BUILTIN1_ARG` overloads are `_CONSTEXPR23`,
which `yvals_core.h:963` makes `constexpr` under C++23 (P0533R9) and `inline`
otherwise; clang in HIP mode treats a `constexpr` function as implicitly
`__host__ __device__`, and `__clang_hip_runtime_wrapper.h` includes
`<__clang_cuda_math_forward_declares.h>` AFTER `<cmath>` (lines 147 vs 114 in
the TheRock 7.14 clang 23 used for this build), so its `__device__`-only
declarations collide. That is a clang/ROCm wrapper ordering bug, fixed in
llvm/llvm-project#201563 and present from ROCm 10.1 nightlies
(`cuda-to-rocm` `references/build-headers-macros.md`, "HIP + C++23 on an older
toolchain"); the MSVC STL is conforming. As written, an upstream maintainer
reading the comment would blame their STL and keep a C++20 pin forever. Reword
the comment (a new commit; cc41a805's body cannot be amended and carries the same
misstatement, so the follow-up commit body should state the correction) to say:
C++23 makes these `constexpr`, which HIP treats as host+device, and older ROCm
clang declares device-only overloads after `<cmath>`; drop this once the
minimum supported ROCm includes the wrapper fix.

### Finding 2: the fix deviates from the documented remedy without the analysis that would justify it

The same skill section measures the alternatives on this exact host/toolchain and
prefers `assets/HipCxx23Shim.cmake` (generated wrapper with the includes
reordered, language standard untouched), ranking the `-std=c++20` pin last
because HIP TUs and host TUs then build against different standard-library
configurations -- an ODR hazard MSVC cannot detect (no `detect_mismatch` for
`_HAS_CXX*`). It also says not to guard on `WIN32` (libstdc++ adopting P0533R9
breaks Linux identically) and to probe instead. CubbyFlow is exactly the mixed
case: the `CubbyFlow` static library links 26 C++20 HIP objects with C++23 CXX
objects that include the same `Includes/Core` headers. The porter notes
(2026-11-20 round, "Hypothesis check") checked only that HIP code uses no C++23
language features; they do not address the STL-configuration split. Either
switch to the shim, or record in notes.md why the pin is safe here (which STL
types cross between the HIP and CXX objects of the `CubbyFlow` library and that
none of them changes layout or inline definition under `_HAS_CXX23`), and why a
`WIN32` guard is acceptable over the probe. The pin's smaller footprint is a
legitimate reason to prefer it for an upstream PR, but that choice has to be
argued, not defaulted to from the CuRast precedent the validator cited, which
predates the skill's measurement.

Readability of the staged delta as a whole: an upstream maintainer sees their own
merged history plus three of our commits (merge resolution, docs, this one); with
Finding 1 fixed the new commit is self-explanatory. No other problems.

## Porter round 2026-11-20 (windows-gfx1151): answer to review of cc41a805

New commit on `moat-fix-145` (strict descendant of moat-port 62f4604c, which
is untouched): `aeb9540d6be87d4fcde76a00ded5f972b4615c35`
`[ROCm] Build HIP sources at C++23 with a probed header workaround` (pushed).
Remedy shipped: the skill's generated-wrapper shim, adapted; the C++20 pin is
gone, so no ODR analysis is needed.

### Cause, verified on this host's headers

- MSVC 14.50 `include/cmath:602-605`: `_CLANG_BUILTIN1_ARG` defines
  `_NODISCARD _Check_return_ _CONSTEXPR23 bool NAME(ARG) noexcept`;
  `yvals_core.h:962-966` makes `_CONSTEXPR23` `constexpr` under `_HAS_CXX23`,
  `inline` otherwise. Nothing is declared `__host__ __device__` by the STL.
- TheRock 7.14 clang 23 (`AMD clang version 23.0.0git ... 52226beb24`):
  `lib/clang/23/include/__clang_hip_runtime_wrapper.h` has `#include <cmath>`
  at line 114 and `#include <__clang_cuda_math_forward_declares.h>` at 147,
  i.e. the pre-llvm/llvm-project#201563 order.
- Negative control (free, from the first rebuild of this round, when the shim
  re-probe was still broken): with the pin removed and no shim, every HIP TU
  fails `__clang_cuda_math_forward_declares.h:93:17: error: __device__ function
  'isfinite' cannot overload __host__ __device__ function 'isfinite'`.

### The change

- `Builds/CMake/CompileOptions.cmake`: the `USE_HIP AND WIN32` HIP_STANDARD 20
  block is removed (file back to its 29bac0b9 content, i.e. upstream's).
- New `Builds/CMake/HipCxx23Shim.cmake` (59 lines, CubbyFlow CMake style),
  `cubbyflow_hip_cxx23_shim(OUT_DIR)`: `try_compile` (SOURCE_FROM_CONTENT,
  NO_CACHE, HIP_STANDARD 23, STATIC_LIBRARY) of
  `#include <hip/hip_runtime.h> / #include <cmath> / __global__ ...`; returns
  empty if it builds or fails with any other diagnostic. Only on
  "cannot overload __host__ __device__" it reads the installed wrapper from
  `-print-resource-dir`, refuses if already in fixed order or unexpected
  shape, writes the reordered copy to `<build>/HipCxx23Shim/`, re-probes with
  `-I` that dir, and discards it with a warning (log attached) if it does not
  help.
- `CMakeLists.txt`, inside `if (USE_HIP)` after the `-include cuda_to_hip.h`
  flag: two-line comment (real cause, drop once ROCm carries #201563), then the
  call, appending `-I"<dir>"` to `CMAKE_HIP_FLAGS` when non-empty. Using
  CMAKE_HIP_FLAGS keeps the directory HIP-only (CXX TUs of the mixed CubbyFlow
  target never see it) and ahead of the resource dir.
- Deviation from the asset: try_compile instead of execute_process, so the
  probe sees the project's own HIP toolchain settings; the first attempt
  dropped `<hip/hip_runtime.h>` from the probe and the shim re-probe failed on
  the host pass with `Can't find declaration for hipLaunchKernel` (a bare
  `__global__` needs the runtime header), so the include was restored as in
  the asset. Verified by hand with
  `clang++ -std=c++23 --offload-arch=gfx1151 -x hip [-I shim] -c probe2.hip`:
  rc=74 without, rc=0 with.

CUDA and non-HIP builds: the whole change sits inside `if (USE_HIP)`; a CUDA
build has USE_HIP OFF and `CompileOptions.cmake` is back to upstream's, so the
CUDA/CPU configure is identical to 29bac0b9 (the commit whose nvcc gate passed).
No nvcc run this round for that reason.

Linux HIP: the 2026-08-20 fix round already built Linux HIP at `-std=c++23`
with libstdc++ (ROCm 7.2.3 clang 22, gfx1100; ROCm 7.14 TheRock, gfx90a;
see "C++23 and CUBBYFLOW_REQUIRES under HIP" above). So on Linux the first
try_compile succeeds and the function returns empty: no generated header, no
extra flag, HIP flags identical to 29bac0b9. The cost is one HIP probe compile
per configure. If libstdc++ later adopts constexpr <cmath>, the probe catches
it there too (that is why it is not guarded on WIN32). On a ROCm carrying
#201563 the probe passes and nothing is added on Windows either.

### Build and tests (windows-gfx1151, same recipe as "Porter round 2026-11-20")

`agent_space/build_cf.sh` in the worktree (MSVC 14.50 VCToolsInstallDir, VS
2022 env scrubbed, TheRock 7.14 clang++ GNU driver, CMake 3.31.10, Ninja),
now `-j 6`. Reconfigure of the existing `build_gfx1151_b`:
`-- Using reordered HIP runtime wrapper for C++23: .../build_gfx1151_b/HipCxx23Shim`.
build.ninja: 35 HIP objects (all `--offload-arch` FLAGS lines) at
`-std=c++23`, each with `-I".../HipCxx23Shim"`; 734 CXX objects at
`-std=c++23`; no other `-std=`. Rebuild: 43/43 steps (35 HIP objects + links),
0 errors, 0 warnings under -Werror. Generated header differs from the
installed one only by the moved forward-declares line.

Single runs, `ulimit -c 0`, TheRock amdhip64_7.dll / amd_comgr.dll next to
the exes:
- `CUDATests.exe`: 35/35 test cases, 3170/3170 assertions PASS.
- `CUDASPHSim.exe -f 5`: 5 frames, 13824 particles, exit 0, 0 NaN/inf,
  mean z 0.20536 (x,y FLT_MAX as before).
- `UnitTests.exe`: 814/814 PASS.

`python utils/jargon.py --port CubbyFlow`: clean.

### Replies to the review

- Finding 1 (wrong cause): fixed. The CMakeLists.txt comment and the module
  header state the real cause (C++23 constexpr <cmath>, HIP implicit
  host+device, wrapper declares device-only overloads after <cmath>) and the
  drop condition (ROCm carrying llvm/llvm-project#201563). aeb9540d's body
  opens with the explicit correction of cc41a805's explanation.
- Finding 2 (deviation from the documented remedy): resolved by switching to
  the shim with a configure-time probe, not a WIN32 guard; HIP and CXX objects
  now share one standard-library configuration, so the ODR question is moot.
  Decision (shim over pin) was made by the orchestrating session following the
  skill's preference and is open for the maintainer to overrule; the pin's
  advantage was only footprint (11 lines vs 67).

## Lesson for cuda-to-rocm: HipCxx23Shim as try_compile, scoped through CMAKE_HIP_FLAGS

Promoted to cuda-to-rocm/references/build-headers-macros.md in 0bd85094.

For `references/build-headers-macros.md` ("HIP + C++23 on an older
toolchain"). The asset's execute_process probe can also be written as two
`try_compile(... SOURCE_FROM_CONTENT ... NO_CACHE HIP_STANDARD 23)` calls,
which reuse the project's HIP compiler settings; keep `<hip/hip_runtime.h>` in
the probe, since a bare `__global__` fails the host pass ("Can't find
declaration for hipLaunchKernel") and makes the shim look ineffective. In a
target mixing HIP and C++ sources, appending the shim's `-I` to
`CMAKE_HIP_FLAGS` scopes it to HIP translation units only. (CubbyFlow)

## Review 2026-11-20 (windows-gfx1151, reviewer): re-review at aeb9540d

review-passed at `aeb9540d6be87d4fcde76a00ded5f972b4615c35` (moat-fix-145). Scope:
the whole staged delta 62f4604c..aeb9540d is stamped; 62f4604c..29bac0b9 carries
from the 2026-08-20 re-review, cc41a805 from the review above, and this review
read `git diff 29bac0b9..aeb9540d` (net: new `Builds/CMake/HipCxx23Shim.cmake`,
`CMakeLists.txt:87-94`; `CompileOptions.cmake` byte-identical to 29bac0b9) and both
commit bodies in full. No findings against the fork.

Earlier findings: both resolved. Finding 1: `CMakeLists.txt:87-88` and
`HipCxx23Shim.cmake:4-9` state the real cause (C++23 constexpr `<cmath>`, implicit
host+device, wrapper declares device-only overloads after `<cmath>`) and the drop
condition (ROCm carrying llvm/llvm-project#201563); aeb9540d's body opens by
retracting cc41a805's explanation. Finding 2: the pin is gone; HIP and CXX TUs are
both at C++23, so the ODR question no longer arises.

Shim vs `assets/HipCxx23Shim.cmake`, checked against the installed TheRock 7.14
wrapper (`#include <cmath>` line 114, forward-declares line 147, one occurrence of
each, both inside `!__HIPCC_RTC__` branches) and the generated copy in
`build_gfx1151_b/HipCxx23Shim/` (differs only by the moved line; licence header
intact): faithful where it matters -- acts only on the exact diagnostic, refuses a
wrapper already in fixed order or missing either include, re-probes and discards on
failure. Probe evidence in `build_gfx1151_b/CMakeFiles/CMakeConfigureLog.yaml`: the
first probe fails at `-std=gnu++23` with the diagnostic, the second passes with the
`-I`. Robustness: `NO_CACHE` re-probes every configure, and `CMAKE_HIP_FLAGS` is a
normal variable recomputed from the cache value, so a re-configure probes the bare
toolchain (a stale generated header is never on the path after a ROCm upgrade that
fixes the bug, and is overwritten otherwise); `STATIC_LIBRARY` avoids linking
(cross-compile safe); Ninja Multi-Config is irrelevant to a header path; a compiler
with different diagnostic text gets no shim and fails as before, which is the
correct outcome. `CMAKE_TRY_COMPILE_TARGET_TYPE` is function-scoped; nothing runs
outside `if (USE_HIP)`; nothing generated is installed (`Sources/Core/CMakeLists.txt:82-84`
installs only the library and source headers). Licence: the LLVM header is copied
into the build tree at configure time, never committed or installed, with its
Apache-2.0 WITH LLVM-exception header kept; no maintainer concern I can see.
Deviations from the asset that are not defects: no RESULT check on
`-print-resource-dir` and `file(READ)` would be fatal if the path were wrong, but
that branch is reached only after clang itself emitted the diagnostic; the probe
inherits try_compile's Debug config and `gnu++23` rather than the project's
Release/`c++23`, which does not change `_HAS_CXX23` and was shown not to matter.
Linux HIP: not configured at this head; the validators will see the first probe
pass (Linux HIP built at C++23 on 2026-08-20).

Commits: titles 65 and 46 chars with `[ROCm]`, ASCII, prose AI disclosure, fenced
Test Plans with placeholders, no trailer; `python utils/jargon.py --port CubbyFlow`:
clean. Fork worktree has no modified tracked files.

For the person approving the fix round (not a defect): the staged history adds the
C++20 pin in cc41a805 and removes it in aeb9540d. Fix branches are never rebased,
and aeb9540d's body explicitly corrects cc41a805, so the history is honest and
acceptable as is; the net diff a maintainer sees for this round is only the shim
(67 lines). If the maintainer squash-merges, the wrong explanation in cc41a805 is
not carried.

For the session promoting the lesson below: "reuse the project's HIP compiler
settings" is slightly overstated. try_compile reuses the compiler, `CMAKE_HIP_FLAGS`
and architectures, but not the build configuration (it compiled Debug, `-O0`,
msvcrtd here) or `CXX_EXTENSIONS OFF` (probe at `gnu++23`). Say which settings
carry, and note that the inherited `CMAKE_HIP_FLAGS` includes any project
force-includes.

## Validation 2026-11-20 (linux-gfx1100, validator): fix-round head aeb9540d

PASS at `aeb9540d6be87d4fcde76a00ded5f972b4615c35` (`moat-fix-145`), Radeon Pro W7800 (gfx1100), `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0`. Full rebuild and real-GPU run, not a carry-forward (`classify 29bac0b9..aeb9540d`: `class=mixed arch_independent=False`).

Toolchain: TheRock ROCm SDK `10.2.0a20261022` (AMD clang 24.0.0git, ROCm/llvm-project 2792f8ceeb), installed into the job's own venv with `pip install --index-url https://nightly.repo.amd.com/rocm/whl-next/ 'rocm[libraries,devel,device-gfx1100]==10.2.0a20261022'`. No 10.2 release wheel is published (repo.amd.com stops at 7.14.1); this is the newest 10.2 nightly on whl-next (10.3 nightlies follow). The host image itself carries 10.1.0; no system `/opt/rocm`. CMake 3.31.6, Ninja, g++ 13.3 for CXX. Fresh full vcpkg clone + `bootstrap-vcpkg.sh -disableMetrics` in the job directory.

Fork clone: `git clone --branch moat-fix-145 --single-branch https://github.com/AMD-Ecosystem/CubbyFlow.git projects/CubbyFlow/src`, `HEAD` = head_sha, protect-fork hook installed, `git status --porcelain` empty after build and tests.
## Validation 2026-11-20 (linux-gfx950, validator): fix round tip aeb9540d

Full real-GPU validation at `aeb9540d6be87d4fcde76a00ded5f972b4615c35`
(`moat-fix-145`), AMD Instinct MI355X (gfx950), HIP_VISIBLE_DEVICES=5 (the
dispatcher's pin). First validation of this platform; `classify` not needed.

Toolchain: TheRock ROCm 10.2.0 wheels (`rocm[devel,device-gfx950]==10.2.0`
from `https://stable.repo.amd.com/rocm/core/whl-next/`) installed into the job
venv, not a system ROCm; `rocm-sdk version` = 10.2.0, `AMD clang version
24.0.0git (ROCm/llvm-project bdc35841c97f)`. CMake 3.31.6, Ninja, host gcc 13.3.
Fresh full vcpkg clone + `bootstrap-vcpkg.sh -disableMetrics` in the job
directory (configure incl. vcpkg deps: 707 s; ftp.gnu.org timed out for
automake-1.17 once, vcpkg's retry got it). Fork clone fresh from
`moat-fix-145`, `git rev-parse HEAD` = head_sha, protect-fork installed; no
modified tracked files at completion (untracked `build/`, `build-cuda/`,
`UnitTests.log`, `cuda_tests.log` only).

### Build

```
export ROCM=$(rocm-sdk path --root)        # job venv, 10.2.0a20261022
export VCPKG_ROOT=<job>/agent_space/vcpkg
cmake -B build -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_HIP_COMPILER=${ROCM}/lib/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=${ROCM} -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build build -j16
```

PASS, 417/417 steps, no errors under `-Werror`.

### HipCxx23Shim is inert on Linux (the point of this delta)

- Configure output: no `Using reordered HIP runtime wrapper` line, no shim warning.
- `build/CMakeFiles/CMakeConfigureLog.yaml`: exactly one try_compile from `HipCxx23Shim.cmake:24` (the first probe), compiled at `-std=gnu++23 --offload-arch=gfx1100` with the project's `-include cuda_to_hip.h`, exit code 0. No try_compile from the second (re-probe) call.
- `build/HipCxx23Shim/` does not exist: no reordered wrapper generated.
- build.ninja: 35 HIP objects (FLAGS lines with `--offload-arch`), all `-std=c++23`, none with an `-I...HipCxx23Shim` flag (0 matches); 367 CXX FLAGS lines at `-std=c++23`, no other `-std=`. The only two mentions of `HipCxx23Shim` in build.ninja are the module listed as a CMake re-run dependency. `CMAKE_HIP_FLAGS` cache entry empty. HIP FLAGS line: `-include ".../cuda_to_hip.h" -O3 -DNDEBUG -std=c++23 --offload-arch=gfx1100 -fPIC -Wall ... -Werror ...`, i.e. the 29bac0b9 flags.
- Two independent reasons the probe passes here: libstdc++ 13 `<cmath>` is not constexpr, and the 10.2 SDK's `__clang_hip_runtime_wrapper.h` already has the fixed order (`#include <__clang_cuda_math_forward_declares.h>` at line 102, `#include <cmath>` at 103), so this SDK carries llvm/llvm-project#201563.

### Tests (`utils/timeit.sh CubbyFlow test -- bash agent_space/run_<name>.sh`, each `ulimit -c 0; HIP_VISIBLE_DEVICES=0`, from `build/`)

- `./bin/CUDATests`: 35/35 test cases, 3170/3170 assertions PASS.
- `./bin/CUDASPHSim -f 5`: 5 frames, 13824 particles, exit 0; frame 4 has 0 NaN/inf, mean z 0.20536 (x,y FLT_MAX as before), same as the windows-gfx1151 porter run.
- `./bin/UnitTests` (CPU): 814/814 PASS in 168 suites.

All counts match the 29bac0b9 evidence exactly.

### CUDA no-regression gate

`cuda-not-validated` on this host: no CUDA toolkit (no nvcc, no conda). Not needed for this delta: everything aeb9540d adds is inside `if (USE_HIP)` and `CompileOptions.cmake` is byte-identical to 29bac0b9, so a CUDA configure is identical to 29bac0b9, whose nvcc gate passed (linux-gfx1100 revalidation 2026-08-20).

### Jargon / documentation

`python3 utils/jargon.py --port CubbyFlow`: clean. `Documents/Install.md` HIP/ROCm build section unchanged by this delta and still matches the build command.
ROCM=$(<venv>/bin/rocm-sdk path --root); export VCPKG_ROOT=<job>/vcpkg
cmake -B build -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx950 \
  -DCMAKE_HIP_COMPILER=$ROCM/lib/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=$ROCM -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build build -j32
```

PASS: 417/417 steps, 0 warnings, 0 errors (under -Werror).

### HipCxx23Shim on Linux (the delta since 29bac0b9): inert, as intended

- `CMakeConfigureLog.yaml`: exactly one try_compile from
  `Builds/CMake/HipCxx23Shim.cmake:24` (variable `PROBE_OK`, `exitCode: 0`;
  probe compiled `-std=gnu++23 --offload-arch=gfx950` with the inherited
  `-include cuda_to_hip.h`). No second (shim) try_compile.
- No "Using reordered HIP runtime wrapper" message and no warning in the
  configure output; `build/HipCxx23Shim/` does not exist.
- `build.ninja`: 35 HIP objects (every `--offload-arch` FLAGS line), all at
  `-std=c++23`; 367 other FLAGS lines at `-std=c++23`; no other `-std=`.
  No `-I...HipCxx23Shim` anywhere; the only `HipCxx23Shim` mentions are the
  module file in the RERUN_CMAKE dependency list. `CMAKE_HIP_FLAGS` cache
  value empty.
- Aside: ROCm 10.2's clang 24 already ships the fixed wrapper order
  (`__clang_hip_runtime_wrapper.h:102` forward-declares, `:103` `<cmath>`), so
  the probe would also pass on Windows with this ROCm.

### GPU tests (`ulimit -c 0`)

- `./build/bin/CUDATests`: 35/35 test cases, 3170/3170 assertions PASS.
- `CUDASPHSim -f 5` (run from a scratch dir): 13824 particles, 5 frames
  written, exit 0; 0 non-finite values in all frames; mean z per frame
  0.25000, 0.23641, 0.21858, 0.20843, 0.20536 (final value matches the
  windows-gfx1151 porter run); x,y = FLT_MAX as on every other platform.

### CPU regression tests

`./build/bin/UnitTests`: 814 tests from 168 suites, all PASS (matches the
gfx90a/gfx1100/gfx1151 counts).

### CUDA compile check at aeb9540d (nvcc, compile only, no NVIDIA GPU)

```
export VCPKG_ROOT=<job>/vcpkg; export PATH=/usr/local/cuda-12.8/bin:$PATH
cmake -B build-cuda -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON \
  -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-12.8 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build build-cuda -j32 --target CubbyFlow CUDATests CUDASPHSim
```

nvcc 12.8 (V12.8.93), host gcc 13.3. PASS: 184/184 steps, 21 NVCC device
objects, CubbyFlow, CUDATests and CUDASPHSim linked, 0 errors. As in the
2026-08-20 runs, the project's FindCUDA path uses
`-gencode;arch=compute_75,code=sm_75` regardless of the `-D` pin (a real
modern arch, not the degraded-arch fingerprint). The HIP shim is not
reached (no HipCxx23Shim try_compile in the CUDA configure log, no generated
dir). Two gcc `-Wattributes` warnings ("declared with greater visibility than
the type of its field") from the host pass of
`CUDAParticleSystemData3Tests.cu` / `CUDAPointHashGridSearcher3Tests.cu`,
instantiating `CUDAPointHashGridSearcher3::ForEachNearbyPointFunc` with a
test-local anonymous-namespace callback; neither file nor that header is in
the 29bac0b9..aeb9540d delta, so not a regression. Nothing was run.

### jargon / documentation

`python3 utils/jargon.py --port CubbyFlow`: clean. `Documents/Install.md`
"Building with GPU Acceleration" documents `USE_HIP=ON`; the delta needs no
doc change.

Commands: `bash utils/timeit.sh CubbyFlow compile -- bash agent_space/build_hip.sh`,
`bash utils/timeit.sh CubbyFlow test -- bash agent_space/run_tests.sh cuda|sph|unit`,
`bash utils/timeit.sh CubbyFlow cuda-compile -- bash agent_space/build_cuda.sh`.
All exit 0.

### Verdict: PASS -> completed at `aeb9540d6be87d4fcde76a00ded5f972b4615c35`

## Validation 2026-11-20 (windows-gfx1151, validator): fix-round head aeb9540d

PASS at `aeb9540d6be87d4fcde76a00ded5f972b4615c35` (`moat-fix-145`), AMD Radeon 8060S (gfx1151, wave32, 20 CUs), Windows 11, TheRock ROCm SDK 7.14.0a20260612 (AMD clang 23.0.0git), CMake 3.31.10, Ninja, MSVC 14.50.35717 (VS 2022 developer env scrubbed, per the porter's recipe), vcpkg at D:/Develop/vcpkg. Full rebuild in a FRESH directory `build_val/` (not the porter's `build_gfx1151_b/`), `-j 6`, `ulimit -c 0`, single runs. `git rev-parse HEAD` = head_sha; `git status --porcelain` shows only untracked `build_gfx1151_b/` and `build_val/`.

Commands (scripts in the worktree's agent_space/: `val_cfg.sh` is the porter's `build_cf.sh` with `B=build_val` and no build step; `val_build.sh` runs the build in the same scrubbed environment):

```
utils/timeit.sh CubbyFlow compile -- bash agent_space/val_cfg.sh
utils/timeit.sh CubbyFlow compile -- bash agent_space/val_build.sh   # --target CubbyFlow CUDATests UnitTests CUDASPHSim -j 6
```

Evidence:
- Configure printed `-- Using reordered HIP runtime wrapper for C++23: .../build_val/HipCxx23Shim` (the probe hit the "cannot overload __host__ __device__" diagnostic, the shim re-probe passed).
- build.ninja: 35 HIP objects (`--offload-arch=gfx1151`), all 35 with `-std=c++23` and `-I".../build_val/HipCxx23Shim"` after the `-include cuda_to_hip.h`; 769 `-std=` occurrences, all `c++23`. Build 633/633, 0 warnings, 0 errors (-Werror).
- TheRock amdhip64_7.dll, amd_comgr.dll, hiprtc*.dll, rocm_kpack.dll copied into `build_val/bin` (System32 copies are broken on this host).
- `hipInfo.exe`: AMD Radeon(TM) 8060S Graphics, gcnArchName gfx1151.
- `CUDATests.exe`: 35/35 test cases, 3170/3170 assertions PASS. A second run with `AMD_LOG_LEVEL=3` logged 2376 `hipLaunchKernel` calls returning hipSuccess (log: agent_space/val_gpuproof.log), so the tests ran on the GPU.
- `CUDASPHSim.exe -f 5`: 5 frames, 13824 particles, exit 0, 0 non-finite values; mean z 0.20536 at frame 4 (x,y = FLT_MAX for particle 0, the known empty-container non-issue noted earlier).
- `UnitTests.exe` (CPU): 814/814 PASS (168 suites).
- `python utils/jargon.py --port CubbyFlow`: clean. Docs: Documents/Install.md already carries the USE_HIP build block.
- CUDA no-regression gate: not rerun here; Windows host has no nvcc build of this and the nvcc gate already passed at this head on Linux.

Differences from the porter's run: none in counts (35/35, 3170, 814, mean z 0.20536). Configure took 24 s, build was short (vcpkg cache warm, ~633 steps).
## Validation 2026-11-20 (linux-gfx90a, validator): fix-round head aeb9540d

PASS at `aeb9540d6be87d4fcde76a00ded5f972b4615c35` (`moat-fix-145`), AMD Instinct MI250X / MI250 (gfx90a), `HIP_VISIBLE_DEVICES=1` (the dispatcher's pin), `ulimit -c 0`. Full rebuild and real-GPU run: `classify 29bac0b9..aeb9540d` gives `class=mixed arch_independent=False inert=False`, so no carry-forward.

Toolchain: TheRock ROCm 10.2.0 wheels installed into the job venv, not the image's 10.1.0 and not a system ROCm (the host has no `/opt/rocm`): `$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/core/whl-next/ 'rocm[libraries,devel,device-gfx90a]==10.2.0'`; `rocm-sdk version` = 10.2.0, `AMD clang version 24.0.0git (ROCm/llvm-project bdc35841c97f)`. CMake 3.31.6, Ninja, g++ 13.3. Fresh full vcpkg clone + `bootstrap-vcpkg.sh -disableMetrics` in the job's `agent_space/` (configure including vcpkg deps: 389 s). Fork clone fresh from `moat-fix-145` (`HEAD` = head_sha), protect-fork installed; `git status --porcelain` empty after build and tests (untracked `build/` only).

### Build

```
ROCM=$($FLEET_VENV/bin/rocm-sdk path --root); export VCPKG_ROOT=<job>/agent_space/vcpkg
cmake -B build -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=$ROCM/lib/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=$ROCM -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build build -j$MAX_JOBS     # 42
```

PASS: 417/417 steps, 0 warnings, 0 errors under `-Werror`.

### HipCxx23Shim on Linux: inert

- Configure output: no `Using reordered HIP runtime wrapper` line, no shim warning.
- `CMakeConfigureLog.yaml`: exactly one try_compile from `Builds/CMake/HipCxx23Shim.cmake:24` (variable `PROBE_OK`, `exitCode: 0`), compiled `-std=gnu++23 --offload-arch=gfx90a` with the inherited `-include cuda_to_hip.h`. No second (re-probe) try_compile.
- `build/HipCxx23Shim/` does not exist: no reordered wrapper generated.
- build.ninja: 35 HIP objects (`--offload-arch` FLAGS lines), all at `-std=c++23`; 367 other FLAGS lines at `-std=c++23`; 402 `-std=` flags in total, all `c++23`. No `-I...HipCxx23Shim` flag; the only two `HipCxx23Shim` mentions are the module in the RERUN_CMAKE dependency lists. `CMAKE_HIP_FLAGS` cache value empty. HIP FLAGS: `-include ".../cuda_to_hip.h" -O3 -DNDEBUG -std=c++23 --offload-arch=gfx90a -fPIC -Wall ... -Werror ...`, the 29bac0b9 flags.
- As on gfx950, this SDK's `__clang_hip_runtime_wrapper.h` already has the fixed order (forward-declares at line 102, `<cmath>` at 103).

### Tests (`bash utils/timeit.sh CubbyFlow test -- bash agent_space/run_tests.sh cuda|sph|unit`, each under `ulimit -c 0`, `HIP_VISIBLE_DEVICES=1`)

- `build/bin/CUDATests`: 35/35 test cases, 3170/3170 assertions PASS.
- `build/bin/CUDASPHSim -f 5` (run from a scratch dir): 13824 particles, 5 frames, exit 0; 0 non-finite values; mean z per frame 0.25000, 0.23641, 0.21858, 0.20843, 0.20536, identical to gfx950 and the windows-gfx1151 porter run.
- `build/bin/UnitTests` (CPU): 814/814 PASS in 168 suites.

All counts match the 29bac0b9 gfx90a evidence and the aeb9540d gfx1100/gfx950 runs.

### CUDA no-regression gate

Not re-run: no CUDA toolkit on this host, and the nvcc 12.8 compile gate already passed at this head_sha (linux-gfx950 validation above).

### Jargon / documentation

`python3 utils/jargon.py --port CubbyFlow`: clean. `Documents/Install.md:104-109` documents `USE_HIP=ON`; unchanged by this delta.

### Verdict: PASS -> completed at `aeb9540d6be87d4fcde76a00ded5f972b4615c35`

## Fix round 2026-11-30 (linux-gfx90a, porter): merge upstream main at aac2e6ac

Why: upstream main moved 31 commits past the round's merge base (8f774f6a4f08) and GitHub reported PR #145 as conflicting. That conflict is against the published `moat-port` (62f4604c, which predates the 2026-08-20 merge); the staging branch itself had no textual conflict with the new main.

- Fetched `https://github.com/utilForever/CubbyFlow.git main` = `aac2e6ac21e6affaa46856eb434c95e6bca4a04a` (same as at dispatch).
- `git merge --no-ff upstream/main` on `moat-fix-145` (from aeb9540d): automatic, no conflicts. Merge commit `7ee932ca43eee8c5fc73b58f066ca2e070cec8f2` "Merge main at aac2e6ac" (parents aeb9540d, aac2e6ac). No `[ROCm]` prefix: the merge adds no HIP lines.
- Upstream range 8f774f6a..aac2e6ac (27 files, +3409/-248): weakly compressible MPM fluid model + `MPMFluidSolver` (PRs #179-#182), shared MPM transfer state, `SnowMPMSolver` -> `MPMSnowSolver` rename, Python bindings and tests, a Sonar property. `git diff --name-only 8f774f6a upstream/main | grep -iE '\.cu$|cuda|cmake|\.hip|vcpkg|\.github'`: empty. No file in the range is also changed by the port (`comm -12` of both name lists: empty). New code is host C++ only (no `__global__`/`__device__`/cuda tokens), reaches no HIP TU (no MPM include from `Includes/Core/CUDA`, `Sources/Core/CUDA`, `Tests/CUDATests`, `Examples/CUDASPHSim`), and is picked up by the existing `file(GLOB...)`s. Nothing to port.
- Closing check: `cmp <(git diff aeb9540d HEAD) <(git diff 8f774f6a4f08 upstream/main)`: identical, so the merge dropped no port intent. `git diff upstream/main HEAD --stat`: 30 files (the port). `git merge-base --is-ancestor upstream/main HEAD` and `... moat-port HEAD`: both true; `git rev-list --count HEAD..upstream/main` = 0.
- Pushed with `git push origin moat-fix-145` (aeb9540d6b..7ee932ca43); `moat-port` untouched at 62f4604c. No `.github/` changes in the range, so no workflow-scope issue this time.
- `python3 utils/moatlib.py advance-head CubbyFlow 7ee932ca43eee8c5fc73b58f066ca2e070cec8f2`; `classify aeb9540d..7ee932ca`: `class=mixed arch_independent=False inert=False`.
- jargon: local `main` in the fork clone was the stale fork mirror (5b786fee); moved it to `upstream/main` locally (`git branch -f main upstream/main`, ancestor check passed, not pushed) before `python3 utils/jargon.py --port CubbyFlow`: clean.

### Build and test (porter evidence, the same tree as 7ee932ca, built before committing the merge)

Toolchain: TheRock ROCm 10.2.0 wheels in the job venv (`$FLEET_VENV/bin/python -m pip ... --index-url https://stable.repo.amd.com/rocm/core/whl-next/ 'rocm[libraries,devel,device-gfx90a]==10.2.0'`), CMake 3.31.6, Ninja, g++ 13.3, fresh vcpkg clone + `bootstrap-vcpkg.sh -disableMetrics` in the job's agent_space. TBB absent, OpenMP tasking fallback (as before).

```
ROCM=$($FLEET_VENV/bin/rocm-sdk path --root); export VCPKG_ROOT=<job>/agent_space/vcpkg
cmake -B build -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=$ROCM/lib/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=$ROCM -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build build -j42
```

`utils/timeit.sh CubbyFlow compile -- bash agent_space/scripts/build_hip.sh`: PASS, 421/421 steps (417 before; the new UnitTests/ManualTests sources), 35 HIP objects, 0 warnings, 0 errors under `-Werror`. No HipCxx23Shim message.

Tests (`utils/timeit.sh CubbyFlow test -- bash agent_space/scripts/run_tests.sh cuda|sph|unit`, `ulimit -c 0`, `HIP_VISIBLE_DEVICES=1`, one process at a time): CUDATests 35/35 cases, 3170/3170 assertions; CUDASPHSim -f 5: 13824 particles, 5 frames, 0 non-finite, mean z 0.25000/0.23641/0.21858/0.20843/0.20536; UnitTests 847/847 in 171 suites (814 before + 33 new: MPMFluidConstitutiveModel 8, MPMFluidSolver 12, MPMFluidSystemData 13).

## Review 2026-11-30 (linux-gfx90a, reviewer): merge of upstream main at 7ee932ca

review-passed at `7ee932ca43eee8c5fc73b58f066ca2e070cec8f2` (moat-fix-145). Scope: `git diff aeb9540d..7ee932ca` (aeb9540d's review stands for everything before it) plus the merge commit message. No findings against the fork.

What was checked (problems only would be listed; none survived):
- Conflict resolution: none was needed. `cmp <(git diff aeb9540d 7ee932ca) <(git diff 8f774f6a4f08 aac2e6ac)` is identical, so the merge carries exactly upstream's delta and nothing of the port was dropped or duplicated; `git diff aac2e6ac 7ee932ca --stat` is the port's 30 files.
- CUDA path: upstream's range touches no `.cu`, CUDA header, CMake, vcpkg or workflow file (name-list grep empty), so the CUDA path is unchanged apart from upstream's host C++.
- Newly ported CUDA code: none in the range. Fault classes (wavefront width, memory/stream lifetime, textures, numerics, macros/headers, library gaps) have nothing to act on: the new MPM code has no device code, and `ninja -t deps` over all 35 HIP objects in the gfx90a build (all depfiles VALID) lists no MPM header, so no new code reaches hipcc on wave32 or wave64. The only `CUBBYFLOW_*` identifiers the range adds are its own include guards; it uses none of the macros the port changed in `Macros.hpp`.
- Upstream sync shapes from cuda-to-rocm upstream-sync.md: no port-fanned backend gains a new entry point; no new GPU code or GPU test sits behind a predicate the port replaced (new tests are CPU UnitTests/ManualTests/PythonTests, picked up by the existing globs; UnitTests 814 -> 847); no helper the port changed gains callers.
- Merge commit: title "Merge main at aac2e6ac" (22 chars), no `[ROCm]` (correct, the merge adds no HIP lines), ASCII, prose AI disclosure ("Authored with Claude."), no trailer, fenced Test Plan with placeholder paths; its factual claims (no conflicts, no overlapping files, no CUDA/CMake changes) re-verified above. `python3 utils/jargon.py --port CubbyFlow`: clean.
- Not covered by any HIP-build evidence (unchanged from before, not a defect of this delta): upstream's new Python bindings, since the build keeps the Python module out of GPU builds.

## Validation 2026-11-30 (linux-gfx90a, validator): fix-round head 7ee932ca

PASS at `7ee932ca43eee8c5fc73b58f066ca2e070cec8f2` (`moat-fix-145`), AMD Instinct MI250X / MI250 (gfx90a), `HIP_VISIBLE_DEVICES=1` (the dispatcher's pin), `ulimit -c 0`, one GPU process at a time. Full fresh build in a new directory `build-val/` from the committed head (`git rev-parse HEAD` = head_sha), not the porter's `build/`. Toolchain as in the porter section above (TheRock ROCm 10.2.0 in the job venv, AMD clang 24.0.0git, CMake 3.31.6, Ninja, g++ 13.3, vcpkg in the job's agent_space).

- Build: `utils/timeit.sh CubbyFlow compile -- bash agent_space/scripts/build_hip_val.sh` (the recipe above with `-B build-val`): PASS, 421/421 steps, 0 warnings, 0 errors under `-Werror`. 35 HIP objects, 35 `--offload-arch=gfx90a`, 406 `-std=` flags all `c++23`. HipCxx23Shim inert: one try_compile from `HipCxx23Shim.cmake:24` in `CMakeConfigureLog.yaml`, no `Using reordered HIP runtime wrapper` line, no `build-val/HipCxx23Shim/`.
- `utils/timeit.sh CubbyFlow test -- bash agent_space/scripts/run_tests_val.sh cuda|sph|unit`:
  - `build-val/bin/CUDATests`: 35/35 test cases, 3170/3170 assertions PASS.
  - `build-val/bin/CUDASPHSim -f 5` (scratch dir): 13824 particles, 5 frames, exit 0, 0 non-finite; mean z 0.25000, 0.23641, 0.21858, 0.20843, 0.20536 (identical to aeb9540d on gfx90a/gfx950/gfx1151).
  - `build-val/bin/UnitTests` (CPU): 847/847 PASS in 171 suites (814 + main's 33 new MPM fluid tests), 0 FAILED.
- Integrity: `git -C projects/CubbyFlow/src status --porcelain` shows only untracked `build-val/` (`build/` is ignored). `amd-smi process -g 1` after the runs: no processes.
- CUDA no-regression gate: not run here, this host has no CUDA toolkit (no nvcc, no `/opt/conda/envs/cuda-12.8`, no `/usr/local/cuda*`). Owed, see below.
- jargon / docs: `python3 utils/jargon.py --port CubbyFlow`: clean. `Documents/Install.md` USE_HIP section unchanged by the delta (the delta touches no docs).

### Carry-forward for the other platforms: refused by the tool, not forced

`python3 utils/moatlib.py carry-forward CubbyFlow <p> 7ee932ca43eee8c5fc73b58f066ca2e070cec8f2 source-class "..."` for linux-gfx950, linux-gfx1100 and windows-gfx1151: each refused (`aeb9540d6be8..7ee932ca43ee` is `mixed`). `binary-equiv` was not attempted: it needs `--host-checked`, and that statement would be false here because the delta adds and changes host C++ (the device code is unchanged, the host side is not). `fix-ready CubbyFlow`: False.

### Owed at 7ee932ca

1. A wave32 Linux GPU run (linux-gfx1100), full recipe; satisfies the wave32 gate.
2. windows-gfx1151, full run (a Windows platform cannot use binary-equiv); satisfies the windows gate. Per the standing order, after the Linux runs.
3. nvcc compile check of the CUDA path on a host with CUDA 12.8 (the linux-gfx950 recipe in "Validation 2026-11-20 (linux-gfx950)"). The merge touched no CUDA source, CUDA header or build file, so by that criterion the check is not triggered. No nvcc run exists at this head, though, and a CUDA configuration compiles main's new MPM host C++ with the host compiler. It is a cheap check and should be run before the round goes to jeff.
4. Optional extra evidence: linux-gfx950 (wave64 is already satisfied by this run).

## Validation 2026-11-30 (linux-gfx1100, validator): fix-round head 7ee932ca

PASS at `7ee932ca43eee8c5fc73b58f066ca2e070cec8f2` (`moat-fix-145`), AMD Radeon Pro W7800 48GB (gfx1100, wave32), `HIP_VISIBLE_DEVICES=1` (the dispatcher's pin), `ulimit -c 0`, one GPU process at a time. Fresh clone of the fork at `moat-fix-145`, `git rev-parse HEAD` = head_sha, fresh build directory `build-val/`. Toolchain: TheRock ROCm 10.1.0 wheels from the image's base Python env (`rocm-sdk path --root`, `rocm-sdk-device-gfx1100 10.1.0`), AMD clang 24.0.0git, CMake 3.31.6, Ninja, g++ 13.3, fresh vcpkg clone + `bootstrap-vcpkg.sh -disableMetrics` in the job's agent_space. TBB absent, OpenMP tasking fallback (as before). autoconf-archive was already installed.

```
ROCM=$(rocm-sdk path --root); export VCPKG_ROOT=<job>/agent_space/vcpkg
cmake -B build-val -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_HIP_COMPILER=$ROCM/lib/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=$ROCM -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build build-val -j32
```

- Build: `utils/timeit.sh CubbyFlow compile -- bash agent_space/scripts/build_hip_val.sh`: PASS, 421/421 steps, 0 warnings, 0 errors under `-Werror`. 35 HIP objects, 35 `--offload-arch=gfx1100`, 406 `-std=` flags all `c++23`. HipCxx23Shim inert: one try_compile from `HipCxx23Shim.cmake` in `CMakeConfigureLog.yaml`, no reordered-wrapper message, no `build-val/HipCxx23Shim/`.
- `utils/timeit.sh CubbyFlow test -- bash agent_space/scripts/run_tests_val.sh cuda|sph|unit`:
  - `build-val/bin/CUDATests`: 35/35 test cases, 3170/3170 assertions PASS.
  - `build-val/bin/CUDASPHSim -f 5` (scratch dir): 13824 particles, 5 frames, exit 0, 0 non-finite; mean z 0.25000, 0.23641, 0.21858, 0.20843, 0.20536 (identical to gfx90a at this head).
  - `build-val/bin/UnitTests` (CPU): 847/847 PASS in 171 suites, 0 FAILED.
- Integrity: `git -C projects/CubbyFlow/src status --porcelain` shows only untracked `build-val/`. `amd-smi process -g 1` after the runs: no processes.
- CUDA no-regression gate: not run here, this host has no CUDA toolkit (no nvcc, no `/opt/conda`, no `/usr/local/cuda*`). Still owed at this head (item 3 of "Owed at 7ee932ca").
- jargon / docs: local `main` in the fork clone set to upstream main `aac2e6ac` (not pushed), then `python3 utils/jargon.py --port CubbyFlow`: clean. The delta touches no docs; `Documents/Install.md` USE_HIP section unchanged.
- `moatlib.py set-state CubbyFlow linux-gfx1100 completed`; wave32 gate satisfied at 7ee932ca. `fix-ready CubbyFlow`: False, blocking only on the windows gate (windows-gfx1151 owed).
- Fix review PR draft below updated: W7800 added to the validated list and to the `## Upstream reply` GPU sentence; "Before approving" now names only the 8060S and the CUDA compile check. `utils/prose.py` and `utils/jargon.py -` on the body: clean.

## Fix review PR draft (moat-fix-145 -> moat-port), for head 7ee932ca

No earlier draft existed in these notes; this is the first. `python3 utils/prose.py` and `python3 utils/jargon.py -` on the body: clean (one jargon hit on a branch name in the first version, reworded). Title through `jargon.py -`: clean. Open with `upstream.py --fix-review --apply --name CubbyFlow --title '<title>' --body-file <file>` only once `fix-ready` is True. Update the validation paragraphs and the reply as the owed runs land.

Title: `CubbyFlow: merge upstream main aac2e6ac, fix Windows C++23 build`

Body:

    The upstream PR (utilForever/CubbyFlow#145) has no maintainer request open; GitHub reports it as conflicting with main. This round brings the branch up to date with upstream main twice over (8f774f6a in August, aac2e6ac now) and fixes the Windows HIP build that main's move to C++23 broke. Upstream main was merged at aac2e6ac21e6 in 7ee932ca with no conflicts: the 31 new upstream commits are host C++ (the MPM fluid solver, its Python bindings and tests, and the SnowMPMSolver rename) and touch no CUDA source, CUDA header or CMake file.
    
    Commits in this round (62f4604c..7ee932ca):
    
    - 40927ee5 `[ROCm] Merge upstream main into the AMD/HIP branch` (main at 8f774f6a: C++23, vcpkg instead of submodules; one conflict in the root CMakeLists.txt)
    - 29bac0b9 `[ROCm] Correct the AMD GPU docs and a stale build comment`
    - cc41a805 `[ROCm] Compile HIP sources as C++20 on Windows` (superseded by the next commit)
    - aeb9540d `[ROCm] Build HIP sources at C++23 with a probed header workaround`
    - 7ee932ca `Merge main at aac2e6ac` (no conflicts, no HIP changes)
    
    Compare: https://github.com/AMD-Ecosystem/CubbyFlow/compare/62f4604c834e...7ee932ca43ee (this round) and https://github.com/utilForever/CubbyFlow/compare/8f774f6a4f08...aac2e6ac21e6 (what upstream main brought in with the last merge).
    
    After the merge the branch contains upstream main (no upstream commit is missing from it) and still contains the published tip, so the PR branch can fast-forward to it. Its diff against upstream main is the port's 30 files.
    
    Validated at 7ee932ca, each with CUDATests 35/35 test cases (3170 assertions), CUDASPHSim 5 frames of 13824 particles with no non-finite values and identical per-frame results, and UnitTests 847/847 (814 before the merge plus main's 33 new MPM fluid tests):
    
    - AMD Instinct MI250X (gfx90a, Linux, ROCm 10.2)
    - AMD Radeon Pro W7800 (gfx1100, Linux, ROCm 10.1)
    
    Not yet validated at 7ee932ca: Windows (Radeon 8060S, gfx1151) and the nvcc compile check of the CUDA path. MI355X (gfx950) and the 8060S passed at aeb9540d, the commit before the merge.
    
    ## Upstream reply
    
    I merged current main (aac2e6ac) into this branch, so it applies cleanly again. Main's new MPM fluid code is host C++ and needed no GPU changes. The branch also includes an earlier merge of main for the C++23 and vcpkg move, and a fix for the Windows HIP build at C++23. Tested on an AMD Instinct MI250X (gfx90a) and an AMD Radeon Pro W7800 (gfx1100): CUDATests, the CUDA SPH example and UnitTests (847/847) pass on both.
    
    ## Before approving
    
    The reply names only the GPUs validated at 7ee932ca. Add the 8060S and the CUDA compile check to it as they complete, or approve it as is.


## CUDA compile check 2026-11-30 (nvcc 12.8, compile and link only): fix-round head 7ee932ca

PASS at `7ee932ca43eee8c5fc73b58f066ca2e070cec8f2` (`moat-fix-145`), checked against upstream main `aac2e6ac21e6affaa46856eb434c95e6bca4a04a` (the commit the merge brought in) with the same recipe, so any difference is the port's. Host: the mi355 fleet host, nvcc 12.8 (V12.8.93) from `/usr/local/cuda-12.8`, host gcc 13.3, CMake 3.31.6, Ninja; no NVIDIA GPU, nothing was run. No platform state was changed. Fork clone and two worktrees (`cf-port` at 7ee932ca, `cf-up` at aac2e6ac) plus a fresh vcpkg clone (`bootstrap-vcpkg.sh -disableMetrics`) in the job's agent_space; nothing installed into shared paths.

Recipe: the one from "CUDA compile check at aeb9540d", per tree, with `-j16`:

```
export VCPKG_ROOT=<job>/agent_space/vcpkg VCPKG_MAX_CONCURRENCY=16; export PATH=/usr/local/cuda-12.8/bin:$PATH
cmake -B build-cuda -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON \
  -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-12.8 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build build-cuda -j16 --target CubbyFlow CUDATests CUDASPHSim -- -v
cmake --build build-cuda -j16      # extra: every default target
```

(`utils/timeit.sh CubbyFlow compile -- bash agent_space/scripts/build_cuda.sh <tree> <log>` for the first two steps.)

| | port 7ee932ca | upstream aac2e6ac |
|---|---|---|
| CubbyFlow, CUDATests, CUDASPHSim | 184/184 steps, exit 0 | 184/184 steps, exit 0 |
| NVCC device objects (`*_generated_*.cu.o`) | 21 | 21 |
| nvcc flags (FindCUDA `.cu.o.Release.cmake`) | `-gencode;arch=compute_75,code=sm_75 --std=c++17 -Wno-deprecated-gpu-targets -m64` | identical (`diff` empty) |
| warnings / errors | 2 / 0 | 2 / 0 |
| full default build (all 14 executables incl. UnitTests, ManualTests) | exit 0, 0 further warnings | exit 0, 0 further warnings |

The two warnings are the same on both trees: gcc `-Wattributes` "declared with greater visibility than the type of its field" from the host pass of `CUDAParticleSystemData3Tests.cu` and `CUDAPointHashGridSearcher3Tests.cu`, at `CUDAPointHashGridSearcher3.hpp:65` on the port and `:61` upstream (the port adds 4 lines above it). They are upstream's, already recorded at aeb9540d. As before, FindCUDA uses `sm_75` regardless of `CMAKE_CUDA_ARCHITECTURES` on both trees. HipCxx23Shim is not reached in the CUDA configure (0 mentions in the port's `CMakeConfigureLog.yaml`). Main's new MPM host C++ compiles in the CUDA configuration (it is in `libCubbyFlow.a`, and the full build covers its UnitTests). Fork clone after the builds: `git status --porcelain` shows only untracked `build-cuda/`.

Verdict: the CUDA path builds with nvcc the same way on the port as on upstream main; the port adds no errors and no warnings. Item 3 of "Owed at 7ee932ca" is done.

## Validation 2026-12-03 (windows-gfx1151, validator): fix-round head 7ee932ca

PASS at `7ee932ca43eee8c5fc73b58f066ca2e070cec8f2` (`moat-fix-145`, fast-forwarded from the fork's origin/moat-fix-145; `git rev-parse HEAD` = head_sha), AMD Radeon 8060S (gfx1151, wave32, 20 CUs), Windows 11, TheRock ROCm SDK (AMD clang 23.0.0git), CMake 3.31.10, Ninja, MSVC 14.50.35717 with the VS 2022 developer env scrubbed, vcpkg at D:/Develop/vcpkg. Fresh build directory `build_val2/`, `-j 6`, `ulimit -c 0`, each GPU program run once under `timeout 600`. Nothing pushed to the fork.

Commands (the 2026-11-20 recipe, `val_cfg.sh` / `val_build.sh` in the worktree's agent_space with `B=build_val2`):

```
utils/timeit.sh CubbyFlow compile -- bash agent_space/val_cfg.sh
utils/timeit.sh CubbyFlow compile -- bash agent_space/val_build.sh   # --target CubbyFlow CUDATests UnitTests CUDASPHSim -j 6
```

GPU-run safety read first: Tests/CUDATests has no repeat or stress loops; the only long loop is one 1000-step single-particle bounce in CUDAParticleSystemSolver3Tests.cu, and the arrays are tiny. No allocation near 2 GiB. CUDASPHSim is 13824 particles for `-f 5`. No repeats were run.

Evidence:
- Configure printed `Using reordered HIP runtime wrapper for C++23: .../build_val2/HipCxx23Shim` (same as 2026-11-20). Build 639/639, 0 warnings, 0 errors (-Werror). 35 HIP objects with `--offload-arch=gfx1151`; 777 `-std=` occurrences, all `c++23`.
- TheRock amdhip64_7.dll, amd_comgr.dll, hiprtc*.dll, rocm_kpack.dll and hipInfo.exe staged next to the exes. `hipInfo.exe`: AMD Radeon(TM) 8060S Graphics, gcnArchName gfx1151.
- `CUDATests.exe`: 35/35 test cases, 3170/3170 assertions PASS.
- `CUDASPHSim.exe -f 5`: 5 frames, 13824 particles, exit 0, 0 non-finite; mean z 0.25000, 0.23641, 0.21858, 0.20843, 0.20536 (identical to the Linux runs at this head).
- `UnitTests.exe` (CPU): 847/847 PASS in 171 suites (814 + main's 33 new MPM fluid tests).
- Integrity: `git -C projects/CubbyFlow/src status --porcelain` shows only untracked `build_gfx1151_b/`, `build_val/`, `build_val2/`. No hang, no GPU fault.
- CUDA gate: done at this head on Linux (nvcc compile check section above). jargon: `python utils/jargon.py --port CubbyFlow` clean. Docs unchanged by the delta.

## Fix round 2026-12-04 (linux-gfx90a, porter): CodeRabbit review

Why: CodeRabbit (a bot; no maintainer has commented) posted a CHANGES_REQUESTED review on #145 at 7ee932ca (review id 6194540241, 2026-12-04T18:30Z) with three findings: (a) the HIP-only `-Wno-reorder-ctor`/`-Wno-unused-private-field`/`-Wno-unused-variable` in `Builds/CMake/CompileOptions.cmake`, (b) the Windows HIP build fails with the documented command, (c) "HIP sources do not get the C++23 mode that the shim checks" (plus an unverified "Additional comment" asking for C/C++ compiler selection on Windows, covered by (b)). jeff ruled (2026-12-04) to address the docs, the warnings, and the CUDAArray2Tests sync check in one round.

Staging: `python3 utils/moatlib.py fix-branch CubbyFlow` -> `moat-fix-145`, base 7ee932ca (the moat-port tip after the previous round merged). Fresh clone of the fork into `projects/CubbyFlow/src`, `protect-fork` run, `git checkout -b moat-fix-145` at 7ee932ca, local `main` set to `upstream/main` aac2e6ac (not pushed). `set-state CubbyFlow linux-gfx90a porting`.

### Commits (moat-fix-145, 7ee932ca..831fcce5, pushed with `git push origin moat-fix-145`; moat-port untouched at 7ee932ca)

- `c0cc454b86` `Initialize GPU members in declaration order` (shared, no prefix): the diagnostic build (below) found -Wreorder-ctor at six sites, not one: the move constructors of CUDAParticleSystemData2 and 3 (`m_numberOfParticles...` listed before `m_neighborSearcher...`, which is declared first), and two functor constructors per file in CUDAPCISPHSolver2/3.cu (`m_densityErrors` listed before `m_densitiesPredicted`, declared the other way, at lines 45 and 219). Each initializer list is now in declaration order; no initializer reads another member, so behavior is unchanged.
- `3c590957e0` `Remove unused locals in the GPU sources` (shared, no prefix): six dead declarations, `auto neighborStarts = m_neighborStarts.View();` in CUDAParticleSystemData2/3::BuildNeighborLists and CUDASPHSystemData2/3::BuildNeighborListsAndUpdateDensities, and `size_t numberOfGrids = m_startIndexTable.Length();` in CUDAPointHashGridSearcher2/3::Build. Neither expression has side effects (`View()` constructs a `CUDAArrayView` from `*this`; `Length()` is a getter). As small and confined as the reorder fix, so done per jeff's condition.
- `76f174bfb1` `[ROCm] Drop the HIP reorder and unused-variable suppressions`: CompileOptions.cmake keeps only `$<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-private-field>`, comment rewritten for the single flag.
- `831fcce5c4` `[ROCm] Document the Windows HIP build`: Documents/Install.md, one paragraph, one `bat` block, one sentence after the Linux HIP block.

Item 3 of the ruling (CUDAArray2Tests sync check) needed no change: at 7ee932ca `Tests/CUDATests/CUDAArray2Tests.cu:331` already has `CHECK_EQ(cudaSuccess, cudaDeviceSynchronize());` after the second `arr.Resize(1, 9, 3.f)` (the port's diff against upstream main shows both added lines). The comment asking for it is from CodeRabbit's June review (id 4530625282, at commit 8b880139), already addressed then; the 2026-12-04 review does not raise it.

### Remaining suppression: -Wno-unused-private-field (left, per the ruling)

The diagnostic build reports it at: `m_mass` in the PCISPH pressure-force functor (CUDAPCISPHSolver2/3.cu:337; two-line fix each, delete the member and its initializer, the `m` parameter is still used for `m_massSquared`), and `m_neighborEnds` in `BuildNeighborListsFunc` (CUDAParticleSystemData2/3Func.hpp:142) and `BuildNeighborListsAndUpdateDensitiesFunc` (CUDASPHSystemData2/3Func.hpp:81). The `m_neighborEnds` fix either leaves an unused constructor parameter in four functors (-Wunused-parameter is not enabled, so it would compile, but it is a dangling API) or changes the four constructors and their four call sites in CUDAParticleSystemData2/3.cu and CUDASPHSystemData2/3.cu. Both are beyond "equally small and confined", so the flag stays. Note that upstream's own `Tests/CUDATests/CMakeLists.txt:30` and `Tests/UnitTests/CMakeLists.txt:26` add `-Wno-unused-variable` to their test targets; that is upstream's, untouched, and the library and CUDASPHSim objects now build without it.

### Windows docs: what was written and what the Windows validator must confirm

Text added after the Linux HIP paragraph:

    On Windows, the Visual Studio generator does not support HIP and CMake cannot mix MSVC with ROCm's clang, so use Ninja and the ROCm clang driver for all three languages, with `ROCM` set to the ROCm SDK root:
    set ROCM=C:/path/to/rocm
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1151 ^
        -DCMAKE_C_COMPILER=%ROCM%/lib/llvm/bin/clang.exe ^
        -DCMAKE_CXX_COMPILER=%ROCM%/lib/llvm/bin/clang++.exe ^
        -DCMAKE_HIP_COMPILER=%ROCM%/lib/llvm/bin/clang++.exe ^
        -DCMAKE_PREFIX_PATH=%ROCM%
    cmake --build build
    The executables are written to `build\bin` and need the HIP runtime DLLs (`amdhip64_7.dll`, `amd_comgr*.dll`) from the ROCm SDK next to them or on `PATH`.

Consistent with the Windows section: `cmake -S . -B build`, Release (Ninja is single-config, so `CMAKE_BUILD_TYPE` instead of `--config`), vcpkg through `VCPKG_ROOT` from the top of the document (not repeated), tests run as `build\bin\<exe>.exe`. The environment scrubbing of the 2026-11-20/12-03 recipe is not documented (stale vcpkg binary cache on that laptop). `libamdhip64.so.7` is still the soname in ROCm 10.2, so `amdhip64_7.dll` is current.

The Windows validator must confirm, with the documented command run as written from cmd.exe (not from bash):
1. `cmake --build build` with no `--target`: every Windows HIP build so far built only `CubbyFlow CUDATests UnitTests CUDASPHSim`. BUILD_TESTS and BUILD_EXAMPLES default ON, so the documented command also builds the other examples and ManualTests. If any of them fails on Windows HIP, that is a fork fix (or a `--target` in the doc), not a doc caveat.
2. Whether `HIP_DEVICE_LIB_PATH` is needed. The 2026-11-20 porter script exported `HIP_DEVICE_LIB_PATH=$ROCM_ROOT/lib/llvm/amdgcn/bitcode`; Linux builds with the same SDK layout do not set it. If the Windows build fails without it, the doc needs one more line.
3. `set ROCM=C:/path/to/rocm` with forward slashes and the `^` continuations in cmd.exe.
4. The layout assumption: `lib/llvm/bin/clang++.exe` is the ROCm SDK (TheRock) layout our validation used. The AMD HIP SDK installer puts clang at `%HIP_PATH%\bin\clang++.exe`; the doc says "ROCm SDK root" and does not cover that layout. A question for jeff, not a defect: whether to mention the HIP SDK installer.

### C++23 finding (c): does not apply

CMake uses `CXX_STANDARD` for a HIP target when `HIP_STANDARD` is unset, and `DEFAULT_PROJECT_OPTIONS` sets `CXX_STANDARD 23` on every HIP-bearing target. Checked in this round's build: `ninja -t commands | grep -- '-x hip'` gives 35 commands, all 35 with `-std=c++23` and `-Werror`, no other `-std=` value. The Windows validation on 2026-12-03 found the same (777 `-std=` occurrences, all `c++23`). No change made.

### Diagnostic build (suppressions removed, before the fixes)

Toolchain as in "Fix round 2026-11-30 (linux-gfx90a, porter)": TheRock ROCm 10.2.0 in the job venv (`$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/core/whl-next/ 'rocm[libraries,devel,device-gfx90a]==10.2.0'`), CMake 3.31.6, Ninja 1.13, g++ 13.3, fresh vcpkg clone + `bootstrap-vcpkg.sh -disableMetrics` in the job's agent_space. `agent_space/scripts/build_hip.sh <dir>` is the 2026-11-30 recipe with `-j32`:

```
ROCM=$($FLEET_VENV/bin/rocm-sdk path --root); export VCPKG_ROOT=<job>/agent_space/vcpkg VCPKG_MAX_CONCURRENCY=32
cmake -B <dir> -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=$ROCM/lib/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=$ROCM -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build <dir> -j32
```

With all three suppressions deleted, `build_hip.sh build-diag -- -k 0`: 18 -Werror diagnostics in 14 files (reorder-ctor 6, unused-variable 6, unused-private-field 6), all in `Sources/Core/CUDA/`; no test or example TU. After the fixes, with only `-Wno-unused-private-field` kept, the incremental rebuild was clean.

### Build and test at 831fcce5 (fresh build directory `build-port/`, the same tree as the commits)

- `utils/timeit.sh CubbyFlow compile -- bash agent_space/scripts/build_hip.sh build-port`: PASS, 421/421 steps, 35 HIP objects (35 `--offload-arch=gfx90a`), 0 warnings, 0 errors under `-Werror`. `-Wno-reorder-ctor`: 0 occurrences in build.ninja; `-Wno-unused-private-field`: 35 (the HIP objects); `-Wno-unused-variable`: only the upstream test-target flag. 406 `-std=` flags, all `c++23`.
- `utils/timeit.sh CubbyFlow test -- bash agent_space/scripts/run_tests.sh build-port cuda|sph|unit`, `ulimit -c 0`, `HIP_VISIBLE_DEVICES=1` (dispatcher's pin), one process at a time:
  - CUDATests: 35/35 test cases, 3170/3170 assertions PASS.
  - CUDASPHSim -f 5: 13824 particles, 5 frames, exit 0, 0 non-finite; mean z 0.25000, 0.23641, 0.21858, 0.20843, 0.20536 (identical to 7ee932ca on every platform).
  - UnitTests: 847/847 PASS in 171 suites.
- `git -C projects/CubbyFlow/src status --porcelain`: only untracked `build-diag/`, `build-port/`.
- `python3 utils/jargon.py --port CubbyFlow`: clean. `utils/prose.py` on all four commit messages: clean. ASCII only.
- `python3 utils/moatlib.py advance-head CubbyFlow 831fcce5c424128c47986586d0ea259d8d66b06f`; `classify 7ee932ca..831fcce5`: `class=mixed arch_independent=False inert=False` (device sources changed), so no carry-forward is possible. `set-state CubbyFlow linux-gfx90a delta-ported`.

### Owed at 831fcce5

1. Reviewer: the delta 7ee932ca..831fcce5 (four commits) and the draft below.
2. nvcc compile check of the CUDA path (mi355 host, the "CUDA compile check 2026-11-30" recipe): the delta changes six `.cu` files compiled by nvcc.
3. Validators: wave64 (linux-gfx90a or gfx950), wave32 (linux-gfx1100), then windows-gfx1151 last, which must build with the documented Windows command as written (the four checks above), not the scrubbed-environment script.

## Fix review PR draft (moat-fix-145 -> moat-port), for head d2075133 (was 4dfff189; commit list and compare link updated 2026-12-04 after the Windows documented-build fix)

Supersedes the 7ee932ca draft above (that round merged to moat-port on 2026-12-04). Open with `upstream.py --fix-review --apply --name CubbyFlow --title '<title>' --body-file <file>` only once `fix-ready` is True; update the validation lines as runs land.

Title: `CubbyFlow: answer CodeRabbit review (Windows HIP docs, HIP warnings)`

Body:

    CodeRabbit posted a review on the upstream PR (utilForever/CubbyFlow#145) at 7ee932ca; no maintainer has commented. This round answers it.
    
    Compare: https://github.com/AMD-Ecosystem/CubbyFlow/compare/7ee932ca43ee...d2075133886
    
    - c0cc454b `Initialize GPU members in declaration order` (the CUDAParticleSystemData2/3 move constructors and two functor constructors in each CUDAPCISPHSolver; fixes all six -Wreorder-ctor hits)
    - 3c590957 `Remove unused locals in the GPU sources` (six dead declarations; fixes all -Wunused-variable hits)
    - 76f174bf `[ROCm] Drop the HIP reorder and unused-variable suppressions` (-Wno-unused-private-field stays for the m_neighborEnds members; removing them changes four functor constructors and their callers)
    - 831fcce5 `[ROCm] Document the Windows HIP build` (Ninja and the ROCm clang driver for C, C++ and HIP, plus where the runtime DLLs go)
    - 370797f4 `[ROCm] Name all HIP runtime DLLs needed on Windows` (amdhip64_7.dll, amd_comgr*.dll and rocm_kpack.dll, copied next to the executables, since the driver's own amdhip64_7.dll in System32 is found before PATH)
    - 4dfff189 `Remove the unused mass member of ComputePressureForces` (the PCISPH pressure-force functor only reads the squared mass; no signature change)
    - 9feadf45 `Define _USE_MATH_DEFINES for ManualTests on every Windows compiler` (it was set only for MSVC, so the documented clang build failed on M_PI in HelloFluidSimTests.cpp)
    - d2075133 `Make cnpy's const char* operator+= a plain overload` (a second cnpy vcpkg port patch; MSVC and clang mangle the explicit specialization differently, so ManualTests.exe failed to link against the MSVC-built cnpy)
    
    Not changed: the sync check after the second Resize in CUDAArray2Tests.cu was already added in June, and the C++23 finding does not apply (CMake uses CXX_STANDARD for HIP when HIP_STANDARD is unset; all 35 HIP objects compile with -std=c++23).
    
    Validated at 4dfff189: AMD Instinct MI250X (gfx90a, Linux, ROCm 10.2) porter build, 421/421 steps with no warnings under -Werror, CUDATests 35/35 (3170 assertions), CUDASPHSim 5 frames with per-frame results identical to before, UnitTests 847/847. Owed: validator runs on wave64, wave32 and Windows (the Windows run builds with the documented command), and the nvcc compile check.
    
    ## Upstream reply
    
    I added a Windows HIP example to Documents/Install.md. It uses Ninja and the ROCm clang driver for C, C++ and HIP, because the Visual Studio generator does not support HIP and CMake will not mix MSVC with ROCm's clang. The reorder warnings are fixed at the source (members are now initialized in declaration order), and so are the unused locals, so the HIP build no longer passes -Wno-reorder-ctor or -Wno-unused-variable and still builds with -Werror. The unused mass member of the PCISPH pressure-force functor is removed too. -Wno-unused-private-field stays for the unused m_neighborEnds members of the neighbor-list functors, which cannot be removed without changing their constructors and callers. The sync check after the second Resize in CUDAArray2Tests.cu is already on the branch. The C++23 finding does not apply, since CMake falls back to CXX_STANDARD for HIP when HIP_STANDARD is unset, so every HIP object already compiles with -std=c++23.
    
    ## Before approving
    
    The reply says nothing about which GPUs were tested; add them once the validators pass. jeff's brief said "sync check added", but no sync check was added in this round because it was already there (CUDAArray2Tests.cu:331 at 7ee932ca), so the reply says that instead.

## Review 2026-12-05 (linux-gfx942, reviewer): CodeRabbit fix round 7ee932ca..831fcce5

Verdict: changes-requested (two findings, both in text; the code changes are sound). Scope: `git diff 7ee932ca...831fcce5` on `moat-fix-145` (4 commits, 10 files) plus the "Fix review PR draft ... for head 831fcce5" and its `## Upstream reply`. Fresh fork clone in `projects/CubbyFlow/src`; nothing pushed to the fork. The branch is current: 0 commits behind upstream main aac2e6ac (fetched from utilForever/CubbyFlow) and 0 behind the fork's `main` (itself an ancestor of aac2e6ac). `jargon.py --port CubbyFlow`, `prose.py` and `jargon.py -` on the draft body: clean.

### HIP compile check at 831fcce5 (compile and link only, no GPU run)

TheRock ROCm 10.2.0 in the job venv (`pip install --index-url https://stable.repo.amd.com/rocm/core/whl-next/ 'rocm[libraries,devel,device-gfx942]==10.2.0'`, AMD clang 24.0.0git), CMake 3.31.6, Ninja, fresh vcpkg clone. The 2026-12-04 porter recipe with `-j16`, `VCPKG_MAX_CONCURRENCY=16` and `-- -k 0`, BUILD_TESTS and BUILD_EXAMPLES ON (`utils/timeit.sh CubbyFlow compile -- bash agent_space/build_hip.sh`):

| | wave64 `-DCMAKE_HIP_ARCHITECTURES=gfx942` (`build-rv/`) | wave32 `gfx1100`, compile only (`build-rv32/`) |
|---|---|---|
| steps | 421/421, exit 0 | 421/421, exit 0 |
| warnings / errors | 0 / 0 | 0 / 0 |
| HIP objects (`-x hip`) | 35, all `--offload-arch=gfx942`, all `-Werror`, all `-std=c++23` | 35, all `--offload-arch=gfx1100`, all `-std=c++23` |
| `-Wno-reorder-ctor` in build.ninja | 0 | 0 |
| `-Wno-unused-private-field` | on the 35 HIP objects | same |
| `-Wno-unused-variable` on HIP objects | 8, exactly the 8 `Tests/CUDATests/*.cu` (upstream's own test-target flag) | same |

`git -C projects/CubbyFlow/src status --porcelain`: only untracked `build-rv/`, `build-rv32/`.

### Fact-checked and clean (no action)

- Reorder (c0cc454b): the new initializer order equals declaration order at all six sites (`CUDAParticleSystemData2/3.hpp:192-204`: the four protected neighbor members, then the private ones; the two PCISPH functors per file). Every initializer reads only a constructor parameter or `other.<member>` (each a distinct member of `other`); `m_massSquared(m * m)` reads the parameter. No initializer reads a member of `*this`, so every member's initial value is unchanged.
- Unused locals (3c590957): no remaining reference to the `neighborStarts` local or `numberOfGrids` in the six files. `CUDAArray::View()` (CUDAArray-Impl.hpp:444) builds a `CUDAArrayView` that only records pointer and size; `Length()` (CUDAArrayBase-Impl.hpp:80) is a pure getter. Neither sits under a `__CUDA_ARCH__` or HIP guard, so both paths lose the same dead code.
- Windows docs claims: "the Visual Studio generator does not support HIP" matches CMake 3.31 `CMakeDetermineHIPCompiler.cmake:8-10` (FATAL_ERROR unless a Make or Ninja generator); "CMake cannot mix MSVC with ROCm's clang" matches `Platform/Windows-Clang.cmake:175-186` ("mixes Clang and MSVC ... Use either Clang or MSVC as the compiler for all of C, C++, and/or HIP"). The C/CXX/HIP trio (`clang.exe`, `clang++.exe`, `clang++.exe`, GNU driver), Ninja and vcpkg via `VCPKG_ROOT` match the 2026-11-20 and 2026-12-03 recipes; the `bat` fence and `cmake -S . -B build` match upstream's Windows section.
- Sync check claim: `Tests/CUDATests/CUDAArray2Tests.cu:331` `CHECK_EQ(cudaSuccess, cudaDeviceSynchronize());` comes from 9c901552 (2026-06-19, "[ROCm] Sync after the second resize-with-fill in CUDAArray2 test"), an ancestor of the published tip 7ee932ca. "Already on the branch" is accurate.
- C++23 claim: confirmed, 35/35 HIP objects at `-std=c++23` in both builds above.
- Commit hygiene: titles <= 72; c0cc454b and 3c590957 carry no prefix and name no HIP or ROCm (clang and nvcc only); 76f174bf and 831fcce5 are ROCm-specific and prefixed; bodies disclose the agent ("Authored with Claude."), no trailer, Test Plans with literal commands.

### Finding 1: the runtime DLL sentence names an incomplete set and an unvalidated location (Documents/Install.md:127)

`The executables ... need the HIP runtime DLLs (amdhip64_7.dll, amd_comgr*.dll) from the ROCm SDK next to them or on PATH.`

- Incomplete: the HIP runtime also loads `rocm_kpack`. On ROCm 10.2 `readelf -d libamdhip64.so.7` lists `NEEDED librocm_kpack.so.0` beside `libamd_comgr.so.3`, and every Windows run in these notes copied `rocm_kpack.dll` with the other two (2026-11-20 porter recipe "Copy TheRock runtime DLLs ...", and the 2026-11-20 and 2026-12-03 validations: `amdhip64_7.dll, amd_comgr.dll, hiprtc*.dll, rocm_kpack.dll`). A reader who copies only the two named DLLs gets a DLL-load failure.
- "or on PATH" was never validated and does not do what it says on a machine with the Radeon driver: Windows searches the application directory, then System32, then PATH, and the driver installs its own `amdhip64_7.dll` in System32, so a PATH entry never wins. The validations copied the DLLs next to the executables "to override System32's Adrenalin amdhip64" (2026-11-20). The `cuda-to-rocm` windows.md entry "Use TheRock ROCm, not the Windows HIP SDK" describes what a mixed runtime does.

Fix (a new fork commit on `moat-fix-145`): name `amdhip64_7.dll`, `amd_comgr*.dll` and `rocm_kpack.dll`, and say to copy them next to the executables (drop "or on PATH"), for example: "The executables are written to `build\bin`; copy the HIP runtime DLLs from the ROCm SDK (`amdhip64_7.dll`, `amd_comgr*.dll`, `rocm_kpack.dll`) next to them, since a copy the GPU driver installed in System32 would otherwise be loaded first." Whether `hiprtc*.dll` is needed was never isolated (CubbyFlow does not use hiprtc); the Windows validator should copy only the documented set and record the result.

### Finding 2: the reply overstates why -Wno-unused-private-field stays (draft `## Upstream reply`)

"-Wno-unused-private-field stays because removing those fields would change the neighbor-list functor constructors." That holds for `m_neighborEnds` (CUDAParticleSystemData2/3Func.hpp:142, CUDASPHSystemData2/3Func.hpp:81), not for the other two hits: `m_mass` in `ComputePressureForces` (CUDAPCISPHSolver2.cu:337, CUDAPCISPHSolver3.cu:337) is unused (its only other occurrence is the initializer at :287), and removing it deletes the member and its initializer with no signature change (the `m` parameter still feeds `m_massSquared`). A maintainer who checks finds the stated reason false for those two. Fix: reword the reply to the true scope, e.g. "-Wno-unused-private-field stays for the unused m_neighborEnds members of the neighbor-list functors, which cannot be removed without changing their constructors and callers." (or remove the two `m_mass` members in a shared commit; the flag stays either way). The 76f174bf commit body has the same overstatement; that commit is pushed and must not be rewritten, so the reply is where the accurate statement goes.

### Owed after the fix

Re-review of the new delta, then the validators on wave64, wave32 and windows-gfx1151 last (documented command as written, the porter's four Windows checks, copying only the documented DLL set), and the separate nvcc compile check.

## Fix round 2026-12-05 (linux-gfx90a, porter): reviewer findings at 831fcce5

Answers both findings of "Review 2026-12-05 (linux-gfx942, reviewer)". `set-state CubbyFlow linux-gfx90a porting` (lock taken), `fix-branch CubbyFlow` -> `moat-fix-145`, base 7ee932ca. Fresh fork clone in `projects/CubbyFlow/src`, `protect-fork` run, local `main` set to `upstream/main` (aac2e6ac, not pushed) for jargon.

### Commits (moat-fix-145, 831fcce5..4dfff189, pushed with `git push origin moat-fix-145`; moat-port untouched at 7ee932ca)

- `370797f493` `[ROCm] Name all HIP runtime DLLs needed on Windows` (finding 1): Documents/Install.md:127 now reads "The executables are written to `build\bin`; copy the HIP runtime DLLs from the ROCm SDK (`amdhip64_7.dll`, `amd_comgr*.dll`, `rocm_kpack.dll`) next to them, since a copy the GPU driver installed in System32 would otherwise be loaded first." "or on PATH" dropped. Evidence: `readelf -d <venv>/lib/python3.11/site-packages/_rocm_sdk_core/lib/libamdhip64.so.7 | grep NEEDED` (ROCm 10.2.0) lists `librocm_kpack.so.0`, `libamd_comgr.so.3`, `libhsa-runtime64.so.1` and `librocprofiler-register.so.0`; the last two have no separate DLL in the Windows runs, which worked with amdhip64_7, amd_comgr, hiprtc* and rocm_kpack copied. Whether hiprtc*.dll is needed is still not isolated; the Windows validator should copy only the documented three and record the result.
- `4dfff189cb` `Remove the unused mass member of ComputePressureForces` (finding 2, shared, no prefix): deletes `float m_mass;` and its `m_mass(m)` initializer from `ComputePressureForces` only (CUDAPCISPHSolver2.cu and 3.cu, the functor at ~:280-345). The constructor keeps `float m`, which feeds `m_massSquared(m * m)`; no caller changes. The other three functors in those files read `m_mass` and keep it. `-Wno-unused-private-field` stays (the four `m_neighborEnds` members still need it).
- Draft `## Upstream reply` corrected: the flag's reason now names only the neighbor-list `m_neighborEnds` members, and the reply mentions the removed mass member. Commit list, compare link and validated head in the draft updated to 4dfff189. The 76f174bf commit body keeps its overstatement (pushed, not rewritten); the reply and the draft list are where the accurate statement goes.

### Build and test at 4dfff189 (fresh build directory `build-port/`; tree built and tested before committing, identical to the commits)

Toolchain: TheRock ROCm 10.2.0 installed into the job venv (`$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/core/whl-next/ 'rocm[libraries,devel,device-gfx90a]==10.2.0'`; the venv came with 10.1.0, pip warns about the stale 10.1.0 device packages of other arches, harmless for gfx90a), CMake 3.31.6, Ninja, g++ 13.3, fresh vcpkg clone + `bootstrap-vcpkg.sh -disableMetrics` in agent_space. `agent_space/scripts/build_hip.sh <dir>` is the 2026-11-30 recipe with `-j32` (see "Diagnostic build" in the 2026-12-04 entry).

- `utils/timeit.sh CubbyFlow compile -- bash agent_space/scripts/build_hip.sh build-port`: PASS, 421/421 steps, 0 warnings, 0 errors. 35 HIP objects (`ninja -t commands | grep -- '-x hip'`), all 35 with `-Werror`. build.ninja: `-Wno-unused-private-field` 35 (the HIP objects), no `-Wno-reorder-ctor`.
- `utils/timeit.sh CubbyFlow test -- bash agent_space/scripts/run_tests.sh build-port cuda|sph|unit`, `ulimit -c 0`, `HIP_VISIBLE_DEVICES=1` (dispatcher's pin), one process at a time:
  - CUDATests: 35/35 test cases, 3170/3170 assertions PASS.
  - CUDASPHSim -f 5 (scratch dir): 13824 particles, 5 frames, exit 0, 0 non-finite; mean z 0.25000, 0.23641, 0.21858, 0.20843, 0.20536 (identical to 831fcce5).
  - UnitTests: 847/847 PASS in 171 suites.
- `git -C projects/CubbyFlow/src status --porcelain`: only untracked `build-port/`.
- `python3 utils/jargon.py --port CubbyFlow`: clean. `utils/prose.py` on both commit messages and the draft body: clean; `jargon.py -` on the draft body: clean. ASCII only.
- `python3 utils/moatlib.py advance-head CubbyFlow 4dfff189cbe7cb71092d5ece1045d0f99ca1c2e4`; `classify 831fcce5..4dfff189`: `class=mixed arch_independent=False inert=False` (the two .cu files). `set-state CubbyFlow linux-gfx90a delta-ported`.

### Owed at 4dfff189

1. Reviewer: the delta 7ee932ca..4dfff189 (six commits; 831fcce5..4dfff189 is new) and the updated draft.
2. nvcc compile check of the CUDA path (mi355 host): the delta changes `.cu` files compiled by nvcc.
3. Validators: wave64, wave32 (linux-gfx1100), then windows-gfx1151 last with the documented command as written, copying only the three documented DLLs.

## Review 2026-12-05 (linux-gfx942, reviewer): re-review at 4dfff189

Verdict: review-passed. Scope: `git diff 831fcce5..4dfff189` on `moat-fix-145` (370797f4, 4dfff189) read in full, the whole round `7ee932ca..4dfff189` (6 commits, 10 files, +37/-39) re-read once, and the "Fix review PR draft ... for head 4dfff189" with its `## Upstream reply`. Fresh fork clone in `projects/CubbyFlow/src` at `origin/moat-fix-145` = 4dfff189 (`git ls-remote`), `moat-port` = 7ee932ca; nothing pushed to the fork. 0 commits behind upstream main aac2e6ac.

### Earlier findings: both resolved

- Finding 1 (DLL sentence): Documents/Install.md:127 now names `amdhip64_7.dll`, `amd_comgr*.dll`, `rocm_kpack.dll` and says to copy them next to the executables; "or on PATH" is gone. Names match what the Windows runs staged from the ROCm SDK (`amdhip64_7.dll`, `amd_comgr.dll`, `rocm_kpack.dll`; the glob covers the unsuffixed comgr name) and the `cuda-to-rocm` windows.md entry "Stage the ROCm runtime next to the .exe, kpack included". The reason given (application directory, then System32, then PATH; the driver ships its own `amdhip64_7.dll` in System32) is accurate. One sentence, backticked file names, same register as the paragraph above it and upstream's Windows section. `hiprtc*.dll` is still not isolated; the Windows validator copies only the documented three.
- Finding 2 (reply overstatement): the reply now limits the flag's reason to the `m_neighborEnds` members, and 4dfff189 removed the two `m_mass` members.

### Checked and clean

- m_mass removal (4dfff189): in both CUDAPCISPHSolver2.cu and 3.cu, `ComputePressureForces` drops `float m_mass;` and `m_mass(m)` only. `m_massSquared(m * m)` still reads the same constructor parameter `m`; the constructor signature and its one call site (:417, `ComputePressureForces(mass, h, ...)`) are unchanged. In that class `operator()` reads only `m_massSquared` (:327). The other `m_mass` readers are separate classes that keep their member: InitializeBuffersAndComputeForces (:67, :88), TimeIntegration (:156), ComputeDensityError (:247). No other file names `ComputePressureForces`. Behavior of every functor is the same; the 2D and 3D edits are identical.
- No unused private field other than `m_neighborEnds` remains: every one of the 35 HIP compile commands from `ninja -t commands`, re-run `-fsyntax-only` with `-Wno-unused-private-field` removed, reports exactly `m_neighborEnds` at CUDAParticleSystemData2/3Func.hpp:142 and CUDASPHSystemData2/3Func.hpp:81 and nothing else. So the reply's "-Wno-unused-private-field stays for the unused m_neighborEnds members" is exact.
- Rest of the round (c0cc454b, 3c590957, 76f174bf, 831fcce5): unchanged by the delta; the 2026-12-05 review's checks still hold.
- Upstream reply, claim by claim: Windows example (Ninja, ROCm clang for C/C++/HIP; generator and MSVC-mix reasons per CMake 3.31 sources, as checked last review); reorder and unused locals fixed at the source, no `-Wno-reorder-ctor` (0 in build.ninja) and no port-added `-Wno-unused-variable` (the 8 `Tests/CUDATests/*.cu` objects still get upstream's own test-target flag, which the porter's notes record), `-Werror` build clean (below); mass member removed; `m_neighborEnds` reason exact (above); CUDAArray2Tests.cu:331 sync check present since 9c901552; C++23 (35/35 HIP objects `-std=c++23`, no other `-std=`). All accurate.
- Commits: titles 54 and 50 chars. 370797f4 is ROCm-specific documentation and carries `[ROCm]`; 4dfff189 is a shared-code fix with no HIP/ROCm-specific lines and carries no prefix. Bodies give the rationale, "Authored with Claude.", no trailer, Test Plans with literal commands in fences. The 370797f4 Test Plan's `readelf -d <rocm>/lib/libamdhip64.so.7 | grep NEEDED` reproduces on ROCm 10.2.0 here (`librocm_kpack.so.0`, `libamd_comgr.so.3`, plus `libhsa-runtime64.so.1`, `librocprofiler-register.so.0`). ASCII only.
- `python3 utils/jargon.py --port CubbyFlow`: clean. `utils/prose.py` on both new commit messages and on the draft body: clean. `jargon.py -` on the draft body and on the reply alone: clean.

### HIP compile check at 4dfff189 (compile and link only, no tests run)

TheRock ROCm 10.2.0 in the job venv (`$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/core/whl-next/ 'rocm[libraries,devel,device-gfx942]==10.2.0'`), CMake 3.31.6, Ninja, fresh vcpkg clone. The 2026-11-30 Linux recipe with `-DCMAKE_HIP_ARCHITECTURES=gfx942`, BUILD_TESTS and BUILD_EXAMPLES ON, `-j16`, `VCPKG_MAX_CONCURRENCY=16`, `-- -k 0`, fresh `build-rv/` (`utils/timeit.sh CubbyFlow compile -- bash agent_space/build_hip.sh`): 421/421 steps, exit 0, 0 warnings, 0 errors. 35 HIP objects, all `--offload-arch=gfx942`, all `-Werror`, all `-std=c++23`; `-Wno-unused-private-field` on the 35 HIP objects; `-Wno-reorder-ctor` 0. `git -C projects/CubbyFlow/src status --porcelain`: only untracked `build-rv/`.

### Owed after this review

Validators on wave64, wave32 and windows-gfx1151 last (the documented Windows command as written, the porter's four Windows checks, copying only the three documented DLLs), then the fix review PR.

## Validation 2026-12-04 (linux-gfx1100, validator): fix-round head 4dfff189

PASS at `4dfff189cbe7cb71092d5ece1045d0f99ca1c2e4` (`moat-fix-145`; `git ls-remote` gives the same sha, `moat-port` still 7ee932ca), AMD Radeon Pro W7800 48GB (gfx1100, wave32), `HIP_VISIBLE_DEVICES=1` (the dispatcher's pin), `ulimit -c 0`, one GPU process at a time. Full rebuild and real-GPU run, no carry-forward: `classify 7ee932ca..4dfff189` gives `class=mixed arch_independent=False inert=False` (CompileOptions.cmake and eight `Sources/Core/CUDA/*.cu`).

Fresh clone `git clone --branch moat-fix-145 --single-branch https://github.com/AMD-Ecosystem/CubbyFlow.git projects/CubbyFlow/src`, `git rev-parse HEAD` = head_sha, `moatlib.py protect-fork CubbyFlow` (hook installed), fresh build directory `build-val/`. Toolchain identical to this platform's 7ee932ca run: TheRock ROCm 10.1.0 wheels from the image's base Python env (`rocm-sdk path --root`, `rocm-sdk-device-gfx1100 10.1.0`), AMD clang 24.0.0git (ROCm/llvm-project d6f6cb6918), CMake 3.31.6, Ninja 1.13, g++ 13.3, fresh vcpkg clone + `bootstrap-vcpkg.sh -disableMetrics` in agent_space. Recipe (`agent_space/scripts/build_hip_val.sh`):

```
ROCM=$(rocm-sdk path --root); export VCPKG_ROOT=<job>/agent_space/vcpkg VCPKG_MAX_CONCURRENCY=32
cmake -B build-val -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
## Validation 2026-12-04 (linux-gfx90a, validator): fix-round head 4dfff189

PASS at `4dfff189cbe7cb71092d5ece1045d0f99ca1c2e4` (`moat-fix-145`; `git ls-remote` gives moat-fix-145 = 4dfff189, moat-port = 7ee932ca, nothing pushed to the fork), AMD Instinct MI250X / MI250 (gfx90a), `HIP_VISIBLE_DEVICES=1` (the dispatcher's pin), `ulimit -c 0`, one GPU process at a time. `classify 7ee932ca..4dfff189`: `class=mixed arch_independent=False inert=False` (CompileOptions.cmake and eight `Sources/Core/CUDA/*.cu`), so a full revalidation, no carry-forward.

Setup: fresh fork clone of `moat-fix-145` into `projects/CubbyFlow/src` (`git rev-parse HEAD` = head_sha), `python3 utils/moatlib.py protect-fork CubbyFlow` (hook installed), local `main` set to `upstream/main` aac2e6ac (not pushed) for jargon. Toolchain as in the 7ee932ca run: TheRock ROCm 10.2.0 installed into the job venv (`$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/core/whl-next/ 'rocm[libraries,devel,device-gfx90a]==10.2.0'`; the venv came with 10.1.0), `rocm-sdk version` = 10.2.0, `AMD clang version 24.0.0git (ROCm/llvm-project bdc35841c97f)`, CMake 3.31.6, Ninja, g++ 13.3, fresh vcpkg clone + `bootstrap-vcpkg.sh -disableMetrics` in the job's agent_space (26 packages restored from the host's vcpkg binary cache).

### Build (fresh `build-val/`)

```
ROCM=$($FLEET_VENV/bin/rocm-sdk path --root); export VCPKG_ROOT=<job>/agent_space/vcpkg VCPKG_MAX_CONCURRENCY=32
cmake -B build-val -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=$ROCM/lib/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=$ROCM -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build build-val -j32
```

- Build: `utils/timeit.sh CubbyFlow compile -- bash agent_space/scripts/build_hip_val.sh`: PASS, 421/421 steps, 0 warnings, 0 errors under `-Werror`. `ninja -t commands`: 35 HIP objects, 35 `--offload-arch=gfx1100`, 35 `-Werror`, 35 `-std=c++23`; 406 `-std=` flags in total, all `c++23`. build.ninja: `-Wno-reorder-ctor` 0, `-Wno-unused-private-field` 35 (the HIP objects); `-Wno-unused-variable` on 8 HIP objects only, the `Tests/CUDATests/*.cu` objects carrying upstream's own test-target flag. HipCxx23Shim inert (one mention in `CMakeConfigureLog.yaml`, no `build-val/HipCxx23Shim/`).
- `utils/timeit.sh CubbyFlow test -- bash agent_space/scripts/run_tests_val.sh cuda|sph|unit`:
  - `build-val/bin/CUDATests`: 35/35 test cases, 3170/3170 assertions PASS.
  - `build-val/bin/CUDASPHSim -f 5` (scratch dir): 13824 particles, 5 frames, exit 0, 0 non-finite; mean z 0.25000, 0.23641, 0.21858, 0.20843, 0.20536 (identical to 7ee932ca and to gfx90a at 4dfff189). x,y = FLT_MAX as in the known non-issue above.
  - `build-val/bin/UnitTests` (CPU): 847/847 PASS in 171 suites, 0 FAILED.
- Integrity: `git -C projects/CubbyFlow/src status --porcelain` shows only untracked `build-val/`. `amd-smi process -g 1` after the runs: no processes.
- CUDA no-regression gate: not run here, this host has no CUDA toolkit. The nvcc compile check at 4dfff189 (mi355 host) is still owed.
- jargon / docs: local `main` in the fork clone set to upstream main `aac2e6ac` (not pushed), then `python3 utils/jargon.py --port CubbyFlow`: clean. `Documents/Install.md` has the Linux USE_HIP section and the new Windows HIP paragraph (lines 104-127); the Windows command is the windows-gfx1151 validator's to run as written.
- `moatlib.py set-state CubbyFlow linux-gfx1100 completed`; wave32 gate satisfied at 4dfff189. `fix-ready CubbyFlow`: False; linux-gfx90a, linux-gfx950 and windows-gfx1151 records are at older heads, so wave64 and windows are still owed at 4dfff189.
Run as `utils/timeit.sh CubbyFlow compile -- bash agent_space/scripts/build_hip_val.sh`: PASS, 421/421 steps, exit 0, 0 warnings, 0 errors under `-Werror` (no `warning` or `error` in the log).

- `ninja -t commands | grep -- '-x hip'`: 35 HIP objects, all 35 with `--offload-arch=gfx90a`, `-Werror` and `-std=c++23`. build.ninja: 406 `-std=` flags, all `c++23`.
- `-Wno-reorder-ctor`: 0 in build.ninja. `-Wno-unused-private-field`: 35 (the HIP objects). `-Wno-unused-variable`: only on upstream's own test targets (`Tests/CUDATests/CMakeLists.txt:30`, `Tests/UnitTests/CMakeLists.txt:26`; 9 CUDATests and 152 UnitTests compile commands, 8 of them HIP objects in CUDATests); no library or CUDASPHSim object carries it.
- HipCxx23Shim inert: one try_compile from `HipCxx23Shim.cmake:24` in `CMakeConfigureLog.yaml`, no `Using reordered HIP runtime wrapper` line, no `build-val/HipCxx23Shim/`.

### Tests (`utils/timeit.sh CubbyFlow test -- bash agent_space/scripts/run_tests_val.sh cuda|sph|unit`)

- `build-val/bin/CUDATests`: 35/35 test cases, 3170/3170 assertions PASS.
- `build-val/bin/CUDASPHSim -f 5` (scratch dir): 13824 particles, 5 frames, exit 0, 0 non-finite values; mean z per frame 0.25000, 0.23641, 0.21858, 0.20843, 0.20536 (identical to 7ee932ca and 4dfff189 porter runs; x,y = FLT_MAX, the known empty-container non-issue).
- `build-val/bin/UnitTests` (CPU): 847/847 PASS in 171 suites.
- `amd-smi process -g 1` after the runs: no processes.

### Integrity, jargon, docs

- `git -C projects/CubbyFlow/src status --porcelain`: only untracked `build-val/`.
- `python3 utils/jargon.py --port CubbyFlow`: clean.
- Documents/Install.md documents the Linux `USE_HIP=ON` build (:104-109) and now the Windows HIP build (:115-127); the Windows command itself is for the windows-gfx1151 validator to run as written.

### CUDA no-regression gate

Not run here: this host has no CUDA toolkit (no nvcc, no `/opt/conda/envs/cuda-12.8`, no `/usr/local/cuda`). Still owed at 4dfff189 (mi355 host, the "CUDA compile check 2026-11-30" recipe): the round changes `.cu` files nvcc compiles.

### Verdict: PASS -> completed at `4dfff189cbe7cb71092d5ece1045d0f99ca1c2e4` (satisfies wave64)

Owed: wave32 (linux-gfx1100), the nvcc compile check, then windows-gfx1151 last with the documented command as written.

## Validation 2026-12-04 (windows-gfx1151, validator): fix-round head 4dfff189, documented build

FAIL (plain validation-failed) at `4dfff189cbe7cb71092d5ece1045d0f99ca1c2e4` (`moat-fix-145`, fast-forwarded from origin; `git rev-parse HEAD` = head_sha; tracked tree clean; protect-fork hook present; nothing pushed to the fork). AMD Radeon 8060S (gfx1151), Windows 11, TheRock ROCm SDK `D:/Develop/TheRock/.venv/Lib/site-packages/_rocm_sdk_devel`, Ninja 1.13.2, vcpkg D:/Develop/vcpkg. Per the brief the run stopped at the first failure of the documented build: no GPU program and no CPU test was run at this head.

The documented command (Documents/Install.md at 4dfff189), run from cmd.exe as `agent_space/doc_build.bat` (substituted only `%ROCM%`, `build` -> `build_doc`, plus `-j 6`; no BUILD_TESTS/BUILD_EXAMPLES flags because both default ON):

```
set ROCM=D:/Develop/TheRock/.venv/Lib/site-packages/_rocm_sdk_devel
cmake -S . -B build_doc -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1151 ^
    -DCMAKE_C_COMPILER=%ROCM%/lib/llvm/bin/clang.exe ^
    -DCMAKE_CXX_COMPILER=%ROCM%/lib/llvm/bin/clang++.exe ^
    -DCMAKE_HIP_COMPILER=%ROCM%/lib/llvm/bin/clang++.exe ^
    -DCMAKE_PREFIX_PATH=%ROCM%
cmake --build build_doc -j 6
```

Added to the .bat (not in the doc): `set VCPKG_ROOT=D:/Develop/vcpkg` (the doc's top section documents it), TMP/TEMP under agent_space, and a PATH prepend of CMake 3.31.10 (machine artifact, see finding C).

### Result of the documented build: FAILS on a default target

Configure passed. The default `cmake --build` (807 steps, no `--target`) fails at step 569:

```
Tests/ManualTests/HelloFluidSimTests.cpp:49:38: error: use of undeclared identifier 'M_PI'
Tests/ManualTests/HelloFluidSimTests.cpp:49:64: error: use of undeclared identifier 'M_PI'
```

Cause: `Tests/ManualTests/CMakeLists.txt:30` defines `_USE_MATH_DEFINES` (for `M_PI`) only inside the MSVC branch; with clang on Windows `<cmath>` (MSVC UCRT) does not declare `M_PI` without it. The file is upstream's (the port's diff to Tests/ManualTests does not touch HelloFluidSimTests.cpp or this line); it is the 1 of 35 HIP-free test TUs that breaks. A rebuild with `-- -k 0` and a clean MSVC environment (below) shows it is the ONLY remaining failure: every other default target (CubbyFlow, CUDATests, UnitTests, CUDASPHSim, SPHSim, HelloFluidSim, HybridLiquidSim, LevelSetLiquidSim, Obj2Sdf, Particles2Obj, Particles2Xml, SmokeSim, MemPerfTests, TimePerfTests) linked. Only ManualTests.exe is missing. This is the porter's check item 1: a fork fix (define `_USE_MATH_DEFINES` for the clang-on-Windows case, e.g. widen the `if (MSVC)` guard or add it under `WIN32`) or a `--target` in the doc. Not a doc caveat.

### Findings against the documented text

- A. `HIP_DEVICE_LIB_PATH` is NOT needed: configure and all 35 HIP objects (`--offload-arch=gfx1151`) built with no ROCM_PATH, HIP_PATH or HIP_DEVICE_LIB_PATH in the environment (the earlier porter script exported them). Porter check 2 closed: no extra doc line.
- B. `set ROCM=D:/...` with forward slashes and the `^` continuations work in cmd.exe as written (check 3 closed). Layout check 4 stays a question for jeff (TheRock layout only).
- C. Machine artifacts, not something a user hits: (1) the PATH `cmake` here is 3.31.0 and the project requires 3.31.6 ("CMake 3.31.6 or higher is required", a clear message); worked around with the vcpkg-cached 3.31.10. (2) With the shell's stale Visual Studio 2022 BuildTools environment (INCLUDE/LIB of MSVC 14.44) the first build also failed to link UnitTests, TimePerfTests, LevelSetLiquidSim, Obj2Sdf, Particles2Obj and SmokeSim with `lld-link: error: undefined symbol: __std_find_last_not_of_trivial_pos_1`: the vcpkg binary cache on this laptop holds libraries built with MSVC 14.50 (VS 18) and 14.44 STL import libs lack that symbol. The same problem as the 2025/2026-11 runs. Rebuilt in place with INCLUDE, LIB, LIBPATH, EXTERNAL_INCLUDE, VCINSTALLDIR, VSINSTALLDIR cleared and VCToolsInstallDir pointed at VS 18 14.50.35717 (`agent_space/doc_build_scrub.bat`, `-- -k 0`): all six link failures vanished. A user with a consistent VS install and a fresh vcpkg cache does not hit it.
- D. DLL step (the three documented DLLs only) was NOT exercised: the run stopped at the failed build, per the brief. Still owed.

### Owed

Porter: fix the ManualTests `M_PI` build break on Windows HIP (or change the documented command to build named targets; the first is preferred, since the doc's single `cmake --build build` is the user-facing promise). Then the Windows validator re-runs the documented command from a fresh directory, copies the three DLLs, and runs CUDATests (35/35, 3170/3170), CUDASPHSim -f 5 and UnitTests (847/847). The fix touches CMake/test build files only, so Linux evidence is likely carried by the classifier; the Windows run is a full one.

## Port 2026-12-04 (windows-gfx1151, porter): documented Windows build fixes, head 4dfff189 -> d2075133

Answers the windows-gfx1151 validation failure at 4dfff189 (ManualTests `M_PI`). Two commits appended to `moat-fix-145` (plain push, 4dfff189..d2075133; `moat-port` untouched at 7ee932ca):

- 9feadf45 `Define _USE_MATH_DEFINES for ManualTests on every Windows compiler`: Tests/ManualTests/CMakeLists.txt now does `add_definitions(-D_USE_MATH_DEFINES)` under `if (WIN32)`; the MSVC `/wd` flags stay in the MSVC branch. MSVC gets the same define as before; Linux/macOS unchanged.
- d2075133 `Make cnpy's const char* operator+= a plain overload`: with the M_PI fix, the build got further and ManualTests.exe failed to LINK (`lld-link: error: undefined symbol: ... cnpy::operator+=<char const *>(std::vector<char>&, char const *const)`). Cause: a real MSVC/clang Microsoft-ABI mangling difference. cnpy declares `template<> operator+=(std::vector<char>&, const char*)` as an explicit specialization of `template<typename T> operator+=(std::vector<char>&, const T)`. MSVC mangles it `??$?YPEBD@cnpy@@...AEAV12@PEBD@Z` (param `const char*`, checked with llvm-nm on vcpkg's cnpy.lib); clang (AMD clang 23.0.0git from TheRock) mangles the same specialization `...AEAV12@QEBD@Z` (`const char* const`) even for its own definition (checked on a 6-line TU). vcpkg builds cnpy with MSVC, so any clang-on-Windows build of ManualTests fails to link. This was never reached before because the M_PI compile error stopped the build first. Fix: a second patch in upstream's own overlay port (`Libraries/cnpy/fix-const-char-overload.patch`, listed in `portfile.cmake`) turns the specialization into a non-template overload (header declaration and cnpy.cpp definition); clang then references `??Ycnpy@@...PEBD@Z`, which MSVC's patched cnpy.cpp exports. The `std::string` specialization mangles the same under both and is left alone. Overload resolution is unchanged for literals/`const char*`; `char*` and other types still use the template as before. This is scope beyond the brief (which named only the CMake define); needed for the brief's own acceptance criterion (whole default build completes).

Build (compile only, no GPU programs run), from cmd.exe, the validator's `doc_build_scrub.bat` environment scrub (stale VS 14.44 INCLUDE/LIB cleared, VCToolsInstallDir -> VS 18 14.50.35717, CMake 3.31.10 first on PATH, VCPKG_ROOT=D:/Develop/vcpkg) plus the documented configure, into a fresh directory each time (`agent_space/doc_build_fix.bat`, `agent_space/doc_build_fix2.bat`, wrapped in `utils/timeit.sh CubbyFlow compile`):

```
set ROCM=D:/Develop/TheRock/.venv/Lib/site-packages/_rocm_sdk_devel
cmake -S . -B build_fix2 -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1151 ^
    -DCMAKE_C_COMPILER=%ROCM%/lib/llvm/bin/clang.exe ^
    -DCMAKE_CXX_COMPILER=%ROCM%/lib/llvm/bin/clang++.exe ^
    -DCMAKE_HIP_COMPILER=%ROCM%/lib/llvm/bin/clang++.exe ^
    -DCMAKE_PREFIX_PATH=%ROCM%
cmake --build build_fix2 -j 6
```

- With only 9feadf45 (`build_fix`): all compiles pass (M_PI gone), stopped at 794/807 on the ManualTests.exe link error above.
- With d2075133 (`build_fix2`): vcpkg rebuilt cnpy from the overlay (new package ABI 6feb4fef...), 807/807, 0 errors, exit 0; bin/ has all 14 executables including ManualTests.exe, CUDATests.exe, UnitTests.exe, CUDASPHSim.exe.
- `python utils/jargon.py --port CubbyFlow` (local main = aac2e6ac): clean.

Owed: the cnpy patch also changes what Linux builds of cnpy compile (vcpkg rebuilds it from the overlay there too), so Linux arches need a real rebuild, not a source-class carry-forward on the cnpy part; the nvcc compile check (mi355) at d2075133; the Windows validator's full run (fresh documented build, copy the three DLLs, CUDATests, CUDASPHSim -f 5, UnitTests). The fix review PR draft's commit list and compare link now name d2075133; its `## Upstream reply` does not mention these two build fixes and the "Validated at" line still names 4dfff189: update both when the validators land.

## Review 2026-12-05 (linux-gfx942, reviewer): Windows documented-build fixes 4dfff189..d2075133

Verdict: review-passed. Scope: `git diff 4dfff189..d2075133` on `moat-fix-145` (9feadf45, d2075133; 3 files, +31/-1), both commit messages, and the "Fix review PR draft ... for head d2075133" body. Fresh fork clone in `projects/CubbyFlow/src` at `origin/moat-fix-145` = d2075133; nothing pushed to the fork. 0 commits behind upstream main aac2e6ac.

### cnpy patch (d2075133): correct, resolution unchanged

- Applies cleanly: rogersce/cnpy at the overlay's REF 4e8810b1, `git apply` of `fix-size-t-accumulate.patch` then `fix-const-char-overload.patch` in portfile order: both succeed (the first with a 1-line offset, as before).
- Declaration order: the plain overload is declared at cnpy.h:85, before every header template that calls `+=` on a `std::vector<char>` (`npz_save` :176-212, `create_npy_header` :238-260). Those calls are non-dependent, so they bind at the template's definition; the overload is visible there under GCC, Clang and MSVC (late lookup included), so no call silently falls back to the primary template (which would write the pointer's bytes). cnpy.cpp has no `+=` string call before its definition at :52. CubbyFlow itself calls only `cnpy::npy_save` (Tests/ManualTests/ManualTests.hpp:74-109); every `+=` call site is inside cnpy.
- Overload resolution, checked on a stand-in TU (cnpy's template plus each variant of the `const char*` declaration; calls `v += "lit"`, `v += (const char*)p`, `v += (char*)q`, `v += int`), AMD clang 24.0.0git (TheRock ROCm 10.2.0) for x86_64-pc-windows-msvc and x86_64-unknown-linux-gnu, `-c`, `llvm-nm`: the literal and `const char*` calls reference the specialization before and the plain function after; `char*` and `int` instantiate the primary template (`T=char*`, `T=int`) in both cases. The `std::string` specialization is untouched. Same function body, same choices.
- Mangling, same TU: clang/MS ABI mangles the explicit specialization `??$?YPEBD@cnpy@@...AEAV12@QEBD@Z` (`QEBD`, `const char* const`) and the plain function `??Ycnpy@@...AEAV12@PEBD@Z` (`PEBD`), so clang's reference changes from the name lld-link could not find to the plain-function name. The MSVC side (`PEBD` for its specialization) was not reproducible here (no MSVC); it is consistent with the porter's llvm-nm of vcpkg's cnpy.lib, the recorded lld-link error, and the porter's 807/807 link after the patch. Commit message and draft description are accurate.
- Linux: g++ 13.3 and clang give `_ZN4cnpypLIPKcEE...` (specialization) vs `_ZN4cnpypLERSt6vectorIcSaIcEEPKc` (plain). cnpy is static-only (`vcpkg_check_linkage(ONLY_STATIC_LIBRARY)`) and rebuilt from the overlay with the new header, so the name change is self-consistent.

### Linux build at d2075133 (compile and link only, no tests run)

TheRock ROCm 10.2.0 in the job venv (`$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/core/whl-next/ 'rocm[libraries,devel,device-gfx942]==10.2.0'`), CMake 3.31.6, Ninja, g++ 13.3, fresh vcpkg clone (`bootstrap-vcpkg.sh -disableMetrics`). The 2026-11-30 Linux recipe with `-DCMAKE_HIP_ARCHITECTURES=gfx942`, BUILD_TESTS and BUILD_EXAMPLES ON, `-j16`, `VCPKG_MAX_CONCURRENCY=16`, `-- -k 0`, fresh `build-rv/` (`utils/timeit.sh CubbyFlow compile -- bash agent_space/build_hip.sh`):

- vcpkg built cnpy from the overlay (`installing overlay port from here`, package ABI 2b882a07...); the installed `cnpy.h:85` is the plain declaration; `libcnpy.a` exports `T cnpy::operator+=(std::vector<char>&, char const*)` and the `std::string` specialization.
- 421/421 steps, exit 0, 0 warnings, 0 errors, all 14 executables including ManualTests. 35 HIP objects, all `--offload-arch=gfx942`, all `-Werror`. 44 ManualTests compile commands, all `-Werror`. `bin/ManualTests` defines `_ZN4cnpypLERSt6vectorIcSaIcEEPKc`.
- `git -C projects/CubbyFlow/src status --porcelain`: only untracked `build-rv/`.

### CMake change (9feadf45): inert off clang-on-Windows

- MSVC: `WIN32` is true wherever MSVC is, so it gets the same `add_definitions(-D_USE_MATH_DEFINES)` as before; `add_definitions` applies to the whole directory regardless of position, and the line sits where it was relative to `add_executable`. The `/wd` flags stay MSVC-only.
- Linux: `_USE_MATH_DEFINES` 0 times in `build-rv/build.ninja`; no ManualTests command carries it. macOS takes the same non-WIN32 path.
- Body claim checked: Examples/HelloFluidSim/main.cpp:11-12 defines the macro itself (and its CMakeLists has the same MSVC-only pattern), so it was not affected.

### Commits and draft

- Titles 66 and 51 chars, no `[ROCm]`: neither diff names HIP, ROCm or an AMD target, and both fixes concern clang on Windows generally. Bodies give the rationale, "Authored with Claude.", no trailer, fenced Test Plans. ASCII only.
- `python3 utils/jargon.py --port CubbyFlow` (local main = upstream aac2e6ac): clean. `utils/prose.py` and `jargon.py -` on both messages and on the draft body: clean.
- Draft commit list: 9feadf45 and d2075133 listed with their exact titles, and the compare link ends at d2075133. Owed before the fix review PR, as the porter recorded: the "Validated at 4dfff189" line and the `## Upstream reply` do not cover the two build fixes yet.
- Non-blocking: both Test Plans use `%ROCM%` without its `set ROCM=...` line (the body points to Documents/Install.md, which has it), and d2075133's Test Plan names only the Windows build, though the patch changes every platform's cnpy. No commit change requested, since the branch takes no amends.

### Owed after this review

The Linux records at 4dfff189 do not cover the rebuilt cnpy, so each platform needs a real rebuild, not a source-class carry-forward. Then windows-gfx1151 runs last, as the 4dfff189 validation recorded: a fresh documented build, the three documented DLLs, CUDATests, CUDASPHSim -f 5 and UnitTests. After that, the draft updates and the fix review PR.

## Validation 2026-12-04 (linux-gfx90a, validator): fix-round head d2075133

PASS at `d2075133886528e28ae01d6fd1f943a466c0758a` (`moat-fix-145`; `git ls-remote` gives moat-fix-145 = d2075133, moat-port = 7ee932ca; nothing pushed to the fork), AMD Instinct MI250X / MI250 (gfx90a, wave64), `HIP_VISIBLE_DEVICES=1` (the dispatcher's pin), `ulimit -c 0`, one GPU process at a time. `classify 4dfff189..d2075133`: `class=mixed arch_independent=False inert=False` (cnpy overlay patch and portfile, Tests/ManualTests/CMakeLists.txt); `classify 7ee932ca..d2075133`: mixed as well. Full rebuild and real-GPU run, no carry-forward.

Setup: fresh fork clone `git clone --branch moat-fix-145 --single-branch https://github.com/AMD-Ecosystem/CubbyFlow.git projects/CubbyFlow/src` (`git rev-parse HEAD` = head_sha), `python3 utils/moatlib.py protect-fork CubbyFlow` (hook installed), local `main` set to upstream main aac2e6ac (not pushed; HEAD contains it) for jargon. Toolchain as in this platform's 7ee932ca and 4dfff189 runs: TheRock ROCm 10.2.0 installed into the job venv (`$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/core/whl-next/ 'rocm[libraries,devel,device-gfx90a]==10.2.0'`; venv came with 10.1.0), `rocm-sdk version` = 10.2.0, `rocm-sdk-device-gfx90a` 10.2.0, `AMD clang version 24.0.0git (ROCm/llvm-project bdc35841c97f)`, CMake 3.31.6, Ninja, g++ 13.3, fresh vcpkg clone + `bootstrap-vcpkg.sh -disableMetrics` in the job's agent_space, fresh build directory `build-val/`.

### Build

```
ROCM=$($FLEET_VENV/bin/rocm-sdk path --root); export VCPKG_ROOT=<job>/agent_space/vcpkg VCPKG_MAX_CONCURRENCY=32
cmake -B build-val -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a \
## Validation 2026-12-04 (linux-gfx1100, validator): fix-round head d2075133

PASS at `d2075133886528e28ae01d6fd1f943a466c0758a` (`moat-fix-145`; `git ls-remote` gives moat-fix-145 = d2075133, moat-port = 7ee932ca, nothing pushed to the fork), AMD Radeon Pro W7800 48GB (gfx1100, wave32), `HIP_VISIBLE_DEVICES=1` (the dispatcher's pin), `ulimit -c 0`, one GPU process at a time. Full rebuild and real-GPU run, no carry-forward: `classify 7ee932ca..d2075133` gives `class=mixed arch_independent=False inert=False` (CompileOptions.cmake, eight `Sources/Core/CUDA/*.cu`, the cnpy overlay `portfile.cmake` and new `fix-const-char-overload.patch`, `Tests/ManualTests/CMakeLists.txt`).

Setup: fresh clone `git clone --branch moat-fix-145 --single-branch https://github.com/AMD-Ecosystem/CubbyFlow.git projects/CubbyFlow/src`, `git rev-parse HEAD` = head_sha, `moatlib.py protect-fork CubbyFlow` (hook installed), fresh build directory `build-val/`. Toolchain identical to this platform's 7ee932ca run: TheRock ROCm 10.1.0 wheels from the image's base Python env (`rocm-sdk path --root`, `rocm-sdk version` 10.1.0, `rocm-sdk-device-gfx1100 10.1.0`), AMD clang 24.0.0git (ROCm/llvm-project d6f6cb6918), CMake 3.31.6, Ninja 1.13, g++ 13.3, fresh vcpkg clone + `bootstrap-vcpkg.sh -disableMetrics` in agent_space. Fresh vcpkg binary state: `VCPKG_BINARY_SOURCES="clear;files,<job>/agent_space/vcpkg-bincache,readwrite"` (empty directory), so all 26 ports were built from source, none restored from the host cache. Recipe (`agent_space/scripts/build_hip_val.sh`):

```
ROCM=$(rocm-sdk path --root)
export VCPKG_ROOT=<job>/agent_space/vcpkg VCPKG_MAX_CONCURRENCY=32
export VCPKG_BINARY_SOURCES="clear;files,<job>/agent_space/vcpkg-bincache,readwrite"
cmake -B build-val -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_HIP_COMPILER=$ROCM/lib/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=$ROCM -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build build-val -j32
```

- `utils/timeit.sh CubbyFlow compile -- bash agent_space/scripts/build_hip_val.sh`: PASS, 421/421 steps, exit 0, 0 warnings, 0 errors under `-Werror` (no `warning` or `error` anywhere in the log). All 14 default executables built, ManualTests included.
- cnpy: vcpkg restored 25 of 26 packages from the host binary cache and BUILT cnpy from the overlay (`Building cnpy:x64-linux@2018-06-01`, `installing overlay port from here`, package ABI 2b882a07..., the same ABI the gfx942 review build got). `bin/ManualTests` defines the plain `cnpy::operator+=(std::vector<char>&, char const*)` (nm), plus the untouched `std::string` specialization.
- `ninja -t commands`: 35 HIP objects, all 35 with `--offload-arch=gfx90a`, `-Werror` and `-std=c++23`. build.ninja: 406 `-std=` flags, all `c++23`.
- build.ninja: `-Wno-reorder-ctor` 0; `-Wno-unused-private-field` 35 (the HIP objects, the one suppression left per the ruling); `-Wno-unused-variable` only from upstream's own test-target flags (161 in build.ninja; the 8 HIP objects carrying it are all `Tests/CUDATests/*.cu`; no library or CUDASPHSim object). `_USE_MATH_DEFINES` 0 (Linux path of 9feadf45 unchanged).

### Tests (`utils/timeit.sh CubbyFlow test -- bash agent_space/scripts/run_tests_val.sh cuda|sph|unit`)

- `build-val/bin/CUDATests`: 35/35 test cases, 3170/3170 assertions PASS.
- `build-val/bin/CUDASPHSim -f 5` (scratch dir): 13824 particles, 5 frames, exit 0, 0 non-finite values; mean z per frame 0.25000, 0.23641, 0.21858, 0.20843, 0.20536 (identical to 7ee932ca and 4dfff189; x,y = FLT_MAX for particle 0, the known empty-container non-issue).
- `build-val/bin/UnitTests` (CPU): 847/847 PASS in 171 suites.
- `amd-smi process -g 1` after the runs: no processes.

### Integrity, jargon, docs

- `git -C projects/CubbyFlow/src status --porcelain`: only untracked `build-val/`.
- `python3 utils/jargon.py --port CubbyFlow`: clean.
- Documents/Install.md documents the Linux `USE_HIP=ON` build (:104-113) and the Windows HIP build (:115-127); the Windows command is the windows-gfx1151 validator's to run as written.

### CUDA no-regression gate

Not run here: this host has no CUDA toolkit (no nvcc, no `/opt/conda/envs/cuda-12.8`, no `/usr/local/cuda`). The nvcc compile check (mi355) at d2075133 is still owed.

### Verdict: PASS -> completed at `d2075133886528e28ae01d6fd1f943a466c0758a` (satisfies wave64)
- Build: `utils/timeit.sh CubbyFlow compile -- bash agent_space/scripts/build_hip_val.sh`: PASS, 421/421 steps, exit 0, 0 compiler warnings (`warning:` 0 times in the log; the only two `CMake Warning`s are vcpkg portfile messages, `vcpkg_common_functions` removed and unused `XZ_SANDBOX`), 0 errors under `-Werror`. All 14 executables built, including ManualTests. `ninja -t commands`: 35 HIP objects, 35 `--offload-arch=gfx1100`, 35 `-Werror`, 35 `-std=c++23`; 406 `-std=` flags in total, all `c++23`. build.ninja: `-Wno-reorder-ctor` 0, `-Wno-unused-private-field` 35 (the HIP objects); `-Wno-unused-variable` comes only from upstream's own test-target flags (Tests/CUDATests and Tests/UnitTests CMakeLists), on 8 HIP objects, all `Tests/CUDATests/*.cu`; none on `Sources/Core/CUDA`. `_USE_MATH_DEFINES` 0 times in build.ninja (WIN32-only, as intended).
- cnpy: vcpkg log shows `cnpy:x64-linux@2018-06-01 package ABI: 2b882a07...` (the same ABI the reviewer's gfx942 build recorded), `Building cnpy`, `installing overlay port from here` (`Libraries/cnpy`). `libcnpy.a` exports `T cnpy::operator+=(std::vector<char>&, char const*)` (the plain overload) and the `std::string` specialization; `bin/ManualTests` defines `_ZN4cnpypLERSt6vectorIcSaIcEEPKc`.
- `utils/timeit.sh CubbyFlow test -- bash agent_space/scripts/run_tests_val.sh cuda|sph|unit`:
  - `build-val/bin/CUDATests`: 35/35 test cases, 3170/3170 assertions PASS.
  - `build-val/bin/CUDASPHSim -f 5` (scratch dir): 13824 particles, 5 frames, exit 0, 0 non-finite; mean z 0.25000, 0.23641, 0.21858, 0.20843, 0.20536 (identical to 7ee932ca and 4dfff189). x,y = FLT_MAX as in the known non-issue.
  - `build-val/bin/UnitTests` (CPU): 847/847 PASS in 171 suites.
- Integrity: `git -C projects/CubbyFlow/src status --porcelain` shows only untracked `build-val/`. `amd-smi process -g 1` after the runs: no processes.
- CUDA no-regression gate: not run here, this host has no CUDA toolkit (no nvcc, no `/opt/conda`, no `/usr/local/cuda*`). The nvcc compile check (mi355) at d2075133 is still owed.
- jargon / docs: local `main` in the fork clone set to upstream main `aac2e6ac` (not pushed), then `python3 utils/jargon.py --port CubbyFlow`: clean. `Documents/Install.md` documents the USE_HIP build, including the new Windows HIP section.
- `moatlib.py set-state CubbyFlow linux-gfx1100 completed`; wave32 gate satisfied at d2075133 (linux-gfx90a, wave64, is also completed at d2075133). `fix-ready CubbyFlow`: False, blocking only on the windows gate (windows-gfx1151 validation-failed at 4dfff189, owed last with the documented build); the nvcc compile check at d2075133 is also still owed.

## Validation 2026-12-04 (windows-gfx1151, validator): fix-round head d2075133, documented build

PASS at `d2075133886528e28ae01d6fd1f943a466c0758a` (`moat-fix-145`, `git rev-parse HEAD` = head_sha; tracked tree clean, only untracked build dirs; protect-fork pre-push hook present; nothing pushed to the fork). AMD Radeon 8060S (gfx1151, wave32, 20 CUs), Windows 11, TheRock ROCm SDK `D:/Develop/TheRock/.venv/Lib/site-packages/_rocm_sdk_devel` (AMD clang 23.0.0git), CMake 3.31.10, Ninja, vcpkg D:/Develop/vcpkg. Fresh directory `build_doc`, `-j 6`, `ulimit -c 0`, each GPU program run once under `timeout 600`.

The documented Windows HIP section of Documents/Install.md at this head, run from cmd.exe as `agent_space/doc_build_val.bat` (wrapped in `utils/timeit.sh CubbyFlow compile`). Substituted only `%ROCM%` and `build` -> `build_doc`, plus `-j 6`; BUILD_TESTS/BUILD_EXAMPLES not passed (default ON):

```
set ROCM=D:/Develop/TheRock/.venv/Lib/site-packages/_rocm_sdk_devel
cmake -S . -B build_doc -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1151 ^
    -DCMAKE_C_COMPILER=%ROCM%/lib/llvm/bin/clang.exe ^
    -DCMAKE_CXX_COMPILER=%ROCM%/lib/llvm/bin/clang++.exe ^
    -DCMAKE_HIP_COMPILER=%ROCM%/lib/llvm/bin/clang++.exe ^
    -DCMAKE_PREFIX_PATH=%ROCM%
cmake --build build_doc -j 6
```

Before those lines the .bat holds only machine setup (not doc findings): `set VCPKG_ROOT=D:/Develop/vcpkg` (documented in the doc's top section), TMP/TEMP under agent_space, CMake 3.31.10 first on PATH (PATH cmake here is 3.31.0, below the project's 3.31.6 minimum, a clear error), and the scrub of the stale VS 2022 environment (INCLUDE, LIB, LIBPATH, EXTERNAL_INCLUDE, VCINSTALLDIR, VSINSTALLDIR cleared, VCToolsInstallDir -> VS 18 14.50.35717). The scrub is a machine artifact: this laptop's vcpkg binary cache holds libraries built with MSVC 14.50 and 14.44 STL import libs lack `__std_find_last_not_of_trivial_pos_1`; a user with a consistent VS install and fresh cache does not hit it.

Findings against the doc: none new. No HIP_DEVICE_LIB_PATH, ROCM_PATH or HIP_PATH was set; forward slashes in `set ROCM=` and the `^` continuations work as written.

Results:
- Documented build: 807/807 steps, exit 0, 0 warnings, 0 errors (-Werror). All 14 executables in build_doc/bin, including ManualTests.exe (the two 4dfff189 failures, M_PI and the cnpy link, are gone). 35 HIP objects with `--offload-arch=gfx1151`; all 406 `-std=` entries in compile_commands.json are c++23.
- DLLs: only the three documented ones copied next to the exes (amdhip64_7.dll, amd_comgr.dll, rocm_kpack.dll; the SDK's `amd_comgr*` glob matches only amd_comgr.dll). Everything loaded; no hiprtc DLL needed, nothing from System32 relied on. Docs finding: the DLL sentence is sufficient as written.
- GPU-run safety read: Tests/CUDATests unchanged since 7ee932ca (the round's only Tests change is two lines in Tests/ManualTests/CMakeLists.txt); no repeat or stress loops. No hang, no GPU fault.
- `CUDATests.exe`: 35/35 test cases, 3170/3170 assertions PASS.
- `CUDASPHSim.exe -f 5` (scratch dir): exit 0, 13824 particles, 0 non-finite in all 5 frames; mean z 0.25000, 0.23641, 0.21858, 0.20843, 0.20536 (identical to the expected values).
- `UnitTests.exe` (CPU): 847/847 PASS in 171 suites.
- Integrity: `git -C projects/CubbyFlow/src status --porcelain` shows only untracked build output. `python utils/jargon.py --port CubbyFlow` clean. CUDA gate runs separately on another host.

## CUDA compile check 2026-12-04 (nvcc 12.8, compile and link only): fix-round head d2075133

PASS at `d2075133886528e28ae01d6fd1f943a466c0758a` (`moat-fix-145`), checked against upstream main `aac2e6ac21e6affaa46856eb434c95e6bca4a04a` with the same recipe, so any difference is the port's. Run 2026-12-07 on the mi355 fleet host: nvcc 12.8 (V12.8.93) from `/usr/local/cuda-12.8`, host gcc 13.3, CMake 3.31.6, Ninja; no NVIDIA GPU, nothing was run. No platform state was changed; nothing pushed. Fresh fork clone and two worktrees (`cf-port` at d2075133, `cf-up` at aac2e6ac), and a fresh vcpkg clone (085a2c3559, `bootstrap-vcpkg.sh -disableMetrics`) with its binary cache pointed at a new empty directory, all in the job's agent_space; nothing installed into shared paths.

Delta 7ee932ca..d2075133 checked here: eight `Sources/Core/CUDA/*.cu` files (PCISPHSolver2/3 and ParticleSystemData2/3 member init order, PointHashGridSearcher2/3 and SPHSystemData2/3 unused locals or member), `Tests/ManualTests/CMakeLists.txt` (`_USE_MATH_DEFINES` under WIN32, not reached on Linux), `Libraries/cnpy` overlay (new `fix-const-char-overload.patch`), plus `Builds/CMake/CompileOptions.cmake` (two HIP-only `-Wno-*` flags dropped, inside `if (USE_HIP)`, so not reached by the CUDA configure) and `Documents/Install.md`.

Recipe: identical to the 2026-11-30 entry, per tree, upstream first, then port, `-j16`:

```
export VCPKG_ROOT=<job>/agent_space/vcpkg VCPKG_MAX_CONCURRENCY=16 VCPKG_DEFAULT_BINARY_CACHE=<job>/agent_space/vcpkg-cache
export PATH=/usr/local/cuda-12.8/bin:$PATH
cmake -B build-cuda -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON \
  -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-12.8 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build build-cuda -j16 --target CubbyFlow CUDATests CUDASPHSim -- -v
cmake --build build-cuda -j16      # extra: every default target
```

(`utils/timeit.sh CubbyFlow compile -- bash agent_space/scripts/build_cuda.sh <tree> <log>` for the first two steps, `utils/timeit.sh CubbyFlow compile -- cmake --build <tree>/build-cuda -j16` for the third.)

cnpy was rebuilt from source for the port, with the new patch: upstream tree `cnpy package ABI 7628f790...`, "Building cnpy", applied `fix-size-t-accumulate.patch` only; port tree `cnpy package ABI 2b882a07...`, "Building cnpy", applied `fix-size-t-accumulate.patch` and `fix-const-char-overload.patch` (the other 25 packages restored from the upstream tree's fresh binary cache).

| | port d2075133 | upstream aac2e6ac |
|---|---|---|
| CubbyFlow, CUDATests, CUDASPHSim | 184/184 steps, exit 0 | 184/184 steps, exit 0 |
| NVCC device objects (`*_generated_*.cu.o`) | 21 (incl. all 8 changed `.cu`) | 21 |
| nvcc flags (FindCUDA `.cu.o.Release.cmake`) | `-gencode;arch=compute_75,code=sm_75 --std=c++17 -Wno-deprecated-gpu-targets -m64` | identical (`diff` empty) |
| warnings / errors | 2 / 0 | 2 / 0 |
| full default build (all 14 executables incl. UnitTests, ManualTests) | exit 0, 0 further warnings | exit 0, 0 further warnings |

The two warnings are the known upstream gcc `-Wattributes` "declared with greater visibility than the type of its field" from the host pass of `CUDAParticleSystemData3Tests.cu` and `CUDAPointHashGridSearcher3Tests.cu`, at `CUDAPointHashGridSearcher3.hpp:65` on the port and `:61` upstream, the same lines as at 7ee932ca. HipCxx23Shim is not reached in the CUDA configure (0 mentions in the port's `CMakeConfigureLog.yaml`). Fork worktree after the builds: `git status --porcelain` shows only untracked `build-cuda/`.

Verdict: the CUDA path builds with nvcc the same way on the port as on upstream main; the round adds no nvcc or host-compiler error or warning.

## Ruling 2026-12-07 (jeff): no AMD HIP SDK installer in the Windows docs

Question 4 of the 2026-12-04 docs review (whether Documents/Install.md should cover the AMD HIP SDK installer layout, clang at `%HIP_PATH%\bin\clang++.exe`): no. CubbyFlow has never been built or tested against the HIP SDK, so documenting it would claim an untested configuration. jeff: TheRock's ROCm wheel distribution is the only approved configuration. The Windows section stays as validated (ROCm SDK root, `%ROCM%/lib/llvm/bin/clang++.exe`, three DLLs next to the executables). No change to the fix round at d2075133.

## Validation 2026-12-23 (linux-gfx950, validator): published head d2075133

PASS at `d2075133886528e28ae01d6fd1f943a466c0758a` (`git ls-remote`: `moat-port` = d2075133, the tip of open PR #145; nothing pushed to any fork branch, nothing posted upstream). AMD Instinct MI355X (gfx950, wave64), `HIP_VISIBLE_DEVICES=3` (the dispatcher's pin), `ulimit -c 0`, a timeout around every GPU run, one GPU process at a time.

`GPU_PINNED_MIN_XFER_SIZE=100000` was exported for every GPU process: this host's amdgpu driver (6.19.14.31400100, kernel 6.8.0-101) is treated as having the KFD SVM copy race that can leave part of a pageable host buffer unwritten (plan `rocm-mi300x-host-copy-partial-write.md`). The setting sends pageable copies through the runtime's staging buffer. These results therefore do not cover the runtime's default pinned-copy path on this host. The port's sources, tests and examples have no `hipHostRegister`/`cudaHostRegister` use (grep), the case the variable does not protect.

Why a full run: `python3 utils/moatlib.py classify CubbyFlow aeb9540d6be87d4fcde76a00ded5f972b4615c35 d2075133886528e28ae01d6fd1f943a466c0758a` gives `class=mixed arch_independent=False inert=False`. The delta has upstream's MPM host C++, eight `Sources/Core/CUDA/*.cu` files, CompileOptions.cmake and the cnpy overlay, so `binary-equiv --host-checked` would have been a false statement. No carry-forward.

Setup: fresh fork clone, detached at head_sha, `protect-fork` installed. TheRock ROCm 10.2.0, the image's own copy used read-only (`/opt/python-3.11-venv/bin/rocm-sdk path --root`), AMD clang 24.0.0git (ROCm/llvm-project bdc35841c97f, the compiler of the aeb9540d gfx950 run), CMake 3.31.6, Ninja, g++ 13.3, fresh vcpkg clone (b96df68c0580) with an empty job-local binary cache.

### Build (fresh `build-val/`)

```
export ROCM=$(rocm-sdk path --root) VCPKG_ROOT=<job>/agent_space/vcpkg VCPKG_MAX_CONCURRENCY=42
export VCPKG_DEFAULT_BINARY_CACHE=<job>/agent_space/vcpkg-cache
export ACLOCAL_PATH=<job>/agent_space/aca/root/usr/share/aclocal    # see below
cmake -B build-val -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx950 \
  -DCMAKE_HIP_COMPILER=$ROCM/lib/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=$ROCM -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build build-val -j42
```

- First configure FAILED in vcpkg's libb2: `libb2 currently requires the following programs from the system package manager: autoconf autoconf-archive automake libtoolize`. Only `autoconf-archive` was missing on the host. Host setup, not the port. Fixed without touching the image: `apt-get download autoconf-archive`, `dpkg -x` into the job directory, `ACLOCAL_PATH` pointing at its m4 files, build directory wiped.
- Second run, `utils/timeit.sh CubbyFlow compile -- bash agent_space/scripts/build_hip_val.sh`: PASS, 421/421 steps, exit 0, 0 warnings, 0 errors under `-Werror`, all 14 executables.
- 35 HIP objects, all with `--offload-arch=gfx950`, `-Werror`, `-std=c++23`; 406 `-std=` flags in build.ninja, all c++23. `-Wno-reorder-ctor` 0, `-Wno-unused-private-field` 35, `-Wno-unused-variable` 8 HIP objects, as on gfx90a and gfx1100. `_USE_MATH_DEFINES` 0. HipCxx23Shim inert (one mention in the configure log, no generated directory).
- cnpy built from the overlay port in the first run and restored from the job-local cache in the second; `bin/ManualTests` defines the plain `cnpy::operator+=(std::vector<char>&, char const*)`.

### Tests (`utils/timeit.sh CubbyFlow test -- bash agent_space/scripts/run_tests_val.sh cuda|sph|unit`)

- `build-val/bin/CUDATests`: 35/35 test cases, 3170/3170 assertions PASS.
- `build-val/bin/CUDASPHSim -f 5` (scratch dir): 13824 particles, 5 frames, exit 0, 0 non-finite values; mean z 0.25000, 0.23641, 0.21858, 0.20843, 0.20536, the same as every other platform validated at this head.
- `build-val/bin/UnitTests` (CPU): 847/847 PASS in 171 suites.
- `amd-smi process -g 3` after the runs: no processes.

### Integrity, jargon, docs, CUDA

- `git -C projects/CubbyFlow/src status --porcelain`: only untracked `build-val/`, `UnitTests.log`, `cuda_tests.log`; no modified tracked file.
- `python3 utils/jargon.py --port CubbyFlow`: clean (fork clone's local `main` set to upstream aac2e6ac, not pushed). `Documents/Install.md` documents the `USE_HIP=ON` build.
- CUDA gate: not repeated; the nvcc 12.8 compile check is recorded at this head above ("CUDA compile check 2026-12-04").

### Verdict: PASS -> completed at `d2075133886528e28ae01d6fd1f943a466c0758a`

Questions for jeff: none.
