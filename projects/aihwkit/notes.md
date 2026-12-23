# aihwkit notes

IBM Analog Hardware Acceleration Kit. PyTorch library with a standalone
CMake/scikit-build CUDA backend (RPUCuda) exposed via a pybind11 module
(`rpu_base`). Strategy A HIP port: one compat header plus a USE_HIP CMake
option; Torch is found for headers/linkage only (NOT torch cpp_extension).

## Environment (linux-gfx90a)
- ROCm 7.2.1 at /opt/rocm; hipBLAS, hipRAND, hipCUB present.
- ROCm PyTorch in conda env py_3.12: torch 2.13.0a0, torch.version.hip 7.2.x,
  device AMD Instinct MI250X / MI250 (gfx90a, wave64).
- This newer Torch requires C++20 (its headers use the `requires` keyword), so
  the build sets RPU_CXX_STANDARD=20. Default stays 17 to match older Torch.

## The port
- New: src/rpucuda/cuda/cuda_to_hip.h -- the only HIP-aware header. Included
  once from cuda_util.h before the CUDA runtime / cuBLAS / cuRAND block,
  guarded by USE_HIP (CUDA build byte-identical). Pulls <cstring>/<cstdlib>
  before <hip/hip_runtime.h>, then aliases the cuda*/cublas*/curand* spellings
  the project uses to hip*/hipblas*/hiprand*.
- New: cmake/dependencies_hip.cmake -- enable_language(HIP),
  find_package(hip/hipblas/hiprand/hipcub), defines RPU_USE_CUDA and USE_HIP.
- CMakeLists.txt: option(USE_HIP); the GPU library/test/pybind branches now
  fire on USE_CUDA OR USE_HIP. Under HIP the .cu sources get LANGUAGE HIP, link
  roc::hipblas hip::hiprand hip::hipcub, HIP_ARCHITECTURES from
  CMAKE_HIP_ARCHITECTURES (default gfx90a when unset; no literal hardcode), IPO
  forced OFF. RPU_CXX_STANDARD cache var replaces the hardcoded CXX_STANDARD 17.
- rpu_cub.h: under USE_HIP include <hipcub/hipcub.hpp> and set
  RPU_CUB_NS_QUALIFIER to `hipcub::` (hipCUB ignores CUB_NS_PREFIX wrapping).
- src/aihwkit/simulator/CMakeLists.txt: the pybind TUs get LANGUAGE HIP under
  HIP (they inherit RPU_GPU's --offload-arch usage requirement, which only the
  HIP/clang driver understands), and IPO OFF on the module.
- rpu_base_tiles_cuda.cpp: under USE_HIP skip the raw `cuda.h` include and use
  <c10/hip/HIPStream.h> + a `using c10::cuda::getCurrentCUDAStream` in the
  at::cuda namespace, instead of <ATen/cuda/CUDAContext.h> which transitively
  pulls hipSOLVER/hipSPARSE headers not in this build.
- rpu_linearstep_device.h: declare the ctor as `SoftBoundsRPUDeviceMetaParameter()`
  not `...<T>()` -- a template-id constructor name is ill-formed under C++20
  (latent upstream bug, exposed only because the newer Torch forces C++20).

### Library swaps (mechanical, via the compat header)
- cuBLAS -> hipBLAS: Sgemm/Dgemm/Hgemm, Sgemv/Dgemv, Sger/Dger, Sscal/Dscal,
  Scopy/Dcopy, Snrm2/Dnrm2; handle + SetStream + Get/SetPointerMode (HOST and
  DEVICE pointer modes on the host handle -- hipBLAS supports both); op N/T and
  status enums. CUBLAS_STATUS_LICENSE_ERROR has no hipBLAS analogue -> mapped to
  HIPBLAS_STATUS_UNKNOWN so the CUBLAS_CALL switch still compiles. The
  device-side cuBLAS path (kernelCublasCreateDevice/getDeviceHandle, device API)
  is fully behind RPU_WITH_CUBLAS_DEVICE (OFF by default) and is never reached;
  hipBLAS has no device API so leaving it gated off is correct.
- cuRAND -> hipRAND: host generator (curandGenerator_t + create/destroy/
  generate/seed/SetStream) and device per-thread state (curand_init/normal/
  uniform). GOTCHA: in CUDA, curandState, curandState_t and curandStateXORWOW
  are the SAME XORWOW type; hipRAND declares hiprandState and
  hiprandStateXORWOW_t as DISTINCT structs. The project mixes the spellings
  (CudaArray<curandState_t> at call sites, explicit instantiation of
  CudaArray<curandStateXORWOW>), so all three are aliased to one type
  (hiprandState_t). Mapping them to different hip types caused a missing
  template instantiation -> ImportError: undefined symbol
  CudaArray<hiprandState>.
- CUB -> hipCUB: DeviceReduce/DeviceScan/DeviceSegmentedReduce + BlockScan
  (block-width templated, adapts to wave64 automatically). The single BlockScan
  TempStorage is used once (no back-to-back reuse) so no wave64 TempStorage race.

### bit_line_maker.cu warp-size fix (the risk path -- dietgpu-class)
The stochastic pulse train is a warp-size-coupled SERIALIZED bit format:
__ballot_sync(0xFFFFFFFF, ...) packed into 32-bit words (nK32 = (Kplus1+31)/32),
laneId = threadIdx.x & 0x1f; the pulsed-weight-updater kernels (pwu_kernel.h)
read it back word-by-word with >>5 / &0x1f / __popc. The on-device word layout
must stay byte-identical regardless of wavefront width. HIP 7.2 provides real
__ballot_sync/__shfl_sync that static_assert a 64-bit mask, and a native
__ballot on wave64 spans all 64 lanes -- which would merge the two independent
32-lane logical warps a wave64 wavefront holds into one 64-bit value and corrupt
the format. Fix (in cuda_to_hip.h): redefine __ballot_sync/__shfl*_sync as
width-32 logical-warp ops. __ballot_sync uses a helper that takes the full
__ballot() and shifts down by (__lane_id() & 0x20) so each 32-lane subgroup
extracts ONLY its own 32 lanes as a 32-bit word (wave32: shift always 0; wave64:
lanes 32-63 select the high word). The shuffles use width 32. The producer's
per-subgroup leader (laneId==0 -> physical lanes 0 and 32 on wave64) and
per-subgroup sourceId (threadIdx.x >> 5) are already correct in the surrounding
code, so each logical warp writes its own 32-bit word exactly as CUDA does. The
word width stays 32 (NOT widened to 64); the consumer is unchanged. The launch
geometry already assumes 32-lane logical warps (numwarpsperblock = threads/32).

Byte-identity evidence: the multi-arch fat-binary check
(-DCMAKE_HIP_ARCHITECTURES="gfx90a;gfx1100") emits BOTH gfx90a (wave64) and
gfx1100 (wave32) code objects from the one wave-agnostic source for
bit_line_maker.cu (llvm-objdump --offloading confirms both). The pulsed-update
tile tests passing on wave64 (test_specific_tiles, InferenceCuda program_weights)
prove the packed stream is read back correctly on wave64. A literal byte-for-byte
diff against a CUDA build cannot be run here (no NVIDIA GPU on the host); the
format-preservation is structural (32-bit-per-32-lane-subgroup, consumer
unchanged).

## Build recipe (gfx90a)
Direct CMake (bring-up / fastest device-code iteration):
```
cd projects/aihwkit/src
TORCH_CMAKE=$(python -c "import torch,os;print(os.path.dirname(torch.__file__))")/share/cmake
cmake -S . -B build_hip -GNinja \
  -DUSE_HIP=ON -DUSE_CUDA=OFF -DRPU_CXX_STANDARD=20 \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;/opt/rocm" \
  -DRPU_BLAS=OpenBLAS -DBUILD_TEST=OFF -DRPU_USE_TORCH_BUFFERS=OFF
cmake --build build_hip -j16
```
Python package in-place (what the pytest suite imports):
```
cd projects/aihwkit/src
USE_HIP=ON USE_CUDA=0 python setup.py build_ext -j16 --inplace \
  -DUSE_HIP=ON -DUSE_CUDA=OFF -DRPU_CXX_STANDARD=20 \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;/opt/rocm" \
  -DRPU_BLAS=OpenBLAS -DRPU_USE_TORCH_BUFFERS=OFF -DCMAKE_BUILD_TYPE=Release
```
This drops rpu_base.cpython-*.so into src/aihwkit/simulator/. Run tests with
PYTHONPATH=src (the editable package is not pip-installed here).

## Validation (real gfx90a, HIP_VISIBLE_DEVICES=0)
CPU-tile-vs-CUDA-tile comparisons are tolerance-based (assertTensorAlmostEqual
decimal=4); test_specific_tiles uses no fixed cuRAND bitstream, so it is a valid
cross-arch gate. Results:
- tests/test_specific_tiles.py: 18 passed (the bit_line_maker + pulsed-update
  warp-size path; 9 cuda-parametrized cases). CRITICAL gate -- PASS.
- tests/test_simulator_tiles.py + tests/test_bindings_tiles.py: 530 passed,
  1 failed, 56 skipped. The single failure was TileTest_Inference (the CPU
  tile, not CUDA) test_program_weights -- a stochastic 5%-tolerance
  weight-programming convergence test sensitive to global RNG ordering. It
  passes 15/15 in isolation; the CUDA variant InferenceCuda passes 8/8. Not a
  port regression (pre-existing stochastic-test fragility on the CPU path).
- tests/test_torch_tiles.py + tests/test_inference_tiles.py: 406 passed, 55
  skipped.
- tests/test_layers_linear.py + tests/test_layers_convolution.py: 566 passed,
  216 skipped.
Multi-arch code-object check: fat binary for "gfx90a;gfx1100" builds and emits
both code objects for bit_line_maker.cu (the warp-size TU).

Pin a GCD with HIP_VISIBLE_DEVICES=0 (host has 4 GCDs shared with another
session).

## Known follow-ups (not blocking the lead port)
- FP16/bfloat16 tile support (RPU_USE_FP16) is experimental and OFF by default;
  left unported (hip_fp16/hip_bfloat16 is a future delta if a half tile test
  needs it).
- RPU_USE_TORCH_BUFFERS=ON (RPU_TORCH_CUDA_BUFFERS) was OFF for this validation
  to keep bring-up focused; the CUDA-only --expt-relaxed-constexpr/-Xcudafe
  flags are now gated to NOT USE_HIP, so turning torch buffers ON under HIP is a
  straightforward follow-up to verify.
- BUILD_EXTENSION (aihwkit_extension) GPU ops left on the CUDA path only
  (BUILD_EXTENSION OFF by default).

## Install as a dependency
Not a base library for other MOAT projects; no dependents.

## Validation 2026-06-04 (validator, linux-gfx90a)

GPU: AMD Instinct MI250X / MI250 (gfx90a, wave64). ROCm 7.2.1. HIP_VISIBLE_DEVICES=0.
Fork: AMD-Ecosystem/aihwkit moat-port @ 9b4f7be7406cc939109690eb9e05f9ba2dcd3a5c.

Build: setup.py build_ext --inplace (scikit-build), USE_HIP=ON USE_CUDA=OFF
DRPU_CXX_STANDARD=20 CMAKE_HIP_ARCHITECTURES=gfx90a. Build time ~216 s.
rpu_base.cpython-312-x86_64-linux-gnu.so carries gfx90a code objects (confirmed via
llvm-objdump --offloading: 20+ amdgcn-amd-amdhsa--gfx90a bundles).

Test results (all with PYTHONPATH=src HIP_VISIBLE_DEVICES=0):
- tests/test_specific_tiles.py: **18/18 PASSED** (CRITICAL -- bit_line_maker +
  pulsed-weight-update warp-size path; 9 Cuda-parametrized cases on gfx90a wave64).
- tests/test_simulator_tiles.py + tests/test_bindings_tiles.py: **531 passed, 56 skipped, 0 failed**.
  TileTest_Inference::test_program_weights passed this run; TileTest_InferenceCuda::test_program_weights
  also passed (1 pass in isolation). The stochastic CPU-tile failure documented by the porter was not
  reproduced; it is a pre-existing non-CUDA stochastic convergence test (global RNG ordering sensitive),
  not a port regression.
- tests/test_torch_tiles.py + tests/test_inference_tiles.py: **406 passed, 55 skipped, 0 failed**.
- tests/test_layers_linear.py + tests/test_layers_convolution.py: **566 passed, 216 skipped, 0 failed**.

Total GPU-gated tests passing: 1521 passed, 383 skipped, 0 failed.
Verdict: PASS. Transitioning linux-gfx90a to completed (validated_sha 9b4f7be).

## Review 2026-06-04 (reviewer, linux-gfx90a)

Verdict: review-passed. Strategy A is correct for this standalone scikit-build/CMake
backend (Torch headers/linkage only, no torch cpp_extension), so a compat header +
USE_HIP LANGUAGE-HIP path is right, not Strategy B. Diff is minimal (8 files, +302).
Every load-bearing claim was verified by reading the ROCm 7.2.1 headers and the
producer/consumer source, not by trusting the build.

No blocking findings. Items below are non-defects, recorded for completeness:

- cuda_to_hip.h defines __shfl_down_sync but the backend never uses it (only
  __shfl_up_sync, __shfl_sync, __ballot_sync are used; all in bit_line_maker.cu).
  Harmless dead coverage; defensible as intrinsic-set completeness. No action.
- rpu_linearstep_device.h:72 ctor rename (SoftBoundsRPUDeviceMetaParameter<T>() ->
  SoftBoundsRPUDeviceMetaParameter()) is the one UNCONDITIONAL edit to a CPU/CUDA-shared
  header (not USE_HIP-guarded). It is a strict C++ conformance fix (a template-id is
  ill-formed as an injected-class-name constructor declarator) that is behavior-identical
  on the CUDA/CPU path; acceptable and minimal. Latent upstream bug exposed only because
  the newer Torch forces C++20.

Verified directly:

(a) bit_line_maker byte-identical-format correctness -- SOUND. The compat-header
__rpu_logical_warp32_ballot takes the full-wavefront __ballot() (HIP: returns
unsigned long long, 64 bits on wave64 / low 32 on wave32) and shifts by
(__lane_id() & 0x20): wave32 lane_id<=31 so shift always 0; wave64 lanes 0-31 -> 0,
lanes 32-63 -> 32. Cast to unsigned int then yields exactly the calling lane's own
32-lane subgroup as a 32-bit word == what CUDA __ballot_sync(0xFFFFFFFF,...) gives a
32-lane warp. The redefined width-32 __shfl/__shfl_up confirmed (amd_warp_functions.h)
to compute the source lane WITHIN the caller's 32-lane subgroup ((self & ~31) term),
so __shfl_sync(...,0) broadcasts each subgroup's own lane-0 and __shfl_up(...,32) stays
in-subgroup. Producer geometry already per-32-subgroup: laneId = threadIdx.x & 0x1f
(two leaders 0/32 on wave64), sourceId = (tid+i_stride)>>5 and
blockIdx.x*(blockDim.x>>5)+(threadIdx.x>>5) (distinct source per subgroup), word width
stays 32, consumer pwu_kernel.h (>>5/&0x1f/__popc on a 32-bit word) unchanged. No mask
widened to 64. The first kernel's __shfl_up_sync(...,kidthread) is also safe: nKthreads
divides 32 (constraint 32%Kplus1==0) so nKthreads-groups never straddle a 32-lane
boundary. On-device bitstream is wave-width-invariant by construction; the fat-binary
gfx90a;gfx1100 check + wave64 test pass are corroborating, not the proof.

(b) cuRAND distinct-type mapping -- CORRECT. The backend uses CudaArray<curandState>
(bit_line_maker.cu:90,131; test_helper.cu:42), CudaArray<curandState_t> at call sites
(cuda_util.h:414-415,504; cuda_util.cu:179), AND an explicit instantiation + method
specializations of CudaArray<curandStateXORWOW> (cuda_util.cu:1102/1165/1168/1171/1407).
In CUDA all three are the one XORWOW type. Aliasing all three to hiprandState_t makes
the explicit instantiation match every call-site type; mapping curandStateXORWOW to
hiprandStateXORWOW_t separately would leave CudaArray<hiprandState>'s specializations
undefined -> the exact ImportError the porter hit. No layout conflation: hipRAND's
default state IS the XORWOW state, and producer+consumer share the single aliased type
within this build, so there is no two-different-layouts hazard.

Also confirmed: cuBLAS status switch has no duplicate-case collision
(LICENSE_ERROR->UNKNOWN=11 is distinct from the 7 other mapped values, hipblas-common.h);
device-side cuBLAS (kernelCublasCreateDevice/getDeviceHandle) is fully inside
#ifdef RPU_WITH_CUBLAS_DEVICE which is never defined in any build path; host DEVICE
pointer-mode (nrm2) is on the host handle and hipBLAS-supported; BlockScan TempStorage
used exactly once (no wave64 reuse race); pinned mem cudaMallocHost/cudaFreeHost aliased;
ATen stream swap preserves at::cuda::getCurrentCUDAStream() at all 9 call sites; CMake
CMAKE_HIP_ARCHITECTURES default gfx90a only-when-unset (no hardcode), USE_HIP default OFF,
IPO off for HIP, CUDA path byte-identical; commit message [ROCm] 55 chars, Claude named,
Test Plan present, no noreply trailer, no MOAT jargon, ASCII-clean, no AMD-internal refs.
The 1 CPU-tile InferenceCuda program_weights failure is a pre-existing stochastic
convergence test (passes in isolation, CUDA variant 8/8), not a port regression.

## Validation 2026-06-04 (linux-gfx1100, RDNA3 native wave32)

GPU: AMD Radeon Pro W7800 48GB (gfx1100, wave32 native). ROCm 7.2.1. HIP_VISIBLE_DEVICES=1.
Fork: AMD-Ecosystem/aihwkit moat-port @ 9b4f7be7406cc939109690eb9e05f9ba2dcd3a5c.

Build: setup.py build_ext --inplace (scikit-build), USE_HIP=ON USE_CUDA=OFF
RPU_CXX_STANDARD=20 CMAKE_HIP_ARCHITECTURES=gfx1100. Build time ~2 min.
rpu_base.cpython-312-x86_64-linux-gnu.so carries gfx1100 code objects (confirmed via
llvm-objdump --offloading: 28+ amdgcn-amd-amdhsa--gfx1100 bundles).

Wave32 confirmation: gfx1100 is a native wave32 arch -- each physical wavefront is
exactly one 32-lane logical warp, so the __ballot_sync shift-by-(__lane_id()&0x20) in
cuda_to_hip.h is always a shift-by-0. The bit_line_maker packed format is word-identical
to CUDA wave32 by construction, confirmed by test_specific_tiles.py passing below.

Test results (all with PYTHONPATH=src HIP_VISIBLE_DEVICES=1):
- tests/test_specific_tiles.py: **18/18 PASSED** (CRITICAL -- bit_line_maker +
  pulsed-weight-update warp-size path on gfx1100 native wave32; 9 Cuda-parametrized cases).
- tests/test_simulator_tiles.py + tests/test_bindings_tiles.py: **part of 1521 passed, 0 failed**.
- tests/test_torch_tiles.py + tests/test_inference_tiles.py: **part of 1521 passed, 0 failed**.
- tests/test_layers_linear.py + tests/test_layers_convolution.py: **part of 1521 passed, 0 failed**.

Total across all suites: 1521 passed, 327 skipped, 0 failed (1848 collected).
(Lead gfx90a: 1521 passed, 383 skipped -- skip count varies by arch as some tests query
wave size or arch capabilities; pass count and zero failures match exactly.)

Verdict: PASS. All suites pass on gfx1100 native wave32 with no regressions.
Transitioning linux-gfx1100 to completed (validated_sha 9b4f7be).

## Validation 2026-06-07 (windows-gfx1201, RDNA4 native wave32)

GPU: AMD Radeon RX 9070 XT (gfx1201, wave32 native). ROCm 7.14.0a20260604 (TheRock venv).
HIP_VISIBLE_DEVICES=0 (gfx1201 is device index 0 on this host; gfx1101 is index 1).
Fork: AMD-Ecosystem/aihwkit moat-port @ 50360f7a07281ce9cf0272b2e078e6821d5f9a07.

Three Windows-specific fixes were needed on top of the Linux port (9b4f7be), committed as
a second commit on moat-port:

1. CMakeLists.txt: guard MSVC-only /O2 flag with if(MSVC) instead of if(WIN32). amdclang++
   on Windows is !MSVC and rejects /O2.

2. rpu_base_tiles_cuda.cpp: replace `using c10::cuda::getCurrentCUDAStream` with an inline
   wrapper calling c10::hip::getCurrentHIPStream. Torch 2.9/ROCm 7.14 removed the
   getCurrentCUDAStream alias from c10::cuda namespace in HIPStream.h.

3. pwu_kernel_parameter_base.h: change PulsedUpdateMetaParameter forward declaration from
   `class` to `struct` (matching rpu_pulsed_meta_parameter.h and rpucuda_pulsed_device.h).
   On Linux/ELF both mangle identically; on Windows/MSVC-ABI (used by amdclang++), struct
   and class produce different name mangling (AEBU vs AEBV), causing virtual method
   implementations in RPU_GPU.lib to not resolve at link time despite being present.

Build: CMake + Ninja, amdclang++/lld-link. All-clang (MSVC host unsupported with HIP).
Build flags require post-cmake manual steps in build.ninja:
- Remove -fuse-ld=lld-link injected by CMake 4.x into HIP device-link steps (keep it for
  the final host+device combined link of rpu_base.pyd)
- Replace /WHOLEARCHIVE via -Xlinker for RPU_GPU.lib in LINK_LIBRARIES
- Add c10_hip.lib, torch_hip.lib, and a generated libomp140.lib (from libomp140.x86_64.dll;
  import lib DLL name must include .dll extension or Windows loader fails to find the file)
- Add mypy's stubgen.exe path explicitly in POST_BUILD

Runtime: rpu_base.cp312-win_amd64.pyd requires ROCm DLLs. For Python import to work,
torch must be imported first (which preloads ROCm DLLs via rocm_sdk.preload_libraries),
AND several DLLs must be present in the package directory next to the pyd:
amd_comgr.dll, amdhip64_7.dll, c10_hip.dll, hipblas.dll, hiprand.dll, rocm-openblas.dll,
rocm_kpack.dll, rocrand.dll, rocblas.dll, rocsolver.dll, shm.dll.
The simulator/__init__.py already imports torch before rpu_base, satisfying the preload
requirement for the test suite.

gfx1201 wave32 note: RDNA4 is native wave32, so the __ballot_sync shift-by-(__lane_id()&0x20)
is always a shift-by-0 (identical to CUDA wave32 behavior). The bit_line_maker packed format
is byte-identical to gfx1100 by construction.

Test results (PYTHONPATH=src, HIP_VISIBLE_DEVICES=0):
- tests/test_specific_tiles.py: **18/18 PASSED** (CRITICAL -- bit_line_maker + pulsed-weight-update
  warp-size path; 9 Cuda-parametrized cases on gfx1201 native wave32).
- tests/test_simulator_tiles.py + tests/test_bindings_tiles.py: **530 passed, 56 skipped, 1 failed**.
  The 1 failure is TileForwardBackwardTest_Inference::test_set_forward_out_noise_std -- a stochastic
  test that passes in isolation (1/1) and is a pre-existing non-CUDA flakiness, not a port regression.
- tests/test_torch_tiles.py + tests/test_inference_tiles.py: **406 passed, 55 skipped, 0 failed**.
- tests/test_layers_linear.py + tests/test_layers_convolution.py: **566 passed, 216 skipped, 0 failed**.

Total GPU-gated tests: 1520 passed, 327 skipped, 1 failed (stochastic non-GPU pre-existing).
Verdict: PASS. Transitioning windows-gfx1201 to completed (validated_sha 50360f7).

## Revalidation 2026-06-08 (linux-gfx90a)

State: revalidate (validated_sha 9b4f7be7 -> head_sha 50360f7a -> new head d6d4561).

Delta classification: The 9b4f7be7..50360f7a delta (Windows Clang fix) was classified `mixed`
by moatlib.classify. Binary equivalence check revealed a Linux compilation failure: the Windows
fix used `c10::hip::getCurrentHIPStream(device_index)` unconditionally, but that symbol is
guarded by `#ifdef USE_ROCM` in HIPStream.h and aihwkit does not define USE_ROCM -- so the
build failed on Linux ROCm 7.2.1 with "no member named 'getCurrentHIPStream' in namespace
'c10::hip'". This is the "Windows commit breaks Linux ROCm compilation" trap from CLAUDE.md.

Fix applied (new commit d6d4561 on moat-port on top of 50360f7a): gate the function body on
HIP_VERSION_MINOR. ROCm <= 7.2 uses `c10::cuda::getCurrentCUDAStream` (still present in
torch 2.13/ROCm 7.2.1 HIPStream.h). ROCm >= 7.14 uses `c10::hip::getCurrentHIPStream`
(supported by the TheRock torch headers on Windows which expose it without the USE_ROCM guard,
as proven by the windows-gfx1201 validation at 50360f7a). This is a host-side change; device
code objects are unchanged on gfx90a.

Build: setup.py build_ext --inplace, USE_HIP=ON USE_CUDA=OFF RPU_CXX_STANDARD=20
CMAKE_HIP_ARCHITECTURES=gfx90a. 29 gfx90a code objects confirmed. Build time ~216 s.

Full GPU test suite (HIP_VISIBLE_DEVICES=3, gfx90a wave64, ROCm 7.2.1):
- tests/test_specific_tiles.py: **18/18 PASSED** (CRITICAL -- bit_line_maker + pulsed-weight-update warp-size path on gfx90a wave64).
- tests/test_simulator_tiles.py + tests/test_bindings_tiles.py: **531 passed, 56 skipped, 0 failed**.
- tests/test_torch_tiles.py + tests/test_inference_tiles.py: **406 passed, 55 skipped, 0 failed**.
- tests/test_layers_linear.py + tests/test_layers_convolution.py: **566 passed, 216 skipped, 0 failed**.

Total: 1521 passed, 383 skipped, 0 failed. Identical pass count to original validation.
Verdict: PASS. Transitioning linux-gfx90a to completed (validated_sha d6d4561).

## Re-key 2026-06-08 (linux-gfx90a, delta-ported at b346589)

Re-keyed the at::cuda::getCurrentCUDAStream shim in rpu_base_tiles_cuda.cpp from a
ROCm-version proxy to the correct axis: the torch hipify generation. This TU is never
hipified by PyTorch source-hipify (aihwkit is scikit-build/CMake with its own USE_HIP),
so it must hand-pick the c10 stream symbol. The real selector is the hipify version:
- hipify v2 (masquerading, this Linux env: torch 2.13, hipify 2.0.0): c10::cuda::
  getCurrentCUDAStream is the public API; c10::hip::getCurrentHIPStream is #ifdef
  USE_ROCM and this build defines USE_HIP not USE_ROCM, so only c10::cuda works.
- hipify v1 (rename, Windows TheRock torch 2.9.1): c10::cuda::getCurrentCUDAStream is
  removed, so c10::hip::getCurrentHIPStream is required.

The old d6d4561 gate (HIP_VERSION >= 7.14 -> c10::hip) worked only because in our fleet
ROCm version anti-correlates with the hipify generation (ROCm 7.2 + new torch/v2 on
Linux; ROCm 7.14 + old torch/v1 on Windows). Now CMake (cmake/dependencies_hip.cmake)
probes the build's own torch via RPU_PYTHON_EXECUTABLE
(`python -c "from torch.utils.hipify import __version__"`), defines TORCH_HIPIFY_V2 on
the rpu_base target when >= 2.0.0, and the cpp keys on `#if defined(TORCH_HIPIFY_V2)`.
The sense FLIPS vs the old gate (v2 now takes the c10::cuda branch). Detection failure
leaves it undefined = v1 default. Removed the now-unused <hip/hip_version.h> include.

CMake on this Linux env logged `-- torch hipify version: 2.0.0` and put -DTORCH_HIPIFY_V2
on the rpu_base_tiles_cuda.cpp.o compile line (confirmed in build.ninja DEFINES).

Behavior-preservation proof (the gate for this delta, no full GPU re-run required):
codeobj_diff between a pristine d6d4561 build and the b346589 build of
rpu_base.cpython-312-x86_64-linux-gnu.so (both 337135072 bytes, 29 gfx90a code objects):
`verdict=identical -- exported symbols + device ISA identical (53320 exports)`. On Linux
v2 the re-key selects the SAME c10::cuda::getCurrentCUDAStream the old gate's #else branch
already selected (ROCm 7.2 < 7.14), so the device ISA is unchanged by construction; the
diff confirms it.

GPU smoke on MI250X (gfx90a wave64, ROCm 7.2.1, HIP_VISIBLE_DEVICES=0): rpu_base loads,
rpu_base.cuda.is_compiled()=True; tests/test_specific_tiles.py 18/18 PASS (the critical
bit_line_maker pulsed-update warp-size path); tests/test_simulator_tiles.py -k Cuda 264
passed 0 failed; tests/test_inference_tiles.py -k Cuda 32 passed 0 failed.

Commit b346589 on top of d6d4561 (new commit, not amend). This makes aihwkit the
reference example for the PORTING_GUIDE "key on hipify generation, not ROCm version"
entry. Linux-gfx90a -> delta-ported.

## Revalidation 2026-06-08 (linux-gfx1100)

State: revalidate (validated_sha 9b4f7be -> head_sha d6d4561).
GPU: AMD Radeon Pro W7800 48GB (gfx1100, wave32 native). ROCm 7.2.1. HIP_VISIBLE_DEVICES=2.

Delta 9b4f7be..d6d4561 (2 commits: Windows Clang build fixes + getCurrentCUDAStream ROCm compat):
- CMakeLists.txt: guard /O2 with if(MSVC) instead of if(WIN32). On Linux MSVC=false; the else() branch is unchanged.
- rpu_base_tiles_cuda.cpp: HIP_VERSION_MINOR-gated getCurrentHIPStream/getCurrentCUDAStream. On Linux ROCm 7.2.1: HIP_VERSION_MAJOR=7, HIP_VERSION_MINOR=2 < 14, so c10::cuda::getCurrentCUDAStream path taken -- same as before the change.
- pwu_kernel_parameter_base.h: class->struct for PulsedUpdateMetaParameter forward declaration. On Linux/ELF both mangle identically; no ABI impact.

No .cu device files changed. Binary equivalence check:

Build commands (HIP_VISIBLE_DEVICES=2, CMAKE_HIP_ARCHITECTURES=gfx1100):
```
cmake -S . -B build_hip -GNinja -DUSE_HIP=ON -DUSE_CUDA=OFF -DRPU_CXX_STANDARD=20 \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH="${TORCH_CMAKE};/opt/rocm" -DRPU_BLAS=OpenBLAS -DBUILD_TEST=OFF \
  -DRPU_USE_TORCH_BUFFERS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build_hip -j16
```

codeobj_diff result:
  src/aihwkit/simulator/rpu_base.cpython-312-x86_64-linux-gnu.so: identical (exported symbols + device ISA identical (11257 exports))
  verdict=identical

Carry-forward applied: moatlib carry-forward binary-equiv, validated_sha -> d6d4561.
No GPU re-run required. linux-gfx1100 -> completed.

## Review 2026-06-08 (reviewer, linux-gfx90a, re-key delta d6d4561..b346589)

Verdict: review-passed. Reviewed the hipify-version re-key of the
at::cuda::getCurrentCUDAStream shim (3 files, +35/-7). No defects found; all
load-bearing claims verified against the build env's torch headers, not trusted.

No blocking findings. Verified directly:

- Probe (cmake/dependencies_hip.cmake:34-46): uses RPU_PYTHON_EXECUTABLE, which
  dependencies.cmake:84 sets from Python3_EXECUTABLE and is included at
  CMakeLists.txt:53, BEFORE dependencies_hip.cmake at :55 -- so the build's own
  Python runs the probe. Ran the exact probe command in the env: exit 0, stdout
  "2.0.0" clean; the NumPy import warning goes to stderr (ERROR_QUIET-suppressed,
  not captured into the version var). The RESULT==0 AND NOT STREQUAL "" guard is
  robust; detection failure leaves RPU_TORCH_HIPIFY_V2 unset (safe v1 default).
- Variable scope: set(RPU_TORCH_HIPIFY_V2 ON) is in the top-level include scope
  (CMakeLists.txt:55); src/aihwkit/simulator is add_subdirectory at :156 (> :55),
  so the child scope inherits it. target_compile_definitions(rpu_base PRIVATE
  TORCH_HIPIFY_V2) (src/aihwkit/simulator/CMakeLists.txt:32-34) applies ONLY to
  the pybind module target (the rpu_base_src/*.cpp binding TUs incl.
  rpu_base_tiles_cuda.cpp), NOT via add_compile_definitions -- so the .cu device
  TUs in RPU_GPU are untouched (consistent with codeobj_diff = identical).
- #if defined(TORCH_HIPIFY_V2) SENSE is correct (and is the flip of the old
  HIP_VERSION gate). Confirmed in this env's c10/hip/HIPStream.h: getCurrentCUDAStream
  is unconditional in c10::cuda (:235); getCurrentHIPStream is #ifdef USE_ROCM (:256)
  which this build does not define. So v2 -> c10::cuda::getCurrentCUDAStream (the
  only available symbol), v1 -> c10::hip::getCurrentHIPStream. Env hipify = 2.0.0,
  so VERSION_GREATER_EQUAL "2.0.0" true -> define set -> c10::cuda branch taken.
- Orphan cleanup complete: <hip/hip_version.h> removed; no remaining HIP_VERSION*
  macro usage in the TU (grep clean).
- CUDA/CPU paths unaffected: the shim is double-guarded by #ifdef RPU_USE_CUDA (:7)
  and #if defined(USE_HIP) (:17). A CUDA build (RPU_USE_CUDA set, USE_HIP unset)
  takes the #else at :39 (<ATen/cuda/CUDAContext.h>), unchanged; a pure-CPU build
  compiles none of it. TORCH_HIPIFY_V2 is only ever defined on the HIP pybind build.
- Commit hygiene: title 72 chars exactly, [ROCm] prefix; no MOAT jargon in message
  or comments; ASCII clean, no em-dash; no noreply trailer, no ghstack; Claude
  disclosed; Test Plan present; no AMD-internal account refs.

Carry-forward note: this delta changes only a host-side pybind TU and no .cu
device code; on Linux v2 it selects the same c10::cuda::getCurrentCUDAStream the
old #else already resolved, so gfx90a / gfx1100 / gfx1201 all carry forward via
.co byte-identity (gfx90a codeobj_diff already identical; gfx1100/gfx1201 same by
construction -- device ISA unchanged). Hands to validator for carry-forward
confirmation; no functional GPU re-run is required for this behavior-preserving
host-only change.

## Validation 2026-06-08 (linux-gfx90a, re-key carry-forward)

GPU: AMD Instinct MI250X / MI250 (gfx90a, wave64). ROCm 7.2.1. HIP_VISIBLE_DEVICES=0.
Delta: d6d4561 -> b346589 (hipify-version re-key, host-only pybind TU).

Build: CMake + Ninja at BOTH shas (fresh build dirs, not recycled). At b346589 cmake configured
with `-- torch hipify version: 2.0.0` and set -DTORCH_HIPIFY_V2 in build.ninja DEFINES for
rpu_base_tiles_cuda.cpp.o (confirmed). At d6d4561 (worktree, HIP_VERSION_MINOR gate, ROCm 7.2 <
7.14 takes the c10::cuda::getCurrentCUDAStream path). Both builds produced
rpu_base.cpython-312-x86_64-linux-gnu.so.

codeobj_diff: verdict=identical -- exported symbols + device ISA identical (53320 exports).
Matches the porter's prior run exactly. On Linux v2 both gates resolve the same
c10::cuda::getCurrentCUDAStream symbol, so device ISA is unchanged by construction; diff confirms.

GPU smoke (gfx90a wave64, HIP_VISIBLE_DEVICES=0): tests/test_specific_tiles.py 18/18 PASSED
(bit_line_maker + pulsed-weight-update warp-size path, 9 Cuda-parametrized cases).

Verdict: carry-forward confirmed. linux-gfx90a -> completed (validated_sha b346589).

## Revalidation 2026-06-08 (linux-gfx1100, delta d6d4561->b346589)

State: revalidate (validated_sha d6d4561 -> head_sha b346589).
GPU: AMD Radeon Pro W7800 48GB (gfx1100, wave32 native). ROCm 7.2.1. HIP_VISIBLE_DEVICES=1.

Delta d6d4561..b346589 (hipify-version re-key): changes only 3 host-side files --
cmake/dependencies_hip.cmake, src/aihwkit/simulator/CMakeLists.txt, and
src/aihwkit/simulator/rpu_base_src/rpu_base_tiles_cuda.cpp. No .cu device code changed.
On this Linux env, hipify version is 2.0.0 (v2), so TORCH_HIPIFY_V2 is defined and the
re-keyed gate selects the same c10::cuda::getCurrentCUDAStream the old HIP_VERSION_MINOR<14
branch already selected (ROCm 7.2 < 7.14). Device ISA is unchanged by construction.

Binary equivalence check:
- Build at d6d4561: cmake -S . -B build_gfx1100 -GNinja -DUSE_HIP=ON -DUSE_CUDA=OFF
  -DRPU_CXX_STANDARD=20 -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++
  -DCMAKE_PREFIX_PATH="${TORCH_CMAKE};/opt/rocm" -DRPU_BLAS=OpenBLAS -DBUILD_TEST=OFF
  -DRPU_USE_TORCH_BUFFERS=OFF -DCMAKE_BUILD_TYPE=Release; cmake --build build_gfx1100 -j16
- Build at b346589: same flags. Both built successfully (warnings only, no errors).
- codeobj_diff result:
    src/aihwkit/simulator/rpu_base.cpython-312-x86_64-linux-gnu.so: identical
    (exported symbols + device ISA identical (11257 exports))
    verdict=identical

Carry-forward applied. linux-gfx1100 -> completed (validated_sha b346589). No GPU re-run required.

## Validation 2026-06-08 (windows-gfx1201, carry-forward)

Delta: 50360f7a -> b346589 (3 host-side files only).

Method: source-class inspection.

Changed files:
- cmake/dependencies_hip.cmake: adds cmake `execute_process` to detect torch hipify version and set RPU_TORCH_HIPIFY_V2 if version >= 2.0.0
- src/aihwkit/simulator/CMakeLists.txt: passes TORCH_HIPIFY_V2 compile definition if RPU_TORCH_HIPIFY_V2 is set
- src/aihwkit/simulator/rpu_base_src/rpu_base_tiles_cuda.cpp: adds `#if defined(TORCH_HIPIFY_V2)` branch for getCurrentCUDAStream

On this Windows host (TheRock 7.14 PyTorch), torch hipify version is 1.0.0 (v1). Therefore TORCH_HIPIFY_V2 is NOT defined at configure time, and the #if branch is dead code. The compiled output at b346589 uses the same `c10::hip::getCurrentHIPStream(device_index)` path as 50360f7a. No GPU device code (.cu files) was changed. Device ISA for gfx1201 is identical by construction.

VERDICT: CARRY-FORWARD (source-class). State -> completed (validated_sha = b346589). No GPU re-run required.

## PR-prep 2026-06-08 (lead) -- docs + squash; carry-forward, no GPU re-run

Pre-PR cleanup. The port was already clean (no MOAT jargon in code or commit
messages; CMake arch handling already correct -- CMAKE_HIP_ARCHITECTURES,
default gfx90a only when unset). Only substantive prep was documentation.

- docs/source/developer_install.rst: documented the ROCm/HIP build alongside the
  CUDA build in house style -- a GPU build example, gfx-arch identification via
  rocminfo (parallel to the nvidia-smi CUDA_ARCH snippet), the USE_HIP row in the
  compilation-flags table, and a USE_HIP build example (setup.py + cmake, noted
  mutually exclusive with USE_CUDA). No ROCm wheel/conda/docker exists, so the
  prebuilt-install docs (install.rst, README install section) were left alone --
  ROCm is from-source only.
- README.md: feature line "(CUDA-capable)" -> "(CUDA- and ROCm/HIP-capable)".

Squashed the 4 port commits + the doc commit into ONE commit on the upstream
base (clean PR diff): 0b49124 [ROCm] Add AMD GPU (HIP) support to the RPUCuda
backend, parent 4d73afd. 11 files, +367/-31. The squashed message consolidates
the four commit messages and drops the stream-shim iteration narrative (it
describes the final TORCH_HIPIFY_V2-keyed shim, not the HIP_VERSION steps).

advance_head classified the doc delta doc-only; squash-carry-forward carried
linux-gfx90a, linux-gfx1100, windows-gfx1201 to 0b49124. gfx1151 kept blocked
(retired); gfx1101 stays port-ready (redundant Windows tier, gfx1201 satisfies
it). pr-ready=True.

NEXT: upstream-PR gate (lead-only, jeff approval). No existing jeffdaily PR on
IBM/aihwkit. PR body scopes out gfx1151; claims Linux gfx90a + gfx1100 and
Windows gfx1201.

## Validation 2026-06-19 (windows-gfx1101, RDNA3 native wave32)

GPU: AMD Radeon PRO V710 (gfx1101, wave32 native). ROCm 7.14.0a20260604 (TheRock venv).
HIP_VISIBLE_DEVICES=1 (gfx1101 is device index 1 on this host; gfx1201 is index 0).
Fork: AMD-Ecosystem/aihwkit moat-port @ 42e046594e91c1283ddd647d2165ba8b662b3999 (squashed PR commit).

Build: CMake + Ninja, amdclang++/lld-link, CMAKE_HIP_ARCHITECTURES=gfx1101.
Same three Windows-specific fixes as gfx1201 are in the squashed commit: if(MSVC) /O2 guard,
TORCH_HIPIFY_V2 detection for stream symbol, PulsedUpdateMetaParameter class->struct.

CMake configure flags:
  -DUSE_HIP=ON -DUSE_CUDA=OFF -DRPU_CXX_STANDARD=20 -DCMAKE_HIP_ARCHITECTURES=gfx1101
  -DCMAKE_HIP_COMPILER=amdclang++ -DCMAKE_C_COMPILER=amdclang -DCMAKE_CXX_COMPILER=amdclang++
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$ROCM_DEVEL;$ROCM_DEVEL/lib/cmake"
  -Dhip_DIR/hipblas_DIR/hipblas-common_DIR/hiprand_DIR/rocrand_DIR/hipcub_DIR/rocprim_DIR set explicitly
  -DOpenBLAS_INCLUDE_DIR=$ROCM_DEVEL/lib/host-math/include/openblas
  -DOpenBLAS_LIB=$ROCM_DEVEL/lib/host-math/lib/rocm-openblas.lib
  -DRPU_USE_TORCH_BUFFERS=OFF -DBUILD_TEST=OFF

build.ninja manual patches (same class as gfx1201):
- Add c10_hip.lib, torch_hip.lib (HIPStream symbols) to LINK_LIBRARIES
- Add libomp140.lib (generated from libomp140.x86_64.dll via llvm-dlltool) for OpenMP symbols
- Add -Xlinker /WHOLEARCHIVE:RPU_GPU.lib for complete template instantiation
- Fix POST_BUILD: replace bare 'stubgen' with full path to venv/Scripts/stubgen.exe

Runtime environment: same DLLs as gfx1201 (already in simulator/), pyd replaced with gfx1101 build.
ROCBLAS_TENSILE_LIBPATH=_rocm_sdk_libraries/bin/rocblas/library; ROCBLAS_USE_HIPBLASLT=0.

gfx1101 wave32 note: RDNA3 is native wave32, so the __ballot_sync shift-by-(__lane_id()&0x20)
is always a shift-by-0 (identical to gfx1100 and gfx1201 wave32 behavior). The bit_line_maker
packed format is byte-identical to gfx1100/gfx1201 by construction.

Test results (PYTHONPATH=src, HIP_VISIBLE_DEVICES=1):
- tests/test_specific_tiles.py: **18/18 PASSED** (CRITICAL -- bit_line_maker + pulsed-weight-update
  warp-size path; 9 Cuda-parametrized cases on gfx1101 native wave32).
- tests/test_simulator_tiles.py + tests/test_bindings_tiles.py: **531 passed, 56 skipped, 0 failed**.
- tests/test_torch_tiles.py + tests/test_inference_tiles.py: **406 passed, 55 skipped, 0 failed**.
- tests/test_layers_linear.py + tests/test_layers_convolution.py: **566 passed, 216 skipped, 0 failed**.

Total GPU-gated tests: 1521 passed, 383 skipped, 0 failed. Identical pass count to gfx90a.
Verdict: PASS. Transitioning windows-gfx1101 to completed (validated_sha 42e0465).

## Revalidation 2026-08-09 (linux-gfx90a)

State: revalidate (validated_sha 4bc09a0 -> head_sha 70577b5).
GPU: AMD Instinct MI250X / MI250 (gfx90a, wave64). ROCm 7.2.1. HIP_VISIBLE_DEVICES=2.

Delta 4bc09a0..70577b5 (1 commit, CMakeLists.txt only, +2/-3): drops the
`if(NOT DEFINED CMAKE_HIP_ARCHITECTURES) set(... "gfx90a" ...) endif()` pin,
leaving CMAKE_HIP_ARCHITECTURES to `enable_language(HIP)`'s own auto-detect
when a builder does not pass `-DCMAKE_HIP_ARCHITECTURES` explicitly. Our build
recipe always passes `-DCMAKE_HIP_ARCHITECTURES=gfx90a` explicitly, so this is
a default-path-only change here. `moatlib.py classify` returned `mixed`
(CMakeLists.txt token count differs), so did NOT auto-carry; ran the binary-
equivalence check per the mixed/unknown protocol.

Binary equivalence check (both shas built from the same absolute checkout
path, fresh build dirs, explicit CMAKE_HIP_ARCHITECTURES=gfx90a):
```
cd projects/aihwkit/src
git checkout 4bc09a0fa9a76d3038e6729ea03615fcc0beb76b
cmake -S . -B build_old -GNinja -DUSE_HIP=ON -DUSE_CUDA=OFF -DRPU_CXX_STANDARD=20 \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;/opt/rocm" -DRPU_BLAS=OpenBLAS -DBUILD_TEST=OFF \
  -DRPU_USE_TORCH_BUFFERS=OFF
cmake --build build_old -j16
git checkout 70577b578b7faa661611e905c0b9ec1a1d85bf33
cmake -S . -B build_new -GNinja <same flags>
cmake --build build_new -j16
python3 utils/codeobj_diff.py projects/aihwkit/src/build_old projects/aihwkit/src/build_new
```
Result: overall verdict `indeterminate`, but that came ONLY from CMake's own
compiler-ABI-detection scratch binaries (CMakeDetermineCompilerABI_*.bin,
CompilerIdC/CompilerIdCXX/CompilerIdHIP a.out, FindOpenMP ompver_*.bin) --
plain host x86-64 ELF test programs with no HIP device code at all (confirmed
via `file` + `nm -D`: only libc/GCC weak symbols, identical between old and
new). These are not part of the aihwkit build output and never ship. The one
real artifact, `rpu_base.cpython-312-x86_64-linux-gnu.so`, reported
**identical** -- exported symbols + device ISA identical (53232 exports).

GPU corroboration (HIP_VISIBLE_DEVICES=2, gfx90a wave64), rpu_base.so from the
head-sha build (build_new) copied into src/aihwkit/simulator/:
- Import smoke: `rpu_base.cuda.is_compiled()` True, `torch.cuda.get_device_name(0)`
  = "AMD Instinct MI250X / MI250".
- tests/test_specific_tiles.py: **18/18 PASSED** (CRITICAL -- bit_line_maker +
  pulsed-weight-update warp-size path).
- tests/test_simulator_tiles.py + tests/test_bindings_tiles.py `-k Cuda`:
  **284 passed, 47 skipped, 0 failed**.
- tests/test_inference_tiles.py `-k Cuda`: **32 passed, 22 skipped, 0 failed**.

CUDA no-regression gate: never previously recorded for this project at any
head_sha, so ran it here (compile-only, no NVIDIA GPU on host). Worked around
the two known environmental walls (ROCm-build torch/include missing
c10/cuda/impl/cuda_cmake_macros.h; torch/headeronly/util/complex.h duplicated-
token #if guard) by building against a scratch venv with pip-installed
`torch==2.11.0+cu128` (CUDA wheel). RPU_CUDA_ARCHITECTURES is already a fixed
cache-var list ("75;80;89", includes 80) in CMakeLists.txt -- not `native`
autodetect -- so no arch-pin patch was needed.
```
python3 -m venv venv && source venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128
pip install numpy pybind11 scikit-build cmake
cd projects/aihwkit/src   # at head_sha 70577b578b7faa661611e905c0b9ec1a1d85bf33
cmake -S . -B build_cuda_head -GNinja -DUSE_CUDA=ON -DUSE_HIP=OFF -DRPU_CXX_STANDARD=17 \
  -DCMAKE_CUDA_COMPILER=/opt/conda/envs/cuda-12.8/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE" -DRPU_BLAS=OpenBLAS -DBUILD_TEST=OFF -DRPU_USE_TORCH_BUFFERS=OFF
cmake --build build_cuda_head -j16
```
Result: clean build, exit 0, produced rpu_base.cpython-312-x86_64-linux-gnu.so
(198 MB) with real CUDA sm_75/sm_80/sm_89 code objects for bit_line_maker.cu
and all RPU_GPU .cu sources. No `-fvisibility=hidden`-on-nvcc-style failure,
no `atomicAdd(double*)` overload failure (would have signaled a wrong/native
arch pin). CUDA path is a pure passthrough -- no regression.

Jargon: `python3 utils/jargon.py --port aihwkit` -> clean.

Verdict: PASS (binary-equivalence carry-forward, corroborated by real-GPU
smoke). Transitioning linux-gfx90a to completed (validated_sha 70577b5).

## Sync round 2026-09-08 (porter, linux-gfx90a) -- absorb upstream at 60ffe9e

Context: IBM closed PR #770 unmerged and adopted the fork by reference
(README section "Running on AMD GPUs (ROCm/HIP)", merged as upstream #789).
The project is a maintained fork now; `upstream.py --drift` reported upstream
master 14 commits past the merge-base with a merge conflict in rpu_cub.h.

Round: staged on moat-sync-60ffe9e (base 70577b5 = published tip), merge
commit eb4d017 = `git merge 60ffe9e` (merge, never rebase -- the README tells
people to clone moat-port by name).

One conflict, src/rpucuda/cuda/rpu_cub.h: upstream appended a CCCL 3.0 shim
(aliases for cub::TransformInputIterator / CountingInputIterator, removed in
CUB 3.0 / CUDA 13) directly after `#include <cub/cub.cuh>`, the region our
USE_HIP guard wraps; git matched their closing `#endif` (CUB_VERSION) with
ours (USE_HIP) as common. Resolved by keeping the shim inside the CUDA-side
`#else` branch and closing BOTH conditionals. The HIP side needs no
counterpart: the shim is keyed to CUB_VERSION >= 300000, which only CUDA's
CUB defines, and hipCUB (ROCm 7.14) still ships
hipcub/iterator/transform_input_iterator.hpp and counting_input_iterator.hpp
(call sites go through RPU_CUB_NS_QUALIFIER -> hipcub::). Verified by clean
compile of maximizer.cu / noise_manager.cu / weight_clipper_cuda.cu.

Environment (changed since the 2026-08-09 revalidation): ROCm 7.14 nightly
via the pip rocm_sdk_devel package (no /opt/rocm on this host now), torch
2.14.0a0 nightly. Toolchain paths:
```
R=/opt/conda/envs/py_3.12/lib/python3.12/site-packages/_rocm_sdk_devel
TORCH_CMAKE=$(python -c "import torch,os;print(os.path.dirname(torch.__file__))")/share/cmake
cmake -S . -B build_hip -GNinja -DUSE_HIP=ON -DUSE_CUDA=OFF -DRPU_CXX_STANDARD=20 \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$R" -DRPU_BLAS=OpenBLAS -DBUILD_TEST=OFF \
  -DRPU_USE_TORCH_BUFFERS=OFF
cmake --build build_hip -j32     # 78/78, warnings only
```
The env torch is built against NumPy 1.x while the conda env carries numpy
2.5.2, which breaks torch<->numpy interop the tests need; tests ran from a
scratch venv (`python3 -m venv --system-site-packages` + `pip install
"numpy<2"`), NOT by downgrading the shared env.

Tests (HIP_VISIBLE_DEVICES=0, PYTHONPATH=src, .so copied from build_hip):
- tests/test_specific_tiles.py: **36 passed** (suite grew from 18 upstream;
  CRITICAL bit_line_maker / pulsed-update warp-size gate -- PASS).
- test_simulator_tiles.py + test_bindings_tiles.py -k Cuda: **285 passed,
  47 skipped, 0 failed** (was 284 at 70577b5; upstream added a case).
- test_inference_tiles.py + test_torch_tiles.py -k Cuda: 40 passed, 23
  skipped, **1 failed**: TorchInferenceTest_TorchInferenceCuda
  test_input_range_grad (torch tile input_range.grad -0.0005 vs rpu_base
  -0.0187 at decimal=4). NOT a sync regression: rebuilt the old validated
  head 70577b5 in a worktree with the same toolchain and the failure is
  byte-identical there (same -0.0005/-0.0187/0.01819531). Toolchain drift
  since the June ROCm 7.2.1 pass; registered as deferral
  aihwkit-input-range-grad-drift, CPU variant passes 2/2.
- tests/test_analog_ctx.py (new upstream suite, #765): **177 passed, 29
  skipped** on GPU.

Fork mirror: master fast-forwarded to 60ffe9e by `upstream.py --drift
--apply` before the round.

Next: reviewer on the delta 70577b5..eb4d017, then per-platform revalidation
(head move flipped all four platforms to revalidate), then
`upstream.py --fix-review` / `/moat approve` / `--merge-fix --apply` (which
tags the tip rocm-<date>).

## Review 2026-09-09 (reviewer, linux-gfx90a, sync delta 70577b5..eb4d017)

Scope: sync round moat-sync-60ffe9e -- upstream master (14 commits) merged
into the port branch, one conflict resolution (rpu_cub.h).

Merge fidelity (the core check for a sync merge): re-derived the port's diff
on both sides -- `diff <(git diff 4302aaf 70577b5) <(git diff 60ffe9e
eb4d017)` is 48 lines, all hunk offsets, blob ids, and the intended
rpu_cub.h resolution. Nothing of the port dropped, nothing of upstream
altered. Merge has exactly the two intended parents.

Absorbed device code scanned for fault classes: no warp intrinsics, no
hardcoded 32, no lane masks in the delta (kernelApplyChopperCorrectionToWeights
is a grid-stride elementwise kernel; retune logic is host-side; new
getWeightsCuda/setWeightsCuda use cudaMemcpyAsync D2D through the compat
header -- clean compile proves coverage). Upstream CMake changes are all
inside if(USE_CUDA); HIP path untouched. jargon.py --port: clean. Fork tree
clean. Reviewer re-ran test_specific_tiles.py: 36/36.

Findings:
1. cuda-to-rocm skill lacked the CCCL 3.0 shim lesson (checklist 9);
   ADDED to references/fault-classes.md in this round (build section).
2. Validators: include tests/test_layers_linear.py + test_layers_convolution.py
   in this round's revalidation -- upstream #765 rewrote the python tile
   stack (base/periphery/functions/module/array/transfer) that those suites
   exercise, and this round's porter run covered specific/simulator/bindings/
   inference/torch/analog_ctx but not layers.
3. audit-commits flags published tip 70577b5 "body has no Test Plan" --
   pre-existing on the branch PR #770 shipped and upstream's README links;
   immutable (rewriting the advertised branch is the one forbidden fix).
   Expect the flag to persist; do not "fix" it.

Verdict: review-passed. test_input_range_grad exoneration (toolchain drift,
identical at old head) accepted; deferral aihwkit-input-range-grad-drift
covers the investigation.

## Revalidation 2026-09-09 (validator, linux-gfx90a, sync tip eb4d017)

State: revalidate (validated_sha 70577b5 -> head eb4d017, sync round
moat-sync-60ffe9e). GPU: AMD Instinct MI250X / MI250 (gfx90a, wave64).
ROCm 7.14 nightly (pip rocm_sdk_devel), torch 2.14.0a0 nightly,
HIP_VISIBLE_DEVICES=0. Build: build_hip at eb4d017 (ninja no-work,
installed .so byte-identical to the build artifact). Tests from the
numpy<2 scratch venv (see the sync-round entry for why).

- test_specific_tiles + test_simulator_tiles + test_bindings_tiles (FULL,
  CPU+GPU): **568 passed, 57 skipped, 0 failed**. The June-known stochastic
  CPU flake (TileTest_Inference test_program_weights) passed this run.
- test_torch_tiles + test_inference_tiles (FULL): **405 passed, 55 skipped,
  1 failed** -- the known TorchInferenceCuda test_input_range_grad toolchain
  drift, byte-identical at the OLD validated head on this toolchain
  (exonerated in the sync-round entry; deferral
  aihwkit-input-range-grad-drift).
- test_layers_linear + test_layers_convolution (review directive -- #765
  rewrote the python tile stack they exercise): **566 passed, 216 skipped**,
  matching the June 2026-06-04 bar exactly.
- test_analog_ctx (new upstream suite): **177 passed, 29 skipped**.

Verdict: PASS at eb4d017. Transitioning linux-gfx90a to completed.

## Revalidation 2026-11-04 (validator, linux-gfx1100, sync tip eb4d017)

State: revalidate (validated_sha 70577b5 -> head eb4d017, sync round
moat-sync-60ffe9e). `classify 70577b5 eb4d017` -> class=unknown (the merge
brings upstream device code, e.g. kernelApplyChopperCorrectionToWeights), so
full real-GPU run, no carry-forward attempt.
GPU: AMD Radeon Pro W7800 48GB (gfx1100, wave32 native), HIP_VISIBLE_DEVICES=2.
Toolchain (changed since June): ROCm 10.1.0 from the pip rocm-sdk-devel
package (no /opt/rocm), torch 2.16.0a0+git6c3af02 (HIP 7.16), Python 3.11
venv, numpy 1.26.4 (no numpy<2 scratch venv needed here). OpenBLAS from
`apt-get install libopenblas-dev`.

Build note: this Python is a virtualenv, and upstream CMakeLists.txt
*replaces* CMAKE_PREFIX_PATH with $VIRTUAL_ENV when VIRTUAL_ENV is set, so
the `-DCMAKE_PREFIX_PATH=...;$R` value is lost and `find_package(hip)`
fails. Passing `-DROCM_PATH=$R` (the knob dependencies_hip.cmake appends
after that) fixes it. Pre-existing upstream behaviour, not a port defect.
```
R=/opt/python-3.11-venv/lib/python3.11/site-packages/_rocm_sdk_devel
TORCH_CMAKE=$(python -c "import torch,os;print(os.path.dirname(torch.__file__))")/share/cmake
cmake -S . -B build_hip -GNinja -DUSE_HIP=ON -DUSE_CUDA=OFF -DRPU_CXX_STANDARD=20 \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang++ \
  -DROCM_PATH=$R -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$R" -DRPU_BLAS=OpenBLAS \
  -DBUILD_TEST=OFF -DRPU_USE_TORCH_BUFFERS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build_hip -j16      # 78/78, warnings only
cp build_hip/src/aihwkit/simulator/rpu_base.cpython-311-x86_64-linux-gnu.so src/aihwkit/simulator/
```
`llvm-objdump --offloading` on the .so: 29 amdgcn-amd-amdhsa--gfx1100 bundles.

Tests (`ulimit -c 0; PYTHONPATH=src python -m pytest -q -p no:cacheprovider ...`):
- test_specific_tiles + test_simulator_tiles + test_bindings_tiles (FULL,
  CPU+GPU): **568 passed, 57 skipped, 0 failed** (bit_line_maker /
  pulsed-update warp-size gate on native wave32 -- PASS).
- test_torch_tiles + test_inference_tiles (FULL): **405 passed, 55 skipped,
  1 failed** -- TorchInferenceTest_TorchInferenceCuda::test_input_range_grad,
  x=-0.0005 vs y=-0.0187, max abs diff 0.01819531: the same numbers gfx90a
  reported. Rebuilt the old validated head 70577b5 in a worktree with this
  identical toolchain and flags: the same test fails with the same
  magnitudes there, and the CPU variant passes at both heads. Not a sync
  regression; deferral aihwkit-input-range-grad-drift covers it (now seen
  on wave64 ROCm 7.14 and wave32 ROCm 10.1 with identical values, which
  points away from a device-arch cause).
- test_layers_linear + test_layers_convolution (review directive):
  **566 passed, 216 skipped**, matching gfx90a exactly.
- test_analog_ctx (new upstream suite): **177 passed, 29 skipped**.

CUDA gate at eb4d017: NOT run (last recorded at 70577b5). This host has no
CUDA toolkit and no conda; installing Miniforge here was refused by the
session sandbox. cuda-not-validated: no CUDA toolkit on this host. The
delta's rpu_cub.h conflict resolution touches the CUDA-side `#else` branch,
so the next Linux host with /opt/conda/envs/cuda-12.8 should run it.

Jargon: `python3 utils/jargon.py --port aihwkit` -> clean (after creating
local master / moat-sync-60ffe9e refs in the fresh clone). Docs: README
"Running on AMD GPUs (ROCm/HIP)" present. Fork tree clean (only untracked
build_hip/).

Verdict: PASS at eb4d017. Transitioning linux-gfx1100 to completed.

## Validation 2026-11-04 (validator, windows-gfx1151, sync tip eb4d017)

State: port-ready (first validation on this platform). GPU: AMD Radeon 8060S
(gfx1151, RDNA3.5, wave32 native, APU), HIP_VISIBLE_DEVICES=0. Toolchain:
TheRock ROCm 7.14.0a20260519 (HIP 7.13) with torch 2.12.0+rocm7.14.0a20260519,
Python 3.12.10, scratch venv with numpy 1.26.4 (torch312 venv on a .pth for
torch; shared env untouched), pybind11 3.1.0, cmake 4.4.4, Ninja. Fork cloned
fresh; built the detached sync tip eb4d017 (moat-port itself is frozen at
70577b5 and was not touched; no push to the fork).

Build (all-clang-cl, per the Windows recipe; no source changes):
```
cmake -S . -B build_hip -GNinja -DUSE_HIP=ON -DUSE_CUDA=OFF -DRPU_CXX_STANDARD=20 \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DCMAKE_C_COMPILER=$R/lib/llvm/bin/clang-cl.exe \
  -DCMAKE_CXX_COMPILER=<same> -DCMAKE_HIP_COMPILER=<same> -DCMAKE_HIP_STANDARD=20 \
  -DPython3_EXECUTABLE/-DPython_EXECUTABLE/-DPYTHON_EXECUTABLE=<scratch venv python> \
  -DCMAKE_PREFIX_PATH="$TORCH/share/cmake;$R;$R/lib/cmake" -DROCM_PATH=$R -DRPU_BLAS=OpenBLAS \
  -DOpenBLAS_INCLUDE_DIR=$R/lib/host-math/include/openblas \
  -DOpenBLAS_LIB=$R/lib/host-math/lib/rocm-openblas.lib -DRPU_USE_TORCH_BUFFERS=OFF \
  -DBUILD_TEST=OFF -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_FLAGS='-DWIN32 -D_WINDOWS -GR -EHsc'
cmake --build build_hip -j6        # 78/78
```
Same three class of local build.ninja edits as the earlier Windows platforms for
the final rpu_base.pyd link (lld-link directly): append c10_hip.lib torch_hip.lib
and a libomp140.lib generated from torch's libomp140.x86_64.dll (llvm-readobj
--coff-exports -> .def -> llvm-dlltool), add /WHOLEARCHIVE:RPU_GPU.lib to
LINK_FLAGS, give POST_BUILD stubgen its full path. Without c10_hip/torch_hip the
link fails on c10::cuda::getCurrentCUDAStream / CUDAStream::stream; without
libomp140 on __kmpc_*.

New fault class found with all-clang-cl (build configuration, not a port bug):
CMake gives HIP-language TUs no /EHsc or /GR (CMAKE_HIP_FLAGS defaults to
/DWIN32 /D_WINDOWS), and the rpu_base binding TUs are LANGUAGE HIP. Compiled
without exception handling, every C++ exception thrown into pybind11 (e.g.
load_extra with a missing key, set_weights with a wrong shape) goes to
terminate: "Fatal Python error: Aborted", exit 127 under bash, killing the whole
pytest run at TileTest_FloatingPoint::test_dump_extra. Fix is the
CMAKE_HIP_FLAGS above on the configure line (use dash spelling; MSYS rewrites a
leading /X argument into a path). The earlier gfx1201/gfx1101 builds used the
gcc-driver amdclang++, where exceptions are on by default, which is why they
never saw it. If a maintainer wants the Windows recipe to be clang-cl, the
project's CMake could add EHsc to the HIP flags itself; not changed here (the
branch is frozen and the flag fits the recipe).

Runtime: TheRock amdhip64_7.dll, amd_comgr0713.dll, hiprtc*.dll, rocm_kpack.dll
copied next to the pyd (removed afterwards; untracked). ROCBLAS_USE_HIPBLASLT=0.
Tests (`ulimit -c 0; PYTHONPATH=src python -m pytest -q -p no:cacheprovider ...`):
- test_specific_tiles: **36 passed** (bit_line_maker / pulsed-update warp-size
  gate on native wave32; suite grew 18 -> 36 upstream).
- test_simulator_tiles + test_bindings_tiles: **532 passed, 57 skipped, 0 failed**
  (gfx1100 Linux: 568/57 for these two plus specific = same 532 + 36).
- test_torch_tiles + test_inference_tiles: **406 passed, 55 skipped, 0 failed**.
  This includes TorchInferenceCuda::test_input_range_grad, which PASSES here
  (also re-run alone: 4 passed under -k test_input_range_grad). Deferral
  aihwkit-input-range-grad-drift (not ruled on) failed on gfx90a (ROCm 7.14 /
  torch 2.14) and gfx1100 (ROCm 10.1 / torch 2.16); here torch is 2.12 with
  ROCm 7.13 runtime, matching the toolchain-drift hypothesis, not an arch effect.
- test_layers_linear + test_layers_convolution: **566 passed, 216 skipped**
  (identical to gfx90a and gfx1100).
- test_analog_ctx: **177 passed, 29 skipped, 113 subtests passed**.
Earlier Windows: gfx1201 (June, 70577b5-era) 1520 passed / 1 stochastic fail,
gfx1101 1521 passed / 0 failed; those predate the sync round, so counts differ
by the new upstream cases only.

CUDA gate: not run on this host. cuda-not-validated: no CUDA toolkit on the
Windows host (last recorded at 70577b5; the eb4d017 rpu_cub.h `#else` branch
change still wants a Linux host with /opt/conda/envs/cuda-12.8).
Jargon: `python3 utils/jargon.py --port aihwkit` clean (after creating local
master and moat-sync-60ffe9e refs). Docs: README "Running on AMD GPUs" present.
Fork tree: tracked files unmodified (only untracked build_hip/).

Verdict: PASS at eb4d017. Transitioning windows-gfx1151 to completed.

## CUDA no-regression gate 2026-11-04 (validator, Linux host without NVIDIA GPU, sync tip eb4d017)

Scope: compile and link only; no NVIDIA GPU, so nothing runs. No AMD platform
record changed. Fork cloned fresh and checked out detached at
eb4d017a4ae7b32926aca97db1223fc443aae490 (moat-port is frozen; nothing pushed).

Toolchain: CUDA 12.8 from the NVIDIA apt packages (/usr/local/cuda-12.8, nvcc
V12.8.93, cuda-cccl-12-8 12.8.90 = CUB_VERSION 200700), GCC 13.3.0 host
compiler, cmake 3.31.6, Ninja, Python 3.11.17 in a job-private venv with
pip-installed `torch==2.11.0+cu128` (CUDA wheel, same as the 70577b5 gate),
pybind11 3.0.1, numpy 1.26.4. OpenBLAS: apt `libopenblas-dev` 0.3.26.

Gotcha: the project's cmake/Modules/FindTorch.cmake calls `find_package(Python)`
(not Python3), so `-DPython3_EXECUTABLE` alone let it pick the system
interpreter and its (ROCm) torch headers. Pass `-DPython_EXECUTABLE` too and
check that the "Found Torch:" line points at the CUDA wheel.
```
export PATH=$VENV/bin:/usr/local/cuda-12.8/bin:$PATH
TORCH_CMAKE=$(python -c "import torch;print(torch.utils.cmake_prefix_path)")
PB=$(python -c "import pybind11;print(pybind11.get_cmake_dir())")
cmake -S . -B build_cuda_head -GNinja -DUSE_CUDA=ON -DUSE_HIP=OFF -DRPU_CXX_STANDARD=17 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$PB" -DPython3_EXECUTABLE=$VENV/bin/python \
  -DPython_EXECUTABLE=$VENV/bin/python -DRPU_BLAS=OpenBLAS -DBUILD_TEST=OFF \
  -DRPU_USE_TORCH_BUFFERS=OFF
cmake --build build_cuda_head -j64
```
Result: configure clean; build **79/79, exit 0**, zero compiler errors or
warnings in the build log. All 37 CUDA objects compiled (RPU_GPU incl.
bit_line_maker.cu and the five sources that include rpu_cub.h), device link
OK, rpu_base.cpython-311-x86_64-linux-gnu.so linked (198 MB, same size class
as the 70577b5 gate). `cuobjdump --list-elf bit_line_maker.cu.o` shows sm_75,
sm_80 and sm_89 (RPU_CUDA_ARCHITECTURES "75;80;89").

What this covers in the rpu_cub.h resolution: the `#if defined(USE_HIP) /
#else / #endif` nesting with the CCCL shim placed in the CUDA `#else` branch
preprocesses and compiles on the CUDA path. CUDA 12.8 ships CUB 2.7.0, so the
shim body itself (`CUB_VERSION >= 300000`) is skipped by the preprocessor
here; only a CUDA 13 toolkit (CCCL 3.x) would compile it. That body is
upstream's code, copied unchanged into the `#else` branch.

Fork tree: tracked files unmodified (only untracked build_cuda_head/).

Verdict: CUDA gate PASS (compile and link) at eb4d017.

## Sync round, second merge 2026-11-04 (porter, linux-gfx90a) -- absorb upstream at 14d4783

Why: `upstream.py --fix-review` could no longer open the round's review PR --
the staged tip eb4d017 conflicted with the upstream base in CMakeLists.txt,
because upstream master advanced 39 commits past 60ffe9e to 14d4783 (aihwkit
1.2.0: Python >= 3.12, cibuildwheel, sm_120 build, #792 C++ standard
detection, #821 ChoppedTransfer fix, #827 torch >= 2.14 clamp-gradient fix).
Merged 14d4783 into the EXISTING staging branch moat-sync-60ffe9e (merge, no
rebase, no force-push; fast-forward push eb4d017..ea1185e). The branch name
and `fix.upstream_sha` still read 60ffe9e: sync-branch refuses a second round
while one is in flight and `upstream_sha` is informational only, so the round
keeps its name and now absorbs up to 14d4783. moat-port untouched (70577b5).
Fork master mirror NOT fast-forwarded this time (`--drift --apply` writes the
fork's default branch, outside what this headless job may push); the next
checkup should run it so `--fix-review` compares against 14d4783.

Merge commit ea1185e, parents eb4d017 + 14d4783. One conflict, CMakeLists.txt.
Upstream #792 introduced the same knob this port had added (RPU_CXX_STANDARD),
but with an empty cache default resolved from torch's ATen.h guard in
cmake/dependencies.cmake, and therefore moved CUDA_TARGET_PROPERTIES below the
dependency includes (adding CUDA_STANDARD). Resolution:
- took upstream's empty-default RPU_CXX_STANDARD + detection; dropped the
  port's fixed `"17"` cache default (git had left it outside the hunk, which
  would have duplicated the cache variable);
- took upstream's RPU_CUDA_ARCHITECTURES "75;80;89;120", kept the port's
  CMAKE_HIP_ARCHITECTURES comment;
- moved HIP_TARGET_PROPERTIES next to the relocated CUDA_TARGET_PROPERTIES so
  it sees the detected standard;
- WIN32 block: kept the port's split (/O2 under `if(MSVC)`, so clang-based
  Windows HIP builds do not get an MSVC-only flag), dropping upstream's
  re-added WIN32 /O2 line, which is the same flag the port already moved.
Fidelity check: the port's own diff vs upstream (`git diff 60ffe9e eb4d017` vs
`git diff 14d4783 ea1185e`) differs only by the C++-standard lines and the
SoftBoundsRPUDeviceMetaParameter ctor fix that upstream now carries itself;
nothing of the HIP port dropped. Auto-merged without conflict: cuda_util.h,
pwu_kernel_parameter_base.h, rpu_cub.h, rpu_linearstep_device.h.

C++ standard: configuring WITHOUT `-DRPU_CXX_STANDARD` now prints
`Using C++20 (required by .../torch/include/ATen/ATen.h)` and all 75 compile
lines in build.ninja carry `-std=gnu++20`, HIP translation units included, so
the HIP path needs no HIP_STANDARD addition and the old `-DRPU_CXX_STANDARD=20`
in the recipe is now optional with torch >= 2.14.

Environment (changed since the 2026-09-09 gfx90a run; same image as the
2026-11-04 gfx1100 run): ROCm from the pip rocm-sdk-devel package in
/opt/python-3.11-venv (no /opt/rocm, no conda), torch 2.16.0a0+git6c3af02
(HIP 7.16.26385), Python 3.11.17, numpy 1.26.4 (no numpy<2 scratch venv
needed), cmake 3.31.6, OpenBLAS 0.3.26 from apt. GPU: AMD Instinct MI250X /
MI250 (gfx90a, wave64), HIP_VISIBLE_DEVICES=0.
```
R=/opt/python-3.11-venv/lib/python3.11/site-packages/_rocm_sdk_devel
TORCH_CMAKE=$(python -c "import torch,os;print(os.path.dirname(torch.__file__))")/share/cmake
cmake -S . -B build_hip -GNinja -DUSE_HIP=ON -DUSE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang++ \
  -DROCM_PATH=$R -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$R" -DRPU_BLAS=OpenBLAS \
  -DBUILD_TEST=OFF -DRPU_USE_TORCH_BUFFERS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build_hip -j64      # 78/78, rc=0, warnings only
cp build_hip/src/aihwkit/simulator/rpu_base.cpython-311-x86_64-linux-gnu.so src/aihwkit/simulator/
```

Tests at ea1185e (`ulimit -c 0; PYTHONPATH=src python -m pytest -q -p no:cacheprovider -n 8 ...`),
the same suites as the 2026-09-09 revalidation:
- test_specific_tiles + test_simulator_tiles + test_bindings_tiles (FULL):
  **577 passed, 60 skipped, 0 failed** (568/57 at eb4d017; upstream added cases).
- test_torch_tiles + test_inference_tiles (FULL): **406 passed, 55 skipped,
  0 failed** (405/55/1 at eb4d017).
- test_layers_linear + test_layers_convolution: **566 passed, 216 skipped**
  (unchanged).
- test_analog_ctx: **179 passed, 29 skipped** (177/29 at eb4d017).

test_input_range_grad and the deferral aihwkit-input-range-grad-drift:
- At ea1185e on torch 2.16: `pytest -v tests/test_torch_tiles.py -k
  test_input_range_grad` -> 4 passed, including
  TorchInferenceTest_TorchInferenceCuda::test_input_range_grad.
- Same tree with ONLY upstream's dba3bc3 (#827) reverted in
  src/aihwkit/simulator/tiles/analog_mvm.py (Python only, no rebuild; restored
  afterwards, tree clean): TorchInferenceCuda::test_input_range_grad FAILS
  with the deferral's exact numbers -- x=-0.0005, y=-0.0187, max abs diff
  0.01819531 -- and the other three variants pass.
- #827's message: torch 2.14 zeroes the clamp gradient at exactly the bound;
  clipped inputs sit at exactly +-1, so the input-range gradient lost its
  clipping term, "test_input_range_grad failed on CUDA" too. It replaces the
  clamp with a where-based clip.
- Finding (for the person who rules on the deferral; not a ruling): the
  deferral is explained by #827. The failure was a torch >= 2.14 autograd
  change in upstream Python code, not ROCm toolchain drift or a HIP tile
  defect -- consistent with it reproducing identically on gfx90a/ROCm 7.14/
  torch 2.14 and gfx1100/ROCm 10.1/torch 2.16, at the old head 70577b5 too,
  and passing on windows-gfx1151 with torch 2.12 (< 2.14). With 14d4783
  merged it passes on this host. The deferral's summary ("toolchain drift")
  is therefore inaccurate; status left `open`, unruled.

Python >= 3.12 floor (upstream 49cc391, `requires-python = ">=3.12"`):
- The port's delta has no Python content (CMake, C++/HIP sources, README,
  developer_install.rst); the docs it adds name no Python version, so nothing
  in the HIP path conflicts with the new floor.
- This host's only torch is cp311 (Python 3.11.17, below the new floor), so
  this round's GPU runs used 3.11. A 3.12 runtime check here was attempted --
  a scratch /usr/bin/python3.12 venv with the torch nightly rocm7.2 cp312
  wheel -- and was refused by the fleet job guard (pip into an environment it
  treats as shared). A cp312 compile-only build is not meaningful either:
  dependencies.cmake runs the same interpreter to import pybind11 and
  dependencies_hip.cmake to import torch.utils.hipify (a failed probe would
  silently pick the v1 stream API).
- Existing 3.12 evidence: the windows-gfx1151 validation (2026-11-04, eb4d017)
  built and passed under Python 3.12.10. Not yet shown at ea1185e: a HIP
  build + GPU run under Python >= 3.12 on Linux. The validators of this round
  should use a Python >= 3.12 environment where one exists.

CUDA path: the merge changes only CMake lines the CUDA build also reads (the
standard detection is upstream's own, RPU_CUDA_ARCHITECTURES gains 120); not
compiled with nvcc here (no CUDA toolkit on this host). The round needs a CUDA
compile at ea1185e before it is brought to a person.

Jargon: `python3 utils/jargon.py --port aihwkit` -> clean. Fork tree: tracked
files unmodified (only untracked build_hip/).

Next: reviewer on the delta eb4d017..ea1185e; then every platform revalidates
at ea1185e (advance-head flipped them); CUDA compile gate; `--drift --apply`
for the fork mirror; then `upstream.py --fix-review`.

## Review 2026-11-05 (reviewer, linux-gfx942, sync delta eb4d017..ea1185e)

Scope: second merge of the sync round moat-sync-60ffe9e -- ea1185e, parents
eb4d017 + 14d4783 (upstream master), one conflict in CMakeLists.txt.

Merge fidelity: `diff <(git diff 60ffe9e eb4d017) <(git diff 14d4783 ea1185e)`
differs only in (a) the port's fixed `RPU_CXX_STANDARD "17"` cache default and
its `CXX_STANDARD 17 -> ${RPU_CXX_STANDARD}` substitutions, all now carried by
upstream #792 itself (`git grep CXX_STANDARD 14d4783` shows every target using
`${RPU_CXX_STANDARD}`), (b) the SoftBoundsRPUDeviceMetaParameter ctor fix,
which upstream 14d4783 now carries (rpu_linearstep_device.h:72), and (c)
HIP_TARGET_PROPERTIES moved below the dependency includes next to upstream's
relocated CUDA_TARGET_PROPERTIES. Nothing of the HIP port dropped; cuda_to_hip.h,
dependencies_hip.cmake, rpu_cub.h, cuda_util.h, pwu_kernel_parameter_base.h,
rpu_base_tiles_cuda.cpp, simulator/CMakeLists.txt and docs are identical deltas.
Upstream's side kept: empty-default RPU_CXX_STANDARD + ATen.h detection,
CUDA_STANDARD in CUDA_TARGET_PROPERTIES, RPU_CUDA_ARCHITECTURES "75;80;89;120".
WIN32 block: upstream re-added `/O2` under WIN32; the port's existing split
(standard under WIN32, `/O2` under MSVC) is unchanged from eb4d017.

CUDA path: in `git diff 14d4783 ea1185e -- CMakeLists.txt` every CUDA-side line
is upstream's own, wrapped unchanged in the `else()` of `if(USE_HIP)`; the only
CUDA-visible port edits are the pre-existing MSVC split and
`USE_CUDA AND CUDAToolkit_VERSION_MAJOR LESS 11`, both already in eb4d017.
Not compiled with nvcc here (no CUDA toolkit); the round still owes the CUDA
compile at ea1185e before it goes to a person.

Absorbed upstream device code (60ffe9e..14d4783, src/rpucuda/cuda): new
setDeviceParameterFrom overrides (host-side assign/assignTranspose), chopper
pointer rebinding after load, three self-move fixes (`std::move(other.x)`),
plus copyright-line churn. No new kernels, launches, warp intrinsics, lane
masks, literal 32s, or cub/curand/cublas calls -- no fault-class exposure.

Detection under HIP: HIP_TARGET_PROPERTIES sets only CXX_STANDARD; CMake
applies it to LANGUAGE HIP sources (no HIP_STANDARD needed). Confirmed: with
torch 2.12 the configure prints `Using C++17 (required by .../ATen/ATen.h)` and
all 75 compile lines carry `-std=gnu++17` (bit_line_maker.cu included);
the porter showed `-std=gnu++20` with torch 2.16. Both branches of the
detection work on the HIP path.

Reviewer GPU run (Python >= 3.12 on Linux, the gap the porter left): MI300X
(gfx942, wave64), HIP_VISIBLE_DEVICES=2. Job-private venv
(`/usr/bin/python3.12 -m venv --without-pip`, packages installed with the job
venv's `pip --python`), Python 3.12.3, TheRock nightly pair from
https://rocm.nightlies.amd.com/v2/gfx94X-dcgpu/: torch
2.12.0a0+rocm7.13.0a20260325 with rocm[libraries,devel]==7.13.0a20260325
(HIP 7.13), numpy 1.26.4, pybind11 3.1.0, cmake 4.4.4, OpenBLAS 0.3.26 (apt).
Gotcha: unset PYTHONPATH when pip-installing into such a venv if the job
exports one -- pip saw typing_extensions in the 3.11 PYTHONPATH dir as
"already satisfied" and the suites failed at import.
```
R=$VENV312/lib/python3.12/site-packages/_rocm_sdk_devel
cmake -S . -B build_hip312 -GNinja -DUSE_HIP=ON -DUSE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx942 -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang++ \
  -DROCM_PATH=$R -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$PYBIND11_CMAKE;$R" \
  -DPython3_EXECUTABLE=$VENV312/bin/python -DPython_EXECUTABLE=$VENV312/bin/python \
  -DRPU_BLAS=OpenBLAS -DBUILD_TEST=OFF -DRPU_USE_TORCH_BUFFERS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build_hip312 -j56      # 78/78; 29 gfx942 code objects in rpu_base
cp build_hip312/src/aihwkit/simulator/rpu_base.cpython-312-x86_64-linux-gnu.so src/aihwkit/simulator/
ulimit -c 0; PYTHONPATH=src python -m pytest -q -p no:cacheprovider -n 8 <suites>
```
- test_specific_tiles + test_simulator_tiles + test_bindings_tiles: **577 passed, 60 skipped**
- test_torch_tiles + test_inference_tiles: **406 passed, 55 skipped, 0 failed**
- test_layers_linear + test_layers_convolution: **566 passed, 216 skipped**
- test_analog_ctx: **179 passed, 29 skipped, 127 subtests passed**
Counts match the porter's gfx90a/Python 3.11 run at ea1185e exactly. This is a
reviewer's evidence run, not the linux-gfx942 platform record; the validator
can reuse the recipe. jargon.py --port: clean. Fork tree: only untracked
build_hip312/.

Findings: none blocking. Open items carried from the porter's entry, not
review defects: CUDA nvcc compile at ea1185e; `upstream.py --drift --apply`
for the fork's master mirror before `--fix-review`.

Verdict: review-passed.

## CUDA compile check 2026-11-04 (sync tip ea1185e)

Scope: compile and link only, Linux host without an NVIDIA GPU; nothing runs.
No role taken, no state changed. Repeats the 2026-11-04 eb4d017 gate (same
recipe, same toolchain) at the sync round tip ea1185e (moat-sync-60ffe9e),
with upstream 14d4783 (the commit ea1185e merges) built the same way as a
control. Fork cloned fresh; ea1185e checked out detached, 14d4783 in a
detached worktree (upstream IBM/aihwkit fetched as a second remote). Nothing
pushed.

Toolchain: nvcc V12.8.93 (/usr/local/cuda-12.8, CUB 2.7.0), GCC 13.3.0,
cmake 3.31.6, Ninja, Python 3.11.17 in a job-private venv with
`torch==2.11.0+cu128`, pybind11 3.0.1, numpy 1.26.4; apt `libopenblas-dev`
0.3.26. Command: the cmake configure + `cmake --build -j64` block of the
eb4d017 gate, unchanged (incl. `-DPython_EXECUTABLE`; "Found Torch:" points at
the venv's CUDA wheel in both builds).

| | ea1185e (port) | 14d4783 (upstream control) |
|---|---|---|
| configure | clean | one CMake warning: `USE_HIP` unused (expected, upstream has no such option) |
| build | 79/79, exit 0, 429 s | 79/79, exit 0, 422 s |
| compiler warnings / errors | 0 / 0 | 0 / 0 |
| CUDA objects (.cu.o) | 37 | 37 |
| RPU_CUDA_ARCHITECTURES | 75;80;89;120 | 75;80;89;120 |
| bit_line_maker.cu.o ELF | sm_75 sm_80 sm_89 sm_120 | same |
| rpu_base .so | 267217912 bytes | 267217912 bytes |
| exported dynamic symbols | 15483 | 15483 |

The two .so files differ byte-wise only where expected: the exported symbol
lists differ solely in nvcc's per-path anonymous-namespace and fatbin/link
hashes (`_GLOBAL__N__<hash>_..._cu_<hash>`, `__fatbinwrap_*`,
`__cudaRegisterLinkedBinary_*`); after normalizing those hashes the two
symbol lists are identical (diff empty). The .so grew from 198 MB at eb4d017
to 267 MB at both commits because upstream's RPU_CUDA_ARCHITECTURES gained
sm_120, not because of the port.

Difference between port and control: none on the CUDA path beyond the
expected unused-`USE_HIP` configure warning on the control. The port's
CUDA-path-visible edits at ea1185e (CMakeLists.txt, cuda_util.h,
pwu_kernel_parameter_base.h, rpu_cub.h `#if defined(USE_HIP)` nesting,
rpu_base_tiles_cuda.cpp) compile warning-free with nvcc and produce the same
exported interface as upstream.

Fork tree: tracked files unmodified at both commits (only untracked build
dirs, deleted afterwards along with the clone and the venv's torch).

Verdict: CUDA gate PASS (compile and link) at ea1185e. This closes the "CUDA
nvcc compile at ea1185e" open item from the porter and reviewer entries.
## Revalidation 2026-11-05 (validator, linux-gfx90a, sync tip ea1185e)

State: revalidate (validated_sha eb4d017 -> head ea1185e, sync round
moat-sync-60ffe9e, second merge absorbing upstream 14d4783). GPU: AMD Instinct
MI250X / MI250 (gfx90a:sramecc+:xnack-, wave64), HIP_VISIBLE_DEVICES=2. Fork
cloned fresh, detached at ea1185efa2caa08024bc12c4da242e14becb9f3c.

Primary run, Python 3.12 (upstream's new floor). Job-private venv
(`/usr/bin/python3.12 -m venv --without-pip`, packages installed with the job
venv's `pip --python`, PYTHONPATH unset). The TheRock `v2/gfx90a` nightly index
carries rocm-sdk wheels but no torch; the matched pair comes from
https://rocm.nightlies.amd.com/v2-staging/gfx90a/: torch
2.13.0a0+rocm7.14.0a20260612, torchvision 0.28.0a0+rocm7.14.0a20260612,
rocm[libraries,devel]==7.14.0a20260612 (HIP 7.14.60850). Python 3.12.3,
numpy 2.5.4, pybind11 3.1.0, cmake 4.4.4, OpenBLAS 0.3.26 (apt). Test deps
from PyPI: scipy scikit-learn tqdm protobuf requests pytest pytest-xdist
parameterized ninja.
```
$FLEET_VENV/bin/pip --python $V/bin/python install --index-url https://rocm.nightlies.amd.com/v2-staging/gfx90a/ \
  --extra-index-url https://pypi.org/simple "torch==2.13.0a0+rocm7.14.0a20260612" \
  "torchvision==0.28.0a0+rocm7.14.0a20260612" "rocm[libraries,devel]==7.14.0a20260612"
R=$V/lib/python3.12/site-packages/_rocm_sdk_devel
cmake -S . -B build_hip312 -GNinja -DUSE_HIP=ON -DUSE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang++ \
  -DROCM_PATH=$R -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$PYBIND11_CMAKE;$R" \
  -DPython3_EXECUTABLE=$V/bin/python -DPython_EXECUTABLE=$V/bin/python \
  -DRPU_BLAS=OpenBLAS -DBUILD_TEST=OFF -DRPU_USE_TORCH_BUFFERS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build_hip312 -j64      # 78/78, rc=0, 0 errors
cp build_hip312/src/aihwkit/simulator/rpu_base.cpython-312-x86_64-linux-gnu.so src/aihwkit/simulator/
ulimit -c 0; PYTHONPATH=src python -m pytest -q -p no:cacheprovider -n 8 <suites>
```
Configure printed `Using C++17 (required by .../ATen/ATen.h)` (torch 2.13).
rpu_base carries 43 `amdgcn-amd-amdhsa--gfx90a` code-object markers;
`rpu_base.cuda.is_compiled()` -> True.
- test_specific_tiles + test_simulator_tiles + test_bindings_tiles: **577 passed, 60 skipped, 0 failed**
- test_torch_tiles + test_inference_tiles: **406 passed, 55 skipped, 0 failed**
- test_layers_linear + test_layers_convolution: **566 passed, 216 skipped, 0 failed**
- test_analog_ctx: **179 passed, 29 skipped, 127 subtests passed**
Skips checked (`-rs`): the non-Cuda parametrizations of Cuda-only tests
("CUDA tile needed", "not compiled with CUDA support" on use_cuda=False
classes) and feature skips; none caused by the HIP build.

Second run, torch >= 2.14 path (the one that exposed the input-range-grad
drift): the host's /opt/python-3.11-venv (read-only use), Python 3.11.17,
torch 2.16.0a0+git6c3af02, HIP 7.16.26385, its pip rocm-sdk-devel; same cmake
line into build_hip311 (configure: `Using C++20`), 78/78 rc=0.
- 577/60, 406/55/0, 566/216, 179/29 -- identical counts, 0 failed.

TorchInferenceTest_TorchInferenceCuda::test_input_range_grad: PASSED on both
stacks (`pytest -v tests/test_torch_tiles.py -k test_input_range_grad` -> 4
passed each, including the IRDropTCuda variant). With 14d4783's #827 merged it
passes on torch 2.16 as well as torch 2.13, consistent with the porter's
finding that the deferral aihwkit-input-range-grad-drift was the torch >= 2.14
clamp-gradient change (deferral left unruled; a person rules it).

Counts match the porter's gfx90a/py3.11 run and the reviewer's gfx942/py3.12
run at ea1185e exactly.

CUDA gate: not run here -- no CUDA toolkit on this host (no conda, no
/usr/local/cuda). `cuda-not-validated: no toolkit on this host`; the round
still owes the nvcc compile at ea1185e before it goes to a person.

Jargon: `python3 utils/jargon.py --port aihwkit` -> clean (needed local
`master` and `moat-sync-60ffe9e` branches in the fresh clone; fork master now
mirrors 14d4783). Fork tree: tracked files unmodified (only untracked
build_hip311/, build_hip312/).

Verdict: PASS at ea1185e. Transitioning linux-gfx90a to completed.

## Revalidation 2026-11-05 (validator, linux-gfx1100, sync tip ea1185e)

State: revalidate (validated_sha eb4d017 -> head ea1185e, sync round
moat-sync-60ffe9e, second merge absorbing upstream 14d4783). GPU: AMD Radeon
Pro W7800 48GB (gfx1100, wave32 native), HIP_VISIBLE_DEVICES=0. Fork cloned
fresh, detached at ea1185efa2caa08024bc12c4da242e14becb9f3c. Full run, no
carry-forward attempt (the delta absorbs upstream device code).

Primary run, Python 3.12 (upstream's new floor), the gfx90a ea1185e recipe
with the gfx110X index. Job-private venv (`/usr/bin/python3.12 -m venv
--without-pip`, packages installed with the job venv's `pip --python`,
PYTHONPATH unset). The `v2/gfx110X-all` index stops at torch 2.12 / ROCm 7.13;
the newer matched pair is on v2-staging: torch 2.13.0a0+rocm7.14.0a20260612,
torchvision 0.28.0a0+rocm7.14.0a20260612,
rocm[libraries,devel]==7.14.0a20260612 (HIP 7.14.60850). Python 3.12.3, numpy
2.5.4, pybind11 and cmake from PyPI, OpenBLAS from apt libopenblas-dev.
```
$FLEET_VENV/bin/pip --python $V/bin/python install --index-url https://rocm.nightlies.amd.com/v2-staging/gfx110X-all/ \
  --extra-index-url https://pypi.org/simple "torch==2.13.0a0+rocm7.14.0a20260612" \
  "torchvision==0.28.0a0+rocm7.14.0a20260612" "rocm[libraries,devel]==7.14.0a20260612"
$FLEET_VENV/bin/pip --python $V/bin/python install pybind11 cmake numpy scipy scikit-learn tqdm \
  protobuf requests pytest pytest-xdist parameterized ninja
R=$V/lib/python3.12/site-packages/_rocm_sdk_devel
cmake -S . -B build_hip312 -GNinja -DUSE_HIP=ON -DUSE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang++ \
  -DROCM_PATH=$R -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$PYBIND11_CMAKE;$R" \
  -DPython3_EXECUTABLE=$V/bin/python -DPython_EXECUTABLE=$V/bin/python \
  -DRPU_BLAS=OpenBLAS -DBUILD_TEST=OFF -DRPU_USE_TORCH_BUFFERS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build_hip312 -j16      # 78/78, rc=0, 0 errors
cp build_hip312/src/aihwkit/simulator/rpu_base.cpython-312-x86_64-linux-gnu.so src/aihwkit/simulator/
ulimit -c 0; PYTHONPATH=src python -m pytest -q -p no:cacheprovider -n 8 <suites>
```
Configure printed `Using C++17 (required by .../ATen/ATen.h)` (torch 2.13).
rpu_base carries `amdgcn-amd-amdhsa--gfx1100` code objects;
`rpu_base.cuda.is_compiled()` -> True.
- test_specific_tiles + test_simulator_tiles + test_bindings_tiles: **577 passed, 60 skipped, 0 failed**
- test_torch_tiles + test_inference_tiles: **406 passed, 55 skipped, 0 failed**
- test_layers_linear + test_layers_convolution: **566 passed, 216 skipped, 0 failed**
- test_analog_ctx: **179 passed, 29 skipped, 127 subtests passed**
Skips (`-rs` over the first two groups, 115 total): CUDA tile needed 36,
test_weight_programming_optimization 28, torch-tile modifier noise 25, No
forward 8, Not an AnalogTile 6, CUDA chopper buffers 3, not compiled with CUDA
support 2 (use_cuda=False classes), device lifetime/diffusion 4, Inp res < 0 2,
tuneUpdate CUDA-only 1. None caused by the HIP build.

Second run, torch >= 2.14 path: the host's /opt/python-3.11-venv (read-only
use), Python 3.11.17, torch 2.16.0a0+git6c3af02, HIP 7.16.26385, its pip
rocm-sdk-devel; same cmake line into build_hip311 without the pybind11 path
(configure: `Using C++20`), 78/78 rc=0.
- 577/60, 406/55/0, 566/216, 179/29 -- identical counts, 0 failed.

TorchInferenceTest_TorchInferenceCuda::test_input_range_grad: PASSED on both
stacks (`pytest -v tests/test_torch_tiles.py -k test_input_range_grad` -> 4
passed each, IRDropTCuda included). At eb4d017 on this host and the torch 2.16
stack it failed (x=-0.0005 vs y=-0.0187); with 14d4783's #827 merged it
passes, matching the gfx90a finding. Deferral aihwkit-input-range-grad-drift
left unruled; a person rules it.

Counts match the porter's gfx90a/py3.11, the reviewer's gfx942/py3.12 and the
gfx90a validator's py3.12 + py3.11 runs at ea1185e exactly.

CUDA gate: already recorded PASS at ea1185e (CUDA compile check 2026-11-04);
not repeated.

Jargon: `python3 utils/jargon.py --port aihwkit` -> clean (local `master`,
`moat-sync-60ffe9e`, `moat-port` refs fetched in the fresh clone). Fork tree:
tracked files unmodified (only untracked build_hip311/, build_hip312/).

Verdict: PASS at ea1185e. Transitioning linux-gfx1100 to completed.

## Revalidation 2026-11-04 (validator, windows-gfx1151, sync tip ea1185e)

State: revalidate (validated_sha eb4d017 -> head ea1185e, sync round moat-sync-60ffe9e, second merge absorbing upstream 14d4783). GPU: AMD Radeon 8060S (gfx1151, wave32, APU), HIP_VISIBLE_DEVICES=0, ROCBLAS_USE_HIPBLASLT=0. Toolchain unchanged from the eb4d017 Windows run: TheRock ROCm 7.14.0a20260519, torch 2.12.0+rocm7.14.0a20260519, Python 3.12.10, pybind11 3.1.0, cmake 4.4.4 (the venv cmake; the system cmake 3.31 fails the clang-cl ABI probe), all-clang-cl. Fork src checkout detached at ea1185efa2caa08024bc12c4da242e14becb9f3c; no push to the fork.

Build: the eb4d017 recipe with ONE change, `-DRPU_CXX_STANDARD=20` dropped so upstream #792's torch-based standard detection is exercised. Configure printed `Using C++17 (required by .../torch/include/ATen/ATen.h)`; build proceeded with -DCMAKE_HIP_STANDARD=20 as before. 78/78 compile; the rpu_base link failed with the known unresolved `__kmpc_*` (and c10_hip/torch_hip) until the same build.ninja edit as at eb4d017 was applied (c10_hip.lib torch_hip.lib libomp140.lib, /WHOLEARCHIVE:RPU_GPU.lib, full stubgen path), then linked. No DLL staging was needed this time (import succeeded: cuda.is_compiled() True).

Tests (`ulimit -c 0; PYTHONPATH=src python -m pytest -q -p no:cacheprovider -rs <file(s)>`, one group at a time):
- test_specific_tiles: 45 passed, 3 skipped
- test_simulator_tiles + test_bindings_tiles: 532 passed, 57 skipped, 0 failed (with specific: 577 passed / 60 skipped, identical to gfx90a and gfx1100)
- test_torch_tiles + test_inference_tiles: 406 passed, 55 skipped, 0 failed
- TorchInferenceCuda::test_input_range_grad (-k, also in the above): 4 passed
- test_layers_linear + test_layers_convolution: 566 passed, 216 skipped, 0 failed
- test_analog_ctx: 179 passed, 29 skipped, 127 subtests passed

Counts match the Linux gfx90a and gfx1100 runs at ea1185e exactly. CUDA gate: recorded PASS at ea1185e on a Linux host (CUDA compile check 2026-11-04); not repeated. Jargon: `python3 utils/jargon.py --port aihwkit` clean. Docs: README "Running on AMD GPUs" present. Fork tree: tracked files unmodified (untracked build_hip/, build_hip2/ only).

Verdict: PASS at ea1185e. Transitioning windows-gfx1151 to completed.

- 2026-11-05 (jeff): deferral aihwkit-input-range-grad-drift closed as fixed upstream by #827. Correction to its summary: the failure was not ROCm toolchain drift; torch 2.14 zeroes the clamp gradient at the boundary, which broke upstream's Python code on any backend. Reverting only dba3bc3 reproduces it; with it, test_input_range_grad passes on gfx90a, gfx1100 and gfx1151 at ea1185e.

## Sync round, third merge 2026-11-09 (porter, linux-gfx90a, moat-sync-60ffe9e -> f708ce6)

Why: jeff approved review PR AMD-Ecosystem/aihwkit#1 at ea1185e, but `upstream.py --merge-fix` held it because upstream master advanced past 14d4783 by one commit, 350ff34 "docs(developer_install): align setup guide with current build system (#836)" (docs/source/advanced_install.rst + developer_install.rst only).

Merge (no rebase, no force): `git merge --no-ff upstream/master` on moat-sync-60ffe9e at ea1185e. advanced_install.rst merged clean (the port never touched it). One conflict in developer_install.rst, two hunks:
- GPU arch paragraph: took upstream's new "and then pass -DRPU_CUDA_ARCHITECTURES=$CUDA_ARCH ... CUDA 13 / Blackwell" text, then kept the port's AMD gfx-target paragraph (rocminfo one-liner) after it.
- Compilation flags table: took upstream's wider table (USE_CUDA default `$USE_CUDA env (OFF if unset)`, new options, corrected defaults) and added a `USE_HIP` row in the same form, because CMakeLists.txt line 12 reads `option(USE_HIP ... $ENV{USE_HIP})`. Added the matching `USE_HIP` row to upstream's new "Environment variables" table.
The port's "GPU with MKL (AMD, ROCm/HIP)" build line and the "For AMD GPUs, build with ROCm/HIP support instead" block auto-merged and are unchanged. `git diff upstream/master -- docs/` shows only the port's ROCm/HIP text.

Checks: plain docutils parse of developer_install.rst -> no table/structure errors (only Sphinx `:ref:` roles unknown to bare docutils). `python3 utils/jargon.py --port aihwkit` -> clean. `audit-commits aihwkit` flags only upstream's own 350ff34 (no [ROCm] prefix, 75-char title, no disclosure; it is upstream's commit and arrives by merge) and the already-published 70577b5 (no Test Plan); nothing on f708ce6.

Pushed f708ce6 (fast-forward ea1185e..f708ce6). `python3 utils/moatlib.py classify aihwkit ea1185e f708ce6` -> `class=doc-only arch_independent=True inert=True`. `advance-head aihwkit f708ce6` carried linux-gfx90a, linux-gfx1100 and windows-gfx1151 forward by source-class (doc-only) with no GPU rerun; no rebuild done because no source or build file changed. windows-gfx1201/gfx1101 stay at 70577b5 as before this round. jeff needs to re-approve the round on #1 at f708ce6; his ea1185e approval does not cover the new commit.

## Review 2026-11-09 (reviewer, linux-gfx942, sync round moat-sync-60ffe9e, ea1185e..f708ce6)

Scope: `git diff ea1185e f708ce6` (merge of upstream 350ff34, #836). Fresh fork clone; branch moat-sync-60ffe9e at f708ce6, parents ea1185e + 350ff34. `--stat`: docs/source/advanced_install.rst and docs/source/developer_install.rst only; no source, build or test file changed. `moatlib.py classify aihwkit ea1185e f708ce6` -> doc-only, arch_independent, inert.

Resolution check: `git diff upstream/master f708ce6 -- docs` (upstream/master = 350ff34) shows only the port's text: the AMD MKL build line, the gfx-target/rocminfo paragraph (now after upstream's new CUDA 13 / Blackwell note), the "For AMD GPUs, build with ROCm/HIP support instead" block, and the new USE_HIP rows in the flags and environment-variable tables. Compared against `git diff 350ff34^ ea1185e -- docs`, every port hunk survives word for word; advanced_install.rst is identical to upstream. The new rows are correct: CMakeLists.txt:11-12 reads both USE_CUDA and USE_HIP defaults from `$ENV{...}` (OFF when unset). docutils 0.x parse of both files (`publish_doctree`, report_level 2): no table or structure errors, only the Sphinx `:ref:` roles that bare docutils does not know. No non-ASCII added.

Commit f708ce6: `[ROCm]` title (57 chars), rationale, AI disclosure, fenced Test Plan, no Co-Authored-By trailer. `python3 utils/jargon.py --port aihwkit` -> clean. Fork tree unmodified.

No findings. Verdict: review-passed. The doc-only carry-forward of the gfx90a/gfx1100/gfx1151 validations stands.

## Sync round 2026-12-21 (porter, absorb upstream f420245e)

Round: `moat-sync-f420245`, staged by jeff today (base = published tip f708ce6, `fix.upstream_sha` f420245e). Fork master already mirrored f420245 (no `--drift --apply` needed). Work lock taken with `set-state aihwkit linux-gfx90a porting`, released by `set-state aihwkit linux-gfx90a delta-ported`. moat-port untouched (still f708ce6).

Upstream 350ff34..f420245 (7 commits): f420245 install docs for Python 3.12-3.14 (README.md Installation section, docs/source/install.rst, #853); a91d8e9 setup.py classifiers (Production/Stable) and `python_requires=">=3.12"`; ab8c319 `scikit-build >= 0.18.1, < 1` in pyproject.toml (build-system and dependencies); d829ef7 g_max reference fix in the PCM and ReRAM inference noise models (#846: noise/base.py, pcm.py, reram.py, utils/legacy.py, +234 lines in tests/test_inference.py); 8ddf94e/86681d9/8954979 filelock, tornado, soupsieve bumps (uv.lock only).

Merge (no rebase, no force):
```
git clone https://github.com/AMD-Ecosystem/aihwkit projects/aihwkit/src
git -C projects/aihwkit/src remote add upstream https://github.com/IBM/aihwkit && git -C projects/aihwkit/src fetch upstream master
python3 utils/moatlib.py protect-fork aihwkit
git branch master origin/master
git checkout -b moat-sync-f420245 f708ce6999ff53713a28821ff1750af57be84721
git merge --no-ff --no-commit upstream/master    # "Automatic merge went well"
git commit -F <message>                          # 990ed6d, parents f708ce6 + f420245
git push origin moat-sync-f420245                # new branch, plain push, pre-push hook passed
```
No conflicts. README.md auto-merged: upstream rewrote "Installation" (Python version requirements, PyPI venv steps, conda env steps); the port's only README hunk (simulator description "CUDA- and ROCm/HIP-capable", line 48) is untouched by upstream, and the "Running on AMD GPUs (ROCm/HIP)" section (upstream's own since #789) is byte-identical to 350ff34 (`diff` of the section extracted from both). `git diff upstream/master 990ed6d --stat` is the same 10 files as the port's delta at f708ce6 (CMakeLists.txt, README.md 1 line, cmake/dependencies_hip.cmake, developer_install.rst, simulator CMakeLists.txt, rpu_base_tiles_cuda.cpp, cuda_to_hip.h, cuda_util.h, pwu_kernel_parameter_base.h, rpu_cub.h), so nothing of the port dropped and no upstream change was lost. No CMake, C++, HIP or CUDA source changed in the merge.

Merge commit 990ed6dcebba1e6f9ac3bac00be250188af7609e, title "Merge upstream master f420245e into the ROCm port" (body: upstream changes, no-conflict note, "Authored with Claude.", fenced Test Plan; no Co-Authored-By). `python3 utils/jargon.py --port aihwkit` -> clean. `moatlib.py audit-commits aihwkit` -> OK. `moatlib.py classify aihwkit f708ce6 990ed6d` -> `class=mixed arch_independent=False inert=False` (Python and test files changed: setup.py, noise models, tests), so no carry-forward: `advance-head aihwkit 990ed6d` flipped every completed platform to revalidate and the stage is now delta-ported for the reviewer.

Pins vs the documented ROCm build: the README/developer_install command is `python setup.py build_ext --inplace ...`, which goes through scikit-build (skbuild). PyPI now has scikit-build 1.0.0/1.0.1; upstream's `< 1` pin keeps the build on 0.19.1, the version used here, and the build passed with it. `python_requires >= 3.12` is metadata only for `setup.py build_ext`; this round built and tested under Python 3.12.3, which satisfies it. Neither pin needs a port change. (Not tried: scikit-build 1.x, which upstream itself excludes.)

Environment: GPU AMD Instinct MI250X / MI250 (gfx90a, wave64), HIP_VISIBLE_DEVICES=0 (dispatcher pin). Job-private venv `/usr/bin/python3.12 -m venv --without-pip <job>/venv312`, packages installed with the job venv's pip, PYTHONPATH unset (the job's PYTHONPATH=<job>/pylib hides missing packages from `pip --python`, so the first test attempt died at collection with `No module named 'typing_extensions'` and ran nothing; reinstalled with `env -u PYTHONPATH`). TheRock ROCm 10.2 from https://nightly.repo.amd.com/rocm/whl-next/ (newest 10.2 build there is 10.2.0a20261022; the release index repo.amd.com/rocm/whl/gfx90a stops at 7.13.0): torch 2.16.0a0+rocm10.2.0a20261022 (HIP 7.17.26422), amd-torch-device-gfx90a and rocm[libraries,devel] at the same version, AMD clang 24.0.0git. No torchvision: whl-next has no ROCm 10.2 torchvision built against torch 2.16 (0.28 pins torch 2.13, 0.29 conflicts), and none of the suites below import it. PyPI: scikit-build 0.19.1, setuptools 84.2.1, pybind11 3.1.0, cmake 4.5.1, ninja 1.13.2, numpy 2.5.5, scipy, scikit-learn 1.10.0, mypy, pytest 9.2.0, pytest-xdist 3.9.0, parameterized. OpenBLAS 0.3.26 (apt).
```
V=<job>/venv312; R=$V/lib/python3.12/site-packages/_rocm_sdk_devel
unset PYTHONPATH; export PATH=$V/bin:$PATH ROCM_PATH=$R
env -u PYTHONPATH $FLEET_VENV/bin/pip --python $V/bin/python install --index-url https://nightly.repo.amd.com/rocm/whl-next/ \
  --extra-index-url https://pypi.org/simple "torch==2.16.0a0+rocm10.2.0a20261022" \
  "amd-torch-device-gfx90a==2.16.0a0+rocm10.2.0a20261022" "rocm[libraries,devel]==10.2.0a20261022" \
  "setuptools>=77.0.0" wheel "scikit-build>=0.18.1,<1" "pybind11>=3.0.1" ninja "cmake>=4.2.1" \
  numpy scipy scikit-learn tqdm protobuf "requests>=2.32,<3" mypy pytest pytest-xdist parameterized
TORCH_CMAKE=$(python -c "import torch,os;print(os.path.dirname(torch.__file__))")/share/cmake
python setup.py build_ext -j32 --inplace -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang++ -DROCM_PATH=$R -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$R" \
  -DRPU_BLAS=OpenBLAS -DRPU_USE_TORCH_BUFFERS=OFF -DCMAKE_BUILD_TYPE=Release
ulimit -c 0; PYTHONPATH=src python -m pytest -q -p no:cacheprovider -n 8 -rf <suites>
```
Build (clean `_skbuild`): rc=0, 79/79 ninja steps, 0 errors (2410 warnings, the usual nodiscard hipError_t ones), 196 s; configure printed `Using C++20 (required by .../torch/include/ATen/ATen.h)`. rpu_base.cpython-312-x86_64-linux-gnu.so, `rpu_base.cuda.is_compiled()` -> True.

GPU test set, run once at 990ed6d:
- test_specific_tiles + test_simulator_tiles + test_bindings_tiles: **577 passed, 60 skipped, 0 failed** (14 s)
- test_torch_tiles + test_inference_tiles: **406 passed, 55 skipped, 0 failed** (60 s)
- test_layers_linear + test_layers_convolution: **566 passed, 216 skipped, 0 failed** (121 s)
- test_analog_ctx: **179 passed, 29 skipped, 127 subtests passed** (16 s)
- test_inference (upstream's #846 tests, new to this set): **31 passed** (5 s)
Counts for the first four match the 2026-11-05 gfx90a revalidation at ea1185e exactly. This is porter evidence, not the validator record; linux-gfx90a still owes its validation at 990ed6d.

Fork tree: `git status --porcelain` empty (only ignored build output: _skbuild/, the .so, caches).

CUDA path: no CUDA-relevant file changed (no CMake or C++/CUDA source in the merge); not compiled with nvcc here (no toolkit on this host). Per standing practice the round still needs the nvcc compile at 990ed6d (mi355 host) before it goes to jeff.

Next: reviewer on f708ce6..990ed6d (delta-ported); then revalidation on gfx90a, gfx1100 and gfx1151 at 990ed6d; CUDA compile; then `upstream.py --fix-review` for jeff's approval. No decision is needed from a person for this step.

## CUDA compile check 2026-12-21 (nvcc 12.8): aihwkit moat-sync-f420245 990ed6d

Scope: compile and link only, Linux host without an NVIDIA GPU; nothing runs on a GPU. No role taken, no state changed, nothing pushed to the fork. Port tip 990ed6dcebba1e6f9ac3bac00be250188af7609e (moat-sync-f420245, detached in a fresh fork clone) built beside upstream f420245ee2999e98916cad6ee98bbab87c6e6d63 (IBM/aihwkit master, detached worktree) as the control.

Toolchain: nvcc V12.8.93 (/usr/local/cuda-12.8), GCC 13.3.0, Python 3.12.3 in a job-private venv (`/usr/bin/python3.12 -m venv --without-pip`, packages installed with `env -u PYTHONPATH <job venv>/bin/pip --python`), `torch==2.11.0+cu128` (newest cu128 wheel on download.pytorch.org; pin it explicitly, since a plain `torch` request with the PyPI extra index resolves to 2.16.0+cu132), scikit-build 0.19.1, setuptools >= 77, pybind11 3.1.0, cmake 4.5.1 and ninja from PyPI, numpy; apt `libopenblas-dev` 0.3.26. This time the documented `setup.py build_ext` path (scikit-build) was used instead of a bare cmake configure, with sm_80 and sm_90 only:
```
export PATH=$V/bin:/usr/local/cuda-12.8/bin:$PATH CUDACXX=/usr/local/cuda-12.8/bin/nvcc; unset PYTHONPATH
TORCH_CMAKE=$(python -c "import torch;print(torch.utils.cmake_prefix_path)")
PB=$(python -c "import pybind11;print(pybind11.get_cmake_dir())")
python setup.py build_ext -j16 --inplace -DUSE_CUDA=ON -DRPU_CUDA_ARCHITECTURES="80;90" \
  -DRPU_BLAS=OpenBLAS -DCMAKE_EXPORT_COMPILE_COMMANDS=TRUE \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$PB" -DPython_EXECUTABLE=$V/bin/python -DPython3_EXECUTABLE=$V/bin/python
```
"Found Torch:" points at the venv's cu128 wheel in both builds; configure printed `Using C++17 (required by .../ATen/ATen.h)`.

| | 990ed6d (port) | f420245e (upstream control) |
|---|---|---|
| configure | clean, no CMake warnings | clean, no CMake warnings |
| build | 79/80 ninja steps + install, rc=0, 231 s | same, rc=0, 231 s |
| compiler warnings / errors | 0 / 0 | 0 / 0 |
| CUDA objects (.cu.o) | 37 | 37 |
| gencode | compute_80/sm_80 + compute_90/sm_90 on all 37 | same |
| bit_line_maker.cu.o ELF | sm_80, sm_90 cubins | same |
| rpu_base .so | 133793464 bytes | 133793464 bytes |
| exported dynamic symbols | 6541 | 6541 |
| `rpu_base.cuda.is_compiled()` (import only) | True | True |

Compile commands: `compile_commands.json` (75 entries each) with the source root replaced by a placeholder is byte-identical between port and control, so the port changes no flag, define, include or source on the CUDA path. The two .so files differ byte-wise, but after normalizing nvcc's per-path hashes (`_GLOBAL__N__<hash>`, `_cu_<hash>`, `__fatbinwrap_*`, `__cudaRegisterLinkedBinary_*`) the exported symbol lists are identical (diff empty), as at ea1185e.

No CUDA-path difference beyond f708ce69: `git diff 350ff34 f708ce69` (the port's delta over its upstream at the previous published tip) and `git diff f420245e 990ed6d` are identical apart from `index` lines (diff of the two diffs empty), and upstream 350ff34..f420245e changed no CMake or C/C++/CUDA source (only pyproject.toml and setup.py among build files: the scikit-build `< 1` pin and `python_requires`). The port therefore adds exactly what it added at f708ce69, and that compiles warning-free with nvcc 12.8.

Fork tree: `git status --porcelain` empty at both commits (only ignored build output).

Verdict: CUDA gate PASS (compile and link, sm_80 + sm_90) at 990ed6d. This closes the "CUDA compile" item in the 2026-12-21 sync round entry.
## Review 2026-12-21 (sync round, f708ce69..990ed6d)

Reviewer, linux-gfx942 (MI300X, HIP_VISIBLE_DEVICES=0). Lock taken with `set-state aihwkit linux-gfx942 reviewing --agent reviewer`. Fresh fork clone, branch moat-sync-f420245 at 990ed6d (parents f708ce6 + f420245), `protect-fork` installed. Fork tree clean before and after (`git status --porcelain` empty; only ignored build output).

Scope separation: `diff <(git diff f708ce69 990ed6d) <(git diff 350ff34a f420245e)` differs only in the README.md blob `index` line (the base README carries the port's one-line change), so the merge brings in exactly upstream's 7 commits and nothing of ours. merge-base(f708ce6, f420245) = 350ff34. `git diff upstream/master 990ed6d --stat` is the port's same 10 files, 356+/23-, as at f708ce6: nothing of the port dropped.

README: our only hunk is still the line-48 simulator description; upstream's rewritten Installation section (Python 3.12-3.14, venv/conda steps) is upstream text untouched by us; the "Running on AMD GPUs (ROCm/HIP)" section is upstream's own (#789) and unchanged by the merge. developer_install.rst: the port's hunks (AMD MKL line, gfx/rocminfo paragraph, USE_HIP rows, HIP build block) are unchanged; upstream's conda example there already uses python=3.12.

Pins: `scikit-build >= 0.18.1, < 1` (pyproject build-system and dependencies; uv.lock resolves 0.19.1, requires-python >=3.12) and `python_requires=">=3.12"`. The documented ROCm command `python setup.py build_ext --inplace -DUSE_HIP=ON ...` built here with scikit-build 0.19.1 under Python 3.12.3. No conflict with the ROCm build.

Fact-check runs at 990ed6d on gfx942 (wave64, a platform not in the porter's run). Private venv `<job>/venv312` (Python 3.12.3), TheRock ROCm 10.2.0a20261022 from whl-next: torch 2.16.0a0+rocm10.2.0a20261022, amd-torch-device-gfx942, rocm[libraries,devel] (`rocm-sdk init`); OpenBLAS 0.3.26 built from source into `<job>/deps/openblas` (`make NO_FORTRAN=1 USE_OPENMP=0 TARGET=ZEN`), because the host has no OpenBLAS.
```
python setup.py build_ext -j64 --inplace -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx942 \
  -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang++ -DROCM_PATH=$R "-DCMAKE_PREFIX_PATH=$TORCH_CMAKE;$R;<job>/deps/openblas" \
  -DRPU_BLAS=OpenBLAS -DRPU_USE_TORCH_BUFFERS=OFF -DCMAKE_BUILD_TYPE=Release
PYTHONPATH=src python -m pytest -q -p no:cacheprovider -n 8 -rf tests/test_inference.py tests/test_inference_tiles.py tests/test_torch_tiles.py
```
Build rc=0, 0 errors, 126 s; `rpu_base.cuda.is_compiled()` -> True. Tests: **437 passed, 55 skipped, 0 failed** (= porter's 406 for torch+inference tiles plus upstream's 31 new test_inference cases).

Noise-model change (d829ef7, #846): pure Python, device-agnostic (`randn_like`, elementwise ops), no HIP-relevant code. Upstream's new tests use CPU tensors only, so a device check was run (agent_space script): with g_max = ref/2 and ref, programming-noise std ratio on cuda (HIP) tensors is exactly 2.0 for PCMLikeNoiseModel (ref 25 uS) and ReRamWan2022NoiseModel (ref 40 uS), same as CPU; g_max = 2*ref raises ValueError on both; an AnalogLinear(64, 32) InferenceRPUConfig tile with each default noise model, `.cuda()`, programmed and drifted (86400 s), gives finite outputs on cuda:0. Nothing the HIP build or AMD numerics treats differently. (Upstream's other ReRAM class at reram.py:250/277 still uses `coeff_g_max_reference`; upstream's code, not a port matter.)

Commit 990ed6d: title "Merge upstream master f420245e into the ROCm port" (49 chars, no [ROCm] prefix; earlier sync merges used one, but the merge adds no HIP lines, so the rule does not require it), rationale, "Authored with Claude.", fenced Test Plan, no Co-Authored-By, ASCII only. `moatlib.py audit-commits aihwkit` -> OK. `python3 utils/jargon.py --port aihwkit` -> clean (needed a local `master` branch in the clone first). `classify f708ce6 990ed6d` -> mixed, not inert, so revalidation on gfx90a/gfx1100/gfx1151 at 990ed6d stays owed (the nvcc compile check at 990ed6d was recorded PASS by another host during this review).

No findings. Verdict: review-passed.

## Validation 2026-12-21 (validator, linux-gfx1100, sync round moat-sync-f420245 at 990ed6d)

State: revalidate (validated_sha f708ce6 -> head 990ed6d = reviewed_sha). GPU: AMD Radeon Pro W7800 48GB (gfx1100, wave32 native), HIP_VISIBLE_DEVICES=0 (dispatcher pin). Fresh fork clone, branch moat-sync-f420245 at 990ed6dcebba1e6f9ac3bac00be250188af7609e. Full run, no carry-forward (the delta is mixed: Python noise models and tests).

Stack: the ROCm 10.2.0 release from https://stable.repo.amd.com/rocm/whl-next/ (it has 10.2.0 final now; the porter's and reviewer's runs used the nightly 10.2.0a20261022): torch 2.15.0+rocm10.2.0 (HIP 7.17.26434), amd-torch-device-gfx1100 2.15.0+rocm10.2.0, rocm[libraries,devel]==10.2.0 (`rocm-sdk init`). Job-private venv `/usr/bin/python3.12 -m venv --without-pip <job>/venv312` (Python 3.12.3), packages installed with `env -u PYTHONPATH <job venv>/bin/pip --python <job>/venv312/bin/python` and the same PyPI set as the porter's 990ed6d entry (scikit-build 0.19.1 under the `< 1` pin). PYTHONPATH: unset inside the build and test scripts only; the job's own PYTHONPATH carries MOAT's jsonschema, so unsetting it in the shell that calls `utils/timeit.sh` makes timeit refuse to run ("no Python that can run MOAT's tools"). OpenBLAS: the host has none, so 0.3.26 was built from source into `<job>/deps/openblas` (`make NO_FORTRAN=1 USE_OPENMP=0 TARGET=ZEN`). `CMAKE_PREFIX_PATH` alone did not find it: `cmake/Modules/FindOpenBLAS.cmake` searches fixed paths plus `$ENV{OpenBLAS_HOME}`, so `export OpenBLAS_HOME=<job>/deps/openblas` (and `LD_LIBRARY_PATH=<job>/deps/openblas/lib` for import and tests).
```
V=<job>/venv312; R=$V/lib/python3.12/site-packages/_rocm_sdk_devel
unset PYTHONPATH; export PATH=$V/bin:$PATH ROCM_PATH=$R OpenBLAS_HOME=<job>/deps/openblas LD_LIBRARY_PATH=<job>/deps/openblas/lib
TORCH_CMAKE=$(python -c "import torch,os;print(os.path.dirname(torch.__file__))")/share/cmake
python setup.py build_ext -j32 --inplace -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang++ -DROCM_PATH=$R "-DCMAKE_PREFIX_PATH=$TORCH_CMAKE;$R;<job>/deps/openblas" \
  -DRPU_BLAS=OpenBLAS -DRPU_USE_TORCH_BUFFERS=OFF -DCMAKE_BUILD_TYPE=Release
ulimit -c 0; PYTHONPATH=src python -m pytest -q -p no:cacheprovider -rfs <suites>   # serial, no -n
```
Build (clean `_skbuild`): rc=0, 79 ninja steps, 0 errors (2410 warnings, the usual nodiscard hipError_t ones), 128 s; configure printed `Using C++20 (required by .../torch/include/ATen/ATen.h)` and found the job OpenBLAS. rpu_base.cpython-312-x86_64-linux-gnu.so carries 29 `amdgcn-amd-amdhsa--gfx1100` code objects; `rpu_base.cuda.is_compiled()` -> True.

GPU test set, run once at 990ed6d, serially (no pytest-xdist, so one GPU process at a time; earlier runs used `-n 8`), 59 s total:
- test_specific_tiles + test_simulator_tiles + test_bindings_tiles: **576 passed, 60 skipped, 1 failed** (12 s)
- test_torch_tiles + test_inference_tiles: **406 passed, 55 skipped, 0 failed** (9 s)
- test_layers_linear + test_layers_convolution: **566 passed, 216 skipped, 0 failed** (27 s)
- test_analog_ctx: **179 passed, 29 skipped, 127 subtests passed** (5 s)
- test_inference (upstream's #846 tests, new to this set): **31 passed** (1 s)
Totals match this platform's 2026-11-05 revalidation at ea1185e (577/60, 406/55, 566/216, 179/29) and the gfx90a porter's 990ed6d run, except for the one failure below. The skip reasons are the same set as before (CUDA tile needed 36, No forward 8, Not an AnalogTile 6, CUDA chopper buffers 3, not compiled with CUDA support 2, lifetime/diffusion 4, tuneUpdate 1, torch-tile modifier noise 25, ...).

The failure: `tests/test_simulator_tiles.py::TileForwardBackwardTest_Inference::test_set_forward_out_noise_std` (`AssertionError not raised by assertTensorAlmostEqual` at test_simulator_tiles.py:686). This is the CPU tile class (the `...Cuda` variant passed) and runs no HIP code. Neither the test nor `src/rpucuda` / `src/aihwkit/simulator` changed in f708ce6..990ed6d. It is the same flake recorded at line ~320 (windows-gfx1201, 2026-06-07). Diagnostic runs after the counted run, not retries of it: the test alone, 1 passed; `-k test_set_forward_out_noise_std` on its file, 7 passed; test_simulator_tiles.py alone, serially, 493 passed, 54 skipped; test_specific_tiles + test_simulator_tiles serially, 538 passed, 57 skipped; the test alone 40 times, 0/40 failed. Cause: the CPU tile's output noise comes from the simulator's C++ RNG, which `torch.manual_seed(123)` does not seed, so the outputs differ from process to process. The probe printed different channel-0 values in each of three processes. The outputs are also quantized (out_res 1/510 x out_bound 12 = steps of about 0.0235), and the test asserts that two 2-element noisy outputs differ at `decimal=4`. Both elements land in the same bins on roughly 1% of runs. This is an upstream test-design flake, not a port or AMD-numerics issue.

CUDA gate: already recorded PASS at 990ed6d (CUDA compile check 2026-12-21); not repeated.

Jargon: `python3 utils/jargon.py --port aihwkit` -> clean (local `master`, `moat-port` and `moat-sync-f420245` branches in the clone). Fork tree: `git status --porcelain` empty (only ignored build output: _skbuild/, the .so).

Verdict: PASS at 990ed6d (all HIP/GPU tests pass; the single failure is the pre-existing CPU-RNG flake above). Transitioning linux-gfx1100 to completed.
## Revalidation 2026-12-21 (validator, linux-gfx90a, sync tip 990ed6d)

State: revalidate (validated_sha f708ce6 -> head 990ed6d, sync round moat-sync-f420245, upstream master f420245e merged; reviewed_sha = head_sha = 990ed6d checked with `moatlib.py show aihwkit` before starting). GPU: AMD Instinct MI250X / MI250 (gfx90a, wave64), HIP_VISIBLE_DEVICES=0 (dispatcher pin). Fork cloned fresh into projects/aihwkit/src, branch moat-sync-f420245 at 990ed6dcebba1e6f9ac3bac00be250188af7609e, `protect-fork` installed.

Environment: same recipe and pins as the porter's run in "Sync round 2026-12-21". Job-private venv `/usr/bin/python3.12 -m venv --without-pip <job>/venv312` (Python 3.12.3), packages installed with `env -u PYTHONPATH <job venv>/bin/pip --python`; TheRock ROCm 10.2 from whl-next: torch 2.16.0a0+rocm10.2.0a20261022 (HIP 7.17.26422), amd-torch-device-gfx90a and rocm[libraries,devel] at 10.2.0a20261022; scikit-build 0.19.1, pybind11 3.1.0, cmake 4.5.1, numpy 2.5.5, scipy 1.18.1; OpenBLAS 0.3.26 (apt). PYTHONPATH unset for build and tests. Tooling note: with the venv first on PATH, `utils/timeit.sh` finds no Python with jsonschema; set `MOAT_PYTHON` to a wrapper that runs the host's MOAT Python with its library path. timeit also runs from the MOAT root, so the build command is wrapped in `bash -c 'cd <src> && ...'`.
```
V=<job>/venv312; R=$V/lib/python3.12/site-packages/_rocm_sdk_devel
unset PYTHONPATH; export PATH=$V/bin:$PATH ROCM_PATH=$R
TORCH_CMAKE=$(python -c "import torch,os;print(os.path.dirname(torch.__file__))")/share/cmake
python setup.py build_ext -j32 --inplace -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang++ -DROCM_PATH=$R "-DCMAKE_PREFIX_PATH=$TORCH_CMAKE;$R" \
  -DRPU_BLAS=OpenBLAS -DRPU_USE_TORCH_BUFFERS=OFF -DCMAKE_BUILD_TYPE=Release
ulimit -c 0; PYTHONPATH=src python -m pytest -q -p no:cacheprovider -rf <suites>
```
Build (fresh clone, no prior _skbuild): rc=0, 0 errors (2410 warnings, the usual nodiscard hipError_t ones), 201 s; configure printed `Using C++20 (required by .../torch/include/ATen/ATen.h)`. rpu_base.cpython-312-x86_64-linux-gnu.so carries 29 `amdgcn-amd-amdhsa--gfx90a` code-object markers; `rpu_base.cuda.is_compiled()` -> True.

GPU test set, run once, serially (no `-n 8`: one GPU process at a time on this run), no retries:
- test_specific_tiles + test_simulator_tiles + test_bindings_tiles: **577 passed, 60 skipped, 0 failed** (17 s)
- test_torch_tiles + test_inference_tiles: **406 passed, 55 skipped, 0 failed** (32 s)
- test_layers_linear + test_layers_convolution: **566 passed, 216 skipped, 0 failed** (84 s)
- test_analog_ctx: **179 passed, 29 skipped, 127 subtests passed** (9 s)
- test_inference (includes upstream's #846 g_max reference tests): **31 passed, 0 failed** (2 s)

Comparison: the first four sets match this platform's last full revalidation (2026-11-05 at ea1185e, carried doc-only to f708ce6) exactly, and all five match the porter's gfx90a run at 990ed6d; test_inference 31 matches the reviewer's gfx942 count. No new failure, no change in skips. Serial execution in place of xdist changed nothing.

CUDA gate: already recorded PASS at 990ed6d ("CUDA compile check 2026-12-21"); not rerun (no toolkit on this host). Jargon: `python3 utils/jargon.py --port aihwkit` -> clean. Docs: README "Running on AMD GPUs (ROCm/HIP)" and developer_install.rst USE_HIP rows/HIP build block present. Fork tree: `git status --porcelain` empty (only ignored build output).

Verdict: PASS at 990ed6d. linux-gfx90a -> completed.

## Revalidation 2026-12-21 (validator, windows-gfx1151, sync tip 990ed6d)

Verdict: **validation-failed** at 990ed6dcebba1e6f9ac3bac00be250188af7609e (`moatlib.py show aihwkit`: head_sha = reviewed_sha = 990ed6d, checked first). The dev line at this head does not reproduce the ROCm 10.2 Windows release-line environment's result: with the build as the sync tip has it, the interpreter aborts silently on the first C++ exception raised into Python, so the first test group cannot complete. Host: Radeon 8060S (gfx1151, wave32 APU), Windows 11, MSVC 14.44 BuildTools, Python 3.12.10, `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0`, one GPU process at a time. Fresh clone of AMD-Ecosystem/aihwkit into `projects/aihwkit/src`, detached at 990ed6d, `protect-fork` run, no push; `git status --porcelain` empty (build output is untracked/ignored; nothing tracked modified). Scratch, venv and trees under `agent_space/aihw-win-990`.

### Environment (the release line's "Validation 2026-12-09 (validator, windows-gfx1151, laptop)" recipe)
A `.bat` with PATH = system32 only, `vcvars64`, fresh `python -m venv`, `PIP_CERT=D:\cla-bundle.pem`, TMP/TEMP under the scratch dir; `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1151]" "rocm[libraries,devel]"` -> torch 2.15.0+rocm10.2.0, rocm 10.2.0; `pip install setuptools wheel "scikit-build>=0.18.1,<1" pybind11 cmake ninja mypy scikit-learn scipy requests numpy protobuf tqdm pytest parameterized` (cmake 4.5.1, pybind11 3.1.0, mypy 2.5.0, scikit-build 0.19.1 as resolved); later `torchvision==0.29.2+rocm10.2.0 --no-deps` and `pillow`. Build command, from the repo root, at below-normal priority, wrapped in `utils/timeit.sh aihwkit compile`:
```
python setup.py build_ext --inplace -j16 -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DCMAKE_C_COMPILER=$ROCM/lib/llvm/bin/clang-cl.exe -DCMAKE_CXX_COMPILER=<same> -DCMAKE_HIP_COMPILER=<same> \
  -DROCM_PATH=$ROCM "-DCMAKE_PREFIX_PATH=$TORCH_CMAKE;$ROCM;$ROCM/lib/cmake" -DRPU_BLAS=OpenBLAS \
  -DOpenBLAS_INCLUDE_DIR=$ROCM/lib/host-math/include/openblas -DOpenBLAS_LIB=$ROCM/lib/host-math/lib/rocm-openblas.lib
```

### Build: what the dev line needed beyond the documented command (all reproduced from clean)
1. **scikit-build 0.19.1 (resolved by the dev line's `>=0.18.1,<1`) fails configure** in its own generator probe ("MSVC 1944 does not pass this check", then "HIP language not currently supported by Visual Studio 18 2026"). Pinning `scikit-build>=0.18.1,<0.19` in the venv (what the release line's pyproject does) configures with Ninja. Environment pin only; no source change.
2. **`RPU_USE_TORCH_BUFFERS` default ON breaks the HIP compile**: `src/rpucuda/cuda/cuda_buffer.h` defines `RPU_CUB_NS_QUALIFIER` as `::cub::` unconditionally under `RPU_TORCH_CUDA_BUFFERS`, so `maximizer.cu` fails ("no member named 'cub' in the global namespace"; hipCUB has no `cub` alias outside its CUDA backend). The release line has the `#if defined(USE_HIP)` -> `hipcub::` branch in that header; the dev line does not. Every earlier dev-line validation on every platform (this notes file, all recipes) passed `-DRPU_USE_TORCH_BUFFERS=OFF`, so that flag was added here as the established recipe.
3. **The recorded ea1185e link workaround was needed, and exactly that**: `rpu_base` link fails with undefined `c10::cuda::getCurrentCUDAStream`, `c10::cuda::CUDAStream::stream` and `__kmpc_fork_call/__kmpc_for_static_init_4/__kmpc_for_static_fini`. Applied by editing the `rpu_base` block of `_skbuild/win-amd64-3.12/cmake-build/build.ninja` (script `agent_space/aihw-win-990/edit_ninja.py`): `c10_hip.lib torch_hip.lib libomp.lib` prepended to LINK_LIBRARIES, `/WHOLEARCHIVE:RPU_GPU.lib` in LINK_FLAGS, and the full `venv\Scripts\stubgen.exe` path in POST_BUILD, then `cmake --build . --target install`; the built `rpu_base.cp312-win_amd64.pyd` (210,998,784 bytes) was copied to `src/aihwkit/simulator/` by hand (what scikit-build's in-place copy does). One difference from the 2026-11-04 note: torch 2.15 ships no `libomp140.lib`; the MSVC toolset's `lib/x64/libomp.lib` (import library for the same `libomp140.x86_64.dll` that torch ships) satisfied the OpenMP symbols. Import then works: `rpu_base.cuda.is_compiled()` True, torch 2.15.0+rocm10.2.0, device "AMD Radeon(TM) 8060S Graphics".
Compile 79 steps clean (warnings only) after items 1 and 2.

### Tests (`PYTHONPATH=src python -m pytest -q -p no:cacheprovider -rf`, from the repo root, one process at a time, no retries; test files read first: only `range(100)` loops and the `2**30` mapping limits, no stress loops)
| Group | Result | Linux 990ed6d (gfx90a/gfx1100) |
|---|---|---|
| test_specific_tiles + test_simulator_tiles + test_bindings_tiles | **process exits silently, rc 127, no traceback** | 577 passed / 60 skipped |
| test_torch_tiles + test_inference_tiles | 406 passed / 55 skipped (10.3 s) | 406 / 55 |
| test_layers_linear + test_layers_convolution | 566 passed / 216 skipped (43.5 s) | 566 / 216 |
| test_analog_ctx | 179 passed / 29 skipped, 127 subtests passed (4.7 s) | 179 / 29, 127 subtests |
| test_inference (#846) | 31 passed (1.2 s) | 31 |

The first group died at `tests/test_simulator_tiles.py::TileTest_FloatingPoint::test_dump_extra` (a CPU tile test; its last step is `assertRaises(RuntimeError)` around `load_extra` with a key removed, i.e. a C++ exception thrown into Python). The run was repeated once with `-v -X faulthandler` only to name the test (same result, same point, nothing on stderr, no WER/System event); no further retry. 8% of the group had passed before the exit (all of test_specific_tiles and the first tests of test_simulator_tiles); test_bindings_tiles never ran. Totals for the whole selection are therefore unknown, not 577/60.

### Cause (static, not rebuilt)
The `build.ninja` flags of the HIP-language sources (`rpu_base*.cpp`) are `/DWIN32 /D_WINDOWS /O2 /Ob2 /DNDEBUG -std:c++20 --offload-arch=gfx1151 -MD`, with no `/EHsc` and no `/GR`, while the C++ (non-HIP) objects carry `/GR /EHsc`. With clang-cl and no exception flag, a C++ exception raised into the pybind11 module aborts the interpreter. The release line (`release/1.2.0.amd0`, validated on this laptop 577/60 on 2026-12-09) fixes this in `cmake/dependencies_hip.cmake` (`if(WIN32)`: `CMAKE_HIP_FLAGS += /EHsc /GR`, the `-o <OBJECT>` multi-arch fix, a generated `libomp140.x86_64.lib` import library), `CMakeLists.txt` (`c10_hip.lib torch_hip.lib` on RPU_GPU for WIN32), `src/aihwkit/simulator/CMakeLists.txt` (`/WHOLEARCHIVE`, stubgen through the interpreter) and `cuda_buffer.h` (the hipcub branch). `git diff 990ed6d origin/release/1.2.0.amd0 -- CMakeLists.txt cmake src/aihwkit/simulator/CMakeLists.txt src/rpucuda/cuda/cuda_buffer.h` is the porting list. The 2026-11-04 run (ROCm 7.14) passed 577/60 without the flags, so the toolchain change to ROCm 10.2 (CMake/clang-cl HIP flag handling) is what exposed it. Not confirmed by a rebuild with `-DCMAKE_HIP_FLAGS="/EHsc /GR"`: that would be a further workaround and a full recompile, outside this validation's rules.

### Gates not reached
CUDA no-regression gate: `cuda-not-validated: Windows host, no nvcc on this path`; the Linux validators carry it (see "CUDA compile check 2026-12-21"). Jargon and documentation gates: not run, the GPU run failed first.

### What the porter needs to do
Port the Windows fixes of the release line into the dev line sync tip (the file list above, plus scikit-build `<0.19`, which is a pyproject pin), so the documented Windows command builds and links without a hand-edited build.ninja, the `RPU_USE_TORCH_BUFFERS=OFF` flag, or a package pin; then this platform needs a full run.

## Porting round 2026-12-21b (porter, Windows build fixes from the release line)

Answers "Revalidation 2026-12-21 (validator, windows-gfx1151, sync tip 990ed6d)". Ran on 2026-12-22 UTC, linux-gfx90a, fleet job, headless. Lock taken with `set-state aihwkit linux-gfx90a porting --agent porter` from `review-passed`, released by `set-state aihwkit linux-gfx90a delta-ported`. Only `moat-sync-f420245` was pushed (plain push, 990ed6d..357bee1); `moat-port` is still f708ce6.

**Not built on Windows.** The Windows branches cannot be compiled on this host. They are checked by comparison with the release line only (below), so windows-gfx1151 owes a full build and run at the new head.

### Commits (on top of 990ed6d)

- `a8681f7` "[ROCm] Use hipCUB when torch buffers are enabled in the HIP build": the `USE_HIP` -> `hipcub::` branch in `cuda_buffer.h` (release line 4cf0d61). Failure item 2.
- `2884835` "[ROCm] Build the HIP extension on Windows without manual edits": `/EHsc /GR`, `-o <OBJECT>`, the `libomp140.x86_64` import library, `c10_hip.lib torch_hip.lib`, `/WHOLEARCHIVE`, stubgen through its entry point (release line b3b6432, 5aabbbf, c495102, 14405f4 combined). Failure item 3 and the exception abort.
- `fe085fb` "Keep scikit-build below 0.19 on Windows": `"scikit-build < 0.19; sys_platform == 'win32'"` beside the existing `>= 0.18.1, < 1`, in `[build-system] requires` and `[project] dependencies`; `uv.lock` regenerated with `uv lock` (uv 0.14.0). Failure item 1.
- `357bee1` "[ROCm] Document the Windows source build": the Windows commands in `docs/source/developer_install.rst`, adapted from the release line. Not in the request's file list; added because the dev line documented no Windows command at all (the validator's "documented command" came from the release line's docs), and because `python setup.py build_ext` never reads `[build-system] requires`, so a hand-typed pip line needs the `<0.19` pin to be visible. It is a separate commit, so it can be dropped on its own by a revert. README not touched.

### Difference from the release line

`git diff origin/release/1.2.0.amd0 -- CMakeLists.txt cmake/dependencies_hip.cmake src/aihwkit/simulator/CMakeLists.txt src/rpucuda/cuda/cuda_buffer.h` leaves one hunk: the `else()` branch with `-fno-rtlib-add-rpath`, left out as asked. `git diff --stat 990ed6d origin/release/1.2.0.amd0 -- cmake` showed no other file differing, so the variables the Windows block reads (`TORCH_LIB_DIR`, `OPENMP_FOUND`, `RPU_DEPENDENCY_LIBS`, `RPU_PYTHON_EXECUTABLE`) are set by identical code. Also left out: `requires-python`, `datasets`, the macOS cibuildwheel lines.

scikit-build: read from the 0.18.1 and 0.19.1 wheels (`skbuild/platform_specifics/windows.py`), 0.19 puts Visual Studio 2026 (v145) at the head of the generator list. With VS 2026 installed and a VS 2022 prompt, the 2026 Ninja candidate fails its MSVC_VERSION check and the next candidate, the `Visual Studio 18 2026` IDE generator, is taken; it has no HIP language. The Linux generator code differs only in a lint comment. The release line pins every platform because its `setup.py` mirrors 0.18's `CMAKE_ARGS` splitting; the dev line's `setup.py` does not, so a Windows-only marker is enough and Linux and macOS keep 0.19.1. Not changed, upstream's and not Windows: the cibuildwheel `before-build` line, `docs/requirements.txt` and `CUDA.Dockerfile` do not cap scikit-build below 1.

### Environment

AMD Instinct MI250X / MI250 (gfx90a), HIP_VISIBLE_DEVICES=0. The job had no dispatcher pin (`HIP_VISIBLE_DEVICES` unset); all four GPUs were idle and GPU 0 was chosen. Job-private venv `/usr/bin/python3.12 -m venv --without-pip <job>/venv312`, PYTHONPATH unset for build and tests. ROCm 10.2.0 release from https://stable.repo.amd.com/rocm/whl-next/ (the gfx1100 validator's source, not the nightly of the first porter run): torch 2.15.0+rocm10.2.0 (HIP 7.17.26434), amd-torch-device-gfx90a, rocm[libraries,devel]==10.2.0, `rocm-sdk init`. scikit-build 0.19.1, pybind11 3.1.0, cmake 4.5.1, ninja 1.13.2, numpy 2.5.5, mypy 2.5.0. This host has no system OpenBLAS, so the SDK's own was used through the two `OpenBLAS_*` options.

### Build: default options, `RPU_USE_TORCH_BUFFERS=ON`

```
V=<job>/venv312; R=$V/lib/python3.12/site-packages/_rocm_sdk_devel
unset PYTHONPATH USE_HIP USE_CUDA; export PATH=$V/bin:$PATH ROCM_PATH=$R HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=$R/lib/host-math/lib; ulimit -c 0
TORCH_CMAKE=$(python -c "import torch,os;print(os.path.dirname(torch.__file__))")/share/cmake
python setup.py build_ext -j48 --inplace -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DROCM_PATH=$R "-DCMAKE_PREFIX_PATH=$TORCH_CMAKE;$R" \
  -DRPU_BLAS=OpenBLAS -DOpenBLAS_INCLUDE_DIR=$R/lib/host-math/include/openblas \
  -DOpenBLAS_LIB=$R/lib/host-math/lib/librocm-openblas.so
```

ON was used: it is the default and the flag is no longer passed. Clean build (fresh clone, no `_skbuild`): rc=0, 0 errors, 2410 warnings, 187.6 s; CMakeCache `RPU_USE_TORCH_BUFFERS:BOOL=ON`, 75 `RPU_TORCH_CUDA_BUFFERS` lines in build.ninja, Release, C++20. The module carries 29 gfx90a code-object markers; `rpu_base.cuda.is_compiled()` True. The build was made from the working tree just before the four commits; the committed tree has the same content.

Control, same options in a `git archive` of 990ed6d: `maximizer.cu.o` fails with `maximizer.cu:221:3: error: no member named 'cub' in the global namespace`; in a copy with this round's changes the same object compiles.

Linux build files unchanged: a cmake configure of 990ed6d and of the new tree (same options, `-GNinja`, Release) gives identical `build.ninja` (1390 lines) and `CMakeFiles/rules.ninja` (104 lines) once the two source directory names are normalized.

### GPU test set, run once at the new tree

`PYTHONPATH=src python -m pytest -q -p no:cacheprovider -rf <group>`, no `-n`, the five groups as five concurrent processes on GPU 0 (82 s wall for the whole set):

- test_specific_tiles + test_simulator_tiles + test_bindings_tiles: **577 passed, 60 skipped, 0 failed**
- test_torch_tiles + test_inference_tiles: **406 passed, 55 skipped, 0 failed**
- test_layers_linear + test_layers_convolution: **566 passed, 216 skipped, 0 failed**
- test_analog_ctx: **179 passed, 29 skipped, 127 subtests passed**
- test_inference: **31 passed**

Identical to the 990ed6d counts, which were all taken with torch buffers OFF.

### Gates

`utils/jargon.py --port aihwkit` clean; `moatlib.py audit-commits aihwkit` OK; `utils/prose.py` clean on the four messages; `uv lock --check` passes; fork `git status --porcelain` empty. Sphinx 9.1.1 renders `developer_install.rst` alone with no warning and the new cross-reference resolves. `classify 990ed6d 357bee1`: mixed, not inert.

CUDA: no nvcc on this host, so not compiled. The only CUDA-reachable source change is `cuda_buffer.h`; preprocessing it (its `#include` lines removed) with `RPU_TORCH_CUDA_BUFFERS` and without `USE_HIP` gives the same output before and after. The CMake additions sit under `USE_HIP`. The nvcc compile at 357bee1 is still owed before the round goes to jeff.

### Owed next

1. Reviewer on 990ed6d..357bee1.
2. windows-gfx1151: the commands now in `developer_install.rst`, with no workaround, then the full test set. The other platforms' evidence at 990ed6d is superseded by the mixed delta.
3. nvcc compile at 357bee1.

## CUDA compile check 2026-12-21 (nvcc 12.8): aihwkit moat-sync-f420245 357bee1

Scope: compile and link only, Linux host without an NVIDIA GPU; nothing ran on a GPU. Run on 2026-12-22 UTC. No role taken, no state changed, nothing pushed to the fork. Port tip 357bee199f0b920bad64cbd1beac1a29da7477ba (detached in a fresh fork clone) built beside upstream f420245ee2999e98916cad6ee98bbab87c6e6d63 (IBM/aihwkit master, detached worktree) as the control. Supersedes the 990ed6d entry above.

### What changed since 990ed6d

Four commits (a8681f7, 2884835, fe085fb, 357bee1), and none changes the CUDA path:

- `src/rpucuda/cuda/cuda_buffer.h`: the `hipcub::` branch sits under `defined(USE_HIP)`. With its `#include` lines removed, `g++ -E -P` gives the same output at f420245e, f708ce69, 990ed6d and 357bee1 without `USE_HIP`, both with and without `RPU_TORCH_CUDA_BUFFERS` (qualifier `::cub::`). Only `-DUSE_HIP -DRPU_TORCH_CUDA_BUFFERS` differs, and only at 357bee1 (`hipcub::`).
- `CMakeLists.txt`, `cmake/dependencies_hip.cmake`, `src/aihwkit/simulator/CMakeLists.txt`: the additions take effect only with `USE_HIP` and `WIN32`; the stubgen command now goes through `RPU_STUBGEN`, which is still plain `stubgen` for CUDA.
- `pyproject.toml`, `uv.lock`: a `win32`-only scikit-build marker. `developer_install.rst`: documentation.

### Toolchain

The container had no CUDA 12.8 toolkit, so one was assembled in the job directory from NVIDIA's redist archives (`redistrib_12.8.1.json`, every sha256 checked): nvcc V12.8.93, cudart and cccl 12.8.90 (CUB 2.7.0), cublas, curand, cusolver, cusparse, cufft. GCC 13.3.0. Job-private Python 3.12.3 venv with torch 2.11.0+cu128, scikit-build 0.19.1, pybind11 3.1.0, cmake 4.5.1, ninja 1.13.2, numpy 2.5.5, mypy. OpenBLAS 0.3.26: Ubuntu debs unpacked in the job directory.

```
export PATH=$V/bin:$C/bin:$PATH CUDACXX=$C/bin/nvcc; unset PYTHONPATH      # C = the CUDA 12.8 root, O = the OpenBLAS deb root
python setup.py build_ext -j60 --inplace -DUSE_CUDA=ON "-DRPU_CUDA_ARCHITECTURES=80;90" -DRPU_BLAS=OpenBLAS \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=TRUE -DCMAKE_CUDA_COMPILER=$C/bin/nvcc "-DCMAKE_PREFIX_PATH=$TORCH_CMAKE;$PB" \
  -DPython_EXECUTABLE=$V/bin/python -DPython3_EXECUTABLE=$V/bin/python -DCUDAToolkit_ROOT=$C -DCUDA_TOOLKIT_ROOT_DIR=$C \
  -DOpenBLAS_INCLUDE_DIR=$O/usr/include/x86_64-linux-gnu/openblas-pthread \
  -DOpenBLAS_LIB=$O/usr/lib/x86_64-linux-gnu/openblas-pthread/libopenblas.so
```

### Result

| | 357bee1 (port) | f420245e (upstream control) |
|---|---|---|
| build | rc=0, 222 s (both ran concurrently) | rc=0, 221 s |
| compiler and CMake warnings / errors | 0 / 0 | 0 / 0 |
| CUDA objects (.cu.o) | 37 | 37 |
| gencode | sm_80 + sm_90 on all 37 | same |
| rpu_base .so | 133785272 bytes | 133785272 bytes |
| exported dynamic symbols | 6541 | 6541 |
| `rpu_base.cuda.is_compiled()` (import only) | True | True |

`RPU_USE_TORCH_BUFFERS` was at its default ON, so the edited part of `cuda_buffer.h` was compiled (`RPU_TORCH_CUDA_BUFFERS` in both builds). The only warnings in the logs are setuptools' own `SetuptoolsWarning` lines, the same in both.

- Compile commands: `compile_commands.json` (75 entries) is byte-identical between the two builds once the source root is normalized.
- Four-way configure with the same options (cmake directly, since scikit-build 0.19.1 rejected `--cmake-only`): `compile_commands.json` is identical at f420245e, f708ce69, 990ed6d and 357bee1. `build.ninja`, link rules included, is identical at f708ce69, 990ed6d and 357bee1; upstream's differs only in not listing `cmake/dependencies_hip.cmake` as a CMake regeneration input.
- Exported symbols: identical after normalizing nvcc's per-build hashes and numeric suffixes.
- Device code: `cuobjdump -sass` of all 37 objects (16.8 million lines per build) hashes the same object by object, after the same normalization.

No CUDA-path difference beyond f708ce69: `git diff 350ff34 f708ce69` and `git diff f420245e 990ed6d` are identical apart from `index` lines, and 990ed6d..357bee1 adds nothing the CUDA build sees (above).

Fork tree: `git status --porcelain` empty at both commits.

Verdict: CUDA gate PASS (compile and link, sm_80 + sm_90) at 357bee1. This closes item 3 of "Owed next" in the entry above. Still owed there: the review of 990ed6d..357bee1 and the platform revalidations.
## Review 2026-12-21b (sync round, 990ed6d..357bee1)

Reviewer, linux-gfx942 (MI300X), fleet job, headless; ran 2026-12-22 UTC. Lock taken with `set-state aihwkit linux-gfx942 reviewing --agent reviewer` from delta-ported. Fresh fork clone, branch moat-sync-f420245 at 357bee199f0b920bad64cbd1beac1a29da7477ba, `protect-fork` installed, no push. Scope `git diff 990ed6d 357bee1` (7 files, 136+/2-), pr-review skill in local-branch mode, every check below run rather than read. Fork tree `git status --porcelain` empty before and after (build output ignored).

No findings. Verdict: review-passed.

What was checked, so the next round need not repeat it:

- **Against the release line.** `git diff 357bee1 origin/release/1.2.0.amd0 -- CMakeLists.txt cmake src/aihwkit/simulator/CMakeLists.txt src/rpucuda/cuda/cuda_buffer.h` leaves one hunk, the Linux `else()` with `-fno-rtlib-add-rpath`, which this round leaves out on purpose (a Linux RUNPATH change, not a Windows fix). `cuda_buffer.h`, `dependencies_hip.cmake`, the top-level `if(WIN32)` link and `rpu_cub.h` are byte-identical to the release line. pyproject differs by design: the release line caps scikit-build at `<0.19` everywhere because its `setup.py` mirrors 0.18's `CMAKE_ARGS` splitting (release 26f42be); the dev line's `setup.py` has no such code, so a Windows-only cap is right here. The other pyproject differences (`requires-python`, `datasets`, macOS cibuildwheel, cibuildwheel's unpinned before-build) are upstream's dev-line content, and cibuildwheel builds no Windows wheel. The developer_install.rst Windows block's commands are character-identical to release lines 298-308 (pip lines, both `for /f` lines, the build command, the `hipInfo` paragraph); the prose drops "Git for Windows for the clone" and the release-branch checkout reference and says "the Python versions aihwkit supports" in place of "3.11 to 3.14" (dev line requires >=3.12), all right for the dev line. The release line's open review rule (no GitHub cross-reference in a commit message, round 10 Finding 2) holds: no `#<n>` in the four messages; the LLVM PR is named in the CMake comment only as plain text, as on the release line.
- **Linux, CPU and CUDA paths unchanged.** Every CMake addition sits under `if(USE_HIP)` and `WIN32` (stubgen: `USE_HIP AND WIN32`, else the same `stubgen` command). Configured `git archive` copies of 990ed6d and 357bee1 here (CMake 4.5.1, `-GNinja`, Release, script `agent_space/cfg.sh`) in three configurations: HIP default options (torch buffers ON), HIP `-DRPU_USE_TORCH_BUFFERS=OFF`, and CPU (`-DUSE_HIP=OFF -DUSE_CUDA=OFF`). `build.ninja` (1390 / 1390 / 839 lines) and `CMakeFiles/rules.ninja` (104 / 104 / 85) are identical between the two revisions in all three once the directory names are normalized, and the configure logs differ only in timing. Confirms the porter's identical-ninja claim. No CUDA toolkit here; the CUDA configure is not reachable by any change but `cuda_buffer.h`.
- **cuda_buffer.h.** With its `#include` lines removed and `g++ -E -P`, the header preprocesses identically at both revisions under no defines, `RPU_TORCH_CUDA_BUFFERS`, `USE_HIP`, and both; `RPU_CUB_NS_QUALIFIER` expands to `::cub::` with `RPU_TORCH_CUDA_BUFFERS` alone (unchanged CUDA path) and to `hipcub::` with `USE_HIP` added. The 990ed6d HIP build directory with torch buffers ON fails `maximizer.cu.o` (`no member named 'cub' in the global namespace`, line 221) and also `weight_clipper_cuda.cu.o`, `noise_manager.cu.o`, `rpucuda_mixedprec_device_base.cu.o` and `update_management_helper.cu.o` the same way, which bears out a8681f7's "and the other hipCUB users"; at 357bee1 `maximizer.cu.o` compiles.
- **scikit-build pin.** `packaging.Requirement` parses both added lines (build-system requires and project dependencies) as valid PEP 508; the marker evaluates True only for `sys_platform == 'win32'` (False for linux and darwin). `uv pip compile --python-version 3.12 --python-platform windows|linux|macos` on the two lines resolves 0.18.1 / 0.19.1 / 0.19.1; `pip install --dry-run --no-deps --ignore-installed` with both lines on this Linux host would install 0.19.1 (pip evaluates markers for the running interpreter only, so the Windows side rests on the uv resolution). `uv lock --check --offline` with uv 0.12.23 rc 0 ("Resolved 210 packages"); the lock entry for 0.18.1 carries `marker = "sys_platform == 'win32'"`, 0.19.1 `sys_platform != 'win32'`, and the 0.18.1 wheel's sha256 a6860e30...725a matches the PyPI download. fe085fb's generator claim checked in the two wheels: `platform_specifics/windows.py` adds `("2026", "v145")` at the head of `supported_vs_years`; `linux.py` is identical and `osx.py` differs only in help-text formatting.
- **Docs.** Sphinx 9.1.1 (job venv) renders developer_install.rst at both revisions with no warning, and `rocm-windows-build-label` resolves; plain docutils 0.22.4 reports only the Sphinx `:ref:` role, 5 at 990ed6d and 6 at 357bee1 (the one new cross-reference).
- **GPU run at 357bee1, default options.** Job venv `/usr/bin/python3.12 -m venv --without-pip <job>/venv312`, packages through `env -u PYTHONPATH $FLEET_VENV/bin/pip --python <job>/venv312/bin/python` (a direct pip install into the new venv is refused by the fleet guard): torch 2.15.0+rocm10.2.0, amd-torch-device-gfx942, rocm[libraries,devel]==10.2.0 from https://stable.repo.amd.com/rocm/whl-next/ (`rocm-sdk init` is needed before `_rocm_sdk_devel/lib/llvm` exists), scikit-build 0.19.1 resolved under the dev pin. HIP_VISIBLE_DEVICES=1 (no dispatcher pin; GPU 1 idle), `ulimit -c 0`. The porter's command with `gfx942` and `-j38`, no `RPU_USE_TORCH_BUFFERS` flag: rc 0, 0 errors, 2410 warnings, 195 s; CMakeCache `RPU_USE_TORCH_BUFFERS:BOOL=ON`; 29 `amdgcn-amd-amdhsa--gfx942` markers in the module; `rpu_base.cuda.is_compiled()` True on "AMD Instinct MI300X". Tests serially, one group at a time, run once: tiles+simulator+bindings **577 passed / 60 skipped**, torch+inference tiles **406 / 55**, layers linear+conv **566 / 216**, analog_ctx **179 / 29, 127 subtests**, test_inference **31 passed**; 0 failed. Same counts as the porter's gfx90a run at this tree and as 990ed6d on gfx90a/gfx1100 (torch buffers OFF there), so torch buffers ON is now also exercised on wave64 gfx942.
- **Gates.** `python3 utils/jargon.py --port aihwkit` clean; `moatlib.py audit-commits aihwkit` OK. Messages: titles 39-65 chars, `[ROCm]` on the three HIP commits, none on fe085fb (a Windows packaging pin whose added lines name no HIP, ROCm or AMD target), "Authored with Claude.", fenced Test Plans, no Co-Authored-By, ASCII only. `classify aihwkit 990ed6d 357bee1`: mixed, not inert. `rev-list --count HEAD..origin/master` = 0.

Still owed (not review findings): windows-gfx1151 must build at 357bee1 with the developer_install.rst commands and no workaround, then the full test set (none of the Windows branches has been compiled on Windows at this commit; they are byte-identical to the release line's validated code); wave64 and wave32 Linux revalidation at 357bee1 (gfx942 above is extra evidence, not recorded as a validation). The nvcc compile at 357bee1 was recorded by another host while this review ran ("CUDA compile check 2026-12-21 (nvcc 12.8): aihwkit moat-sync-f420245 357bee1" above); the only CUDA-reachable change is `cuda_buffer.h`, whose CUDA expansion is unchanged as shown above.

## Revalidation 2026-12-22 (validator, linux-gfx1100, sync tip 357bee1)

State: revalidate (validated_sha 990ed6d -> head 357bee1 = reviewed_sha, checked with `moatlib.py show aihwkit` first). Fleet job, headless. GPU: AMD Radeon Pro W7800 48GB (gfx1100, wave32 native). The job had no dispatcher pin; GPU 1 was idle (`amd-smi`), so HIP_VISIBLE_DEVICES=1 for build and tests. `ulimit -c 0`, one GPU process at a time. Fresh fork clone into projects/aihwkit/src, branch moat-sync-f420245 at 357bee199f0b920bad64cbd1beac1a29da7477ba, `protect-fork` installed, no push. Full run, no carry-forward (990ed6d..357bee1 is mixed: CMake, cuda_buffer.h, pyproject).

Environment: ROCm 10.2.0 release from https://stable.repo.amd.com/rocm/whl-next/: torch 2.15.0+rocm10.2.0 (HIP 7.17.26434), amd-torch-device-gfx1100 2.15.0+rocm10.2.0, rocm[libraries,devel]==10.2.0, `rocm-sdk init`. Job-private venv `/usr/bin/python3.12 -m venv --without-pip <job>/venv312` (Python 3.12.3), packages through `env -u PYTHONPATH <job venv>/bin/pip --python <job>/venv312/bin/python`, the PyPI set of the porter's 990ed6d entry (scikit-build 0.19.1 under the dev pin; the new win32 marker does not apply on Linux). PYTHONPATH unset inside the build and test scripts only (the outer shell keeps MOAT's pylib so `utils/timeit.sh` runs). OpenBLAS: the host has none, so the SDK's own, as in the 2026-12-21b porter round (no source build this time).

Build: the documented command (`python setup.py build_ext --inplace -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=<gfx>`) with the SDK locations, **default options**: no `RPU_USE_TORCH_BUFFERS` flag, so torch buffers ON (the 990ed6d run on this platform passed `-DRPU_USE_TORCH_BUFFERS=OFF`).
```
V=<job>/venv312; R=$V/lib/python3.12/site-packages/_rocm_sdk_devel
unset PYTHONPATH USE_HIP USE_CUDA; export PATH=$V/bin:$PATH ROCM_PATH=$R HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=$R/lib/host-math/lib; ulimit -c 0
TORCH_CMAKE=$(python -c "import torch,os;print(os.path.dirname(torch.__file__))")/share/cmake
python setup.py build_ext -j32 --inplace -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DROCM_PATH=$R "-DCMAKE_PREFIX_PATH=$TORCH_CMAKE;$R" \
  -DRPU_BLAS=OpenBLAS -DOpenBLAS_INCLUDE_DIR=$R/lib/host-math/include/openblas \
  -DOpenBLAS_LIB=$R/lib/host-math/lib/librocm-openblas.so
PYTHONPATH=src python -m pytest -q -p no:cacheprovider -rfs <group>    # serial, no -n, each group once
```
Clean build (fresh clone, no `_skbuild`): rc=0, 79 ninja steps, 0 errors, 2410 warnings (the usual nodiscard hipError_t ones), 128 s wall; CMakeCache `RPU_USE_TORCH_BUFFERS:BOOL=ON`, Release, 75 `RPU_TORCH_CUDA_BUFFERS` lines in build.ninja, `Using C++20`. rpu_base.cpython-312-x86_64-linux-gnu.so (59352992 bytes) carries 29 `amdgcn-amd-amdhsa--gfx1100` code objects; `rpu_base.cuda.is_compiled()` True on "AMD Radeon Pro W7800 48GB" (gcnArchName gfx1100).

GPU test set, run once, serially, no retries (58 s total):
- test_specific_tiles + test_simulator_tiles + test_bindings_tiles: **577 passed, 60 skipped, 0 failed** (12 s)
- test_torch_tiles + test_inference_tiles: **406 passed, 55 skipped, 0 failed** (10 s)
- test_layers_linear + test_layers_convolution: **566 passed, 216 skipped, 0 failed** (28 s)
- test_analog_ctx: **179 passed, 29 skipped, 127 subtests passed** (6 s)
- test_inference (upstream's tests, including the #846 g_max reference cases): **31 passed** (2 s)

Comparison with this platform's last revalidation (2026-12-21 at 990ed6d, torch buffers OFF): identical counts in all five groups, except that the CPU-RNG flake `TileForwardBackwardTest_Inference::test_set_forward_out_noise_std` (1 failure there, about 1% per run, see that entry) did not trigger this time, so the first group is 577/60/0 as on gfx90a. Same counts as the porter's gfx90a and the reviewer's gfx942 runs at 357bee1. Skip reasons are the same set (CUDA tile needed 36, torch-tile modifier noise 25, No forward 8, Not an AnalogTile 6, CUDA chopper buffers 3, not compiled with CUDA support 2, lifetime/diffusion 4, tuneUpdate 1, ...). Torch buffers ON is now exercised on wave32 gfx1100.

CUDA gate: already recorded PASS at 357bee1 ("CUDA compile check 2026-12-21 (nvcc 12.8): aihwkit moat-sync-f420245 357bee1"); not repeated (no toolkit on this host). Jargon: `python3 utils/jargon.py --port aihwkit` -> clean (local `master` branch in the clone). Docs: README "Running on AMD GPUs (ROCm/HIP)" and developer_install.rst USE_HIP rows, Linux HIP command and the new Windows block present. Fork tree: `git status --porcelain` empty (only ignored build output).

Verdict: PASS at 357bee1. linux-gfx1100 -> completed.

## Revalidation 2026-12-22 (validator, linux-gfx90a, sync tip 357bee1)

State: revalidate (validated_sha 990ed6d -> head 357bee1 = reviewed_sha, checked with `moatlib.py show aihwkit` first). Fleet job, headless. GPU: AMD Instinct MI250X / MI250 (gfx90a:sramecc+:xnack-, wave64). The job environment carried no dispatcher pin (`HIP_VISIBLE_DEVICES` unset); all four GPUs were idle, so HIP_VISIBLE_DEVICES=0 was chosen, the device of this platform's 990ed6d run. `ulimit -c 0`, one GPU process at a time. Fresh fork clone into projects/aihwkit/src, branch moat-sync-f420245 at 357bee199f0b920bad64cbd1beac1a29da7477ba, `protect-fork` installed, no push. Full run, no carry-forward (`classify` 990ed6d..357bee1: mixed, not inert).

Environment: ROCm 10.2.0 release from https://stable.repo.amd.com/rocm/whl-next/: torch 2.15.0+rocm10.2.0 (HIP 7.17.26434), amd-torch-device-gfx90a 2.15.0+rocm10.2.0, rocm[libraries,devel]==10.2.0, `rocm-sdk init`. This platform's 990ed6d run used the nightly torch 2.16.0a0+rocm10.2.0a20261022, so the stack differs as well as the commit. Job-private venv `/usr/bin/python3.12 -m venv --without-pip <job>/venv312` (Python 3.12.3), packages through `env -u PYTHONPATH $FLEET_VENV/bin/pip --python <job>/venv312/bin/python`: scikit-build 0.19.1, setuptools 84.2.1, pybind11 3.1.0, cmake 4.5.1, ninja 1.13.2, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.10.0, mypy 2.5.0, pytest 9.2.0. PYTHONPATH unset inside the build and test scripts only. The host has no system OpenBLAS; the SDK's own was used, as in the 2026-12-21b porter round.

Build: the documented command (`python setup.py build_ext --inplace -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx90a`) plus the SDK and OpenBLAS locations, **default options**: no `RPU_USE_TORCH_BUFFERS` flag, so torch buffers ON (the 990ed6d run here passed `-DRPU_USE_TORCH_BUFFERS=OFF`).
```
V=<job>/venv312; R=$V/lib/python3.12/site-packages/_rocm_sdk_devel
unset PYTHONPATH USE_HIP USE_CUDA; export PATH=$V/bin:$PATH ROCM_PATH=$R HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=$R/lib/host-math/lib; ulimit -c 0
TORCH_CMAKE=$(python -c "import torch,os;print(os.path.dirname(torch.__file__))")/share/cmake
python setup.py build_ext -j96 --inplace -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DROCM_PATH=$R "-DCMAKE_PREFIX_PATH=$TORCH_CMAKE;$R" \
  -DRPU_BLAS=OpenBLAS -DOpenBLAS_INCLUDE_DIR=$R/lib/host-math/include/openblas \
  -DOpenBLAS_LIB=$R/lib/host-math/lib/librocm-openblas.so
PYTHONPATH=src python -m pytest -q -p no:cacheprovider -rfs <group>    # serial, no -n, each group once
```
Clean build (no prior `_skbuild`): rc=0, 79 ninja steps, 0 errors, 2410 warnings, 190 s; CMakeCache `RPU_USE_TORCH_BUFFERS:BOOL=ON`, Release, 75 `RPU_TORCH_CUDA_BUFFERS` lines in build.ninja, `Using C++20`. rpu_base.cpython-312-x86_64-linux-gnu.so (57061000 bytes) carries 29 `amdgcn-amd-amdhsa--gfx90a` markers; `rpu_base.cuda.is_compiled()` True.

GPU test set, run once, serially, no retries:
- test_specific_tiles + test_simulator_tiles + test_bindings_tiles: **577 passed, 60 skipped, 0 failed** (18 s)
- test_torch_tiles + test_inference_tiles: **406 passed, 55 skipped, 0 failed** (21 s)
- test_layers_linear + test_layers_convolution: **566 passed, 216 skipped, 0 failed** (68 s)
- test_analog_ctx: **179 passed, 29 skipped, 127 subtests passed** (9 s)
- test_inference (includes upstream's #846 g_max reference tests): **31 passed** (2 s)

Comparison with this platform's last revalidation (2026-12-21 at 990ed6d, torch buffers OFF): identical pass and skip counts in all five groups, no new failure. Also the same counts as the porter's gfx90a, the reviewer's gfx942 and the gfx1100 validator's runs at 357bee1. Skips are upstream's own (108 "This test is randomly failing", 105 "Analog Bias is not supported", 36 "CUDA tile needed", 28 test_weight_programming_optimization, 25 torch-tile modifier noise, 18 "Indexed not supported", ...); one is due to the single-GPU pin ("Need at least two devices").

CUDA gate: already recorded PASS at 357bee1 ("CUDA compile check 2026-12-21 (nvcc 12.8): aihwkit moat-sync-f420245 357bee1"); not repeated (no toolkit on this host). Jargon: `python3 utils/jargon.py --port aihwkit` -> clean; `moatlib.py audit-commits aihwkit` OK. Docs: README "Running on AMD GPUs (ROCm/HIP)" and developer_install.rst (USE_HIP row, Linux HIP command, Windows reference) present. Fork tree: `git status --porcelain` empty (only ignored build output).

Verdict: PASS at 357bee1. linux-gfx90a -> completed.

## Revalidation 2026-12-22 (validator, windows-gfx1151, sync tip 357bee1)

Head and reviewed_sha `357bee199f0b920bad64cbd1beac1a29da7477ba` (`moat-sync-f420245`), fork clone `projects/aihwkit/src` checked out detached at that sha; `git status --porcelain` empty before and after (build output is ignored). Host: Radeon 8060S (gfx1151, wave32), Windows 11, MSVC 14.44 BuildTools, Python 3.12.10. Verdict: **completed**. Supersedes the plain failure at 990ed6d (missing Windows fixes).

### Build, exactly the Windows commands in docs/source/developer_install.rst at 357bee1 (`utils/timeit.sh aihwkit compile`, 392 s, exit 0)

`cmd //c start "" /belownormal /wait /b cmd /c agent_space/aihw-win-357/build.bat`: a `.bat` with PATH only `%SystemRoot%\system32;%SystemRoot%;%SystemRoot%\System32\Wbem`, `call vcvars64.bat`, `python -m venv` (fresh venv), then the documented commands verbatim (`%i` doubled to `%%i`): `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1151]" "rocm[libraries,devel]"` (torch 2.15.0+rocm10.2.0, rocm 10.2.0), `pip install setuptools wheel "scikit-build>=0.18.1,<0.19" pybind11 cmake ninja mypy` (scikit-build 0.18.1, cmake 4.5.1, mypy 2.5.0, pybind11 3.1.0), the two `for /f` lines, and `python setup.py build_ext --inplace -j16 -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1151` plus the three clang-cl compilers, `-DROCM_PATH`, `-DCMAKE_PREFIX_PATH`, `-DRPU_BLAS=OpenBLAS`, `-DOpenBLAS_INCLUDE_DIR`, `-DOpenBLAS_LIB`. Default options (RPU_USE_TORCH_BUFFERS left ON). 79 ninja steps, stubgen printed `Generated .\src/aihwkit/simulator/__init__.pyi`, `rpu_base.cp312-win_amd64.pyd` 211,704,832 bytes. **No workaround**: no build.ninja edit, no `-DRPU_USE_TORCH_BUFFERS=OFF`, no `-DRPU_TORCH_LIBOMP_DLL`, no extra defines. Host plumbing only: `PIP_CERT=D:\cla-bundle.pem`, `TMP`/`TEMP` under `agent_space/aihw-win-357/tmp`, below-normal priority. This is the point of the run: the 990ed6d build needed workarounds (torch buffers OFF, build.ninja link edit); the fixes at 357bee1 removed them.

### Tests (`utils/timeit.sh aihwkit test`, `ulimit -c 0`, `HIP_VISIBLE_DEVICES=0`, one GPU process at a time, run once, no retries/repeat/xdist, `PYTHONPATH=src python -m pytest -q -p no:cacheprovider -rf`, from the checkout)

Runtime deps installed into the job venv: scikit-learn 1.10.0, scipy 1.18.1, requests, numpy 2.5.5, protobuf 7.37.1, tqdm, pytest 9.2.0, parameterized 0.9.0 (no torchvision needed). Test files were read for repeat loops and large allocations first: none (the `2**30` in test_bindings_tiles are config values).

- test_specific_tiles + test_simulator_tiles + test_bindings_tiles: **577 passed, 60 skipped, 0 failed** (24 s)
- test_torch_tiles + test_inference_tiles: **406 passed, 55 skipped, 0 failed** (10 s)
- test_layers_linear + test_layers_convolution: **566 passed, 216 skipped, 0 failed** (39 s)
- test_analog_ctx: **179 passed, 29 skipped, 127 subtests passed** (4 s)
- test_inference: **31 passed** (1 s)

Same counts as the Linux runs at 357bee1 (gfx90a, gfx1100, gfx942) and as the 2026-11-04 pass at ea1185e (old ROCm 7.14 toolchain); no flake (`test_set_forward_out_noise_std` passed). First attempt of the test loop failed only on a harness path mistake (`timeit.sh` runs from the repo root, rc=4, no test ran); rerun from the checkout.

### Gates

Integrity: no modified tracked file in the fork clone. Jargon: `python utils/jargon.py --port aihwkit` clean (after fetching master and moat-sync-f420245 into the clone). Documentation: the Windows build is in docs/source/developer_install.rst and reproduced as written. CUDA gate: recorded PASS at 357bee1 by the Linux validator; not repeated (no toolkit use here).

## Sync round 2026-12-22b (porter, windows-gfx1151): Windows HIP device optimization

jeff ruled the dev line gets the same Windows device-optimization fix as aihwkit-1.2 (8bfe8ff4 on moat-sync-e6211c8). Cause: ROCm 10.2's clang-cl maps /O2 and /O1 to the host cc1 only; the amdgcn cc1 gets no -O and compiles at -O0, so every Windows Release build of this line (including the windows-gfx1151 pass at 357bee1) shipped -O0 kernels.

Entry point: `moatlib.py sync-branch aihwkit` (maintained fork; `fix-branch` refuses without an open upstream PR). Upstream master is still f420245, already merged at 357bee1, so no upstream merge came in; the round is the one commit. Staging branch `moat-sync-f420245` (re-created on the fork from 357bee1; the previous round's copy had been deleted after its merge).

Commit 058d8c1d3d9c9049ef7f0b8c41371e8446633130 `[ROCm] Optimize the HIP device code in Windows builds`: cmake/dependencies_hip.cmake, inside the MSVC-frontend branch after `/EHsc /GR`, appends `/clang:-Xarch_device /clang:-O3` to CMAKE_HIP_FLAGS_RELEASE and _RELWITHDEBINFO and `/clang:-Xarch_device /clang:-Os` to _MINSIZEREL; Debug unchanged. Hunk identical to 8bfe8ff4. Linux (GNU frontend) untouched, but `classify 357bee1 058d8c1` says mixed / not inert, so no automatic carry-forward.

Verification, no build and no GPU (another GPU job was running on the laptop). ROCm 10.2 SDK venv D:/Develop/aih12w/b311 (AMD clang 24.0.0git bdc35841c97f), MSVC 14.44:
- `MSYS2_ARG_CONV_EXCL="*" clang-cl -### -x hip --offload-arch=gfx1151 <flags> -c t.hip`: `/O2` -> amdgcn cc1 no -O, x86_64 -O3; `/O2 /clang:-Xarch_device /clang:-O3` -> both -O3; `/O1 /clang:-Xarch_device /clang:-Os` -> both -Os; `/Od` -> amdgcn none, x86_64 -O0.
- Configure only (D:/Develop/aih12w/devo3chk/configure.bat, the documented Windows cmake line with clang-cl x3, OpenBLAS from the SDK, CMAKE_HIP_ARCHITECTURES="gfx1151;gfx90a"), into fresh cfg-<type> dirs, all rc=0. build.ninja: 42 HIP compile statements per type; Release 42/42 and RelWithDebInfo 42/42 carry `/clang:-Xarch_device /clang:-O3`; MinSizeRel 42/42 carry `-Os`; Debug 0 of either. Release FLAGS line: `/DWIN32 /D_WINDOWS /EHsc /GR /O2 /Ob2 /DNDEBUG /clang:-Xarch_device /clang:-O3 -std:c++20 --offload-arch=gfx1151 --offload-arch=gfx90a -MD`; fed through clang-cl -###, the gfx1151, gfx90a and x86_64 cc1 jobs all get -O3.

Jargon: `python utils/jargon.py --port aihwkit` clean. Pushed `moat-sync-f420245` plainly (pre-push hook passed). `advance-head` to 058d8c1. Owed: review of the delta, then revalidation at 058d8c1 (windows-gfx1151 for the windows gate is the one that exercises the change; Linux wave64/wave32 platforms show revalidate since the delta is not inert). CUDA compile is unaffected (the change sits inside `if(USE_HIP)` / WIN32 / MSVC frontend), but per standing rule the nvcc check should be repeated at the new head before presenting.

## Review 2026-12-22 (reviewer, sync round, 357bee1..058d8c1)

Scope: `git diff 357bee1...058d8c1` (one commit, cmake/dependencies_hip.cmake +6). No problems found.

Checked, no build, no GPU:
- Dry run re-run independently with D:/Develop/aih12w/b311's clang-cl (`MSYS2_ARG_CONV_EXCL="*"`, `--offload-arch=gfx1151 --offload-arch=gfx90a`): `/O2` -> both amdgcn cc1 jobs carry no -O, x86_64 -O3; `/O2 /clang:-Xarch_device /clang:-O3` -> gfx1151, gfx90a and x86_64 all -O3; `/O1 /clang:-Xarch_device /clang:-Os` -> all -Os; `/Od` -> amdgcn none, host -O0 (Debug unchanged, as intended).
- Porter's configured trees (D:/Develop/aih12w/devo3chk/cfg-*, configured from this worktree's fork source with clang-cl as C/CXX/HIP compiler): HIP compile FLAGS lines Release 42/42 and RelWithDebInfo 42/42 `-O3`, MinSizeRel 42/42 `-Os`, Debug 0; no `-fgpu-rdc`, so no device link step needs the level. The two extra occurrences in Release are the HIP link rules' LANGUAGE_COMPILE_FLAGS, which already carry `/EHsc /GR` the same way.
- Placement: after `enable_language(HIP)`, so the per-config cache defaults exist and the `string(APPEND)` shadows them with a normal variable at top-level scope (no cache growth on reconfigure); included from CMakeLists.txt:45, before every `add_subdirectory`/`add_library`. scikit-build's default build type is Release, so the documented Windows `pip`/setup.py build gets it.
- Guard: same `if(WIN32)` + `CMAKE_HIP_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC"` block as `/EHsc /GR` and the `/Fo` rewrite, all inside `if(USE_HIP)`; Linux (GNU frontend) and CUDA builds do not reach it.
- Commit message: title 53 chars, `[ROCm]` correct (Windows HIP-only), body has rationale, "Authored with Claude.", fenced Test Plan, no trailer or noreply address, no version-specific "later ROCm releases" wording. `python utils/jargon.py --port aihwkit`: clean.
- No `## Lesson for ...` sections in this round.

Owed after review: revalidation at 058d8c1 (windows-gfx1151 exercises the change; Linux platforms per classify), and the nvcc compile check at the new head before presenting.
## Linux and CUDA configure identity for 058d8c1 (2026-12-22)

Scope: evidence only, asked for by jeff. Configure and compile on a Linux host, no GPU used (`HIP_VISIBLE_DEVICES=-1`, `CUDA_VISIBLE_DEVICES=` empty). No tests ran, no carry-forward run, no verdict or state recorded, nothing pushed to the fork, no fork source edited.

Compared: 357bee199f0b920bad64cbd1beac1a29da7477ba (moat-port) and 058d8c1d3d9c9049ef7f0b8c41371e8446633130 (moat-sync-f420245). `git diff --stat` between them: `cmake/dependencies_hip.cmake`, 6 insertions, nothing else. The insertions sit inside `if(USE_HIP)` / `if(WIN32)` / `if(CMAKE_HIP_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")`.

### Result

`cmp` on the raw files, no path normalization and no comment filtering:

| 357bee1 vs 058d8c1 | build.ninja | CMakeFiles/rules.ninja | CMakeCache.txt | extra |
|---|---|---|---|---|
| HIP gfx90a | identical (1390 lines, sha256 d18cad9c6c0c1185...) | identical (104) | identical (702) | sha256 of all 75 `.o` files identical |
| HIP gfx1100 | identical (1390 lines, sha256 306e21bfda291c99...) | identical (104) | identical (702) | sha256 of all 75 `.o` files identical |
| CUDA sm_80 + sm_90 | identical (1407 lines, sha256 3e40838dfa3d991e...) | identical (113) | identical (1041) | compile_commands.json identical (452) |

- The CMake `-- ` status lines are the same between the two commits in all three configurations, timings aside.
- `Xarch_device` occurs 0 times in all three 058d8c1 build.ninja files. The HIP compile flags at 058d8c1 are `-O3 -DNDEBUG -std=gnu++20 --offload-arch=<gfx> -fPIC`; the gfx90a cache has `CMAKE_HIP_FLAGS_RELEASE=-O3 -DNDEBUG`, `_RELWITHDEBINFO=-O2 -g -DNDEBUG`, `_MINSIZEREL=-Os -DNDEBUG`.
- Sensitivity check: the same comparison between gfx90a and gfx1100 at 058d8c1 reports 44 differing build.ninja lines and 42 differing objects, which is the number of HIP objects.

All six runs were full builds, rc=0 with 0 errors, not configure-only: scikit-build runs the `cmake` package's own binary, so the configure-only shim first tried was bypassed, and the documented command was then left to compile. The three files were therefore copied after the build; CMake configured the project once per run. HIP: 42 HIP objects and 2470 log lines containing "warning" (setuptools' excluded) in each run. CUDA: all 37 `.cu.o` compiled at both commits with no compiler or CMake warnings; `cuobjdump --list-elf` shows sm_80 and sm_90 on all 37 at 058d8c1. CUDA objects were not compared between the commits.

Not covered: Windows (the delta changes that build), and any runtime behavior.

### Method

One fork clone at one path (`projects/aihwkit/src`). For each run: check that `git status --porcelain` is empty, `git checkout --detach <sha>`, delete `_skbuild` and the previous `.so`, run the command, copy the files out. Each run so configured into a new `_skbuild/linux-x86_64-3.12/cmake-build` at the same absolute path, which is why no normalization was needed. `PYTHONPATH`, `USE_HIP` and `USE_CUDA` unset. `git status --porcelain` empty after every run.

HIP, the command of the 2026-12-22 linux-gfx90a and linux-gfx1100 validations (default options, `RPU_USE_TORCH_BUFFERS=ON`), with `-j32`:
```
V=<job>/venv312; R=$V/lib/python3.12/site-packages/_rocm_sdk_devel
export PATH=$V/bin:$PATH ROCM_PATH=$R LD_LIBRARY_PATH=$R/lib/host-math/lib
TORCH_CMAKE=$(python -c "import torch,os;print(os.path.dirname(torch.__file__))")/share/cmake
python setup.py build_ext -j32 --inplace -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=<gfx90a|gfx1100> \
  -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DROCM_PATH=$R "-DCMAKE_PREFIX_PATH=$TORCH_CMAKE;$R" \
  -DRPU_BLAS=OpenBLAS -DOpenBLAS_INCLUDE_DIR=$R/lib/host-math/include/openblas \
  -DOpenBLAS_LIB=$R/lib/host-math/lib/librocm-openblas.so
```
Job-private Python 3.12.3 venv from https://stable.repo.amd.com/rocm/whl-next/: torch 2.15.0+rocm10.2.0, amd-torch-device-gfx90a and -gfx1100 at the same version (both in one venv), rocm[libraries,devel]==10.2.0, `rocm-sdk init`. AMD clang 24.0.0git (bdc35841c97f), scikit-build 0.19.1, setuptools 84.2.1, pybind11 3.1.0, cmake 4.5.1, ninja 1.13.2, numpy 2.5.5.

CUDA, the command recorded in "CUDA compile check 2026-12-21 (nvcc 12.8): aihwkit moat-sync-f420245 357bee1" with `-j32`. The host has no system CUDA toolkit; that earlier job's directory was still there, so its toolkit (nvcc V12.8.93), OpenBLAS 0.3.26 and Python venv (torch 2.11.0+cu128, scikit-build 0.19.1, pybind11 3.1.0) were used in place, read-only. GCC 13.3.0.

## windows-gfx1151 revalidation at 058d8c1 with device -O3 (2026-12-22)

Head and reviewed_sha `058d8c1d3d9c9049ef7f0b8c41371e8446633130` (`moat-sync-f420245`); fork clone `projects/aihwkit/src` of this worktree detached at that sha, `git status --porcelain` empty before and after (build output is ignored). Host: Radeon 8060S (gfx1151), Windows 11 on AC power (standby off on AC), Python 3.12. Ran 2026-12-22 night to 2026-12-23.

Build, the same command as the 357bee1 validation (docs/source/developer_install.rst Windows commands) through `D:/Develop/moat/agent_space/aihw-win-058/build.bat` (PATH reduced, vcvars64, fresh venv with torch 2.15.0+rocm10.2.0, rocm 10.2.0, scikit-build 0.18.1; `python setup.py build_ext --inplace -j12 -DUSE_HIP=ON -DUSE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1151` plus the three clang-cl compilers, ROCM_PATH, CMAKE_PREFIX_PATH, OpenBLAS), below-normal priority, `-j12` instead of `-j16`, `_skbuild` removed first, torch-header dllimport warning flood filtered from the log; wrapped `utils/timeit.sh aihwkit compile`. No workaround of any kind, as at 357bee1. Build about 8 minutes (02:16 to 02:24), rc 0. `rpu_base.cp312-win_amd64.pyd` 57,297,408 bytes.

Scan (`MSYS2_ARG_CONV_EXCL="*" python -I agent_space/fpc/scan_o0.py <pyd>`, gfx1151):
- before (the 357bee1 pyd, 211,704,832 bytes, saved at `D:/Develop/aih12w/devbefore/rpu_base.cp312-win_amd64.pyd`): kernels 5188, with scratch 5188 (100%)
- after (058d8c1): kernels 5188, with scratch 758 (15%), all 758 at exactly 8 bytes (the aihwkit-1.2 amd1 cp312 wheel has the same 758, names in its notes).

Tests (`PYTHONPATH=src python -m pytest -q -p no:cacheprovider -rf` from the checkout, `ulimit -c 0`, `HIP_VISIBLE_DEVICES=0`, one process at a time, no build running, run once; deps as at 357bee1: scikit-learn 1.10.0, scipy 1.18.1, numpy 2.5.5, pytest 9.2.0, parameterized):

| Group | 058d8c1 (-O3 device) | 357bee1 (-O0 device) |
|---|---|---|
| specific + simulator + bindings tiles | 577 passed / 60 skipped, 16.80 s | 577 / 60, 24 s |
| torch_tiles + inference_tiles | 406 / 55, 9.39 s | 406 / 55, 10 s |
| layers_linear + layers_convolution | 566 / 216, 34.33 s | 566 / 216, 39 s |
| analog_ctx | 179 / 29, 127 subtests, 4.02 s | 179 / 29, 127 subtests, 4 s |
| test_inference | 31 passed, 1.29 s | 31, 1 s |

Zero failures; no flake. Gates: integrity clean; jargon and documentation unchanged from 357bee1 (the delta is one cmake hunk; reviewer ran jargon clean); CUDA gate not repeated here (Windows, no nvcc; the review notes the nvcc check owed at this head belongs to a Linux validator). Verdict: completed.
