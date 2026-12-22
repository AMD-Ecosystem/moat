# faster-gaussian-splatting notes

## Build (linux-gfx90a)

```bash
conda activate py_3.12  # ROCm torch env
HIP_VISIBLE_DEVICES=2 pip install -e projects/faster-gaussian-splatting/src/FasterGSCudaBackend --no-build-isolation
```

## Test

```python
import sys
sys.path.insert(0, 'projects/faster-gaussian-splatting/src/FasterGSCudaBackend')
import torch
from FasterGSCudaBackend.torch_bindings.rasterization import rasterize, RasterizerSettings

n = 500; device = 'cuda'; torch.manual_seed(42)
means = torch.randn(n, 3, device=device)
scales = torch.randn(n, 3, device=device)
rotations = torch.randn(n, 4, device=device)
opacities = torch.randn(n, device=device)
sh_0 = torch.randn(n, 3, device=device)
sh_rest = torch.randn(n, 15, 3, device=device)

w2c = torch.eye(4, device=device).unsqueeze(0)[:, :3, :]
settings = RasterizerSettings(
    w2c=w2c, cam_position=torch.zeros(3, device=device),
    bg_color=torch.zeros(3, device=device), active_sh_bases=1, width=256, height=256,
    focal_x=200, focal_y=200, center_x=128, center_y=128, near_plane=0.1, far_plane=100,
    proper_antialiasing=True
)

image = rasterize(means, scales, rotations, opacities, sh_0, sh_rest.view(n, -1), settings, to_chw=True, clamp_output=True)
print(f'Output: {image.shape}, range=[{image.min():.4f}, {image.max():.4f}]')
```

## Gotchas

1. **C++20 required**: PyTorch 2.x uses C++20 concepts/requires in headers. The extension must use `-std=c++20`.

2. **helper_math.h vector ops conflict**: HIP's HIP_vector_type provides all float2/3/4 operators. NVIDIA's helper_math.h defines the same operators, causing "ambiguous overload" errors on HIP. Fixed by guarding the operators with `HELPER_MATH_SKIP_VECTOR_OPS`.

3. **std::lerp conflict**: C++20 adds std::lerp(float,float,float). The helper_math.h scalar lerp conflicts with it when `using namespace std` is in effect (via PyTorch headers). Fixed by conditionally compiling the scalar lerp based on C++ version.

4. **cub::DoubleBuffer not mapped by hipify**: torch hipify maps `cub::Device*` functions to `hipcub::`, but not the `cub::DoubleBuffer` type. Fixed with `namespace cub = hipcub;` on HIP.

5. **rsqrt not available on host**: The rsqrt intrinsic is CUDA device-only. Host code in kernels_mcmc.cuh was calling it; changed to `1/std::sqrt()`.

6. **Backward pass gradient shape issue**: The diff_rasterize backward pass has a shape mismatch for opacity gradients (returns [N,1] but expects [N]). This is a pre-existing bug in the original code, not related to the ROCm port.

## Wave64 safety

The code uses `cg::tiled_partition<32>` for warp-level operations. This creates a 32-lane logical tile regardless of hardware wave width. The `constexpr warp_size = 32` matches the tile size, not the wavefront. This is arch-agnostic and safe on wave64 (gfx90a).

## Validation 2026-06-05 (linux-gfx90a)

Platform: AMD Instinct MI250X (gfx90a:sramecc+:xnack-), ROCm 7.2, PyTorch 2.13.0a0+gitb5e90ff

Build command:
```bash
source /opt/conda/etc/profile.d/conda.sh && conda activate py_3.12
export HIP_VISIBLE_DEVICES=2
cd /var/lib/jenkins/moat/projects/faster-gaussian-splatting/src/FasterGSCudaBackend
pip install -e . --no-build-isolation
```

Test results: 15/15 PASS

Validated configurations:
- Gaussian counts: 10, 100, 500, 1000, 5000, 10000
- Resolutions: 128x128, 256x256, 512x512, 800x600
- SH bases: 1, 4, 8, 16
- Determinism: bit-exact results across runs with same seed

All rasterization tests produce valid output (no NaN/Inf, clamped to [0,1], correct shapes).

GPU execution confirmed on real hardware. Port is validated at commit 98be02d4095ff01ac22cbf884ade6c9d950644a0.

## Validation 2026-06-05 (linux-gfx1100)

Platform: AMD Radeon Pro W7800 48GB (gfx1100), ROCm 7.2, PyTorch 2.13.0a0+gitb5e90ff

Build command:
```bash
source /opt/conda/etc/profile.d/conda.sh && conda activate py_3.12
cd /var/lib/jenkins/moat/projects/faster-gaussian-splatting/src/FasterGSCudaBackend
pip install -e . --no-build-isolation
```

Test results: 14/14 PASS

Validated configurations:
- Gaussian counts: 10, 100, 500, 1000, 5000, 10000
- Resolutions: 128x128, 256x256, 512x512, 800x600
- SH bases: 1, 4, 8, 16
- Determinism: bit-exact results across runs with same seed

All rasterization tests produce valid output (no NaN/Inf, clamped to [0,1], correct shapes).

GPU execution confirmed on real hardware (gfx1100). Port is validated at commit 98be02d4095ff01ac22cbf884ade6c9d950644a0.

## Validation 2026-06-08 (windows-gfx1201)

Platform: AMD Radeon RX 9070 XT, gfx1201 (RDNA4, wave32), Windows 11 Pro for Workstations
Fork: AMD-Ecosystem/faster-gaussian-splatting @ moat-port be2217e (two Windows-specific commits on top of 98be02d)
Validator: claude-sonnet-4-6
ROCm: 7.14.0a20260604 (TheRock nightly). torch 2.9.1+rocm7.14.0a20260604

### Windows delta-port changes (commit be2217e on top of 98be02d)

Two Windows-specific fixes required:

1. **c10::ValueError LNK2001**: `c10.dll` (clang-built) does not export the
   inherited constructor `c10::ValueError(SourceLocation, string)`. Headers pulled
   in by `<torch/extension.h>` trigger `TORCH_CHECK_VALUE` which generates a
   `__declspec(dllimport)` reference to that ctor, causing LNK2001. Fix:
   `/ALTERNATENAME` linker directive in `setup.py` (Windows-only, guarded by
   `sys.platform == 'win32'`) aliases the missing thunk to
   `Error(SourceLocation, string)` which IS exported from c10.dll.

2. **scalar lerp unavailable in device context (C++20 Windows hipcc)**: In
   `helper_math.h`, the C++20 branch defined scalar `lerp` as `__device__` only
   (to avoid conflict with std::lerp on host). On Windows hipcc, `__HIP_DEVICE_COMPILE__`
   is not set during the device pass, so the `#elif defined(__HIP_DEVICE_COMPILE__)`
   branch is not taken. The `#else` fallback defined only `__host__` lerp, which
   is not callable from `__device__` functions. Fix: changed the `#else` branch to
   `__device__ __host__`. Safe because `.hip` files don't pull in `using namespace std`
   so no std::lerp ambiguity arises.

Build environment:
- MSVC link.exe prepended to PATH (before Git's /usr/bin/link)
- ROCM_HOME=_rocm_sdk_devel, DISTUTILS_USE_SDK=1, HIP_VISIBLE_DEVICES=0, PYTORCH_ROCM_ARCH=gfx1201

Build command:
```
export PATH="/c/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC/14.44.35207/bin/HostX64/x64:$PATH"
cd projects/faster-gaussian-splatting/src/FasterGSCudaBackend
VENV=B:/develop/TheRock/external-builds/pytorch/.venv
ROCM_HOME=$VENV/Lib/site-packages/_rocm_sdk_devel
export PATH="$ROCM_HOME/bin:$ROCM_HOME/lib/llvm/bin:$VENV/Scripts:$PATH"
export ROCM_HOME DISTUTILS_USE_SDK=1 HIP_VISIBLE_DEVICES=0 PYTORCH_ROCM_ARCH=gfx1201
rm -rf build/ FasterGSCudaBackend/_C*.pyd
$VENV/Scripts/python.exe setup.py build_ext --inplace
```
Build result: PASS (~45 s, exit 0)
gfx1201 code-object confirmed in .pyd (`hipv4-amdgcn-amd-amdhsa--gfx1201` in .hipFatB)

Test command:
```
HIP_VISIBLE_DEVICES=0 python.exe agent_space/fgs_test_gfx1201.py
```
Test result: 15/15 PASS (2 s, exit 0)

Pass breakdown (n=Gaussian count, res=resolution, sh=SH bases):
- n=10, 256x256, sh=1: PASS range=[0.1714, 0.5559]
- n=100, 256x256, sh=1: PASS range=[0.3996, 0.7272]
- n=500, 256x256, sh=1: PASS range=[0.4212, 0.6443]
- n=1000, 256x256, sh=1: PASS range=[0.3628, 0.5121]
- n=5000, 256x256, sh=1: PASS range=[0.3866, 0.6907]
- n=10000, 256x256, sh=1: PASS range=[0.4808, 0.5798]
- n=500, 128x128, sh=1: PASS
- n=500, 256x256, sh=1: PASS
- n=500, 512x512, sh=1: PASS
- n=500, 800x600, sh=1: PASS
- n=500, 256x256, sh=1: PASS
- n=500, 256x256, sh=4: PASS range=[0.2016, 0.6140]
- n=500, 256x256, sh=8: PASS range=[0.2628, 0.7612]
- n=500, 256x256, sh=16: PASS range=[0.4894, 0.5676]
- determinism (bit-exact across runs): PASS

All outputs valid (no NaN/Inf, clamped to [0,1], correct shapes).
GPU dispatch confirmed: .pyd contains `.hipFatB` section with gfx1201 code object.
AMD Radeon RX 9070 XT (gfx1201, RDNA4, wave32) at HIP_VISIBLE_DEVICES=0.

Verdict: completed. validated_sha=be2217e (windows-gfx1201).

## Validation 2026-06-19 (windows-gfx1101)

Platform: AMD Radeon PRO V710, gfx1101 (RDNA3, wave32), Windows 11 Pro for Workstations
Fork: AMD-Ecosystem/faster-gaussian-splatting @ moat-port be2217e (same head as gfx1201)
Validator: claude-sonnet-4-6
ROCm: 7.14.0a20260604 (TheRock nightly). torch 2.9.1+rocm7.14.0a20260604
GPU mask: HIP_VISIBLE_DEVICES=1 (gfx1101 confirmed via hipInfo before and after run)

No delta-port changes needed. Build targets gfx1101 via PYTORCH_ROCM_ARCH=gfx1101.

Build command:
```
export PATH="/c/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC/14.44.35207/bin/HostX64/x64:$PATH"
cd projects/faster-gaussian-splatting/src/FasterGSCudaBackend
VENV=B:/develop/TheRock/external-builds/pytorch/.venv
ROCM_HOME=$VENV/Lib/site-packages/_rocm_sdk_devel
export PATH="$ROCM_HOME/bin:$ROCM_HOME/lib/llvm/bin:$VENV/Scripts:$PATH"
export ROCM_HOME DISTUTILS_USE_SDK=1 HIP_VISIBLE_DEVICES=1 PYTORCH_ROCM_ARCH=gfx1101
rm -rf build/ FasterGSCudaBackend/_C*.pyd
$VENV/Scripts/python.exe setup.py build_ext --inplace
```
Build result: PASS (~55 s, exit 0)
gfx1101 code-object confirmed in .pyd (`hipv4-amdgcn-amd-amdhsa--gfx1101` in .hipFatB)

Test command:
```
HIP_VISIBLE_DEVICES=1 python.exe agent_space/fgs_test_gfx1201.py
```
Test result: 15/15 PASS

Pass breakdown (n=Gaussian count, res=resolution, sh=SH bases):
- n=10, 256x256, sh=1: PASS range=[0.1714, 0.5559]
- n=100, 256x256, sh=1: PASS range=[0.3996, 0.7272]
- n=500, 256x256, sh=1: PASS range=[0.4212, 0.6443]
- n=1000, 256x256, sh=1: PASS range=[0.3628, 0.5121]
- n=5000, 256x256, sh=1: PASS range=[0.3866, 0.6907]
- n=10000, 256x256, sh=1: PASS range=[0.4808, 0.5798]
- n=500, 128x128, sh=1: PASS range=[0.4213, 0.6443]
- n=500, 256x256, sh=1: PASS range=[0.4212, 0.6443]
- n=500, 512x512, sh=1: PASS range=[0.4212, 0.6443]
- n=500, 800x600, sh=1: PASS range=[0.4212, 0.6443]
- n=500, 256x256, sh=1 (repeat): PASS range=[0.4212, 0.6443]
- n=500, 256x256, sh=4: PASS range=[0.2016, 0.6140]
- n=500, 256x256, sh=8: PASS range=[0.2628, 0.7612]
- n=500, 256x256, sh=16: PASS range=[0.4894, 0.5676]
- determinism (bit-exact across runs): PASS

All outputs valid (no NaN/Inf, clamped to [0,1], correct shapes).
Output ranges match gfx1201 exactly -- identical numerics across RDNA3 and RDNA4.
GPU dispatch confirmed: .pyd contains gfx1101 code object.
AMD Radeon PRO V710 (gfx1101, RDNA3, wave32) at HIP_VISIBLE_DEVICES=1.

Verdict: completed. validated_sha=be2217e (windows-gfx1101).

## Validation 2026-08-08 (linux-gfx1100, revalidate) -- FAILED, build regression on Linux

Platform: AMD Radeon Pro W7800 48GB (gfx1100), ROCm (py_3.12 conda env), torch 2.14.0a0+gitb81488e (hip 7.2.53211)

Trigger: revalidate, validated_sha=98be02d (stale) -> head_sha=be2217e (windows-gfx1101/gfx1201 both already completed at this head).

### Delta classification
`python3 utils/moatlib.py classify faster-gaussian-splatting 98be02d be2217e` -> `class=unknown arch_independent=False (classification failed -> revalidate)`.
Manual diff review (`git diff 98be02d..be2217e`) showed exactly one commit, two files:
- `FasterGSCudaBackend/setup.py`: adds a Windows-only (`sys.platform == "win32"`) `/ALTERNATENAME` link-arg for the `c10::ValueError` LNK2001 fix. No-op on Linux (branch not taken; `extra_link_args=[]` is passed instead of the kwarg being omitted, which is behaviorally identical).
- `FasterGSCudaBackend/FasterGSCudaBackend/utils/helper_math.h`: adds a new `#else` arm to the `lerp` scalar-overload guard, for the case "C++20 AND neither `__CUDA_ARCH__` nor `__HIP_DEVICE_COMPILE__` is defined" (added to fix Windows hipcc, where `__HIP_DEVICE_COMPILE__` is not set during the device pass -- see the 2026-06-08 windows-gfx1201 entry above). Previously this branch had NO definition at all in that case; now it defines `inline __device__ __host__ float lerp(float,float,float)` unconditionally.

This is a real source change, not documentation/comment/format-only, so per the regression-guard policy (default to full revalidation on any uncertainty) a full rebuild + GPU run was required rather than carrying forward from the two Windows completions. The Windows evidence is corroborating but not proof for Linux: different OS, different toolchain (TheRock nightly clang-cl vs Linux ROCm ninja+hipcc+gcc-13 host compiler), and the whole point of the new branch is a divergence in how `__HIP_DEVICE_COMPILE__` is set between the two hipcc front ends -- exactly the kind of platform-keyed behavior the delta itself is about.

### Build (real attempt)
```bash
source /opt/conda/etc/profile.d/conda.sh && conda activate py_3.12
export HIP_VISIBLE_DEVICES=0
cd projects/faster-gaussian-splatting/src/FasterGSCudaBackend
pip uninstall -y FasterGSCudaBackend
rm -rf build FasterGSCudaBackend.egg-info FasterGSCudaBackend/_C*.so
pip install -e . --no-build-isolation
```
(wrapped: `utils/timeit.sh faster-gaussian-splatting compile -- pip install -e ... --no-build-isolation`)

Result: **build FAILS**, 4 translation units affected (densification_api.hip, mcmc.hip, and 2 more via the same header), all with the identical error:
```
FasterGSCudaBackend/FasterGSCudaBackend/utils/helper_math_hip.h:1256:34: error: declaration conflicts with target of using declaration already in scope
inline __device__ __host__ float lerp(float a, float b, float t)
                                 ^
/usr/lib/gcc/x86_64-linux-gnu/13/.../c++/13/cmath:3642:3: note: target of using declaration
  lerp(float __a, float __b, float __t) noexcept
/usr/lib/gcc/x86_64-linux-gnu/13/.../c++/13/math.h:183:12: note: using declaration
using std::lerp;
```

### Root cause
On this Linux toolchain (hipcc/clang host pass + glibc's C++20 `<math.h>`, which does `using std::lerp;` into the global namespace when pulled in transitively via `torch/extension.h`), the new `#else` branch IS reached during the host-side compile of `.hip` translation units, and its freshly-added global `lerp(float,float,float)` collides with the `std::lerp` symbol already pulled into scope. This is precisely the ambiguity that Gotcha #3 (this file, above) originally guarded against -- the Windows fix re-opened it for the one case the original guard was written to avoid, because that case is reached differently (or not at all) under Windows' clang-cl/TheRock toolchain, so Windows validation could not have caught it. Confirmed via the diff: at `98be02d` this `#else` arm had no definition at all, so no such symbol existed to collide; the collision is new at `be2217e`.

This is a build regression on Linux introduced by commit `be2217e`, not a pre-existing bug and not a flaky/environmental failure -- reproduced deterministically on a from-clean build (uninstalled the package, `rm -rf build/` + `.so`/`.egg-info` first) with the identical error at 4 independent call sites through the same header.

### Verdict
**validation-failed**, reason: `helper_math.h` Windows lerp-guard fix (be2217e) breaks the Linux/hipcc build with a `lerp` redeclaration conflict against `using std::lerp;` pulled in by glibc's C++20 `<math.h>` -- see error above. Needs a fix that is safe on both toolchains, e.g. gating the new `#else` branch's definition more precisely (only define it where actually needed, or use a different name / avoid re-declaring `lerp` where `using std::lerp` is already visible) rather than unconditionally defining a same-signature `lerp` whenever C++20 + no device-compile macro is seen. Sent back to the porter; stage set to `validation-failed` (was `review-passed`). Did not attempt a source fix here per validator scope (escalate, don't root-cause deeply).

Cleaned untracked hipify-generated mirror files (`*_hip.h`/`*_hip.cuh`/`*.hip`) and `build/` after the failed attempt (`git clean -fdx FasterGSCudaBackend/`); fork tree left clean, no tracked-file changes made by this validation.

linux-gfx1100 arch record: no state change was made to the arch's own `state`/`validated_sha` (setting the project `stage` to `validation-failed` is what routes the whole port back to the porter; the arch's own `completed`/`validated_sha=98be02d` fields are stale historical fact from the earlier successful run and were left as-is since ARCH_TRANSITIONS has no `completed -> validation-failed` path applicable here -- the failure is recorded at the project-stage level, matching "review-passed -> validation-failed" in CLAUDE.md's state-transition table).

## Port fix 2026-08-08 (linux-gfx1100) -- scalar lerp guard, commit 6b18628

Fixes the Linux build regression reported in the entry above. Head moves
be2217e -> 6b18628, so windows-gfx1101 and windows-gfx1201 (both completed at
be2217e) go stale and must re-run; that is expected, the change is functional.

### What changed

`utils/helper_math.h`: the whole `#if __cplusplus < 202002L / #elif device / #else`
ladder around the scalar `lerp` is gone. In its place:

```c++
inline __device__ __host__ float lerp_scalar(float a, float b, float t)
{
    return a + t*(b-a);
}
#if __cplusplus < 202002L
inline __device__ __host__ float lerp(float a, float b, float t)
{
    return lerp_scalar(a, b, t);
}
#endif
```

`rasterization/include/kernel_utils.cuh`: the two calls in
`will_primitive_contribute` (the only scalar-lerp call sites in the tree) now say
`lerp_scalar`. The float2/float3/float4 `lerp` overloads are untouched.

README: added the AMD/ROCm build documentation, which the port had never carried
(Requirements bullet + a `PYTORCH_ROCM_ARCH=gfx1100 pip install ...` block beside
the existing CUDA pip command, in the README's own style).

### Why the old guards could not work, on either toolchain

The guard was keyed on `__CUDA_ARCH__ || __HIP_DEVICE_COMPILE__`, i.e. on *which
compiler pass is running*. The actual constraint is *whether `std::lerp` is
visible as an unqualified global name*, which is a property of the standard
library, not of the pass. Those two axes are independent, and each OS failed on a
different one:

- Windows (clang-cl + MSVC STL): MSVC declares `lerp` in namespace `std` only; it
  does not inject it into the global namespace. In the host pass
  (`__HIP_DEVICE_COMPILE__` unset) there was therefore NO viable
  `lerp(float,float,float)` at all, and parsing the device function body failed.
  That is what be2217e's `#else` arm was fixing.
- Linux (hipcc + libstdc++ 13): glibc/libstdc++ `<math.h>` does `using std::lerp;`
  at global scope, and `<torch/extension.h>` pulls it in. So in the host pass there
  was already a global `lerp(float,float,float)`, and be2217e's new definition is a
  redeclaration conflict ("declaration conflicts with target of using declaration
  already in scope") at 4 call sites.

Any guard that keys on the pass macro fixes one and breaks the other. Keying on
`_WIN32` / `_MSC_VER` would "work" but encodes the wrong axis (OS as a proxy for
standard library) and would break again on, say, libc++ on Windows.

### Why this is safe on Windows (for the Windows host to verify)

`lerp_scalar` is defined unconditionally as `__device__ __host__`. Consequences:

1. It exists in BOTH compiler passes on every toolchain, so the pass-macro
   divergence that motivated be2217e is no longer load-bearing anywhere. This is
   strictly stronger than be2217e's fix, which only supplied a definition in the
   pass where `__HIP_DEVICE_COMPILE__` happened to be unset.
2. `lerp_scalar` is not a name any standard library declares, so nothing can
   collide with it regardless of whether the STL injects names into the global
   namespace. The Linux failure mode cannot recur, and it cannot appear on
   Windows either if TheRock ever switches standard library.
3. It is `__device__ __host__`, so calling it from `__device__ inline
   will_primitive_contribute` is valid in the device pass as well; there is no
   host-only fallback left to be silently selected.
4. Numerics are unchanged: same expression `a + t*(b-a)`, same type, same call
   sites. Previously the Linux host pass resolved these calls to `std::lerp`
   (a *different* algorithm, the two-point-guaranteed form) while the device pass
   resolved them to the local one; only the device pass generates code, so the
   emitted math is identical to before on both OSes. Expect bit-identical
   rasterizer output vs the be2217e Windows runs.
5. The `#if __cplusplus < 202002L` scalar `lerp` is retained purely so the header
   keeps its documented interface for pre-C++20 consumers. On the ROCm build that
   arm is dead on every platform: setup.py passes `-std=c++20` / `/std:c++20` and
   hipcc's clang reports `__cplusplus >= 202002L` accordingly, on Linux and on
   Windows alike (be2217e's Windows failure is itself the proof, since it can only
   have occurred if the C++20 branch was taken in the Windows host pass).

   CORRECTION (reviewer, 2026-08-08): the earlier wording here said the arm was
   dead "on any platform, Windows included", which is true of the ROCm build only.
   Under nvcc on Windows the arm is LIVE: cl.exe reports `__cplusplus == 199711L`
   unless `/Zc:__cplusplus` is passed, and setup.py does not pass it, so
   `/std:c++20` alone does not move the macro in the MSVC host pass. That is
   harmless -- the MSVC standard library declares `lerp` in namespace `std` only
   and never injects it into the global namespace, so nothing collides, and the arm
   restores exactly the definition the header carried before this series. No code
   change wanted; only the reasoning needed correcting, because "setup.py forces
   C++20, therefore `__cplusplus` is 202002" is not true of MSVC.

The only Windows-visible risk is a build error, not a behavior change; there is no
code path where Windows takes a different definition than Linux does.

### Build + test (linux-gfx1100)

```bash
source /opt/conda/etc/profile.d/conda.sh && conda activate py_3.12
export HIP_VISIBLE_DEVICES=0 PYTORCH_ROCM_ARCH=gfx1100
pip install -e projects/faster-gaussian-splatting/src/FasterGSCudaBackend --no-build-isolation
```
Build: PASS, 45.2 s (from clean: no `build/`, no `_C*.so`). AMD Radeon Pro W7800
48GB (gfx1100), ROCm/torch 2.14.0a0+gitb81488e (hip 7.2.53211). Extension contains
exactly one code object, `amdgcn-amd-amdhsa--gfx1100`.

Test (`PYTHONPATH=.../src/FasterGSCudaBackend`, script kept at
scratch `fgs_test.py`, same shape as the earlier Windows script plus one case):
16/16 PASS -- n = 10/100/500/1000/5000/10000 at 256x256; 128x128, 256x256,
512x512, 800x600 at n=500; SH bases 1/4/8/16; bit-exact determinism across two
runs; and n=20000 spread over a 800x600 frame with sh=16 to drive the tile-overlap
path where `lerp_scalar` is actually called. All outputs finite, correctly shaped,
within [0,1]. The 256x256 sh=1 series reproduces the gfx1201/gfx1101 Windows
numbers to 4 decimals (e.g. n=10 range [0.1714, 0.5558] vs [0.1714, 0.5559]).

Note the sh=4/8/16 and non-256x256 ranges differ from the Windows log because this
script centers the principal point at width/2, height/2 while the Windows script
pinned it at (128,128) for every resolution. Same code, different scene.

### Gotcha #7

Do not guard a helper-function definition on `__CUDA_ARCH__` /
`__HIP_DEVICE_COMPILE__` when the thing you are avoiding is a NAME COLLISION with
the standard library. The pass macro answers "am I compiling for device", not "is
this name already taken", and the two standard libraries in the fleet answer the
second question differently. Give the helper a name the standard library does not
use and define it unconditionally as `__device__ __host__`. Promoted to the
`cuda-to-rocm` skill (references/fault-classes.md, "Headers, includes and build").

## Review 2026-08-08 (linux-gfx1100) -- changes-requested

Reviewed `moat-port` 6b18628 (on top of be2217e) against the fork's `main`.
Review PR: https://github.com/AMD-Ecosystem/faster-gaussian-splatting/pull/1
(review-only, never merged; carries the title and body the upstream PR will use).

### Blocking: 6b18628 commits 26 hipify-generated files

5,871 of the commit's 5,903 added lines are build output: `utils/helper_math_hip.h`,
`utils/utils_hip.h`, the six `rasterization/include/*_hip.h`, the six
`rasterization/include/*_hip.cuh`, the three `densification/include/*_hip.*`, and the
nine `*/src/*.hip`. These are what torch's hipify writes at build time
(`torch/utils/cpp_extension.py` -> `hipify_python.hipify(..., is_pytorch_extension=True)`;
`hipify_python.get_hip_file_path` is the `.cu` -> `.hip` and `.h`/`.cuh` -> `_hip.h`/`_hip.cuh`
naming). They were untracked at be2217e (`git ls-tree -r be2217e | grep -c _hip` -> 0) and the
2026-08-08 validation entry above records deleting them with `git clean -fdx`.

The port's real footprint is 6 files / 88 lines; as committed the branch reads as 29 files /
5,903 lines, most of it a machine translation of the maintainer's own kernels sitting beside
the originals. It is also a staleness trap: hipify rewrites those files in place on every
build, so they are byte-identical today (verified: a from-clean `setup.py build_ext --inplace`
leaves `git status` clean) but the next source edit dirties tracked files, which either get
committed mismatched or mask a dirty tree from the integrity gate.

Fix: no arch validated 6b18628, so amend it (or `git rm --cached` in a follow-up) down to the
six real files, and add `*.hip`, `*_hip.h`, `*_hip.cuh` to `.gitignore` beside the `*.so` and
`build/` entries it already has. Nothing here is a hand-written `.hip`. Re-check the commit
message afterwards; it already describes the three-file change it should have been.

### The lerp fix itself: correct, no changes needed

Verified independently rather than from the porter's summary.

- `lerp_scalar` (helper_math.h:1246) is defined once, unconditionally, `__device__ __host__`.
  It therefore exists in both compiler passes on every toolchain, which is what the
  `__HIP_DEVICE_COMPILE__`-keyed version could not guarantee, and no standard library declares
  that name, so neither the Linux collision nor the Windows missing-overload failure can recur.
  Strictly stronger than be2217e, not a trade of one OS for the other. Windows re-validation is
  still the evidence, but the argument does not depend on it.
- helper_math.h:1256-1268: the float2/float3/float4 overloads take parameter types `std::lerp`
  does not, so they never participated. Untouched, correctly.
- kernel_utils.cuh:84-85 are the only scalar-lerp call sites in the tree. `git grep lerp` over
  every tracked `.cu`/`.cuh`/`.h`/`.cpp` (excluding generated mirrors) finds no other caller;
  the vector overloads have no callers at all.
- Not keying on `_WIN32`/`_MSC_VER` is right, and is the generalizable part: the axis is which
  standard library is in scope, not which OS.
- README: accurate (`PYTORCH_ROCM_ARCH` is read by torch's `_get_rocm_arch_flags`; setup.py's
  `IS_ROCM` comes from `torch.version.hip`, so the documented command does build for ROCm) and
  it matches the file's own paragraph-per-line style with no hard breaks.
- Standing rules clean: `jargon.py --commits be2217e..6b18628` clean, ASCII only, no em-dash,
  title 52 chars with the `[ROCm]` prefix, Claude named in the body, no noreply trailer.
- Promotion confirmed: `references/fault-classes.md` "Headers, includes and build" states the
  rule generally (pass macro vs name visibility), names the two standard libraries and both
  failure directions, lists the exposed C++20 names, and rejects `_WIN32` as a proxy. Right
  file, right altitude.

### Non-blocking correction to the fix write-up

The claim that the `#if __cplusplus < 202002L` arm (helper_math.h:1250) is dead "on any
platform, Windows included" holds for the ROCm build only. be2217e's Windows failure is itself
the proof: it only occurs if the C++20 branch was taken in the Windows host pass, so hipcc's
clang reports `__cplusplus >= 202002L` there. Under nvcc on Windows, cl.exe reports
`__cplusplus == 199711L` unless `/Zc:__cplusplus` is passed and setup.py does not pass it, so
the arm is live in the nvcc host pass. That is harmless -- the MSVC standard library declares
`lerp` in namespace `std` only, so nothing collides, and the arm restores exactly the
definition the header carried before this series. No code change wanted; the reasoning is what
needed correcting, since "setup.py forces C++20 so `__cplusplus` is 202002" is not true of
MSVC.

### Verified while reviewing, no action

- The C++17 -> C++20 bump in setup.py is required by PyTorch itself, not by ROCm: compiling
  `bindings.cpp` against this torch at `-std=c++17` fails with `torch/all.h:5: #error C++20 or
  later compatible compiler is required to use PyTorch`. It fixes the CUDA build on modern
  torch too, and it is also what exposes the `std::lerp` collision at all (C++17 has no
  `std::lerp`), which means upstream's own CUDA build hits the same conflict the moment they
  bump. Worth saying in the upstream PR body, and it is.
- `sys.platform == "win32"` gates the `/ALTERNATENAME` link arg on OS rather than on vendor, so
  it applies to CUDA/Windows too. Correct as written: the missing `c10::ValueError` ctor export
  is an MSVC/torch defect, not an AMD one, and `/ALTERNATENAME` is inert when the symbol
  resolves.
- `kernels_mcmc.cuh:20` `rsqrt` -> `1 / std::sqrt` is in `init_relocation_coefficients()`,
  which is host code, so no device numerics change.
- No new wavefront assumptions. The `cg::tiled_partition<32>` / `warp.ballot()` /
  `previous_lanes_mask` code is untouched upstream code, tile-relative throughout, and already
  validated on wave64 (gfx90a).

## Port fix 2026-08-08 (linux-gfx1100) -- drop committed hipify output, commit 932a8b7

Addresses the blocking finding in the review above. Head moves 6b18628 -> 932a8b7.

### Amended, not a new commit on top

Checked first: no arch had `validated_sha == 6b18628`. At the time of the fix the
four records were linux-gfx90a and linux-gfx1100 at 98be02d, windows-gfx1101 and
windows-gfx1201 at be2217e. Nothing validated the commit being rewritten, so
amending orphans nothing and every `validated_sha` stays a reachable ancestor; the
regression guard can still classify 98be02d..932a8b7 and be2217e..932a8b7. Had any
arch validated 6b18628, a new commit on top would have been mandatory instead.
Pushed with `--force-with-lease=moat-port:6b18628...`.

### What changed

`git rm --cached` on the 26 hipify-generated files, plus three patterns in the
project's existing `.gitignore` (`*.hip`, `*_hip.h`, `*_hip.cuh`, placed with the
other extension globs beside `*.so`). The tree delta from 6b18628 to 932a8b7 is
exactly those 26 deletions and the `.gitignore` edit; `helper_math.h`,
`kernel_utils.cuh` and `README.md` are byte-identical, so the reviewed and accepted
`lerp_scalar` fix is untouched.

    git diff --name-status 6b18628 932a8b7   # 26 D + M .gitignore, nothing else

Commit footprint: 4 files, +23 -18 (was 29 files, +5903 -18). The branch against
the fork's `main` is now 7 files, +91 -15.

The commit message gained one clause about ignoring the translated files; the rest
already described the three-file change it should always have been.

### Verification (from clean, GPU 0)

```bash
git clean -fdx                                     # removed exactly the 26, nothing else
source /opt/conda/etc/profile.d/conda.sh && conda activate py_3.12
export HIP_VISIBLE_DEVICES=0 PYTORCH_ROCM_ARCH=gfx1100
pip uninstall -y FasterGSCudaBackend
rm -rf build/ *.egg-info FasterGSCudaBackend/_C*.so
pip install -e . --no-build-isolation
```
Build: PASS. All 26 files regenerated by the build and all 26 are ignored.
`git status --porcelain` prints NOTHING afterwards -- no tracked file modified, no
generated file untracked-and-unignored. `llvm-objdump --offloading` on the built
`_C.cpython-312-x86_64-linux-gnu.so` shows 7 bundles, all
`hipv4-amdgcn-amd-amdhsa--gfx1100`. Extension imports on AMD Radeon Pro W7800 and
exposes all 8 entry points (adam_step, add_noise, backward, forward, inference,
pruning_scores, relocation_adjustment, update_3d_filter). Full GPU numerics were
not re-run here: the tree differs from the already-tested 6b18628 only by
`.gitignore`, which the compiler never reads.

`jargon.py --commits be2217e..HEAD`: clean.

### Open item for whoever prepares the upstream PR (CLOSED 2026-08-08 -- see "Port 2026-08-08" below)

`jargon.py --commits origin/main..HEAD` reports one hit that is NOT in this commit:
the base commit 98be02d's message says "Strategy B (torch hipify): ...". That is
in-house vocabulary in upstream-visible text and must not ship. It was left alone
deliberately -- rewording it means rebasing 98be02d and be2217e, which are the
`validated_sha` of all four archs, and the standing rule is not to rewrite a commit
an arch has validated. The sanctioned fix is the optional pre-PR squash: collapse
`moat-port` to a single commit with a clean message, then
`moatlib.py squash-carry-forward`. Re-run `jargon.py --commits origin/main..HEAD`
before opening upstream, not just the range of the newest commit -- scoping the
check to the last commit is how this survived a review.

### Gotcha #8

Torch's build-time hipify writes its output as sibling files IN THE SOURCE TREE,
so a `git add -A` after a build commits a
machine translation of the project's own kernels. Worse, because hipify rewrites
them in place, a tracked mirror looks clean on a from-clean build and only dirties
the tree on the NEXT source edit -- which is exactly when the integrity gate is
supposed to be trustworthy. Gitignore the artifacts before the first commit, and
verify with `git clean -fdx` + build + an EMPTY `git status --porcelain`;
checking only "no tracked file modified" passes even when the artifacts are
tracked. `*.hip`, `*_hip.h`, `*_hip.cuh` is the whole list HERE only because no
path in this project contains `cuda`/`CUDA`/`THC`: `get_hip_file_path` appends
`_hip` only when its `cuda`->`hip` rewrite changes neither the directory nor the
filename, and otherwise renames (`src/cuda/foo.cuh` -> `src/hip/foo.cuh`,
`cuda_utils.cuh` -> `hip_utils.cuh`). Promoted to the `cuda-to-rocm` skill
(references/strategy-b-torch.md, "Never commit the hipified mirror"), with the
rename cases tabulated there.

## Review 2026-08-08 (re-review of 932a8b7, linux-gfx1100)

Focused re-review of the fix for the blocking finding above. The accepted content
(`lerp_scalar`, README, the three ROCm guards) was confirmed byte-identical and is not
re-litigated.

### Confirmed

- `git diff --name-status 6b18628 932a8b7` is exactly 26 `D` plus `M .gitignore`. Commit
  932a8b7 is 4 files, +23 -18; `origin/main...HEAD` is 7 files, +91 -15. Both numbers as
  claimed. No `*.hip` / `*_hip.*` path is tracked anywhere in the branch.
- **Amend safety.** No arch had `validated_sha == 6b18628`: linux-gfx90a and linux-gfx1100
  at 98be02d, windows-gfx1101 and windows-gfx1201 at be2217e. `git merge-base --is-ancestor`
  puts both of those shas under 932a8b7, so every `validated_sha` is still reachable and the
  regression guard can still classify. 6b18628 is orphaned and nothing pointed at it. The
  amend was legitimate.
- **The ignore set is exact, not over-broad.** `git clean -fdxn` on a built tree lists 27
  paths: the 26 hipify outputs plus `_C.cpython-312-x86_64-linux-gnu.so`, which upstream's
  own `*.so` already covered. Counts line up with the sources: 9 `.cu` -> 9 `.hip`,
  7 `.cuh` -> 7 `_hip.cuh`, 10 of the 17 `.h` -> 10 `_hip.h`. No tracked path contains
  `cuda`/`CUDA`/`THC` (case-sensitive), so `get_hip_file_path` appends `_hip` for every file
  here rather than renaming, and the three patterns cover the whole generated set.
- **The stronger verification holds now, independently.** The tree has been built (the
  regenerated `.hip`/`_hip.*` files and the `.so` are on disk) and `git status --porcelain`
  prints nothing. That is the empty-status check, not the weaker "no tracked file modified"
  that a tracked mirror also passes.
- Commit hygiene on 932a8b7: `[ROCm]` prefix, 52-char title, Claude named, no
  `Co-Authored-By` / noreply trailer, ASCII only, no em-dash, Test Plan with literal
  commands. `jargon.py --diff origin/main...HEAD` clean.
- The `__cplusplus < 202002L` correction now reads correctly (dead on the ROCm build; live
  in the nvcc host pass on Windows because setup.py does not pass `/Zc:__cplusplus`).

### Blocking: the deferred jargon hit has no mechanism behind it, and its window is closing

The verdict to not rebase 98be02d today was right in isolation, but the premise it rests on
is no longer true, and the recorded handoff points at a moment where the fix is no longer
free.

**Nothing mechanical will ever catch it.** `utils/upstream.py:494-499` (`publish_blockers`)
and `utils/upstream.py:429-433` (`open_review_pr`) run `jargon.scan_text` over the PR
**title and body only**. No gate anywhere scans the commit range, and nothing on the publish
path reads notes.md. So "Strategy B (torch hipify)" in 98be02d's message ships upstream
silently. This is not a note-and-move-on item; it is a standing-rule violation with no
backstop.

**Rewriting those commits is not the cost it was.** `moatlib.py pr-ready` reports all four
archs blocking: head is 932a8b7 and every `validated_sha` is 98be02d or be2217e. The delta
spans the Windows link fix and the `lerp_scalar` rename, which `advance_head` will not
classify as arch-independent-inert, so all four archs must revalidate at head regardless of
what happens to the history. Rewriting 98be02d and be2217e right now therefore forfeits no
validation that is not already forfeit -- the standing rule protects a `validated_sha` that
is still load-bearing, and neither of these is.

**The recorded plan names the wrong moment.** The note hands the job to "whoever prepares
the upstream PR", i.e. after approval. By then the review PR (AMD-Ecosystem#1, currently at
932a8b7 with no approval on it, only a COMMENTED review) has been approved against a
specific commit, and `moatlib.approval_currency` (utils/moatlib.py:813-816) refuses with
`stale-commits` the moment the tip differs from the approved sha. A squash after approval
invalidates the approval and sends it back to the person who gave it.
`squash_carry_forward` also must not run before revalidation: it advances every `completed`
arch to the new sha on tree-identity alone, which today would falsely certify the
`lerp_scalar` fix as validated on gfx90a and both Windows archs.

Required, before the validator runs: remove the in-house vocabulary from the branch's commit
messages. How is open -- squash the three commits into one, or reword 98be02d alone and
replay be2217e -- but do it now, while no arch is validated at head and no approval exists.
Then `python3 utils/jargon.py --commits origin/main..HEAD -C projects/faster-gaussian-splatting/src`
must be clean over the whole branch, and the validator validates the final sha once. Update
the "Open item" section to record what was done instead of what to do later.

### Also required

- `.claude/skills/cuda-to-rocm/references/strategy-b-torch.md:12` states the naming rule as
  `.h`/`.cuh` -> `_hip.h`/`_hip.cuh`. That is only the case this project hit.
  `get_hip_file_path` appends `_hip` **only when the cuda->hip substring rewrite leaves both
  the directory and the filename unchanged**; otherwise it renames, so `src/cuda/foo.cuh`
  becomes `src/hip/foo.cuh` and `cuda_utils.cuh` becomes `hip_utils.cuh` -- neither matched
  by any of the three patterns. `cuda/` directories and `cuda`-prefixed filenames are common
  in CUDA projects, so a porter who copies the three lines into such a project and skips the
  verification step gets a silently incomplete ignore list. Add the condition to that
  paragraph. The rest of the section is the right file and the right altitude.
- The meta-lesson (scoping the jargon check to the newest commit is how this survived a
  review) is recorded only in this project's notes, which is where it will die.
  `.claude/skills/pr-review/review-checklist.md:41` and `.claude/agents/validator.md:22`
  both already say `--commits <base>..HEAD`; the porter, the prior reviewer and the validator
  all read `<base>` as the previous head. Make it explicit in the pr-review checklist -- the
  base is the fork's default branch, the whole branch, never the previous head -- since that
  checklist is the one a reviewer actually runs.

### Verdict

Changes requested. The artifact fix itself is correct and complete; what blocks is the
jargon item, which is free to fix today and stops being free once validation or approval
lands on this branch.

## Port 2026-08-08 (history rewrite, linux-gfx1100)

Addresses the blocking finding of the re-review above: in-house vocabulary in the
branch's commit messages, which nothing on the publish path would have caught
(`upstream.py` scans the PR title and body only, never the commit range).

**What was done.** Squashed the three commits (98be02d, be2217e, 932a8b7) into one:
`git reset --soft 7bc0593` (the merge base with `origin/main`) followed by a single
commit, so the index -- and therefore the tree -- was never touched. New sha
`1b3716140ae6c6e01133d6aba8ad2ca380a9800c`, pushed with
`--force-with-lease=moat-port:932a8b7...`.

Squash rather than reword-and-replay because the second and third commits are fix-ups
of the first that never existed upstream, and 932a8b7's message narrated that internal
history ("Previous attempts keyed the definition on __CUDA_ARCH__ ..."), which reads as
a reference to nothing once the branch is a single commit. Squashing also removed
be2217e's model-name credit and gave the Windows link fix a Test Plan it lacked.

**Verification.**

```
git diff --stat 932a8b7 HEAD          # empty: tree identical, only history changed
python3 utils/jargon.py --commits origin/main..moat-port -C projects/faster-gaussian-splatting/src   # clean
python3 utils/jargon.py --diff origin/main...moat-port -C projects/faster-gaussian-splatting/src     # clean
git status --porcelain                # empty (built tree, artifacts ignored)
```

The whole-branch range is the one that matters: `origin/main..`, not the previously
reviewed head. GPU numerics were NOT re-run and did not need to be -- the tree is
byte-identical to 932a8b7, so the 16/16 gfx1100 result recorded above stands unchanged.

**Consequence for validation.** All four archs were already going to revalidate at head:
their `validated_sha` was 98be02d or be2217e, and the delta to head spans the Windows
link fix and the `lerp_scalar` rename, which `advance_head` will not classify as
arch-independent-inert. The rewrite therefore forfeited no validation that was not
already forfeit. The old shas are now unreachable, so `_classify_safe` returns None and
every arch falls to the safe default, which is the intended outcome. Do NOT run
`squash-carry-forward` here: it certifies on tree-identity alone and would falsely mark
the `lerp_scalar` fix validated on gfx90a and the two Windows archs.

**Skill correction shipped with this.** `references/strategy-b-torch.md` stated the
hipify output naming as a plain `_hip` suffix. `get_hip_file_path` appends `_hip` only
when its `cuda`->`hip` / `CUDA`->`HIP` / `THC`->`THH` rewrite leaves BOTH the directory
and the filename unchanged; otherwise it renames, so `src/cuda/kernel.cuh` becomes
`src/hip/kernel.cuh` and `cuda_utils.cuh` becomes `hip_utils.cuh`. The section now
tabulates both behaviours and tells the porter to derive the extra ignore entries from
the project's own paths, with the empty-`git status` check after `git clean -fdx` kept
as the thing that actually catches a rename nobody predicted. The pr-review checklist
and validator agent now state that the jargon `<base>` is the fork's default branch,
never the previously reviewed head -- scoping that check to the newest commit is how
this hit survived a review.

## Review 2026-08-08 (re-review of 1b37161 after the history rewrite, linux-gfx1100)

Narrow re-review: the round changed history only. The accepted substance (`lerp_scalar`,
README, hipify-artifact cleanup) is not re-litigated.

### Confirmed

- **The tree is unchanged, independently verified.** `git rev-parse 932a8b7^{tree}` and
  `git rev-parse HEAD^{tree}` are both `47d40ae3d821b880eba1248117f96eaff36d1851`, and
  `git diff --exit-code 932a8b7 HEAD` exits 0. Identical tree objects are a stronger
  statement than an empty diff (no mode, no rename, no submodule delta can hide in one),
  so not re-running the numerics was correct: a byte-identical tree compiled by the same
  toolchain produces the same code object, and the recorded 16/16 gfx1100 result carries.
- **The rewrite was safe.** The branch forked at `7bc0593`, so `git reset --soft 7bc0593`
  landed on the same base it already had rather than moving it. No arch had
  `validated_sha == 932a8b7`; all four were at `98be02d` / `be2217e`, already stale
  against head, and the delta to head is functional, so all four owed a revalidation
  either way and the rewrite forfeited nothing. `origin/moat-port` and local `HEAD` both
  read `1b37161`; the force-with-lease landed.
- **`squash-carry-forward` was not run.** status.json still carries the old
  `validated_sha` values and no `carry_forward` block on any platform. Correct: on
  tree-identity alone it would have certified the `lerp_scalar` fix as validated on
  gfx90a and both Windows archs, which never ran it.
- **Jargon is clean over the whole branch.** `jargon.py --commits origin/main..moat-port`
  and `--diff origin/main...moat-port` both report clean.
- **Commit hygiene.** Title 39 chars with the `[ROCm]` prefix, Claude named, no
  `Co-Authored-By` / noreply trailer, ASCII only, no em-dash, Test Plan with literal
  commands in fenced blocks, no in-house vocabulary, no branch-internal narration, no
  AMD-internal account references.
- **The wavefront claim in the commit message is right.** Checked against the ROCm 7.2
  headers rather than taken on trust: `thread_block_tile_base::ballot`
  (`amd_hip_cooperative_groups.h:868`) builds a tile mask from
  `(thread_rank() % warpSize) / numThreads` and passes it through
  `internal::helper::adjust_mask` (`hip_cooperative_groups_helper.h:113`), which COMPACTS
  the wave-relative mask down to tile-relative bits. So on wave64 a `tiled_partition<32>`
  ballot still returns a 32-bit tile-relative mask; storing it in a `uint`
  (kernels_forward.cuh:283), `__popc`-ing it, `__fns(mask, 0, n+1)`
  (kernels_forward.cuh:295, and HIP's `__fns` at `amd_device_functions.h:149` takes a
  32-bit mask) and `previous_lanes_mask = (1 << lane_idx) - 1` are all correct at both
  widths. `meta_group_rank()` is parent-relative, so `warp_start = warp_idx * 32` indexes
  the block-sized shared arrays correctly on wave64 too. No hardcoded-32 fault.
- **The .gitignore set is complete, reproduced from scratch.** Copied the tree to a
  scratch dir and ran the hipify pass under a ROCm torch: 26 generated files, every one
  matched by `*.hip` / `*_hip.h` / `*_hip.cuh`, and `git status --porcelain` prints
  nothing. `bindings.cpp` produces no mirror at all (hipify changes nothing in it, so
  `preprocess` returns `[skipped, no changes]` and writes no file), which is why the
  absence of a `*_hip.cpp` pattern is not a gap here.

### Blocking: the branch is based on pre-fix upstream code in the function it edits

`moat-port` forked at `7bc0593` and is 2 commits behind the fork's `main`, which is
byte-identical to upstream `nerficg-project/faster-gaussian-splatting@ae2bf80` (checked
via `gh api`). One of those two commits is not incidental:

    44a13d1  2026-07-11  Fix bug in tile-based culling logic

It changes `will_primitive_contribute` in
`FasterGSCudaBackend/FasterGSCudaBackend/rasterization/include/kernel_utils.cuh` -- the
same function, the same file, ten lines above the port's only kernel edit at
`kernel_utils.cuh:84-85`. Upstream turned `x_min_diff > 0.0f` into `>= 0.0f` (and the
same for `y_min_diff`) because a splat whose 2d mean lands bit-exactly on the pixel
centre at a tile's left or upper boundary was being culled from that tile.

The hunks do not textually collide, so `git merge-tree` reports zero conflicts and
`git diff origin/main...HEAD` (merge-base relative) shows nothing wrong. That is exactly
why three reviews have walked past it. The check that surfaces it is
`git rev-list --count moat-port..origin/main`.

Why it blocks now rather than later:

- The validation this port rests on was measured against the OLD culling predicate. The
  commit message's Test Plan specifically claims "a 20000-Gaussian spread scene that
  drives the tile boundary path where lerp_scalar is called" -- the tile boundary path is
  precisely what 44a13d1 changed, so the one test named as covering that path exercises
  semantics that no longer exist upstream. The bit-exact-repeatability and
  four-decimal cross-arch claims are on the same footing.
- Rebasing changes head_sha. Do it now and it costs nothing, because no arch is validated
  at head and no approval exists. Do it after the validator runs and all four archs
  revalidate a second time; do it after approval and `approval_currency` refuses with
  `stale-commits`. This is the same window argument that forced the squash last round, and
  it is open for the same reason.

Required: rebase `moat-port` onto `origin/main` (`ae2bf80`) before the validator runs,
confirm `git rev-list --count moat-port..origin/main` is 0, re-check both `jargon.py`
forms, and let the validator validate the rebased sha once.

While the commit is being touched anyway, one wording fix: the message opens with
"PyTorch's build system translates the .cu and .cuh sources to HIP as part of the build".
It also translates plain `.h` headers -- 10 of the 17 in this tree -- which the same
message's own `.gitignore` paragraph acknowledges with `*_hip.h`. "the .cu, .cuh and .h
sources" removes the inconsistency.

### Also required, but as a PR against moat main, not on this branch

`references/strategy-b-torch.md`, `references/fault-classes.md`,
`.claude/skills/pr-review/review-checklist.md` and `.claude/agents/validator.md` are
global files carrying lessons every agent needs, and on `port/faster-gaussian-splatting`
they are stranded until this port merges. They belong in a PR off `origin/main`.

The rewritten hipify naming rule in `strategy-b-torch.md` was checked line by line against
`torch/utils/hipify/hipify_python.get_hip_file_path` (torch 2.14.0a0). The stated
condition -- `_hip` is appended only when the `cuda`->`hip` / `CUDA`->`HIP` / `THC`->`THH`
rewrite leaves both the directory and the full filename unchanged -- is exactly the source
(`if is_pytorch_extension and dirpath == orig_dirpath and (root + ext) == orig_filename`),
and all six table rows reproduce. Three corrections to fold into that PR:

- `strategy-b-torch.md:14` and `:35`. The rewrite is a plain substring `replace` over the
  whole dirpath string, not a match on directory components, so `src/cuda_kernels/foo.cuh`
  becomes `src/hip_kernels/foo.cuh`. The derivation at :35 says "a source directory named
  `cuda`/`CUDA`", which reads as exact-match and under-covers that case -- the same class
  of incomplete ignore list the section exists to prevent. Say "a directory component
  CONTAINING `cuda`/`CUDA`/`THC`".
- `strategy-b-torch.md:14-21`. A mirror is written only when hipify actually CHANGES the
  file's content. `preprocess_file_and_save_result` returns `[skipped, no changes]` and
  writes nothing when the output is identical and the dirpath did not move
  (`hipify_python.py:966-974`), so a source hipify leaves alone produces no mirror at all.
  That is why this tree's 17 `.h` files yielded only 10 `_hip.h`, and why `bindings.cpp`
  yielded nothing. As written the table reads as unconditional, which over-predicts the
  ignore list -- harmless, but it also hides the reason the counts never line up.
- `strategy-b-torch.md:27`. The line counts are wrong. `git diff --numstat 7bc0593
  6b18628` gives 26 generated files at +5883 and 6 real files at +88/-15, total +5971.
  The correct sentence is "26 such files, 5,883 of 5,971 added lines, for an 88-line
  port".

### Verdict

Changes requested. The history rewrite itself is clean and complete -- tree identical,
jargon gone, no validation forfeited, `squash-carry-forward` correctly left alone. What
blocks is that the branch is not based on the code it will be merged into, in the one
function it edits, and the cost of fixing that only goes up from here.

## Port fix 2026-08-08 (linux-gfx1100) -- rebase onto fork main, commit b0d21d5

Addresses the blocking finding of the re-review above. Head moves
1b37161 -> b0d21d5 (`--force-with-lease=moat-port:1b37161`, no bare force).
No arch had `validated_sha == 1b37161` (all four were at 98be02d / be2217e,
already stale), so the rewrite forfeited nothing that was not already forfeit.

### The rebase

`git rebase origin/main moat-port` applied cleanly, no conflict. Afterwards
`git rev-list --count moat-port..origin/main` is 0, and the branch now sits on
ae2bf80, which is byte-identical to upstream nerficg-project@ae2bf80.

The two commits picked up:

- `44a13d1` "Fix bug in tile-based culling logic" -- rewrites
  `will_primitive_contribute` in `rasterization/include/kernel_utils.cuh`,
  turning `x_min_diff > 0.0f` into `>= 0.0f` and the same for `y_min_diff`, so a
  splat whose 2d mean lands bit-exactly on the pixel centre at a tile's left or
  upper boundary is no longer culled from that tile.
- `ae2bf80` "Allow disabling diffuse/specular color during rendering" -- Python
  only (Model.py, Renderer.py, utils.py, fastergs_garden.yaml). No CUDA source,
  so it cannot interact with the port.

### The rename and the upstream boundary change coexist

Both edits are in the same function and both survived, at their own lines:

    72:  const float x_min_diff = rect_min.x - mean.x;
    73:  const float x_left = static_cast<float>(x_min_diff >= 0.0f);   <- upstream 44a13d1
    ...
    84:      lerp_scalar(rect_max.x, rect_min.x, x_left),               <- port
    85:      lerp_scalar(rect_max.y, rect_min.y, y_above)               <- port

`grep -rn lerp` over the tree (excluding the hipify mirrors and helper_math.h
itself) returns exactly those two lines, so every scalar-lerp call site in the
new upstream code is renamed and none was missed. The float2/float3/float4
`lerp` overloads are untouched, as before. `git diff --stat origin/main..HEAD`
is the same 7 files / +91 / -15 as before the rebase.

### GPU re-run, before versus after (linux-gfx1100, HIP_VISIBLE_DEVICES=0)

The rebase changes the tree, so the earlier 16/16 no longer carried. Rebuilt
from clean and re-ran; then, to measure the upstream semantic change directly,
built 1b37161 (pre-rebase) from clean with the same toolchain and compared the
output tensors bit for bit against the rebased build.

```bash
source /opt/conda/etc/profile.d/conda.sh && conda activate py_3.12
export HIP_VISIBLE_DEVICES=0 PYTORCH_ROCM_ARCH=gfx1100
rm -rf FasterGSCudaBackend/build FasterGSCudaBackend/FasterGSCudaBackend/_C*.so
pip install -e projects/faster-gaussian-splatting/src/FasterGSCudaBackend --no-build-isolation
PYTHONPATH=.../src/FasterGSCudaBackend python agent_space/fgs_test.py
```

Build: PASS from clean, AMD Radeon Pro W7800 48GB (gfx1100), torch
2.14.0a0+gitb81488e (hip 7.2.53211).
Tests: **16/16 PASS**, same 16 cases as the pre-rebase run (Gaussian-count
sweep 10..10000 at 256x256; 128x128 / 256x256 / 512x512 / 800x600 at n=500;
SH bases 1/4/8/16; the 20000-Gaussian spread scene at 800x600 sh=16; bit-exact
determinism across two runs). All outputs finite, correctly shaped, in [0,1].

Bit-for-bit before/after over 13 rendered scenes:

| scene | before (1b37161) vs after (b0d21d5) |
| --- | --- |
| 12 of 13 scenes | bit-identical |
| n=20000, 800x600, sh=16 (tile-overlap) | 30 differing pixels of 480,000, max abs delta 1.19e-07 (1 ULP), 3 tiles touched, frame mean unchanged at 0.6414862 to 7 digits |

That single difference is the upstream fix doing exactly what it says. The
differing pixels cluster at y=587..590, x=625..629, i.e. against the tile
boundaries at multiples of 16 (592 = 37*16, 624 = 39*16): a splat sitting on a
boundary that the old `>` predicate culled from the neighbouring tile now
contributes to it, worth one ULP in 30 pixels. It also confirms the rebased
binary really carries 44a13d1 rather than the port's old base. Every other
scene is bit-identical, so the rebase changed nothing about the port's own
numerics.

### Commit message

Reworded the opening paragraph: "translates the .cu and .cuh sources" became
"translates the .cu, .cuh and .h sources", since 10 of this tree's 17 plain `.h`
headers get a `_hip.h` mirror, which the same message's `.gitignore` paragraph
already conceded. Nothing else in the message changed. `jargon.py --commits
origin/main..moat-port` and `--diff origin/main...moat-port` are both clean;
title 39 chars, ASCII only, no em-dash, no `Co-Authored-By` trailer.

### Skill corrections shipped with this (staying on this branch)

Three factual errors the reviewer found in the hipify naming rule are fixed in
`references/strategy-b-torch.md`: the directory rewrite is a substring `replace`
over the whole dirpath, not a path-component match (so `src/cuda_kernels/`
becomes `src/hip_kernels/`, now its own table row); a mirror is written only
when hipify actually CHANGES the content (`hipify_python.py:966-974` returns
`[skipped, no changes]` otherwise), which is why 17 `.h` yielded 10 `_hip.h` and
`bindings.cpp` yielded nothing; and the line counts are now the measured
5,883 of 5,971. The pr-review checklist gains the check this round came from:
a port branch can be behind its fork's default branch in a way no diff reveals,
because `git diff origin/main...HEAD` is merge-base relative and
`git merge-tree` sees no conflict when the hunks do not collide, so
`git rev-list --count moat-port..origin/main` is the check.

These global files stay on `port/faster-gaussian-splatting` rather than going to
main in their own PR: they reach main when this project's own MOAT PR merges,
which is after a reviewer has vetted them. This round is the argument for that
ordering -- three factual errors in the hipify rule would have shipped to every
agent had the file gone to main before review.

## Review 2026-08-08 (reviewer) -- b0d21d5, rebased onto ae2bf80

Changes requested. **The port code is clean and I found nothing wrong with it.**
Everything blocking is in the global `.claude/` payload this branch publishes to every
agent, which the checklist makes the reviewer the sole gate for. Four fixes, all small.

### Verified clean, no action needed

- **Coexistence (the thing this round existed to prevent).** Upstream's `>=` survives at
  `kernel_utils.cuh:73` and `:78`; the port's renames are at `:84` and `:85`. `git grep -n
  lerp` over all tracked files returns exactly those two call sites plus the definitions in
  `helper_math.h` -- no scalar-lerp call site in the rewritten `will_primitive_contribute`
  was missed, and there are no other scalar `lerp` calls anywhere in the tree. The
  float2/3/4 overloads have no callers at all and are correctly left untouched.
- **The numerical delta is upstream's, and the proof is stronger than the one argued.**
  `git diff 1b37161 b0d21d5` over `*.cu *.cuh *.h *.cpp` is exactly upstream's two-character
  `>` -> `>=` change and nothing else; the `lerp_scalar` lines are byte-identical across both
  heads. Since `lerp_scalar`'s body (`a + t*(b-a)`) is character-for-character the old
  `lerp`'s, the rename cannot move a bit, so the 30-pixel delta is attributable to `44a13d1`
  by construction, independent of any pixel-position reasoning. The clustering argument is
  sound corroboration but is the weaker leg: `tile_width`/`tile_height` are 16
  (`rasterization_config.h:53-54`), and the mechanism holds (for a mean bit-exactly on a
  tile's left boundary but outside it in y, the old predicate put `closest_corner.x` at
  `rect_max.x`, a spurious 15px, inflating the power and culling; the new one puts it at
  `rect_min.x`, so the splat contributes). 1 ULP is the expected magnitude, not a suspicious
  one: a splat that sits on the culling threshold contributes epsilon by definition. 16/16
  PASS plus this delta is the right conclusion.
- **`fault-classes.md` lerp/std-collision entry is correct.** Checked against the source, not
  the summary: `/usr/include/c++/13/math.h:183` is `using std::lerp;` inside `#if __cplusplus
  > 201703L` (line 182), and `std::lerp(float,float,float)` is `cmath:3642`. The
  pass-macro-vs-visibility distinction is right and the entry is worth publishing as written.
- **`strategy-b-torch.md` naming rule.** All 7 table rows reproduce exactly by calling
  `get_hip_file_path(..., is_pytorch_extension=True)` on torch 2.14.0a0. The `_hip` condition
  is literally `if is_pytorch_extension and dirpath == orig_dirpath and (root + ext) ==
  orig_filename` (`hipify_python.py:611`). The substring-vs-component correction is right and
  valuable: the code is `dirpath.replace('cuda','hip')` (`:600`) while torch's OWN comment
  three lines up says "If there is a directory component named cuda", so the doc is correcting
  torch's comment, not just restating it. Confirmed `src/my_cuda/foo.cuh -> src/my_hip/foo.cuh`.
- **Line counts exact.** 26 generated files, 5883 of 5971 added, 88-line port. Reproduced.
- **Commit message, jargon, hygiene.** Title 39 chars with `[ROCm]`; Claude named; no
  `Co-Authored-By`; Test Plan with fenced literal commands; ASCII only (zero codepoints >127);
  no em-dash; ROCm/HIP used correctly throughout; opening reads "translates the .cu, .cuh and
  .h sources"; no AMD-internal account references (only public product names); prose paragraphs
  with a stated read order rather than a bullet list. `jargon.py --commits origin/main..HEAD`
  and `--diff origin/main...HEAD` both clean. Fork tree clean, `porting` null, `head_sha`
  b0d21d5.

### Blocking 1: the new section-8 command does not run

`.claude/skills/pr-review/review-checklist.md:44-45`

    git rev-list --count moat-port..origin/main -C projects/<name>/src

`-C` is a git GLOBAL option and must precede the subcommand. As written it runs in the MOAT
repo, which has no `moat-port` ref, and dies:

    fatal: ambiguous argument 'moat-port..origin/main': unknown revision or path not in the working tree.

Correct form, which returns 0 here:

    git -C projects/<name>/src rev-list --count moat-port..origin/main

This is the exact failure the checklist's own item 9 warns about ("check that any code block
in it is the FIXED form"). The check's entire justification is that no diff reveals the
problem, so a reviewer who copies the command, gets a fatal, and moves on is left with no
check at all.

### Blocking 2: the same check hardcodes `origin/main`

`.claude/skills/pr-review/review-checklist.md:45`

The prose says "the fork's default branch" but the command says `origin/main`.
`fork_default_branch` is not `main` for 19 of the 50 projects on the trunk: 16 `master`, plus
`develop`, `dev`, and `v0` (and `features`, `AdaLovelace` on port branches). On any of those
the command fails, or -- worse, in a fork that carries both refs -- returns a plausible wrong
number. Write `origin/<fork_default_branch>` and say to read it from status.json.

### Blocking 3: item 4 is only half benign, and the other half conflicts with main

The porter's claim is correct for the three files it names. `strategy-a-cmake.md` and
`validation.md` are not touched by this branch at all (they do not appear in `git diff
origin/main...HEAD -- .claude/`), so the two-dot deletions there are purely main-ahead and a
three-way merge takes main's side cleanly; `fault-classes.md` is touched but auto-merges.

But the claim does not cover the two files that do conflict. `git merge-tree --write-tree
--messages origin/main HEAD` reports:

    CONFLICT (content): Merge conflict in .claude/agents/validator.md
    CONFLICT (content): Merge conflict in .claude/skills/pr-review/review-checklist.md

Both conflicts are the same lesson landed twice. Main's `c0cd6cb` ("Scope the jargon check to
the whole branch, not the newest commit (#12)") already carries it, in a better form: it adds
`jargon.py --port <name>`, which derives the range from the project record so the caller
cannot mis-scope it, and main's `utils/jargon.py:135` has that flag while this branch's does
not. This branch instead documents the older `--commits`/`--diff` form and says `<base>` must
be the fork default branch -- the same fix, stated as a caller discipline that `--port`
removes the need for.

Resolved toward the branch, that merge reverts main's `--port` guidance while main's tool
still has `--port`, leaving the docs pointing at the more error-prone form. Resolved toward
main it is a no-op. Either way a human has to resolve it, on a file where both sides look
deliberate.

Fix: drop this branch's `review-checklist.md` section-7 edit and the `validator.md:22` edit
entirely. Main already has that lesson. Keep only the section-8 addition, which is genuinely
new -- main has no behind-the-default-branch check (`grep -n 'rev-list\|behind\|merge-base'`
on main's checklist finds nothing relevant). That reduces this branch's `.claude/` payload to
three non-conflicting files.

### Blocking 4: strategy-b-torch.md names the wrong function

`.claude/skills/cuda-to-rocm/references/strategy-b-torch.md` (the new no-changes paragraph):

> `preprocess_file_and_save_result` returns `[skipped, no changes]` and writes no file ...
> (`hipify_python.py:966-974`)

The line range is exactly right -- 966 is the `if`, 974 the `return`, and the condition is
precisely content-identical AND dirpath-unmoved (`orig_output_source == output_source and
os.path.dirname(fin_path) == os.path.dirname(fout_path)`). The function is wrong:
966-974 is inside `preprocessor()` (817-1003). `preprocess_file_and_save_result()` is 197-219
and only calls it and prints the status. Line numbers drift between torch versions and
function names do not, so the wrong name is the more durable error in a doc whose value is
that the next agent can re-check it. Say `preprocessor()`.

The paragraph's substance is otherwise confirmed, including the `bindings.cpp` case:
`get_hip_file_path('src/bindings.cpp')` does return `src/bindings_hip.cpp`, so the path
function predicts a mirror and the content-unchanged skip is indeed the only reason none
appears -- exactly the point the paragraph makes.

### Not re-litigated

The `lerp_scalar` fix and its Windows safety argument, the hipify-artifact cleanup, and the
squashed commit message were accepted in prior rounds and are unchanged here.

## Porter 2026-08-08 (linux-gfx1100) -- payload fixes only, fork untouched

All four review items were in the global `.claude/` payload this branch publishes. The fork
was not touched: `projects/faster-gaussian-splatting/src` stayed clean at `b0d21d5`, no
rebuild and no re-run, so the 16/16 result and every `validated_sha` stand.

### The two merge conflicts with main, resolved by dropping the duplicate

Main's `c0cd6cb` had already landed this branch's jargon-scoping lesson, in the better form:
a `jargon.py --port <name>` flag that derives the range from the project record, so the caller
cannot mis-scope it. This branch's copy of `utils/jargon.py` predates that flag, so merging
this branch's doc wording would have reverted main's `--port` guidance while main's tool still
supported it. Dropped both duplicate edits -- the `review-checklist.md` section-7 rewrite and
`validator.md:22` -- by restoring main's version of each file, keeping only the section-8
addition, which main has nothing equivalent to.

    $ git merge-tree --write-tree --messages origin/main HEAD
    Auto-merging .claude/skills/cuda-to-rocm/references/fault-classes.md
    Auto-merging .claude/skills/pr-review/review-checklist.md

No CONFLICT lines. The `.claude/` payload is now three files: `fault-classes.md`,
`strategy-b-torch.md`, `review-checklist.md`.

One conflict came back afterwards, in `README.md`, and it is a different animal. The pre-push
gate refused the push with "README table is stale": GPU_IPC and Quest changed state on their
own branches while this branch's copy of the generated board was frozen, so `gen_readme.py`
had to run before anything could be pushed. Main's board was generated from the older state,
so both sides now differ from the merge base. `check.py:gate_readme` says this outright -- with
every ref visible, "any push to any port branch stales the trunk's table" -- so a board
conflict between a long-lived port branch and main is structural, not a defect, and it is
resolved by taking either side and re-running `python3 utils/gen_readme.py`. It is also likely
to evaporate on its own: main's board is stale right now too, and the next push to main
regenerates it from the same state this branch just did. What matters is that the two conflicts
the review was about are gone; no generated file can make a doc contradict its own tool.

### The section-8 check now runs, and reads the default branch from the record

`-C` is a git global option, so the reviewed form died with `fatal: ambiguous argument
'moat-port..origin/main'`. It also hardcoded `main`, which is wrong for 19 of the 50 trunk
projects. Both fixed in one line, verified verbatim from the MOAT repo root:

    $ git -C projects/faster-gaussian-splatting/src rev-list --count moat-port..origin/$(python3 -c "import json;print(json.load(open('projects/faster-gaussian-splatting/status.json'))['fork_default_branch'])")
    0

The checklist carries it with `<name>` in both places. Reading `fork_default_branch` rather
than assuming `main` matters most in a fork that carries both refs, where a hardcoded
`origin/main` returns a plausible wrong number instead of failing loudly.

### strategy-b-torch.md attribution corrected

The `[skipped, no changes]` early return is in `hipify_python.preprocessor` (817-1003 on torch
2.14.0a0), not in `preprocess_file_and_save_result` (197-219), which only calls it and prints
the status. The doc now names `preprocessor` and drops the line range entirely: line numbers
drift between torch versions and function names do not, which is the whole point of a citation
the next agent is expected to re-check. Verified with `inspect.getsourcelines` on the
installed torch. Nothing else in that section changed -- the 7 table rows, the `_hip`
condition and the line counts were all confirmed correct by the reviewer.

### For whoever opens the upstream PR: the numerical delta, stated by construction

The 30-pixel/1-ULP delta between `1b37161` and `b0d21d5` is upstream's, and the argument for
that does not depend on where the pixels landed. `git diff 1b37161 b0d21d5 -- '*.cu' '*.cuh'
'*.h' '*.cpp'` is upstream's two-character `>` to `>=` and nothing else, and `lerp_scalar`'s
body is character-for-character the old `lerp`'s (`a + t*(b-a)`), so the rename cannot move a
bit. The delta is therefore attributable to `44a13d1` by construction. Lead with that; the
tile-boundary clustering is corroboration, not the proof. And 1 ULP is the expected magnitude
rather than a suspicious one: a splat sitting on the culling threshold contributes epsilon by
definition, so a predicate change at the threshold can only ever move the result by epsilon.

## Review 2026-08-08 (reviewer) -- payload confirmation round, changes-requested

Narrow round: the fork was not touched (`head_sha` b0d21d5, `git -C .../src status --porcelain`
empty, branch `moat-port`, `porting` null). Port code, rebase and the numerical evidence were
all confirmed in the previous round and were not re-reviewed. Jargon is clean over the whole
branch (`--commits origin/main..HEAD` and `--diff origin/main...HEAD` against the fork clone,
both `jargon: clean`).

Three of the four fixes land correctly and are not restated here. What follows is what still
needs doing.

### `jargon.py --port` is now instructed on a branch whose tool does not have it

`.claude/agents/validator.md:22` and `.claude/skills/pr-review/review-checklist.md:41` were
restored from main's tip, and both now say to run `python3 utils/jargon.py --port <name>`. This
branch carries `utils/jargon.py` at `a2bac89`, which is main's version from before `c0cd6cb`:

    $ python3 utils/jargon.py --port faster-gaussian-splatting
    usage: jargon.py [-h] [--commits RANGE] [--diff RANGE] [-C REPO] [paths ...]
    jargon.py: error: unrecognized arguments: --port
    exit=2

`c0cd6cb` ("Scope the jargon check to the whole branch, not the newest commit") added the flag
and is not in this branch's ancestry. `check.py:gate_jargon` only validates that
`config/jargon.toml` compiles, so no pre-push gate catches this; it fails only when an agent
runs the command, and the validator is instructed to run it as a step-4 completion gate. Before
`3b8dd42` this branch's `validator.md` carried the two-invocation form, which works here, so
this round made the branch strictly worse on that point.

The right fix is not to re-edit the doc -- main's wording is correct and the branch should not
fork it again, which is the mistake this round just undid. Merge `origin/main` into
`port/faster-gaussian-splatting` and bring the tool forward with the text.

### The README conflict is blocking that merge, not just sitting there

`git merge-tree --write-tree --messages origin/main HEAD` auto-merges `fault-classes.md` and
`review-checklist.md` and reports exactly one CONFLICT, `README.md`. `moatlib.branch_sync`
(moatlib.py:2125-2133) auto-resolves a conflict only when every conflicted path is under the
branch's own `projects/<name>/`; anything else aborts the merge and returns `conflict`. So the
trunk sync is refused for this branch, and the dry run shows what is being refused:

    $ python3 utils/moatlib.py branch-sync
    branch-sync: would-merge -- .claude/agents/porter.md, .claude/agents/reviewer.md,
                 .claude/agents/validator.md, .claude/skills/cuda-to-rocm/SKILL.md

The branch is therefore running stale porter, reviewer and SKILL definitions on top of the
`--port` break above, and orient cannot fix any of it while `README.md` conflicts.

The conflict itself is the porter's account of it: the contested rows are GPU_IPC and Quest,
and both sides moved them off the merge base (`72234ef`).

    base        GPU_IPC/Quest | wave64 | wave32 | windows |   -> base had them at 3 kinds of cell
    origin/main GPU_IPC/Quest    porting  porting  blank
    HEAD        GPU_IPC/Quest    blank    blank    blank

`gen_readme.py --check` passes on HEAD, and both projects are `stage: review-passed` with every
platform state null on their own branches, so HEAD's rows are the correct rendering and main's
are the stale ones. The regeneration was forced and correct, and refusing `--no-verify` was
right.

Content-wise this does self-resolve: main's next board regeneration produces the same two rows,
both sides then carry an identical change, and git stops calling it a conflict. But it does not
self-resolve on any schedule this branch controls, and until it does the trunk sync stays
wedged. Resolve it here rather than waiting: merge `origin/main`, take either side of
`README.md`, run `python3 utils/gen_readme.py`, and commit the regenerated board. That single
merge clears the conflict, delivers `jargon.py --port`, and brings the three stale agent
definitions forward. Nothing about it touches the fork, so no arch revalidates.

### review-checklist.md:48-50 miscounts the trunk

The new section-8 text says "19 of the trunk's 50 projects use something else (16 `master`,
plus `develop`, `dev`, `v0`)". Reading `fork_default_branch` from every
`origin/main:projects/*/status.json` gives 50 projects, 30 `main` and 20 non-`main`: 16
`master`, and one each of `develop`, `dev`, `v0` and `AdaLovelace`. The count is off by one and
the enumeration omits a fifth value. The point the sentence supports is unaffected, but a
figure quoted to justify not hardcoding a branch name should survive being checked.

### The section-8 command reads whatever the fork clone last fetched

The command is correct and returns 0 for this project, run verbatim from the repo root:

    $ git -C projects/faster-gaussian-splatting/src rev-list --count moat-port..origin/$(python3 -c "import json;print(json.load(open('projects/faster-gaussian-splatting/status.json'))['fork_default_branch'])")
    0

The old form does fail rather than silently misreport, so the fix is not documenting a
non-problem:

    $ git rev-list --count moat-port..origin/main -C projects/faster-gaussian-splatting/src
    fatal: ambiguous argument 'moat-port..origin/main': unknown revision or path not in the
    working tree.

A `master`-default project gets the right answer: the one-liner reads the field, and a fork
clone tracks its own default branch as `origin/<that name>`. What it does not do is fetch.
`origin/<default>` is whatever that clone last saw, so a reviewer on a clone nobody has fetched
gets 0 and reads it as clean -- the exact false negative the item exists to prevent, and
indistinguishable from a real pass. Prefix the check with
`git -C projects/<name>/src fetch -q origin &&`. Here it made no difference (the clone was
already at `ae2bf80` before and after a fetch, count 0 either way), which is why it needs
writing down rather than discovering.

### Confirmed, for the record

`.claude/agents/validator.md` is byte-identical to `origin/main` (empty diff).
`review-checklist.md` differs from main only by the 17-line section-8 addition, no removals,
and its section 7 (line 41) is byte-identical to main's, so the branch no longer carries its
own wording of the jargon-scoping lesson. `strategy-b-torch.md` changed by exactly one line;
`inspect.getsourcelines` on the installed torch 2.14.0a0 gives `preprocessor` 817-1003 and
`preprocess_file_and_save_result` 197-219, the deleted `hipify_python.py:966-974` citation
falls inside `preprocessor`, and the `[skipped, no changes]` assignment is in fact at 966-974
inside it while `preprocess_file_and_save_result` does nothing but call `preprocessor` and
print `result.status`. The attribution correction is right and nothing else in that section
moved.

Recording this review reproduced the loop from the other side. Pushing the state change was
refused with `readme: README table is stale`, and the regeneration it forced changed a Quest
row -- another project's, moved on its own branch minutes earlier -- not this project's. So the
branch is made to own rows it has no stake in, purely to push its own state. That is
`gate_readme`'s structural claim demonstrated rather than argued, and it is why the divergence
from main is not something the porter did wrong.

## Porter 2026-08-08 (linux-gfx1100) -- trunk merge, fork untouched

Control-plane round only. The fork was not touched: `head_sha` stays `b0d21d5`,
`git -C projects/faster-gaussian-splatting/src status --porcelain` is empty, and no arch
revalidates.

### Merging the trunk was safe here, and the check that says so

The standing caution against `git merge origin/main` on a port branch is about a branch with no
unique commits: that merge FAST-FORWARDS onto the trunk and the branch's `projects/<name>/`
folder disappears, which happened to two projects earlier the same day. The precondition is
mechanical, so check it rather than reasoning about it:

    $ git rev-list --count origin/main..HEAD
    34

Non-zero means the merge is a real three-way merge and cannot fast-forward, so the folder is
safe. It was verified intact afterwards (`status.json`, `plan.md`, `notes.md`, `stats.jsonl`,
`src/` all present, and the folder still differs from main by its full 1659 lines).

The merge brought 15 trunk commits, `c48d1b5..7e06959`. `README.md` was the only conflict, as
the review predicted; everything else auto-merged, including `fault-classes.md` and
`review-checklist.md`. The README was resolved by taking one side and then running
`python3 utils/gen_readme.py`, so what landed is the regenerated board rather than whichever
side was picked; `gen_readme.py --check` passes and the pre-push `readme` gate accepted it
without `--no-verify`.

### What the merge fixed

`python3 utils/jargon.py --port faster-gaussian-splatting` now prints `jargon: clean` instead of
exiting 2. `c0cd6cb` is in the ancestry, so the tool and the docs that call it are back in
agreement and the validator's step-4 gate can run as written. The other two forms stay clean
over the whole branch, against the fork clone:

    $ python3 utils/jargon.py --commits origin/main..moat-port -C projects/faster-gaussian-splatting/src
    jargon: clean
    $ python3 utils/jargon.py --diff origin/main...moat-port -C projects/faster-gaussian-splatting/src
    jargon: clean

`git merge-tree --write-tree --messages origin/main HEAD` now emits a bare tree sha with no
messages of any kind, and `branch-sync` reports `current -- up to date with the trunk` instead
of refusing. `.claude/agents/{porter,reviewer,validator}.md` and `cuda-to-rocm/SKILL.md` are now
byte-identical to main, so the branch is no longer running stale agent definitions.

The branch now differs from `origin/main` by exactly four things: its own project folder, the
two deliberate global entries (`strategy-b-torch.md` +32, `review-checklist.md` +17), and the
regenerated `README.md`. Section 7 of the checklist remains byte-identical to main's.

### The two section-8 defects

Both fixed in the checklist item itself. The trunk count is 20 of 50 non-`main`, not 19, and the
fifth distinct value `AdaLovelace` was missing; recounting from every
`origin/main:projects/*/status.json` gives 30 `main`, 16 `master`, and one each of `develop`,
`dev`, `v0`, `AdaLovelace`. The command now fetches as part of the check, since `origin/<default>`
is otherwise only whatever that clone last saw and an unfetched clone returns 0 -- a pass
indistinguishable from a real one. The published form was run verbatim and prints 0:

    $ SRC=projects/faster-gaussian-splatting/src; DEF=$(python3 -c "import json;print(json.load(open('projects/faster-gaussian-splatting/status.json'))['fork_default_branch'])"); git -C $SRC fetch -q origin && git -C $SRC rev-list --count moat-port..origin/$DEF
    0

Nothing else the round confirmed was touched: the torch attribution, the 7 table rows, the
`_hip` condition, the line counts, the substring-vs-component correction, and `validator.md`
matching main all stand as reviewed.

## Review 2026-08-08 (reviewer) -- trunk-merge confirmation, review-passed

Scope: the trunk merge only. The port code, the rebase onto `ae2bf80`, and the 30-pixel 1-ULP
delta were reviewed and passed in earlier rounds and were not re-examined; the fork was not
touched this round (`projects/faster-gaussian-splatting/src` is clean and at `b0d21d5`, the
`[ROCm] Add support for AMD GPUs via HIP` commit on top of upstream `ae2bf80`).

No blocking findings.

One correction to the porter's entry above: the `review-checklist.md` addition is **+20 lines**,
not +17 (`git diff --numstat origin/main HEAD` gives `32 0` for `strategy-b-torch.md` and
`20 0` for `review-checklist.md`). The content is what was described; only the figure was off.

What was verified:

- The merge is complete. `git merge-tree --write-tree --messages origin/main HEAD` emits a bare
  tree sha (`801ec34`) with no CONFLICT lines and no messages, and `git rev-list --left-right
  --count origin/main...HEAD` is `0 37` -- nothing of the trunk is missing. The project folder
  survived intact: `status.json`, `plan.md`, `notes.md`, `stats.jsonl`, `src/`.
- The tool/doc mismatch is gone. `python3 utils/jargon.py --port faster-gaussian-splatting`
  reports `jargon: clean` and exits 0, so the validator's step-4 gate now runs the command
  section 7 publishes instead of exiting 2. The whole-branch forms are clean too:
  `--commits ae2bf80..moat-port -C <src>` and `--diff ae2bf80..moat-port -C <src>`.
- The branch differs from `origin/main` by exactly the four claimed things and nothing else:
  the project folder (4 added files), `strategy-b-torch.md`, `review-checklist.md`, and the
  regenerated `README.md`. Both global entries survived the merge in full; section 7 of the
  checklist and `.claude/agents/validator.md` are byte-identical to main.
- The section-8 count was recounted independently from every `origin/main:projects/*/status.json`
  (50 files, all carrying `fork_default_branch`): 30 `main`, 16 `master`, one each of `master`'s
  siblings `develop`, `dev`, `v0`, `AdaLovelace` -- 20 of 50 non-`main` with `AdaLovelace` as the
  fifth distinct value, matching the corrected text exactly. The published command form was run
  verbatim and prints `0`.
- The `strategy-b-torch.md` mechanism claims were spot-checked against the installed
  `torch.utils.hipify.hipify_python.get_hip_file_path`: the dirpath rewrite is a plain substring
  `replace` of `cuda`/`CUDA`/`THC` (not a path-component match), `.cu` always becomes `.hip`, and
  `_hip` is appended only under `is_pytorch_extension and dirpath == orig_dirpath and
  (root + ext) == orig_filename`. The entry's table follows from that.
- State invariants hold: `head_sha` still `b0d21d5`, `porting` null, no `validated_sha` moved
  (`98be02d` on both Linux archs, `be2217e` on both Windows archs).

Pre-existing and correct, not a finding: all four `validated_sha` predate `head_sha`, so
`moatlib.py pr-ready` reports every arch unsatisfied and each reads `revalidate`. That is the
rebase round's functional change, and validation is the next stage.

## Validation 2026-08-08 (linux-gfx1100, revalidate at b0d21d5)

Platform: AMD Radeon Pro W7800 48GB (gfx1100, RDNA3, wave32), ROCm (`py_3.12` conda env),
torch 2.14.0a0+gitb81488e (hip 7.2.53211). `HIP_VISIBLE_DEVICES=0`.

Trigger: revalidate, `validated_sha=98be02d` (stale) -> `head_sha=b0d21d5`.
`python3 utils/moatlib.py classify faster-gaussian-splatting 98be02d b0d21d5` returns
`class=mixed arch_independent=False inert=False` (real source changes across the rebase and
both port-fix rounds), so per the regression-guard policy this is a full real-GPU
revalidation, not a carry-forward candidate. Consistent with the porter's own prediction in
the rebase entry above.

### Build (from clean)

```bash
git -C projects/faster-gaussian-splatting/src clean -fdx   # removed the 26 hipify mirrors + .so, nothing else
source /opt/conda/etc/profile.d/conda.sh && conda activate py_3.12
pip uninstall -y FasterGSCudaBackend
export HIP_VISIBLE_DEVICES=0 PYTORCH_ROCM_ARCH=gfx1100
utils/timeit.sh faster-gaussian-splatting compile -- \
  pip install -e projects/faster-gaussian-splatting/src/FasterGSCudaBackend --no-build-isolation
```

Result: PASS. `llvm-objdump --offloading` on the built
`_C.cpython-312-x86_64-linux-gnu.so` shows exactly 7 offload bundles, all
`hipv4-amdgcn-amd-amdhsa--gfx1100` -- one code object, the expected arch, no stray gfx target.

### Test (GPU, real hardware)

```bash
export HIP_VISIBLE_DEVICES=0 PYTHONPATH=projects/faster-gaussian-splatting/src/FasterGSCudaBackend
utils/timeit.sh faster-gaussian-splatting test -- python agent_space/fgs_test.py
```

Result: **16/16 PASS** -- Gaussian-count sweep 10/100/500/1000/5000/10000 at 256x256;
128x128/256x256/512x512/800x600 at n=500; SH bases 1/4/8/16; bit-exact determinism across
two runs; and the n=20000, 800x600, sh=16 spread scene that drives the tile-overlap path
where `lerp_scalar` is actually called. All outputs finite, correctly shaped, in [0,1]. The
tile-overlap case reproduces the porter's recorded frame mean, 0.641486, to 6 digits (this
run: mean=0.641486, range=[0.3787, 0.9739]), corroborating that the rebased build carries
upstream's `44a13d1` boundary fix and the port's own numerics are unchanged from the earlier
16/16 result at 1b37161. Independent bit-for-bit comparison across scenes was not re-run
here since the porter's entry above already isolated the single 1-ULP delta to upstream's
two-character predicate change by construction (`git diff 1b37161 b0d21d5` over source files
is exactly that change; `lerp_scalar`'s body is byte-identical across both heads).

### CUDA no-regression gate

No CUDA gate was recorded at any prior head for this project, so this is the first run of
it. This is a torch extension (Strategy B): `setup.py` selects CUDA vs HIP purely from
`torch.version.hip`, so the gate needs a CUDA-built torch, not just nvcc. Installed one:

```bash
python -m venv <scratch>/cuda-venv
source <scratch>/cuda-venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.2.2  # + setuptools
export PATH=/opt/conda/envs/cuda-12.8/bin:$PATH   # nvcc 12.8
export CUDA_HOME=/opt/conda/envs/cuda-12.8
export TORCH_CUDA_ARCH_LIST=8.0                    # pin, no NVIDIA GPU on this host
cd <scratch-copy-of-src>/FasterGSCudaBackend        # git archive of the fork tree, HEAD=b0d21d5
utils/timeit.sh faster-gaussian-splatting cuda-compile -- python setup.py build_ext --inplace
```

Built in a scratch copy of the fork tree (`git archive HEAD`), not in
`projects/faster-gaussian-splatting/src`, so the working tree never carries CUDA build
artifacts. Pinned `TORCH_CUDA_ARCH_LIST=8.0` per the standing instruction: this host has no
NVIDIA GPU, so unpinned autodetection would silently degrade to an ancient arch rather than
fail loudly.

Result: **PASS**, reaches link (exit 0). All 9 `.cu` translation units compiled with
`-gencode=arch=compute_80,code=sm_80` and the extension linked against
`libtorch/libtorch_cpu/libtorch_python/libcudart/libc10_cuda/libtorch_cuda`, producing
`_C.cpython-312-x86_64-linux-gnu.so`. `cuobjdump --list-elf` on the built `.so` confirms 9
`sm_80` cubins, matching the pin -- not the `atomicAdd(double*)`/ancient-arch fingerprint
that a missed pin would produce. This is compile-and-link only: no NVIDIA GPU is present on
this host, so no CUDA runtime behavior is claimed, only that the CUDA build path still
compiles and links after the port's changes.

This directly tests the claim in the commit message and in the `re-review of 932a8b7` entry
above (upstream's own CUDA build would hit the `std::lerp`/C++20 collision the moment it
bumps standards) is about upstream's *unmodified* code, not about this port -- the port
itself, with `lerp_scalar` renamed and the `#if __cplusplus < 202002L` fallback intact, is
what was just built with nvcc, and it built clean. `_GLIBCXX_USE_CXX11_ABI=0` and libstdc++'s
`using std::lerp;` (the exact mechanism that broke the Linux HIP build at `be2217e`) are both
present in this nvcc host-compiler pass too, and `lerp_scalar`'s unconditional
non-standard-library name avoided the same collision here as on the HIP side -- direct
evidence for Gotcha #7's generalization beyond the one toolchain that surfaced it.

### Completion checks

- `python3 utils/jargon.py --port faster-gaussian-splatting` -> `jargon: clean`.
- README (`projects/faster-gaussian-splatting/src/README.md`): the ROCm build section sits
  beside the CUDA one in the Requirements and Setup sections, in the file's own style. Checked
  for accuracy, not just presence: `PYTORCH_ROCM_ARCH` is the real env var torch's
  `_get_rocm_arch_flags` reads, `IS_ROCM` in `setup.py` really is
  `torch.version.hip is not None`, and the documented command
  (`PYTORCH_ROCM_ARCH=gfx1100 pip install ...`) is the literal command this validation ran and
  it built successfully.
- `git -C projects/faster-gaussian-splatting/src status --porcelain` -> empty (checked after
  `git clean -fdx` + build; the ROCm `.so` and the 26 hipify mirrors are present but ignored,
  nothing untracked-and-unignored, nothing tracked modified).

### Verdict

**completed**, `linux-gfx1100`, `validated_sha=b0d21d5`. `python3 utils/moatlib.py set-state
faster-gaussian-splatting linux-gfx1100 completed --agent validator` recorded it (the
`state==cur==completed` revalidation path in `set_arch_state`, which updates
`validated_sha` to `head_sha` rather than short-circuiting as a no-op).
`moatlib.py pr-ready` now reports `linux-gfx90a`, `windows-gfx1101`, `windows-gfx1201` as the
three still owing revalidation at this head; `linux-gfx1100`'s gates (wave32, linux) are
satisfied.

## Validation 2026-08-09 (linux-gfx90a, revalidate at b0d21d5)

Platform: AMD Instinct MI250X (gfx90a:sramecc+:xnack-), ROCm (`py_3.12` conda env), torch
2.14.0a0+gitb6b444c (hip 7.2.53211). `HIP_VISIBLE_DEVICES=2` (confirmed gfx90a via
`rocm-smi --showproductname`, all four cards on this host report gfx90a).

Trigger: revalidate, `validated_sha=98be02d` (stale) -> `head_sha=b0d21d5`. Fork clone was
absent at `projects/faster-gaussian-splatting/src`; cloned it first
(`git clone --branch moat-port https://github.com/AMD-Ecosystem/faster-gaussian-splatting`)
so `classify` had a real checkout to diff rather than answering `unknown`.

### Delta classification

```
python3 utils/moatlib.py classify faster-gaussian-splatting 98be02d4095ff01ac22cbf884ade6c9d950644a0 b0d21d5a1c20e60efc92d7047552f19683cd1b1a
```
Returns `class=mixed arch_independent=False inert=False` (the tool notes `98be02d` is
unreachable in this clone -- it was rewritten away by the 2026-08-08 squash/rebase rounds
recorded above -- but still classifies from the stored delta metadata). Matches the
linux-gfx1100 revalidation's classification of the same range exactly, and is consistent
with the notes above: the range spans the Windows link/lerp fixes, the `lerp_scalar` rename,
and the rebase onto upstream `44a13d1` (tile-boundary culling predicate, `>` -> `>=`), all
real source changes. Per policy this is a full real-GPU revalidation, not a carry-forward
candidate; no binary-equivalence shortcut attempted.

### Build (from clean)

```bash
source /opt/conda/etc/profile.d/conda.sh && conda activate py_3.12
export HIP_VISIBLE_DEVICES=2 PYTORCH_ROCM_ARCH=gfx90a
utils/timeit.sh faster-gaussian-splatting compile -- \
  pip install -e projects/faster-gaussian-splatting/src/FasterGSCudaBackend --no-build-isolation
```
Result: PASS, 61.2 s (from clean clone, no prior build/`.so`). `llvm-objdump --offloading`
on the built `_C.cpython-312-x86_64-linux-gnu.so` shows exactly 7 offload bundles, all
`hipv4-amdgcn-amd-amdhsa--gfx90a` -- one code object, the expected arch, no stray gfx target.

### Test (GPU, real hardware)

```bash
export HIP_VISIBLE_DEVICES=2 PYTHONPATH=projects/faster-gaussian-splatting/src/FasterGSCudaBackend
utils/timeit.sh faster-gaussian-splatting test -- python <scratch>/fgs_test.py
```
Result: **19/19 PASS** (one more case than the earlier 16-case script: two extra
resolution-sweep repeats plus a dedicated determinism pair). Gaussian-count sweep
10/100/500/1000/5000/10000 at 256x256; 128x128/256x256/512x512/800x600 at n=500; SH bases
1/4/8/16; bit-exact determinism across two independent runs; and the n=20000, 800x600,
sh=16 spread scene that drives the tile-overlap path where `lerp_scalar` is called. All
outputs finite, correctly shaped, in [0,1]. The 256x256 sh=1 series matches the recorded
gfx1100/Windows numbers to 4 decimals (e.g. n=10 range [0.1714, 0.5558] here vs
[0.1714, 0.5559]/[0.1714, 0.5558] on the other archs), corroborating the same numerics
across wave64 (this run) and wave32 (gfx1100, gfx1101, gfx1201).

**GPU dispatch confirmed directly, not inferred from a green summary.** Re-ran the test
script with `AMD_LOG_LEVEL=3` and grepped the log for the rasterizer's actual kernel
names (from `git grep '__global__ void'` over the tracked, non-hipify-mirror `.cuh`
sources: `preprocess_cu`, `blend_cu`, `create_instances_cu`, `apply_depth_ordering_cu`,
`extract_instance_ranges_cu`). 90 `ShaderName` lines matched, e.g.:
```
rocvirtual.cpp :3595: ... ShaderName : faster_gs::rasterization::kernels::inference::preprocess_cu(...)
rocvirtual.cpp :3595: ... ShaderName : faster_gs::rasterization::kernels::inference::blend_cu(...)
```
confirming the real device kernels dispatch on hardware rather than a trivial/no-op path.
Deleted the debug code-object dump files (`_C...so.N.hipv4-amdgcn-...`/`.host-x86_64-...`)
this run produced afterward; they are untracked and outside `.gitignore`'s patterns
(`*.so.N.<target>` is not matched by the plain `*.so` entry) but are not build inputs or
outputs the branch needs to track.

### CUDA no-regression gate

Already recorded at this exact `head_sha` (b0d21d5) by the linux-gfx1100 revalidation
entry directly above (PASS, nvcc 12.8, `TORCH_CUDA_ARCH_LIST=8.0` pinned, 9 `sm_80`
cubins). Per the once-per-head_sha rule, not re-run here.

### Completion checks

- `python3 utils/jargon.py --port faster-gaussian-splatting` -> `jargon: clean`. Needed a
  local `main` branch in the fresh clone tracking `origin/main` first (`port_range()` reads
  local ref names, not `origin/<default>`); once added, both the commit-message and diff
  scans over the whole `main..moat-port` range are clean.
- README (`projects/faster-gaussian-splatting/src/README.md`): ROCm build section present
  beside the CUDA one (Requirements + Setup), documenting `PYTORCH_ROCM_ARCH` and a ROCm
  pip-install command; unchanged since the linux-gfx1100 validation confirmed its accuracy.
- `git -C projects/faster-gaussian-splatting/src status --porcelain` -> empty after the
  build and the debug-dump cleanup above (the ROCm `.so` and the hipify mirrors are present
  but ignored; nothing untracked-and-unignored, nothing tracked modified).

### Verdict

**completed**, `linux-gfx90a`, `validated_sha=b0d21d5a1c20e60efc92d7047552f19683cd1b1a`.
`python3 utils/moatlib.py set-state faster-gaussian-splatting linux-gfx90a completed
--agent validator`. `linux-gfx1100`, `windows-gfx1101` and `windows-gfx1201` remain the
archs owing revalidation at this head (gfx90a's own gates, wave64 and linux, were already
satisfied by this project's very first validation and remain satisfied here at the new
head).

## Validation 2026-08-14 (windows-gfx1151, port-ready -> completed)

Platform: AMD Radeon 8060S (gfx1151, RDNA3.5, wave32, ~20 CU APU), Windows 11 Enterprise,
host XSJJDAILYL02. ROCm 7.14.0a20260519 (TheRock nightly wheels, `agent_space/torch_venv`,
Python 3.13). torch 2.12.0+rocm7.14.0a20260519, `torch.version.hip=7.13.26190`.
`HIP_VISIBLE_DEVICES=0`. GPU confirmed via `torch.cuda.get_device_name(0)` ->
`AMD Radeon(TM) 8060S Graphics`.

Trigger: `port-ready` (windows was the only outstanding required gate; `linux-gfx90a` and
`linux-gfx1100` already `completed` at this head; `windows-gfx1101`/`windows-gfx1201` were
`completed` but stale at `be2217e`, not this project's problem to fix). This is this
platform's first validation of the project, so no carry-forward/classify step applied --
full build + real-GPU run per the standard `port-ready` path.

Fork clone was absent locally; cloned fresh:
```bash
git clone --branch moat-port https://github.com/AMD-Ecosystem/faster-gaussian-splatting projects/faster-gaussian-splatting/src
python3 utils/moatlib.py protect-fork faster-gaussian-splatting   # pre-push hook installed
python3 utils/moatlib.py pr-state faster-gaussian-splatting        # -> none, moat-port is live
```
Cloned at `b0d21d5a1c20e60efc92d7047552f19683cd1b1a` (matches `head_sha`), the same commit
already validated on both Linux archs. No source edit was needed on this platform: the two
Windows-specific fixes (`/ALTERNATENAME` link arg, `lerp_scalar`) were already ported and
proven on gfx1201/gfx1101 earlier; this run reuses that code unchanged.

### Environment

Followed the proven torch-extension recipe from `agent_space/win_torch_env.sh`
(`agent_space/torch_venv`, clang-cl host compiler, `HIP_DEVICE_LIB_PATH` set explicitly
since the hipcc wrapper does not pass `--rocm-path`, MSVC `link.exe` prepended ahead of MSYS
`link`). `PYTORCH_ROCM_ARCH=gfx1151` from the sourced env.

### Build (from clean)

```bash
source agent_space/win_torch_env.sh
git -C projects/faster-gaussian-splatting/src clean -fdx   # removed the 19 hipify mirrors, nothing else
"$TORCH_PIP" uninstall -y FasterGSCudaBackend
rm -rf projects/faster-gaussian-splatting/src/FasterGSCudaBackend/build \
       projects/faster-gaussian-splatting/src/FasterGSCudaBackend/FasterGSCudaBackend/_C*.pyd \
       projects/faster-gaussian-splatting/src/FasterGSCudaBackend/*.egg-info
utils/timeit.sh faster-gaussian-splatting compile -- \
  "$TORCH_PY" -m pip install -e projects/faster-gaussian-splatting/src/FasterGSCudaBackend --no-build-isolation
```
Result: **PASS**, 80.5 s from clean (recorded in `stats.jsonl`). Built
`FasterGSCudaBackend/FasterGSCudaBackend/_C.cp313-win_amd64.pyd`. `strings` on the `.pyd`
shows exactly one offload target, `amdgcn-amd-amdhsa--gfx1151` -- no stray gfx target
(`llvm-objdump --offloading` does not support COFF, so `strings | grep amdgcn` was used
instead here, unlike the Linux ELF `.so` builds).

### Test (GPU, real hardware)

Wrote `agent_space/fgs_test.py` on this host (none existed here yet), reproducing the same
18-case suite shape used on `linux-gfx1100`/`linux-gfx90a` at this head: Gaussian-count
sweep 10/100/500/1000/5000/10000 at 256x256; resolutions 128x128/256x256/512x512/800x600 at
n=500; a repeat at n=500/256x256; SH bases 4/8/16 at n=500/256x256; the n=20000, 800x600,
sh=16 spread scene that drives the tile-overlap path where `lerp_scalar` is called; and a
dedicated bit-exact determinism pair (two independent runs, same seed).

```bash
source agent_space/win_torch_env.sh
utils/timeit.sh faster-gaussian-splatting test -- "$TORCH_PY" agent_space/fgs_test.py
```
Result: **18/18 PASS**. All outputs finite, correctly shaped, clamped to [0,1]. The 256x256
sh=1 series reproduces the linux-gfx1100/gfx90a/gfx1201/gfx1101 numbers closely (e.g. n=10
range here `[0.1714, 0.5558]` vs `[0.1714, 0.5558]`/`[0.1714, 0.5559]` recorded on the other
archs -- same 4-decimal agreement pattern already noted across wave32/wave64). Determinism
pair bit-exact (`torch.equal`).

**GPU dispatch confirmed directly**, not inferred from a green summary. Re-ran a single
n=500/256x256/sh=1 case with `AMD_LOG_LEVEL=3` and grepped the captured log for `kernel :`
lines (Windows' ROCr log uses `kernel :` with the mangled symbol, not the `ShaderName :`
form the Linux log used). Found the real rasterizer kernels dispatching, demangled:
`faster_gs::rasterization::kernels::inference::preprocess_cu`, `create_instances_cu`,
`apply_depth_ordering_cu`, `extract_instance_ranges_cu`, `blend_cu` -- matching
`git grep '__global__ void'` over the tracked (non-hipify-mirror) `.cuh` sources, same as
the gfx90a validation's check. Deleted the debug log afterward (untracked, outside the
branch).

### CUDA no-regression gate

Already recorded at this exact `head_sha` (`b0d21d5`) by the `linux-gfx1100` revalidation
entry above (PASS, nvcc 12.8, `TORCH_CUDA_ARCH_LIST=8.0` pinned, 9 `sm_80` cubins). Per the
once-per-head_sha rule, not re-run here. This host also has no CUDA toolkit (Windows,
per the standing exemption).

### Completion checks

- `python3 utils/jargon.py --port faster-gaussian-splatting` -> `jargon: clean`. Needed a
  local `main` branch in the fresh clone first (`git branch main origin/main`), same gotcha
  the gfx90a validation hit -- `port_range()` reads local ref names, not `origin/<default>`.
- README (`projects/faster-gaussian-splatting/src/README.md`): ROCm build section present
  beside the CUDA one, documenting `PYTORCH_ROCM_ARCH` and a ROCm pip-install command;
  matches the literal build command this validation ran.
- `git -C projects/faster-gaussian-splatting/src status --porcelain`: only the untracked
  built `_C.cp313-win_amd64.pyd` (Windows build artifact; the project's `.gitignore` covers
  `*.so` for the Linux/Mac extension suffix but has no `*.pyd` entry -- not a defect per the
  integrity gate, untracked build output is acceptable, and no tracked file was modified).
  No source or build edit was needed on this platform, so `head_sha` did not move.

### Verdict

**completed**, `windows-gfx1151`, `validated_sha=b0d21d5a1c20e60efc92d7047552f19683cd1b1a`.
`python3 utils/moatlib.py set-state faster-gaussian-splatting windows-gfx1151 completed
--agent validator`. This closes the `windows` gate at head (the last outstanding required
gate), making the project PR-ready; `windows-gfx1101` and `windows-gfx1201` remain stale at
`be2217e` and still owe a revalidation of their own, but that revalidation gates nothing
further since `windows-gfx1151` already satisfies the gate at head -- extra evidence, not
required.

## Porter 2026-10-29 (linux-gfx942) -- upstream sync to d23bb78, commits 6b4452c + 7a49973

Requested by jeff before the upstream PR is opened: upstream gained 14 commits (ae2bf80..d23bb78) with new warp-level kernel code. Platform: AMD Instinct MI300X HF (gfx942:sramecc+:xnack-), torch 2.16.0a0+git6c3af02, HIP 7.16.26385 (TheRock SDK wheels in the image venv), `HIP_VISIBLE_DEVICES=3`.

### Fork moves

- Fork `main` fast-forwarded `ae2bf80..d23bb78` (`git push origin upstream/main:refs/heads/main`, after checking `git merge-base --is-ancestor origin/main upstream/main`).
- `moat-port`: `git merge --no-ff upstream/main` -> merge commit `6b4452c`, no conflicts (auto-merged kernels_mcmc.cuh, kernel_utils.cuh, README.md). Then `7a49973` with the two HIP fixes below. Pushed as a fast-forward `b0d21d5..7a49973`; `git merge-base --is-ancestor b0d21d5 HEAD` and `--is-ancestor upstream/main HEAD` both hold. No rebase, no amend.

### Build failures the clean merge hid (exactly two)

First build after the merge: `rc=1`, two errors and nothing else.
```
kernels_forward_hip.cuh:12:10: fatal error: 'cooperative_groups/reduce.h' file not found
kernels_mcmc_hip.cuh:127:28: error: use of undeclared identifier 'hiprand_Philox4x32_10'
```
1. `65124e2` (CUDA 13 fix) replaced `cub::BlockReduce` with `cg::reduce(warp, v, cg::greater<uint>())` and `#include <cooperative_groups/reduce.h>`. hipify has no mapping for any `cooperative_groups/*` header. HIP declares `cg::reduce` in `<hip/cooperative_groups/hip_reduce.h>` (not pulled in by `hip_cooperative_groups.h`); `cg::greater` is in the main header. Fix: include swap under `#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM)` (same guard as buffer_utils.h/helper_math.h).
2. `d7fae87` (fused MCMC noise) calls `curand_Philox4x32_10` from `<curand_philox4x32_x.h>`; hipify renames it to `hiprand_Philox4x32_10`, which exists nowhere in hipRAND/rocRAND (rocRAND's `ten_rounds` is `protected` in `rocrand_device::philox4x32_10_engine`). Fix: ROCm-only definition of `curand_Philox4x32_10` (ten Random123 rounds, M 0xD2511F53/0xCD9E8D57, W 0x9E3779B9/0xBB67AE85); CUDA keeps the header include. Same name so hipify renames definition and call identically. `at::CUDAGeneratorImpl::philox_engine_inputs` in densification_api.cu compiled unchanged on ROCm.

### Wave64 audit of the new warp code (no change needed)

Every new ballot/mask/tile site: `pending_primitives = warp.ballot(...)` stored in `uint` + `__ffs` (blend kernels in forward/inference/pruning_scores, the warp-level culling of `3cb0b75`); the existing `compute_exact_n_touched_tiles` / `create_instances_cu` ballots with `__popc`/`__fns`; `cg::reduce` over the tile; `warp.meta_group_rank()` and `warp.sync()` in the warp-wide SH gradient store (`c83e7b8`); the `n_warps = block_size_blend / 32` shared array. All go through `cg::tiled_partition<32>`. In `amd_hip_cooperative_groups.h`, `thread_block_tile<32>::ballot` = `adjust_mask(build_mask(), __ballot_sync(build_mask(), pred))`; `build_mask` places the upper tile of a wave64 at bits 32..63 and `adjust_mask` compacts them to 0..31, so the 32-bit truncation is tile-relative and correct. `cg::reduce` uses `groupMask(tile)` -> `__reduce_max_sync(mask, v)`, also tile-scoped. The new 192-thread blend block (tile 16x12, subtiles 8x4) is 3 wave64s / 6 tiles; the backward preprocess exit `if (thread_idx - lane_idx >= n_primitives) return;` is tile-uniform, so `warp.sync()` sees whole tiles. Dynamic LDS for the SH store is 128*15*12 = 23 KiB. Grad buffers moved to `torch::empty`; the kernel zero-fills invisible primitives and inactive SH bases with no early return in between (checked: n=37 sh=1 grad_shrest is exactly 0, as on the old build).

### Build (gfx942)

The image venv is shared by every job on the host, so build in place rather than installing:
```bash
export PYTORCH_ROCM_ARCH=gfx942 MAX_JOBS=32
git -C projects/faster-gaussian-splatting/src/FasterGSCudaBackend clean -xdfq
utils/timeit.sh faster-gaussian-splatting compile -- bash -c "cd $PWD/projects/faster-gaussian-splatting/src/FasterGSCudaBackend && python setup.py build_ext --inplace"
```
PASS, 36 s. `llvm-objdump --offloading` (from `_rocm_sdk_core/lib/llvm/bin`): 7 bundles, all `hip-amdgcn-amd-amdhsa--gfx942`. Only pre-existing warnings (`nodiscard` hipError_t, `-Wnan-infinity-disabled` from torch headers). The pre-merge head `b0d21d5` was built the same way in a `git worktree` under `agent_space/fgs_old` as the numerical baseline.

### GPU tests (upstream ships none; scripts in `projects/faster-gaussian-splatting/gpu_tests/`)

All under `ulimit -c 0`, `HIP_VISIBLE_DEVICES=3`, with `B=<path>/FasterGSCudaBackend` and `OLD_B` the baseline build:
```bash
python gpu_tests/run_outputs.py $OLD_B old.pt; python gpu_tests/run_outputs.py $B new.pt; python gpu_tests/run_outputs.py $B new2.pt
python gpu_tests/compare.py old.pt new.pt; python gpu_tests/compare.py new.pt new2.pt
python gpu_tests/new_checks.py $B     # 31/31 PASS
python gpu_tests/train_check.py $B    # 3/3 PASS
python gpu_tests/det.py $B            # 0 diff on 200k/100k/50k scenes
```
- **Old (b0d21d5) vs merged head**, 7 scenes x 12 outputs (inference image, training image, 6 gradients, densification info, pruning scores, 3D filter + visibility). Scenes: 37/1000/1001/5000/20000/20000-offscreen/200000 Gaussians at 256x256 .. 1920x1080, incl. 257x131 and 800x600 (not tile multiples), SH bases 1/4/9/16. Worst relative L2: inference/training image 1.44e-6, grad_means 1.12e-5, grad_scales 1.74e-5, grad_rotations 1.72e-5, grad_opacities 4.45e-6, grad_sh0/shrest 9.5e-6, densification grad-norm row 6.3e-6, pruning 1.3e-5 (exp -> exp2 and atomics; merged-head run-to-run noise is 3e-7..3e-6). 3D filter bit-equal. A wrong-half ballot on wave64 would be O(1) over half of every tile. The densification visibility-count row differs by exactly -1 on 10/221/195/809 primitives in four scenes, all with zero gradient in both builds: upstream's new screen-bounds clamp and 16 -> 12 tile height stop counting primitives that touch no pixel. Expected upstream behaviour.
- **new_checks.py (31/31)**: Python Philox reference == Random123 KATs; device `add_noise` == Philox4x32-10 + Box-Muller reference to 8.65e-7 over 228 primitives (first/last 64 + stride), so the ROCm Philox is bit-exact; noise mean |.| < 0.005, std 0.998..1.003, max |corr| 4.3e-3 (n=100003); lanes 0-31 vs 32-63 std 0.9983/1.0021; offset advances between calls; reproducible under `torch.manual_seed`. For 4 scenes: inference == training forward (0 diff), training forward deterministic, the abs-grad (3-row) run leaves row 0 equal and grads within run-to-run noise (e.g. 200k: 5.45e-6 vs 3.28e-6), abs-grad row >= grad-norm row everywhere, all finite, foreground in all 6 subtile slots of the blend block (coverage 0.95..1.00).
- **train_check.py (3/3)**: FusedAdam == torch.optim.Adam over 20 steps (3.1e-6); relocation_adjustment sane; 300-iteration fit with FusedAdam + add_noise + 3-row densification info: L1 0.1204 -> 0.0081.

### Gotcha #9: tied depths make the forward pass nondeterministic (upstream, not ROCm)

First runs of a 200k-Gaussian scene with `z = rand*6+2` gave run-to-run image diffs of 1.2e-4 on 2633 px, identically on the pre-merge build. Cause: `preprocess_cu` compacts visible primitives with `atomicAdd(n_visible_primitives, 1)` (kernels_forward.cuh:209) and the depth radix sort is keyed on `__float_as_uint(depth)` alone, so equal depths (about 1200 float32 collisions at 200k uniform samples) keep the atomic order. Same on CUDA. The scene generator now uses distinct depths; with that, 0 diff at 200k/100k/50k. Not a port issue; nothing to change.

### Lessons promoted

`cuda-to-rocm` skill, same branch: `references/strategy-b-torch.md` gains "Headers and functions hipify leaves broken" (the two gaps above), and `references/fault-classes.md` states that a `thread_block_tile<N>::ballot` result is tile-relative on HIP, so only a raw `__ballot` truncated to 32 bits is the fault.

### State

Records: `advance-head 7a49973`; linux-gfx942 `porting -> ported`. Every validated platform is now behind head and reads `revalidate`. The CUDA no-regression gate is owed at the new head (no nvcc on this host). The CUDA path changed only by moving `<curand_philox4x32_x.h>` into an `#else` branch and wrapping `<cooperative_groups/reduce.h>` in one. Fork review PR #2 reviewed b0d21d5 and predates this delta.

## Review 2026-10-29 (reviewer, linux-gfx942) -- 7a49973, upstream sync round -> changes-requested

Scope: whole fork diff `origin/main...moat-port` (main = upstream d23bb78), with the new commits `6b4452c` (merge) and `7a49973` (HIP fixes) read line by line. The merge is pure: `git merge-tree --write-tree b0d21d5 d23bb78` gives tree `4ac2967`, identical to `6b4452c^{tree}`. `jargon.py --port faster-gaussian-splatting`: clean. Fork clone has no modified tracked files.

### Port Correctness

1. **`kernels_forward.cuh:10-14`: the ROCm build now requires a ROCm newer than every stable release, including the one the README recommends and the one two validation hosts run.** `<hip/cooperative_groups/hip_reduce.h>`, and `cg::reduce` / `cg::greater` with it, were added to HIP on 2026-03-23 (ROCm/rocm-systems `1fe7989f90`, "cooperative groups reduce (#3784)"). They are present at tags `therock-7.13` and later, and absent at `rocm-7.2.0` through `rocm-7.2.4` and `therock-7.12`: at `rocm-7.2.4`, `projects/hip/include/hip/` has no `cooperative_groups/` directory and `amd_hip_cooperative_groups.h` defines neither `reduce` nor `greater` (checked through the read-only contents API). Consequences:
   - The fork README (`README.md:73` on the branch) says "ROCm ... (7.2 or newer recommended)". On 7.2.x the build now stops at `fatal error: 'hip/cooperative_groups/hip_reduce.h' file not found`.
   - The linux-gfx90a and linux-gfx1100 validations recorded in this file ran ROCm 7.2 (hip 7.2.53211). Their revalidation at 7a49973 will fail to compile, so the wave64 and Linux wave32 evidence cannot be renewed on those hosts as the code stands. gfx942 passed only because this image carries HIP 7.16.
   - Fix (porter's choice, either is complete): (a) preferred, keep stable ROCm working: in the ROCm branch use `#if __has_include(<hip/cooperative_groups/hip_reduce.h>)` for the include, and otherwise provide the one operation the kernel uses (a max over the 32-lane tile, e.g. a 5-step `warp.shfl_xor` loop taking `max`) so `kernels_forward.cuh:501` compiles on 7.2.x with the CUDA line untouched; or (b) raise the README's ROCm requirement to the first release that ships `hip_reduce.h` and say so in the commit. With (a), build once against a 7.2.x HIP (the gfx90a or gfx1100 host) before handing back, since gfx942 cannot exercise the fallback arm.
   - The lesson promoted on this branch (`.claude/skills/cuda-to-rocm/references/strategy-b-torch.md`, "Headers and functions hipify leaves broken", first bullet) states that HIP "has the same `cg::reduce` (and `cg::plus`/`cg::greater`, which are already in the main header)" without a version bound. Correct it to say these exist only from HIP 7.13 (TheRock) onward and that a port that must build on ROCm 7.2.x needs the fallback above. `hip_scan.h` is likewise absent at `therock-7.13` (present in this image's 7.16 headers); bound that claim too or drop it.

Verified and not findings: the ROCm `curand_Philox4x32_10` matches cuRAND's `_philox4x32round` (hi/lo of `M0*ctr.x` and `M1*ctr.z`, key bumped by the Weyl constants between rounds) and the porter's device-vs-reference check covers it; every new ballot/shuffle/reduce site goes through `cg::tiled_partition<32>`; the backward-preprocess early return is tile-uniform and the tile-half-dead case is exercised by the 5000- and 20000-primitive scenes (n mod 64 = 8 and 32); new early returns occur only in kernels with no later block barrier. The CUDA path in the new commits changes only by the `#else` placement of `<curand_philox4x32_x.h>` and `<cooperative_groups/reduce.h>`; the older CUDA-visible changes (C++20, `lerp_scalar`, `1 / std::sqrt`) were reviewed in earlier rounds and are unchanged. The CUDA no-regression gate is still owed at the new head.

### Recommendation

**Request Changes** (one item: the HIP version dependency of `cg::reduce`, plus the matching correction to the promoted lesson).

## Porter 2026-10-30 (linux-gfx942) -- answers Review 2026-10-29, commit d3e2266

Requested by jeff: address the review's one finding, keep the ROCm build working on stable ROCm 7.2.x as well as TheRock 7.13+, CUDA path unchanged. Fork review PR #2 had no reviews and no line threads (checked with `gh pr view` and the reviewThreads GraphQL query), so the notes section was the whole list. Same platform as the previous round (MI300X gfx942, torch 2.16.0a0+git6c3af02, HIP 7.16.26385, `HIP_VISIBLE_DEVICES=3`).

### Fact-check of the finding (confirmed)

- Downloaded the ROCm 7.2.4 debs from `repo.radeon.com/rocm/apt/7.2.4/pool/main` (`hip-dev_7.2.53211.70204`, `rocm-llvm_22.0.0.26084.70204`, `rocm-device-libs`, `hip-runtime-amd`, `hipcc`, `rocm-core`, `hipcub-dev_4.2.0`, `rocprim-dev_4.2.0`) and extracted them with `dpkg-deb -x` into `agent_space/rocm724/root` (no install). `include/hip/cooperative_groups/` does not exist there, and `amd_hip_cooperative_groups.h` defines neither `reduce` nor `greater`. `hip_version.h`: 7.2.53211.
- Contents API: `therock-7.12` neither; `therock-7.13` and `therock-7.14` have `hip_reduce.h` + `struct greater`; `hip_scan.h` absent at both 7.13 and 7.14 (present only in this image's 7.16 headers). Commit `1fe7989f90` (2026-03-23) adds `amd_hip_cooperative_groups_reduce.h` and edits the main header, so `reduce` and `greater` arrived together and one `__has_include` can gate both.
- Control: the 7a49973 hipified header compiled with the 7.2.4 toolchain fails with exactly the reviewer's `fatal error: 'hip/cooperative_groups/hip_reduce.h' file not found`.

### Fix (d3e2266, option (a))

`kernels_forward.cuh`, ROCm branch only: `#if __has_include(<hip/cooperative_groups/hip_reduce.h>)` includes it; `#else` defines `cooperative_groups::greater<T>` and `reduce(const thread_block_tile<size, ParentCGTy>&, T, Op)` as an unrolled `tile.shfl_xor(value, offset)` loop over offsets size/2..1. HIP's tile `shfl_xor` is `__shfl_xor(var, laneMask, numThreads)`, tile-scoped on wave64. The CUDA `#else` and the call at line 501 (now 516) are untouched. README's "7.2 or newer recommended" is correct again, so no doc change.

### Builds

```bash
export PYTORCH_ROCM_ARCH=gfx942 MAX_JOBS=32
git -C projects/faster-gaussian-splatting/src/FasterGSCudaBackend clean -xdfq
utils/timeit.sh faster-gaussian-splatting compile -- bash -c "cd $PWD/projects/faster-gaussian-splatting/src/FasterGSCudaBackend && python setup.py build_ext --inplace"
```
PASS (HIP 7.16, `hip_reduce.h` arm).

ROCm 7.2.4 compile (the hipified `.hip` files from the build above): `<7.2.4>/lib/llvm/bin/clang++ -x hip --rocm-path=<7.2.4> --offload-arch=gfx942 -fno-gpu-rdc` with the same `-D`/`-std=c++20 -O3 -ffast-math` flags setup.py passes, project and torch `-I`s, and `-idirafter` an overlay of the 7.16 include dir WITHOUT its `hip/`, `hipcub/`, `rocprim/` (torch headers need hipBLAS etc.; first attempt used the whole 7.16 dir and `__has_include` found 7.16's `hip_reduce.h`, so it proved nothing). With the overlay, `-H` shows `hip_runtime.h`, `amd_hip_cooperative_groups.h`, `hipcub.hpp` from 7.2.4 and no `hip_reduce.h`. All 9 device TUs (adam, densification_api, mcmc, filter3d, backward, forward, inference, pruning_scores, rasterization_api) compile: PASS. Compile only (no 7.2 runtime/torch to link against); the gfx90a and gfx1100 hosts still need the full build at their revalidation.

### GPU tests (`ulimit -c 0`)

- Fallback at runtime on wave64: copy of the tree (`agent_space/fb`) with the `__has_include` forced to `#if 0` and the fallback symbols renamed `greater_fb`/`reduce_fb` (forcing it on 7.16 otherwise collides with the built-in `cg::greater` -- expected, the real build never takes that arm there). `run_outputs.py` + `compare.py` vs the real build: images, 3D filter and filter visibility bit-identical (filter3d incl. inf positions, `torch.equal`); worst relL2 3.68e-6 (pruning, 200k scene); native run-to-run worst 4.29e-6. `tile_max_n_processed` drives the backward per-tile early exit (`kernels_backward.cuh:338`), so an undercount would show as O(1) gradient loss.
- Real build: `new_checks.py` 31/31 PASS, `train_check.py` 3/3 PASS (Adam 3.1e-6, L1 0.1204 -> 0.0080), `det.py` 0 diff at 200k/100k/50k.

### Lesson corrected

`.claude/skills/cuda-to-rocm/references/strategy-b-torch.md` "Headers and functions hipify leaves broken": the `cg::reduce` bullet now gives the version bound (therock-7.13+, absent through rocm-7.2.4), the two-arm pattern, the single-gate rationale, the extract-the-7.2.4-debs check and the overlay pitfall; `hip_scan.h` bounded to builds newer than therock-7.14.

### State

`jargon.py --port`: clean; `prose.py` on the commit body: clean. Pushed `7a49973..d3e2266` (fast-forward, no PR open upstream), `advance-head d3e2266`, linux-gfx942 `porting -> ported`. The CUDA no-regression gate is still owed at head (no nvcc here; the CUDA path is byte-identical to 7a49973's).

## Review 2026-10-30 (reviewer, linux-gfx942) -- d3e2266, re-review of Review 2026-10-29 -> review-passed

Scope: the one finding of Review 2026-10-29, then the whole fork diff `origin/main...moat-port` again (main = upstream d23bb78; `rev-list --count moat-port..origin/main` = 0 and `HEAD..upstream/main` = 0). `jargon.py --port faster-gaussian-splatting`: clean. After a from-clean build the fork clone's `git status --porcelain` is empty.

### Finding 1 (cg::reduce needs HIP 7.13+): resolved

- `kernels_forward.cuh:10-29`: the ROCm branch includes `<hip/cooperative_groups/hip_reduce.h>` under `__has_include` and otherwise defines `cg::greater` and a `reduce` over `thread_block_tile<size, ParentCGTy>` as a `size/2..1` `tile.shfl_xor` butterfly. HIP 7.2.4's `thread_block_tile::shfl_xor` is `__shfl_xor(var, laneMask, numThreads)` (amd_hip_cooperative_groups.h:863), so the shuffle stays inside the 32-lane tile on wave64 and every lane ends with the tile max. At the one call site (`:516`) all lanes of every tile are converged (no early return in the blend kernel), as a full-tile shuffle requires. The CUDA `#else` and the call site are unchanged.
- One `__has_include` gating both names is right: `1fe7989f90` (read-only `gh api`, 2026-03-23) touches `amd_hip_cooperative_groups.h` and adds `hip_reduce.h` together; this image's 7.16 header has `plus`/`less`/`greater` at lines 1329-1345.
- Reproduced the fallback compile independently: from-clean `setup.py build_ext --inplace` on HIP 7.16 (PASS, `PYTORCH_ROCM_ARCH=gfx942`), then `forward.hip` and `backward.hip` compiled with the ROCm 7.2.4 `clang++ --rocm-path=<7.2.4>` (the debs the porter extracted on this host), setup.py's exact `-D`/`-std=c++20 -O3 -ffast-math` flags, and `-idirafter` an overlay of the 7.16 include dir without `hip/`, `hipcub/`, `rocprim/`. Both rc=0; `-H` shows `hip_runtime.h`, `amd_hip_cooperative_groups.h` and `hipcub.hpp` from 7.2.4 and no `hip_reduce.h`, so the fallback arm was the one compiled. The porter's runtime check of the fallback on wave64 (bit-identical images and 3D filter, gradients within run-to-run noise) covers its behaviour; the full 7.2.x build is owed by the gfx90a and gfx1100 revalidations.
- Lesson correction (`strategy-b-torch.md`, "Headers and functions hipify leaves broken"): now bounded to therock-7.13+, absent through rocm-7.2.4 and therock-7.12; `hip_scan.h` bounded to builds newer than therock-7.14. Matches the commit's file list and the earlier contents-API checks.

### Whole diff

No new findings. The older hunks (setup.py C++20 and `-ffast-math`, the Windows `/ALTERNATENAME`, `HELPER_MATH_SKIP_VECTOR_OPS`, `lerp_scalar`, the `cub = hipcub` alias, `1 / std::sqrt`, `.gitignore`, README) are unchanged since the passed rounds; the ROCm `curand_Philox4x32_10` and the wave64 audit of the new warp code were verified in Review 2026-10-29. Commit d3e2266: `[ROCm]` title (62 chars), AI-assistance disclosure, Test Plan with fenced commands, no trailer.

The CUDA no-regression gate is still owed at head (the CUDA path is byte-identical to 7a49973's, which changed it only by moving two includes into `#else` branches).

### Recommendation

**Approve** -> review-passed.

## Validation 2026-10-30 (linux-gfx1100, revalidate at d3e2266)

Requested by jeff after the upstream sync and fix rounds passed review. Platform: AMD Radeon Pro W7800 48GB (gfx1100, RDNA3, wave32; `warp_size=32`), torch 2.16.0a0+git6c3af02, HIP 7.16.26385 (TheRock SDK wheels in the image venv), `HIP_VISIBLE_DEVICES=1`. Everything under `ulimit -c 0`.

Trigger: revalidate, `validated_sha=b0d21d5` -> `head_sha=d3e2266`. `moatlib.py classify faster-gaussian-splatting b0d21d5 d3e2266` -> `class=mixed arch_independent=False inert=False` (the upstream merge rewrote kernels across 20+ source files), so this was a full real-GPU run, not a carry-forward.

Toolchain coverage: this image's HIP 7.16 ships `hip/cooperative_groups/hip_reduce.h`, so this build took the `__has_include` arm of `kernels_forward.cuh`, not the `shfl_xor` fallback. The fallback has a compile check against ROCm 7.2.4 headers and a wave64 runtime check (gfx942 porter round) but no full ROCm 7.2.x build or run yet; a host with a 7.2.x torch still owes that.

### Build

Fresh clone of the fork, `moat-port` at `d3e2266`. Built in place because the image venv is shared:
```bash
export PYTORCH_ROCM_ARCH=gfx1100 MAX_JOBS=32
git -C projects/faster-gaussian-splatting/src/FasterGSCudaBackend clean -xdfq
utils/timeit.sh faster-gaussian-splatting compile -- bash -c "cd $PWD/projects/faster-gaussian-splatting/src/FasterGSCudaBackend && python setup.py build_ext --inplace"
```
PASS, rc=0, 36 s, no errors. Baseline: `b0d21d5` (the last head gfx1100 validated) built the same way in a `git worktree` at `agent_space/fgs_old`, rc=0. `llvm-objdump --offloading` (from `_rocm_sdk_core/lib/llvm/bin`) on both `_C.cpython-311-x86_64-linux-gnu.so`: 7 bundles, all `hip-amdgcn-amd-amdhsa--gfx1100`. Watch out: `llvm-objdump --offloading` extracts the bundles next to the `.so` as untracked files; delete them (or run it on a copy) before the porcelain check.

### GPU tests (`projects/faster-gaussian-splatting/gpu_tests/`; upstream ships none)

```bash
B=$PWD/projects/faster-gaussian-splatting/src/FasterGSCudaBackend; OLD_B=$PWD/agent_space/fgs_old/FasterGSCudaBackend; G=projects/faster-gaussian-splatting/gpu_tests; O=agent_space/out
utils/timeit.sh faster-gaussian-splatting test -- bash -c "ulimit -c 0; python $G/run_outputs.py $OLD_B $O/old.pt && python $G/run_outputs.py $B $O/new.pt && python $G/run_outputs.py $B $O/new2.pt && python $G/compare.py $O/old.pt $O/new.pt; python $G/compare.py $O/new.pt $O/new2.pt; python $G/new_checks.py $B; python $G/train_check.py $B; python $G/det.py $B"
```
rc=0, 23 s wall.

- **run_outputs + compare, b0d21d5 vs d3e2266** (7 scenes x 12 outputs = 84 tensors per run): worst relL2 per output class: inference/training image 4.53e-7, grad_means 1.70e-5, grad_scales 1.64e-5, grad_rotations 1.99e-5, grad_opacities 4.66e-6, grad_sh0/shrest 3.66e-6, pruning 1.09e-6, all on the 200k 1920x1080 scene; every other scene is at or below 2.2e-6. Same-build run-to-run noise (new vs new2): images bit-identical in all 7 scenes, worst gradient relL2 3.82e-6. 3D filter and filter visibility are `torch.equal` old vs new in all 7 scenes, inf entries included (16/1669/333/15889/52291 inf positions, identical in both builds); the `nan` lines `compare.py` prints for `filter3d` come from inf minus inf in its diff and are not a defect.
- **Densification info**: `compare.py` shows `dinfo max=1.0` (worst relL2 1.43e-2, 5000-primitive scene). Checked separately (`agent_space/check_dinfo.py`): every large diff is in row 0 (visibility count) and is exactly -1.0, on 5 / 249 / 210 / 871 primitives in the 1001 / 5000 / 20000 / 200000 scenes. Each of those primitives has zero `grad_means` in both builds, so it touches no pixel. This is the upstream screen-bounds clamp / 16 -> 12 tile-height change the gfx942 porter recorded. Their counts (10/221/195/809) are not the same as these; the property that matters (only zero-gradient primitives lose a count, always by exactly 1) holds on both archs. Row 1 (grad norm) differences are float noise (abs <= 2.4e-4 on values up to 2.5e3).
- **new_checks.py: 31/31 PASS**. Philox reference == Random123 KATs; device `add_noise` == Philox4x32-10 + Box-Muller reference to 8.65e-7 over 228 primitives (the same max error as gfx942); noise mean |.| <= 0.0041, std 0.9982..1.0030, max |corr| 4.30e-3; offset advances; reproducible under `torch.manual_seed`. On 4 scenes: inference == training forward (0 diff), training forward deterministic, abs-grad run within run-to-run noise, abs-grad row >= grad-norm row (0 violations), all finite, foreground in all 6 subtile slots (coverage 0.96..1.00).
- **train_check.py: 3/3 PASS**. FusedAdam == torch.optim.Adam over 20 steps (max abs 3.87e-6); relocation_adjustment sane; 300-iteration fit with MCMC noise, L1 0.1204 -> 0.0081.
- **det.py: 3/3**, 0 run-to-run diff (0 px) for training forward and inference at 200k/100k 1920x1080 and 50k 1280x720.

Totals: 84/84 output tensors match the pre-merge baseline within run-to-run noise, apart from the expected upstream visibility-count change; 31/31 + 3/3 checks passed; 3/3 determinism scenes at 0 diff.

### CUDA no-regression gate

`cuda-not-validated: no CUDA toolkit on this host`. There is no conda and no `/opt/conda/envs/cuda-12.8`. A scratch venv under `agent_space/` (CUDA torch 2.7.1 + the `nvidia-cuda-nvcc-cu12==12.8.*` wheels) was refused by the fleet guard as a package-manager change on a host-shared environment, and was not pursued further. The gate is still owed at d3e2266 on a host with nvcc 12.8 and a CUDA torch (recipe in Validation 2026-08-08 above). The CUDA-visible change since the last passing CUDA gate (b0d21d5) is upstream's own merged code plus the port moving `<curand_philox4x32_x.h>` and `<cooperative_groups/reduce.h>` into `#else` branches.

### Completion checks

- `python3 utils/jargon.py --port faster-gaussian-splatting` -> `jargon: clean`. A fresh clone needs a local `moat-port` branch (`git checkout -B moat-port origin/moat-port`) or jargon cannot resolve `main..moat-port`.
- README: the ROCm build (`PYTORCH_ROCM_ARCH`, ROCm 7.2+ requirement) sits next to the CUDA instructions in Setup and Requirements; `IS_ROCM` in `setup.py` is still `torch.version.hip is not None`.
- `git -C projects/faster-gaussian-splatting/src status --porcelain` -> empty after the build and test run.

### Verdict

**completed**, `linux-gfx1100`, `validated_sha=d3e2266`.
## Validation 2026-10-30 (linux-gfx90a, revalidate at d3e2266)

Requested by jeff after the upstream sync and fix rounds passed review. Platform: AMD Instinct MI250X / MI250 (gfx90a:sramecc+:xnack-), torch 2.16.0a0+git6c3af02, HIP 7.16.26385 (TheRock SDK wheels in the image venv), `HIP_VISIBLE_DEVICES=1`. Everything below ran under `ulimit -c 0`. Fork clone freshly cloned at `moat-port` = `d3e2266399c1c87e35ea9d12049a2c4abac9a7de`; `origin/main` = upstream `d23bb78`.

### Delta classification

`python3 utils/moatlib.py classify faster-gaussian-splatting b0d21d5a1c20e60efc92d7047552f19683cd1b1a d3e2266399c1c87e35ea9d12049a2c4abac9a7de` -> `class=mixed arch_independent=False inert=False` (upstream merge with real kernel changes plus the two HIP fix commits). A full real-GPU revalidation is required; no carry-forward attempt.

### Build (from clean, HIP 7.16)

```bash
export PYTORCH_ROCM_ARCH=gfx90a MAX_JOBS=32
git -C projects/faster-gaussian-splatting/src/FasterGSCudaBackend clean -xdfq
utils/timeit.sh faster-gaussian-splatting compile -- bash -c "cd $PWD/projects/faster-gaussian-splatting/src/FasterGSCudaBackend && python setup.py build_ext --inplace"
```
PASS, 49 s, no errors. `llvm-objdump --offloading` on `_C.cpython-311-x86_64-linux-gnu.so`: 7 bundles, all `hip-amdgcn-amd-amdhsa--gfx90a`. Baseline `b0d21d5` was built the same way in a `git worktree` under `agent_space/fgs_old` (PASS) for the old-vs-new comparison. HIP 7.16 ships `hip_reduce.h`, so this build takes the `__has_include` arm. The fallback arm is covered in the section below.

### GPU tests (scripts in `projects/faster-gaussian-splatting/gpu_tests/`; upstream ships none)

`B` = the head build, `OLD_B` = the b0d21d5 build, one wrapped run:
```bash
utils/timeit.sh faster-gaussian-splatting test -- bash agent_space/run_all.sh
# run_all.sh:
python gpu_tests/run_outputs.py $OLD_B old.pt; python gpu_tests/run_outputs.py $B new.pt; python gpu_tests/run_outputs.py $B new2.pt
python gpu_tests/compare.py old.pt new.pt; python gpu_tests/compare.py new.pt new2.pt
python gpu_tests/new_checks.py $B; python gpu_tests/train_check.py $B; python gpu_tests/det.py $B
```
rc=0, 40 s.
- **new_checks.py: 31/31 PASS.** Philox reference == Random123 KATs; device `add_noise` == Philox4x32-10 + Box-Muller reference to 8.65e-7 over 228 primitives (same figure as gfx942, so the ROCm Philox is bit-exact on gfx90a too); noise mean |.| <= 0.0041, std 0.9982..1.0030, max |corr| 4.30e-3; lanes 0-31 vs 32-63 of each wave64 std 0.9983/1.0021; offset advances; reproducible under `torch.manual_seed`. For the 1001/5000/20000/200000 scenes: inference == training forward (0 diff), training forward deterministic, abs-grad run within run-to-run noise, abs-grad row >= grad-norm row (0 violations), all finite, foreground in all 6 subtile slots (coverage 0.96..1.00).
- **train_check.py: 3/3 PASS.** FusedAdam vs torch.optim.Adam over 20 steps: max abs diff 3.81e-6; relocation_adjustment sane; 300-iteration fit L1 0.1204 -> 0.0080.
- **det.py: 0 diff** run-to-run at 200k and 100k (1920x1080) and 50k (1280x720), training forward and inference.
- **Head run-to-run** (`compare.py new.pt new2.pt`, 84 tensors): images and filter3d bit-identical; worst relL2 3.01e-6 (grad_rotations, 200k).
- **b0d21d5 vs head** (`compare.py old.pt new.pt`, 7 scenes x 12 outputs): images worst relL2 1.38e-6 (200k scene; 1.45e-6 of pixels > 1e-4); gradients worst relL2 6.19e-5 (grad_rotations, 200k), all other scenes <= 1.85e-6; in the 200k grad_rotations case the 100 largest elements carry 99.95% of the squared error (top abs diff 1.67e-2 against |ref|max 104), so the difference sits on a few primitives and is not tile-wide. A wrong-half wave64 ballot would be O(1) over half of every tile. 3D filter `torch.equal` in every scene, with identical inf masks (the `nan` in compare.py's filter3d lines is inf - inf). The dinfo relL2 up to 1.43e-2 is the visibility-count row (row 0) changing by exactly -1 on 5/249/210/871 primitives in the 1001/5000/20000/200000 scenes. Every one of them has zero gradient (row 1 = 0) in both builds. This is the upstream screen-bounds clamp and 16 -> 12 tile-height change that the 2026-10-29 porter entry describes (gfx942 counted 10/221/195/809; the per-primitive bounds use `-ffast-math` float arithmetic, so the boundary cases differ by arch, but each changed entry has the same signature). Row 1 (grad norm) differs only at accumulation-order level.

### The fallback arm (HIP before 7.13), on gfx90a

The 2026-10-30 review left "the full 7.2.x build is owed by the gfx90a and gfx1100 revalidations". This host's image has HIP 7.16 only (no `/opt/rocm`, no conda). I tried a private venv under `agent_space/` with `torch==2.14.1+rocm7.2` from the PyTorch ROCm 7.2 index. The fleet guard refused the `pip` call because it treats pip as changing the shared Python environment, so no ROCm 7.2 torch could be linked or run here. Two checks stand in for it:

1. **ROCm 7.2.4 compile for gfx90a, all 9 device TUs: PASS.** Extracted (`dpkg-deb -x`, no install) `hip-dev`, `hip-runtime-amd`, `hipcc`, `rocm-llvm`, `rocm-device-libs`, `rocm-core`, `hipcub-dev`, `rocprim-dev`, `comgr` and `hsa-rocr-dev` at 7.2.53211.70204 from `repo.radeon.com/rocm/apt/7.2.4` into `agent_space/rocm724`. Each hipified `.hip` file from the build above was compiled with that toolchain and build.ninja's exact `cuda_cflags`/`cuda_post_cflags`, except that the 7.16 SDK include dir becomes `-idirafter` an overlay of it without `hip/`, `hipcub/` and `rocprim/`:
   ```bash
   $R/lib/llvm/bin/clang++ -x hip --rocm-path=$R <cuda_cflags minus the SDK -I> -idirafter agent_space/ovl -c <tu>.hip -o <tu>.o <cuda_post_cflags: ... -std=c++20 -O3 -ffast-math --offload-arch=gfx90a -fno-gpu-rdc>
   ```
   adam, densification_api, mcmc, filter3d, backward, forward, inference, pruning_scores, rasterization_api: 9/9 rc=0 (277 s wrapped). For forward.hip, `-H` shows `hip_runtime.h`, `amd_hip_cooperative_groups.h` and `hipcub.hpp` from 7.2.4 and no `hip_reduce.h`, so the fallback arm was compiled; the object carries a `hipv4-amdgcn-amd-amdhsa--gfx90a` bundle.
2. **Fallback arm at runtime on gfx90a.** Ran the porter's method on this arch: a `git archive HEAD` copy under `agent_space/fb` with the `__has_include` forced to `#if 0` and the fallback names renamed `greater_fb`/`reduce_fb` (call site included), built with HIP 7.16 for gfx90a (PASS), then `run_outputs.py` plus a compare against the real head build. Inference/training images, filter3d and filter3d visibility are bit-identical in all 7 scenes (29/84 tensors bit-equal overall). The rest stay within the real build's own run-to-run noise: fallback-vs-real / run-to-run worst relL2 for grad_means 2.37e-7 / 2.57e-7, grad_scales 1.01e-6 / 2.97e-6, grad_rotations 1.39e-6 / 3.01e-6, grad_opacities 2.32e-7 / 2.38e-7, grad_sh0 2.55e-7 / 2.82e-7, grad_shrest 2.52e-7 / 2.77e-7, dinfo 1.87e-7 / 1.98e-7, pruning 2.00e-6 / 2.40e-6. `tile_max_n_processed` drives the backward per-tile early exit, so a wrong tile max would show as O(1) gradient loss.

Still not done on gfx90a: linking and running against a real ROCm 7.2.x runtime and torch. That needs a host or job with a ROCm 7.2 torch environment, or a `--build` dispatch with its own `$FLEET_VENV`. linux-gfx1100's revalidation can also cover it if that host still runs ROCm 7.2.

### CUDA no-regression gate

Not run: this host has no CUDA toolkit (no `nvcc`, no `/opt/conda`), and the validator role skips the gate on such hosts. It is still owed at `d3e2266` by the first Linux host that has the toolkit. The CUDA path is byte-identical to 7a49973's, which only moved two includes into `#else` branches.

### Completion checks

- `python3 utils/jargon.py --port faster-gaussian-splatting` -> `jargon: clean` (local `main` branch created from `origin/main` first).
- README: the ROCm build sits beside the CUDA one (`PYTORCH_ROCM_ARCH`, ROCm pip command, "ROCm ... 7.2 or newer recommended"). The 7.2 claim holds at compile level on gfx90a per the fallback section above.
- `git -C projects/faster-gaussian-splatting/src status --porcelain` -> empty, after deleting the `_C...so.N.{hip-amdgcn,host}-*` bundle files that my `llvm-objdump --offloading` call extracted and removing the baseline worktree.

### Verdict

**completed**, `linux-gfx90a`, `validated_sha=d3e2266399c1c87e35ea9d12049a2c4abac9a7de`: real-GPU pass on the HIP 7.16 build (31/31, 3/3, determinism 0 diff, numerics vs b0d21d5 explained). The 7.2.x fallback arm passed a 7.2.4 compile for gfx90a and a forced runtime check on gfx90a. The full 7.2.x runtime build is still open, see above.

## CUDA gate 2026-10-30 (V100, CUDA 12.9)

CUDA no-regression gate at head d3e2266399c1 (fork `moat-port`), owed since 7a49973. Run on an NVIDIA Tesla V100-SXM2-32GB (driver 575.57.08), nvcc 12.9.86, gcc 13.2, Python 3.12, with a CUDA torch in a scratch venv (`pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu121`, plus `numpy<2 setuptools wheel ninja`), the recipe from Validation 2026-08-08. Upstream base for comparison: d23bb784d8 (fork `main`, the merge base). Fresh clones, `ulimit -c 0`.

Build (identical for port and base):
```
cd FasterGSCudaBackend
CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST="7.0;8.0" MAX_JOBS=12 python setup.py build_ext --inplace
```
**PASS** at both shas. `cuobjdump --list-elf _C*.so`: 9 sm_70 + 9 sm_80 cubins at both. Warnings: the port's log has 84 extra `warning #3189-D: "module" is parsed as an identifier rather than a keyword` lines from torch 2.3's own headers (`torch/python.h`, `any_module_holder.h`); these come from the port's `-std=c++20` (upstream builds nvcc as c++17) and are the only warning text unique to the port. Harmless, but a visible CUDA-build difference reviewers may want to know about.

Runtime on the V100 (extra evidence). Check script, same inputs on both builds: 3 random scenes (500 / 5000 / 20000 Gaussians, 256x256, antialiasing on/off, active SH bases 1/16/4), `rasterize` (inference) plus `diff_rasterize` forward and backward with a random upstream gradient and a (3, N) densification buffer:
- Port and base both: all images finite, all gradients finite, same lit-pixel counts, same visible/nonzero-grad counts.
- Inference image and training forward image: **bit-identical port vs base** for all 3 scenes.
- Gradients and densification info: differ by atomic-accumulation order only. Port-vs-base max rel diff is at the base's own run-to-run noise (base vs a second base run): e.g. n5000 grad_means 2.76e-3 vs 2.78e-3, grad_scales 5.55e-3 vs 5.57e-3; n20000 grad_scales 7.90e-4 vs 7.52e-4; all other gradients 1e-7..1e-5 on both sides. The largest port/base-noise ratio is n500 grad_scales (6.7e-5 vs 5.8e-6), still a float-reorder magnitude.

Result: CUDA gate **PASS** at d3e2266.

## Porter 2026-10-31 (linux-gfx1100) -- hipRAND Philox gate, commit 99d68f9

Requested by jeff: hipRAND is gaining `hiprand_Philox4x32_10(uint4 counter, uint2 key)` (ROCm/rocm-libraries PR #14808, hipRAND 3.5.0 / rocRAND 5.3.0; still open, head 9b5027b2, at the time of this round). His ruling: use it when available, a newer ROCm requirement is fine if documented. Platform: AMD Radeon Pro W7800 48GB (gfx1100), torch 2.16.0a0+git6c3af02, HIP 7.16.26385 (TheRock SDK wheels, hipRAND 3.4.0 = `HIPRAND_VERSION 300400`), `HIP_VISIBLE_DEVICES=0`, everything under `ulimit -c 0`.

### Change (99d68f9, one commit on d3e2266, fast-forward push)

- `kernels_mcmc.cuh`, ROCm branch: `#include <hiprand/hiprand_version.h>`; `#if HIPRAND_VERSION >= 300500` include `<hiprand/hiprand_kernel.h>` (the library function), `#else` the existing local copy (comment now says "hipRAND before 3.5.0"). CUDA `#else` branch untouched. The macro is `HIPRAND_VERSION` in `hiprand/hiprand_version.h`, encoded `major*100000 + minor*100 + patch` (from `hiprand_version.h.in` and hipRAND's CMakeLists `hiprand_VERSION_NUMBER`); the header exists in every hipRAND the README's ROCm 7.2+ covers. Hipify keeps the gate working: it renames both the local definition and the call to `hiprand_Philox4x32_10`, so with 3.5.0 the copy is compiled out and the call binds to hipRAND's `QUALIFIERS` (`__forceinline__ __device__`) function; a missed gate would be a redefinition error, not a silent mix.
- README Requirements, AMD bullet: "hipRAND 3.5.0 or newer provides the Philox block function, while older ROCm uses a bundled copy with identical output".

### Cost on the 3.5.0 path (for the reviewer and jeff)

`hiprand_kernel_rocm.h` includes `rocrand/rocrand_kernel.h`, i.e. every rocRAND device generator. In the mcmc TU that keeps `d_xorwow_jump_matrices`, `d_xorwow_sequence_jump_matrices` (0x19000 each), `d_lfsr113_*_jump_matrices` (0x10000 each), `d_A1P127`/`d_A2P127` and friends: the gfx1100 code object grows 22 KB -> 388 KB, `_C.so` 19.47 MB -> 19.84 MB, plus four `-Wnan-infinity-disabled` warnings from `rocrand_normal.h` under `-ffast-math` (same class as torch's existing ones). Kernel code is unchanged apart from register numbering. There is no lighter hipRAND header for the block function; calling `rocrand_philox4x32_10` from `<rocrand/rocrand_philox4x32_10.h>` would avoid the tables but skips hipRAND, which is not what was ruled. Left as is; a hipRAND follow-up could expose the function in a lighter header.

### Builds

```bash
export PYTORCH_ROCM_ARCH=gfx1100
git -C projects/faster-gaussian-splatting/src/FasterGSCudaBackend clean -xdfq
utils/timeit.sh faster-gaussian-splatting compile -- bash -c "cd $PWD/projects/faster-gaussian-splatting/src/FasterGSCudaBackend && python setup.py build_ext --inplace"
```
PASS, rc=0, 360 warning lines, the same count as the d3e2266 baseline (built the same way in a `git worktree` at `agent_space/fgs_old`).

hipRAND 3.5.0 path: PR #14808 head 9b5027b fetched sparse (`git fetch --depth 1 --filter=blob:none origin pull/14808/head`, cone `projects/rocrand projects/hiprand`) into `agent_space/rl`, then built and installed into a scratch prefix (2m17s wall, no tests):
```bash
SDK=/opt/python-3.11-venv/lib/python3.11/site-packages/_rocm_sdk_devel; P=agent_space/hr-prefix
cmake -S rl/projects/rocrand -B b-rocrand -G Ninja -DCMAKE_CXX_COMPILER=$SDK/bin/amdclang++ -DCMAKE_PREFIX_PATH=$SDK -DROCM_PATH=$SDK -DGPU_TARGETS=gfx1100 -DBUILD_TEST=OFF -DBUILD_BENCHMARK=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$P
cmake --build b-rocrand -j16 && cmake --install b-rocrand
cmake -S rl/projects/hiprand -B b-hiprand -G Ninja -DCMAKE_CXX_COMPILER=$SDK/bin/amdclang++ -DCMAKE_PREFIX_PATH="$P;$SDK" -DROCM_PATH=$SDK -DGPU_TARGETS=gfx1100 -DBUILD_TEST=OFF -DBUILD_BENCHMARK=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$P
cmake --build b-hiprand -j16 && cmake --install b-hiprand
```
Installed `HIPRAND_VERSION 300500`, `ROCRAND_VERSION 500300`. A copy of the committed tree (`git ls-files` tarred into `agent_space/fgs_hr`) with `$P/include` prepended to `include_dirs` in setup.py (extension include dirs come before torch's and the SDK's on the command line) built rc=0. Do not point a hipRAND build's `CMAKE_INSTALL_PREFIX` at the shared SDK: an older `/tmp/hrp` build on this host from another job had done that in its cache.

### GPU tests

Scripts: `gpu_tests/` plus two scratch helpers in `agent_space/`: `noise_dump.py` (add_noise for n=37/100003/1000000 with random scales, rotations, opacities, seeds 1 / 1234567 / 2^40+99, three calls each so the offset advances: 9 tensors) and `bitcmp.py` (byte-level equality).
```bash
utils/timeit.sh faster-gaussian-splatting test -- bash -c "ulimit -c 0; python agent_space/noise_dump.py $OLD_B noise_old.pt && python agent_space/noise_dump.py $B noise_new.pt && python agent_space/bitcmp.py noise_old.pt noise_new.pt; python $G/run_outputs.py $OLD_B old.pt && python $G/run_outputs.py $B new.pt && python $G/run_outputs.py $B new2.pt && python $G/compare.py old.pt new.pt; python $G/compare.py new.pt new2.pt; python $G/new_checks.py $B; python $G/train_check.py $B; python $G/det.py $B"
```
Local-copy path (hipRAND 3.4.0), rc=0:
- mcmc TU gfx1100 ISA (`llvm-objdump -d` of the extracted bundle) identical to d3e2266's, 670 lines.
- add_noise: **9/9 tensors bit-identical** to d3e2266.
- run_outputs, 84 tensors: images, filter3d, filter3d_vis bit-identical old vs new. Gradients/dinfo/pruning are atomic-order nondeterministic: 29/84 tensors bit-equal old-vs-new and also 29/84 new-vs-new2. Worst relL2 old-vs-new / new-vs-new2: grad_means 2.19e-7 / 2.69e-7, grad_scales 2.26e-6 / 2.21e-6, grad_rotations 2.81e-6 / 3.06e-6, grad_opacities 2.75e-7 / 2.92e-7, grad_sh0 3.07e-7 / 2.59e-7, grad_shrest 3.09e-7 / 2.57e-7, dinfo 1.71e-7 / 2.01e-7, pruning 2.87e-7 / 3.20e-7.
- new_checks 31/31 (add_noise vs Philox + Box-Muller reference 8.65e-7, as before), train_check 3/3 (L1 0.1204 -> 0.0080), det.py 0 diff on all 3 scenes.

hipRAND 3.5.0 path (`agent_space/fgs_hr` build), rc=0:
- add_noise: **9/9 tensors bit-identical** to d3e2266, so the library function matches the local copy bit for bit.
- run_outputs vs d3e2266: images and filter3d bit-identical, gradients within run-to-run noise (worst grad_rotations 1.77e-6 vs 3.08e-6 run-to-run).
- new_checks 31/31, train_check 3/3, det.py 0 diff.

### CUDA no-regression gate (changed TU, CUDA 12.8)

NVIDIA redist 12.8.0: `redistrib_12.8.0.json` from developer.download.nvidia.com, then `cuda_nvcc` 12.8.61, `cuda_cudart` 12.8.57, `cuda_cccl` 12.8.55, `libcurand` 10.3.9.55 linux-x86_64 archives, `sha256sum -c` against the manifest's sha256 values: 4/4 OK. Extracted into `agent_space/cuda128`. mcmc.cu needs no torch headers, so:
```bash
nvcc -std=c++20 -O3 -use_fast_math -lineinfo -IFasterGSCudaBackend/utils -IFasterGSCudaBackend/densification/include -gencode arch=compute_70,code=sm_70 -gencode arch=compute_80,code=sm_80 -c FasterGSCudaBackend/densification/src/mcmc.cu -Xcompiler -Wall
```
rc=0 at d3e2266 and at 99d68f9 (gcc 13.3; only the sm_70 deprecation notice). `-arch=sm_80 -ptx` output is byte-identical between the two (454 lines). This is a compile gate on the changed TU only, no NVIDIA GPU run; the CUDA preprocessor path is textually unchanged.

### Completion checks

- `python3 utils/jargon.py --port faster-gaussian-splatting` -> `jargon: clean`; `utils/prose.py` on the commit message -> clean.
- `git -C projects/faster-gaussian-splatting/src status --porcelain` -> empty.
- Pushed `d3e2266..99d68f9`, fast-forward, no upstream PR recorded (`pr-state` -> none).

### State

`advance-head 99d68f9`, linux-gfx1100 `porting -> ported`; the project goes to the reviewer next, and every platform validated at d3e2266 owes revalidation at 99d68f9 after review. Once PR #14808 merges and ships in a ROCm release, a validator with that ROCm exercises the 3.5.0 path with no scratch prefix.

## Review 2026-10-31 (reviewer, linux-gfx1100) -- 99d68f9 (hipRAND Philox gate) -> review-passed, with one publication condition

Scope: `git diff d3e2266..99d68f9`, `kernels_mcmc.cuh` (+5/-1) and README (one bullet). No code defects found. One condition, recorded so whoever drafts the upstream PR checks it first.

### Condition (before the upstream PR is drafted): the 300500 threshold rests on an unmerged hipRAND PR

`kernels_mcmc.cuh:10` gates on `HIPRAND_VERSION >= 300500`. The encoding is right: `hiprand_version.h.in` defines `HIPRAND_VERSION @hiprand_VERSION_NUMBER@`, and hipRAND's CMakeLists computes it as `major*100000 + minor*100 + patch` (3.5.0 -> 300500; the SDK's 3.4.0 header says 300400). The threshold holds only while the hipRAND version bump and the function arrive together, and today they do so only in ROCm/rocm-libraries PR #14808, which is still open (head 9b5027b2). That PR bumps `VERSION_STRING` 3.4.0 -> 3.5.0 and adds `hiprand_Philox4x32_10` in the same change. `develop` and every `release/therock-*` branch (7.12 through 10.2) report 3.4.0 or lower, so no hipRAND lacking the function reports 300500 yet. If another change bumps develop to 3.5.0 before #14808 lands, or #14808 lands under a different version, a TheRock nightly would report 300500 without the function. The build would then fail at compile time with an undeclared `hiprand_Philox4x32_10`, because the local copy is compiled out; it fails loudly, never silently with the wrong function. The commit body's "hipRAND 3.5.0 adds it" is also only true once #14808 merges as written. Before the upstream PR is drafted, confirm #14808 merged with 3.5.0 (or move the threshold and the README/commit text to the version it shipped in). If the version link proves fragile, a non-template library function beats a local `template <class = void>` fallback in overload resolution. That would detect the function without the version number, but it is a design change from the ruled version gate and is jeff's call.

### Fact-checked, no finding

- Hipify (torch 2.16 `hipify_python`, same arguments as `CUDAExtension`, run on `git archive` copies in `agent_space/hip`): the only hipified file that differs between d3e2266 and 99d68f9 is `kernels_mcmc_hip.cuh`. In it, the 3.5.0 arm includes `<hiprand/hiprand_kernel.h>`, the `#else` arm is the unchanged local copy renamed to `hiprand_Philox4x32_10`, and the call site (line 147) is `hiprand_Philox4x32_10`. `hiprand_version.h` and the gate pass through untouched.
- CUDA: the `#else` CUDA branch (`<curand_philox4x32_x.h>`) is textually unchanged; the porter's sm_80 PTX is byte-identical.
- `<hiprand/hiprand_version.h>` is now included unconditionally on ROCm, where d3e2266 included no hipRAND header. That is safe because torch's own installed headers (`ATen/native/hip/DistributionTemplates.h`, `Randperm.cuh`) already require hipRAND, so any environment that can build this extension has it.
- Lookup tables on the 3.5.0 path: they survive because rocRAND declares them `static const __device__` and device globals are registered with the host; this is the same cost every `hiprand_kernel.h` user, torch included, pays. No narrower hipRAND include exists: the function lives only in `hiprand_kernel_rocm.h`, which unconditionally includes `<rocrand/rocrand_kernel.h>`. Measured on gfx1100 with the porter's two builds (3.4.0 tree vs `fgs_hr`, three fresh processes each, `ulimit -c 0`): import 3.3 vs 3.4 ms; first `add_noise` launch, which includes code-object load, 0.73-0.90 vs 1.45-1.70 ms; steady-state launch 0.037 vs 0.038 ms; `_C.so` 19.47 vs 19.84 MB. About 1 ms once per process, nothing per launch: not worth a deviation from hipRAND.
- README: accurate; it adds no requirement because older ROCm keeps the bundled copy.
- Commit: `[ROCm]` title 64 chars, AI-assistance disclosure, fenced Test Plan, no trailer; `python3 utils/jargon.py --port faster-gaussian-splatting` -> `jargon: clean`. Fork clone status clean.

### State

`review-passed`. Every platform validated at d3e2266 or earlier owes revalidation at 99d68f9.

## Validation 2026-10-31 (linux-gfx1100, revalidate at 99d68f9)

Requested by jeff after Review 2026-10-31 passed 99d68f9 (hipRAND Philox gate). Platform: AMD Radeon Pro W7800 48GB (gfx1100, RDNA3, wave32), torch 2.16.0a0+git6c3af02, HIP 7.16.26385 (TheRock SDK wheels in the image venv), hipRAND 3.4.0 (`HIPRAND_VERSION 300400`), `HIP_VISIBLE_DEVICES=0`, everything under `ulimit -c 0`. Fork freshly cloned, `moat-port` = `99d68f9bfb5348c3472bd34ae46a0e57d31f2fc0`.

Trigger: `validated_sha=d3e2266` -> `head_sha=99d68f9`. `moatlib.py classify faster-gaussian-splatting d3e2266 99d68f9` -> `class=mixed arch_independent=False inert=False` (`kernels_mcmc.cuh: mixed (token count differs)`). Full real-GPU run as jeff asked, plus a binary comparison as extra evidence.

Coverage: this SDK has hipRAND 3.4.0, so this build compiles the `#else` arm (bundled Philox copy). The 3.5.0 arm (`hiprand/hiprand_kernel.h`) was exercised only by the porter's scratch-prefix build of the unmerged ROCm/rocm-libraries PR #14808 (Porter 2026-10-31); it is not re-run here. The Review 2026-10-31 publication condition (confirm #14808 merged as hipRAND 3.5.0 before drafting the upstream PR) still stands.

### Build

The README recipe is the `PYTORCH_ROCM_ARCH=gfx1100` pip command with `--no-build-isolation`. That would install into the shared image venv, so the same `setup.py` was built in place, as on earlier platforms:
```bash
export PYTORCH_ROCM_ARCH=gfx1100 MAX_JOBS=16
git -C projects/faster-gaussian-splatting/src/FasterGSCudaBackend clean -xdfq
utils/timeit.sh faster-gaussian-splatting compile -- bash -c "cd $PWD/projects/faster-gaussian-splatting/src/FasterGSCudaBackend && python setup.py build_ext --inplace"
```
PASS, rc=0, 36 s, 378 warning lines. The d3e2266 baseline, built the same way in a `git worktree` at `agent_space/fgs_old`, has rc=0 and the same 378. `llvm-objdump --offloading` (from `_rocm_sdk_core/lib/llvm/bin`, run on a copy under `agent_space/`): 7 bundles, all `hip-amdgcn-amd-amdhsa--gfx1100`.

Binary comparison, head vs d3e2266: `utils/codeobj_diff.py` hardcodes `/opt/rocm/llvm/bin`, which this image does not have (`FileNotFoundError: /opt/rocm/llvm/bin/llvm-nm`), so I ran the same comparison by hand with the SDK's llvm tools. `llvm-objdump -d --no-show-raw-insn` of each of the 7 extracted gfx1100 code objects: **7/7 disassembly identical**, including bundle 1, the mcmc TU (669 lines, 6 `add_noise` references). The bundle bytes differ, and so does `llvm-nm -D --defined-only` on `_C.so`, but only in the nine `__hip_cuid_*` symbols. Those are hashes of the source path, and the two builds were in different directories. On a hipRAND before 3.5.0 the device program is therefore unchanged on gfx1100. The GPU run below was done anyway.

### GPU tests (`projects/faster-gaussian-splatting/gpu_tests/` plus two helpers)

The helpers are rewritten from the porter's description: `noise_dump.py` (add_noise for n = 37 / 100003 / 1000000 with random scales, rotations, opacities and means, seeds 1 / 1234567 / 2^40+99, three calls per seed so the offset advances: 27 tensors) and `bitcmp.py` (byte equality). Both are scratch files in `agent_space/scripts/`.
```bash
utils/timeit.sh faster-gaussian-splatting test -- bash -c "ulimit -c 0; cd $O; python $S/noise_dump.py $OLD_B noise_old.pt && python $S/noise_dump.py $B noise_new.pt && python $S/bitcmp.py noise_old.pt noise_new.pt; python $G/run_outputs.py $OLD_B old.pt && python $G/run_outputs.py $B new.pt && python $G/run_outputs.py $B new2.pt && python $G/compare.py old.pt new.pt > cmp_old_new.txt; python $G/compare.py new.pt new2.pt > cmp_new_new2.txt; python $G/new_checks.py $B; python $G/train_check.py $B; python $G/det.py $B"
```
rc=0, 27 s wall. Every sub-step rc=0.

- **add_noise bit-identity vs d3e2266: 27/27 tensors bit-identical.**
- **new_checks.py: 31/31 PASS.** Philox reference == Random123 KATs; device `add_noise` == Philox4x32-10 + Box-Muller reference to 8.65e-7 over 228 primitives (same as gfx942, gfx90a and the earlier gfx1100 runs); mean |.| <= 0.0041, std 0.9982..1.0030, max |corr| 4.30e-3; lane halves std 0.9983/1.0021; offset advances; reproducible under `torch.manual_seed`. On 4 scenes: inference == training forward (0 diff), training forward deterministic, abs-grad within 10x run-to-run (worst ratio is the 200k scene, 4.68e-6 vs 1.08e-6; the others are <= 1.5x), triangle inequality 0 violations, all finite, subtile coverage 0.96..1.00.
- **train_check.py: 3/3 PASS.** FusedAdam vs torch.optim.Adam over 20 steps: max abs 3.87e-6; relocation_adjustment sane; 300-iteration fit L1 0.1204 -> 0.0080.
- **det.py: 3/3, 0 diff** (0 px) for training forward and inference at 200k/100k 1920x1080 and 50k 1280x720.
- **run_outputs, d3e2266 vs head (84 tensors):** `torch.equal` holds for 29/84 old-vs-new and 29/84 new-vs-new2. That covers images, filter3d (inf entries included) and filter3d_vis in all 7 scenes; the porter's run also had 29/84. The rest are gradients, dinfo and pruning, which accumulate through float atomics. Worst relL2 old-vs-new / new-vs-new2: grad_means 2.61e-7 / 2.48e-7, grad_scales 4.96e-6 / 2.75e-6, grad_rotations 1.59e-6 / 2.88e-6, grad_opacities 2.32e-7 / 2.73e-7, grad_sh0 2.87e-7 / 2.82e-7, grad_shrest 2.86e-7 / 2.80e-7, dinfo 1.79e-7 / 2.03e-7, pruning 3.34e-7 / 1.97e-7. The grad_scales and pruning old-vs-new figures exceed this run's single run-to-run sample by less than 2x. The device ISA is identical, so these can only be atomic ordering; they also sit inside the Validation 2026-10-30 run-to-run range on this arch (worst gradient relL2 3.82e-6). Unlike the b0d21d5 -> d3e2266 comparison there is no dinfo row-0 shift, because 99d68f9 does not touch the rasterizer.

Compared with earlier platforms at d3e2266: gfx1100 (Validation 2026-10-30) and gfx90a both had 31/31, 3/3, 0-diff determinism, Adam 3.87e-6 / 3.81e-6, L1 final 0.0081 / 0.0080, and the same 8.65e-7 Philox error. Every figure here matches.

Failures: none.

### CUDA no-regression gate

Not run here: this host has no CUDA toolkit (no `nvcc`, no `/opt/conda`). Already covered at this head: the porter compiled the only changed TU (`mcmc.cu`) with nvcc 12.8 for sm_70/sm_80 at d3e2266 and 99d68f9, both rc=0, and the sm_80 PTX is byte-identical. The full CUDA build gate passed at d3e2266 (CUDA gate 2026-10-30, V100). The CUDA preprocessor branch is textually unchanged by 99d68f9.
## Validation 2026-10-31 (linux-gfx942, port-ready at 99d68f9)

Requested by jeff after the hipRAND Philox gate round (d3e2266 -> 99d68f9) passed review. Platform: AMD Instinct MI300X HF (gfx942:sramecc+:xnack-, wave64), torch 2.16.0a0+git6c3af02, HIP 7.16.26385 (TheRock SDK wheels in the image venv, hipRAND 3.4.0, so this build compiles the bundled Philox copy, not the hipRAND 3.5.0 arm), `HIP_VISIBLE_DEVICES=3`. Everything below ran under `ulimit -c 0`. This is gfx942's first validation record; it is a full real-GPU run.

### Build

Fresh clone of the fork, `moat-port` = `99d68f9bfb5348c3472bd34ae46a0e57d31f2fc0`. The README recipe is `PYTORCH_ROCM_ARCH=<gfx> pip install ... --no-build-isolation`; the image venv is shared (the fleet guard refuses pip there), so it was run as the equivalent in-place `setup.py` build (same `setup.py`, no install):
```bash
export PYTORCH_ROCM_ARCH=gfx942 MAX_JOBS=56
git -C projects/faster-gaussian-splatting/src/FasterGSCudaBackend clean -xdfq
utils/timeit.sh faster-gaussian-splatting compile -- bash -c "cd $PWD/projects/faster-gaussian-splatting/src/FasterGSCudaBackend && python setup.py build_ext --inplace"
```
PASS, rc=0, 33 s, 378 warning lines. The baseline `d3e2266` was built the same way in a `git worktree` at `agent_space/fgs_old`: rc=0, also 378 warning lines. `llvm-objdump --offloading` (from `_rocm_sdk_core/lib/llvm/bin`, run on copies under `agent_space/co`) shows 7 bundles in each `_C.so`, all `hip-amdgcn-amd-amdhsa--gfx942`.

Device code, d3e2266 vs 99d68f9: `utils/codeobj_diff.py` cannot run in this image (it hardcodes `/opt/rocm/llvm/bin/llvm-nm`, and there is no `/opt/rocm`), so I did the same check by hand. `llvm-objdump -d --no-show-raw-insn` of each of the 7 gfx942 code objects is textually **identical** between the two builds (3/4/3/67/72/71/71 kernels), the mcmc object included. On hipRAND 3.4.0 the gate selects the bundled copy, which compiles to the same ISA as before, the same result gfx1100 reported.

### GPU tests (`projects/faster-gaussian-splatting/gpu_tests/` plus two scratch helpers)

`agent_space/noise_dump.py` calls `add_noise` for n = 37 / 100003 / 1000000 with random scales, rotations and opacities, seeds 1 / 1234567 / 2^40+99, three calls per seed so the Philox offset advances: 27 tensors. `agent_space/bitcmp.py` compares them as int32 bit patterns.
```bash
utils/timeit.sh faster-gaussian-splatting test -- bash agent_space/run_all.sh
# run_all.sh (ulimit -c 0):
python noise_dump.py $OLD_B noise_old.pt && python noise_dump.py $B noise_new.pt && python bitcmp.py noise_old.pt noise_new.pt
python $G/run_outputs.py $OLD_B old.pt && python $G/run_outputs.py $B new.pt && python $G/run_outputs.py $B new2.pt
python $G/compare.py old.pt new.pt; python $G/compare.py new.pt new2.pt
python $G/new_checks.py $B; python $G/train_check.py $B; python $G/det.py $B
```
rc=0, 39 s.

- **add_noise bit identity vs d3e2266: 27/27 tensors bit-identical.**
- **new_checks.py: 31/31 PASS.** Device `add_noise` matches the Philox4x32-10 + Box-Muller reference to 8.65e-7 over 228 primitives (the same figure as gfx90a, gfx1100 and the earlier gfx942 porter run); mean |.| <= 0.0041, std 0.9982..1.0030, max |corr| 4.30e-3; wave64 lanes 0-31 vs 32-63 std 0.9983 / 1.0021; offset advances; reproducible under `torch.manual_seed`. In all 4 rasterizer scenes: inference == training forward (0 diff), training forward deterministic, abs-grad run within run-to-run noise, abs-grad row >= grad-norm row (0 violations), all finite, foreground in all 6 subtile slots (coverage 0.96..1.00).
- **train_check.py: 3/3 PASS.** FusedAdam vs torch.optim.Adam over 20 steps: max abs 3.10e-6 (gfx90a 3.81e-6, gfx1100 3.87e-6); relocation_adjustment sane; 300-iteration fit with MCMC noise, L1 0.1204 -> 0.0081 (gfx1100 0.0081, gfx90a 0.0080).
- **det.py: 0 diff** (0 px) run-to-run for training forward and inference at 200k / 100k (1920x1080) and 50k (1280x720).
- **run_outputs, d3e2266 vs 99d68f9** (7 scenes x 12 outputs = 84 tensors): inference image, training image, filter3d and filter3d_vis bit-identical in all scenes, inf masks included. 30/84 tensors are bit-equal old-vs-new, and 29/84 new-vs-new2. Worst relL2 old-vs-new / new-vs-new2, every one on the 200k 1920x1080 scene: grad_means 3.56e-7 / 3.26e-7, grad_scales 8.59e-6 / 2.23e-6, grad_rotations 3.68e-6 / 2.35e-6, grad_opacities 3.11e-7 / 3.75e-7, grad_sh0 3.19e-7 / 3.16e-7, grad_shrest 3.17e-7 / 3.17e-7, dinfo 2.35e-7 / 2.70e-7, pruning 4.77e-6 / 4.29e-6. dinfo shows no visibility-count change; that change came with the upstream sync, and both builds already contain it.
- **grad_scales 8.59e-6 against 2.23e-6 run-to-run, explained.** The device code is identical (above), so this can only be the atomic-accumulation-order nondeterminism the backward pass always has. To confirm, I ran 4 more head runs (6 in total). On the 200k scene, the 15 same-build pairs span relL2 1.17e-6..5.18e-6 for grad_scales, and the d3e2266 run against each of the 6 head runs spans 4.10e-6..8.86e-6: overlapping ranges, with the single d3e2266 sample sitting at the noisy end. The top 100 elements carry 99.88% of the old-vs-new squared error, so a few primitives account for it, not a tile- or wave-wide pattern. A wave64 defect would be O(1) across half of every tile. grad_rotations (1.30e-6..3.55e-6 same-build vs 1.85e-6..3.69e-6 old-vs-new) and pruning (3.02e-6..7.35e-6 vs 2.16e-6..6.03e-6) behave the same way.

Comparison with the earlier platforms at d3e2266: gfx90a and gfx1100 reported the same 31/31, 3/3, 0-diff determinism, the same 8.65e-7 Philox error and the same noise statistics. gfx942 gradient noise (worst run-to-run 2e-6..7e-6) is in the range of gfx1100 (3.8e-6) and gfx90a (3.0e-6 run-to-run; gfx90a's 6.2e-5 old-vs-new spanned the upstream merge, which this delta does not).

### CUDA no-regression gate

Not run here: this host has no CUDA toolkit (no `nvcc`, no `/opt/conda`). It is already covered at this delta. The full CUDA gate passed at d3e2266 (V100, CUDA 12.9, see above), and the 99d68f9 porter round compiled the only changed TU, `mcmc.cu`, with nvcc 12.8 for sm_70/sm_80, with byte-identical sm_80 PTX between d3e2266 and 99d68f9. The CUDA preprocessor path is textually unchanged.

### Not covered by this run

- The hipRAND 3.5.0 arm (`HIPRAND_VERSION >= 300500`): this image ships hipRAND 3.4.0. gfx1100 covered it with a scratch build of ROCm/rocm-libraries PR #14808. The reviewer's publication condition (confirm #14808 merged as 3.5.0 before the upstream PR is drafted) still stands.
- The `hip_reduce.h` fallback arm (HIP before 7.13): HIP 7.16 takes the `__has_include` arm. gfx90a covered the fallback at compile level (ROCm 7.2.4) and with a forced runtime check.

### Completion checks

- `python3 utils/jargon.py --port faster-gaussian-splatting` -> `jargon: clean`.
- README: the ROCm build sits next to the CUDA one in Setup (`PYTORCH_ROCM_ARCH` pip command), and Requirements carries the ROCm 7.2+ and hipRAND 3.5.0 bullet.
- `git -C projects/faster-gaussian-splatting/src status --porcelain` -> empty after removing the baseline worktree; the offload bundles were extracted from copies under `agent_space/`.

### Verdict

**completed**, `linux-gfx1100`, `validated_sha=99d68f9bfb5348c3472bd34ae46a0e57d31f2fc0`. This covers the bundled-Philox (hipRAND < 3.5.0) arm. The 3.5.0 arm is still backed only by the porter's scratch build of the unmerged #14808.
- README: the ROCm build sits next to the CUDA one in Setup (`PYTORCH_ROCM_ARCH`), and Requirements carries the ROCm 7.2+ and hipRAND 3.5.0 notes.
- `git -C projects/faster-gaussian-splatting/src status --porcelain` -> empty, after removing the baseline worktree. The objdump extractions were made on copies under `agent_space/`.

### Verdict

**completed**, `linux-gfx942`, `validated_sha=99d68f9bfb5348c3472bd34ae46a0e57d31f2fc0`.

## Validation 2026-10-31 (windows-gfx1151, port-ready at 99d68f9)

Requested by jeff. Platform: AMD Radeon 8060S (gfx1151, RDNA3.5, wave32 APU), Windows 11, torch 2.12.0+rocm7.14.0a20260519 (`agent_space/torch_venv`, Python 3.13), env from `agent_space/win_torch_env.sh` (clang-cl host, `HIP_DEVICE_LIB_PATH`, MSVC link.exe first), `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0`, one GPU process at a time. Fork cloned fresh, `moat-port` = `99d68f9bfb5348c3472bd34ae46a0e57d31f2fc0`, no source edit. The ROCm here is 7.14 with a hipRAND older than 3.5.0, so the bundled-Philox arm was compiled; the hipRAND 3.5.0 arm stays covered only by the porter's scratch build of PR #14808.

### Build
```bash
source agent_space/win_torch_env.sh; export MAX_JOBS=16
utils/timeit.sh faster-gaussian-splatting compile -- "$TORCH_PY" -m pip install -e projects/faster-gaussian-splatting/src/FasterGSCudaBackend --no-build-isolation
```
PASS, rc=0, 71 s from clean. `_C.cp313-win_amd64.pyd` built. The d3e2266 baseline (fork `git worktree`, `setup.py build_ext --inplace`, removed afterwards) also built, rc=0, 52 s.

### Tests (GPU, real hardware; `projects/faster-gaussian-splatting/gpu_tests/` plus two scratch helpers in `agent_space/fgs99/`)
`noise_dump.py` (add_noise for n = 37 / 100003 / 1000000, seeds 1 / 1234567 / 2^40+99, 3 calls each, 27 tensors) and `bitcmp.py` rewritten for this host. Run one script at a time with `$TORCH_PY <script> <FasterGSCudaBackend dir>`, all rc=0:
- **add_noise bit identity vs d3e2266: 27/27 tensors bit-identical.**
- **new_checks.py: 31/31 PASS.** add_noise vs Philox4x32-10 + Box-Muller reference 8.65e-7 over 228 primitives (identical to every Linux arch); std 0.9982..1.0030, max |corr| 4.30e-3; offset advances; reproducible; 4 rasterizer scenes: inference == training forward (0 diff), deterministic, triangle inequality 0 violations, all finite, coverage 0.96..1.00.
- **train_check.py: 3/3 PASS.** FusedAdam vs torch.optim.Adam max abs 3.73e-6 (gfx942 3.10e-6, gfx90a 3.81e-6, gfx1100 3.87e-6); 300-iteration fit L1 0.1204 -> 0.0080.
- **det.py: 3/3, 0 diff** (0 px) at 200k/100k 1920x1080 and 50k 1280x720.
- **run_outputs d3e2266 vs head (84 tensors):** inference, train_image, filter3d_vis bit-identical (filter3d non-finite entries are the expected inf masks); gradients, dinfo, pruning differ by atomic order only. Worst relL2 old-vs-new 2.53e-6 (grad_rotations, 200k scene), new-vs-new2 2.89e-6; grad_scales 2.32e-6 / 2.43e-6. This is inside the Linux run-to-run range (gfx1100 3.8e-6, gfx942 2e-6..7e-6).

Same figures as the Linux validations at this head (31/31, 3/3, 0-diff, 8.65e-7, L1 0.0080) and as the earlier laptop run at b0d21d5. No crash, hang, DLL or runtime error; nothing skipped. Failures: none.

### CUDA gate
Not run (Windows host, no toolkit); recorded at this head by the Linux rounds (mcmc.cu nvcc 12.8 sm_70/sm_80, sm_80 PTX byte-identical; full gate at d3e2266, V100).

### Completion checks
`utils/jargon.py --port faster-gaussian-splatting` -> clean. README carries the ROCm build beside the CUDA one and the hipRAND 3.5.0 note. Fork `git status --porcelain`: only the untracked built `.pyd`.

### Verdict
**completed**, `windows-gfx1151`, `validated_sha=99d68f9bfb5348c3472bd34ae46a0e57d31f2fc0`.

## Porter 2026-11-01 (linux-gfx90a) -- hipRAND Philox feature test replaces the version gate, commit fe62b19

Requested by jeff. His ruling (2026-10-31): the port must not wait for ROCm/rocm-libraries PR #14808. The `HIPRAND_VERSION >= 300500` gate in 99d68f9 guesses from a version number: a hipRAND reporting 3.5.0 without the function breaks the build, and #14808 may land under another version. Replace it with a feature test in the extension's build. Platform: AMD Instinct MI250X / MI250 (gfx90a), torch 2.16.0a0+git6c3af02, HIP 7.16.26385 (TheRock SDK wheels in the image venv, hipRAND 3.4.0, no `hiprand_Philox4x32_10`), `HIP_VISIBLE_DEVICES=0`, everything under `ulimit -c 0`. Fork freshly cloned at 99d68f9.

### Reviewer's publication condition withdrawn

Review 2026-10-31 made the upstream PR wait until #14808 merged as hipRAND 3.5.0 (or the threshold moved to the version it shipped in). jeff's ruling withdraws that condition. With the feature test, the build no longer depends on which version, or whether, #14808 ships: whenever the installed hipRAND declares `hiprand_Philox4x32_10(uint4, uint2)` the library function is used, otherwise the bundled copy, which is bit-identical. The commit body and README no longer name a hipRAND version, so neither can become false. The only remaining reference to #14808 is the commit body's link that explains where the function comes from.

### Change (fe62b19, one commit on 99d68f9, fast-forward push)

- `setup.py`, ROCm branch only: `hip_compiles(source)` runs `hipcc -x hip -fsyntax-only <nvcc_flags> -I<include_dirs + include_paths('cuda')> -` with the source on stdin; hipcc is found with `shutil.which('hipcc', path=ROCM_HOME/bin)` (PATHEXT covers `hipcc.exe`/`.bat` on Windows). stdout and stderr go to DEVNULL. The probe source includes `<hiprand/hiprand_kernel.h>` and calls `hiprand_Philox4x32_10(c, k)` in a `__device__` function; on success `-DFGS_HAVE_HIPRAND_PHILOX4X32_10` is appended to `nvcc_flags`. The CUDA `else` branch is untouched and never calls it. Syntax-only from stdin means no object file and no temp file.
- `kernels_mcmc.cuh`: `#ifdef FGS_HAVE_HIPRAND_PHILOX4X32_10` replaces `#include <hiprand/hiprand_version.h>` + `#if HIPRAND_VERSION >= 300500`; comment on the bundled copy reworded ("This hipRAND has no counterpart...").
- README AMD bullet: "the Philox block function comes from hipRAND when the installed hipRAND provides `hiprand_Philox4x32_10`, otherwise from a bundled copy with identical output".
- No offload arch is passed to the probe, so hipcc uses its default (gfx906 when it does not detect one; on this host it sometimes picked gfx90a). The function's presence does not depend on the arch. If a future toolchain ever made the default-arch syntax check fail, the build would quietly take the bundled copy, which gives the same bits.

### Probe checks (`agent_space/scripts/probe_flags.py` runs setup.py's module code with `setuptools.setup` stubbed and prints `nvcc_flags`)

| tree | include path | probe | macro | full build |
|---|---|---|---|---|
| fork at fe62b19 | SDK hipRAND 3.4.0 | fails | absent (also absent from build.ninja) | rc=0, 378 warning lines, same as 99d68f9 |
| copy with `agent_space/hr-prefix/include` first in `include_dirs` | #14808 hipRAND 3.5.0 / rocRAND 5.3.0 | passes | defined (in build.ninja) | rc=0, 382 warning lines (the 4 `-Wnan-infinity-disabled` from `rocrand_normal.h`) |
| copy with `agent_space/broken-inc` first, whose `hiprand/hiprand_kernel.h` includes a missing header | broken | fails, no output | absent | rc=0, bundled copy, mcmc ISA identical to 99d68f9 |

Probe cost: setup.py module code 3.7-4.6 s including the hipify that `CUDAExtension` runs at construction; the hipcc call alone is about 2 s. With `TMPDIR` pointed at an empty directory the probe left it empty, and the tree gained no files beyond the hipify mirror. Run by hand, the broken case reports `fatal error: 'deliberately_missing_header.h' file not found`; inside setup.py nothing is printed. The copies differ from fe62b19 only in that `include_dirs` line (checked file by file against `git show HEAD:`).

CUDA path: setup.py executed with `torch.version.hip = None`, `subprocess.run` replaced by a function that raises, and `CUDAExtension`/`setup` stubbed: 0 calls, `IS_ROCM False`, `nvcc_flags ['-std=c++20', '-O3', '-use_fast_math']`.

### rocRAND/hipRAND from #14808 (head 9b5027b, unchanged since the 99d68f9 round)

Sparse fetch (`projects/rocrand projects/hiprand`) into `agent_space/rl`, then the same cmake commands as Porter 2026-10-31 with `-DGPU_TARGETS=gfx90a -DCMAKE_INSTALL_PREFIX=agent_space/hr-prefix` and `-j32`: rc=0, about 4 minutes wall (rocRAND's generator TUs dominate). Installed `HIPRAND_VERSION 300500`, `ROCRAND_VERSION 500300`; `hiprand_kernel_rocm.h:392` declares `hiprand_Philox4x32_10`. Both CMakeCaches show the scratch prefix, not the SDK.

### Builds and code objects

```bash
export PYTORCH_ROCM_ARCH=gfx90a MAX_JOBS=32
utils/timeit.sh faster-gaussian-splatting compile -- bash -c "cd $A/fgs_old/FasterGSCudaBackend && python setup.py build_ext --inplace"   # 99d68f9 worktree
utils/timeit.sh faster-gaussian-splatting compile -- bash -c "cd $PWD/projects/faster-gaussian-splatting/src/FasterGSCudaBackend && python setup.py build_ext --inplace"
```
Both rc=0, 378 warning lines each. `llvm-objdump --offloading` on copies under `agent_space/co_*`, then `llvm-objdump -d --no-show-raw-insn`: **7/7 gfx90a code objects disassemble identically** between 99d68f9 and fe62b19, the mcmc object (bundle 1, 628 lines, 6 `add_noise` references) included. Bundle bytes differ only through the path-hashed `__hip_cuid_*` symbols, as recorded on gfx1100 and gfx942. mcmc code object size: 21,656 bytes for 99d68f9, fe62b19 and the broken-include build; 387,128 bytes in the #14808 build, which carries rocRAND's jump-matrix tables (2 `xorwow` symbols), so that build really uses the library function.

### GPU tests (`gpu_tests/` plus `agent_space/scripts/noise_dump.py` and `bitcmp.py`, rewritten from the earlier description: n = 37 / 100003 / 1000000, seeds 1 / 1234567 / 2^40+99, three calls each, 27 tensors)

```bash
utils/timeit.sh faster-gaussian-splatting test -- bash agent_space/run_all.sh   # bitcmp old/new, run_outputs old/new/new2 + compare, new_checks, train_check, det on fe62b19
utils/timeit.sh faster-gaussian-splatting test -- bash agent_space/run_hr.sh    # bitcmp old/hr and old/broken, run_outputs hr + compare, new_checks, train_check, det on the #14808 build
```
Both rc=0, every sub-step rc=0.

- **add_noise vs 99d68f9: 27/27 bit-identical** for fe62b19 (bundled copy), for the #14808 build (library function) and for the broken-include build.
- **fe62b19:** new_checks 31/31 (Philox + Box-Muller reference 8.65e-7 over 228 primitives; std 0.9982..1.0030; max |corr| 4.30e-3; wave64 halves 0.9983/1.0021), train_check 3/3 (Adam max abs 3.81e-6, L1 0.1204 -> 0.0080), det.py 0 diff in all 3 scenes. run_outputs 99d68f9 vs fe62b19: images, filter3d and filter3d_vis identical (max 0) in all 7 scenes; worst relL2 old-vs-new / new-vs-new2: grad_means 2.22e-7 / 2.54e-7, grad_scales 9.76e-7 / 2.45e-6, grad_rotations 9.50e-7 / 2.68e-6, grad_opacities 2.52e-7 / 2.53e-7, grad_sh0 2.75e-7 / 2.63e-7, grad_shrest 2.70e-7 / 2.61e-7, dinfo 2.03e-7 / 2.00e-7, pruning 2.57e-6 / 2.79e-6.
- **#14808 build:** new_checks 31/31 (8.65e-7), train_check 3/3 (3.81e-6, L1 0.0080), det.py 0 diff. run_outputs vs 99d68f9: images and filter3d identical; worst gradient relL2 2.52e-6 (grad_rotations), pruning 3.25e-6, all inside this arch's run-to-run range (Validation 2026-10-30: up to 3.0e-6 gradients; gfx942 pruning 3.0e-6..7.4e-6).

### CUDA no-regression gate (changed TU, CUDA 12.8)

NVIDIA redist 12.8.0 manifest `redistrib_12.8.0.json`, archives `cuda_nvcc` 12.8.61, `cuda_cudart` 12.8.57, `cuda_cccl` 12.8.55, `libcurand` 10.3.9.55 (linux-x86_64): `sha256sum -c` against the manifest's values, 4/4 OK; extracted into `agent_space/cuda128`. gcc 13.3.
```bash
nvcc -std=c++20 -O3 -use_fast_math -lineinfo -IFasterGSCudaBackend/utils -IFasterGSCudaBackend/densification/include -gencode arch=compute_70,code=sm_70 -gencode arch=compute_80,code=sm_80 -c FasterGSCudaBackend/densification/src/mcmc.cu -Xcompiler -Wall
```
rc=0 at 99d68f9 and fe62b19 (only the sm_70 deprecation notice). `-arch=sm_80 -ptx`: byte-identical, 454 lines. The setup.py change does not reach a CUDA build (above).

### Completion checks

- `python3 utils/jargon.py --port faster-gaussian-splatting` -> `jargon: clean` (local `main` created from `origin/main`); `utils/prose.py` on the commit message -> clean; title 66 chars.
- `git -C projects/faster-gaussian-splatting/src status --porcelain` -> empty after the in-place build and tests.
- Pushed `99d68f9..fe62b19`, fast-forward; `pr-state` -> none.

### State

`advance-head fe62b19`, linux-gfx90a `porting -> ported`. Every platform validated at 99d68f9 owes revalidation at fe62b19 after review. The 3.5.0 arm is now selected by the probe rather than the version, so a validator on a ROCm that ships the function covers it with no scratch prefix.

## Review 2026-11-01 (linux-gfx90a) -- fe62b19 (probe replaces the HIPRAND_VERSION gate) and skill commit e1674f40

Requested by jeff; his ruling stands that the port does not wait for ROCm/rocm-libraries PR #14808 (still open, head 9b5027b, checked read-only 2026-11-01). Scope: `git diff 99d68f9..fe62b19` on `moat-port` plus `e1674f40` on `port/faster-gaussian-splatting`. pr-review skill, every finding re-checked inline. Host: MI250X (gfx90a), torch 2.16.0a0 / HIP 7.16.26385 (TheRock SDK wheels, hipRAND 3.4.0), `ulimit -c 0`, scratch copy of the fork in `agent_space/rv/fgs` (no build in the checkout, no JIT extension build).

### Finding (must fix)

1. `FasterGSCudaBackend/setup.py:40` (`hip_compiles`): `os.path.join(ROCM_HOME, 'bin')` raises when `ROCM_HOME` is None. `_find_rocm_home()` returns None for a ROCm build of torch when no `ROCM_HOME`/`ROCM_PATH` is set, no TheRock SDK wheel is installed, no `hipcc` is on PATH and `/opt/rocm` does not exist -- the usual state for a user who installed torch from the ROCm wheel index on a machine without the SDK. Before fe62b19 such a user got torch's message from `CUDAExtension`; now setup.py dies earlier with an unrelated TypeError. Reproduced by running each setup.py with `torch.utils.cpp_extension.ROCM_HOME = None` and `setuptools.setup` stubbed (`agent_space/rv/rocmnone.py`): 99d68f9 -> `OSError ROCM_HOME environment variable is not set. Please set it to your ROCm install root.`; fe62b19 -> `TypeError expected str, bytes or os.PathLike object, not NoneType`. Fix: start `hip_compiles` with `if ROCM_HOME is None: return False` (verified on a scratch copy: torch's OSError comes back). The skill lesson in `e1674f40` (`strategy-b-torch.md`, the hipRAND Philox bullet) gives the same recipe and should say to return False when `ROCM_HOME` is None. CUDA builds are not affected (the call is under `IS_ROCM`).

### Checks jeff asked for (evidence, no defect)

- Same compiler: `build.ninja` `nvcc = .../_rocm_sdk_devel/bin/hipcc`, the binary `shutil.which('hipcc', path=ROCM_HOME/bin)` resolves to; torch's `_get_hipcc_path` uses `ROCM_HOME/bin/hipcc[.exe]` on Windows too, which `which` finds through PATHEXT. Include order matches: the extension's dirs, then `include_paths('cuda')` (torch, THH, `_rocm_sdk_devel/include`). Flags: the probe gets the extension's `nvcc_flags` (`-std=c++20 -O3 -ffast-math`) but not torch's `COMMON_HIP_FLAGS`/`COMMON_HIPCC_FLAGS` (`-D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DHIPBLAS_V2 -fPIC -DCUDA_HAS_FP16=1 -D__HIP_NO_HALF_OPERATORS__=1 -D__HIP_NO_HALF_CONVERSIONS__=1 -DHIP_ENABLE_WARP_SYNC_BUILTINS=1`), `--offload-arch` or `-fno-gpu-rdc`. No hipRAND or rocRAND header reads any of those macros (`grep -rln` over `include/hiprand include/rocrand`: none), so the omission cannot change whether the function is declared.
- Cannot pass without the function: on hipRAND 3.4.0 the probe source fails with `use of undeclared identifier 'hiprand_Philox4x32_10'` (clang's "did you mean hiprandStatePhilox4_32_10" is a note on an error), rc=1. `-fsyntax-only` checks the host and the device side (`-###`: one `-fcuda-is-device` job).
- Quiet and file-free: stdout/stderr go to DEVNULL; with `TMPDIR` set to an empty directory the directory stayed empty after the syntax-only compile from stdin.
- No offload arch: hipcc's default here is gfx906 (`-target-cpu gfx906` in `-###`, also with `ROCR_VISIBLE_DEVICES=-1`). The #14808 declaration (`QUALIFIERS uint4 hiprand_Philox4x32_10(uint4, uint2)` in `hiprand_kernel_rocm.h`, forwarding to `rocrand_philox4x32_10`) has no arch guard, and target-feature builtin checks run in codegen, which syntax-only skips, so the arch can only cause a false negative. The syntax-only driver does need the device library (`--rocm-device-lib-path=/nonexistent` -> "cannot find ROCm device library", rc=1), which the real build needs as well. A false negative is safe: without the macro the mcmc TU includes no hipRAND or rocRAND header at all (`hipcc -E -H` with the build's flags lists none; with the macro, 64 rocrand headers), so the bundled `hiprand_Philox4x32_10` cannot collide with a library declaration, and it is bit-identical.
- hipify, both arms (`kernels_mcmc_hip.cuh` from the scratch build vs `kernels_mcmc.cuh`): the bundled definition and the call site both become `hiprand_Philox4x32_10`; the `#ifdef FGS_HAVE_HIPRAND_PHILOX4X32_10` arm keeps `#include <hiprand/hiprand_kernel.h>`, so the call binds to the library function; the CUDA arm's `<curand_philox4x32_x.h>` becomes `<hiprand/hiprand_kernel.h>` inside the dead `#else`. Only `mcmc.cu` includes the header, and `-D` in `nvcc_flags` reaches it. Scratch build rc=0, 378 warning lines, same as the porter's.
- CUDA unchanged: the `else` branch of setup.py is untouched and never calls the probe; `ROCM_HOME` and `include_paths` exist in every torch's `cpp_extension`; the header's CUDA arm is textually unchanged (porter: sm_80 PTX byte-identical).
- README bullet: accurate, names no version.
- rocRAND tables: they come from including `<hiprand/hiprand_kernel.h>` at all, not from 3.5.0. A one-kernel gfx90a code object grows from 8,464 to 373,720 bytes with the include on hipRAND 3.4.0 (`static const __device__` arrays such as `d_xorwow_jump_matrices` in `rocrand_xorwow_precomputed.h`, emitted though unused). `hipModuleLoadData` best of 20: 270 us vs 2,195 us, about 1.9 ms once per process per arch, plus about 365 KB of `_C.so` per target arch. Immaterial for a training extension; no change requested. No narrower hipRAND header exists: the function lives in `hiprand_kernel_rocm.h`, which includes all of `rocrand_kernel.h`. The narrow form is rocRAND's own `<rocrand/rocrand_philox4x32_10.h>` with `rocrand_philox4x32_10`, which bypasses hipRAND and would need its own probe; not worth it.
- Commit message: title 66 chars with `[ROCm]`, AI disclosure, fenced test plan, no trailers; `utils/prose.py` clean; `python3 utils/jargon.py --port faster-gaussian-splatting` -> `jargon: clean`. Fork `git status --porcelain` empty.

### Verdict

**changes-requested** for finding 1 (fork setup.py and the skill lesson). After the fix the porter should rerun the ROCM_HOME=None check and one ROCm build; the GPU results recorded at fe62b19 do not depend on this line.

## Porter 2026-11-01 (linux-gfx90a) -- answers Review 2026-11-01, commit 00e803d

Requested by jeff. Host: MI250X (gfx90a), torch 2.16.0a0+git6c3af02, HIP 7.16.26385 (TheRock SDK wheels in `/opt/python-3.11-venv`, hipRAND 3.4.0), `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0`. Fork freshly cloned at fe62b19, pre-push hook installed.

### Change (00e803d, one commit on fe62b19, fast-forward push)

`FasterGSCudaBackend/setup.py` `hip_compiles` now starts with `if ROCM_HOME is None: return False`, so a ROCm torch with no SDK found reaches `CUDAExtension`'s OSError again, as at 99d68f9. It is the only setup.py in the repository (`find . -name setup.py`), so no other copy of the probe exists. Skill: the hipRAND Philox bullet in `strategy-b-torch.md` now says to return False when `ROCM_HOME` is None, and why.

### Checks (scripts in `agent_space/fix3/scripts`, fe62b19 tree via `git archive` in `agent_space/fix3/old`)

- `rocmnone.py` (sets `torch.utils.cpp_extension.ROCM_HOME = None`, stubs `setuptools.setup`, runs setup.py): fe62b19 -> `TypeError expected str, bytes or os.PathLike object, not NoneType`; 00e803d -> `OSError ROCM_HOME environment variable is not set. Please set it to your ROCm install root.`
- `flags.py` with the normal ROCM_HOME (`_rocm_sdk_devel`): both trees `['-std=c++20', '-O3', '-ffast-math']`, the probe fails on hipRAND 3.4.0 as before; no `FGS_HAVE_HIPRAND_PHILOX4X32_10` in either `build.ninja`.
- Builds, `PYTORCH_ROCM_ARCH=gfx90a MAX_JOBS=64`, `utils/timeit.sh ... compile -- bash -c "cd <tree>/FasterGSCudaBackend && python setup.py build_ext --inplace"`: both exit 0 (51 s each), 360 `warning:` lines each.
- `noise_dump.py` + `bitcmp.py` (n = 37 / 100003 / 1000000, seeds 1 / 1234567 / 2^40+99, three calls each, random inputs from a fixed CPU generator): **27/27 bit-identical** fe62b19 vs 00e803d; 9/9 consecutive calls change the output, so the kernel ran.
- `gpu_tests/new_checks.py` on 00e803d: 31/31 PASS (Philox + Box-Muller reference max abs err 8.65e-7 over 228 primitives).
- CUDA path, `cudapath.py` (`torch.version.hip = None`, `subprocess.run` and `shutil.which` replaced by functions that raise, `CUDAExtension`/`setup` stubbed): 0 calls, `IS_ROCM False`, `nvcc_flags ['-std=c++20', '-O3', '-use_fast_math']`. The new lines sit inside `hip_compiles`, which only the ROCm branch calls; no CUDA source changed.

### Completion checks

`utils/prose.py` on the message -> clean; title 55 chars; `python3 utils/jargon.py --port faster-gaussian-splatting` -> `jargon: clean`; fork `git status --porcelain` empty; `pr-state` -> none; pushed `fe62b19..00e803d`.

### State

`advance-head 00e803d`, linux-gfx90a `porting -> ported`. The GPU results recorded at fe62b19 do not depend on this line; every platform owes revalidation at 00e803d after review.

## Review 2026-11-01 (linux-gfx90a) -- 00e803d (ROCM_HOME guard) and skill commit faa498cb -> review-passed

Requested by jeff. Scope: `git diff fe62b19..00e803d` on `moat-port` (one file, `FasterGSCudaBackend/setup.py`, +2 lines) plus `faa498cb` on `port/faster-gaussian-splatting` (`strategy-b-torch.md`, hipRAND Philox bullet). pr-review skill, findings re-checked inline. Host: MI250X (gfx90a), torch 2.16.0a0+git6c3af02, HIP 7.16.26385 (TheRock SDK wheels, hipRAND 3.4.0), `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0`. Fork freshly cloned at 00e803d; builds only in scratch copies (`git archive` of fe62b19 and 00e803d into `agent_space/rv3/{old,new}`), no JIT extension build.

### Previous finding (Review 2026-11-01, finding 1): resolved

- `setup.py:40-41`: `hip_compiles` returns False when `ROCM_HOME is None`, before `os.path.join(ROCM_HOME, 'bin')`. `ROCM_HOME` is the name imported at module top from `torch.utils.cpp_extension`, so the guard reads the same value `CUDAExtension` later checks.
- Rerun (`agent_space/rv3/rocmnone.py`: sets `torch.utils.cpp_extension.ROCM_HOME = None`, stubs `setuptools.setup`, `runpy` on each setup.py): fe62b19 -> `TypeError expected str, bytes or os.PathLike object, not NoneType`; 00e803d -> `OSError ROCM_HOME environment variable is not set. Please set it to your ROCm install root.` (torch's message, as at 99d68f9).
- The None case is real: this torch's `_find_rocm_home` returns None when `ROCM_HOME`/`ROCM_PATH` are unset, neither `_rocm_sdk_devel` nor `_rocm_sdk_core` is importable, `hipcc` is not on PATH and `/opt/rocm` is absent. An empty `ROCM_HOME`/`ROCM_PATH` gives `""`, not None; `os.path.join('', 'bin')` is `bin`, `which` finds nothing there and the probe returns False, so no crash on that path either.
- CUDA unaffected: the guard is inside `hip_compiles`, called only under `IS_ROCM`.
- Skill `faa498cb`: the added sentence (return False when `cpp_extension.ROCM_HOME` is None; `os.path.join(None, 'bin')` hides torch's own error) matches the fork code and the reproduction; placed in the bullet a reader adding such a probe would read.

### Build and GPU smoke (scratch copy of 00e803d)

```bash
export PYTORCH_ROCM_ARCH=gfx90a   # MAX_JOBS=128 = physical cores
utils/timeit.sh faster-gaussian-splatting compile -- bash -c "cd agent_space/rv3/new/FasterGSCudaBackend && python setup.py build_ext --inplace"
utils/timeit.sh faster-gaussian-splatting test -- python projects/faster-gaussian-splatting/gpu_tests/new_checks.py agent_space/rv3/new/FasterGSCudaBackend
```
Build rc=0, 360 `warning:` lines (same as the porter's 00e803d build); `FGS_HAVE_HIPRAND_PHILOX4X32_10` absent from `build.ninja` (probe fails on hipRAND 3.4.0, bundled copy used). new_checks 31/31 PASS.

### Commit message and completion checks

Title `[ROCm] Skip the hipRAND check when ROCM_HOME is not set`, 55 chars; AI disclosure present; fenced test plan; no trailers. `utils/prose.py` -> clean; `python3 utils/jargon.py --port faster-gaussian-splatting` -> `jargon: clean`; fork `git status --porcelain` empty.

Note for PR prep (not a defect in the port, and not fixable without rewriting the commit): the test plan's first command, `python rocm_home_none.py FasterGSCudaBackend/setup.py`, names a script that is not in the repository; the sentence above it says what the script does. If the branch is squashed for the upstream PR, write that check as a self-contained command, e.g. `python -c "import runpy, setuptools, torch.utils.cpp_extension as c; c.ROCM_HOME = None; setuptools.setup = lambda **k: None; runpy.run_path('setup.py')"` from `FasterGSCudaBackend`.

### Verdict

**review-passed.** No findings. Every platform owes revalidation at 00e803d.

## Validation 2026-11-01 (linux-gfx1100, revalidate at 00e803d)

Requested by jeff after Review 2026-11-01 passed 00e803d (ROCM_HOME guard on the fe62b19 hipRAND probe). Platform: AMD Radeon Pro W7800 48GB (gfx1100, RDNA3, wave32), torch 2.16.0a0+git6c3af02, HIP 7.16.26385 (TheRock SDK wheels in the image venv, hipRAND 3.4.0, so the probe fails and the bundled Philox copy is compiled), `HIP_VISIBLE_DEVICES=1`, everything under `ulimit -c 0`. Fork freshly cloned, `moat-port` = `00e803dec721a28e4f9d6e060fd50dcdcf2925b9`, pre-push hook installed. No JIT extension build anywhere.

Trigger: `validated_sha=99d68f9` -> `head_sha=00e803d`. `moatlib.py classify faster-gaussian-splatting 99d68f9 00e803d` -> `class=mixed arch_independent=False inert=False` (`kernels_mcmc.cuh` and `setup.py`, token count differs). Full real-GPU run, plus a code-object comparison as extra evidence.

### Build

The README recipe is the `PYTORCH_ROCM_ARCH=gfx1100` pip command with `--no-build-isolation`; that would install into the shared image venv, so the same `setup.py` was built in place, as on earlier platforms. Baseline 99d68f9 built the same way in a `git worktree` at `agent_space/fgs_old` (removed afterwards).
```bash
export PYTORCH_ROCM_ARCH=gfx1100 MAX_JOBS=32
utils/timeit.sh faster-gaussian-splatting compile -- bash -c "cd $PWD/projects/faster-gaussian-splatting/src/FasterGSCudaBackend && python setup.py build_ext --inplace"
utils/timeit.sh faster-gaussian-splatting compile -- bash -c "cd $PWD/agent_space/fgs_old/FasterGSCudaBackend && python setup.py build_ext --inplace"
```
Both rc=0, 360 `warning:` lines each (the count the gfx90a porter and reviewer saw at 00e803d; the 378 in the 99d68f9 gfx1100 record came from that run's grep pattern, and here both trees count the same under one pattern), 0 errors. `FGS_HAVE_HIPRAND_PHILOX4X32_10` absent from `build.ninja` (probe fails on hipRAND 3.4.0, as expected).

Code objects: `llvm-objdump --offloading` (from `_rocm_sdk_core/lib/llvm/bin`) on copies under `agent_space/co_{new,old}`: 7 bundles each, all `hip-amdgcn-amd-amdhsa--gfx1100`. `llvm-objdump -d --no-show-raw-insn`: **7/7 disassembly identical** 99d68f9 vs 00e803d, the mcmc object (bundle 1, 669 lines) included. On a hipRAND without `hiprand_Philox4x32_10` the gfx1100 device program is unchanged since 99d68f9.

### GPU tests (`gpu_tests/` plus `agent_space/scripts/noise_dump.py` and `bitcmp.py`)

The two helpers were rewritten again from the description (scratch, not committed): `noise_dump.py` runs `add_noise` for n = 37 / 100003 / 1000000 with random scales, rotations, opacities and means from a fixed CPU generator, seeds 1 / 1234567 / 2^40+99, three chained calls per seed (27 tensors); `bitcmp.py` compares the int32 bit patterns.
```bash
utils/timeit.sh faster-gaussian-splatting test -- bash agent_space/run_all.sh
# ulimit -c 0; noise_dump old/new + bitcmp; run_outputs old/new/new2 + compare old/new, new/new2; new_checks, train_check, det on 00e803d
```
rc=0, every sub-step rc=0.

- **add_noise bit-identity vs 99d68f9: 27/27 bit-identical**; 27/27 calls changed their input, so the kernel ran.
- **new_checks.py: 31/31 PASS.** Philox reference == Random123 KATs; device `add_noise` == Philox4x32-10 + Box-Muller reference to 8.65e-7 over 228 primitives; mean |.| <= 0.0041, std 0.9982..1.0030, max |corr| 4.30e-3; lane halves std 0.9983/1.0021; offset advances; reproducible under `torch.manual_seed`. 4 scenes: inference == training forward (0 diff), training forward deterministic, abs-grad delta within run-to-run (worst 1.46e-6 vs 1.18e-6), triangle inequality 0 violations, all finite, subtile coverage 0.96..1.00.
- **train_check.py: 3/3 PASS.** FusedAdam vs torch.optim.Adam over 20 steps max abs 3.87e-6; relocation_adjustment sane; 300-iteration fit L1 0.1204 -> 0.0081.
- **det.py: 3/3, 0 diff** (0 px) for training forward and inference at 200k/100k 1920x1080 and 50k 1280x720.
- **run_outputs, 99d68f9 vs 00e803d (84 tensors):** 29/84 exactly equal old-vs-new and 29/84 new-vs-new2 (images, filter3d with its inf entries, filter3d_vis in all 7 scenes). Worst relL2 old-vs-new / new-vs-new2: grad_means 2.55e-7 / 2.54e-7, grad_scales 2.67e-6 / 1.65e-6, grad_rotations 1.87e-6 / 2.47e-6, grad_opacities 2.35e-7 / 2.13e-7, grad_sh0 2.46e-7 / 2.71e-7, grad_shrest 2.48e-7 / 2.69e-7, dinfo 2.13e-7 / 2.18e-7, pruning 2.44e-7 / 2.30e-7. The device ISA is identical, so the remaining differences can only be float-atomic ordering; all are inside this arch's recorded run-to-run range (Validation 2026-10-30: worst gradient relL2 3.82e-6).

Comparison with earlier records: gfx1100 at 99d68f9 (Validation 2026-10-31) and at d3e2266: 31/31, 3/3, 0-diff determinism, Adam 3.87e-6, L1 final 0.0080/0.0081, Philox error 8.65e-7. gfx90a at fe62b19 (Porter 2026-11-01): 31/31, Adam 3.81e-6, L1 0.0080, 8.65e-7, 27/27 bit-identical. Every figure here matches; L1 final 0.0081 vs 0.0080 is the same last-digit spread the two earlier gfx1100 runs already show.

Failures: none.

### ROCM_HOME guard (arch-independent, re-checked)

On a `git archive` copy of 00e803d in `agent_space/rh`: `python -c "import runpy, setuptools, torch.utils.cpp_extension as c; c.ROCM_HOME = None; setuptools.setup = lambda **k: None; runpy.run_path('setup.py')"` -> `OSError: ROCM_HOME environment variable is not set. Please set it to your ROCm install root.` (torch's own message, as the review expects).

### CUDA no-regression gate

Not run here: no CUDA toolkit on this host (no `nvcc`, no `/opt/conda`). Covered at this head by the porter: 00e803d changes only `setup.py` inside `hip_compiles`, which only the ROCm branch calls (CUDA path check: 0 subprocess/which calls, unchanged `nvcc_flags`); the CUDA arm of `kernels_mcmc.cuh` is unchanged since 99d68f9 (nvcc 12.8 sm_80 PTX byte-identical, Porter 2026-11-01). The full CUDA build gate last passed at d3e2266 (CUDA gate 2026-10-30, V100).
## Validation 2026-11-01 (linux-gfx90a, revalidate at 00e803d)

Requested by jeff after Review 2026-11-01 passed 00e803d (ROCM_HOME guard on the hipRAND probe). Platform: AMD Instinct MI250X / MI250 (gfx90a, CDNA2, wave64), torch 2.16.0a0+git6c3af02, HIP 7.16.26385 (TheRock SDK wheels in the image venv, hipRAND 3.4.0, so the probe fails and the bundled Philox copy is compiled), `HIP_VISIBLE_DEVICES=0`, everything under `ulimit -c 0`. Fork freshly cloned, `moat-port` = `00e803dec721a28e4f9d6e060fd50dcdcf2925b9` (also the remote tip). This platform's previous record was at d3e2266; the add_noise bit-identity baseline is 99d68f9, the last head validated on gfx1100/gfx942/gfx1151. Full real-GPU run, no carry-forward (`classify` ran before the clone existed and returned `unknown`; the delta d3e2266..00e803d touches `kernels_mcmc.cuh` and `setup.py` anyway).

### Build

The README recipe installs with `PYTORCH_ROCM_ARCH=<gfx>` and `--no-build-isolation`; the image venv is shared and the job venv has no torch, so the same `setup.py` was built in place, as on earlier platforms:
```bash
export PYTORCH_ROCM_ARCH=gfx90a MAX_JOBS=64
git -C projects/faster-gaussian-splatting/src/FasterGSCudaBackend clean -xdfq
utils/timeit.sh faster-gaussian-splatting compile -- bash -c "cd $PWD/projects/faster-gaussian-splatting/src/FasterGSCudaBackend && python setup.py build_ext --inplace"
```
PASS, rc=0, 51 s, 360 `warning:` lines, 0 `error:` lines. The 99d68f9 baseline, built the same way in a `git worktree` at `agent_space/fgs_old` (removed afterwards): rc=0, 49 s, 360 warning lines. `FGS_HAVE_HIPRAND_PHILOX4X32_10` is absent from the head's `build.ninja` (probe fails on hipRAND 3.4.0, as expected). `llvm-objdump --offloading` (SDK `_rocm_sdk_core/lib/llvm/bin`, on copies under `agent_space/co`): 7 bundles each, all `hip-amdgcn-amd-amdhsa--gfx90a`; `llvm-objdump -d --no-show-raw-insn` of each: **7/7 code objects disassemble identically** between 99d68f9 and 00e803d, mcmc included.

ROCM_HOME=None check rerun on a `git archive` copy (`agent_space/rh`), from `FasterGSCudaBackend`: `python -c "import runpy, setuptools, torch.utils.cpp_extension as c; c.ROCM_HOME = None; setuptools.setup = lambda **k: None; runpy.run_path('setup.py')"` -> `OSError: ROCM_HOME environment variable is not set. Please set it to your ROCm install root.` (torch's message, as the review recorded).

### GPU tests (`projects/faster-gaussian-splatting/gpu_tests/` plus `agent_space/scripts/noise_dump.py` and `bitcmp.py`)

`noise_dump.py` rewritten from the earlier description: add_noise for n = 37 / 100003 / 1000000 with random scales, rotations, opacities and means from a fixed CPU generator, seeds 1 / 1234567 / 2^40+99, three calls per seed so the offset advances (27 tensors). `bitcmp.py` compares int32 bit patterns and checks that consecutive calls differ.
```bash
utils/timeit.sh faster-gaussian-splatting test -- bash agent_space/run_all.sh
# run_all.sh (ulimit -c 0), B = head build, OLD_B = 99d68f9 build:
python noise_dump.py $OLD_B noise_old.pt; python noise_dump.py $B noise_new.pt; python bitcmp.py noise_old.pt noise_new.pt
python $G/run_outputs.py $OLD_B old.pt; python $G/run_outputs.py $B new.pt; python $G/run_outputs.py $B new2.pt
python $G/compare.py old.pt new.pt; python $G/compare.py new.pt new2.pt
python $G/new_checks.py $B; python $G/train_check.py $B; python $G/det.py $B
```
rc=0, 39 s, every sub-step rc=0.

- **add_noise bit identity vs 99d68f9: 27/27 tensors bit-identical**; 9/9 seeds have consecutive calls that differ, so the kernel ran and the offset advanced.
- **new_checks.py: 31/31 PASS.** Philox reference == Random123 KATs; device add_noise == Philox4x32-10 + Box-Muller reference to 8.65e-7 over 228 primitives; mean |.| <= 0.0041, std 0.9982..1.0030, max |corr| 4.30e-3; wave64 lanes 0-31 vs 32-63 std 0.9983 / 1.0021; offset advances; reproducible. 4 rasterizer scenes: inference == training forward (0 diff), deterministic forward, abs-grad delta within run-to-run (worst 3.41e-6 vs 3.21e-6 at 200k), triangle inequality 0 violations, all finite, subtile coverage 0.96..1.00.
- **train_check.py: 3/3 PASS.** FusedAdam vs torch.optim.Adam max abs 3.81e-6; relocation_adjustment sane; 300-iteration fit L1 0.1204 -> 0.0081.
- **det.py: 3/3, 0 diff** (0 px) for training forward and inference at 200k / 100k 1920x1080 and 50k 1280x720.
- **run_outputs 99d68f9 vs 00e803d (84 tensors):** 29/84 bit-equal old-vs-new and 29/84 new-vs-new2: inference, train_image, filter3d (inf masks equal), filter3d_vis in all 7 scenes, plus grad_shrest of the SH-less scene. The rest accumulate through float atomics. Worst relL2 old-vs-new / new-vs-new2 (200k scene unless noted): grad_means 2.73e-7 / 2.75e-7, grad_scales 2.24e-6 / 2.29e-6, grad_rotations 2.70e-6 / 2.63e-6, grad_opacities 2.63e-7 / 2.52e-7, grad_sh0 2.51e-7 / 2.41e-7, grad_shrest 2.52e-7 / 2.43e-7, dinfo 2.28e-7 / 2.28e-7, pruning (1001 scene) 3.48e-6 / 3.12e-6. Old-vs-new sits at run-to-run level, consistent with identical device ISA.

Comparison with earlier numbers: gfx90a at d3e2266 (Validation 2026-10-30) and at fe62b19 (Porter 2026-11-01): 31/31, 3/3, 0-diff determinism, Philox error 8.65e-7, Adam 3.81e-6, L1 final 0.0080, run-to-run gradient relL2 up to 3.0e-6. gfx1100 at 99d68f9: 31/31, 3/3, 0 diff, 8.65e-7, Adam 3.87e-6, L1 0.0080, 27/27 add_noise bit-identical, run-to-run up to 3.8e-6. Every figure here matches; the final L1 0.0081 vs 0.0080 is the same last-digit spread gfx942 showed (0.0081), with MCMC noise in the loop.

Failures: none.

### CUDA no-regression gate

Not run here: no CUDA toolkit on this host (no `nvcc`, no `/opt/conda`, no `/usr/local/cuda`). Already covered for this delta: full gate at d3e2266 (V100, CUDA 12.9); `mcmc.cu` with nvcc 12.8 sm_70/sm_80 at 99d68f9 and fe62b19 with byte-identical sm_80 PTX; 00e803d only adds a line inside `hip_compiles`, which the CUDA branch of setup.py never calls (porter's `cudapath.py` check).

### Not covered by this run

The probe's success arm (a hipRAND that declares `hiprand_Philox4x32_10`): this image ships hipRAND 3.4.0. Covered on gfx90a by the fe62b19 porter round with a scratch build of ROCm/rocm-libraries PR #14808 (27/27 add_noise bit-identical, 31/31, 3/3); 00e803d does not change that arm.

### Completion checks

- `python3 utils/jargon.py --port faster-gaussian-splatting` -> `jargon: clean`.
- README: the ROCm build (`PYTORCH_ROCM_ARCH`, ROCm 7.2+ recommended, hipRAND/bundled Philox bullet naming no version) sits next to the CUDA instructions in Setup and Requirements.
- `git -C projects/faster-gaussian-splatting/src status --porcelain` -> empty after the build and test run.

### Verdict

**completed**, `linux-gfx1100`, `validated_sha=00e803d`.
- README: the ROCm build sits beside the CUDA one in Setup (`PYTORCH_ROCM_ARCH` command), and Requirements carries the ROCm 7.2+ note and the hipRAND / bundled-copy bullet.
- `git -C projects/faster-gaussian-splatting/src status --porcelain` -> empty (baseline worktree removed; offload bundles extracted from copies under `agent_space/`).

### Verdict

**completed**, `linux-gfx90a`, `validated_sha=00e803dec721a28e4f9d6e060fd50dcdcf2925b9`.

## Validation 2026-11-01 (windows-gfx1151, revalidate at 00e803d)

Requested by jeff (Decision 25) after linux-gfx90a and linux-gfx1100 passed 00e803d. Platform: AMD Radeon 8060S (gfx1151, RDNA3.5, wave32 APU), Windows 11, torch 2.12.0+rocm7.14.0a20260519 (`agent_space/torch_venv`, Python 3.13), env from `agent_space/win_torch_env.sh` (clang-cl host), `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0`, one GPU process at a time. Fork cloned fresh outside any shared checkout (`D:/Develop/fgsval/src`), `moat-port` = `00e803dec721a28e4f9d6e060fd50dcdcf2925b9`, no source edit. ROCm 7.14 hipRAND predates 3.5.0, so the bundled-Philox arm was compiled. Baseline for bit identity: the 99d68f9 build's outputs kept from the earlier laptop run (`agent_space/fgs99/noise_new.pt`, `new.pt`).

### Build
```bash
source agent_space/win_torch_env.sh; export MAX_JOBS=16
utils/timeit.sh faster-gaussian-splatting compile -- "$TORCH_PY" -m pip install -e D:/Develop/fgsval/src/FasterGSCudaBackend --no-build-isolation
```
PASS, rc=0, 52 s from clean; `_C.cp313-win_amd64.pyd` built.

### Tests (GPU, real hardware; `gpu_tests/` plus scratch `noise_dump.py`, `bitcmp.py` from the 99d68f9 run), all sub-steps rc=0, 25 s total
- **add_noise bit identity vs 99d68f9: 27/27 bit-identical.**
- **new_checks.py: 31/31 PASS.** add_noise vs Philox4x32-10 + Box-Muller reference 8.65e-7 over 228 primitives; max |corr| 4.30e-3; inference == training forward (0 diff) on 4 scenes; triangle inequality 0 violations.
- **train_check.py: 3/3 PASS.** FusedAdam vs torch.optim.Adam 3.73e-6; 300-iteration L1 0.1204 -> 0.0081.
- **det.py: 3/3, 0 diff** (200k/100k 1920x1080, 50k 1280x720).
- **run_outputs 99d68f9 vs 00e803d (84 tensors):** images, filter3d_vis bit-identical (filter3d inf masks equal); gradients/dinfo/pruning differ by float-atomic order only; worst relL2 old-vs-new 4.71e-6 (grad_scales, 200k), new-vs-new2 4.72e-6, same run-to-run level (earlier laptop run 2.5e-6 to 2.9e-6; Linux up to 3.8e-6; the 200k scene on this APU spreads a little wider).
Same figures as the Linux validations at this head. No crash, hang, DLL or runtime error. Failures: none.

### ROCM_HOME guard
`c.ROCM_HOME = None; setuptools.setup = lambda **k: None; runpy.run_path('setup.py')` -> `OSError: ROCM_HOME environment variable is not set. Please set it to your ROCm install root.`

### Not done
Code-object diff of the `.pyd` against a 99d68f9 build (llvm-objdump --offloading does not read COFF; the Linux gfx1100 record shows 7/7 identical ISA; here the add_noise 27/27 and run_outputs bit-identical images stand in). CUDA gate: no toolkit on this host; recorded by Linux rounds. Jargon/README: verified clean by the Linux validations at this same head; no local project clone here, content is identical. Fork `git status --porcelain`: only the untracked `.pyd`.

### Verdict
**completed**, `windows-gfx1151`, `validated_sha=00e803dec721a28e4f9d6e060fd50dcdcf2925b9`.

## Validation 2026-11-04 (linux-gfx942, revalidate at 00e803d)

Requested by jeff (fleet job). Platform: AMD Instinct MI300X HF (gfx942, CDNA3, wave64), torch 2.16.0a0+git6c3af02, HIP 7.16.26385 (TheRock SDK wheels in the image venv, hipRAND 3.4.0, so the probe fails and the bundled Philox copy is compiled), `HIP_VISIBLE_DEVICES=4`, everything under `ulimit -c 0`. Fork freshly cloned, `moat-port` = `00e803dec721a28e4f9d6e060fd50dcdcf2925b9`. This platform's previous record was at 99d68f9, which is the baseline here. `classify 99d68f9 00e803d` ran before the clone existed and returned `unknown`, so this is a full real-GPU run; the device-code comparison below would also have supported a binary-equiv carry-forward.

### Build

```bash
export PYTORCH_ROCM_ARCH=gfx942 MAX_JOBS=22
git -C projects/faster-gaussian-splatting/src worktree add agent_space/fgs_old 99d68f9bfb5348c3472bd34ae46a0e57d31f2fc0
utils/timeit.sh faster-gaussian-splatting compile -- bash -c "cd $PWD/projects/faster-gaussian-splatting/src/FasterGSCudaBackend && python setup.py build_ext --inplace"
(cd agent_space/fgs_old/FasterGSCudaBackend && python setup.py build_ext --inplace)
```
Head: PASS, rc=0, 39 s, 360 `warning:` lines, 0 `error:` lines. Baseline 99d68f9: rc=0, 360 warning lines, 0 errors. `FGS_HAVE_HIPRAND_PHILOX4X32_10` absent from the head's `build.ninja` (probe fails on hipRAND 3.4.0, as expected).

Device code: `utils/codeobj_diff.py` still hardcodes `/opt/rocm` and there is none in this image, so the same check by hand with the SDK `_rocm_sdk_core/lib/llvm/bin` tools on copies under `agent_space/co`: `llvm-objdump --offloading` gives 7 bundles per `_C.so`, all `hip-amdgcn-amd-amdhsa--gfx942`; `llvm-objdump -d --no-show-raw-insn` of each is **textually identical, 7/7** (3/4/3/67/72/71/71 kernels), mcmc included. `llvm-nm -D --defined-only`: 338 symbols each, identical except the 9 `__hip_cuid_*` names, which hipcc derives from the source path (the baseline was built in a different directory).

### GPU tests (`projects/faster-gaussian-splatting/gpu_tests/` plus `agent_space/scripts/noise_dump.py` and `bitcmp.py`)

`noise_dump.py` (rewritten, same design as the gfx90a record): add_noise for n = 37 / 100003 / 1000000 with random scales, rotations, opacities and means from a fixed CPU generator, seeds 1 / 1234567 / 2^40+99, three calls per seed (27 tensors). `bitcmp.py` compares int32 bit patterns and checks that consecutive calls differ.
```bash
utils/timeit.sh faster-gaussian-splatting test -- bash agent_space/run_all.sh
# run_all.sh (ulimit -c 0), B = head build, OLD_B = 99d68f9 build:
python noise_dump.py $OLD_B noise_old.pt; python noise_dump.py $B noise_new.pt; python bitcmp.py noise_old.pt noise_new.pt
python $G/run_outputs.py $OLD_B old.pt; python $G/run_outputs.py $B new.pt; python $G/run_outputs.py $B new2.pt
python $G/compare.py old.pt new.pt; python $G/compare.py new.pt new2.pt
python $G/new_checks.py $B; python $G/train_check.py $B; python $G/det.py $B
```
rc=0, 38 s, every sub-step rc=0.

- **add_noise bit identity vs 99d68f9: 27/27 tensors bit-identical**; 9/9 (n, seed) groups have consecutive calls that differ.
- **new_checks.py: 31/31 PASS.** Random123 KATs; device add_noise == Philox4x32-10 + Box-Muller reference to 8.65e-7 over 228 primitives; mean |.| <= 0.0041, std 0.9982..1.0030, max |corr| 4.30e-3; wave64 lanes 0-31 vs 32-63 std 0.9983 / 1.0021; offset advances; reproducible. 4 rasterizer scenes: inference == training forward (0 diff), deterministic forward, abs-grad delta within run-to-run (200k: 2.60e-6 vs 3.08e-6), triangle inequality 0 violations, all finite, subtile coverage 0.96..1.00.
- **train_check.py: 3/3 PASS.** FusedAdam vs torch.optim.Adam max abs 3.10e-6; relocation_adjustment sane; 300-iteration fit L1 0.1204 -> 0.0081.
- **det.py: 3/3, 0 diff** (0 px) for training forward and inference at 200k / 100k 1920x1080 and 50k 1280x720.
- **run_outputs 99d68f9 vs 00e803d (84 tensors):** inference, train_image, filter3d (finite values and inf masks equal, 7/7) and filter3d_vis bit-identical in all 7 scenes. Worst relL2 old-vs-new / new-vs-new2 (200k scene): grad_means 3.08e-7 / 3.03e-7, grad_scales 2.47e-6 / 1.22e-6, grad_rotations 2.03e-6 / 1.17e-6, grad_opacities 3.82e-7 / 3.71e-7, grad_sh0 3.49e-7 / 3.08e-7, grad_shrest 3.39e-7 / 3.08e-7, dinfo 2.60e-7 / 2.72e-7, pruning 5.66e-6 / 5.50e-6. Old-vs-new is within the run-to-run range this platform recorded at 99d68f9 (grad_scales same-build 1.17e-6..5.18e-6), consistent with identical device ISA.

Matches gfx942 at 99d68f9 (Validation 2026-10-31) figure for figure: 8.65e-7, Adam 3.10e-6, L1 0.0081, 31/31, 3/3, 0 diff. Failures: none.

### CUDA no-regression gate

Not run here: no CUDA toolkit on this host (no `nvcc`, no `/opt/conda`). Already covered for this delta, as recorded in Validation 2026-11-01 (linux-gfx90a): full gate at d3e2266 (V100, CUDA 12.9), `mcmc.cu` sm_80 PTX byte-identical at 99d68f9 and fe62b19, and 00e803d only changes `hip_compiles`, which the CUDA branch of setup.py never calls.

### Completion checks

- `python3 utils/jargon.py --port faster-gaussian-splatting` -> `jargon: clean` (after `git -C projects/faster-gaussian-splatting/src fetch origin main:main`; the single-branch clone had no local `main` and jargon refused to resolve the range).
- README: ROCm build in Setup (`PYTORCH_ROCM_ARCH` pip command) next to the CUDA one; Requirements carries the ROCm 7.2+ note and the hipRAND / bundled-copy bullet.
- `git -C projects/faster-gaussian-splatting/src status --porcelain` -> empty after removing the baseline worktree.

### Not covered

The probe's success arm (a hipRAND declaring `hiprand_Philox4x32_10`): this image ships hipRAND 3.4.0; covered on gfx90a in the fe62b19 porter round.

### Control-plane note

orient reported that merging `origin/main` into `port/faster-gaussian-splatting` conflicts in `.claude/skills/cuda-to-rocm/references/strategy-b-torch.md` and `README.md`; the merge was aborted cleanly and left for a person (not a validator's change to make).

### Verdict

**completed**, `linux-gfx942`, `validated_sha=00e803dec721a28e4f9d6e060fd50dcdcf2925b9`.

## Porter 2026-11-20 (linux-gfx90a) -- fix round moat-fix-14 for upstream PR #14, head ff9ebec

Requested by jeff (fleet job). Upstream PR https://github.com/nerficg-project/faster-gaussian-splatting/pull/14 is open at 00e803d (`gh pr view` read-only: OPEN, CLEAN/MERGEABLE, head 00e803d = recorded `head_sha`); `moat-port` is frozen, so this round stages on `moat-fix-14`. The maintainer (fhahlbohm) left one top-level comment on 2026-11-14 and no reviews or line comments (`gh api repos/nerficg-project/faster-gaussian-splatting/pulls/14/comments` -> `[]`). He asked for four changes: (1) no switch to C++20, because 3DGS code still builds with CUDA 11; if ROCm PyTorch needs it, apply it only there; (2) with C++17 kept, revert `lerp` -> `lerp_scalar` (the vector-operator guard is fine); (3) drop the Windows `/ALTERNATENAME` workaround as unrelated to AMD; (4) no hipRAND release has `hiprand_Philox4x32_10`, so remove the hipcc check and the hipRAND path and always use the bundled copy, and do not duplicate the flag setup per platform.

Host: AMD Instinct MI250X / MI250 (gfx90a, wave64), torch 2.16.0a0+git6c3af02, HIP 7.16.26385 (TheRock SDK wheels in `/opt/python-3.11-venv`, hipRAND 3.4.0), `HIP_VISIBLE_DEVICES=0` (dispatcher pin; `amd-smi monitor` showed GPUs 0-3 idle; `rocm-smi` is not installed in this image), every GPU run under `ulimit -c 0`.

### Records

The folder was trunk-resident. `moatlib.ensure_port_branch('faster-gaussian-splatting')` (from Python, before taking the lock, so the lock did not land on the trunk) cut `port/faster-gaussian-splatting` from origin/main 2069b27c; then `set-state ... linux-gfx90a porting` (lock taken, no other holder) and `fix-branch` (`moat-fix-14`, base 00e803d; no HEAD-MOVED refusal). Fork cloned fresh into `projects/faster-gaussian-splatting/src`, `protect-fork` installed, `upstream` remote added.

### Fork moves

Staging branch `moat-fix-14` cut from `origin/moat-port` (00e803d); pushed with a plain `git push origin moat-fix-14` (new branch); `moat-port` untouched (still 00e803d on the fork). Strict descendant of 00e803d, no rebase or amend. The fork's `main` mirror is still d23bb78 (not pushed this round: jeff limited pushes to the staging branch); the local `main` was set to `upstream/main` (4f8e186) so `jargon.py --port` scans only our commits.

| commit | what |
|---|---|
| d895974 | `git merge --no-ff upstream/main`: upstream moved d23bb78 -> 4f8e186 since the PR opened (090e8ad README, 4f8e186 "Remove two host syncs per training step and respect the current device/stream", 20 files incl. `buffer_utils.h` and every cub call site). No conflicts; tree dd8bb528 equals `git merge-tree --write-tree 00e803d upstream/main`. Merged because 4f8e186 rewrites the stream/cub surfaces hipify handles, so the combination is what this round should validate; GitHub still reported the PR CLEAN, so this was a choice, not forced. The merge built unchanged on HIP (rc=0, 318 warning lines). |
| e0d38de | item 4a: `[ROCm] Always use the bundled Philox4x32-10 block function` -- removes `hip_compiles`, the `shutil`/`subprocess` imports, `ROCM_HOME`/`include_paths`, the `FGS_HAVE_HIPRAND_PHILOX4X32_10` arm in `kernels_mcmc.cuh`, and the README hipRAND clause. |
| 6ed3888 | item 3: `Drop the Windows c10::ValueError link workaround` -- removes the `/ALTERNATENAME` block, `extra_link_args` and `import sys`. No `[ROCm]` prefix: it removes OS-gated code that names no HIP or ROCm. |
| a5d34e7 | items 1 and 4b: `[ROCm] Keep C++17 for CUDA builds and share the flag setup` -- one flag block again: `cxx_std = 'c++20' if IS_ROCM else 'c++17'`, `-ffast-math if IS_ROCM else -use_fast_math`, upstream's `ENABLE_NVCC_LINEINFO` line unchanged; `IS_ROCM = torch.version.hip is not None`. |
| ff9ebec | item 2: `[ROCm] Restore the scalar lerp name in helper_math.h` -- `kernel_utils.cuh` back to upstream byte for byte; the scalar `lerp` keeps upstream's name and body, declared `__device__` only on HIP (see below). |

Whole port vs upstream main is now 7 files, +79/-7 (`kernel_utils.cuh` dropped out of the diff). setup.py vs upstream: +8/-3.

### Item 4 checked: no hipRAND release provides `hiprand_Philox4x32_10` (the maintainer is right)

- Every hipRAND on this host is 3.4.0 (`HIPRAND_VERSION 300400`) with no `hiprand_Philox4x32_10` in `hiprand_kernel_rocm.h`: the image SDK (HIP 7.16), a ROCm 10.2 SDK in another job's directory, and two other TheRock SDK copies (`grep -c hiprand_Philox4x32_10` -> 0 in all five headers found).
- ROCm/rocm-libraries `develop` (read-only `gh api .../contents`): `projects/hiprand` `VERSION_STRING "3.4.0"`, 0 matches in `hiprand_kernel_rocm.h`.
- ROCm/rocm-libraries#14808 ("feat(rocrand, hiprand): add Philox4x32-10 block function"), the only source of the function: still OPEN, head 9b5027b2, `mergedAt` null.
- So the hipRAND arm the probe guarded could only ever be reached with a scratch build of #14808 (the 2026-11-01 rounds did exactly that); no shipped ROCm takes it. Device code after the removal is identical to 00e803d's (the probe failed on every real ROCm, so the bundled copy was always compiled).

### Item 1 checked: what needs C++20

- This torch (2.16.0a0) refuses C++17 on any backend: `g++ -std=c++17 -fsyntax-only` of `#include <torch/extension.h>` -> `torch/all.h:9: #error C++20 or later compatible compiler is required to use PyTorch.` (and the same from `ATen/ATen.h`); `-std=c++20` rc=0.
- pytorch history (`/var/lib/jenkins/pytorch`, read only): the guard is #178150 "[12/12] Enforce C++20 minimum in header guards" (landed 2026-04-19, reverted, relanded bab118ec759 2026-07-17). `aten/src/ATen/ATen.h` says "C++17 or later" at v2.9.0 through v2.13.0 and "C++20 or later" at v2.14.0 and v2.15.0-rc*. So the requirement is PyTorch >= 2.14 on CUDA and ROCm alike, not ROCm itself. As the maintainer asked, C++20 is applied only on ROCm; a CUDA build against PyTorch >= 2.14 will need it too, which is upstream's call. Said in the draft reply.

### Item 2: why a plain revert would break the ROCm build, and what was done instead

ROCm stays on C++20, and under C++20 libstdc++'s `<math.h>` (reached through `torch/extension.h`) does `using std::lerp;` at global scope -- the cause of the 2026-08-08 Linux regression (Validation 2026-08-08 above). Reproduced on this host with a standalone file (`agent_space/cxx/lerp_test3.hip`: `#include <math.h>`, the hipified `helper_math_hip.h`, a `__device__` caller and a kernel), hipcc `--offload-arch=gfx90a -c`:

| scalar lerp declared as | -std=c++17 | -std=c++20 |
|---|---|---|
| upstream's `inline __device__ __host__` (plain revert) | rc=0 | `error: declaration conflicts with target of using declaration already in scope` |
| `inline __device__` on HIP (ff9ebec) | rc=0 | rc=0 |

ff9ebec therefore restores the name, the body and both call sites, and on HIP (`__HIP_PLATFORM_AMD__ || USE_ROCM`, the guard the header already uses for the vector operators) declares the scalar `lerp` `__device__` only. clang's CUDA/HIP mode lets a `__device__` function coexist with a host function of the same signature; the only callers (`will_primitive_contribute`) are `__device__`. The declaration is not keyed on the compiler pass, so it is visible in both passes; the C++17 column stands in for a standard library that does not inject `lerp` into the global namespace (MSVC's), and a second file calling host `std::lerp` and device `lerp` in one TU also compiled (rc=0). CUDA builds see upstream's exact `__device__ __host__` definition. Device code: `codeobj_diff.py` of the merge build (still `lerp_scalar`) vs ff9ebec -> `verdict=identical` (409 exports, device ISA identical), so device code binds to this `lerp`, never to `std::lerp`.

Windows caveat (cannot test here): Windows ROCm uses clang-cl with MSVC's standard library, where `lerp` stays in namespace `std`. The `__device__` declaration is unconditional, so the Windows host pass sees it, unlike the 2026-06-08 `__HIP_DEVICE_COMPILE__`-gated form that left the host pass with no scalar overload. Expected to build; the Windows validator should confirm, and if it fails the symptom would be "no matching function for call to 'lerp'" in `kernel_utils_hip.cuh` during the host pass.

### Item 3: what `/ALTERNATENAME` worked around (for the Windows validator)

Added in b0d21d5 (2026-08-08 history rewrite; first written as the Windows delta be2217e, Validation 2026-06-08 windows-gfx1201 above). Symptom on Windows: the extension link fails with `LNK2001` on an unresolved `__imp_??0ValueError@c10@@QEAA@USourceLocation@1@V?$basic_string@DU?$char_traits@D@std@@V?$allocator@D@2@@std@@@Z`, i.e. the dllimport of the inherited constructor `c10::ValueError(c10::SourceLocation, std::string)`. Cause as recorded: `<torch/extension.h>` pulls in `ATen/TensorIndexing.h`, whose `TORCH_CHECK_VALUE` emits a dllimport reference to that constructor, and the `c10.dll` of the Windows ROCm torch used then (torch 2.9.1+rocm7.14.0a20260604, TheRock nightly, clang-cl) did not export it (MSVC-ABI DLLs do not export inherited constructors even for a `C10_API` class). The directive aliased the import to `__imp_??0Error@c10@@QEAA@USourceLocation@1@V?$basic_string...@Z`, which `c10.dll` does export (`ValueError` derives from `Error` and adds no data). It was needed on gfx1201/gfx1101 (torch 2.9.1, ROCm 7.14.0a20260604) and carried unchanged through the gfx1151 runs (torch 2.12.0+rocm7.14.0a20260519); no record shows whether torch 2.12 still needs it, because it was never removed there. What the Windows validator should look for: a link-time `LNK2001` / `lld-link: error: undefined symbol: __declspec(dllimport) public: __cdecl c10::ValueError::ValueError(struct c10::SourceLocation, class std::basic_string<...>)` when building the `.pyd`. If it appears, it is a torch packaging defect (missing export) to register with `deferred.py add rocm-bug-report` against this project and to take to jeff -- not something to put back in setup.py, since the maintainer refused it -- and the platform would need `set-blocked` with that reason until a torch exports the symbol. The moat-porting skill's `/ALTERNATENAME` line says a reproducer sits in the local `findings/` area; no file in this checkout's `findings/` matches, and this project has no `deferred.json`.

### Builds (gfx90a, `PYTORCH_ROCM_ARCH=gfx90a MAX_JOBS=32`, same recipe as Validation 2026-11-01)

```bash
git -C projects/faster-gaussian-splatting/src/FasterGSCudaBackend clean -xdfq
utils/timeit.sh faster-gaussian-splatting compile -- bash -c "cd $PWD/projects/faster-gaussian-splatting/src/FasterGSCudaBackend && python setup.py build_ext --inplace"
```
- merge d895974: rc=0, 318 `warning:` lines (copy kept in `agent_space/builds/merge`).
- ff9ebec: rc=0, 318 warning lines; `build.ninja` has `-std=c++20` (cxx and hipcc), no `FGS_HAVE_HIPRAND`.
- baseline 00e803d (`git archive` into `agent_space/builds/old`): rc=0, 360 warning lines, as recorded on 2026-11-01. The 42-line drop comes with upstream's 4f8e186 (the merge alone gives 318).

### GPU tests (`gpu_tests/` plus rewritten `agent_space/scripts/noise_dump.py`, `bitcmp.py`, `run_all.sh`, `stream_check.py`)

```bash
utils/timeit.sh faster-gaussian-splatting test -- bash agent_space/scripts/run_all.sh <00e803d build> <ff9ebec build> agent_space/out_porter
python agent_space/scripts/stream_check.py <ff9ebec build> projects/faster-gaussian-splatting/gpu_tests
```
rc=0, every sub-step rc=0. Against Validation 2026-11-01 (linux-gfx90a, 00e803d):
- add_noise vs 00e803d: **27/27 bit-identical**; 9/9 groups advance between calls (same as last record).
- new_checks.py **31/31** (Philox + Box-Muller 8.65e-7 over 228 primitives; std 0.9982..1.0030; max |corr| 4.30e-3; wave64 halves 0.9983/1.0021; coverage 0.96..1.00). Same.
- train_check.py **3/3** (Adam max abs 3.81e-6; L1 0.1204 -> 0.0081). Same.
- det.py **3/3, 0 diff** at 200k/100k/50k. Same.
- run_outputs 00e803d vs ff9ebec, 84 tensors: inference, train_image, filter3d_vis bit-identical in all 7 scenes, filter3d finite values and inf masks equal 7/7; 29/84 bit-equal old-vs-new and 29/84 new-vs-new2 (same as last record). Worst relL2 old-vs-new / new-vs-new2 (200k scene): grad_means 2.57e-7 / 2.59e-7, grad_scales 2.47e-6 / 2.36e-6, grad_rotations 3.09e-6 / 2.81e-6, grad_opacities 2.63e-7 / 2.45e-7, grad_sh0 2.51e-7 / 2.43e-7, grad_shrest 2.53e-7 / 2.45e-7, dinfo 2.09e-7 / 2.24e-7, pruning (1001 scene) 2.26e-6 / 2.63e-6. Old-vs-new at run-to-run level; upstream's 4f8e186 changed no arithmetic.
- New this round, for 4f8e186 ("respect the current device/stream"): `stream_check.py` runs forward, backward and inference for a 50k scene on a side `torch.cuda.Stream` and on the default stream: images bit-equal, worst gradient relL2 1.46e-6, rc=0.
- Differences from the last record: none in counts. Warning lines 360 -> 318 come from the upstream merge, as above.

### CUDA no-regression (nvcc 12.8 at C++17)

`unifdef -U__HIP_PLATFORM_AMD__ -UUSE_ROCM` on every changed header vs upstream main: `kernels_forward.cuh` identical; `helper_math.h` differs only by comments and the never-defined `#ifndef HELPER_MATH_SKIP_VECTOR_OPS` wrapper (the scalar `lerp` is upstream's text); `buffer_utils.h` only by a comment; `kernels_mcmc.cuh` only by `#include <cmath>` and the host-only `rsqrt` -> `1 / std::sqrt` from the published PR. setup.py's CUDA flags are upstream's again (`-std=c++17`, `-O3`, `-use_fast_math`; `/std:c++17` for MSVC).

nvcc 12.8.93 from an existing toolkit at `/tmp/cuda-12.8` (read only; it ships cuRAND and CUB), gcc 13.3, script `agent_space/cudagate/run.sh`:
```bash
nvcc -std=c++17 -O3 -use_fast_math -I<utils,rasterization,densification,adam,filter3d include dirs> -arch=sm_80 -c <tu>.cu -Xcompiler -Wall
nvcc -std=c++17 -O3 -use_fast_math <same> -arch=sm_80 -ptx <tu>.cu
```
forward.cu, backward.cu, inference.cu, pruning_scores.cu, mcmc.cu (the five TUs that need no torch headers) at upstream main 4f8e186 and at ff9ebec: all rc=0, 0 warnings. sm_80 PTX identical between the two for all five once nvcc's per-TU `_INTERNAL_<hash>_..._cu_<hash>` names (path and content hash) are normalized (58762 / 59357 / 58490 / 58639 / 454 lines). The four torch-dependent TUs (adam, filter3d, rasterization_api, densification_api) were not compiled (no CUDA build of torch here); their CUDA-visible text is unchanged by the port except through the headers above. CUDA 11 itself was not available to test; the CUDA path is upstream's C++17 build again.

### Completion checks

- `python3 utils/jargon.py --port faster-gaussian-splatting` -> `jargon: clean` (range main(4f8e186)..moat-fix-14).
- `utils/prose.py` on all four commit messages -> clean; titles 59/49/59/53 chars; bodies unwrapped, AI disclosure, fenced Test Plan, no trailers.
- `git -C projects/faster-gaussian-splatting/src status --porcelain`: untracked build output only.
- `advance-head ff9ebec006c585c7ffec18270b51a52bb200052e`: every platform now reads `revalidate`.

## Lesson for cuda-to-rocm: when the maintainer keeps the name, declare the helper `__device__` only on HIP

Promoted to cuda-to-rocm/references/build-headers-macros.md in f3bbd68e.

For `references/build-headers-macros.md`, as an addition to the entry "A helper whose name the standard library also declares must NOT be guarded on `__CUDA_ARCH__`/`__HIP_DEVICE_COMPILE__`". That entry's fix (rename to a name the standard library does not use) is the cleanest, but an upstream maintainer may refuse the rename. If every caller of the helper is device code, a second fix keeps the name: on HIP only, declare it `__device__` (not `__host__ __device__`), unconditionally, not keyed on the compiler pass. clang's CUDA/HIP mode treats a `__device__` function and a host function of the same signature as distinct overloads, so it coexists with libstdc++'s global `using std::lerp;`, and because it is declared in both passes, the host pass with a standard library that keeps `lerp` in `std` (MSVC STL) still finds it when parsing device function bodies. Measured with hipcc (HIP 7.16) on a file that includes `<math.h>` and calls `lerp(float, float, float)` from a `__device__` function: `__host__ __device__` fails at `-std=c++20` with "declaration conflicts with target of using declaration already in scope"; `__device__` compiles at `-std=c++17` and `-std=c++20`, and the extension's device ISA was identical to the renamed version. Not valid when host code also calls the helper (a host call to a `__device__` function is a compile error). Also worth stating near it: PyTorch's own headers require C++20 from 2.14 on (`#error C++20 or later compatible compiler is required to use PyTorch`, pytorch#178150; 2.13 and earlier accept C++17), on CUDA and ROCm alike, which is what exposes the `std::lerp` collision in the first place. (faster-gaussian-splatting, upstream review asked for C++17 on CUDA and no rename; Windows not yet validated at the time of writing)

## Review 2026-11-20 (linux-gfx90a) -- fix round moat-fix-14, 00e803d...ff9ebec -> review-passed

pr-review skill, local-branch mode, findings fact-checked inline (no child agents in this job). Scope split as asked: upstream's merged commits (090e8ad README, 4f8e186 via merge d895974) and our four commits (e0d38de, 6ed3888, a5d34e7, ff9ebec). Fork clone has no modified tracked files; `moat-fix-14` is 0 commits behind fork `main` and 0 behind `upstream/main` (fetched).

### Upstream's merged code, read for HIP fault classes (no finding)

- The merge is pure (tree equals `git merge-tree 00e803d upstream/main`), and no port hunk needed a change: the only file both sides touch is `buffer_utils.h`, where the `namespace cub = hipcub;` alias sits above upstream's `counters` change.
- 4f8e186 moves every launch, memset and cub call onto `at::cuda::getCurrentCUDAStream()` (hipified to the HIP current stream) and drops the private `memset_stream`; that removes, rather than adds, a cross-stream ordering hazard. The cub calls now pass `0, sizeof(uint) * 8, stream` explicitly (begin_bit 0, so the hipCUB begin_bit issue noted in plan.md does not apply).
- `cudaMemcpyAsync(&counters, ..., D2H, stream)` into a pageable stack `uint2` is followed by `cudaStreamSynchronize(stream)` before the host reads it (forward.cu:90, inference.cu:91, pruning_scores.cu:89): correct on HIP; the pageable-copy fault class concerns H2D sources and missing syncs.
- `n_buckets = n_instances / 32 + n_tiles` (forward.cu:228) is an upper bound on the sum of `div_round_up(range, 32u)` per tile (kernels_forward.cuh:377). The 32 is the bucket size (instances per bucket), not a wavefront width. Backward launches `n_buckets` blocks of 32 threads and returns early when `bucket_idx >= tile_bucket_offsets[n_tiles - 1]` (kernels_backward.cuh:335), a block-uniform exit before any tile collective, so the extra blocks read no unwritten bucket data (ROCm does not zero fresh allocations, so this guard matters and is there).
- GPU evidence for the combination: images bit-identical to 00e803d in 7 scenes, and a side-stream run equal to the default-stream run (porter round above).

### Our commits (no finding)

- e0d38de: the hipRAND arm and probe are gone completely (`grep -rn FGS_HAVE\|hip_compiles\|ROCM_HOME\|include_paths` over the tree: none); no orphan imports left (`shutil`, `subprocess`, `sys` all removed with their last use). The claim behind it was checked against five installed hipRAND copies, hipRAND `develop` and the still-open rocm-libraries#14808. README no longer mentions hipRAND.
- 6ed3888: `/ALTERNATENAME`, `extra_link_args` and `import sys` removed; the `CUDAExtension(...)` call is upstream's again. No prefix is right: it removes OS-gated code that names no HIP or ROCm. Windows risk is recorded in the porter round with the exact symptom to look for.
- a5d34e7: one flag block; CUDA flags are byte-for-byte upstream's (`-std=c++17` / `/std:c++17`, `-O3`, `-use_fast_math`, `-lineinfo` when enabled). On ROCm, `ENABLE_NVCC_LINEINFO=True` would only draw an "argument unused" warning from hipcc (checked), and it is off by default and named for nvcc. `torch.version.hip` exists on every PyTorch the README covers. The C++20 rationale was checked against pytorch tags (v2.13.0 "C++17 or later", v2.14.0 "C++20 or later").
- ff9ebec: `kernel_utils.cuh` is upstream byte for byte; the CUDA side of the scalar `lerp` is upstream's text; the HIP guard is the same macro pair the header already uses. A plain revert was shown to fail the Linux ROCm C++20 compile, and the `__device__` form was shown to compile at C++17 and C++20; device ISA identical to the `lerp_scalar` build (`codeobj_diff.py` -> identical). No host caller of the scalar `lerp` exists (the HIP build would reject one).
- Fault-class walk of the delta: wavefront (no new warp or mask code in our commits; upstream's new code uses no lane masks), memory and streams (above), textures (none), numerics (device ISA identical across our commits; images bit-identical), headers and macros (the `lerp` case), build and link (setup.py only), libraries (hipRAND path removed), Windows (`/ALTERNATENAME` removal recorded as untested here).
- CUDA path: compiled with nvcc 12.8 at C++17 for the five torch-free TUs, PTX identical to upstream main after normalizing nvcc's per-TU hash names; the four torch TUs were not compiled (no CUDA torch here). Stated plainly in the porter round, not treated as a full CUDA gate.
- Commit hygiene: titles 59/49/59/53; `[ROCm]` on the three ROCm-specific commits and not on 6ed3888; bodies explain why, disclose the AI agent, carry fenced Test Plans with commands a maintainer can run; no trailers; `jargon.py --port` clean; `prose.py` clean; ASCII.
- Lesson section above ("when the maintainer keeps the name, declare the helper `__device__` only on HIP"): checked against the reproduction in the porter round and the pytorch tags; its limit (host callers) is stated. It refines rather than contradicts the existing entry.

### Not for the code, for jeff

The upstream PR body still describes the old change (C++20 on every platform, `/ALTERNATENAME`, `lerp_scalar`, the hipRAND path) and its validation lists counts from before this round. Editing it is an upstream write; flagged in the draft below.

### Verdict

**review-passed** at ff9ebec. The Windows build without `/ALTERNATENAME`, and with the HIP `__device__` scalar `lerp`, still needs a Windows validator run.

## Validation 2026-11-20 (linux-gfx90a, revalidate at ff9ebec)

Platform: AMD Instinct MI250X / MI250 (gfx90a, CDNA2, wave64), torch 2.16.0a0+git6c3af02, HIP 7.16.26385 (TheRock SDK wheels, hipRAND 3.4.0), `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0`. Fork checkout `projects/faster-gaussian-splatting/src` on `moat-fix-14` at `ff9ebec006c585c7ffec18270b51a52bb200052e` (= `head_sha`, = the fork's remote tip). Full real-GPU run from a clean tree, no carry-forward (the delta includes upstream's 4f8e186 and changes the host code).

### Build
```bash
export PYTORCH_ROCM_ARCH=gfx90a MAX_JOBS=32
git -C projects/faster-gaussian-splatting/src/FasterGSCudaBackend clean -xdfq
utils/timeit.sh faster-gaussian-splatting compile -- bash -c "cd $PWD/projects/faster-gaussian-splatting/src/FasterGSCudaBackend && python setup.py build_ext --inplace"
```
PASS, rc=0, 318 `warning:` lines, 0 errors. `llvm-objdump --offloading` (SDK `_rocm_sdk_core/lib/llvm/bin`): 7 bundles, all `hip-amdgcn-amd-amdhsa--gfx90a`.

### GPU tests (`gpu_tests/` + `agent_space/scripts/{noise_dump,bitcmp,run_all,stream_check}.py|sh`, baseline = 00e803d build)
```bash
utils/timeit.sh faster-gaussian-splatting test -- bash agent_space/scripts/run_all.sh <00e803d build> <ff9ebec build> agent_space/out_val
python agent_space/scripts/stream_check.py <ff9ebec build> projects/faster-gaussian-splatting/gpu_tests
```
rc=0, every sub-step rc=0.
- add_noise vs 00e803d: 27/27 bit-identical; 9/9 groups advance.
- new_checks.py 31/31; train_check.py 3/3 (Adam 3.81e-6, L1 0.1204 -> 0.0080); det.py 3/3, 0 diff.
- run_outputs 00e803d vs ff9ebec (84 tensors): inference/train_image/filter3d_vis 21/21 bit-identical, filter3d finite values and inf masks 7/7 equal, 29/84 bit-equal both old-vs-new and new-vs-new2, worst relL2 old-vs-new 3.57e-6 vs run-to-run 3.02e-6 (atomic order).
- side stream vs default stream: images bit-equal, gradients 6.63e-7.

Same counts as Validation 2026-11-01 (linux-gfx90a, 00e803d); the final L1 0.0080 vs 0.0081 is the known last-digit spread with MCMC noise.

### CUDA no-regression gate

nvcc 12.8, `-std=c++17`, sm_80: the five torch-free TUs compile at ff9ebec and at upstream main with identical PTX after normalizing per-TU hash names (porter round above). The torch-dependent TUs were not compiled: `cuda-not-validated: no CUDA build of PyTorch on this host` for adam.cu, filter3d.cu, rasterization_api.cu, densification_api.cu (their CUDA-visible text changes only through headers shown identical to upstream under `unifdef`).

### Completion checks

- `python3 utils/jargon.py --port faster-gaussian-splatting` -> `jargon: clean`.
- README: ROCm build beside the CUDA one in Setup (`PYTORCH_ROCM_ARCH` pip command) and the ROCm bullet in Requirements; the hipRAND clause is gone, matching the code.
- `git -C projects/faster-gaussian-splatting/src status --porcelain`: untracked build output only.

### Verdict

**completed**, `linux-gfx90a`, `validated_sha=ff9ebec006c585c7ffec18270b51a52bb200052e`. Still owed at this head: the `wave32` and `windows` gates (any RDNA platform, and a Windows run, which also settles whether the `/ALTERNATENAME` removal and the HIP `__device__` scalar `lerp` build there).

## Validation 2026-11-20 (linux-gfx1201, port-ready at ff9ebec)

Requested by jeff (fleet job), wave32 gate for fix round moat-fix-14. Platform: AMD Radeon AI PRO R9700 (gfx1201, RDNA4, wave32; `warp_size` 32), torch 2.16.0a0+git6c3af02, HIP 7.16.26385 (TheRock SDK wheels in the image venv, hipRAND 3.4.0), `HIP_VISIBLE_DEVICES=2` (dispatcher pin, kept), every GPU run under `ulimit -c 0`, one run, no loops. Fork freshly cloned into `projects/faster-gaussian-splatting/src`, `protect-fork` installed, `moat-fix-14` checked out at `ff9ebec006c585c7ffec18270b51a52bb200052e` (= `head_sha`, = the fork's remote tip). Nothing pushed to the fork. Full real-GPU run from a clean tree.

### Build
Same recipe as Validation 2026-11-20 (linux-gfx90a), arch and job count changed. Baseline 00e803d from `git archive` into `agent_space/builds/old`.
```bash
export PYTORCH_ROCM_ARCH=gfx1201 MAX_JOBS=12
utils/timeit.sh faster-gaussian-splatting compile -- bash -c "cd $PWD/projects/faster-gaussian-splatting/src/FasterGSCudaBackend && python setup.py build_ext --inplace"
utils/timeit.sh faster-gaussian-splatting compile -- bash -c "cd $PWD/agent_space/builds/old/FasterGSCudaBackend && python setup.py build_ext --inplace"
```
ff9ebec: PASS, rc=0, 318 `warning:` lines, 0 errors; `build.ninja` has `-std=c++20` (cxx and hipcc), no `FGS_HAVE_HIPRAND`. 00e803d: rc=0, 360 warning lines. Same counts as gfx90a. `llvm-objdump --offloading` (SDK `_rocm_sdk_core/lib/llvm/bin`): 7 bundles, all `hip-amdgcn-amd-amdhsa--gfx1201`. `codeobj_diff.py` 00e803d vs ff9ebec -> `differ` (exported-symbol changes from upstream's 4f8e186 signatures, e.g. `add_noise`, `pruning_scores`); expected for a delta that includes upstream code, not used for any shortcut.

### GPU tests (`gpu_tests/` + `agent_space/scripts/{noise_dump.py,bitcmp.py,stream_check.py,run_all.sh}`, rewritten from the recorded design, scratch)
```bash
utils/timeit.sh faster-gaussian-splatting test -- bash agent_space/scripts/run_all.sh <00e803d build> <ff9ebec build> agent_space/out_val
python agent_space/scripts/stream_check.py <ff9ebec build> projects/faster-gaussian-splatting/gpu_tests
```
rc=0, every sub-step rc=0 (test phase 24.7 s).
- add_noise vs 00e803d: 27/27 bit-identical; 27/27 calls changed their input; 9/9 groups advance.
- new_checks.py 31/31 (Philox + Box-Muller 8.65e-7 over 228 primitives; std 0.9982..1.0030; max |corr| 4.30e-3; lane halves 0.9983/1.0021; coverage 0.96..1.00; abs-grad delta within run-to-run in all 4 scenes).
- train_check.py 3/3 (FusedAdam vs torch.optim.Adam 3.73e-6; L1 0.1204 -> 0.0081).
- det.py 3/3, 0 diff (0 px) at 200k/100k/50k, training forward and inference.
- run_outputs 00e803d vs ff9ebec (84 tensors): inference/train_image/filter3d_vis 21/21 bit-identical, filter3d finite values and inf masks 7/7 equal, 29/84 bit-equal both old-vs-new and new-vs-new2. Worst relL2 old-vs-new / new-vs-new2: grad_means 2.48e-7 / 2.41e-7, grad_scales 2.44e-6 / 2.50e-6, grad_rotations 2.87e-6 / 2.97e-6, grad_opacities 2.56e-7 / 2.08e-7, grad_sh0 2.56e-7 / 2.59e-7, grad_shrest 2.58e-7 / 2.58e-7, dinfo 1.97e-7 / 2.00e-7, pruning 2.50e-7 / 2.94e-7. Old-vs-new at run-to-run level (float-atomic order).
- side stream vs default stream (50k, 1280x720): images bit-equal, worst gradient relL2 1.14e-6.

Against Validation 2026-11-20 (linux-gfx90a, ff9ebec): every count is the same (27/27, 9/9, 31/31, 3/3, 0 diff, 21/21, 7/7, 29/84 twice, stream images bit-equal). The only differences are magnitudes at run-to-run level: Adam 3.73e-6 vs 3.81e-6 (gfx1100 at 00e803d: 3.87e-6), final L1 0.0081 vs 0.0080 (the known last-digit spread with MCMC noise), worst gradient relL2 old-vs-new 2.87e-6 vs 3.57e-6 and side-stream gradients 1.14e-6 vs 6.63e-7, both from float-atomic ordering differing per GPU and run; images are bit-exact on both. Philox error and noise statistics are identical to the digit (the noise is computed per element, independent of wave width).

### CUDA no-regression gate
Not rerun: already recorded at this head_sha (Porter and Validation 2026-11-20, linux-gfx90a: nvcc 12.8, `-std=c++17`, sm_80, five torch-free TUs, PTX identical to upstream main; `cuda-not-validated` for the four torch-dependent TUs).

### Completion checks
- `python3 utils/jargon.py --port faster-gaussian-splatting` -> `jargon: clean` (local `main` set to `upstream/main`).
- README: ROCm build beside the CUDA one in Setup (`PYTORCH_ROCM_ARCH`, gfx1201 named as an example) and the ROCm bullets in Requirements.
- `git -C projects/faster-gaussian-splatting/src status --porcelain`: empty.

### Verdict
**completed**, `linux-gfx1201`, `validated_sha=ff9ebec006c585c7ffec18270b51a52bb200052e`; satisfies the `wave32` gate at this head. Still owed: the `windows` gate (the `/ALTERNATENAME` removal and the HIP `__device__` scalar `lerp` under MSVC's standard library).

## Fix review PR draft

For `upstream.py --fix-review --apply --name faster-gaussian-splatting --title <title> --body-file <the body below, through the end of the Upstream reply section>` (moat-fix-14 -> moat-port). Not opened; jeff opens it once the remaining gates pass.

Title: `Address review on #14: C++17 for CUDA, bundled Philox, no ALTERNATENAME`

Body:

Answers the maintainer's review of nerficg-project/faster-gaussian-splatting#14 (fhahlbohm, 2026-11-14, one top-level comment, no line comments). He asked for four changes: (1) keep C++17, because a lot of 3DGS code still builds with CUDA 11, and apply C++20 only to ROCm builds if they need it; (2) with C++17 kept, revert the `lerp` -> `lerp_scalar` rename in `helper_math.h` (the HIP guard on the vector operators is fine); (3) drop the Windows `/ALTERNATENAME` workaround as unrelated to AMD support; (4) remove the hipcc check and the hipRAND path, since no hipRAND release provides `hiprand_Philox4x32_10`, always use the bundled implementation, and do not duplicate the flag setup per platform. All four are done.

Commits on top of the published tip 00e803d:

- d895974 merges upstream main (090e8ad README, 4f8e186 "Remove two host syncs per training step and respect the current device/stream"). There were no conflicts, and the merge built unchanged on ROCm. It was merged because 4f8e186 rewrites the stream and cub call sites that the HIP translation handles, so this round tests the code the maintainer would actually merge.
- e0d38de `[ROCm] Always use the bundled Philox4x32-10 block function`: removes the hipcc compile check from setup.py, the hipRAND branch from `kernels_mcmc.cuh` and the hipRAND clause from the README. The maintainer is right: every hipRAND checked is 3.4.0 without the function (the ROCm 7.16 SDK, a ROCm 10.2 SDK, hipRAND develop), and ROCm/rocm-libraries#14808, the PR that adds it, is still open. Device code does not change, because the bundled copy was the only one any real ROCm compiled.
- 6ed3888 `Drop the Windows c10::ValueError link workaround`: removes the `/ALTERNATENAME` directive, `extra_link_args` and `import sys`.
- a5d34e7 `[ROCm] Keep C++17 for CUDA builds and share the flag setup`: one flag block again. CUDA gets upstream's exact flags (`-std=c++17`, `-O3`, `-use_fast_math`); ROCm gets `-std=c++20` and `-ffast-math`. C++20 stays on ROCm because PyTorch 2.14 and later refuse anything older (`#error C++20 or later compatible compiler is required to use PyTorch`; 2.13 and earlier accept C++17). That is true on CUDA as well, which the reply mentions.
- ff9ebec `[ROCm] Restore the scalar lerp name in helper_math.h`: `kernel_utils.cuh` is upstream's again, and so is the scalar `lerp` on CUDA. A plain revert would break the Linux ROCm build: under C++20, libstdc++'s `<math.h>` puts `std::lerp(float, float, float)` in the global namespace, and a `__host__ __device__` definition of the same signature fails with "declaration conflicts with target of using declaration already in scope" (reproduced). So on HIP the scalar `lerp` is declared `__device__` only. Its callers are all device code, and device code is identical to the `lerp_scalar` build.

The port's whole diff against upstream main is now 7 files, +79/-7 (it was 8 files, +150/-17).

Retested on an AMD Instinct MI250X (gfx90a) at ff9ebec, built from clean. Every count matches the last validation of 00e803d on this GPU: add_noise 27/27 bit-identical to 00e803d; 31/31 rasterizer and noise checks; 3/3 training checks (FusedAdam vs torch.optim.Adam 3.81e-6, a 300-iteration fit L1 0.1204 -> 0.0080); forward determinism 0 diff at 200k/100k/50k Gaussians; images bit-identical to 00e803d in all 7 scenes, with gradients at run-to-run level (3.6e-6 vs 3.0e-6). New this round, for upstream's stream change: a forward, backward and inference run on a side stream matches the default stream. CUDA: the five torch-free translation units compile with nvcc 12.8 at `-std=c++17`, with sm_80 PTX identical to upstream main's; the four torch-dependent ones were not compiled (no CUDA build of PyTorch on that host).

Also retested on an AMD Radeon AI PRO R9700 (gfx1201, wave32) at ff9ebec, built from clean: every count above is the same, with images bit-identical to 00e803d and gradients at run-to-run level, and the side-stream run matches the default stream.

Not yet tested: Windows at this head. Removing `/ALTERNATENAME` (item 3) affects only the Windows build, and so does the `__device__` scalar `lerp` under MSVC's standard library. The Windows validation has to show whether the extension still links on the Windows ROCm PyTorch in use there. If the old `LNK2001` on `c10::ValueError(SourceLocation, std::string)` comes back, that is a missing export in that PyTorch build, and this round does not work around it, per the maintainer.

## Upstream reply

Thanks for the review. All four are done.

1. CUDA builds are back on C++17; only ROCm builds use C++20. For what it's worth, the C++20 requirement comes from PyTorch itself: since 2.14 its headers stop with `#error C++20 or later compatible compiler is required to use PyTorch`, on CUDA too, so a CUDA build against 2.14 or newer will need C++20 as well.
2. The `lerp_scalar` rename is reverted and `kernel_utils.cuh` is back to the original. Because ROCm builds still use C++20, libstdc++'s `<math.h>` puts `std::lerp(float, float, float)` in the global namespace there, which conflicts with a `__host__ __device__` scalar `lerp`. So on HIP only, that one overload is declared `__device__`; the CUDA side of `helper_math.h` keeps the original definition.
3. The `/ALTERNATENAME` workaround is gone.
4. You're right, no hipRAND release has `hiprand_Philox4x32_10` yet; it only exists in an open rocm-libraries PR. The compile check and the hipRAND path are removed and the bundled implementation is always used. `setup.py` is back to a single flag setup that differs only in the language standard and the fast-math flag.

I also merged the current main (including your stream changes) and re-ran the tests on an AMD Instinct MI250X and an AMD Radeon AI PRO R9700.

## Notes for jeff (not part of the PR body)

- Before opening the fork review PR, the `windows` gate needs a validation at ff9ebec (linux-gfx90a and linux-gfx1201 are completed there; gfx1201 satisfies `wave32`). Once more GPUs pass, update the last sentence of the reply to name them; it must name only GPUs with a completed validation at the merged head.
- The upstream PR body is out of date after this round: it still describes C++20 on every platform, the `/ALTERNATENAME` directive, `lerp_scalar` and the hipRAND path, and its validation lists counts from older heads. Editing it is an upstream write and your call; the reply above covers the changes.
- The fork's `main` mirror is still d23bb78 (upstream is at 4f8e186); it was not pushed this round.

## Validation 2026-11-20 (windows-gfx1151, revalidate at ff9ebec)

Requested by jeff via the checkup session; windows gate for fix round moat-fix-14. Platform: AMD Radeon 8060S (gfx1151, RDNA3.5, wave32 APU), Windows 11, torch 2.12.0+rocm7.14.0a20260519 (`agent_space/torch_venv`, Python 3.13), env from `agent_space/win_torch_env.sh` (clang-cl host, ROCm 7.14 hipRAND), `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0`, one GPU process at a time, `MAX_JOBS=8`, no loops. Fork cloned fresh into `agent_space/fgs14/src` (AMD-Ecosystem/faster-gaussian-splatting), `moat-fix-14` detached at `ff9ebec006c585c7ffec18270b51a52bb200052e` (= `head_sha`). Nothing pushed to the fork. Same recipe as Validation 2026-11-01 (windows-gfx1151, 00e803d). Baseline outputs: the 00e803d run kept at `D:/Develop/fgsval/out/{head.pt,noise_head.pt}`.

### Build (no `/ALTERNATENAME`, C++20 + `-ffast-math` single flag block, bundled Philox only, HIP `__device__` scalar `lerp`)
```bash
source agent_space/win_torch_env.sh; export MAX_JOBS=8
utils/timeit.sh faster-gaussian-splatting compile -- "$TORCH_PY" -m pip install -e D:/Develop/moat/agent_space/fgs14/src/FasterGSCudaBackend --no-build-isolation
```
PASS, rc=0, 79 s (compile phase), `_C.cp313-win_amd64.pyd` (11.6 MB) built, 0 errors, no LNK2001, no "no matching function for call to 'lerp'" (the one caveat the porter flagged for MSVC's standard library). Import and every GPU entry point ran.

**`/ALTERNATENAME` finding: the extension links, loads and runs without it on torch 2.12.0+rocm7.14.0a20260519.** setup.py at ff9ebec has no `extra_link_args`. The `c10::ValueError(SourceLocation, std::string)` dllimport the directive aliased resolves with this torch; the workaround was needed only on the torch 2.9.1+rocm7.14.0a20260604 of the gfx1201/gfx1101 runs. Not tested here: torch 2.9.x (not installed on this host), so the maintainer's drop is safe for torch >= 2.12 on Windows ROCm and unproven on 2.9.1.

### GPU tests (`gpu_tests/` plus scratch `noise_dump.py`, `bitcmp.py` from `agent_space/fgs99`; script `agent_space/fgs14/out/run.sh`; test phase 37.7 s, rc=0, every sub-step rc=0)
- add_noise vs 00e803d: **27/27 bit-identical**.
- new_checks.py: **31/31 PASS** (Philox + Box-Muller 8.65e-7 over 228 primitives; std 0.9982..1.0030; max |corr| 4.30e-3; lanes 0.9983/1.0021; coverage 0.96..1.00).
- train_check.py: **3/3 PASS** (FusedAdam vs torch.optim.Adam 3.73e-6; L1 0.1204 -> 0.0080).
- det.py: **3/3, 0 px diff** (200k/100k 1920x1080, 50k 1280x720; training forward and inference).
- run_outputs 00e803d vs ff9ebec (84 tensors): inference/train_image/filter3d_vis 21/21 bit-identical; 29/84 bit-equal old-vs-new and 29/84 new-vs-new2; worst relL2 old-vs-new 1.20e-6, new-vs-new2 1.26e-6 (200k scene, float-atomic order). filter3d rows show NaN in compare.py because both sides carry the same inf entries (same inf masks as Linux).
- Not run: stream_check.py (a scratch script that lives on the Linux hosts and was not reproduced here; the porter and both Linux validators ran it).

### Against the earlier Windows record (windows-gfx1151, 00e803d) and gfx90a (ff9ebec)
Every count matches both: 27/27, 31/31, 3/3, 3/3 0 diff, 21/21 images bit-identical, 29/84 twice. Magnitudes differ only at run-to-run level: Adam 3.73e-6 (Windows 00e803d 3.73e-6; gfx90a 3.81e-6), L1 0.0080 (0.0081 earlier; gfx90a 0.0080), worst relL2 1.2e-6 here vs 4.7e-6 (Windows 00e803d, 200k) and 3.57e-6 (gfx90a), from float-atomic ordering per GPU. No new failure.

### Not done
CUDA gate: no toolkit use here (recorded at this head by linux-gfx90a). jargon/README: verified clean by linux-gfx90a and linux-gfx1201 at this same head; no local project clone in this worktree. `git status --porcelain` of the fresh clone: only the untracked `.pyd`. `codeobj_diff.py` does not apply to COFF.

### Verdict
**completed**, `windows-gfx1151`, `validated_sha=ff9ebec006c585c7ffec18270b51a52bb200052e`; satisfies the `windows` gate at this head.
## CUDA compile check 2026-11-20 (nvcc 12.8, whole extension) -- moat-fix-14 head ff9ebec

Requested by jeff (fleet job, mi355 host: NVIDIA nvcc, no NVIDIA GPU, so compile, link and import only). This extends the CUDA no-regression record above, which compiled only the five torch-free TUs: this time the whole extension was built with the project's own setup.py under nvcc against a CUDA build of PyTorch, so the merged flag block (`cxx_std = 'c++20' if IS_ROCM else 'c++17'`) ran as a CUDA user would run it. No platform state changed, nothing pushed to the fork.

Trees: upstream main 4f8e186 (`git rev-parse upstream/main` = 4f8e18690464250c2443bfed79d17a36f5c99faf, the commit d895974 merged) and `origin/moat-fix-14` = ff9ebec006c585c7ffec18270b51a52bb200052e (= recorded `head_sha`; `merge-base --is-ancestor upstream/main origin/moat-fix-14` true). Each exported with `git archive` into `agent_space/cudabuild/{upstream,port}`.

Toolchain: nvcc 12.8.93 (`/usr/local/cuda-12.8`, image, read only), gcc 13.3, Python 3.11 job venv with torch 2.11.0+cu128 (newest cu128 wheel on download.pytorch.org; it still accepts C++17, the C++20 header guard arrives in torch 2.14). Installed into the job venv only: `$FLEET_VENV/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128`.

Build, the README's documented `pip install ... --no-build-isolation` path as a wheel so both trees build into the same venv:
```bash
export CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH TORCH_CUDA_ARCH_LIST="8.0;12.0" MAX_JOBS=32
utils/timeit.sh faster-gaussian-splatting compile -- "$FLEET_VENV/bin/python" -m pip wheel -v --no-build-isolation --no-deps -w agent_space/cudabuild/whl-<tree> agent_space/cudabuild/<tree>/FasterGSCudaBackend
```

| | upstream 4f8e186 | port ff9ebec |
|---|---|---|
| rc | 0 | 0 |
| TUs compiled | 10 (bindings.cpp + 9 .cu, incl. adam, filter3d, rasterization_api, densification_api) | same 10 |
| flags seen in log | `-std=c++17` x10, `-use_fast_math` x9, sm_80 + sm_120 gencode x9 | identical |
| `warning` / `error` lines in log | 0 / 0 | 0 / 0 |
| cubins in `_C.so` | 18 (9 TUs x 2 arches) | 18 |
| SASS (`cuobjdump -sass`, nvdisasm from the venv's triton wheel) | sm_80 359296 lines, sm_120 367282 lines, 130 functions each | byte-identical to upstream, raw, no normalization needed |
| dynamic exports (`nm -D --defined-only`) | 332 | 332 |
| `import torch, FasterGSCudaBackend._C` (no GPU) | ok, 8 public functions | ok, 8 |

So the port changes nothing on the CUDA path: same flags, no `-std=c++20` or `-ffast-math` reaches nvcc, no new diagnostics, identical device code for both arches. The `cuda-not-validated` caveat above for adam.cu, filter3d.cu, rasterization_api.cu and densification_api.cu is resolved: all four compile and link under nvcc at C++17 at ff9ebec as at upstream.

Not covered: running anything on an NVIDIA GPU (none here); CUDA 11 (unavailable); a CUDA torch >= 2.14 (its C++20 header guard would reject upstream's and the port's `-std=c++17` alike, the point made in the maintainer reply, not a port difference; not built here).

## Validation 2026-11-30 (linux-gfx1100, revalidate at ff9ebec)

Requested by jeff (fleet job) after upstream PR #14 merged on 2026-11-30 (squash `cd06cb2` on upstream main; its tree equals the fork's `moat-port` tip `48fc25a`, the maintainer's merge of upstream main onto `ff9ebec`). This platform last validated at 00e803d. Platform: AMD Radeon Pro W7800 48GB (gfx1100, RDNA3, wave32), torch 2.16.0a0+git6c3af02, HIP 7.16.26385 (TheRock SDK wheels in the image venv, hipRAND 3.4.0), `HIP_VISIBLE_DEVICES=1` (dispatcher pin, kept), every GPU run under `ulimit -c 0`, one GPU process at a time. Fork freshly cloned into `projects/faster-gaussian-splatting/src`, detached at `ff9ebec006c585c7ffec18270b51a52bb200052e` (= `head_sha`). Nothing pushed to the fork. Full real-GPU run from a clean tree, no carry-forward.

### Build
Same recipe as Validation 2026-11-20 (linux-gfx90a / linux-gfx1201); baseline 00e803d from `git archive` into `agent_space/builds/old`.
```bash
export PYTORCH_ROCM_ARCH=gfx1100 MAX_JOBS=32
utils/timeit.sh faster-gaussian-splatting compile -- bash -c "cd $PWD/projects/faster-gaussian-splatting/src/FasterGSCudaBackend && python setup.py build_ext --inplace"
utils/timeit.sh faster-gaussian-splatting compile -- bash -c "cd $PWD/agent_space/builds/old/FasterGSCudaBackend && python setup.py build_ext --inplace"
```
ff9ebec: PASS, rc=0, 318 `warning:` lines, 0 errors; `build.ninja` has `-std=c++20` (cxx and hipcc), no `FGS_HAVE_HIPRAND`. 00e803d: rc=0, 360 warning lines. Same counts as gfx90a and gfx1201 at this head. `llvm-objdump --offloading` (SDK `_rocm_sdk_core/lib/llvm/bin`): 7 bundles, all `hip-amdgcn-amd-amdhsa--gfx1100` (the extracted bundle files were deleted from the fork tree afterwards).

### GPU tests (`gpu_tests/` + scratch `agent_space/scripts/{noise_dump.py,bitcmp.py,stream_check.py,run_all.sh}`, rewritten from the recorded design)
```bash
utils/timeit.sh faster-gaussian-splatting test -- bash agent_space/scripts/run_all.sh <00e803d build> <ff9ebec build> agent_space/out_val
# ulimit -c 0; noise_dump old/new + bitcmp; run_outputs old/new/new2 + compare old/new, new/new2; new_checks, train_check, det, stream_check on ff9ebec
```
rc=0, every sub-step rc=0.
- add_noise vs 00e803d: 27/27 bit-identical; 27/27 calls changed their input; 9/9 groups advance.
- new_checks.py 31/31 (Philox + Box-Muller 8.65e-7 over 228 primitives; std 0.9982..1.0030; max |corr| 4.30e-3; lane halves 0.9983/1.0021; coverage 0.96..1.00; abs-grad delta within run-to-run in 3 of 4 scenes and 4.69e-6 vs 3.85e-6 in the 200k scene, the check's own criterion passed; inference == training forward, 0 diff).
- train_check.py 3/3 (FusedAdam vs torch.optim.Adam 3.87e-6; L1 0.1204 -> 0.0081).
- det.py 3/3, 0 diff (0 px) at 200k/100k/50k, training forward and inference.
- run_outputs 00e803d vs ff9ebec (84 tensors): inference/train_image/filter3d_vis 21/21 bit-identical, filter3d finite values and inf masks 7/7 equal, 29/84 bit-equal both old-vs-new and new-vs-new2. Worst relL2 old-vs-new / new-vs-new2: grad_means 2.74e-7 / 2.55e-7, grad_scales 2.57e-6 / 2.58e-6, grad_rotations 2.44e-6 / 2.57e-6, grad_opacities 2.29e-7 / 2.68e-7, grad_sh0 2.68e-7 / 2.40e-7, grad_shrest 2.60e-7 / 2.39e-7, dinfo 2.20e-7 / 2.07e-7, pruning 3.04e-7 / 2.90e-7. Old-vs-new at run-to-run level (float-atomic order).
- side stream vs default stream (50k, 1280x720): images bit-equal, worst gradient relL2 1.53e-6.

Against Validation 2026-11-01 (linux-gfx1100, 00e803d) and Validation 2026-11-20 (gfx90a, gfx1201 at ff9ebec): every count is the same (27/27, 9/9, 31/31, 3/3, 0 diff, 21/21, 7/7, 29/84 twice, stream images bit-equal); Adam 3.87e-6 equals this card's 00e803d figure; magnitudes at run-to-run level.

### CUDA no-regression gate
Not rerun: already recorded at this head_sha (CUDA compile check 2026-11-20: whole extension under nvcc 12.8 at C++17, SASS byte-identical to upstream).

### Completion checks
- `python3 utils/jargon.py -C projects/faster-gaussian-splatting/src --commits 4f8e186..ff9ebec` and `--diff 4f8e186..ff9ebec` -> `jargon: clean`. `jargon.py --port faster-gaussian-splatting` now reports 2 hits, both in `48fc25a` "Merge branch 'main' into moat-port", the maintainer's own merge commit on the fork branch (author Florian Hahlbohm), which is not in `ff9ebec`'s history and was squashed away upstream as `cd06cb2`. Not our text and not shipped; noted so the hit is not mistaken for a port defect.
- README: ROCm build beside the CUDA one in Setup (`PYTORCH_ROCM_ARCH` pip command) and the ROCm bullets in Requirements.
- `git -C projects/faster-gaussian-splatting/src status --porcelain`: empty.

### Verdict
**completed**, `linux-gfx1100`, `validated_sha=ff9ebec006c585c7ffec18270b51a52bb200052e`.

## Validation 2026-11-30 (linux-gfx942, revalidate at ff9ebec)

Requested by jeff (fleet job) after upstream PR #14 merged on 2026-11-30; this platform last validated at 00e803d, before the review-round commits (CUDA back to C++17, HIP-only C++20 handling, bundled Philox only, HIP `__device__` scalar `lerp`). Platform: AMD Instinct MI300X (gfx942, CDNA3, wave64), torch 2.16.0a0+git6c3af02, HIP 7.16.26385 (TheRock SDK wheels in the image venv, hipRAND 3.4.0), `HIP_VISIBLE_DEVICES=4` (dispatcher pin, kept), every GPU run under `ulimit -c 0`, one GPU process at a time. Fork freshly cloned into `projects/faster-gaussian-splatting/src`, `protect-fork` installed, detached at `ff9ebec006c585c7ffec18270b51a52bb200052e` (= `head_sha`, an ancestor of `origin/moat-port`). Nothing pushed to the fork. Full real-GPU run from a clean tree, no carry-forward.

### Build
Same recipe as Validation 2026-11-20 (linux-gfx90a / linux-gfx1201) and 2026-11-30 (linux-gfx1100); baseline 00e803d from `git archive` into `agent_space/builds/old`.
```bash
export PYTORCH_ROCM_ARCH=gfx942 MAX_JOBS=48
utils/timeit.sh faster-gaussian-splatting compile -- bash -c "cd $PWD/projects/faster-gaussian-splatting/src/FasterGSCudaBackend && python setup.py build_ext --inplace"
utils/timeit.sh faster-gaussian-splatting compile -- bash -c "cd $PWD/agent_space/builds/old/FasterGSCudaBackend && python setup.py build_ext --inplace"
```
ff9ebec: PASS, rc=0, 38 s, 318 `warning:` lines, 0 errors; `build.ninja` has `-std=c++20` (cxx and hipcc), no `FGS_HAVE_HIPRAND`. 00e803d: rc=0, 360 warning lines, 0 errors. Same counts as every other platform at this head. `llvm-objdump --offloading` (SDK `_rocm_sdk_core/lib/llvm/bin`, on a copy under `agent_space/co`): 7 bundles, all `hip-amdgcn-amd-amdhsa--gfx942`.

### GPU tests (`gpu_tests/` + scratch `agent_space/scripts/{noise_dump.py,bitcmp.py,stream_check.py,run_all.sh}`, rewritten from the recorded design)
```bash
utils/timeit.sh faster-gaussian-splatting test -- bash agent_space/scripts/run_all.sh <00e803d build> <ff9ebec build> agent_space/out_val
# ulimit -c 0; noise_dump old/new + bitcmp; run_outputs old/new/new2 + compare old/new, new/new2; new_checks, train_check, det, stream_check on ff9ebec
```
rc=0, 39 s, every sub-step rc=0, 0 FAIL lines.
- add_noise vs 00e803d: 27/27 bit-identical; 27/27 calls changed their input; 9/9 groups advance.
- new_checks.py 31/31 PASS (Philox + Box-Muller 8.65e-7 over 228 primitives; std 0.9982..1.0030; max |corr| 4.30e-3; wave64 lane halves 0.9983/1.0021; coverage 0.96..1.00; inference == training forward, 0 diff, in all 4 scenes; abs-grad delta within run-to-run in 3 of 4 scenes and 6.54e-6 vs 2.64e-6 in the 200k scene, the check's own criterion passed, the same shape gfx1100 recorded at this head).
- train_check.py 3/3 (FusedAdam vs torch.optim.Adam 3.10e-6; L1 0.1204 -> 0.0081).
- det.py 3/3, 0 diff (0 px) at 200k/100k/50k, training forward and inference.
- run_outputs 00e803d vs ff9ebec (84 tensors): inference/train_image/filter3d_vis 21/21 bit-identical, filter3d finite values and inf masks 7/7 equal, 29/84 bit-equal both old-vs-new and new-vs-new2. Worst relL2 old-vs-new / new-vs-new2: grad_means 3.21e-7 / 3.45e-7, grad_scales 3.12e-6 / 5.25e-6, grad_rotations 2.12e-6 / 1.59e-6, grad_opacities 3.03e-7 / 3.14e-7, grad_sh0 3.56e-7 / 3.54e-7, grad_shrest 3.60e-7 / 3.54e-7, dinfo 2.52e-7 / 2.41e-7, pruning 3.95e-6 / 3.79e-6. Old-vs-new at run-to-run level (float-atomic order).
- side stream vs default stream (50k, 1280x720): images bit-equal, worst gradient relL2 3.93e-6.

Against Validation 2026-11-04 (linux-gfx942, 00e803d): every count is the same (27/27, 9/9, 31/31, 3/3, 0 diff, filter3d 7/7), and Philox error 8.65e-7, Adam 3.10e-6 and L1 0.0081 match to the digit. Against the other platforms at ff9ebec (gfx90a, gfx1201, gfx1100): same counts (21/21, 29/84 twice, stream images bit-equal); magnitudes at run-to-run level.

### CUDA no-regression gate
Not rerun: already recorded at this head_sha (CUDA compile check 2026-11-20: whole extension under nvcc 12.8 at C++17, SASS byte-identical to upstream). No CUDA toolkit on this host either.

### Completion checks
- `python3 utils/jargon.py -C projects/faster-gaussian-splatting/src --commits 4f8e186..ff9ebec` and `--diff 4f8e186..ff9ebec` -> `jargon: clean`. `jargon.py --port faster-gaussian-splatting` reports the same 2 hits as the gfx1100 record, both in the maintainer's own merge commit `48fc25a` on `moat-port`, outside `ff9ebec`'s history.
- README: ROCm build beside the CUDA one in Setup (`PYTORCH_ROCM_ARCH` pip command) and the ROCm bullets in Requirements.
- `git -C projects/faster-gaussian-splatting/src status --porcelain`: empty.

### Verdict
**completed**, `linux-gfx942`, `validated_sha=ff9ebec006c585c7ffec18270b51a52bb200052e`.
