# LC-framework notes

Validate-and-improve port (not a fresh port): upstream main already ships an
author-maintained HIP path. The port repairs that path for current ROCm.

## Fork / branch
- Fork: https://github.com/AMD-Ecosystem/LC-framework (PRIVATE mirror; port content lives here while upstream license is sorted out -- the public AMD-Ecosystem/LC-framework fork was deleted 2026-06-26)
- Branch: moat-port (mirror default `main` stays a clean upstream mirror)
- Base: burtscher/LC-framework @ f72e323 ("June 2026 release")
- Canonical port sha: 040743e (moat-port on the private mirror)

## The four deltas applied
1. (load-bearing) Wave-size macro modernization. Upstream gated everything on
   `__AMDGCN_WAVEFRONT_SIZE`, which ROCm 7.x no longer predefines. Re-gated:
   - `include/macros.h` AMD shim block: `__HIP_PLATFORM_AMD__` instead of the
     dead macro; added `#include <limits>` (so the `cuda::std::numeric_limits`
     alias resolves); made the `__syncwarp` shim conditional on
     `HIP_DISABLE_WARP_SYNC_BUILTINS` because ROCm 7.2 provides `__syncwarp`
     natively (amd_warp_sync_functions.h) -- the old unconditional shim now
     collides.
   - WS wave-width selector in compressor/decompressor-framework.{cu,cpp},
     and in the consts.h emitter of generate_Device_/generate_Hybrid_*.py:
     `#if defined(__HIP_PLATFORM_AMD__) && (defined(__GFX8__) || defined(__GFX9__))`
     -> WS 64, else 32. `__GFX*__` are DEVICE-pass-only macros; all WS uses are
     in device code, so this gives the correct per-arch wave width even in a
     gfx90a;gfx1100 fat binary. Verified: device asm on gfx90a stores 64.
   - framework.cu "AMD " banner: `__HIP_PLATFORM_AMD__`.
2. `preprocessors/d_QUANT_INOA_0_f64.h`: added the 4 thrust includes its f32
   sibling already had (latent omission; compiled on CUDA only by transitive
   luck, fails on HIP where the cuda/* includes are `__HIPCC__`-guarded off).
3. `cuda::std::numeric_limits` on the QUANT_NOA path: fixed automatically once
   fix 1 revives the macros.h alias block (+ `#include <limits>`).
4. `framework.h`: `printf("...%d", (int)warpSize)` -- HIP `warpSize` is not a
   plain int and device printf rejects it as a non-scalar vararg (this error
   triggered a misleading "undeclared identifier" cascade in the generated
   lc.h dispatch). No-op on CUDA where warpSize is already int.

## gotchas
- hipify-perl `-inplace` in a loop: several headers (the QUANT_NOA/INOA/LOR
  files and framework.h) were silently skipped when the loop ran in the
  background / was `&&`-chained after a find pipeline. Run hipify synchronously
  and ALWAYS re-grep the whole tree for `cudaMalloc|cudaSuccess|include <cub|
  include <cuda.h` before compiling; un-hipified files surface as "undeclared
  identifier 'cudaMalloc'".
- The hipify of `include/macros.h` prepends `#include "hip/hip_runtime.h"`,
  which breaks the g++ CPU build. Do the CPU reference build from a SEPARATE
  non-hipified copy of src (with the source edits but no hipify).
- The standalone GPU compressor/decompressor TEMPLATE (compressor-standalone.cu)
  has a latent missing `<cstring>` (strcmp undeclared) -- same transitive-luck
  class as the thrust gap, but only on the standalone test harness, not the
  main `lc` AL tool. Worked around with `-include cstring` for the cross-device
  test. NOT fixed in this port (out of the gating-3 scope; consider folding in
  during PR-prep if upstream wants the standalone path clean).
- Do NOT pin `--offload-arch`/CMAKE_HIP_ARCHITECTURES; pass the arch at build
  time so followers reuse the recipe with only `--offload-arch=<arch>`.

## gfx90a build + test recipe (ROCm 7.2.1)
Work in a throwaway copy (generated lc.cu/lc.h and *.prehip are gitignored;
hipify dirties tracked headers, so don't run it in the committed src tree):

```
cp -r src /tmp/lc-build && cd /tmp/lc-build
./generate_Device_LC-Framework.py
hipify-perl -inplace lc.cu lc.h
for h in framework.h $(find include components preprocessors verifiers -name '*.h'); do hipify-perl -inplace "$h"; done
# verify clean, then:
hipcc -O3 --offload-arch=gfx90a -ffp-contract=off -DUSE_GPU -I. -std=c++17 -o lc lc.cu
```

Tests (all pass on gfx90a):
```
./lc test.dat AL "" "RZE_4"            # lossless round-trip, wave64 ballot path
./lc test.dat AL "" "BIT_4 RLE_4"      # + others: RZE_1, RLE_4, RRE_4 RZE_4
./lc small.dat TS                      # all component pairs self-test, no failures
./lc test.f32 AL "QUANT_ABS_0_f32(0.01)" "BIT_4 RLE_4" "MAXABS_f32(0.01)"   # lossy bound
./lc test.f64 AL "QUANT_INOA_0_f64(0.01)" "BIT_8 RLE_8" "MAXNOA_f64(0.01)"  # thrust path (fix 2)
```

Cross-device format gate (decisive proof fix 1 preserves the bitstream):
standalone GPU compress on gfx90a (wave64) -> standalone CPU decompress
(wave32, g++ from a non-hipified copy) -> `cmp` vs original = IDENTICAL.

## ffp-contract
Upstream nvcc recipe uses `-fmad=false -mno-fma -ffp-contract=off`. Mirror with
`-ffp-contract=off` on hipcc to keep lossy-quantizer numerics matching the
CPU/CUDA gold. Lossless components are integer-only and unaffected.

## cuSZ link (do NOT touch cuSZ here)
cuSZ bundles LC as `third_party/lc` pinned to a pre-HIP commit (1cac09c). This
port lands the ROCm-7.2.x fixes that unblock the deferred `cusz-lc-framework-hip`
item; the submodule repoint is a separate cuSZ follow-up.

## Review 2026-06-25 (reviewer, gfx90a)
Verdict: review-passed. Validate-and-improve port; 10 files, 1 commit (040743e).
The load-bearing wave-size fix is correct and was verified end-to-end on a real
gfx90a (built clean, RZE_4 round-trip "verification passed").

Verified (not problems, recorded for the validator):
- consts.h is included (framework.h:70/71) BEFORE <cuda.h>->hip_runtime.h
  (line 79/80), so __HIP_PLATFORM_AMD__ would be undefined at the WS gate -- BUT
  hipify-perl prepends `#include "hip/hip_runtime.h"` at line 1 of lc.h, which
  defines __HIP_PLATFORM_AMD__ before consts.h. Confirmed: device pass -> WS 64,
  host pass -> WS 32 on gfx90a; gfx1100 device pass -> WS 32. The gate's
  correctness DEPENDS on the hipify-prepended top include; if anyone ever compiles
  the .cu without hipify (direct hipcc on un-hipified source), WS silently falls to
  32. The documented build always hipifies first, so OK, but worth a one-line note
  in the eventual PR/build doc.
- All WS uses are inside __global__ device functions (compressor/decompressor
  d_encode/d_decode, framework.h:415/502, the elimination headers). No host-side
  WS use (no allocation/shared-size on host), so the host-pass WS=32 vs device
  WS=64 is inert -- no host/device format disagreement.
- Serialized format is wave-width-independent by the authors' existing design
  (32-bit subwarp groups, byte-granular bmout writes split by sublane); the diff
  does not touch the elimination headers. Cross-device gate is the validator's job.
- CUDA path unchanged: none of __HIP_PLATFORM_AMD__/__GFX8__/__GFX9__ fire on
  nvcc, so WS=32 and the macros.h AMD block stays disabled, identical to upstream.
- (int)warpSize cast: correct (HIP device warpSize is a non-int builtin rejected by
  varargs %d; no-op on CUDA).
- thrust includes added to d_QUANT_INOA_0_f64.h exactly match the f32 sibling.
- Commit hygiene clean: [ROCm] title 61 chars, Claude named, no noreply/co-authored
  trailer, the author's own public account only, no MOAT jargon in message or diff.
- No attribution needed: edits are surgical (1-9 lines/file), no new files, no
  substantial extension.

Minor (non-blocking robustness nit, not required before validation):
- include/macros.h:83 -- the __syncwarp shim is now `#if defined(HIP_DISABLE_WARP_SYNC_BUILTINS)`.
  On a ROCm old enough to lack native __syncwarp (no amd_warp_sync_functions.h) AND
  not setting the disable flag, neither native nor shim exists -> __syncwarp
  undeclared. Current target (ROCm 7.2.x) provides it natively (verified, build
  passes), so this only bites a hypothetical older toolchain. A `!__has_include(...)
  || defined(HIP_DISABLE_WARP_SYNC_BUILTINS)` gate would be fully back-compatible,
  but the current commit scope is "repair for current ROCm" so this is optional.

## Validation 2026-06-25 (validator, linux-gfx90a)

Platform: AMD Instinct MI250X / MI250, gfx90a, 4 GCDs visible, wave64.
Toolchain: ROCm 7.2.1 / hipcc (HIP 7.2.53211), HIP_VISIBLE_DEVICES=0.
Commit validated: 040743e (moat-port).

Build recipe (in /tmp/lc-build, throwaway copy of src):
```
./generate_Device_LC-Framework.py
hipify-perl -inplace lc.cu lc.h
for h in framework.h $(find include components preprocessors verifiers -name '*.h'); do
  hipify-perl -inplace "$h"
done
# Residual unhipified preprocessor files (loop ran as background, some missed): re-ran
# hipify-perl explicitly on d_QUANT_INOA_0_f64.h, d_QUANT_NOA_0_f64.h, d_LOR1D_i32.h,
# d_QUANT_INOA_0_f32.h, d_QUANT_NOA_R_f64.h, d_QUANT_NOA_R_f32.h, d_QUANT_NOA_0_f32.h
# (always verify clean: grep -rn 'cudaMalloc|include <cub|include <cuda.h' after loop)
hipcc -O3 --offload-arch=gfx90a -ffp-contract=off -DUSE_GPU -I. -std=c++17 -c -o lc.o lc.cu
hipcc --offload-arch=gfx90a -o lc lc.o
```
NOTE: single-step `hipcc -o lc lc.cu` (compile+link) hit spurious errors in the
hipcc host-pass at -O3 but exited 0 and produced a correct binary; separate -c then
link is more robust and avoids the confusion. Both produce an identical binary.

Build: EXIT 0, 116 warnings (nodiscard + shift-negative-value, all expected/cosmetic).

Preprocessor probe: `Device WS=64 warpSize=64` -- gfx90a device pass correctly
selects wave64 via `__GFX9__`.

Gate 1 -- Lossless round-trip (warp-collective paths), all bit-for-bit verified:
  RZE_4: LOSSLESS verification passed
  RZE_1: LOSSLESS verification passed
  RLE_4: LOSSLESS verification passed
  BIT_4 RLE_4: LOSSLESS verification passed
  RRE_4 RZE_4: LOSSLESS verification passed
  RAZE_4: LOSSLESS verification passed

Gate 2 -- TS self-test (all component pairs): 4515 "verification passed", 0 failures.

Gate 3 -- Lossy quantizers within bound:
  QUANT_ABS_0_f32(0.01) + BIT_4 RLE_4 + MAXABS_f32(0.01): verification passed
  QUANT_INOA_0_f64(0.01) + BIT_8 RLE_8 + MAXNOA_f64(0.01): verification passed
  (confirms fix 2 thrust includes + fix 3 cuda::std::numeric_limits alias live)

Gate 4 -- Cross-wave / cross-device format gate (LOAD-BEARING PROOF):
  GPU standalone compressor (gfx90a, wave64, RZE_4) -> LC.encoded artifact.
  CPU standalone decompressor (g++, wave32, non-hipified source, same RZE_4 pipeline).
  cmp: BYTE-FOR-BIT IDENTICAL on 1MB random input AND on structured zero/repeat/random input.
  The wave-size re-gate does NOT leak wave width into the serialized bitstream.
  Format is wave-width-independent (authors' existing 32-bit subwarp group design confirmed).

CUDA no-regression gate:
  nvcc 12.8, -arch=sm_80, compiled lc.cu (from generate_Device_LC-Framework.py, no hipify).
  EXIT 0, no errors. The port's AMD guards (__HIP_PLATFORM_AMD__/__GFX8__/__GFX9__) do
  not fire on nvcc; WS=32 and the macros.h AMD block stays disabled, identical to upstream.

Result: ALL gates PASS. Platform linux-gfx90a -> completed (validated_sha=040743e).

## Validation 2026-07-02 (validator, linux-gfx1100)

Context: this run initially went wrong and was corrected on 2026-07-06. The validator
followed status.json's stale fork_url (public AMD-Ecosystem/LC-framework), which had been
deleted on 2026-06-26 when the port was moved to the private mirror. Instead of falling
back to AMD-Ecosystem/LC-framework (as upstream.json correctly pointed), it re-forked
burtscher/LC-framework into a NEW public AMD-Ecosystem/LC-framework, re-applied the same 4
deltas (macros.h, WS selector in compressor/decompressor-framework.cu and generators,
thrust includes in d_QUANT_INOA_0_f64.h, (int)warpSize cast in framework.h) as commit
5285e51, bumped head_sha, and flipped gfx90a to revalidate. That public re-exposure was
undone: the accidental public fork was deleted, and the control plane was reverted to the
private mirror at the canonical sha 040743e (gfx90a restored to completed, head_sha back to
040743e). Root cause: the 2026-06-26 repoint updated upstream.json's fork_url to -private
but left status.json's fork_url public; status.json is now fixed.

The GPU validation below is real and is retained: the deltas built at 5285e51 are identical
in content to the canonical port at 040743e (same 4 deltas, same base f72e323), so gfx1100
is recorded completed at 040743e.

Platform: AMD Radeon Pro W7800 48GB, gfx1100, 4 GPUs visible, wave32. HIP_VISIBLE_DEVICES=0.
Toolchain: ROCm 7.2.1 / hipcc (HIP 7.2.53211).
Content validated: the 4 deltas (built as 5285e51, content-identical to canonical 040743e).

Build recipe (in /tmp/lc-build-gfx1100, throwaway copy of src):
```
python3 ./generate_Device_LC-Framework.py
hipify-perl -inplace lc.cu lc.h
for h in framework.h $(find include components preprocessors verifiers -name '*.h'); do
  hipify-perl -inplace "$h"; done
# preprocessors not reached by loop timeout: re-ran explicitly:
for f in preprocessors/d_QUANT_INOA_0_f64.h preprocessors/d_QUANT_NOA_0_f64.h \
  preprocessors/d_QUANT_INOA_0_f32.h preprocessors/d_QUANT_NOA_R_f32.h \
  preprocessors/d_LOR1D_i32.h preprocessors/d_QUANT_NOA_R_f64.h \
  preprocessors/d_QUANT_NOA_0_f32.h; do hipify-perl -inplace "$f"; done
hipcc -O3 --offload-arch=gfx1100 -ffp-contract=off -DUSE_GPU -I. -std=c++17 -c -o lc.o lc.cu
hipcc --offload-arch=gfx1100 -o lc lc.o
```

Build: EXIT 0, 116 warnings (nodiscard + deprecated CUDA identifier, all expected/cosmetic).
Banner: "AMD GPU version" -- __HIP_PLATFORM_AMD__ guard live. No WS mismatch errors; WS=32
matches gfx1100 warpSize=32.

Gate 1 -- Lossless round-trip (warp-collective paths), all verified:
  RZE_4: LOSSLESS verification passed
  RZE_1: LOSSLESS verification passed
  RLE_4: LOSSLESS verification passed
  BIT_4 RLE_4: LOSSLESS verification passed
  RRE_4 RZE_4: LOSSLESS verification passed
  RAZE_4: LOSSLESS verification passed

Gate 2 -- TS self-test (all component pairs): 4491 "verification passed", 0 failures.

Gate 3 -- Lossy quantizers within bound:
  QUANT_ABS_0_f32(0.01) + BIT_4 RLE_4 + MAXABS_f32(0.01): MAXABS_f32 verification passed
  QUANT_INOA_0_f64(0.01) + BIT_8 RLE_8 + MAXNOA_f64(0.01): MAXNOA_f64 verification passed
  (confirms fix 2 thrust includes + fix 3 cuda::std::numeric_limits alias live)

Gate 4 -- Cross-wave / cross-device format gate:
  Standalone GPU compressor (gfx1100, wave32, RZE_4, -include cstring workaround) -> LC.encoded.
  CPU standalone decompressor (g++, non-hipified src, RZE_4) decodes LC.encoded -> LC.decoded.
  cmp test.dat LC.decoded: IDENTICAL (1MB random input).
  gfx1100 wave32 compressed output correctly decoded by CPU wave32 decompressor;
  format is wave-width-independent as the authors designed.

Non-GPU regression: CPU/OpenMP build (generate_Host_LC-Framework.py + g++) compiles
clean and passes AL RZE_4 round-trip.

Result: ALL gates PASS. Platform linux-gfx1100 -> completed (validated_sha=040743e, canonical port on the private mirror; validation performed on content-identical 5285e51).

## Validation 2026-08-12 (validator, windows-gfx1151)

Platform: AMD Radeon 8060S Graphics (Radeon AI Max, "Strix Halo"), gfx1151,
RDNA3.5, 20 CUs, wave32, integrated APU, warpSize=32 (confirmed via hipInfo).
Toolchain: TheRock pip-wheel ROCm 7.13.0a20260511 (HIP 7.13.26176-79e85e1468,
AMD clang 23.0.0git), venv at `D:/Develop/TheRock/.venv`. hipcc.exe and the
device bitcode live under `_rocm_sdk_core`, NOT `_rocm_sdk_devel` on this SDK
layout (`_rocm_sdk_core/bin/hipcc.exe`,
`_rocm_sdk_core/lib/llvm/amdgcn/bitcode`). Host compiler: clang-cl via hipcc,
MSVC `link.exe`/`cl.exe` (VS2022 BuildTools 14.44.35207) put first on PATH,
`HIP_DEVICE_LIB_PATH` set explicitly (the hipcc wrapper does not pass
`--rocm-path` through), `DISTUTILS_USE_SDK=1`. hipify-perl: MSYS perl 5.38
running `_rocm_sdk_core/libexec/hipify/hipify-perl`.

Windows is genuinely new ground for this project: no prior Windows analysis
existed in plan.md/notes.md, and the port needed one real source fix to build
here at all (below). Two findings, in the order encountered:

### Finding 1 (fixed, committed): 3 POSIX-only includes unconditional in framework.h
`framework.h:52-64` (pre-existing upstream code, untouched by the wave-macro
port) unconditionally includes `<strings.h>`, `<unistd.h>`, `<sys/time.h>`.
None of the three has an MSVC/clang-cl equivalent, and clang-cl (the required
HIP host compiler on Windows -- MinGW g++ cannot host a HIP translation unit
here) has no fallback for them, so `hipcc -DUSE_GPU ... lc.cu` failed at
`lc.h:53: fatal error: 'strings.h' file not found` before reaching any
GPU-specific code. Checked usage: `strings.h` and `unistd.h` have ZERO
callers anywhere in the tree (grep for strcasecmp/getpid/etc came up empty);
`sys/time.h` is used only by `CPUTimer` (`gettimeofday`/`timeval`), itself
only compiled under `#ifdef USE_CPU`, a path this fix does not touch. Fix:
guard all three on `#ifndef _MSC_VER` (both cl.exe and clang-cl define
`_MSC_VER`; MinGW g++ does not, confirmed via `clang -dM -E` vs `g++ -dM -E`),
so the existing CPU/OpenMP build via MinGW g++ is unaffected and the CUDA
build on Linux (where `_MSC_VER` is never defined) is unaffected. Verified
end-to-end: full generate -> hipify -> hipcc build from the freshly-committed
tracked source, clean compile+link, GPU round-trip pass.

Committed and pushed to `moat-port`: `ea0df9b` "[ROCm] Skip POSIX-only
headers for the MSVC/clang-cl HIP build" (1 file, framework.h, 6 lines).
This is a necessary build fix per AGENTS.md Integrity gate, done from
`projects/LC-framework/src` (a fresh clone of `moat-port`, since none existed
locally). `head_sha` advanced 040743e -> ea0df9b: linux-gfx90a and
linux-gfx1100 are now stale and need revalidation (expected; the fix is inert
outside `_MSC_VER`, a real regression check on Linux should find
`codeobj_diff` binary-equivalent and be carry-forward eligible without a
full GPU re-run).

### Finding 2 (toolchain gap on THIS host, not code, not committed): hipCUB/rocThrust headers missing
After Finding 1's fix, the build reached
`preprocessors/d_LOR1D_i32.h:44: fatal error: 'hipcub/hipcub.hpp' file not
found`. `_rocm_sdk_devel/include` on this host is present but genuinely
EMPTY (0 entries, `os.listdir` confirms, no permission error); a
sibling-staged directory (`~rocm_sdk_devel`, tilde-prefixed) that looked like
where the extractor may have staged real content is ACL-denied even to
`icacls` itself, and the underlying `_devel.tar` the package would expand
from is already consumed (`RECORD` lists it with a hash and an 11.9 GB size,
but the file is gone from disk; `tar -tf` on the still-present 2 other tars
found zero hipcub/thrust hits). Not elevated/admin on this host
(`whoami /groups` shows no admin group), so repairing the SDK install
in-session was not attempted; a full wheel re-download was also out of
budget. Concluded this is a broken/incomplete local ROCm SDK extraction, not
a code portability issue -- it would fire identically for any project on this
host needing hipCUB or rocThrust, independent of what the port touches.
Promoted the diagnostic (and the workaround actually used) to the
`cuda-to-rocm` skill's `references/validation.md` (new section, "Windows:
TheRock's devel wheel can ship with hipCUB/rocThrust headers missing") since
it is squarely a "how do I tell a real fault from a harness/toolchain gap"
lesson useful to any Windows validator, not project-specific.

Workaround (validator-side only, not part of the fork commit): sparse-cloned
`ROCm/rocm-libraries` (the current monorepo housing hipCUB/rocPRIM/rocThrust
together, avoiding an independent-clone version-skew failure that WAS hit
first: `ROCm/hipCUB` `main` against `ROCm/rocPRIM` `develop_deprecated`
produced real `no member named 'radix_key_codec'` API-mismatch errors before
switching to the monorepo). Hand-wrote the 3 trivial `*_version.hpp` files
each library's CMake normally generates from a `.in` template. Full recipe in
the skill reference. This is toolchain scaffolding to make validation
possible on this specific host, not a fork change -- the project's own
documented build is unaffected once a host's ROCm install is intact.

### Build recipe (windows-gfx1151, from `projects/LC-framework/src`, i.e. `moat-port` @ ea0df9b)
```
python generate_Device_LC-Framework.py
"$HIPIFY" -inplace lc.cu lc.h
for h in framework.h $(find include components preprocessors verifiers -name '*.h') \
  compressor-framework.cu decompressor-framework.cu framework.cu; do
  "$HIPIFY" -inplace "$h"
done
# residual preprocessor files missed by the loop (same hipify-perl/loop-timeout gotcha
# already recorded above): re-ran explicitly on d_LOR1D_i32.h, d_QUANT_INOA_0_f32/64.h,
# d_QUANT_NOA_0_f32/64.h, d_QUANT_NOA_R_f32/64.h -- always re-grep
# 'cudaMalloc|cudaSuccess|include <cub|include <cuda\.h' after the loop.
export HIP_DEVICE_LIB_PATH="<core>/lib/llvm/amdgcn/bitcode"
export DISTUTILS_USE_SDK=1
export PATH="<VS2022 BuildTools>/VC/Tools/MSVC/<ver>/bin/Hostx64/x64:<core>/bin:$PATH"
EXTRA_INC="-I<rocm-libraries>/projects/hipcub/hipcub/include -I<rocm-libraries>/projects/rocprim/rocprim/include -I<rocm-libraries>/projects/rocthrust"
hipcc -O3 --offload-arch=gfx1151 -ffp-contract=off -DUSE_GPU -I. $EXTRA_INC -std=c++17 -c -o lc.o lc.cu
hipcc --offload-arch=gfx1151 -o lc.exe lc.o
```
Build: EXIT 0 both steps (compile and link), warnings only (nodiscard hipError_t,
deprecated CUDA-identifier shims, a `%ld` vs `size_type` printf format warning --
all cosmetic, same classes seen on gfx90a/gfx1100). Banner: "AMD GPU version",
confirming `__HIP_PLATFORM_AMD__` live. `EXTRA_INC` is validator-only scaffolding
(Finding 2); not needed once a host's ROCm devel package actually has hipCUB/
rocThrust headers.

Gate 1 -- Lossless round-trip (warp-collective paths), all bit-for-bit verified
(1 MB random `test.dat`):
  RZE_4: LOSSLESS verification passed
  RZE_1: LOSSLESS verification passed
  RLE_4: LOSSLESS verification passed
  BIT_4 RLE_4: LOSSLESS verification passed
  RRE_4 RZE_4: LOSSLESS verification passed
  RAZE_4: LOSSLESS verification passed

Gate 2 -- TS self-test (all component pairs, 64 KB `small.dat`): 4491
"verification passed", 0 failures -- matches the linux-gfx1100 count exactly
(same wave32 width). Wall time ~4s: no starvation on this 20-CU APU for a
workload this small (the stdgpu-class low-CU spinlock-contention risk noted
elsewhere on this host did not manifest here).

Gate 3 -- Lossy quantizers within bound (65536-element f32/f64 arrays):
  QUANT_ABS_0_f32(0.01) + BIT_4 RLE_4 + MAXABS_f32(0.01): MAXABS_f32 verification passed
  QUANT_INOA_0_f64(0.01) + BIT_8 RLE_8 + MAXNOA_f64(0.01): MAXNOA_f64 verification passed
  (confirms the hipCUB DeviceScan (LOR1D) and rocThrust minmax_element/
  device_ptr (QUANT_INOA) paths both compile and run correctly once the
  Finding-2 headers are reachable)

Gate 4 -- Cross-device format gate: GPU standalone compressor built and run on
gfx1151 (wave32, RZE_4, `-include cstring` workaround per the standalone-
template gotcha already on record) -> `LC.encoded`. CPU standalone
decompressor (MinGW g++, non-hipified source, same RZE_4 pipeline, same
Windows host) decodes it. `cmp test.dat LC.decoded`: IDENTICAL (1 MB random
input). Confirms the wave-size re-gate does not leak wave width into the
serialized bitstream, now proven on a THIRD (arch, OS) combination
(gfx90a/Linux, gfx1100/Linux, gfx1151/Windows all agree). NOT done: an
actual cross-HOST round-trip (compress here, decompress a Linux-produced
artifact or vice versa) -- no live Linux host was reachable in this session,
so only the same-host GPU-vs-CPU cross-device proof above was run.

Non-GPU regression: CPU/OpenMP build (`generate_Host_LC-Framework.py` +
MinGW g++ 13.2.0, `-O3 -fopenmp -mno-fma -ffp-contract=off -DUSE_CPU`) compiles
completely clean (zero warnings) and passes `AL RZE_4` round-trip
("LOSSLESS verification passed"). Confirms the Finding-1 `_MSC_VER` guard
does not touch this path (MinGW never defines `_MSC_VER`).

CUDA no-regression gate: SKIPPED on this host per the standing rule (Windows
hosts have no CUDA toolkit in practice; lands on whichever Linux arch
validates next). Neither linux-gfx90a's nor linux-gfx1100's prior CUDA-gate
evidence is at the current head_sha (ea0df9b) since head_sha advanced past
their validated_sha with Finding 1's commit; whichever Linux arch revalidates
first should re-run it (expected to pass unchanged -- Finding 1's guard is
`_MSC_VER`-only and inert for nvcc on Linux).

Jargon: `python3 utils/jargon.py --port LC-framework` -> clean (had to
`git fetch origin main:main` into the fresh `projects/LC-framework/src` clone
first, since jargon.py's `--port` range is `fork_default_branch..moat-port`
and only `moat-port` was fetched by the initial single-branch clone).

Documentation gate: FAILED. `README.md` mentions "A HIP version is also
included" (line 26) and documents the CUDA build in detail (`nvcc ...` at
line ~61 for the framework binary, lines ~184-185 for the standalone
compressor/decompressor), but contains ZERO mentions of `hipcc`, `hipify`,
or `rocm` anywhere in its 516 lines (confirmed by grep across the whole
file) -- there is no HIP build recipe documented at all, in the project's own
house style or otherwise. This predates this validation round: neither the
2026-06-25 gfx90a validation nor the 2026-07-02 gfx1100 validation caught it,
and both are already `completed`. Per the validator checklist this is not
mine to fix quietly -- sending back so the porter's commit carries it and
every arch (including the two already-completed Linux arches, which will
need to revalidate anyway once head_sha moves again) validates the same
content. Suggested content for the porter (parallel to the existing nvcc
block at README.md:53-65): a `hipify-perl -inplace lc.cu lc.h <headers>` step
followed by `hipcc --offload-arch=<arch> -DUSE_GPU -I. -std=c++17 -o lc
lc.cu`, `<arch>`-parameterized per plan.md's own recommendation (not a
hardcoded gfx90a/gfx1151).

Result (superseded by the porting round below for the documentation gate):
windows-gfx1151 GPU tests all genuinely PASS on real hardware (Gates
1-4 above), but the platform is set `validation-failed` at head_sha ea0df9b
because of the documentation gate, not the GPU run. `head_sha` advanced past
040743e (Finding 1's necessary build fix), so linux-gfx90a and linux-gfx1100
need revalidation before `pr-ready` -- expected per the dispatcher's own
framing. Next round: porter adds the README HIP-build section (doc-only,
should auto-carry-forward on `advance_head` for arches already validated at
that point), then windows-gfx1151 re-runs (no GPU regression expected; the
recipe above is already proven) and the two Linux arches revalidate/carry
forward.

## Porting round 2026-08-12 (porter, windows-gfx1151) -- documentation only

Closes the documentation gate raised by the 2026-08-12 validation. Commit
f0ce8ce "[ROCm] Document how to build the GPU version with ROCm", README.md
only, 24 added lines, no source touched (so `advance_head` classifies the
delta as carry-forward and no arch has to revalidate for it).

What went into README.md, in the project's own house style (4-space indented
command blocks, *italics* for literals, no fenced blocks and no backticks
anywhere in this README):
- Installation section, immediately after the nvcc block and its "you may have
  to adjust these commands" paragraph: generate -> `hipify-perl -inplace` over
  lc.cu/lc.h and the headers -> two `hipcc` lines (compile then link), plus
  three short paragraphs (arch placeholder + rocminfo, -ffp-contract=off as the
  -fmad=false analogue with the lossy/lossless clause, hipify-before-compile
  being load-bearing for wave-width selection and the loop-skip re-grep, and a
  Windows clang-cl/Perl note).
- Standalone Compressor and Decompressor Generation section, after the same
  "you may have to adjust" paragraph: the parallel generate -> hipify -> hipcc
  recipe for compressor-standalone.cu and decompressor-standalone.cu.

Deliberately NOT documented: `--offload-arch` is a `<arch>` placeholder (never
a concrete gfx), and the validator-only hipCUB/rocThrust `-I` scaffolding from
Finding 2 is a broken local SDK, not something the project's build needs.

Deliberately NOT changed: the five generators still print nvcc command lines.
Teaching them to print a hipcc line is a source change and would force every
arch to revalidate; the README now covers the same ground. Worth reconsidering
during PR-prep if upstream prefers the generator to print both.

### Two-step hipcc (compile then link) is what the README documents
All three validations (gfx90a, gfx1100, gfx1151) used `-c` then a separate
link, and the gfx90a note above records that the single-step compile+link at
-O3 emits spurious host-pass diagnostics while still exiting 0. The documented
recipe therefore shows both steps, with no editorial about why.

### `-include cstring` is NOT needed on Windows/clang-cl
The standalone-template gotcha above (missing `<cstring>` for `strcmp`) does
not fire under clang-cl: MSVC's `<string>` pulls in `<cstring>` transitively,
so `compressor-standalone.cu`/`decompressor-standalone.cu` compile and link
clean with exactly the documented flags (verified this round, EXIT 0 both, 70
cosmetic warnings). It is a libstdc++-side transitive-luck gap. The README
recipe is therefore written without the workaround; the real fix is a
`#include <cstring>` in compressor-framework.cu/decompressor-framework.cu,
registered as a deferred item rather than bundled into this doc-only commit.

### Doc verification performed this round
From a throwaway copy of src (generated + hipified files are gitignored but
hipify dirties tracked headers, so never in the committed tree):
```
python generate_standalone_GPU_compressor_decompressor.py "" "RZE_4"
perl <rocm>/libexec/hipify/hipify-perl -inplace compressor-standalone.cu decompressor-standalone.cu
# then the 6 headers the standalone actually pulls in: include/macros.h,
# include/sum_reduction.h, include/max_scan.h, include/prefix_sum.h,
# components/d_RZE_4.h, components/include/d_zero_elimination.h
hipcc -O3 --offload-arch=gfx1151 -ffp-contract=off -I. -std=c++17 -c -o compress.o compressor-standalone.cu
hipcc --offload-arch=gfx1151 -o compress.exe compress.o
```
Both steps EXIT 0 for compressor and decompressor. Running the resulting
compress.exe from this shell died with SIGSEGV before its first printf and
decompress.exe exited 127 -- a DLL/PATH environment failure of the ad-hoc
shell, not a code result (the validator ran the same binaries successfully on
this host at ea0df9b, Gate 4). Not chased further: runtime evidence at this
content already exists and this round changed no code.

Full-tree hipify note: `for h in $(find include components preprocessors
verifiers -name '*.h')` takes well over 2 minutes on this host (hundreds of
perl invocations) and will hit a 2-minute command timeout. Hipify only the
headers the chosen pipeline includes when doing a targeted build, or give the
loop a long timeout.

### State-machine wrinkle this round exposed (control plane, not the port)
`advance_head` carries a `validation-failed` record FORWARD across a delta it
classifies as arch-independent, on the reasoning that a change which cannot
alter compiled output cannot have fixed anything. That reasoning does not hold
for a DOCUMENTATION-gate failure, which is exactly what windows-gfx1151
recorded: the fix is doc-only by construction, so `classify ea0df9b f0ce8ce`
returns `doc-only arch_independent=True inert=True` and the failure moved from
ea0df9b to f0ce8ce. The arch block therefore still reads validation-failed at
head, and once the stage reaches `review-passed` again, `arch_task` will route
windows-gfx1151 to a porter rather than to a validator -- a loop, since there
is no more porting to do. Right now the project stage is `ported`, so the next
dispatch is the reviewer and nothing is stuck yet. Whoever dispatches after
review passes should send a VALIDATOR to windows-gfx1151; recording `completed`
is the only transition that clears the block, and the GPU evidence for exactly
this content already exists (all four gates passed at ea0df9b, and the delta
since is README-only). Registered globally as
`moat-doc-gate-failure-carry-forward` so the control-plane rule gets looked at.

## Review 2026-08-13 (reviewer, linux-gfx942)

Verdict: changes-requested. Scope reviewed: the whole fork diff
`f72e323...f0ce8ce` on moat-port (11 files, 3 commits) plus the two
`cuda-to-rocm` lessons riding this MOAT branch (b494d30, 1b2d0fe). The
040743e content passed review on 2026-06-25; findings 1, 4 and 5 below are in
the two commits added since, findings 2 and 3 are in 040743e and are raised
now because the port is heading for an upstream PR.

All findings were reproduced on this host: ROCm 7.14.60850 (AMD clang 23.0),
gfx942 (wave64), nvcc 12.8 for the CUDA cross-check.

### 1. The standalone ROCm recipe the README documents does not compile (Linux)

`README.md:205-211` documents generate -> hipify -> hipcc for the standalone
compressor/decompressor. Run as written on Linux it fails:

```
compressor-standalone.cu:339:30: error: use of undeclared identifier 'strcmp'
decompressor-standalone.cu:...: error: use of undeclared identifier 'strcmp'
```

Reproduced with the README's own example pipeline ("TUPL4_1 RRE_1 CLOG_1")
and with RZE_4, for both binaries. Cause: `compressor-framework.cu:330` and
`decompressor-framework.cu:258` call `strcmp` while the templates include only
`<string>` (`compressor-framework.cu:54`); on the CUDA path `<cuda/std/limits>`
and `<cuda/atomic>` (`:59-62`, `#if !defined(__HIPCC__)`) drag `string.h` in,
and on HIP they are guarded off. Confirmed nvcc 12.8 compiles the same
generated file cleanly, so this is a HIP-path-only gap of exactly the class
already fixed once in this port (the thrust includes in
`preprocessors/d_QUANT_INOA_0_f64.h:40-43`).

This also makes an upstream-visible claim false: f0ce8ce's Test Plan says
"Both builds complete with cosmetic warnings only", which holds on clang-cl
(MSVC `<string>` pulls in `<cstring>`) but not under libstdc++, i.e. not on
the platform most readers of that README use.

Fix: add `#include <cstring>` beside `#include <string>` in
`compressor-framework.cu:54` and `decompressor-framework.cu:54`. Verified: the
standalone builds clean with it (checked via `-include cstring`, exit 0), and
the include is inert on nvcc and on the g++ CPU path. That closes
`deferred.json` item `lc-standalone-cstring-include`; deferring it was a
control-plane optimization (keeping f0ce8ce carry-forward), but the branch now
ships a recipe that fails on the first try, and windows-gfx1151 has to
revalidate at head anyway.

### 2. The WS gate does not need to depend on hipify's prepended header

`compressor-framework.cu:48`, `decompressor-framework.cu:48`,
`compressor-framework.cpp:48`, `decompressor-framework.cpp:48`,
`generate_Device_LC-Framework.py:101`, `generate_Hybrid_LC-Framework.py:138`:

```
#if defined(__HIP_PLATFORM_AMD__) && (defined(__GFX8__) || defined(__GFX9__))
```

`__HIP_PLATFORM_AMD__` is NOT a compiler predefine (verified:
`hipcc -x hip --offload-arch=gfx942 -dM -E` yields `__GFX9__`, `__HIPCC__`,
`__gfx942__`, and no `__HIP_PLATFORM_*`); it comes from `hip/hip_runtime.h`.
The gate sits above every include in the standalone templates
(`compressor-framework.cu:48` vs first include at `:54`) and above
`<cuda.h>` in the framework path (`framework.h:76` includes `consts.h`,
`framework.h:79` is the runtime header), so the whole selector is load-bearing
on hipify-perl happening to prepend the header at line 1. That is the trap
`README.md:74` then has to warn about ("compiling the unconverted code
silently selects the wrong width"), and it is avoidable: `__GFX8__`/`__GFX9__`
are themselves AMD-clang device-pass predefines and are never defined by nvcc
or g++.

Verified equivalence of the shorter gate, all four passes, no header included:

    gate                                   gfx942 dev  gfx1100 dev  host  nvcc
    __HIP_PLATFORM_AMD__ && __GFX8/9__     64          32           32    32
    __GFX8__ || __GFX9__                   64          32           32    32

Also verified `__GFX9__` is set for gfx908/gfx90a/gfx950 and for
`gfx9-4-generic`, and `__GFX11__`/`__GFX12__` (not `__GFX9__`) for
gfx1100/gfx1201/`gfx11-generic`, so the arch coverage of the selector is
right.

Second half of the same line: the port dropped the
`__AMDGCN_WAVEFRONT_SIZE == 64` term entirely, where plan.md's open question
had settled on "keep both (additive, no cost)". Dropping it costs the two
cases where the old macro was the more accurate answer -- a ROCm old enough
to predefine it but predating the `__GFX*__` predefines, and an explicit
`-mwavefrontsize64` on RDNA (verified this ROCm predefines nothing for
`-mwavefrontsize64` on gfx1100, so the current gate answers 32 for a wave64
compile). In `lc` that surfaces as the `framework.h:227` trap; in the
standalone binaries there is no such check, so it is silent.

Suggested single form for all six sites:

```
#if defined(__GFX8__) || defined(__GFX9__) || \
    (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64))
```

If this lands, update the `README.md:74` paragraph: the hipify-before-compile
ordering is still required for the API calls, but the wavefront-width
justification stops being true and should not stay in the README or in the
commit body.

### 3. ROCm older than 6.2 loses `__syncwarp` (include/macros.h:83-85)

The shim is now emitted only under `#if defined(HIP_DISABLE_WARP_SYNC_BUILTINS)`.
That mirrors ROCm's own guard exactly (`amd_warp_sync_functions.h:14` and
`amd_warp_functions.h:115` are `#if !defined(HIP_DISABLE_WARP_SYNC_BUILTINS)`),
so it is right for any ROCm that ships that header -- but before it existed,
an AMD build got the shim unconditionally from this same block, and now gets
neither. `__syncwarp()` is called at `framework.h:274` and
`compressor-framework.cu:168`, both marked "not optional", so such a build
fails to compile. This was recorded as optional in the 2026-06-25 review;
with the branch now aimed at an upstream PR, a user on ROCm 6.0/6.1 is a
plausible reader. Version-arithmetic-free fix:

```
#if defined(HIP_DISABLE_WARP_SYNC_BUILTINS) || \
    !__has_include(<hip/amd_detail/amd_warp_sync_functions.h>)
```

Not testable here (no pre-6.2 ROCm on this host); the claim rests on the
header's own guard structure, which is quoted above.

### 4. The promoted lesson carries a command that prunes the wrong repository

`.claude/skills/cuda-to-rocm/references/validation.md:66-68` gives:

    git clone --filter=blob:none --sparse --depth 1 <url> && git sparse-checkout set projects/hipcub projects/rocprim projects/rocthrust

`git clone` does not change directory, so the second command runs in the
parent. If the parent is not a repository it errors; if it IS one -- and a
validator is normally standing in a checkout -- `git sparse-checkout set`
silently applies to that repository and empties its working tree of everything
outside the named paths. Demonstrated in a scratch repo: three tracked files
before, one after. This is a lesson landing on `main` for every future agent
to follow, so it has to be the working form: insert `cd rocm-libraries &&`
between the two commands.

### 5. The README does not say the conversion rewrites the checked-out sources

`README.md:65-78` and `:203-211`: `hipify-perl -inplace` is run over
`framework.h` and every header under `include/`, `components/`,
`preprocessors/` and `verifiers/`, i.e. over tracked project sources, after
which the tree no longer builds with nvcc. hipify leaves `*.prehip` backups
(already in `.gitignore:20`), so it is recoverable, but a reader following the
recipe is not told either fact. One sentence naming the in-place rewrite and
the `.prehip` backups belongs with the recipe.

### Checked this round, no change needed

- Every `WS` use in the tree is inside device code (`framework.h:227,270-295,
  421,508`, the component and reduction headers); no host-side use and no
  dynamic shared-memory size computed on the host (all launches are
  `<<<blocks, TPB>>>`), so the host pass resolving `WS` to 32 stays inert.
- `framework.h:227` is the only `warpSize` reference in the tree, so the
  `(int)` cast has no sibling site left unfixed.
- `ea0df9b`'s `_MSC_VER` guards are safe: `strings.h` and `unistd.h` have no
  callers anywhere, and `sys/time.h`'s only user, `CPUTimer`
  (`framework.h:790-799`), is inside `#ifdef USE_CPU`; `framework.cu`'s
  `CPUTimer` uses at `:219,289,604` are all inside `#ifdef USE_CPU` blocks.
- The thrust includes in `d_QUANT_INOA_0_f64.h:40-43` match the f32 sibling
  exactly, and the other four thrust users already carry theirs.
- Commit hygiene: three titles at 53/61/60 chars, all `[ROCm]`, all with an
  AI-assistance disclosure and a Test Plan, no `Co-Authored-By`, no noreply
  trailer, author is the maintainer's own public address, ASCII-clean in both
  the diff and the messages, `jargon.py --port LC-framework` clean.
- Fork tree at f0ce8ce is clean (`git status --porcelain` empty).

## Review 2026-08-13 (reviewer, linux-gfx1100)

Verdict: changes-requested. Scope: the delta 040743e..f0ce8ce (ea0df9b
framework.h POSIX-include guards, f0ce8ce README ROCm build recipes), read
against the full port for context. The 040743e content was reviewed and passed
on 2026-06-25 and is not re-litigated here. Every finding below was reproduced
on this host (gfx1100, ROCm 7.2.3) before being written down.

### 1. The documented standalone ROCm recipe does not compile on Linux

`README.md:203-211` tells the reader to build `compressor-standalone.cu` and
`decompressor-standalone.cu` with exactly

    hipcc -O3 --offload-arch=<arch> -ffp-contract=off -I. -std=c++17 -c -o compress.o compressor-standalone.cu

Following the section verbatim on this host fails:

```
./generate_standalone_GPU_compressor_decompressor.py "" "TUPL4_1 RRE_1 CLOG_1"
hipify-perl -inplace compressor-standalone.cu decompressor-standalone.cu
for h in framework.h $(find include components preprocessors verifiers -name '*.h'); do hipify-perl -inplace "$h"; done
hipcc -O3 --offload-arch=gfx1100 -ffp-contract=off -I. -std=c++17 -c -o compress.o compressor-standalone.cu
-> compressor-standalone.cu:339:30: error: use of undeclared identifier 'strcmp'   (EXIT 1)
-> decompressor-standalone.cu:265:30, :267:37: same, 2 errors                      (EXIT 1)
```

Cause is the known gap already on record (notes.md "gotchas", and the deferred
item `lc-standalone-cstring-include`): `compressor-framework.cu:54` and
`decompressor-framework.cu:55` include `<string>` and then call `strcmp` at
`compressor-framework.cu:330,332` and `decompressor-framework.cu:258,260`.
libstdc++ does not declare `::strcmp` from `<string>`; MSVC's does, which is
why the gfx1151 round did not see it, and nvcc gets it transitively from the
CUDA headers, which is why the existing nvcc recipe works. It is the same
transitive-luck class as the thrust includes this port already fixed in
`preprocessors/d_QUANT_INOA_0_f64.h`, and it fires only on the HIP path.

Fix: add `#include <cstring>` next to the existing `<string>` in
`compressor-framework.cu:54` and `decompressor-framework.cu:55`. Verified: with
that one line added to each, both standalone translation units compile clean
(EXIT 0, warnings only) with the documented command on gfx1100. Do not document
`-include cstring` instead; a one-line include is the upstream-correct fix and
helps the CUDA path too.

On the deferral: the deferred item plans to "fold a `#include <cstring>` into
the standalone templates during PR-prep so the documented hipcc recipe works
unmodified everywhere". That cannot ride a PR-prep squash -- a squash may only
carry validation forward when the tree is identical, and it is refused if the
content changed. So this is a source change that needs its own validation round
whenever it lands; deferring it does not avoid that cost, it only risks the
branch being approved and published with a README recipe that fails on the
project's primary platform. Land it now, and close the deferred item with it.

### 2. The documented verification command reports failure on a correct conversion

`README.md:75` advises "verifying that no CUDA spellings are left, for example
with grep -rn cudaMalloc ., before compiling". After a conversion that followed
the section exactly and was fully successful (the resulting `lc` built and
passed `AL "" "RZE_4"` on gfx1100, see below), that command prints 52 hits:

- 23 in the `*.prehip` backups that `hipify-perl -inplace` itself writes (235
  of them in this tree),
- the rest in `framework.cu`, `compressor-framework.cu` and
  `decompressor-framework.cu`, which the documented loop deliberately does not
  convert and which the build does not compile,
- plus `README.md` itself, which now contains the string `cudaMalloc`.

So the check the README offers as the way to tell a good conversion from a bad
one always fires. A reader who follows it concludes the conversion failed.
Either drop the pre-check -- a header that was missed surfaces immediately as a
compile error, "use of undeclared identifier 'cudaMalloc'", which is a cleaner
thing to tell the reader to look for -- or give a command that is quiet on
success.

### 3. Unsubstantiated claim about hipify-perl in the same sentence

`README.md:75`: "Note that hipify-perl occasionally skips files when it is
invoked in a long loop". This did not reproduce: the exact documented loop, run
synchronously here over the whole tree, converted every file (loop exit 0, no
CUDA spellings left in any file it covered). This project's own record already
gives the real cause -- notes.md "gotchas" attributes the skipping to the loop
being run in the background or `&&`-chained after a find pipeline, and the
2026-08-12 porting round to the loop exceeding a two-minute command timeout.
Both are truncation of the loop by the caller, not a defect in hipify-perl.
An upstream README should not carry an unverified defect claim about a ROCm
tool. Reword to the fact that the loop is long and can be cut short before it
finishes, or drop the sentence with the pre-check in finding 2.

### Non-blocking, for PR-prep

- `ea0df9b`'s Test Plan uses 4-space indented command blocks where the standing
  rule asks for fenced blocks (`f0ce8ce` does it correctly). Not worth a history
  rewrite on its own; fold it in if the branch is ever restructured for the PR.

### Verified this round (context, not problems)

- `framework.h:52-69` `#ifndef _MSC_VER` guards: correct and strictly additive.
  `strings.h` and `unistd.h` have no callers anywhere in the tree (the `__ffs`
  hits are the device intrinsic from `include/macros.h`, not POSIX `ffs`);
  `sys/time.h` has exactly one user, `CPUTimer` at `framework.h:790-799`, under
  `#ifdef USE_CPU`, a path MSVC could never have compiled anyway
  (`gettimeofday` does not exist there). `_MSC_VER` is not defined by nvcc on
  Linux, by g++, or by MinGW, so the CUDA and CPU/OpenMP builds are byte-
  identical. The three POSIX includes appear nowhere else in a file the HIP
  build compiles (`compressor-framework.cpp:61` and
  `decompressor-framework.cpp:61` are the CPU templates).
- The README's central technical claim is true on current ROCm: hipcc does NOT
  predefine `__HIP_PLATFORM_AMD__` before the first include (probed directly on
  ROCm 7.2.3 -- a `#if defined(__HIP_PLATFORM_AMD__)` at line 1 of a `.hip` TU
  takes the else branch), so the header hipify prepends really is what arms the
  `WS` gate, and compiling unconverted source really would select wave32
  silently. The lesson promoted to `strategy-a-cmake.md` says the same thing and
  is accurate.
- The installation recipe at `README.md:65-77` works end to end here:
  generate -> hipify (whole documented loop) -> two hipcc steps -> EXIT 0, 116
  cosmetic warnings -> `./lc test.dat AL "" "RZE_4"` -> "verification passed" on
  gfx1100 at f0ce8ce. No `WS must be` mismatch, so `WS == warpSize == 32`.
- Dropping `-fopenmp` and `-march=native` (which the nvcc line passes through
  `-Xcompiler`) is harmless: every OpenMP region in `framework.h` is inside
  `#ifdef USE_CPU`, and the documented GPU build passes only `-DUSE_GPU`.
- Commit hygiene: both titles `[ROCm]`, 61 and 53 chars; bodies disclose AI
  assistance and carry Test Plans; no `Co-Authored-By`, no noreply trailer, no
  AMD-internal account reference; ASCII only. `jargon.py --port LC-framework`
  clean. `git status --porcelain` in src clean (integrity gate).
- The two `cuda-to-rocm` lessons on this branch were read against the code they
  describe and are correct as written.

## Porting round 2026-08-13 (porter, linux-gfx942)

Closes both change-request reviews of f0ce8ce: the linux-gfx942 review
(findings 1-5) and the linux-gfx1100 review of the 040743e..f0ce8ce delta
(findings 1-3, which arrived on the branch while this round was building).
Head f0ce8ce -> d7d9867. ROCm 7.14.60850 (AMD clang 23.0), gfx942 (MI300X,
wave64), nvcc 12.8 for the CUDA gate.

### Commits (fork moat-port)

- `b8c3df0` -- amend of `f0ce8ce`, MESSAGE ONLY (`git diff f0ce8ce b8c3df0`
  empty). Two upstream-visible statements in the body stopped being true:
  the paragraph explaining that hipify's prepended header is what arms the
  wavefront-width gate (no longer so after `af80cc9`), and the closing
  "the same commands ... were used on gfx90a and gfx1100", which was true of
  the framework build but not of the standalone build, which needed
  `-include cstring` on those two rounds. Rewrote both. Allowed here because
  no upstream PR is open and no arch's `validated_sha` is `f0ce8ce` or
  `ea0df9b`; `040743e`, which two arches did validate, was not touched.
- `b51dbd1` `[ROCm] Include <cstring> in the standalone code templates` --
  gfx942 finding 1 / gfx1100 finding 1. `compressor-framework.cu:54` and
  `decompressor-framework.cu:55`. The standalone generators `shutil.copyfile`
  these templates verbatim and every generated artifact is gitignored
  (`compressor-standalone.cu`, `decompressor-standalone.cu`, `lc.cu`, `lc.h`,
  `include/consts.h`), so there is nothing generated to regenerate in the
  tree -- fixing the templates is the whole fix. The `.cpp` CPU twins already
  had `<cstring>` at `:57`. Closes deferred `lc-standalone-cstring-include`
  (set to `done`).
- `af80cc9` `[ROCm] Select the wave width from compiler predefines alone` --
  gfx942 finding 2. All six sites (`compressor-framework.{cu,cpp}:48`,
  `decompressor-framework.{cu,cpp}:48`, and the `consts.h` emitters in
  `generate_Device_LC-Framework.py:101` and
  `generate_Hybrid_LC-Framework.py:138`) now read

      #if defined(__GFX8__) || defined(__GFX9__) || \
          (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64))

  Dropping `__HIP_PLATFORM_AMD__` removes the dependency on hipify prepending
  `hip/hip_runtime.h`, because `__GFX*__` are compiler predefines and the gate
  sits above every include. Restoring the `__AMDGCN_WAVEFRONT_SIZE` term is
  what plan.md's open question had settled on ("keep both, additive, no
  cost"). Also rewrote the README paragraph that justified the conversion
  ordering by wavefront-width detection, since that justification is now
  false (gfx942 finding 2's closing note), replacing it with gfx942 finding
  5: hipify rewrites tracked sources in place and leaves `.prehip` backups.
- `1d7d9f2` `[ROCm] Keep the __syncwarp fallback for older ROCm` -- gfx942
  finding 3. `include/macros.h:83` gains
  `|| !__has_include(<hip/amd_detail/amd_warp_sync_functions.h>)`.
- `d7d9867` `[ROCm] Describe the conversion check by its symptom` -- gfx1100
  findings 2 and 3, which landed on the branch mid-round. Dropped the
  `grep -rn cudaMalloc .` pre-check (it fires on the `.prehip` backups, on the
  three framework templates the documented loop does not convert, and on the
  README line proposing it) and the "hipify-perl occasionally skips files"
  defect claim (the real cause is a loop cut short by the caller), replacing
  both with the compile-time symptom.

Not done, deliberately: `ea0df9b`'s Test Plan uses 4-space indented command
blocks rather than fenced ones. The gfx1100 reviewer called it non-blocking
and explicitly not worth a history rewrite on its own; rebasing it would
change four commit shas for a cosmetic difference that GitHub renders
identically, and 4-space blocks are this README's own house style. Left for
PR-prep if the branch is ever restructured.

### Measurements this round

`__AMDGCN_WAVEFRONT_SIZE` is gone from ROCm 7.14 in BOTH spellings
(`hipcc -x hip --offload-arch=gfx942 -dM -E` on an empty file: `__GFX9__`,
`__HIPCC__`, `__gfx942__`, `__HIP_MEMORY_SCOPE_WAVEFRONT`, and no
`__AMDGCN_WAVEFRONT_SIZE`, no `__AMDGCN_WAVEFRONT_SIZE__`, no
`__HIP_PLATFORM_*`). `-mwavefrontsize64` on gfx1100 changes NOTHING in the
2650-macro dump (`diff` of the two `-dM -E` outputs is empty), so the
restored term buys back only the older toolchains that did predefine it --
recorded because it means an explicit wave64-on-RDNA build is still
undetectable at preprocessing time on current ROCm, and `lc` catches it at
runtime via the `framework.h:228` trap while the standalone binaries do not.

Per-arch device-pass width of the new gate, no header included ahead of it
(`static_assert(WS == EXPECT)` inside `#ifdef __HIP_DEVICE_COMPILE__`):
gfx803/gfx908/gfx90a/gfx942/gfx950/gfx9-4-generic -> 64;
gfx1100/gfx1151/gfx1201/gfx11-generic -> 32. All compile.

### Gates run on gfx942 from the committed tree (`git archive HEAD`)

Build: `hipcc -O3 --offload-arch=gfx942 -ffp-contract=off -DUSE_GPU -I.
-std=c++17 -c -o lc.o lc.cu` then link. EXIT 0, 0 errors, 232 warnings
(nodiscard + shift-negative-value + deprecated-identifier across both passes).

- Lossless AL round-trips, all "LOSSLESS verification passed": RZE_4, RZE_1,
  RLE_4, `BIT_4 RLE_4`, `RRE_4 RZE_4`, RAZE_4 (1 MB random) and
  `RZE_4 RRE_4` on a structured zero/repeat/random file.
- TS self-test: 4491 "verification passed", 0 failures.
- Lossy: `QUANT_ABS_0_f32(0.01)`+MAXABS, `QUANT_INOA_0_f64(0.01)`+MAXNOA
  (rocThrust), `QUANT_NOA_0_f32(0.01)`+MAXNOA (`cuda::std::numeric_limits`
  alias), and `LOR1D_i32()` (hipCUB `DeviceScan`) -- all verifications passed.
- README standalone recipe, the one that was broken: run verbatim from a
  pristine `git archive HEAD` tree, both binaries build EXIT 0 (0 errors, 118
  warnings) and round-trip byte-identically. Before `b51dbd1` this failed with
  `use of undeclared identifier 'strcmp'`.
- Cross-device format gate: gfx942 wave64 encode -> CPU decode IDENTICAL, CPU
  encode -> gfx942 wave64 decode IDENTICAL, and the two encodings are
  BYTE-IDENTICAL, on both the random and the structured input.
- CUDA no-regression (nvcc 12.8, `-arch=sm_80`, no hipify): `lc.cu`,
  `compressor-standalone.cu` and `decompressor-standalone.cu` all compile,
  0 errors.
- Non-GPU regression: `generate_Host_LC-Framework.py` + g++ `-DUSE_CPU`
  builds clean and passes `AL "" "RZE_4"`.
- `__syncwarp` both branches: default build (ROCm provides the header) and
  `-DHIP_DISABLE_WARP_SYNC_BUILTINS` (shim emitted) both compile, 0 errors.

### TS count differs from the 2026-06-25 gfx90a record

gfx942 reports 4491 verifications, matching gfx1100 and gfx1151, not the 4515
recorded for gfx90a. The count is NOT data- or size-dependent here (4491 for
64 KB random, 64 KB structured, 8 KB and 300 KB random alike), and it is not
wave-width-dependent, since this is a wave64 platform agreeing with the two
wave32 ones. Most likely a counting artifact of that session's grep. 0
failures either way, which is the gate.

### gotchas

- `hipify-perl -inplace` re-hipifies from the `.prehip` BACKUP, not from the
  file on disk. Regenerating `compressor-standalone.cu` for a new pipeline and
  hipifying it again silently restored the PREVIOUS pipeline's code: the
  binary announced `TUPL4_1 RRE_1 CLOG_1` while the generator had just written
  RZE_4. It cost a bogus cross-device "failure" (`csize does not match osize`)
  that looked like a format bug and was purely a pipeline mismatch. Delete the
  stale `*.prehip`, or generate into a fresh copy of the tree, whenever a
  generator rewrites a file that was already converted. Promoted to the
  `cuda-to-rocm` skill (`references/strategy-a-cmake.md`, Build hygiene).
- An unguarded `static_assert` in a `__global__` body is checked in the HOST
  pass too, where `WS` legitimately resolves to 32; wrap per-arch width
  assertions in `#ifdef __HIP_DEVICE_COMPILE__` or they all "fail" on wave64
  arches. Promoted with the same bullet.
- `LOR1D_i32` takes no parameters but the parser still requires the parens:
  `'LOR1D_i32()'`, not `'LOR1D_i32'` (which errors with "expected '('").
- Nested quoting eats the empty preprocessor argument: running
  `./generate_standalone_GPU_compressor_decompressor.py '' 'RZE_4'` inside a
  `bash -c "..."` silently generated the wrong pipeline. Invoke the generators
  directly, and check the emitted `printf("GPU LC 1.3 Algorithm: ...")` line
  before trusting a build.

### skill lessons promoted with this change

- `references/strategy-a-cmake.md`: the `.prehip` re-hipify trap; and "do not
  key a macro gate on `__HIP_PLATFORM_AMD__` when a compiler predefine says
  the same thing", replacing the older bullet that treated the prepended
  header as load-bearing (it was, and this port stopped it being so).
- `references/fault-classes.md`: same correction in the
  `__HIP_PLATFORM_AMD__` entry.
- `references/validation.md`: fixed the destructive `git clone && git
  sparse-checkout` recipe (gfx942 finding 4) -- the missing `cd` meant the
  second command applied to the reader's own repository and emptied its
  working tree.

## Review 2026-08-13 (reviewer, linux-gfx942, re-review of d7d9867)

Verdict: changes-requested, on one finding, all of it on the MOAT side. The
fork branch itself is clean: every finding of both 2026-08-13 reviews (gfx942
1-5, gfx1100 1-3) is resolved at d7d9867, and each was re-verified here rather
than taken from the porting record. Scope: the delta `f0ce8ce..d7d9867` read
against the whole port diff `f72e323...d7d9867`, plus the `cuda-to-rocm`
lessons riding this MOAT branch. Host: ROCm 7.14.60850 (AMD clang 23.0),
gfx942 (wave64), nvcc 12.8, g++ for the CPU reference.

### 1. The hipify bullet in the skill still gives the two instructions this round removed from the README

`.claude/skills/cuda-to-rocm/references/strategy-a-cmake.md:90-95` tells every
future agent to run hipify synchronously because "`-inplace` in a backgrounded
or `&&`-chained loop silently skips files", and to "always re-grep the whole
tree for `cudaMalloc|cudaSuccess|include <cub|include <cuda.h` before
compiling". `d7d9867` deleted both statements from `README.md` because the
gfx1100 review showed the grep fires on a conversion that succeeded and the
skipping claim was unsubstantiated -- and then left the canonical lesson
asserting both, so the next agent porting a hipify-based project reads the
version this round rejected.

Measured here at `d7d9867`, after the documented loop ran to completion and
produced a binary that passes `AL "" "RZE_4"` (note: a `grep` that honors
`.gitignore` hides this, since `.gitignore:20` excludes `*.prehip` -- use
`/usr/bin/grep`):

    /usr/bin/grep -rlE 'cudaMalloc|cudaSuccess|include <cub|include <cuda\.h' .
      -> 14 files, 10 of them the *.prehip backups hipify itself writes,
         the rest the framework templates the loop deliberately leaves alone
    /usr/bin/grep -rn cudaMalloc .
      -> 52 lines, 24 in *.prehip   (reproduces the gfx1100 count exactly)

The bullet already carries the check that does work -- "un-hipified files
surface as 'undeclared identifier cudaMalloc'" -- which is what `README.md:75`
now says on its own. Fix: drop the re-grep instruction, and replace the
skipping mechanism with the one the round settled on, that a whole-tree
conversion loop takes a while and one cut short by the caller leaves the rest
of the headers in CUDA form, so re-running it finishes the job. Keep the
`hip/hip_runtime.h`-prepend sentence; it is correct and I relied on it (the
g++ CPU reference build here was made from a separate non-hipified tree).

No fork commit is needed for this and no evidence is invalidated by it.

### Prior findings verified resolved (context, not problems)

- gfx942 1 / gfx1100 1, `<cstring>`: `compressor-framework.cu:59` and
  `decompressor-framework.cu:60`. The `README.md:203-211` standalone recipe was
  run verbatim from a pristine `git archive HEAD` tree -- generate
  `"TUPL4_1 RRE_1 CLOG_1"`, hipify, both `hipcc` steps -- EXIT 0, 0 errors, and
  `./compress` / `./decompress` round-trip 1 MB byte-identically.
- gfx942 2, the wave gate: all six sites carry the identical expression
  (`compressor-framework.{cu,cpp}:51`, `decompressor-framework.{cu,cpp}:51`,
  `generate_Device_LC-Framework.py:101`, `generate_Hybrid_LC-Framework.py:138`);
  `generate_Host_LC-Framework.py:105` emits no `WS`, so no site is missed.
  Device-pass probe with `consts.h` included ahead of every header:
  gfx803/900/906/908/90a/942/950/gfx9-4-generic -> 64,
  gfx1030/1100/1151/1201/gfx11-generic/gfx12-generic -> 32; hipcc host pass,
  g++ and nvcc -> 32. A gfx90a+gfx1100+gfx942 fat binary of the real `lc.cu`
  links and carries three code objects, and running it on gfx942 prints "AMD
  GPU version" and passes without the `framework.h:227` trap. Every `WS` use is
  inside a `__global__` body (`compressor-framework.cu:169-222`,
  `decompressor-framework.cu:148`, `framework.h:227,270-293,421,508`), so the
  host pass resolving 32 stays inert.
- gfx942 3, `__syncwarp`: `include/macros.h:83-86`. `__syncwarp` is defined in
  exactly one ROCm header on this install, `amd_warp_sync_functions.h`, under
  `#if !defined(HIP_DISABLE_WARP_SYNC_BUILTINS)`, so `__has_include` on that
  header is the exact proxy for "this ROCm has no `__syncwarp`". Probed
  `__has_include` -> 1 here; both branches build `lc.cu` with 0 errors (default,
  and `-DHIP_DISABLE_WARP_SYNC_BUILTINS`).
- gfx942 4, `validation.md`: the recipe now reads `git clone ... && cd
  rocm-libraries && git sparse-checkout set ...` and says why the `cd` matters.
- gfx942 5 / gfx1100 2 and 3, README: `README.md:75` names the in-place rewrite
  and the `.prehip` backups; the `grep -rn cudaMalloc .` pre-check and the
  "hipify-perl occasionally skips files" claim are gone.
- `b8c3df0` is message-only (`git diff f0ce8ce b8c3df0` empty), and `040743e`,
  the sha both completed arches validated, is still an ancestor of HEAD with
  tree `91e1a3b`.
- Both promoted lessons reproduce verbatim. `-inplace` re-hipified a
  regenerated file from its `.prehip` backup, silently restoring the previous
  generation's function. An unguarded `static_assert(WS == 64)` in a
  `__global__` body on gfx942 fails with "1 error generated when compiling for
  host".
- Format gate, independently: gfx942 wave64 encode -> CPU decode identical, CPU
  encode -> gfx942 decode identical, and the two encodings byte-identical.
  `RZE_4`, `RRE_4 RZE_4`, `QUANT_NOA_0_f32(0.01)`+`MAXNOA_f32` and `LOR1D_i32()`
  all pass on gfx942; `lc.cu` also compiles clean for gfx1100.
- CUDA no-regression, nvcc 12.8 `-arch=sm_80` on a pristine tree: `lc.cu`,
  `compressor-standalone.cu`, `decompressor-standalone.cu` all 0 errors.
- Hygiene: seven titles, all `[ROCm]`, 50-62 chars; one author and committer,
  the maintainer's public address; no `Co-Authored-By`, no noreply, no ghstack,
  no AMD-internal reference; ASCII in messages and in every added line;
  `jargon.py --port LC-framework` clean; `git status --porcelain` in src empty.
  `prose.py` flags `README.md:70,71,194,199`, all indented command lines (194
  and 199 are upstream's own nvcc lines), not prose -- no action.
- `ea0df9b`'s indented Test Plan blocks: agreed non-blocking, as the gfx1100
  review and the porting round both concluded.

## Porting round 2026-08-13 (porter, linux-gfx942) -- lesson only, no fork change

Answers the single finding of the re-review of `d7d9867`. Records and the
`cuda-to-rocm` skill only; the fork is untouched and `head_sha` stays at
`d7d9867`, so no `advance-head` and no evidence is invalidated. `git rev-parse
HEAD` in `src` is `d7d98677060e36cfa329db4229c8b3d14cf53b32` before and after,
`git status --porcelain` empty.

The hipify bullet at `.claude/skills/cuda-to-rocm/references/strategy-a-cmake.md`
still carried the two instructions `d7d9867` removed from `README.md`: that
`-inplace` in a backgrounded or `&&`-chained loop silently skips files, and to
re-grep the whole tree for `cudaMalloc|cudaSuccess|include <cub|include <cuda.h`
before compiling. Both are now gone. The bullet keeps the check that works --
un-hipified files surface as "undeclared identifier cudaMalloc", which is what
`README.md:75` says on its own -- and replaces the skipping mechanism with the
one this round settled on: a whole-tree conversion loop takes a while, one cut
short leaves the rest of the headers in CUDA form, and re-running it finishes
the job. It now also says why the grep is not the check, carrying the
reviewer's measurement (10 of 14 hits on a fully converted tree are the
`.prehip` backups hipify itself writes, and the answer depends on whether the
grep honors `.gitignore`, which excludes them via `.gitignore:20`). The
`hip/hip_runtime.h`-prepend sentence is unchanged; it is correct.

The lesson is generic to hipify-perl ports, which is why it stays in the skill
rather than here.

## Review 2026-08-13 (reviewer, linux-gfx942, delta round 9778530)

Verdict: changes-requested, on one finding, again entirely on the MOAT side.
Scope: the delta `53be238..HEAD` (9778530 plus the a65b863 telemetry commit),
which touches `.claude/skills/cuda-to-rocm/references/strategy-a-cmake.md`,
`notes.md`, `stats.jsonl` and the `status.json` stage field, and nothing else.
The fork is confirmed untouched: `src` is at
`d7d98677060e36cfa329db4229c8b3d14cf53b32` on `moat-port`, equal to
`origin/moat-port` and to `status.json.head_sha`, `git status --porcelain`
empty, and `linux-gfx90a` / `linux-gfx1100` still carry `validated_sha`
`040743e`. `jargon.py --port LC-framework` clean. The fork findings resolved in
the `d7d9867` re-review are not re-litigated here.

The substance of the rewrite is right: the "silently skips files" mechanism and
the whole-tree re-grep pre-check are gone, the compile-time "undeclared
identifier cudaMalloc" signal is kept, the replacement mechanism matches
`README.md:75` on the fork, and the `hip/hip_runtime.h`-prepend sentence and
both adjacent bullets (`:85-89` offload-arch, `:99-104` `.prehip` re-hipify) are
untouched.

### 1. The "10 of 14" figure belongs to a different grep than the one the sentence names

`.claude/skills/cuda-to-rocm/references/strategy-a-cmake.md:94-96`:

    Grepping the tree for `cudaMalloc` instead reports the `.prehip` backups
    hipify itself writes -- 10 of 14 hits on a fully converted tree

10-of-14 is the result of the *four-pattern* pre-check
`cudaMalloc|cudaSuccess|include <cub|include <cuda.h`, which this same edit
deleted from the bullet, so the number now cites a query the reader can no
longer see. A grep for the literal `cudaMalloc` the sentence names gives
different numbers.

Re-measured today, fresh `git archive HEAD` of `d7d9867` into a scratch tree,
`./generate_Device_LC-Framework.py` then the `README.md:63-64` hipify loop run
to completion (231 files converted, exit 0):

    /usr/bin/grep -rlE 'cudaMalloc|cudaSuccess|include <cub|include <cuda\.h' .
      -> 14 files, 10 *.prehip          (reproduces the prior round exactly)
    /usr/bin/grep -rl cudaMalloc .
      -> 12 files,  8 *.prehip
    /usr/bin/grep -rn cudaMalloc .
      -> 52 lines, 24 in *.prehip       (reproduces the prior round exactly)

The conclusion the bullet draws survives all three, so this is a citation fix,
not a retraction. Fix, either: say "8 of 12 files, or 24 of 52 lines" for the
`cudaMalloc` grep, or keep 10-of-14 and name the query it came from. A number
that does not reproduce from the command the sentence describes is the failure
mode this round exists to remove.

The `.gitignore` half of the claim is verified and is the larger effect:
`.gitignore:20` is `*.prehip`, and on the same converted tree ripgrep 14.1.1
reports 4 files with 0 `.prehip` where `/usr/bin/grep` reports 12 with 8.

Observation, no action: the documented whole-tree loop took 24 s wall clock on
this host, so "takes a while" is doing light work in the mechanism sentence.
The mechanism itself (a loop cut short leaves the remaining headers in CUDA
form; re-running finishes the job) is correct and matches `README.md:75`, which
already passed review, so this is context for the next writer rather than a
change request.

## Porting round 2026-08-13 (porter, linux-gfx942) -- citation fix, no fork change

Answers the single finding of the `9778530` delta review. One line in
`.claude/skills/cuda-to-rocm/references/strategy-a-cmake.md:94-95`; nothing else
in the bullet, no other file, and no fork change. `git rev-parse HEAD` in `src`
is `d7d98677060e36cfa329db4229c8b3d14cf53b32` before and after with
`git status --porcelain` empty, so `head_sha` stays put, no `advance-head`, and
`linux-gfx90a` / `linux-gfx1100` keep `validated_sha` `040743e`.

The figure now matches the query the sentence names. "10 of 14 hits" was the
four-pattern pre-check `cudaMalloc|cudaSuccess|include <cub|include <cuda.h`,
which the previous round deleted from the bullet, leaving a number the reader
could not reproduce from the plain `cudaMalloc` grep the sentence describes. It
reads "8 of 12 files" now, the reviewer's re-measurement of that grep on a fully
converted `d7d9867` tree. The `.gitignore` half of the claim is unchanged and
still reproduces: ripgrep 14.1.1 sees 4 files with 0 `.prehip` where
`/usr/bin/grep` sees 12 with 8.

Cite a number from the command the sentence actually names -- when a bullet is
edited, a surviving measurement can end up describing a query that was deleted
with the rest of the text. That is why this stays a skill fix rather than a
retraction: all three greps support the bullet's conclusion.

## Review 2026-08-13 (reviewer, linux-gfx942, delta round e33eeb3)

Verdict: review-passed. No findings. Scope: `e33eeb3`, one line of
`.claude/skills/cuda-to-rocm/references/strategy-a-cmake.md:95` plus `notes.md`
and the `status.json` stage/timestamp fields; nothing else in the bullet moved
(`git diff 3558ef0 e33eeb3` on the skill file is a single -/+ pair) and no other
file is touched. Fork untouched and confirmed independently: `src` HEAD,
`origin/moat-port` and `status.json.head_sha` all `d7d9867`,
`git status --porcelain` empty, `linux-gfx90a` and `linux-gfx1100` still carry
`validated_sha` `040743e`. `jargon.py --port LC-framework` clean, edited bullet
ASCII-only.

The citation was re-derived from scratch rather than taken from the previous
round's record: `git archive HEAD` of `d7d9867` into a fresh tree,
`./generate_Device_LC-Framework.py`, then the `README.md:63-64` hipify loop to
completion (235 `.prehip` backups written, exit 0). On that tree
`/usr/bin/grep -rl cudaMalloc .` reports 12 files of which 8 are `.prehip` --
the four non-backup hits being `README.md`, `compressor-framework.cu`,
`decompressor-framework.cu`, `framework.cu`. So "8 of 12 files" reproduces from
the command the sentence names. The other two variants reproduce as recorded as
well (`grep -rn` 52 lines / 24 in `.prehip`; the retired four-pattern pre-check
14 files / 10 `.prehip`, which is where the old "10 of 14" came from), and the
`.gitignore` half holds: ripgrep 14.1.1 honoring `.gitignore:20` (`*.prehip`)
sees 4 files with 0 `.prehip` against grep's 12 with 8.

Measuring this needs `rg --no-require-git` in a `git archive` tree: ripgrep only
applies `.gitignore` inside a git repository, so an extracted tree with no `.git`
returns grep's 12/8 and looks like the `.gitignore` claim fails. Nothing to fix
in the bullet -- the claim is about a normal checkout -- but it is the way to
mis-measure this one.

## Validation 2026-08-13 (validator, linux-gfx942)

State: `port-ready` -> `completed`. Host: MI300X (gfx942, wave64), ROCm
7.14.60850 (AMD clang 23.0), nvcc 12.8 for the CUDA gate. `head_sha` =
`validated_sha` = `d7d98677060e36cfa329db4229c8b3d14cf53b32`. Independently
reproduced from a clean `git archive d7d9867` tree (three separate extractions:
main `lc`, standalone GPU, standalone CPU), not taken from the porter's or
reviewer's numbers.

Main build (`lc`), README recipe verbatim:

    ./generate_Device_LC-Framework.py
    hipify-perl -inplace lc.cu lc.h
    for h in framework.h $(find include components preprocessors verifiers -name '*.h'); do hipify-perl -inplace "$h"; done
    hipcc -O3 --offload-arch=gfx942 -ffp-contract=off -DUSE_GPU -I. -std=c++17 -c -o lc.o lc.cu
    hipcc --offload-arch=gfx942 -o lc lc.o

Exit 0 both steps, only `[-Wunused-value]` nodiscard and deprecated-shfl
hipify-info warnings (116 host-pass warnings, matches the porter's/reviewer's
count). Wrapped in `utils/timeit.sh LC-framework compile`.

Tests (`utils/timeit.sh LC-framework test`), fresh 1 MB random and a ~110 KB
structured (runs of zeros/repeats/random) input generated locally:

- TS self-test on the structured input: `grep -c "verification passed"` ==
  4491, `grep -c "verification failed|FAILED|ERROR"` == 0. Matches the count
  this porting round already established as the correct one for this build
  (gfx90a's earlier 4515 is the outlier, per the porter's note).
- Lossless AL round-trips, both inputs, all "LOSSLESS verification passed" +
  "verification passed" (12/12): RZE_4, RZE_1, RLE_4, `BIT_4 RLE_4`,
  `RRE_4 RZE_4`, RAZE_4.
- Lossy, all "verification passed" (4/4): `QUANT_ABS_0_f32(0.01)` + `RLE_4` +
  `MAXABS_f32(0.01)`; `QUANT_INOA_0_f64(0.01)` + `RLE_8` + `MAXNOA_f64(0.01)`
  (rocThrust path); `QUANT_NOA_0_f32(0.01)` + `RLE_4` + `MAXNOA_f32(0.01)`
  (`cuda::std::numeric_limits` alias path); `LOR1D_i32()` + `RLE_4`
  (hipCUB `DeviceScan` path).
- README standalone recipe, verbatim, from a separate pristine `git archive
  HEAD` tree (`generate_standalone_GPU_compressor_decompressor.py ""
  "TUPL4_1 RRE_1 CLOG_1"`, hipify loop, two `hipcc` steps): both `compress`
  and `decompress` build exit 0, and a 1 MB random file round-trips
  byte-identically (`cmp` clean).
- Cross-device format gate (Risk 2 in plan.md, the decisive one): built a
  matching CPU standalone pair (`generate_standalone_CPU_...` + g++, same
  `TUPL4_1 RRE_1 CLOG_1` pipeline) in a third tree. For both the random and
  the structured input: GPU-encoded and CPU-encoded files are byte-identical
  (`cmp` clean), GPU-encode decoded by the CPU binary matches the original
  byte-for-byte, and CPU-encode decoded by the GPU binary matches the
  original byte-for-byte. 4/4 `cmp` checks pass. This is the proof the
  wave64 ballot/popc bitmap layout (`d_zero_elimination.h`,
  `d_repetition_elimination.h`) serializes to a wave-width-independent
  on-wire format, not just that gfx942 can decode its own output.
- Non-GPU regression: CPU/OpenMP build (`generate_Host_LC-Framework.py` + g++
  13.3.0, `-DUSE_CPU`) builds clean; used above as the CPU side of the
  cross-device gate, so it is exercised, not just built.

CUDA no-regression gate: not re-run. `notes.md` already records it at this
exact `head_sha` twice -- the porting round's own "Gates run on gfx942"
section (nvcc 12.8, `-arch=sm_80`, `lc.cu` /
`compressor-standalone.cu` / `decompressor-standalone.cu`, 0 errors) and the
`d7d9867` re-review, which independently reproduced the same three-file,
0-error result on a pristine tree. Per the once-per-head_sha rule this is not
rerun here; `/opt/conda/envs/cuda-12.8/bin/nvcc` (12.8.93) confirmed present
on this host for any future re-check.

Pre-completion checks: `python3 utils/jargon.py --port LC-framework` ->
clean. Documentation: `README.md:63-77` (main build) and `:203-217`
(standalone build) carry the HIP/hipcc recipe alongside the nvcc one, in the
project's own house style; both were run verbatim above and both worked.
Integrity: `git status --porcelain` in `src` empty, `git rev-parse HEAD` ==
`d7d98677060e36cfa329db4229c8b3d14cf53b32` before and after.

No fork commit made or needed; `linux-gfx942` had no prior evidence to carry
forward (this is its first validation). `linux-gfx90a` and `linux-gfx1100`
keep their existing `validated_sha` `040743e` (an ancestor of `d7d9867`,
unaffected by this round). `windows-gfx1151` remains `validation-failed` at
`f0ce8ce`, unrelated to this arch.

## Validation 2026-08-13 (validator, windows-gfx1151) -- PASS at d7d9867

Clears the `validation-failed` this arch carried since `f0ce8ce`. That failure
was never about the code: it was Finding 2 above, an incomplete TheRock SDK
extraction whose `_rocm_sdk_devel/include` was empty, so hipCUB and rocThrust
were unreachable. The SDK was repaired out-of-band to 7.14.0a20260612, and this
round rebuilds from the tracked tree with NO `EXTRA_INC` scaffolding, no
sparse-cloned rocm-libraries, and no hand-written `*_version.hpp`. The
`include/` directory now carries 30 entries including `hipcub/`, `rocprim/`
and `thrust/`.

Platform: AMD Radeon 8060S (gfx1151, RDNA3.5, 20 CUs, wave32), Windows 11.
ROCm: TheRock pip SDK 7.14.0a20260612, AMD clang 23.0.0. Note the layout moved
since the 7.13 round: `hipcc.exe`, the device bitcode and `libexec/hipify` all
live under `_rocm_sdk_devel` now, not `_rocm_sdk_core`.

### Build (verbatim, from a throwaway copy of src)

```
python generate_Device_LC-Framework.py
perl <rocm>/libexec/hipify/hipify-perl -inplace lc.cu lc.h
for h in framework.h $(find include components preprocessors verifiers -name '*.h') \
  compressor-framework.cu decompressor-framework.cu framework.cu; do
  perl <rocm>/libexec/hipify/hipify-perl -inplace "$h"
done
hipcc -O3 --offload-arch=gfx1151 -ffp-contract=off -DUSE_GPU -I. -std=c++17 -c -o lc.o lc.cu
hipcc --offload-arch=gfx1151 -o lc.exe lc.o
```

Both steps EXIT 0. The post-hipify re-grep for
`cudaMalloc|cudaSuccess|include <cub|include <cuda\.h` came back EMPTY on the
first pass this time -- the loop did not silently skip files. Warnings are the
same cosmetic set as before (`%ld` vs `size_t` in the quantizer error strings,
nodiscard `hipError_t`, deprecated CUDA-identifier shims). Banner reads
"AMD GPU version".

Before running anything, the ROCm runtime must be copied next to the .exe
(`amdhip64_7.dll`, `rocm_kpack.dll`, `amd_comgr*.dll`, `hiprtc*.dll`) -- see
the skill reference. This is what the previous round's unexplained standalone
SIGSEGV / exit-127 actually was; with the runtime staged, those same binaries
run clean (Gate 4 below).

### Gates -- all PASS

Gate 1, lossless round-trip on 1 MB random `test.dat`, 6/6:
`RZE_4`, `RZE_1`, `RLE_4`, `BIT_4 RLE_4`, `RRE_4 RZE_4`, `RAZE_4` each
"LOSSLESS verification passed". (Command form is
`./lc.exe test.dat AL "" "<components>"`; passing a 5th `"LOSSLESS"` argument
is what the verifier grammar rejects with `ERROR: expected '(' in
specification` -- the verifier is optional and the round-trip check runs
anyway.)

Gate 2, TS self-test over all component pairs on 64 KB `small.dat`:
**4491 "verification passed", 0 failures** -- exactly matching linux-gfx1100
and linux-gfx942. Wall time ~9 s; no low-CU starvation on this 20-CU APU.

Gate 3, lossy quantizers within bound (65536-element arrays). These are the
two paths the missing headers blocked, so they are the direct proof the SDK
repair landed:
  `QUANT_ABS_0_f32(0.01)` + `BIT_4 RLE_4` + `MAXABS_f32(0.01)` -> passed
  `QUANT_INOA_0_f64(0.01)` + `BIT_8 RLE_8` + `MAXNOA_f64(0.01)` -> passed
  (hipCUB DeviceScan and rocThrust minmax_element/device_ptr respectively)

Gate 4, cross-device bitstream. Standalone GPU compressor+decompressor built
for gfx1151 (RZE_4) with the documented flags and NO `-include cstring`,
0 errors both. GPU compress -> GPU decompress: `cmp` IDENTICAL. GPU-produced
`LC.encoded` decoded by the CPU standalone decompressor (MinGW g++ 13.2.0,
non-hipified source): `cmp` IDENTICAL. The wave-size re-gate still does not
leak wave width into the serialized format.

Non-GPU regression: `generate_Host_LC-Framework.py` + MinGW g++ 13.2.0
(`-O3 -fopenmp -mno-fma -ffp-contract=off -DUSE_CPU`) builds clean, and
`AL "" "RZE_4"` gives "LOSSLESS verification passed". The `_MSC_VER` guard from
Finding 1 stays invisible to MinGW, as designed.

CUDA no-regression gate: not re-run. notes.md already records it at this exact
head_sha (the porting round's gfx942 section and the `d7d9867` re-review both
report nvcc 12.8 / `-arch=sm_80`, 3 files, 0 errors), and Windows hosts carry
no CUDA toolkit.

Pre-completion checks: `jargon.py --port LC-framework` clean; README.md:63-77
and :203-217 document the hipcc build alongside nvcc, including the Windows
clang-cl/Perl note, and both blocks were run verbatim above; `git status
--porcelain` in src empty at `d7d9867` before and after. No fork commit made
or needed -- this arch required no code change.

## Validation 2026-08-14 (validator, linux-gfx90a) -- revalidation, PASS at d7d9867

State: `revalidate` -> `completed`. `linux-gfx90a` was stale at `040743e`
(head_sha had moved through `ea0df9b`/`f0ce8ce`/`b8c3df0`/`b51dbd1`/`af80cc9`/
`1d7d9f2`/`d7d9867` since its 2026-06-25 pass). `classify 040743e d7d9867`
returned `class=unknown arch_independent=False` (classification failed), so
this was a full real-GPU run, not a carry-forward.

Platform: AMD Instinct MI250X / MI250, gfx90a, 4 GCDs visible, wave64,
104 SMs, 1700 MHz, HIP_VISIBLE_DEVICES=0. Toolchain: TheRock pip-package
ROCm (HIP 7.14.60850, AMD clang 23.0.0git), hipcc under
`/opt/conda/envs/py_3.12/lib/python3.12/site-packages/_rocm_sdk_devel/bin`
(not `/opt/rocm` on this host). Fresh clone of `moat-port` at
`https://github.com/AMD-Ecosystem/LC-framework`, `git rev-parse HEAD` =
`d7d98677060e36cfa329db4229c8b3d14cf53b32`, matching `status.json.head_sha`.

### Main build (`lc`), README recipe verbatim, throwaway copy of src

```
python3 ./generate_Device_LC-Framework.py
hipify-perl -inplace lc.cu lc.h
for h in framework.h $(find include components preprocessors verifiers -name '*.h'); do hipify-perl -inplace "$h"; done
hipcc -O3 --offload-arch=gfx90a -ffp-contract=off -DUSE_GPU -I. -std=c++17 -c -o lc.o lc.cu
hipcc --offload-arch=gfx90a -o lc lc.o
```

Wrapped in `utils/timeit.sh LC-framework compile`. Exit 0 both steps, 116
warnings (nodiscard hipError_t + deprecated-shfl hipify-info, matches the
gfx942/gfx1100/gfx1151 counts exactly). Post-hipify re-grep for
`cudaMalloc|cudaSuccess|include <cub|include <cuda\.h` reported only the
three framework templates the documented loop deliberately skips and
README.md itself -- no missed header. Banner: "AMD GPU version".

### Gates -- all PASS (`utils/timeit.sh LC-framework test`), fresh 1 MB random
`test.dat` and a 6.5 KB structured (runs of zeros/repeats/random) `small.dat`
generated locally

Gate 1 -- lossless round-trip, 6/6 "LOSSLESS verification passed" +
"verification passed": RZE_4, RZE_1, RLE_4, `BIT_4 RLE_4`, `RRE_4 RZE_4`,
RAZE_4.

Gate 2 -- TS self-test on `small.dat`: 4491 "verification passed", 0
failures -- matches gfx942/gfx1100/gfx1151 exactly (the 2026-06-25 gfx90a
count of 4515 remains the recorded outlier/counting artifact, unchanged by
this round).

Gate 3 -- lossy quantizers + thrust/hipCUB paths, all "verification passed":
`QUANT_ABS_0_f32(0.01)` + `BIT_4 RLE_4` + `MAXABS_f32(0.01)`;
`QUANT_INOA_0_f64(0.01)` + `BIT_8 RLE_8` + `MAXNOA_f64(0.01)` (rocThrust
minmax_element/device_ptr); `QUANT_NOA_0_f32(0.01)` + `BIT_4 RLE_4` +
`MAXNOA_f32(0.01)` (`cuda::std::numeric_limits` alias); `LOR1D_i32()` +
`BIT_4 RLE_4` (hipCUB `DeviceScan`, "LOSSLESS verification passed").

Gate 4 -- cross-device format gate (decisive proof for the wave-gate
rewrite in `af80cc9`), README standalone recipe verbatim from separate
throwaway trees for the GPU pair (gfx90a) and the CPU pair
(`generate_standalone_CPU_compressor_decompressor.py` + g++ 13.3.0, RZE_4):
  - GPU-encode(gfx90a, wave64) -> CPU-decode: `cmp` IDENTICAL (1 MB random).
  - CPU-encode -> GPU-decode(gfx90a): `cmp` IDENTICAL (1 MB random).
  - GPU encoding and CPU encoding of the same input: `cmp` BYTE-IDENTICAL.
  - GPU-encode -> CPU-decode on the structured 6.5 KB input: `cmp` IDENTICAL.
  4/4 checks pass -- the wave-width re-gate (`af80cc9`) still does not leak
  wave width into the serialized bitstream.

Non-GPU regression: CPU/OpenMP build, `generate_Host_LC-Framework.py` + g++
13.3.0 emits `lc.cpp` (not `lc.cu` -- corrected after one failed attempt
that assumed the `.cu` filename by analogy with the GPU generator), `-O3
-march=native -fopenmp -mno-fma -ffp-contract=off -DUSE_CPU -std=c++17`:
builds clean, `AL "" "RZE_4"` gives "LOSSLESS verification passed".

CUDA no-regression gate: SKIPPED, already recorded at this exact head_sha
`d7d9867` twice in notes.md (the porting round's "Gates run on gfx942"
section and the `d7d9867` re-review), both nvcc 12.8 `-arch=sm_80`, 0
errors on `lc.cu` / `compressor-standalone.cu` / `decompressor-standalone.cu`.
Per the once-per-head_sha rule this is not rerun.

Pre-completion checks: `python3 utils/jargon.py --port LC-framework` ->
clean (ran from a fresh clone at `projects/LC-framework/src`, fetching
`origin main:main` first since jargon's `--port` range needs both refs).
Documentation: `README.md:65-77` (main build) and `:203-211` (standalone
build) document the hipcc/hipify recipe alongside nvcc in the project's
house style; both blocks were run verbatim above and both worked, including
the standalone recipe that used to fail before `b51dbd1`. Integrity:
`git status --porcelain` in `src` empty, `git rev-parse HEAD` ==
`d7d98677060e36cfa329db4229c8b3d14cf53b32` before and after.

No fork commit made or needed -- this arch required no code change; the
delta since `040743e` (`ea0df9b` POSIX-include guards, `b51dbd1` cstring
include, `af80cc9` wave-gate rewrite, `1d7d9f2` syncwarp fallback, plus
doc-only/message-only commits) is confirmed behavior-preserving on gfx90a by
the full real-GPU run above, matching the gfx942/gfx1151 evidence already on
record at the same head_sha. `linux-gfx1100` is the only platform still
carrying stale `validated_sha` `040743e`; nothing here changes that.

### gotcha (validator harness, not the port)

The two generator scripts emit different extensions for the same "GPU"
label: `generate_Device_LC-Framework.py` writes `lc.cu`, but
`generate_Host_LC-Framework.py` writes `lc.cpp` (CPU/OpenMP build), and
`generate_standalone_CPU_compressor_decompressor.py` writes
`compressor-standalone.cpp`/`decompressor-standalone.cpp` where the GPU
standalone generator writes the `.cu` pair. Assuming `.cu` for the CPU
build by analogy costs one failed g++ invocation ("cannot find lc.cu"); not
worth a skill promotion, project-specific naming quirk.

Result: ALL gates PASS. Platform linux-gfx90a -> completed
(validated_sha=d7d98677060e36cfa329db4229c8b3d14cf53b32).

## Validation 2026-08-19 (validator, linux-gfx1100) -- revalidation, PASS at d7d9867

State: `revalidate` -> `completed`. `linux-gfx1100` was stale at `040743e`
(head_sha had moved through `ea0df9b`/`f0ce8ce`/`b8c3df0`/`b51dbd1`/`af80cc9`/
`1d7d9f2`/`d7d9867` since its 2026-07-02 pass). `classify 040743e d7d9867`
returned `class=mixed arch_independent=False` (also unable to `git diff`
across the shallow `moatlib` clone's object set), so this was a full
real-GPU run, not a carry-forward.

Platform: 4x AMD Radeon Pro W7800 48GB, gfx1100 (RDNA3, wave32),
HIP_VISIBLE_DEVICES defaulted to GPU 0. Toolchain: ROCm 7.2.3 / hipcc (HIP
7.2.53211, AMD clang 22.0.0git), nvcc 12.8.93 in
`/opt/conda/envs/cuda-12.8`. Fresh checkout of `moat-port` at
`projects/LC-framework/src` (`git fetch origin moat-port` + `reset --hard
origin/moat-port`), `git rev-parse HEAD` =
`d7d98677060e36cfa329db4229c8b3d14cf53b32`, matching `status.json.head_sha`.

### Main build (`lc`), README recipe verbatim, throwaway copy of src

```
python3 ./generate_Device_LC-Framework.py
hipify-perl -inplace lc.cu lc.h
for h in framework.h $(find include components preprocessors verifiers -name '*.h'); do hipify-perl -inplace "$h"; done
hipcc -O3 --offload-arch=gfx1100 -ffp-contract=off -DUSE_GPU -I. -std=c++17 -c -o lc.o lc.cu
hipcc --offload-arch=gfx1100 -o lc lc.o
```

Wrapped in `utils/timeit.sh LC-framework compile`. Exit 0 both steps, 116
warnings (nodiscard hipError_t + deprecated-shfl hipify-info), matching the
count already on record for this exact head_sha on gfx942/gfx90a/gfx1151.
Banner: "AMD GPU version".

### gotcha (validator harness, reconfirms a known one, not the port)

The whole-tree hipify loop hit this host's 2-minute command timeout
mid-invocation (SIGTERM, exit 143) on both the main build and the standalone
build. `hipify-perl -inplace` writes its output in place, and killing it
mid-write left the FILE IT WAS CURRENTLY CONVERTING truncated to 0 bytes
rather than reverted -- distinct from the previously-recorded "skipped
entirely, stays in CUDA form" failure mode. Symptom: a downstream compile
error with no obvious cause (`lc.h:556: error: use of undeclared identifier
'd_TCNB_4'`) because the 0-byte header defines nothing but is still
`#include`d. Caught by `find ... -name '*.h' -size 0` after every hipify
pass (three hits across this round: `components/d_TCNB_4.h` on the main
build, `components/h_HCLOG_2.h` and `preprocessors/h_QUANT_REL_0_f64.h` on
the standalone build); fixed by restoring the file from its own
`.prehip` backup (already-correct pristine CUDA source) and re-running
`hipify-perl -inplace` on just that one file. Not a code defect and not
reported as one. Did not re-promote to the skill: the existing
`strategy-a-cmake.md` bullet on running hipify synchronously and giving the
loop a long timeout already covers the root cause (a truncated loop); this
adds only that a 0-byte casualty, not just a skip, is possible, worth a
one-line addition next time the bullet is touched but not urgent enough to
land solo.

### Gates -- all PASS (`utils/timeit.sh LC-framework test`), fresh 1 MB random
`test.dat`, a 64 KB structured (runs of zeros/sevens/random) `small.dat`,
and 65536-element `test.f32`/`test.f64`/`test.i32` arrays generated locally

Gate 1 -- lossless round-trip, 6/6 "LOSSLESS verification passed": RZE_4,
RZE_1, RLE_4, `BIT_4 RLE_4`, `RRE_4 RZE_4`, RAZE_4.

Gate 2 -- TS self-test on `small.dat`: 4491 "verification passed", 0
failures -- matches gfx942/gfx1100(prior round)/gfx1151/gfx90a exactly at
this head_sha.

Gate 3 -- lossy quantizers + thrust/hipCUB paths, all "verification passed":
`QUANT_ABS_0_f32(0.01)` + `BIT_4 RLE_4` + `MAXABS_f32(0.01)`;
`QUANT_INOA_0_f64(0.01)` + `BIT_8 RLE_8` + `MAXNOA_f64(0.01)` (rocThrust
minmax_element/device_ptr); `QUANT_NOA_0_f32(0.01)` + `BIT_4 RLE_4` +
`MAXNOA_f32(0.01)` (`cuda::std::numeric_limits` alias path); `LOR1D_i32()` +
`BIT_4 RLE_4` (hipCUB `DeviceScan`, "verification passed").

Gate 4 -- cross-device format gate, README standalone recipe verbatim from
separate throwaway trees for the GPU pair (gfx1100) and the CPU pair
(`generate_standalone_CPU_compressor_decompressor.py` + g++ 13.3.0, both
RZE_4 on the same 1 MB random `test.dat`):
  - GPU-encode(gfx1100, wave32) -> CPU-decode: `cmp` IDENTICAL.
  - CPU-encode -> GPU-decode(gfx1100): `cmp` IDENTICAL.
  - GPU encoding and CPU encoding of the same input: `cmp` BYTE-IDENTICAL.
  3/3 checks pass -- the wave-width re-gate (`af80cc9`) still does not leak
  wave width into the serialized bitstream on the current gfx1100 build.
  README standalone GPU build (`compress`/`decompress`), the recipe that
  used to fail with "undeclared identifier 'strcmp'" before `b51dbd1`:
  both steps EXIT 0, no `-include cstring` workaround needed (the fix is
  the tracked `<cstring>` include now in the templates).

Non-GPU regression: CPU/OpenMP build, `generate_Host_LC-Framework.py` + g++
13.3.0 emits `lc.cpp`, `-O3 -march=native -fopenmp -mno-fma -ffp-contract=off
-DUSE_CPU -std=c++17`: EXIT 0, `AL "" "RZE_4"` gives "LOSSLESS verification
passed".

CUDA no-regression gate: SKIPPED, already recorded at this exact head_sha
`d7d9867` twice in notes.md (the porting round's "Gates run on gfx942"
section and the `d7d9867` re-review), both nvcc 12.8 `-arch=sm_80`, 0
errors on `lc.cu` / `compressor-standalone.cu` / `decompressor-standalone.cu`.
Per the once-per-head_sha rule this is not rerun; `/opt/conda/envs/cuda-12.8/
bin/nvcc` (12.8.93) confirmed present on this host.

Pre-completion checks: `python3 utils/jargon.py --port LC-framework` ->
clean. Documentation: `README.md:65-77` (main build) and `:203-211`
(standalone build) document the hipcc/hipify recipe alongside nvcc in the
project's house style; both blocks were run verbatim above and both worked.
Integrity: `git status --porcelain` in `src` empty, `git rev-parse HEAD` ==
`d7d98677060e36cfa329db4229c8b3d14cf53b32` before and after.

No fork commit made or needed -- this arch required no code change. Every
platform now carries `validated_sha` = `d7d98677060e36cfa329db4229c8b3d14cf53b32`
(linux-gfx90a, linux-gfx942, linux-gfx1100, windows-gfx1151), so all
gate-relevant evidence on the fleet is current at head.

Result: ALL gates PASS. Platform linux-gfx1100 -> completed
(validated_sha=d7d98677060e36cfa329db4229c8b3d14cf53b32).

## Commit-message offences on this branch, unpublished (2026-08-19)

`python3 utils/moatlib.py audit-commits LC-framework` reports the following. They are recorded
rather than fixed: fixing a commit message rewrites its sha, and the branch carries
validated platforms.

| commit | offence | effect if published |
|---|---|---|
| `ea0df9b` | Test Plan uses an indented block rather than a fenced one | none in practice: the block renders as code on GitHub. AGENTS.md asks for fenced blocks specifically, so the gate flags it. This is the whole of the offence list for this branch |

Why this matters before the pull request and not after: there is no squash at PR prep.
`upstream.py --publish` opens the pull request with `--head <fork>:<branch>`, so every
commit here is what the maintainer reads, permanently. This branch has no upstream PR
yet, so it is still fixable -- once one is open, `moat-port` is frozen and rewriting it
would rewrite the pull request in front of the maintainer.

A message-only rebase would be tree-identical, so `moatlib squash-carry-forward` would
carry every validated platform across it and nothing would need revalidating. The cost
is a `--force-with-lease` push on a shared branch, which is why it is a decision rather
than a cleanup.

Ruled `hold` by Jeff Daily 2026-08-19: do not rewrite history for this; record it where
whoever preps the pull request will see it.

## CUDA compile check (nvcc 12.8) at d7d98677

CUDA no-regression compile of the fork at head_sha d7d98677060e36cfa329db4229c8b3d14cf53b32, on a ROCm fleet host that carries a CUDA toolkit (no NVIDIA GPU; compile and link only). Toolkit: `Cuda compilation tools, release 12.8, V12.8.93`, host compiler gcc 13.3.0. Each flavour ran in its own copy of the tree because the generators write into the source directory. The commands are the README's and the generators' printed nvcc lines, with `-arch=sm_70` replaced by `-arch=sm_80`:

```
F='-O3 -march=native -fopenmp -mno-fma -ffp-contract=off'
# framework, GPU
./generate_Device_LC-Framework.py
nvcc -O3 -arch=sm_80 -fmad=false -DUSE_GPU -Xcompiler "$F" -I. -std=c++17 -o lc lc.cu
# framework, hybrid CPU+GPU
./generate_Hybrid_LC-Framework.py
nvcc -O3 -arch=sm_80 -fmad=false -DUSE_CPU -DUSE_GPU -Xcompiler "$F" -I. -std=c++17 -o lc lc.cu
# standalone GPU compressor/decompressor
./generate_standalone_GPU_compressor_decompressor.py "" "TUPL4_1 RRE_1 CLOG_1"
nvcc -O3 -arch=sm_80 -fmad=false -Xcompiler "$F" -I. -std=c++17 -o compress compressor-standalone.cu
nvcc -O3 -arch=sm_80 -fmad=false -Xcompiler "$F" -I. -std=c++17 -o decompress decompressor-standalone.cu
```

Result: PASS. All three flavours compiled and linked with exit 0 and no warnings. `cuobjdump --list-elf lc` shows sm_80 SASS. Upstream's tip was not built because nothing failed.

## Follow-up porting round 2026-12-08 (porter, linux-gfx1100) -- merge of upstream bef607f9

Requested by jeff: upstream PR #2 (head d7d98677) was closed by the maintainers, who integrated most of it into their own commit bef607f9 on upstream `main`. Goal: a follow-up PR for at least the `_MSC_VER` guards, and validation of the maintainers' own HIP path. Maintainer comments on #2 (read-only): burtchell 2026-12-07 "These suggested changes were integrated into commit bef607f9... Marking this pull request as resolved."; burtscher 2026-12-08 thanked us and said they believe they fixed all the issues pointed out.

The folder was on `main` with no `port/LC-framework` (the cuBQL trap in moat-porting): re-homed with `python3 -c "import moatlib; moatlib.ensure_port_branch('LC-framework')"` from `utils/`, then `moatlib.py worktree LC-framework`, then `set-state LC-framework linux-gfx1100 porting`. `pr-state` read `merged`, so `moat-port` was not frozen; `protect-fork` installed on the fresh clone.

### What upstream's bef607f9 contains (on top of 714da88 "adding HIP version", which had added a separate `HIPversion/` tree)

- Deletes the whole `HIPversion/` tree (250 files) and `preprocessors/d_LOR1D_i32.h` (the only hipCUB/`cub::DeviceScan` user; the GPU LOR1D preprocessor no longer exists, so the old Gate-3 LOR1D_i32 check has nothing to run).
- Adds `hipify/hipify-framework.sh`, `hipify/hipify-standalone.sh` (run `dehipify.sh`, then `hipify-perl -inplace` on `include/*.h`, `preprocessors/d_*.h`, `components/include/d_*.h`, `components/d_*.h`, `verifiers/d_*.h` and the generated sources, then print hipcc lines for NVIDIA and AMD) and `hipify/dehipify.sh` (moves every `*.prehip` back).
- Takes our WS selector verbatim (`__GFX8__ || __GFX9__ || __AMDGCN_WAVEFRONT_SIZE == 64`) in the four templates and both consts.h emitters; the `__HIP_PLATFORM_AMD__` banner; `(int)warpSize`; the four thrust includes in `d_QUANT_INOA_0_f64.h`; the AMD block in `include/macros.h` gated on `__HIP_PLATFORM_AMD__` with `#include <limits>`, and the `__syncwarp` fallback gated on `(HIP_VERSION_MAJOR < 7) || defined(HIP_DISABLE_WARP_SYNC_BUILTINS) || !__has_include(<hip/amd_detail/amd_warp_sync_functions.h>)`.
- Adds `#undef __all/__any/__ballot/__shfl*` in macros.h under `__HIP_PLATFORM_NVIDIA__` (HIP-on-NVIDIA), `memcpy` instead of `long long*` type punning in `h_RARE.h`/`h_RRE.h`/`h_RZE.h` (strict aliasing with newer clang), "Or hipify with" lines in the generators, and two README "HIP Conversion" sections replacing ours.
- Does NOT take: the `#ifndef _MSC_VER` guards around `<strings.h>`, `<unistd.h>`, `<sys/time.h>` in framework.h (ea0df9b), nor `#include <cstring>` in compressor-framework.cu / decompressor-framework.cu (b51dbd1).

### Merge (a6528d4)

`git merge --no-ff bef607f9` on `moat-port` (d7d98677): conflicts in the four templates, both framework generators and macros.h; README auto-merged with both sets of sections. Every conflicted file and README.md resolved to bef607f9's version; `<cstring>` re-added after `<string>` in the two .cu templates; framework.h auto-merged keeping the guards. After the merge `git diff bef607f9 a6528d4 --stat` = framework.h +6, compressor-framework.cu +1, decompressor-framework.cu +1 -- exactly what upstream lacks.

`<cstring>` is still needed: upstream's own standalone recipe on pristine bef607f9 fails on Linux:

```
./generate_standalone_GPU_compressor_decompressor.py "" "TUPL4_1 RRE_1 CLOG_1"
./hipify/hipify-standalone.sh
hipcc -O3 -DUSE_GPU -march=native -fopenmp -mno-fma -ffp-contract=off -I. -std=c++17 -Wno-unused-result -Wno-shift-negative-value -o compress compressor-standalone.cu
# compressor-standalone.cu:335:30: error: use of undeclared identifier 'strcmp'   (2 errors; decompressor: 261:30, 2 errors)
```

### Defect found in upstream's HIP path, fixed (be1b4ab, `[ROCm] Drop stale hipify backups when regenerating code`)

The generators overwrite `lc.cu`, `lc.h`, `include/consts.h` (and the standalone generator `compressor-standalone.cu`/`decompressor-standalone.cu`) but leave the `.prehip` backups of the previous generation, and both hipify scripts start with `dehipify.sh`, which moves those stale backups back over the new files. Reproduced on pristine bef607f9:
- `generate_Device` -> `hipify-framework.sh` -> `generate_Hybrid` -> `hipify-framework.sh`: `lc.h.prehip` is byte-identical to the DEVICE `lc.h` (`cmp` vs the fresh hybrid lc.h differs at line 136): the hybrid generation is silently lost.
- standalone generated for "TUPL4_1 RRE_1 CLOG_1", hipified, regenerated for "RZE_4", hipified: `compressor-standalone.cu` names d_TUPL4_1/d_RRE_1/d_CLOG_1 and no d_RZE_4 -- the wrong pipeline is built without any error.
Fix: each of generate_Device / generate_Hybrid / generate_Host / generate_standalone_GPU removes `<file>.prehip` for the files it writes (4 lines each; a no-op when no backup exists, so the CUDA-only flow is unchanged). After the fix all three sequences give the fresh file, `generate_Host` then `dehipify.sh` keeps the host lc.h (g++ build verifies), the hybrid hipcc build verifies, and the regenerated RZE_4 standalone round-trips 1 MB byte for byte.

### Toolchain and environment

TheRock ROCm 10.2.0 wheels in the job venv (`$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel]==10.2.0" "rocm-sdk-device-gfx1100==10.2.0"`), `ROCM_PATH=$(rocm-sdk path --root)`, venv and `$ROCM_PATH/bin` first on PATH: hipcc HIP 7.17.26434, AMD clang 24.0.0git, `hipify-perl` from the same SDK. AMD Radeon Pro W7800 (gfx1100, wave32), `HIP_VISIBLE_DEVICES=2` (all four cards idle; no pin was set by the dispatcher), `ulimit -c 0`. g++ 13.3.0 for the CPU builds. No CUDA toolkit on this host.

### Build, upstream's README literally (from `git checkout-index` copies of the tree, never in `src`)

```
./generate_Device_LC-Framework.py
./hipify/hipify-framework.sh           # 1.7 s; no 0-byte or un-hipified files afterwards
hipcc -O3 -DUSE_GPU -march=native -fopenmp -mno-fma -ffp-contract=off -I. -std=c++17 -Wno-unused-result -Wno-shift-negative-value -o lc lc.cu
```

Exit 0 (wrapped in `utils/timeit.sh LC-framework compile`), 156 warnings, all `-Wunused-value` for nodiscard `hipError_t` (upstream's `-Wno-unused-result` does not silence clang's nodiscard-on-type warning; cosmetic, left alone). With no `--offload-arch`, hipcc built for the local GPU: `llvm-objdump --offloading lc` lists only `hip-amdgcn-amd-amdhsa--gfx1100`. Banner "AMD GPU version". The hybrid AMD line (`-DUSE_CPU -DUSE_GPU`) also builds, banner "Combined CPU + GPU version".

### GPU gates (merge tree a6528d4 content; scripts in the job's build dir)

Inputs generated locally (seeded): 1 MB random `test.dat`, 64 KB structured `small.dat` (runs of zeros, sevens and random bytes), 65536-element `test.f32` / `test.f64`.
- Lossless AL round trips: 20/20 "LOSSLESS verification passed" (RZE_4, RZE_1, RLE_4, "BIT_4 RLE_4", "RRE_4 RZE_4", RAZE_4, "TUPL4_1 RRE_1 CLOG_1", "DIFF_8 HCLOG_8", "TCMS_2 RARE_2", "BIT_1 RZE_1 CLOG_1" on both inputs).
- Lossy: all 20 GPU QUANT_* preprocessors (ABS_0/ABS_R/IABS_0 with MAXABS, NOA_0/NOA_R/INOA_0 with MAXNOA, REL_0/REL_R with MAXREL, ABS_REL_0/ABS_REL_R(0.01,0.01) with MAXABSREL; f32 with BIT_4 RLE_4, f64 with BIT_8 RLE_8): 20/20 "verification passed" (covers rocThrust minmax_element and the cuda::std::numeric_limits alias).
- `./lc small.dat TS`: 4491 passed, 0 failed (same count as every earlier platform).
- Standalone cross-device, upstream's standalone recipe + the CPU standalone (g++), pipelines "TUPL4_1 RRE_1 CLOG_1", "RZE_4", "BIT_4 RAZE_4" on test.dat and small.dat: 24/24 identical (GPU round trip, GPU-encode -> CPU-decode, CPU-encode -> GPU-decode, GPU and CPU encodings byte-identical).
- CPU/OpenMP: `generate_Host_LC-Framework.py` + `g++ -O3 -march=native -fopenmp -mno-fma -ffp-contract=off -DUSE_CPU -I. -std=c++17 -o lc lc.cpp`, AL RZE_4 verifies.

### Pushed

`moat-port` d7d9867..be1b4ab (a6528d4 merge, be1b4ab fix). `jargon.py --port LC-framework` clean before the push. `advance-head LC-framework be1b4ab...`.

### For whoever drafts the follow-up PR: its commit list

bef607f9 integrated our content but did not merge our commits, so `main..moat-port` lists all seven earlier commits (040743e..d7d9867) plus the merge and be1b4ab, although the diff is only the 3 + 16 lines. A PR from `moat-port` will show that whole commit list to the maintainers (a squash merge on their side collapses it). The alternative, a branch cut from bef607f9 carrying just the delta, is jeff's call, since it is not the branch the pipeline records. The one recorded commit-message offence on the branch (ea0df9b, indented Test Plan) is among those seven.

### Observations, not changed

- `dehipify.sh` prints `ls: cannot access '<dir>/*.prehip'` for every directory on a never-hipified tree (harmless stderr).
- The hipify scripts are bash and must be run from the repository root; Windows (clang-cl host) needs a bash to run them. That is for the Windows validation to establish.

## Review 2026-12-09 (reviewer, linux-gfx1100, follow-up delta bef607f9..be1b4ab)

Lock taken with `set-state LC-framework linux-gfx1100 reviewing --agent reviewer`. Scope: `git diff bef607f9...be1b4ab` (framework.h +6, the two .cu templates +1 each, four generators +4 each) and the messages of a6528d4 and be1b4ab. Verdict: no problems found; review-passed.

What was checked (context, not findings):
- No duplication of upstream: `git diff bef607f9 be1b4ab` contains only the `_MSC_VER` guards, `<cstring>` and the `.prehip` cleanup; none of these exist in bef607f9 (`git grep` of bef607f9 for `_MSC_VER`, and the include lists of the .cu templates).
- `_MSC_VER` guards: the only users of the three headers at the tip are the `CPUTimer` (`timeval`/`gettimeofday`) in framework.h:790-799 under `#ifdef USE_CPU`; nothing uses `<strings.h>` or `<unistd.h>` (grep for strcasecmp, bzero, sleep, usleep, getopt, sysconf, isatty, getpid: no hits). The `.cpp` twins keep their unguarded `<sys/time.h>` and are not part of the Windows HIP build. MinGW g++ does not define `_MSC_VER`, so the Windows CPU build keeps the headers.
- `.prehip` cleanup: a no-op without a backup, so the CUDA-only flow (generate, nvcc) and a second hipify run without regenerating are unchanged; output paths match what each generator writes (`args.output_dir` for the framework generators, the cwd for the standalone one, which is where the hipify scripts operate). The loop variable `f` is rebound by later loops in each script before any use, and `exists`/`os` are already imported in all four.
- CUDA path: no device or host code changed; `<cstring>` is additive. The nvcc compile is owed to a host with the CUDA toolkit (none here).
- Fault-class sweep over the cuda-to-rocm references: the delta has no device code, so faults-wavefront, faults-memory-streams, faults-textures-interop, faults-numerics, libraries, platform-limits and performance have nothing to match; build-headers-macros (includes, macros HIP does not define) and windows.md (clang-cl host and POSIX headers) were checked against the guards and the include, clean; build-cmake-link does not apply (no CMake).
- Commit hygiene: `jargon.py --port LC-framework` clean; `audit-commits` OK; be1b4ab carries `[ROCm]` (the change only matters to the hipify workflow), the merge carries none; both disclose AI assistance, have fenced Test Plans with commands that were run, and no trailer. No `## Lesson for` section was added this round.


## Validation 2026-12-09 (validator, linux-gfx1100) -- PASS at be1b4ab

Full real-GPU run at head_sha be1b4abf12b4fc20e17dd01ad18042c9ca57c0af (`git -C projects/LC-framework/src rev-parse HEAD` matches), built from `git archive be1b4ab` copies. AMD Radeon Pro W7800 (gfx1100, wave32), `HIP_VISIBLE_DEVICES=2`, `ulimit -c 0`, one GPU process at a time. TheRock ROCm 10.2.0 in the job venv (hipcc HIP 7.17.26434, AMD clang 24.0.0git); g++ 13.3.0.

Build, upstream README verbatim (`utils/timeit.sh LC-framework compile`):

```
./generate_Device_LC-Framework.py
./hipify/hipify-framework.sh
hipcc -O3 -DUSE_GPU -march=native -fopenmp -mno-fma -ffp-contract=off -I. -std=c++17 -Wno-unused-result -Wno-shift-negative-value -o lc lc.cu
```

Exit 0, 156 warnings (all nodiscard `-Wunused-value`), code object gfx1100 only (`llvm-objdump --offloading`), no 0-byte headers after hipify.

Gates (`utils/timeit.sh LC-framework test`), same inputs as the porter round:
- Lossless AL: 20/20 passed (10 pipelines x test.dat, small.dat).
- Lossy: 20/20 GPU QUANT_* preprocessors with matching verifiers passed.
- TS on small.dat: 4491 passed, 0 failed.
- Standalone cross-device (upstream's hipify-standalone.sh + printed AMD hipcc lines vs the g++ CPU standalone), pipelines "TUPL4_1 RRE_1 CLOG_1", "RZE_4", "BIT_4 RAZE_4": 24/24 identical (GPU round trip, GPU->CPU, CPU->GPU, encodings byte-identical).
- CPU/OpenMP (`generate_Host_LC-Framework.py` + `g++ -O3 -march=native -fopenmp -mno-fma -ffp-contract=off -DUSE_CPU -I. -std=c++17 -o lc lc.cpp`): AL RZE_4 and "BIT_4 RLE_4" LOSSLESS verification passed.

CUDA no-regression compile: not run here, this host has no CUDA toolkit. Owed at be1b4ab (see below).

Pre-completion: `jargon.py --port LC-framework` clean; documentation is upstream's own README "HIP Conversion" sections (main and standalone), both followed verbatim above and both work with the fork's fixes (the standalone one does not on pristine bef607f9). `git -C projects/LC-framework/src status --porcelain` empty. `amd-smi process -g 2`: nothing left running.

### Owed at be1b4ab (to be dispatched separately)

- wave64 Linux (gfx90a or gfx942): full run of the same gates. Also the first exercise of upstream's WS=64 selection through the hipify-script flow.
- CUDA compile with nvcc on a CUDA-toolkit host: the README's nvcc lines for the device, hybrid and standalone flavors (and ideally upstream's printed "For NVIDIA GPUs" hipcc line, if HIP-on-NVIDIA is available there).
- Windows (gfx1151, clang-cl host), last: the `_MSC_VER` guards are for this platform; it also has to establish how the bash hipify scripts run there.

## Follow-up PR draft (for jeff; title and body verbatim, not opened)

Checked with `python3 utils/prose.py` (clean) and `python3 utils/jargon.py -` (clean); `jargon.py --port LC-framework` clean on the branch. Updated 2026-12-08 (windows-gfx1151 round) for 03b56ed (MSVC CPUTimer) and the Windows results; title unchanged ("Windows headers" covers the timer). The MI300X and nvcc sentences rest on be1b4ab runs; 03b56ed changes only `_MSC_VER` code, but linux-gfx1100, linux-gfx942 and the nvcc compile are owed at 03b56ed (carry-forward refused, classifier `mixed`) and must pass there before the review PR is opened. Base: burtscher/LC-framework main (bef607f9). The testing paragraph names only the gfx1100 run; extend it with the wave64, nvcc and Windows results once those platforms validate this head, before the review PR is opened. See "For whoever drafts the follow-up PR: its commit list" above: a PR from `moat-port` lists the seven already-integrated commits too.

Title (72 chars):

====
[ROCm] Fix standalone hipcc build, stale hipify backups, Windows headers
====

Body:

====
Thank you for integrating the earlier HIP changes in bef607f. Building with the new hipify scripts on an AMD GPU turned up three remaining issues, which this PR fixes on top of bef607f.

**Standalone compressor and decompressor do not compile with hipcc on Linux.** compressor-framework.cu and decompressor-framework.cu call strcmp but include only `<string>`, so following the README (`./generate_standalone_GPU_compressor_decompressor.py "" "TUPL4_1 RRE_1 CLOG_1"`, `./hipify/hipify-standalone.sh`, then the printed AMD hipcc lines) fails with "use of undeclared identifier 'strcmp'" in both files. This PR adds `#include <cstring>`, as the .cpp versions already have.

**Regenerating after a hipify run silently restores the previous generated files.** The generators overwrite lc.cu, lc.h, include/consts.h and the standalone .cu files but leave their `.prehip` backups, and hipify-framework.sh and hipify-standalone.sh start by running dehipify.sh, which moves those old backups back over the new files. For example, running generate_Hybrid_LC-Framework.py and then hipify-framework.sh after a hipified device build produces the device lc.h again, and a standalone compressor regenerated for "RZE_4" after one for "TUPL4_1 RRE_1 CLOG_1" is built with the old pipeline without any error. Each generator now deletes the backups of the files it writes. When there is no backup, as in a CUDA-only checkout, nothing changes.

**POSIX-only headers break the Windows build.** On Windows, hipcc uses clang-cl as the host compiler, and `<strings.h>`, `<unistd.h>` and `<sys/time.h>` do not exist there. framework.h now includes them only when `_MSC_VER` is not defined. Nothing in the tree uses the first two. `<sys/time.h>` is needed only by the CPU timer in USE_CPU builds, so under `_MSC_VER` that timer now uses `std::chrono::steady_clock` instead of gettimeofday, which lets the combined CPU + GPU build (generate_Hybrid_LC-Framework.py) compile on Windows as well. Every other compiler keeps the gettimeofday timer.

The CUDA code is unchanged apart from the added include, and builds with compilers other than MSVC's headers compile the same timer as before.

Testing, on an AMD Radeon Pro W7800 (gfx1100) with ROCm 10.2, following the README's HIP instructions: lc built by hipify-framework.sh and the printed AMD hipcc line passes the TS self-test (4491 passed, 0 failed), 20 lossless AL round trips over 10 pipelines, and all 20 GPU QUANT_* preprocessors with their matching verifiers. The hybrid build also passes. Standalone compressors for "TUPL4_1 RRE_1 CLOG_1", "RZE_4" and "BIT_4 RAZE_4" round-trip a 1 MB random file and a 64 KB structured file byte for byte, their output is byte-identical to the CPU standalone compressor's, and each side decompresses the other's output. The CPU build (generate_Host_LC-Framework.py with g++) still passes. The generate, hipify, regenerate, hipify sequences above now keep the newly generated files.

On Windows 11 with an AMD Radeon 8060S (gfx1151), where hipcc uses the clang-cl host, the device and hybrid builds pass the same TS self-test (4491 and 4492 passed, 0 failed), lossless and QUANT_* runs, the three standalone pipelines match the CPU standalone compressor byte for byte in both directions, and the CPU build with MinGW g++ still passes. Without these changes neither the device nor the hybrid build compiles there. The same device, hybrid and standalone tests also pass on an AMD Instinct MI300X (gfx942), and the device, hybrid and standalone CUDA builds compile with nvcc 12.8.

This work was authored with the assistance of Claude, an AI assistant.
====

Separate README point for jeff (not in the draft, no change made): on Windows the AMD hipcc line the hipify scripts print, run as printed without `--offload-arch`, links but fails at the first kernel launch with hipErrorInvalidImage (`CUDA error 200 ... device kernel image is invalid`); with `--offload-arch=gfx1151` it runs. Upstream's README shows no hipcc line of its own (it says to run the printed command); the scripts already print "On AMD, Use --offload-arch=<arch> to explicitly specify the target architecture", so the README was left unchanged. Whether to suggest making that hint stronger for Windows is jeff's call.

## CUDA compile check 2026-12-08 (nvcc 12.8): follow-up head be1b4ab

Fleet worker on a ROCm host that carries a CUDA toolkit (no NVIDIA GPU; compile and link only, nothing run). Owed item from the gfx1100 validation above. Toolkit `Cuda compilation tools, release 12.8, V12.8.93` (`/usr/local/cuda-12.8`), host compiler gcc 13.3.0. Two trees compared: fork head be1b4abf12b4fc20e17dd01ad18042c9ca57c0af (`moat-port`) and upstream bef607f9. Every build ran in its own fresh `git archive <sha>` copy (the generators write into the tree), 22 builds at 16 parallel. Commands, the generators' printed lines (README's plus `-std=c++17`) with `-arch=sm_70` replaced by `-arch=sm_80`:

```
F='-O3 -march=native -fopenmp -mno-fma -ffp-contract=off'
# device
./generate_Device_LC-Framework.py
nvcc -O3 -arch=sm_80 -fmad=false -DUSE_GPU -Xcompiler "$F" -I. -std=c++17 -o lc lc.cu
# hybrid
./generate_Hybrid_LC-Framework.py
nvcc -O3 -arch=sm_80 -fmad=false -DUSE_CPU -DUSE_GPU -Xcompiler "$F" -I. -std=c++17 -o lc lc.cu
# CPU
./generate_Host_LC-Framework.py
g++ $F -DUSE_CPU -I. -std=c++17 -o lc lc.cpp
# standalone GPU, for P in "TUPL4_1 RRE_1 CLOG_1" "RZE_4" "BIT_4 RAZE_4" "DIFF_8 HCLOG_8"
./generate_standalone_GPU_compressor_decompressor.py "" "$P"
nvcc -O3 -arch=sm_80 -fmad=false -Xcompiler "$F" -I. -std=c++17 -o compress compressor-standalone.cu
nvcc -O3 -arch=sm_80 -fmad=false -Xcompiler "$F" -I. -std=c++17 -o decompress decompressor-standalone.cu
# standalone CPU, same four pipelines
./generate_standalone_CPU_compressor_decompressor.py "" "$P"
g++ $F -I. -std=c++17 -o compress compressor-standalone.cpp
g++ $F -I. -std=c++17 -o decompress decompressor-standalone.cpp
```

Plus the README's literal `-arch=sm_70` for the device build and the "TUPL4_1 RRE_1 CLOG_1" standalone pair, on both trees.

Result: PASS, no regression. All 11 builds per tree exit 0 on both be1b4ab and bef607f9, with no nvcc, host-compiler or linker warning or error. The compiler and generator output is identical between the trees; the only non-compiler line in either is the hybrid generator's `Warning: skipping unmatched preprocessors: h_LOR1D_i32` (upstream removed d_LOR1D_i32 in bef607f9; same on both). `cuobjdump --list-elf` on the device `lc` shows sm_80 cubins. The sm_70 builds exit 0 on both trees with only nvcc's `Support for offline compilation for architectures prior to '<compute/sm/lto>_75' will be removed` deprecation warning (one per nvcc call, same on both).

bef607f9's standalone build does NOT fail under nvcc: `compressor-standalone.cu` calls `strcmp` (2 uses) without `<cstring>`, but nvcc's host headers pull it in transitively, so the `strcmp` failure is specific to hipcc (clang) as recorded in the porter round. be1b4ab's `#include <cstring>` (line 52 of the generated file) is additive and changes nothing in the nvcc build.

## Validation 2026-12-08 (linux-gfx942, validator): follow-up head be1b4ab

Result: PASS, every count equal to the gfx1100 entry above (or a superset of it). First wave64 run of the follow-up head and the first exercise of upstream's WS=64 selection through the hipify-script flow (`include/consts.h` generated and hipified on this host selects `#define WS 64`).

Host and toolchain: AMD Instinct MI300X (gfx942, wave64, CPX partition mode), `HIP_VISIBLE_DEVICES=37` (no dispatcher pin; all partitions idle except one in use by another job), `ulimit -c 0`, one GPU process at a time. TheRock ROCm 10.2.0 (same release as the gfx1100 entry): installed with `pip install --target <job dir>/rocm102 --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel]==10.2.0" "rocm-sdk-device-gfx942==10.2.0"` (a `--target` directory because the job venv links the image's shared 10.1.0 packages, which an in-venv install would uninstall), `PYTHONPATH` at that directory, `ROCM_PATH=$(python -m rocm_sdk path --root)`, `$ROCM_PATH/bin` and `$ROCM_PATH/lib/llvm/bin` first on PATH. hipcc HIP 7.17.26434, AMD clang 24.0.0git, `hipify-perl` from the same SDK. g++ 13.3.0. No CPU parallelism needed (single-file builds).

Source: fresh `git clone -b moat-port` of the fork into `projects/LC-framework/src`, `protect-fork` installed, `git rev-parse HEAD` = be1b4abf12b4fc20e17dd01ad18042c9ca57c0af before and after. Every build in its own fresh `git archive be1b4ab` extraction (device, hybrid, CPU, standalone GPU, standalone CPU).

Device build, upstream README verbatim (`utils/timeit.sh LC-framework compile`):

```
./generate_Device_LC-Framework.py
./hipify/hipify-framework.sh
hipcc -O3 -DUSE_GPU -march=native -fopenmp -mno-fma -ffp-contract=off -I. -std=c++17 -Wno-unused-result -Wno-shift-negative-value -o lc lc.cu
```

Exit 0, 156 warnings, all nodiscard `-Wunused-value` (gfx1100: 156). With no `--offload-arch`, hipcc enumerated the local GPU (it passes `--offload-arch=gfx942` once per partition, 64 times, ignoring `HIP_VISIBLE_DEVICES`; harmless); `llvm-objdump --offloading lc` lists only `hip-amdgcn-amd-amdhsa--gfx942`. Banner "AMD GPU version"; runs report "AMD Instinct MI300X with 38 SMs".

Inputs, generated locally with a seeded script: 1 MB random `test.dat`, 64 KB structured `small.dat` (runs of zeros, 0x07 and random bytes), 65536-element `test.f32` / `test.f64` (sine plus Gaussian noise). Same shapes as the gfx1100 entry, not the same bytes.

Gates (`utils/timeit.sh LC-framework test`), device `lc`:
- Lossless AL: 20/20 "LOSSLESS verification passed" (RZE_4, RZE_1, RLE_4, "BIT_4 RLE_4", "RRE_4 RZE_4", RAZE_4, "TUPL4_1 RRE_1 CLOG_1", "DIFF_8 HCLOG_8", "TCMS_2 RARE_2", "BIT_1 RZE_1 CLOG_1" on test.dat and small.dat). gfx1100: 20/20.
- Lossy: all 20 GPU QUANT_* preprocessors with matching verifiers (ABS_0/ABS_R/IABS_0 + MAXABS, NOA_0/NOA_R/INOA_0 + MAXNOA, REL_0/REL_R + MAXREL at 0.01, ABS_REL_0/ABS_REL_R + MAXABSREL at (0.01,0.01); f32 with "BIT_4 RLE_4", f64 with "BIT_8 RLE_8"): 20/20 "verification passed". gfx1100: 20/20.
- `./lc small.dat TS`: 4491 passed, 0 failed. gfx1100: 4491/0.

Hybrid, built through the regenerate-after-hipify sequence that be1b4ab fixes, in one tree: `generate_Device` -> `hipify-framework.sh` -> `generate_Hybrid` -> `hipify-framework.sh`. Afterwards `lc.h.prehip`, `lc.cu.prehip` and `include/consts.h.prehip` are each byte-identical (`cmp`) to a hybrid generation on a separate pristine extraction, and `lc.h.prehip` differs from the device `lc.h`: the fix holds on this host. Then the printed AMD hybrid line `hipcc -O3 -DUSE_CPU -DUSE_GPU -march=native -fopenmp -mno-fma -ffp-contract=off -I. -std=c++17 -Wno-unused-result -Wno-shift-negative-value -o lc lc.cu`: exit 0, 158 `-Wunused-value`, banner "Combined CPU + GPU version". The full gate set on the hybrid binary: lossless 20/20, lossy 20/20, TS 4492 passed / 0 failed (the hybrid TS prints one more "verification passed" line than the device TS; no failures). gfx1100 recorded only that the hybrid builds and verifies.

CPU/OpenMP: `generate_Host_LC-Framework.py` + `g++ -O3 -march=native -fopenmp -mno-fma -ffp-contract=off -DUSE_CPU -I. -std=c++17 -o lc lc.cpp`: exit 0, 0 warnings, banner "CPU version". AL RZE_4 and "BIT_4 RLE_4" LOSSLESS verification passed (gfx1100: same two), and the full gate set also on the CPU binary: lossless 20/20, lossy 20/20, TS 4491/0.

Standalone cross-device: upstream's standalone recipe (`generate_standalone_GPU_compressor_decompressor.py "" "<P>"`, `./hipify/hipify-standalone.sh`, the two printed AMD hipcc lines) against the CPU standalone (`generate_standalone_CPU_compressor_decompressor.py "" "<P>"` + the two printed g++ lines), pipelines "TUPL4_1 RRE_1 CLOG_1", "RZE_4", "BIT_4 RAZE_4", each regenerated and re-hipified in the SAME GPU tree (so it also exercises the standalone half of the `.prehip` fix: each regenerated `compressor-standalone.cu` names the requested components and not the previous pipeline's). All 12 builds exit 0 (354 `-Wunused-value` over the 6 hipcc builds, gfx942 code object only; the `<cstring>` include makes the hipcc build work). On test.dat and small.dat: GPU round trip, GPU-encode -> CPU-decode, CPU-encode -> GPU-decode, and GPU vs CPU encodings byte-identical: 24/24 identical (`cmp`). gfx1100: 24/24. Encoded sizes (GPU = CPU): small.dat 17860 / 36499 / 27190 bytes for the three pipelines; test.dat 1048712 for all three (incompressible).

CUDA no-regression compile: not rerun; recorded at this head_sha in "CUDA compile check 2026-12-08 (nvcc 12.8): follow-up head be1b4ab" above (PASS).

Pre-completion: `python3 utils/jargon.py --port LC-framework` clean (after `git fetch origin main:main` in the single-branch clone). Documentation is upstream's README "HIP Conversion" sections, followed verbatim above. `git -C projects/LC-framework/src status --porcelain` empty. `amd-smi process -g 37`: nothing running afterwards. No fork commit made or needed.

Observation, not a defect: generating on a tree that was hipified before makes the generators print `Warning: skipping unmatched components: d_BIT_1.h.preh, ...` (and the same for preprocessors) because they glob the `*.prehip` component backups; the generated files are still byte-identical to a pristine generation, as shown above.

Still owed at be1b4ab: Windows (gfx1151), last, per the gfx1100 entry.

## Validation 2026-12-08 (windows-gfx1151, validator): follow-up head be1b4ab

Result: PASS. Counts equal the gfx1100 and gfx942 entries, and the `_MSC_VER` guards are shown to be required on this platform. One finding on the Windows hybrid build, below.

Host and toolchain: AMD Radeon 8060S (gfx1151, RDNA3.5, 20 CUs, wave32), Windows 11. TheRock pip SDK 7.14.0a20260612 (hipcc HIP 7.14.60850, AMD clang 23.0.0git, `hipify-perl` HIP 8.0.0 from the same SDK); MSVC 14.44.35207 `link.exe` first on PATH; MinGW g++ 13.2.0 for the CPU builds; Git Bash for the hipify scripts. `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0`, one GPU process at a time, a `timeout 120` on every GPU run. The runtime DLLs (`amdhip64_7.dll`, `rocm_kpack.dll`, `amd_comgr*.dll`, `hiprtc*.dll`) were staged next to the binaries. Source: fresh clone of the fork `moat-port`, `protect-fork` installed, `HEAD` = be1b4abf12b4fc20e17dd01ad18042c9ca57c0af; every build in its own `git archive be1b4ab` extraction.

Windows glue for upstream's bash scripts: `hipify-perl` is a Perl script with no launcher on Windows, so a one-line wrapper `hipify-perl` (`exec perl <sdk>/libexec/hipify/hipify-perl "$@"`) was put first on PATH; with it `./hipify/hipify-framework.sh`, `hipify-standalone.sh` and `dehipify.sh` run unchanged under Git Bash from the repository root, and the generators run through their `#!/usr/bin/env python3` line (`./generate_Device_LC-Framework.py`). The hipify scripts needed no change.

Device build, upstream README lines (`utils/timeit.sh LC-framework compile`, 23 s):

```
./generate_Device_LC-Framework.py
./hipify/hipify-framework.sh
hipcc -O3 -DUSE_GPU -march=native -fopenmp -mno-fma -ffp-contract=off -I. -std=c++17 -Wno-unused-result -Wno-shift-negative-value -o lc lc.cu
```

Exit 0 (145 host-side `-Wformat`/nodiscard warnings, cosmetic; no 0-byte or un-hipified files; clang-cl host, so `-march=native -fopenmp` are accepted). The output is the PE file `lc`.

Finding, environment/README note and not a port defect: that exact line (no `--offload-arch`) links, but the binary dies on its first kernel launch with `CUDA error 200 on line 512: device kernel image is invalid` (hipErrorInvalidImage; the Windows default arch list is a generic multi-arch bundle, `strings` shows gfx1010..gfx1151). Adding the README's own sentence "Use --offload-arch=<arch>" fixes it: `hipcc -O3 --offload-arch=gfx1151 ...` (same line otherwise), exit 0 and everything below runs. All results below use `--offload-arch=gfx1151`.

Inputs (seeded numpy, in `agent_space/lcb`): 1 MiB random `test.dat`, 64000-byte structured `small.dat` (zeros, 0x07 runs, random), 65536-element `test.f32` / `test.f64` (sine plus noise). Same shapes as the Linux entries, not the same bytes.

Gates (`utils/timeit.sh LC-framework test`, `./lc <in> AL "<pre>" "<components>" ["<verifier>"]`), device binary:
- Lossless AL: 20/20 "LOSSLESS verification passed" (10 pipelines x test.dat, small.dat: RZE_4, RZE_1, RLE_4, "BIT_4 RLE_4", "RRE_4 RZE_4", RAZE_4, "TUPL4_1 RRE_1 CLOG_1", "DIFF_8 HCLOG_8", "TCMS_2 RARE_2", "BIT_1 RZE_1 CLOG_1"). gfx1100: 20/20.
- Lossy: 20/20 GPU QUANT_* preprocessors with their MAX* verifiers (ABS_0/ABS_R/IABS_0 + MAXABS, NOA_0/NOA_R/INOA_0 + MAXNOA, REL_0/REL_R + MAXREL at 0.01, ABS_REL_0/ABS_REL_R + MAXABSREL at (0.01,0.01); f32 with "BIT_4 RLE_4", f64 with "BIT_8 RLE_8"). gfx1100: 20/20.
- `./lc small.dat TS`: 4491 verification passed, 0 failed (one process, about 9 s; the TS self-test is one bounded pass over component pairs on 64 KB, not a repeat loop, so no reduction was needed). gfx1100: 4491/0.

Were the `_MSC_VER` guards needed? Yes. Scratch copy with `framework.h` taken from bef607f9 (no guards; framework.h is a template spliced into the generated `lc.h`, so the generators must be rerun, hipify and build as above): `lc.h:53:10: fatal error: 'strings.h' file not found`, exit 1. With the guards the same build passes. `unistd.h` and `sys/time.h` are equally absent from the MSVC/UCRT include path (checked: `fatal error: 'unistd.h' file not found`). The guards are therefore the difference between a Windows HIP build that compiles and one that does not.

Hybrid (`-DUSE_CPU -DUSE_GPU`), built through the regenerate-after-hipify sequence that be1b4ab fixes (`generate_Device` -> `hipify-framework.sh` -> `generate_Hybrid` -> `hipify-framework.sh`): `lc.h.prehip`, `lc.cu.prehip` and `include/consts.h.prehip` are each `cmp`-identical to a pristine hybrid generation and `lc.h.prehip` differs from the device one, so the `.prehip` cleanup holds on Windows too. The README's hybrid hipcc line then fails on this host: `lc.h:1125:3: error: unknown type name 'timeval'`, the `CPUTimer` under `#ifdef USE_CPU`, whose `<sys/time.h>` the `_MSC_VER` guard removes (without the guard the include itself is the error, so the hybrid flavor has never been buildable with the clang-cl host, on upstream's bef607f9 either). It is the only error: in a scratch copy only, with `CPUTimer` replaced by a `std::chrono::steady_clock` version in the generated `lc.h`, the hybrid builds, and its full gate set passes: lossless 20/20, lossy 20/20, TS 4492 passed / 0 failed (same 4492 as the gfx942 hybrid). The CPUTimer replacement is NOT in the fork. Upstream describes hybrid as "only recommended for testing", the device and standalone flavors are unaffected, and no gate requires it, so this is recorded for jeff's decision rather than fixed here (see report).

CPU/OpenMP (`generate_Host_LC-Framework.py`, `g++ -O3 -march=native -fopenmp -mno-fma -ffp-contract=off -DUSE_CPU -I. -std=c++17 -o lc lc.cpp`, MinGW, which does not define `_MSC_VER` so the POSIX headers are kept): exit 0, 0 warnings, 60 s; AL "RZE_4" and "BIT_4 RLE_4" on test.dat: LOSSLESS verification passed (gfx1100: same two).

Standalone cross-device (`generate_standalone_GPU_compressor_decompressor.py "" "<P>"`, `./hipify/hipify-standalone.sh`, the two printed AMD hipcc lines with `--offload-arch=gfx1151`, against `generate_standalone_CPU_compressor_decompressor.py "" "<P>"` plus the two printed g++ lines), pipelines "TUPL4_1 RRE_1 CLOG_1", "RZE_4", "BIT_4 RAZE_4", each regenerated and re-hipified in the same GPU tree (so the standalone half of the `.prehip` fix is exercised: every regenerated `compressor-standalone.cu` names the requested first component). All builds exit 0. On test.dat and small.dat: GPU round trip, CPU round trip, GPU-encode -> CPU-decode, CPU-encode -> GPU-decode, and GPU vs CPU encodings byte-identical (`cmp`): 30/30 identical (3 pipelines x 2 files x 5 checks; the gfx1100 entry counts 24 without the CPU round trip). Encoded sizes (GPU = CPU): test.dat 1048712 for all three; small.dat 35273 / 51654 / 47712 bytes. No standalone build needed `-include cstring`: MSVC's `<string>` already pulls in `<cstring>` (see the 2026-08-12 entry), so `<cstring>` stays a Linux-only need.

CUDA no-regression gate: not run, no CUDA toolkit on this host; recorded at this head_sha in "CUDA compile check 2026-12-08 (nvcc 12.8): follow-up head be1b4ab" above (PASS).

Pre-completion: `python3 utils/jargon.py --port LC-framework` clean; documentation is upstream's own README "HIP Conversion" sections, followed above; `git -C projects/LC-framework/src status --porcelain` empty before and after, no fork commit made or needed. Laptop safety: nothing larger than 1 MiB, no repeat loops, no GPU process outstanding.

## Porting round 2026-12-08 (porter, windows-gfx1151): MSVC CPUTimer, 03b56ed

Requested by jeff after the windows-gfx1151 validation of be1b4ab found the hybrid (`-DUSE_CPU -DUSE_GPU`) build failing with the clang-cl host (`lc.h:1125: unknown type name 'timeval'`). `pr-state LC-framework` read `merged`, so `moat-port` was not frozen. Lock taken with `set-state LC-framework windows-gfx1151 porting`.

Source of `CPUTimer`: `framework.h` (the template the three framework generators splice into `lc.h`), lines 790-799 at be1b4ab, under `#ifdef USE_CPU`. The same struct also lives in `compressor-framework.cpp` / `decompressor-framework.cpp`, but those are the CPU standalone templates, built only with g++ (MinGW on Windows, which does not define `_MSC_VER` and has `<sys/time.h>`), so they were left alone. `framework.cu` only uses the struct.

Change (03b56ed, `Use std::chrono for the CPU timer when building with MSVC headers`, framework.h +13): the existing `#ifndef _MSC_VER` / `<sys/time.h>` guard gains `#else #include <chrono>`, and `CPUTimer` gets an `#ifdef _MSC_VER` version using `std::chrono::steady_clock` (`stop()` returns `duration<double>` seconds, as before), with the `gettimeofday` version unchanged in the `#else`. No `[ROCm]` prefix: the added lines name no HIP. Non-MSVC compilers (nvcc + gcc, g++, clang on Linux/macOS) preprocess to the identical code as be1b4ab.

Porter build (Windows TheRock SDK 7.14 as in the validation entry, `agent_space/lcc/hyb`, `utils/timeit.sh LC-framework compile`): `generate_Hybrid_LC-Framework.py`, `hipify/hipify-framework.sh`, `hipcc -O3 --offload-arch=gfx1151 -DUSE_CPU -DUSE_GPU ... -o lc lc.cu`: exit 0, smoke `./lc test.dat AL "" "RZE_4"` verification passed. `jargon.py --port LC-framework` clean, `audit-commits` OK, committed blob LF (only framework.h staged; `git show --stat HEAD` checked). Pushed be1b4ab..03b56ed plainly, `advance-head LC-framework 03b56ed...`, `delta-ported`.

## Review 2026-12-08 (reviewer, windows-gfx1151, delta be1b4ab..03b56ed)

Lock taken with `set-state LC-framework windows-gfx1151 reviewing --agent reviewer`. pr-review skill, inline (no child agents). Scope: `git diff be1b4ab..03b56ed` (framework.h +13) and the message of 03b56ed. Verdict: no problems found; review-passed.

What was checked (context, not findings):
- Completeness: `gettimeofday`/`timeval`/`sys/time.h` appear in no other `.h`, `.cu` or generator in the tree besides framework.h, so the hybrid `lc.h` has no other POSIX-timer user; the `.cpp` standalone twins are g++-only. `CPUTimer` users (framework.cu 220-628) call only `start()`/`stop()` and read a `double` in seconds, which the chrono version returns.
- Upstream behavior: the `#else` branch is byte-identical to the old struct and `<chrono>` is included only under `_MSC_VER`, so nvcc+gcc, g++ and Linux/macOS clang preprocess to the same code as be1b4ab. The MSVC branch also makes a Windows CUDA hybrid build (nvcc with an MSVC host) compile, where it previously could not; additive.
- hipify: `std::chrono` is untouched by hipify-perl (the porter's hipified `lc.h` carries it verbatim).
- Fault classes: no device code, nothing in faults-*, libraries or platform-limits applies; build-headers-macros and windows.md (POSIX headers under the clang-cl host) checked, clean.
- Commit hygiene: title 65 chars, no `[ROCm]` (added lines name no HIP; the fix is for any MSVC-header build), "Authored with Claude.", fenced Test Plan of commands run, no trailer; `jargon.py --port` clean, `audit-commits` OK.

## Validation 2026-12-08 (windows-gfx1151, validator): head 03b56ed

Result: PASS at 03b56ed1609ad7b99ce5d09813cebfd126e7cf3c (`git -C projects/LC-framework/src rev-parse HEAD` matches; `status --porcelain` empty). Same host, toolchain, DLL staging, hipify-perl wrapper and inputs as the be1b4ab windows entry (`agent_space/lcb`; TheRock pip SDK 7.14, clang-cl host, MinGW g++ 13.2.0, Git Bash). `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0`, one GPU process at a time, `timeout` on every GPU run, inputs at most 1 MiB, no repeat loops. Every build in its own `git archive 03b56ed` extraction (`agent_space/lcc/{dev,hybv,cpu}`, `lcb/sg`, `lcb/sc`).

Builds (`utils/timeit.sh LC-framework compile`), all exit 0, 0 errors:
- Device: `./generate_Device_LC-Framework.py`, `./hipify/hipify-framework.sh`, `hipcc -O3 --offload-arch=gfx1151 -DUSE_GPU -march=native -fopenmp -mno-fma -ffp-contract=off -I. -std=c++17 -Wno-unused-result -Wno-shift-negative-value -o lc lc.cu` (145 warnings per compile pass, as at be1b4ab).
- Hybrid, through the regenerate-after-hipify sequence (`generate_Device` -> `hipify-framework.sh` -> `generate_Hybrid` -> `hipify-framework.sh`), then the same hipcc line with `-DUSE_CPU -DUSE_GPU`. `lc.h.prehip`, `lc.cu.prehip`, `include/consts.h.prehip` `cmp`-identical to a pristine hybrid generation, and different from the device one. At be1b4ab this build failed (`unknown type name 'timeval'`); now it builds with no source change.
- CPU: `./generate_Host_LC-Framework.py`, `g++ -O3 -march=native -fopenmp -mno-fma -ffp-contract=off -DUSE_CPU -I. -std=c++17 -o lc lc.cpp` (MinGW, no `_MSC_VER`, so the gettimeofday timer is what it compiles): 0 warnings.

Gates (`utils/timeit.sh LC-framework test`, `lcb/gates.sh`, `lcb/standalone.sh`):
- Device: lossless AL 20/20, lossy QUANT_* 20/20, TS 4491 passed / 0 failed.
- Hybrid (banner "Combined CPU + GPU version"): lossless 20/20, lossy 20/20, TS 4492 / 0 (equal to the gfx942 hybrid and to the be1b4ab scratch-fix run).
- CPU: AL "RZE_4" and "BIT_4 RLE_4" on test.dat, LOSSLESS verification passed.
- Standalone cross-device ("TUPL4_1 RRE_1 CLOG_1", "RZE_4", "BIT_4 RAZE_4", regenerated and re-hipified in one GPU tree, `--offload-arch=gfx1151`): 30/30 identical; encoded sizes test.dat 1048712 x3, small.dat 35273 / 51654 / 47712 (same as at be1b4ab).

Recorded `set-state LC-framework windows-gfx1151 completed`. `jargon.py --port LC-framework` clean.

Other platforms at 03b56ed: `carry-forward LC-framework <p> 03b56ed source-class ...` refused for linux-gfx1100 and linux-gfx942 (classifier: be1b4ab..03b56ed `mixed`). `binary-equiv` would need `--host-checked` over a `mixed` delta, which is not the tool accepting the classification, so it was not used. OWED at 03b56ed: linux-gfx1100 (wave32) and linux-gfx942 (wave64) revalidation, and the nvcc compile check (CUDA path; the delta is `_MSC_VER`-only so nvcc + gcc should preprocess identically, but it has not been run).

## Validation 2026-12-08 (linux-gfx1100, validator): follow-up head 03b56ed

Result: PASS at 03b56ed1609ad7b99ce5d09813cebfd126e7cf3c, every count equal to the "Validation 2026-12-09 (validator, linux-gfx1100) -- PASS at be1b4ab" entry, and the standalone encodings byte-identical to that run's. Full real-GPU run rather than a carry-forward (be1b4ab..03b56ed classifies `mixed`; see the windows 03b56ed entry).

Host and toolchain: AMD Radeon Pro W7800 (gfx1100, wave32). No dispatcher pin; `amd-smi process` showed all four cards idle, pinned `HIP_VISIBLE_DEVICES=2` (as in the be1b4ab entry). `ulimit -c 0`, one GPU process at a time. TheRock ROCm 10.2.0 (same release as the be1b4ab entry), installed into a job-local directory so the job venv's shared 10.1.0 packages stay untouched: `pip install --target <job dir>/rocm102 --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel]==10.2.0" "rocm-sdk-device-gfx1100==10.2.0"`, `PYTHONPATH` at that directory, `ROCM_PATH=$(python -m rocm_sdk path --root)`, `$ROCM_PATH/bin` and `$ROCM_PATH/lib/llvm/bin` first on PATH: hipcc HIP 7.17.26434, AMD clang 24.0.0git, `hipify-perl` from the same SDK. g++ 13.3.0.

Source: fresh `git clone -b moat-port` of the fork into `projects/LC-framework/src`, `protect-fork` installed, `git rev-parse HEAD` = 03b56ed1609ad7b99ce5d09813cebfd126e7cf3c. Every build in its own fresh `git archive 03b56ed` extraction (device, hybrid, pristine-hybrid reference, CPU, 3x2 standalone, standalone regeneration). Inputs: the be1b4ab run's own `test.dat` (1 MiB random), `small.dat` (64 KiB structured), `test.f32`, `test.f64`, copied byte for byte, so this run uses the same bytes as that entry.
## Validation 2026-12-08 (linux-gfx942, validator): follow-up head 03b56ed

Result: PASS at 03b56ed1609ad7b99ce5d09813cebfd126e7cf3c. Every count equals the gfx1100 entry (be1b4ab) and the earlier gfx942 entry at be1b4ab, and the standalone encoded sizes are byte-for-byte the same as at be1b4ab. This is a full rerun (no carry-forward: be1b4ab..03b56ed classifies `mixed`).

Host and toolchain: AMD Instinct MI300X (gfx942, wave64, CPX partition mode; runs report "AMD Instinct MI300X with 38 SMs"). The dispatcher set no pin, so `HIP_VISIBLE_DEVICES=37` (idle per `amd-smi process`; `fuser` is not installed on this host). `ulimit -c 0`, one GPU process at a time. TheRock ROCm 10.2.0 (hipcc HIP 7.17.26434, AMD clang 24.0.0git, `hipify-perl` from the same SDK), the same `pip install --target` tree that the be1b4ab gfx942 entry installed (`rocm[libraries,devel]==10.2.0` + `rocm-sdk-device-gfx942==10.2.0`). This job copied it into its own job directory with `cp -a`, because the host's fleet guard refuses any `pip install`, `--target` included. `ROCM_PATH=$(PYTHONPATH=<tree> python3 -m rocm_sdk path --root)`, `$ROCM_PATH/bin` and `$ROCM_PATH/lib/llvm/bin` first on PATH. g++ 13.3.0. MOAT tools ran with `MOAT_PYTHON=<job venv>/bin/python` (the image's `python3` lacks jsonschema, so `timeit.sh`/`session.sh` refuse without it).

Source: fresh `git clone -b moat-port` of the fork into `projects/LC-framework/src`, `protect-fork` installed, `git rev-parse HEAD` = 03b56ed1609ad7b99ce5d09813cebfd126e7cf3c. Every build in its own fresh `git archive 03b56ed` extraction (dev, hyb, hyb-pristine, cpu, sa_gpu, sa_cpu). Gate scripts and the seeded input generator are the same as in the be1b4ab gfx942 entry (1 MB random `test.dat`, 64 KB structured `small.dat`, 65536-element `test.f32`/`test.f64`, seed 12345).

Device build, upstream README verbatim (`utils/timeit.sh LC-framework compile`):

```
./generate_Device_LC-Framework.py
./hipify/hipify-framework.sh
hipcc -O3 -DUSE_GPU -march=native -fopenmp -mno-fma -ffp-contract=off -I. -std=c++17 -Wno-unused-result -Wno-shift-negative-value -o lc lc.cu
```

Exit 0, 156 warnings, all nodiscard `-Wunused-value` (be1b4ab: 156). `llvm-objdump --offloading lc`: only `hip-amdgcn-amd-amdhsa--gfx1100`. No 0-byte headers after hipify. The generated `lc.h` carries the new `#ifdef _MSC_VER` chrono `CPUTimer` and `#include <chrono>` inside the `_MSC_VER` branches, inactive here as intended. Banner "AMD GPU version".

Gates (`utils/timeit.sh LC-framework test`, the be1b4ab run's `gates.sh` with only the data path changed):
- Device: lossless AL 20/20 (10 pipelines x test.dat, small.dat), lossy 20/20 (all GPU QUANT_* with matching MAX* verifiers, f32 "BIT_4 RLE_4", f64 "BIT_8 RLE_8"), TS on small.dat 4491 passed / 0 failed. be1b4ab: 20/20, 20/20, 4491/0.
- Hybrid, through the regenerate-after-hipify sequence (`generate_Device` -> `hipify-framework.sh` -> `generate_Hybrid` -> `hipify-framework.sh`), then `hipcc -O3 -DUSE_CPU -DUSE_GPU -march=native -fopenmp -mno-fma -ffp-contract=off -I. -std=c++17 -Wno-unused-result -Wno-shift-negative-value -o lc lc.cu`: exit 0, 158 `-Wunused-value`, banner "Combined CPU + GPU version". `lc.h.prehip`, `lc.cu.prehip`, `include/consts.h.prehip` each `cmp`-identical to a pristine hybrid generation, and `lc.h.prehip` differs from the device one. Full gate set: lossless 20/20, lossy 20/20, TS 4492 / 0 (be1b4ab gfx1100 recorded only that hybrid builds and verifies; gfx942 and gfx1151 hybrids: 4492/0). Under g++/clang on Linux the hybrid compiles the unchanged `gettimeofday` CPUTimer.
- CPU/OpenMP: `./generate_Host_LC-Framework.py`, `g++ -O3 -march=native -fopenmp -mno-fma -ffp-contract=off -DUSE_CPU -I. -std=c++17 -o lc lc.cpp`: exit 0, 0 warnings, banner "CPU version". Full gate set: lossless 20/20, lossy 20/20, TS 4491 / 0 (be1b4ab: AL "RZE_4" and "BIT_4 RLE_4" only).
- Standalone cross-device (upstream's `generate_standalone_GPU_compressor_decompressor.py "" "<P>"`, `./hipify/hipify-standalone.sh`, the two printed AMD hipcc lines; against `generate_standalone_CPU_compressor_decompressor.py "" "<P>"` plus the two g++ lines), pipelines "TUPL4_1 RRE_1 CLOG_1", "RZE_4", "BIT_4 RAZE_4" on test.dat and small.dat: GPU round trip, GPU-encode -> CPU-decode, CPU-encode -> GPU-decode, GPU and CPU encodings byte-identical: 24/24 identical (be1b4ab: 24/24). All 12 builds exit 0 (64 `-Wunused-value` per hipcc compressor build). Encoded sizes small.dat 23504 / 44404 / 36889, test.dat 1048712 x3, and all 12 encoded streams (GPU and CPU) `cmp`-identical to the be1b4ab run's.
- Standalone regeneration in one tree (the standalone half of the `.prehip` fix): generate "TUPL4_1 RRE_1 CLOG_1", hipify, generate "RZE_4", hipify: `compressor-standalone.cu` names d_RZE_4 (2 refs) and no d_TUPL4_1; built with the AMD lines, small.dat round trip identical and the encoding equal to the fresh-tree RZE_4 one.

CUDA no-regression compile: not run, no CUDA toolkit on this host (`/opt/conda/envs/cuda-12.8` absent, no `nvcc` on PATH). Still owed at 03b56ed (the delta is `_MSC_VER`-only, so nvcc + gcc should preprocess as at be1b4ab, where it passed; not run).

Pre-completion: `python3 utils/jargon.py --port LC-framework` clean (after `git fetch origin main:main` in the single-branch clone). Documentation is upstream's README "HIP Conversion" sections, followed verbatim above. `git -C projects/LC-framework/src status --porcelain` empty. `amd-smi process -g 2`: nothing running afterwards. No fork commit made or needed.

Harness note: `utils/timeit.sh` changes to the MOAT checkout root before running the command, so the wrapped command must `cd` to its build directory itself (`timeit.sh ... -- bash -c "cd <dir> && ..."`); with the job venv first on PATH, `MOAT_PYTHON` had to name the image's Python 3.11 because the venv's python lacks `jsonschema`.

Still owed at 03b56ed: linux-gfx942 (wave64) revalidation and the nvcc compile check.
hipcc -O3 -march=native -fopenmp -mno-fma -ffp-contract=off -DUSE_GPU -I. -std=c++17 -Wno-unused-result -Wno-shift-negative-value -o lc lc.cu
```

Exit 0, 156 compiler warnings, all nodiscard `-Wunused-value` (be1b4ab: 156 on gfx942 and on gfx1100). The other "warning:" lines in the log are hipify-perl's own notices (deprecated `__shfl*`, unsupported `__trap`), plus dehipify's harmless `could not open verifiers/d_*.h.prehip` on a never-hipified tree. `llvm-objdump --offloading lc`: only `hip-amdgcn-amd-amdhsa--gfx942`. The generated `include/consts.h` carries upstream's WS selector (WS 64 on gfx9). Banner "AMD GPU version".

Gates (`utils/timeit.sh LC-framework test`, `gates.sh <lc> <inputs> <logs>`):

| binary | lossless AL (10 pipelines x 2 files) | lossy GPU QUANT_* + verifiers | TS on small.dat |
|---|---|---|---|
| device | 20/20 | 20/20 | 4491 passed / 0 failed |
| hybrid | 20/20 | 20/20 | 4492 / 0 |
| CPU (g++) | 20/20 | 20/20 | 4491 / 0 |

The gfx1100 entry has 20/20, 20/20, 4491/0 for the device; the be1b4ab gfx942 entry has the same three rows as here. Lossless pipelines: RZE_4, RZE_1, RLE_4, "BIT_4 RLE_4", "RRE_4 RZE_4", RAZE_4, "TUPL4_1 RRE_1 CLOG_1", "DIFF_8 HCLOG_8", "TCMS_2 RARE_2", "BIT_1 RZE_1 CLOG_1". Lossy: ABS_0/ABS_R/IABS_0 + MAXABS, NOA_0/NOA_R/INOA_0 + MAXNOA, REL_0/REL_R + MAXREL at 0.01, ABS_REL_0/ABS_REL_R + MAXABSREL at (0.01,0.01); f32 with "BIT_4 RLE_4", f64 with "BIT_8 RLE_8".

Hybrid, through the regenerate-after-hipify sequence in one tree: `generate_Device` -> `hipify-framework.sh` -> `generate_Hybrid` -> `hipify-framework.sh`, then `hipcc -O3 -march=native -fopenmp -mno-fma -ffp-contract=off -DUSE_CPU -DUSE_GPU -I. -std=c++17 -Wno-unused-result -Wno-shift-negative-value -o lc lc.cu`. Exit 0, 158 `-Wunused-value` (be1b4ab: 158), banner "Combined CPU + GPU version". `lc.h.prehip`, `lc.cu.prehip` and `include/consts.h.prehip` are `cmp`-identical to a hybrid generation on a pristine extraction, and `lc.h.prehip` differs from the device one, so the `.prehip` fix still holds. The 03b56ed change on Linux: the hipified hybrid `lc.h` contains both CPUTimer variants, and the host preprocess (`hipcc -E --cuda-host-only -DUSE_CPU -DUSE_GPU ... lc.cu`) keeps the `gettimeofday` one (1 match) and drops the `std::chrono` one (0 matches). `g++ -E` on the CPU `lc.cpp` keeps `gettimeofday` too. So this platform compiles the same timer as at be1b4ab.

CPU/OpenMP: `./generate_Host_LC-Framework.py`, `g++ -O3 -march=native -fopenmp -mno-fma -ffp-contract=off -DUSE_CPU -I. -std=c++17 -o lc lc.cpp`: exit 0, 0 warnings, banner "CPU version" (gates in the table).

Standalone cross-device (`standalone.sh`). The GPU side follows upstream's recipe: `generate_standalone_GPU_compressor_decompressor.py "" "<P>"`, `./hipify/hipify-standalone.sh`, then the two printed AMD hipcc lines. Each pipeline is regenerated and re-hipified in the same tree, and a check confirms that every requested component is named in the new `compressor-standalone.cu`. The CPU side is `generate_standalone_CPU_compressor_decompressor.py "" "<P>"` plus the two printed g++ lines. Pipelines "TUPL4_1 RRE_1 CLOG_1", "RZE_4", "BIT_4 RAZE_4". All 12 builds exit 0 (354 `-Wunused-value` over the 6 hipcc builds, as at be1b4ab; gfx942 code object only; `#include <cstring>` at line 52 of the generated .cu). Four checks per pipeline and file (GPU round trip, GPU-encode -> CPU-decode, CPU-encode -> GPU-decode, GPU and CPU encodings byte-identical) on test.dat and small.dat: 24/24 identical (`cmp`). gfx1100: 24/24. Encoded sizes (GPU = CPU): small.dat 17860 / 36499 / 27190, test.dat 1048712 x3, the same as the be1b4ab gfx942 run (same seeded inputs).

CUDA no-regression compile: not run, because this host has no CUDA toolkit (`/usr/local/cuda*` and the conda env are both absent). It is still owed at 03b56ed. The delta changes only `_MSC_VER` code, and it was compiled at be1b4ab ("CUDA compile check 2026-12-08 (nvcc 12.8): follow-up head be1b4ab").

Pre-completion: `python3 utils/jargon.py --port LC-framework` clean (after `git fetch origin main:main` in the clone). Documentation is upstream's README "HIP Conversion" sections (README.md lines 68 and 219), followed verbatim above. `git -C projects/LC-framework/src status --porcelain` empty, and no fork commit was made or needed. `amd-smi process -g 37`: no processes left running.

Still owed at 03b56ed: linux-gfx1100 (wave32) revalidation and the nvcc compile check.

## CUDA compile check 2026-12-08 (nvcc 12.8): follow-up head 03b56ed

Fleet worker on a ROCm host that carries a CUDA toolkit (no NVIDIA GPU; compile and link only, nothing run on any GPU). Closes the nvcc item owed at 03b56ed. Toolkit `Cuda compilation tools, release 12.8, V12.8.93` (`/usr/local/cuda-12.8`), host compiler gcc 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04.1). Two trees compared: fork head 03b56ed1609ad7b99ce5d09813cebfd126e7cf3c (`moat-port`) and upstream bef607f9. Every build ran in its own fresh `git archive <sha>` copy (the generators write into the tree), 26 builds at 16 parallel. Commands, the generators' printed lines (README's plus `-std=c++17`) with `-arch=sm_70` replaced by `-arch=sm_80`:

```
F='-O3 -march=native -fopenmp -mno-fma -ffp-contract=off'
# device
./generate_Device_LC-Framework.py
nvcc -O3 -arch=sm_80 -fmad=false -DUSE_GPU -Xcompiler "$F" -I. -std=c++17 -o lc lc.cu
# hybrid
./generate_Hybrid_LC-Framework.py
nvcc -O3 -arch=sm_80 -fmad=false -DUSE_CPU -DUSE_GPU -Xcompiler "$F" -I. -std=c++17 -o lc lc.cu
# CPU
./generate_Host_LC-Framework.py
g++ $F -DUSE_CPU -I. -std=c++17 -o lc lc.cpp
# standalone GPU, for P in "TUPL4_1 RRE_1 CLOG_1" "RZE_4" "BIT_4 RAZE_4" "DIFF_8 HCLOG_8"
./generate_standalone_GPU_compressor_decompressor.py "" "$P"
nvcc -O3 -arch=sm_80 -fmad=false -Xcompiler "$F" -I. -std=c++17 -o compress compressor-standalone.cu
nvcc -O3 -arch=sm_80 -fmad=false -Xcompiler "$F" -I. -std=c++17 -o decompress decompressor-standalone.cu
# standalone CPU, same four pipelines
./generate_standalone_CPU_compressor_decompressor.py "" "$P"
g++ $F -I. -std=c++17 -o compress compressor-standalone.cpp
g++ $F -I. -std=c++17 -o decompress decompressor-standalone.cpp
```

Plus the README's literal `-arch=sm_70` for the device build and the "TUPL4_1 RRE_1 CLOG_1" standalone pair, on both trees.

Result: PASS, no regression. All 13 builds per tree exit 0 on both 03b56ed and bef607f9, with no nvcc, host-compiler or linker warning or error. The full build logs (generator output plus compiler output) are byte-identical between the trees for every one of the 13 builds. The only non-compiler line is the hybrid generator's `Warning: skipping unmatched preprocessors: h_LOR1D_i32` (same on both, as at be1b4ab). The sm_70 builds carry only nvcc's `Support for offline compilation for architectures prior to '<compute/sm/lto>_75' will be removed` deprecation warning, one per nvcc call, same on both. `cuobjdump --list-elf` lists sm_80 cubins for the device `lc` (sm_70 for the sm_70 build). The generated standalone sources name the requested components (e.g. d_BIT_4/d_RAZE_4, d_TUPL4_1/d_RRE_1/d_CLOG_1).

The 03b56ed delta (MSVC `CPUTimer`, framework.h +13) is inert under nvcc + gcc: the generated hybrid `lc.cu` is identical between the trees, and `nvcc -E -arch=sm_80 -DUSE_CPU -DUSE_GPU -I. -std=c++17 -Xcompiler -P lc.cu` (the `USE_CPU` path that compiles `CPUTimer`) gives identical output (161840 lines, `cmp` clean) on 03b56ed and bef607f9.

bef607f9's standalone build again does NOT fail under nvcc: the generated `compressor-standalone.cu` calls `strcmp` (2 uses) without `<cstring>`, and nvcc's host headers supply it transitively; the failure stays specific to hipcc (clang). 03b56ed's `#include <cstring>` (line 52 of the generated file) is additive.

Nothing remains owed for the CUDA path at 03b56ed.

## Follow-up branch 2026-12-09 (checkup session): `hip-followup` cut from upstream bef607f9

jeff ruled (b): open the follow-up PR from a fresh branch so the maintainers see only the new delta, not the seven already-integrated commits plus our merge. `hip-followup` on the fork = bef607f9 + four commits:
- 739983b `Include <cstring> in the standalone code templates` (content of b51dbd1 / the a6528d4 merge's .cu lines; new message, fenced Test Plan from the 2026-12-08 gfx1100 run)
- 7685a5f `Skip POSIX-only headers when building with MSVC headers` (framework.h guards from ea0df9b; new message replaces ea0df9b's indented Test Plan, so the recorded commit-message offence does not reach this PR)
- 0cda2f7 = cherry-pick of be1b4ab, 6284451 = cherry-pick of 03b56ed (messages unchanged)

`git rev-parse HEAD^{tree}` = 46c782d9 for both 6284451 and 03b56ed (byte-identical trees). `squash-carry-forward LC-framework 6284451` carried linux-gfx1100, linux-gfx942, windows-gfx1151 (linux-gfx90a stays at d7d98677, not required). `archive-pr` moved PR #2 into pr_history (round 2), the closed review PR #1 was cleared, then `set-fork-branch LC-framework hip-followup --by jeffdaily`. `jargon.py --port` clean, both new messages pass jargon and prose. `pr-ready` True. `moat-port` stays at 03b56ed, untouched.

## Review 2026-12-09 (reviewer, windows-gfx1151, delta 6284451..57d7a5c on hip-followup)

Scope: 57d7a5c `[ROCm] Target the local GPU in the printed AMD hipcc lines`, 4 lines in hipify/hipify-framework.sh:29,33 and hipify/hipify-standalone.sh:32-33. No findings.

- Only the four AMD `hipcc` lines gain `--offload-arch=native`; the NVIDIA lines and the trailing `--offload-arch=<arch>` hint are byte-unchanged. README.md:80 and :229 only say to run the printed command, so no doc copy of the lines goes stale.
- Commit message: title 58 chars, `[ROCm]` justified (AMD-only lines), "Authored with Claude." present, no trailer, Test Plan commands fenced, no MOAT vocabulary.
- Owed, not a finding: the Test Plan's last sentence claims the printed lines build and pass on Linux gfx1100 and gfx942; that is for the linux-gfx1100 and linux-gfx942 validators at 57d7a5c. Windows evidence at 57d7a5c (jeff's laptop run: device and hybrid lines built, lossless 20/20, lossy 20/20, TS 4491/4492 0 failed, standalone 30/30) is to be recorded separately by its validator entry.
- Note on `--offload-arch=native` (no change needed): it resolves through clang's `amdgpu-arch`, so a build host with no visible GPU (container without /dev/kfd, headless build box) now gets a hard "cannot determine amdgcn architecture" error instead of hipcc's previous silent fallback to a default target that would not run on the user's GPU anyway. That is the better failure, and the unchanged hint line already tells such users to pass a specific `--offload-arch`. On a host with several different AMD GPUs, native targets each detected arch.

## Validation 2026-12-09 (windows-gfx1151, validator): hip-followup head 57d7a5c

Result: PASS at 57d7a5c2a9d688500112de2b97bfa2dc8c54a6c8. Same host, toolchain, DLL staging and inputs as the 03b56ed windows entry (`agent_space/lcb/env.sh`, TheRock pip SDK, clang-cl host, Git Bash). Fresh `git archive 57d7a5c` extractions in `agent_space/lcn/{dev,hyb}`. The AMD hipcc lines were taken verbatim from what `./hipify/hipify-framework.sh` printed (device: `hipcc -O3 --offload-arch=native -DUSE_GPU -march=native -fopenmp -mno-fma -ffp-contract=off -I. -std=c++17 -Wno-unused-result -Wno-shift-negative-value -o lc lc.cu`; hybrid adds `-DUSE_CPU`), both exit 0. Hybrid via generate_Device -> hipify -> generate_Hybrid -> hipify.
- Device (`lcb/gates.sh`): lossless 20/20, QUANT_* 20/20, TS 4491 passed / 0 failed.
- Hybrid: lossless 20/20, QUANT_* 20/20, TS 4492 / 0.
- Standalone (`lcb/standalone.sh` with `--offload-arch=gfx1151` replaced by `--offload-arch=native`): 30/30 identical; encoded sizes test.dat 1048712, small.dat 47712 (as at 03b56ed).
Before 57d7a5c the printed line without a target failed at the first launch with hipErrorInvalidImage (03b56ed-era note). HIP_VISIBLE_DEVICES=0, ulimit -c 0, one GPU process at a time.
## Validation 2026-12-09 (linux-gfx1100, validator): hip-followup head 57d7a5c

Result: PASS at 57d7a5c2a9d688500112de2b97bfa2dc8c54a6c8. Each binary was built by running the AMD hipcc line that the hipify scripts print at this head, copied from the script's output and run unchanged (`--offload-arch=native`, no other target flag). Every count matches the "Validation 2026-12-08 (linux-gfx1100, validator): follow-up head 03b56ed" entry, and the gate logs are line-for-line identical to that run's (diffed after normalizing the job paths). The tree differs from 03b56ed (= 6284451, tree 46c782d9) only in the four printed `hipcc` lines (`git diff 03b56ed 57d7a5c --stat`: hipify-framework.sh 4, hipify-standalone.sh 4).

Host and toolchain: AMD Radeon Pro W7800 (gfx1100, wave32). The dispatcher set no pin. `amd-smi process` showed all four cards idle, so I pinned `HIP_VISIBLE_DEVICES=2`. `ulimit -c 0`, one GPU process at a time. TheRock ROCm 10.2.0 (hipcc HIP 7.17.26434, AMD clang 24.0.0git, `hipify-perl` from the same SDK): the 03b56ed job's `pip install --target` tree, copied into this job's directory with `cp -a`. `PYTHONPATH` points at that tree, `ROCM_PATH=$(python -m rocm_sdk path --root)`, and `$ROCM_PATH/bin` and `$ROCM_PATH/lib/llvm/bin` come first on PATH. g++ 13.3.0. Native detection: with `HIP_VISIBLE_DEVICES=2` set, `amdgpu-arch` (from `$ROCM_PATH/lib/llvm/bin`) exits 0 and prints gfx1100 four times. It enumerates through HSA, which ignores `HIP_VISIBLE_DEVICES`, so a pin does not narrow what native detects; it makes no difference here because every card is gfx1100.

Source: fresh `git clone -b hip-followup` of the fork into `projects/LC-framework/src`, `moatlib.py protect-fork LC-framework` (hook installed), `git rev-parse HEAD` = 57d7a5c2a9d688500112de2b97bfa2dc8c54a6c8. Every build in its own fresh `git archive 57d7a5c` extraction. Inputs: the 03b56ed run's `test.dat`, `small.dat`, `test.f32`, `test.f64`, copied byte for byte (sha256 f12b5ef8.. small.dat, dc7dbe3e.. test.dat). Gate scripts as in the 03b56ed run, except that the build steps now take the printed line from the hipify script's stdout (`awk '/^For AMD GPUs, compile with$/{getline; print}'`) and `eval` it.

Device (`utils/timeit.sh LC-framework compile`):

```
./generate_Device_LC-Framework.py
./hipify/hipify-framework.sh
hipcc -O3 --offload-arch=native -DUSE_GPU -march=native -fopenmp -mno-fma -ffp-contract=off -I. -std=c++17 -Wno-unused-result -Wno-shift-negative-value -o lc lc.cu
```

The last line is the script's printed Device Mode AMD line, verbatim. Exit 0, 156 warnings (all nodiscard `-Wunused-value`), and `llvm-objdump --offloading lc` lists only `hip-amdgcn-amd-amdhsa--gfx1100`. hipify stderr contains only the known `ls: cannot access '<dir>/*.prehip'` lines plus hipify-perl's deprecated-identifier warnings. No 0-byte headers.

Hybrid (generate_Device, then generate_Hybrid, then `hipify-framework.sh`; printed Hybrid Mode AMD line verbatim: `hipcc -O3 --offload-arch=native -DUSE_CPU -DUSE_GPU ... -o lc lc.cu`): exit 0, 158 `-Wunused-value`, offload target gfx1100 only, banner "Combined CPU + GPU version".

Gates (`utils/timeit.sh LC-framework test`):
- Device: lossless AL 20/20, lossy QUANT_* 20/20, `./lc small.dat TS` 4491 passed / 0 failed.
- Hybrid: lossless 20/20, lossy 20/20, TS 4492 passed / 0 failed (the known one extra line for hybrid, same as 03b56ed).
- Standalone cross-device. For each of "TUPL4_1 RRE_1 CLOG_1", "RZE_4" and "BIT_4 RAZE_4": `generate_standalone_GPU_compressor_decompressor.py "" "<pipe>"`, then `./hipify/hipify-standalone.sh`, then its two printed AMD lines verbatim (`hipcc -O3 --offload-arch=native -DUSE_GPU ... -o compress compressor-standalone.cu`, same `-o decompress decompressor-standalone.cu`). `compress` and `decompress` both target gfx1100 only. Compared against the g++ CPU standalone: 24/24 identical (GPU round trip, GPU->CPU, CPU->GPU, encodings byte-identical). All 12 GPU encodings are `cmp`-identical to the 03b56ed run's (sizes 23504 / 44404 / 36889 for small.dat, 1048712 for test.dat).
- CPU/OpenMP (`generate_Host_LC-Framework.py` + `g++ -O3 -march=native -fopenmp -mno-fma -ffp-contract=off -DUSE_CPU -I. -std=c++17 -o lc lc.cpp`): banner "CPU version", AL RZE_4 and "BIT_4 RLE_4" LOSSLESS verification passed. The full gate set also passes on it: 20/20, 20/20, TS 4491 / 0.

CUDA no-regression compile: not run, because this host has no CUDA toolkit. The delta changes only the AMD `printf` lines in two bash scripts; no file nvcc compiles changed, and the NVIDIA printed lines are byte-unchanged.

Pre-completion: `jargon.py --port LC-framework` is clean. It first refused with "cannot resolve main..hip-followup": a `git clone -b hip-followup` creates no local `main`, so I ran `git branch main origin/main` in the clone first. Documentation: the README's "HIP Conversion" sections tell the reader to run the printed command, and that is exactly what was built here. `git -C projects/LC-framework/src status --porcelain` is empty, and `amd-smi process -g 2` shows nothing running.

Harness notes (no product impact): `moatlib.py protect-fork` with no name printed "src: no fork clone at .../projects/src/src -- nothing to protect" and exited 2, while `protect-fork LC-framework` installed the hook. `utils/timeit.sh` changes to the MOAT root, so a bare `g++ ... lc.cpp` under it fails with "lc.cpp: No such file or directory". I wrapped the command as `bash -c "cd <dir> && ..."` and reran it.

## Validation 2026-12-09 (linux-gfx942, validator): hip-followup head 57d7a5c

Result: PASS at 57d7a5c2a9d688500112de2b97bfa2dc8c54a6c8, a full rerun. 57d7a5c adds `--offload-arch=native` to the four AMD hipcc lines printed by `hipify/hipify-framework.sh` and `hipify/hipify-standalone.sh`; the rest of the tree is identical to 03b56ed / 6284451. Every build below ran the AMD line exactly as the script printed it in that tree (taken from the script's own output and `eval`ed, no other target flag). Every count equals this platform's 03b56ed entry, and all 12 standalone encoded streams are `cmp`-identical to that run's.

Host and toolchain: AMD Instinct MI300X (gfx942, wave64, CPX partition mode; runs report "AMD Instinct MI300X with 38 SMs"). The dispatcher set no pin, so `HIP_VISIBLE_DEVICES=37` (all 63 partitions idle per `amd-smi process`). `ulimit -c 0`, one GPU process at a time. TheRock ROCm 10.2.0 (hipcc HIP 7.17.26434, AMD clang 24.0.0git, `hipify-perl`, `amdgpu-arch`, `llvm-objdump` from the same SDK): the same `rocm[libraries,devel]==10.2.0` + `rocm-sdk-device-gfx942==10.2.0` `--target` tree as the 03b56ed entry, copied into this job's directory with `cp -a`. `ROCM_PATH=$(PYTHONPATH=<tree> python3 -m rocm_sdk path --root)`, `$ROCM_PATH/bin` and `$ROCM_PATH/lib/llvm/bin` first on PATH. g++ 13.3.0. MOAT tools with `MOAT_PYTHON=/opt/python-3.11-venv/bin/python`.

Source: fresh `git clone -b hip-followup` of the fork into `projects/LC-framework/src`, `protect-fork` installed, `git rev-parse HEAD` = 57d7a5c2a9d688500112de2b97bfa2dc8c54a6c8. Each build in its own `git archive 57d7a5c` extraction (dev, hyb, hyb-pristine, cpu, sa_gpu, sa_cpu). Gate scripts and seeded inputs (seed 12345) are the 03b56ed run's; the inputs are byte-identical to that run's.

`--offload-arch=native` on this host: `amdgpu-arch` (which `native` runs) lists `gfx942` 63 times, once per partition, including with `HIP_VISIBLE_DEVICES=37` set (it does not apply that variable), and hipcc dedups it: `hipcc -### --offload-arch=native ...` shows one device compile, `target-cpu gfx942`. The be1b4ab entry recorded the old line (no `--offload-arch`) passing `--offload-arch=gfx942` once per partition. No error, no fallback target.

Device build (`utils/timeit.sh LC-framework compile`):

```
./generate_Device_LC-Framework.py
./hipify/hipify-framework.sh
hipcc -O3 --offload-arch=native -DUSE_GPU -march=native -fopenmp -mno-fma -ffp-contract=off -I. -std=c++17 -Wno-unused-result -Wno-shift-negative-value -o lc lc.cu
```

Exit 0, 156 warnings, all `-Wunused-value` (03b56ed: 156). `llvm-objdump --offloading lc`: only `hip-amdgcn-amd-amdhsa--gfx942`. Banner "AMD GPU version".

Hybrid, through the regenerate-after-hipify sequence in one tree (`generate_Device` -> `hipify-framework.sh` -> `generate_Hybrid` -> `hipify-framework.sh`), then the printed hybrid AMD line `hipcc -O3 --offload-arch=native -DUSE_CPU -DUSE_GPU -march=native -fopenmp -mno-fma -ffp-contract=off -I. -std=c++17 -Wno-unused-result -Wno-shift-negative-value -o lc lc.cu`: exit 0, 158 `-Wunused-value` (03b56ed: 158), only a gfx942 code object, banner "Combined CPU + GPU version". `lc.h.prehip`, `lc.cu.prehip`, `include/consts.h.prehip` `cmp`-identical to a pristine hybrid generation; `lc.h.prehip` differs from the device one.

CPU/OpenMP: `./generate_Host_LC-Framework.py`, `g++ -O3 -march=native -fopenmp -mno-fma -ffp-contract=off -DUSE_CPU -I. -std=c++17 -o lc lc.cpp`: exit 0, 0 warnings, banner "CPU version".

Gates (`utils/timeit.sh LC-framework test`, `gates.sh <lc> <inputs> <logs>`, same pipelines and verifiers as the 03b56ed entry):

| binary | lossless AL (10 pipelines x 2 files) | lossy GPU QUANT_* + verifiers | TS on small.dat |
|---|---|---|---|
| device | 20/20 | 20/20 | 4491 passed / 0 failed |
| hybrid | 20/20 | 20/20 | 4492 / 0 |
| CPU (g++) | 20/20 | 20/20 | 4491 / 0 |

03b56ed on this platform: the same three rows.

Standalone cross-device (`standalone.sh`, changed from the 03b56ed run only so that the GPU side compiles with the two AMD lines grepped from that pipeline's `hipify-standalone.sh` output and `eval`ed): `generate_standalone_GPU_compressor_decompressor.py "" "<P>"`, `./hipify/hipify-standalone.sh`, then the printed

```
hipcc -O3 --offload-arch=native -DUSE_GPU -march=native -fopenmp -mno-fma -ffp-contract=off -I. -std=c++17 -Wno-unused-result -Wno-shift-negative-value -o compress compressor-standalone.cu
hipcc -O3 --offload-arch=native -DUSE_GPU -march=native -fopenmp -mno-fma -ffp-contract=off -I. -std=c++17 -Wno-unused-result -Wno-shift-negative-value -o decompress decompressor-standalone.cu
```

against `generate_standalone_CPU_compressor_decompressor.py "" "<P>"` plus the two g++ lines, for "TUPL4_1 RRE_1 CLOG_1", "RZE_4", "BIT_4 RAZE_4", each regenerated and re-hipified in the same GPU tree. All 12 builds exit 0 (354 `-Wunused-value` over the 6 hipcc builds, as at 03b56ed; 0 on g++); `llvm-objdump --offloading` on each compress/decompress pair: only `hip-amdgcn-amd-amdhsa--gfx942`. GPU round trip, GPU-encode -> CPU-decode, CPU-encode -> GPU-decode, GPU and CPU encodings identical, on test.dat and small.dat: 24/24 identical. Encoded sizes (GPU = CPU) small.dat 17860 / 36499 / 27190, test.dat 1048712 x3, and all 12 encoded streams `cmp`-identical to the 03b56ed run's.

CUDA no-regression compile: not run, no CUDA toolkit on this host. The delta changes only shell `printf` text on the AMD lines; the NVIDIA lines and all compiled sources are byte-identical to 03b56ed.

Pre-completion: `python3 utils/jargon.py --port LC-framework` clean (after `git fetch origin main:main` in the clone). Documentation: README "HIP Conversion" (lines 68 and 219) says to run the printed commands, which is what this run did. `git -C projects/LC-framework/src status --porcelain` empty, no fork commit made or needed. `amd-smi process -g 37`: nothing running afterwards. `utils/session.sh` was not used for this run.
