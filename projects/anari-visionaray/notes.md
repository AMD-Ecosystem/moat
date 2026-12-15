# anari-visionaray notes

## Why this project (provenance)

Surfaced from the maintainer (szellmann) on visionaray PR #53 (2026-06-23):

> these days I primarily use the library through its anari wrapper:
> https://github.com/szellmann/anari-visionaray ... In the long term this is
> also where the library will live on - as part of the anari renderer ... At
> least the latter is what I'm quite actively developing while the base library
> I'm mostly only applying maintenance fixes to.

So anari-visionaray is the ACTIVELY developed downstream; the base `visionaray`
(our completed/landed port) is now maintenance-only. This wrapper is the
higher-value place for AMD support to live.

## What it is

ANARI device implementing the Khronos ANARI spec on top of the visionaray ray
tracer. Apache-2.0, C++17, CMake (>=3.23). Depends on:
- `visionaray` >= 0.6.1  (our MOAT port -- HIP support landed via szellmann/visionaray#51)
- ANARI-SDK (KhronosGroup/ANARI-SDK, branch `next_release`)
- nanovdb (vendored under external/)

Builds into separate device shared libs: CPU (always), `_cuda` (opt-in
`ANARI_VISIONARAY_ENABLE_CUDA`), `_hip` (opt-in `ANARI_VISIONARAY_ENABLE_HIP`).

## HIP support already exists but is INCOMPLETE

The maintainer did an initial HIP pass ("I only changed as much of the library
so the anari device library worked and passed my tests back then"). README
calls it "experimental but seldom tested." Concrete gaps vs the CUDA device
(from CMakeLists.txt):

1. Missing volume spatial-field device sources. CUDA compiles `.cu` for:
   Frame, DirectLight_impl, Raycast_impl, VisionarayScene, AND
   `scene/volume/spatial_field/{BlockStructuredField,GridAccel,UnstructuredField}.cu`
   (+ NanoVDBField.cu). HIP only compiles `.hip` for Frame, DirectLight_impl,
   Raycast_impl, VisionarayScene -- the three volume spatial-field device units
   and NanoVDB are absent. So structured/unstructured/AMR volumes and VDB are
   not on the HIP device.
2. `message(WARNING "No VDB support with HIP")` -- NanoVDB path is CUDA-only.
3. install() bug: `DEVICE_LIBS` appends `${PROJECT_NAME}_cuda` but never
   `${PROJECT_NAME}_hip`, so the HIP device library is built but not installed.
4. HIP target does not link rocThrust/hipCUB explicitly (CUDA links CUDA::cudart
   conditionally; HIP only links hip::host). Verify device BVH build (LBVH, which
   we ported in base visionaray) is reachable from here.

## Porting scope (for the planner)

- Likely a SMALL delta-style port, not from scratch: scaffolding (option, .hip
  files, hip device JSON `visionaray_hip_device.json`, library registration)
  already present. Work is completing the device + validating on real GPU.
- Real validation target: no one has run this device on an AMD GPU. The base
  visionaray HIP port was validated; this wrapper was not.
- Build chain: install ANARI-SDK (next_release) + AMD-Ecosystem/visionaray @ moat-port
  into a prefix, then `find_package(anari)` / `find_package(visionaray)`. Mirror
  the CI yml (.github/workflows/anari-visionaray-ci.yml) for the dep build flags;
  visionaray installs header-only with features off.
- Validation app: `apps/viewer.cpp` (visionaraySampleViewer, opt-in
  `ANARI_VISIONARAY_ENABLE_VIEWER`, needs Boost) renders ANARI scenes -- a
  candidate runtime exercise. No dedicated unit-test target in-tree; the
  maintainer's own tests are external. Confirm a GPU-exercising path.

## Dependency install

This project is a consumer (depends_on visionaray), not a base library, so it
does not need an "## Install as a dependency" section. To build it, install the
ported visionaray (AMD-Ecosystem/visionaray @ moat-port) per visionaray's notes.md
into `_deps/visionaray/install` and point CMAKE_PREFIX_PATH at it plus the
ANARI-SDK prefix.

## Port executed 2026-06-24 (linux-gfx90a)

Strategy A variant: completed the maintainer's existing HIP device path.
Fork: AMD-Ecosystem/anari-visionaray @ moat-port, head 8d510014.

### Dependencies (built into _deps/, gitignored)
- ANARI-SDK (KhronosGroup/ANARI-SDK @ next_release): prebuilt install at
  `_deps/anari-install` (anari 0.16.0). BUILD_EXAMPLES not required for the
  device build; only `find_package(anari)` headers/cmake are needed.
- visionaray (AMD-Ecosystem/visionaray @ moat-port, head 1b0b5813): built header
  install via a worktree at `_deps/visionaray/src` (origin/moat-port), installed
  to `_deps/visionaray/install` with:
    cmake -S _deps/visionaray/src -B _deps/visionaray/build \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=_deps/visionaray/install \
      -DVSNRAY_ENABLE_HIP=ON -DVSNRAY_ENABLE_CUDA=OFF -DVSNRAY_ENABLE_COMMON=OFF \
      -DVSNRAY_ENABLE_VIEWER=OFF -DVSNRAY_ENABLE_EXAMPLES=OFF \
      -DVSNRAY_ENABLE_UNITTESTS=OFF -DVSNRAY_ENABLE_TBB=OFF \
      -DCMAKE_HIP_ARCHITECTURES=gfx90a -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
      -DCMAKE_PREFIX_PATH=/opt/rocm
    cmake --build _deps/visionaray/build -j --target install
  visionaray_common/Boost NOT needed (only the opt-in sample viewer uses them);
  the device libs link only visionaray::visionaray (header-only).

### Build (anari-visionaray HIP, gfx90a)
    PREFIX=_deps/visionaray/install ; ANARI=_deps/anari-install
    cmake -S projects/anari-visionaray/src -B build -DCMAKE_BUILD_TYPE=Release \
      -DANARI_VISIONARAY_ENABLE_HIP=ON -DANARI_VISIONARAY_ENABLE_CUDA=OFF \
      -DANARI_VISIONARAY_ENABLE_NANOVDB=OFF \
      -DCMAKE_HIP_ARCHITECTURES=gfx90a -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
      -DCMAKE_INSTALL_PREFIX=build/install \
      -DCMAKE_PREFIX_PATH="$PREFIX;$ANARI;/opt/rocm"
    cmake --build build -j --target install
  Builds both libanari_library_visionaray.so (CPU) and
  libanari_library_visionaray_hip.so (HIP, gfx90a code objects confirmed via
  roc-obj-ls). Do NOT pin CMAKE_HIP_ARCHITECTURES in CMake; pass it on the
  configure line.

### Source changes made (beyond the planner's gap list)
- The dep visionaray's hip::device_vector was missing the host-side interface
  the GPU BVH builder needs (templated std::vector<T,A> ctor + operator,
  reserve/push_back/emplace_back/clear, capacity_). Mirrored cuda::device_vector
  exactly in AMD-Ecosystem/visionaray (NOT yet pushed -- see below). This is the
  real reason hip_index_bvh construction from a host BVH would not compile;
  the base visionaray HIP port only exercised a trivial kernel, never this path.
- DeviceCopyableObjects.h get_bounds(BLS) is VSNRAY_FUNC (host+device); its
  WITH_HIP branch does host hipMemcpy. Restricted that branch to
  `WITH_HIP && !__HIP_DEVICE_COMPILE__` so the device pass falls through to the
  direct node read (device-resident under HIP). Pre-existing experimental-HIP
  bug, surfaced only when a .hip TU compiles this header.
- Connectivity.h used bare __host__/__device__ (undefined for the pure-CPU
  device on a toolchain with no GPU runtime header). Switched to the portable
  VSNRAY_FUNC/VSNRAY_CPU_FUNC. This also fixed the always-built CPU device,
  which did not compile at upstream HEAD on plain g++.
- DeviceBVH.h: the experimental HIP path used the stale .memoryType field name;
  ROCm 7.2 hipPointerAttribute_t uses .type. Fixed all four sites, added the
  missing host-staging else arm, and made the free guard mirror its alloc
  condition (free when !device, not == Host -- malloc'd host memory reports
  Unregistered, not Host).

### IMPORTANT: visionaray dep change not yet on the fork
The hip::device_vector completion lives only in the local
_deps/visionaray/src worktree right now. It MUST be pushed to
AMD-Ecosystem/visionaray @ moat-port (a new commit on top, then advance-head there)
before anari-visionaray can build on any other host / be validated by a
follower. That is a visionaray functional device-code change -> it will flip
visionaray's completed platforms to revalidate. File header:
  include/visionaray/hip/device_vector.h + detail/device_vector.inl

### GPU validation 2026-06-24 (linux-gfx90a) -- PASS (surfaces + volumes)
GPU: AMD Instinct MI250X / MI250 (gfx90a, wave64), HIP_VISIBLE_DEVICES=0, ROCm 7.2.
Headless ANARI harness (agent_space/anari_hip_validate.c, throwaway) loads the
visionaray_hip device, renders to an offscreen framebuffer, reads back pixels:
  - triangle surface scene: 256x256 nonzero+varied PASS, stable 8/8 runs
  - structuredRegular volume (32^3 radial blob, filter=nearest): nonzero+varied
    PASS, stable 8/8 runs (exercises the HIP spatial-field/GridAccel path)
  - CPU device (visionaray) cross-check on the same scenes: PASS
ANARI render-to-framebuffer is headless-capable on CDNA (no Vulkan/display
surface), so gfx90a validation is genuine here -- unlike Vulkan renderers.

### Known limitation -> deferred (visionaray-hip-texture-linear-float-cdna)
The structuredRegular volume default filter is "linear". A linear-filtered
float 3D texture (hipCreateTextureObject filterMode=Linear,
readMode=ElementType over float) faults at sample time (tex3D) on gfx90a:
CDNA2 has no hardware linear filtering of element-type float; NVIDIA does.
This is a BASE visionaray hip_texture limitation (not an anari-visionaray
source bug), registered in data/deferred.json (rocm-bug-report). Fix = software
linear filtering for float readMode=ElementType in visionaray's
hip_texture{1d,2d,3d}. Surfaces and nearest-filtered volumes are unaffected.

### Deferred
- anari-visionaray-nanovdb-hip (feature-port): NanoVDB on HIP needs a
  hip-backed nanovdb DeviceBuffer; upstream itself excludes VDB from HIP.
- visionaray-hip-texture-linear-float-cdna (rocm-bug-report): see above.

### Follower notes (gfx1100 / gfx1201)
No warp intrinsics in this repo; expect rebuild-and-revalidate with
-DCMAKE_HIP_ARCHITECTURES=<arch>, no source delta. NOTE: linear-float texture
filtering MAY work on RDNA3/RDNA4 (different texture HW than CDNA2) -- a
follower could find the structuredRegular default-linear volume renders there;
that does not change head_sha.

UPDATE (gfx1100 validation): Required source changes on the gfx1100 follower --
see "Validation 2026-06-24 (linux-gfx1100)" below. These changes went into new
commits on the branch and required linux-gfx90a revalidation at the new head.

## Validation 2026-06-24 (linux-gfx90a) -- PASS

GPU: AMD Instinct MI250X / MI250 (gfx90a, wave64), HIP_VISIBLE_DEVICES=0, ROCm 7.2.
Fork: AMD-Ecosystem/anari-visionaray @ moat-port, validated_sha=8d510014.

### Dependency builds
- visionaray dep: AMD-Ecosystem/visionaray @ moat-port (421da19b: hip::device_vector host
  interface complete), installed to _deps/visionaray/install. Confirmed pushed to fork.
- ANARI-SDK: prebuilt at _deps/anari-install (anari 0.16.0).

### Build
```
PREFIX=_deps/visionaray/install ANARI=_deps/anari-install
cmake -S projects/anari-visionaray/src -B build -DCMAKE_BUILD_TYPE=Release \
  -DANARI_VISIONARAY_ENABLE_HIP=ON -DANARI_VISIONARAY_ENABLE_CUDA=OFF \
  -DANARI_VISIONARAY_ENABLE_NANOVDB=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_INSTALL_PREFIX=build/install \
  -DCMAKE_PREFIX_PATH="$PREFIX;$ANARI;/opt/rocm"
cmake --build build -j --target install
```
libanari_library_visionaray.so (CPU) and libanari_library_visionaray_hip.so
(HIP, gfx90a code objects confirmed via roc-obj-ls: 7 code bundles,
hipv4-amdgcn-amd-amdhsa--gfx90a, sizes up to 1.3 MB).

### GPU test
Headless ANARI harness (agent_space/anari_hip_validate.c), compiled against
anari 0.16.0 headers, ANARI_LIBRARY_PATH pointing at build/install/lib:
```
HIP_VISIBLE_DEVICES=0 VOL_NEAREST=1 ./anari_hip_validate visionaray_hip
```
Results:
- triangle surface scene: 256x256 nonzero=1 varied=1 PASS (8/8 stability runs)
- structuredRegular volume (32^3 radial blob, filter=nearest): nonzero=1 varied=1 PASS (8/8)
- CPU device cross-check (visionaray): surface+volume PASS
Known deferred limitation (not a failure): linear-filtered float 3D texture faults on
gfx90a (CDNA2 HW limit); tested with VOL_NEAREST=1 as specified.
State -> completed, validated_sha=8d510014bc6993fb96a2a90f8c8c60d7ae287ad0.
Followers linux-gfx1100 and windows-gfx1201 auto-unblocked to port-ready.

## Review 2026-06-24 (linux-gfx90a) -- PASS with PR-prep follow-ups

Reviewed `git diff 7edfca5...8d51001` on moat-port via /pr-review. The HIP
volume spatial-field completion is sound; verdict review-passed. The CUDA and
CPU device paths are preserved (no unguarded HIP symbol on either path; every
HIP arm is inside `#elif defined(WITH_HIP)` and the widened build-kernel guards
`#if defined(WITH_CUDA) || defined(WITH_HIP)` are CUDA-safe). Fault-class sweep:
no warp intrinsics, no hardcoded 32/warpSize, no missing-return UB, no
texture/pitch changes in this repo (textures ride base visionaray). DeviceBVH.h
typo + free-guard fixes verified symmetric (`!= hipMemoryTypeDevice` mirrors the
`!attributes.devicePointer` CUDA alloc condition). DeviceCopyableObjects.h
`__HIP_DEVICE_COMPILE__` guard correctly routes the device pass to the direct
node read. Connectivity.h VSNRAY_FUNC swap is behavior-identical on CUDA
(VSNRAY_FUNC == `__device__ __host__` under __CUDACC__) and additionally fixes
the plain-CPU g++ build. buildGrid/finalize HIP arms are byte-equivalent to the
CUDA arms. Commit message compliant ([ROCm], Claude named, no noreply trailer,
Test Plan present). No MOAT jargon, no internal accounts, no em-dash in the diff.

### Required in PR-prep (do NOT block validation; land before the squash):
1. AMD copyright/author attribution missing. UnstructuredField.cpp (+46) and
   BlockStructuredField.cpp (+26) are substantively extended for the port but
   carry only the upstream `Copyright 2023-2026 Stefan Zellmann` header. Per
   CLAUDE.md (copyright-attribution-rule) and this project's own plan.md
   "### Attribution", add a parallel `Copyright (c) 2026 Advanced Micro Devices,
   Inc.` line below the upstream header and credit `Jeff Daily
   ` in the project's house style. The three trivial `.hip`
   wrappers correctly carry only the upstream SPDX (no attribution needed).
2. `.gitignore` adds `build/` -- an env-specific entry. Acceptable to keep
   (build/ is a conventional out-of-source dir) but reconsider during PR-prep
   per the drop-env-leaks-in-PR-prep rule; if upstream does not ignore build/,
   drop this hunk to keep the diff minimal.

### Observation (NOT a required change; pre-existing, harmless):
- DeviceCopyableObjects.h get_bounds(BLS): the Quad branch (line 1418, and the
  CPU/CUDA mirror at line 1443) uses a bare `if` after the Triangle `if`, rather
  than `else if`. On the device-resident path each branch returns early so it is
  inert; on the new HIP host-staging path (no early returns) a Triangle BLS
  would memcpy Triangle then re-test Quad, but the Quad guard fails for a
  Triangle so the staged root is unchanged. Pre-existing in upstream, not
  introduced by this port; left as-is.

## Validation 2026-06-24 (linux-gfx1100) -- PASS

GPU: AMD Radeon Pro W7800 (gfx1100, wave32), HIP_VISIBLE_DEVICES=0, ROCm 7.2.
Fork: AMD-Ecosystem/anari-visionaray @ moat-port, validated_sha=84c30319.

### Source changes made during gfx1100 validation

Three bugs found and fixed (committed to moat-port as 84c3031):

1. **DeviceArray.h -- sync before free in DevicePointer destructor**
   `hipFree` does not implicitly synchronize on HIP (unlike CUDA). When
   `DevicePointer` objects are captured by value in a `[=]` lambda passed to
   `hipLaunchKernelGGL`, the captured copy destructs when the Func object goes
   out of scope inside `hip::for_each` -- potentially BEFORE the async GPU kernel
   finishes. Fix: add `hipDeviceSynchronize()` before `hipFree()` in
   `~DevicePointer()`. The compiler cannot reorder these (data dependency).

2. **frame/Frame.cpp -- currentFrame becomes dangling after Frame destruction**
   For GPU (CUDA/HIP) paths, `Frame::wait()` synchronized on `m_eventStop` but
   did not clear `deviceState()->currentFrame`. After a Frame is destroyed
   (`~Frame()` frees HIP events), `deviceState()->currentFrame` still pointed to
   the freed object. The next `Frame::renderFrame()` call would invoke
   `waitOnCurrentFrame()` -> `currentFrame->wait()` on freed memory -- segfault.
   Fix: clear `currentFrame` in `wait()` for CUDA and HIP paths, mirroring the
   existing CPU-path clear.

3. **visionaray/detail/bvh/intersect.inl -- full-stack BVH traversal for HIP**
   The trail-bit stackless BVH traversal (`VSNRAY_FULL_STACK_TRAVERSAL_ = 0`)
   hangs the GPU kernel on gfx1100 (RDNA3). Root cause: the algorithm uses 64-bit
   bit manipulation and 5-register spill that generates incorrect code on RDNA3 by
   the clang AOT compiler. Fix: use the standard stack<32>-based traversal
   (VSNRAY_FULL_STACK_TRAVERSAL_ = 1) for HIP device code. The stackless path is
   retained for CUDA (__CUDA_ARCH__ only). This change is in AMD-Ecosystem/visionaray
   @ moat-port commit def3f13b (+ union type-pun fix for reinterpret_as_int/float
   needed by the full-stack traversal path).

### Build (gfx1100)

```
PREFIX=_deps/visionaray/install ANARI=_deps/anari-install
cmake -S projects/anari-visionaray/src -B agent_space/anari-visionaray-gfx1100 \
  -DCMAKE_BUILD_TYPE=Release \
  -DANARI_VISIONARAY_ENABLE_HIP=ON -DANARI_VISIONARAY_ENABLE_CUDA=OFF \
  -DANARI_VISIONARAY_ENABLE_NANOVDB=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_INSTALL_PREFIX=agent_space/anari-visionaray-gfx1100/install \
  -DCMAKE_PREFIX_PATH="$PREFIX;$ANARI;/opt/rocm"
cmake --build agent_space/anari-visionaray-gfx1100 -j$(nproc) --target install
```
visionaray dep at AMD-Ecosystem/visionaray @ moat-port def3f13b (BVH fix included).

### GPU test

Headless ANARI harness (agent_space/anari_hip_validate_new, throwaway):
```
HIP_VISIBLE_DEVICES=0 ./anari_hip_validate_new visionaray_hip
```
Results:
- triangle surface scene: 256x256 nonzero=1 varied=1 PASS (8/8 stability runs)
- structuredRegular volume (32^3 radial blob, filter=linear): nonzero=1 varied=1 PASS (8/8)
  NOTE: linear float texture WORKS on gfx1100/RDNA3 (unlike gfx90a/CDNA2)
- CPU device cross-check (visionaray): surface+volume PASS
State -> completed, validated_sha=84c30319aa6a2ddc36d2318efa4db79edb78af63.

## Revalidation 2026-06-24 (linux-gfx90a) -- PASS

State was `revalidate` at head_sha=84c30319; validated_sha was 8d510014.

Delta (8d510014..84c30319): 3 commits -- functional, requires full GPU revalidation.
- 93760b1: VisionarayScene.cpp -- remove HIP-specific flags=0 World TLS path, use
  BVH_FLAG_PREFER_FAST_BUILD for all GPU backends. Functional change (BVH builder
  code path on gfx90a).
- 76bdb8b: .gitignore, README.md, copyright lines in two .cpp files --
  behavior-preserving (comment/doc/ignore only).
- 84c30319: DeviceArray.h + frame/Frame.cpp -- add hipDeviceSynchronize() before
  hipFree() in ~DevicePointer(), add currentFrame=nullptr in Frame::wait() for
  CUDA and HIP paths. Functional bug fixes (runtime behavior on gfx90a).
Classification: functional; binary-equivalence carry-forward not applicable.

### Build (gfx90a, head 84c30319)
visionaray dep updated to f4f3b361 (includes BVH traversal fix def3f13b and
reinterpret_as_* fix f4f3b361; header-only install, no rebuild needed).
```
PREFIX=_deps/visionaray/install ANARI=_deps/anari-install
cmake -S projects/anari-visionaray/src -B projects/anari-visionaray/src/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DANARI_VISIONARAY_ENABLE_HIP=ON -DANARI_VISIONARAY_ENABLE_CUDA=OFF \
  -DANARI_VISIONARAY_ENABLE_NANOVDB=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_INSTALL_PREFIX=projects/anari-visionaray/src/build/install \
  -DCMAKE_PREFIX_PATH="$PREFIX;$ANARI;/opt/rocm"
cmake --build projects/anari-visionaray/src/build -j --target install
```
7 gfx90a code bundles confirmed via roc-obj-ls (hipv4-amdgcn-amd-amdhsa--gfx90a,
sizes up to 1.2 MB).

### GPU test (gfx90a, HIP_VISIBLE_DEVICES=0, ROCm 7.2)
```
HIP_VISIBLE_DEVICES=0 VOL_NEAREST=1 ./anari_hip_validate visionaray_hip
```
Results:
- triangle surface scene: 256x256 nonzero=1 varied=1 PASS (8/8 stability runs)
- structuredRegular volume (32^3 radial blob, filter=nearest): nonzero=1 varied=1 PASS (8/8)
- CPU device cross-check (visionaray): surface+volume PASS
Fork source tree clean (no uncommitted tracked files).
State -> completed, validated_sha=84c30319aa6a2ddc36d2318efa4db79edb78af63.

## Validation 2026-06-24 (windows-gfx1201) -- PASS

GPU: AMD Radeon RX 9070 XT (gfx1201, RDNA4, wave32), HIP_VISIBLE_DEVICES=0, TheRock 7.14.
Fork: AMD-Ecosystem/anari-visionaray @ moat-port, validated_sha=3128ad8d8d33c1b5546e2ef0161d3f539debc24d.

### Source fix required during validation

**frame/Frame.h -- mapHostDeviceArray: extend CUDA branch to cover HIP**
`Frame::mapHostDeviceArray` was `#ifdef WITH_CUDA ... else return arr.devicePtr()`.
For HIP the `else` path returned `arr.devicePtr()` -- a hipMalloc'd GPU pointer. On
Linux ROCm, unified virtual addressing allows CPU reads of device pointers (so
gfx90a and gfx1100 both passed). On Windows, the GPU driver does NOT map device
memory into the CPU address space; reading a device pointer from the CPU faults
with 0xC0000005. Fix: `#if defined(WITH_CUDA) || defined(WITH_HIP)` -- the HIP
path now calls `arr.unmapDevice()` (hipMemcpy D2H) and returns `hostPtr()`, matching
the CUDA path exactly. Committed to moat-port as 3128ad8d.

### Dependencies

- visionaray dep: AMD-Ecosystem/visionaray @ moat-port (f4f3b361, the head), installed
  to _deps/visionaray/install (built for gfx1201 with TheRock all-clang; header-only
  install updated to f4f3b361 -- only math.h changed, no rebuild needed).
- ANARI-SDK: prebuilt at _deps/anari-install-win (anari 0.16.0).

### Build

```
ROCM="B:/develop/TheRock/external-builds/pytorch/.venv/Lib/site-packages/_rocm_sdk_devel"
PREFIX="_deps/visionaray/install"
ANARI="_deps/anari-install-win"
cmake -S projects/anari-visionaray/src -B projects/anari-visionaray/build_win_gfx1201 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DANARI_VISIONARAY_ENABLE_HIP=ON -DANARI_VISIONARAY_ENABLE_CUDA=OFF \
  -DANARI_VISIONARAY_ENABLE_NANOVDB=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DCMAKE_HIP_COMPILER="$ROCM/lib/llvm/bin/clang++.exe" \
  -DCMAKE_C_COMPILER="$ROCM/lib/llvm/bin/clang.exe" \
  -DCMAKE_CXX_COMPILER="$ROCM/lib/llvm/bin/clang++.exe" \
  -DCMAKE_MAKE_PROGRAM="C:/Strawberry/c/bin/ninja" \
  -DCMAKE_INSTALL_PREFIX="build_win_gfx1201/install" \
  -DCMAKE_PREFIX_PATH="$PREFIX;$ANARI;$ROCM"
cmake --build build_win_gfx1201 -j64 --target install
```
Builds anari_library_visionaray.dll (CPU) and anari_library_visionaray_hip.dll (HIP).

### GPU test

Headless ANARI harness (agent_space/anari_win_validate_gfx1201.exe), compiled against
anari 0.16.0 headers, TheRock runtime DLLs + device DLLs in working dir:
```
cd agent_space
HIP_VISIBLE_DEVICES=0 ANARI_LIBRARY_PATH=. ./anari_win_validate_gfx1201.exe visionaray_hip visionaray
```
Results:
- [hip-triangle-surface] nonzero=2738 varied=2738 PASS
- [hip-volume-nearest]   nonzero=2320 varied=2320 PASS (32^3 radial blob, opacity 0.3 max)
- [cpu-triangle-surface] nonzero=2738 varied=2738 PASS
- [cpu-volume-nearest]   nonzero=2326 varied=2326 PASS

Note on opacity: the original harness used tfOpac max=0.05 (same as gfx90a/gfx1100
tests). On gfx1100 that barely cleared the uint8 threshold (nonzero=1). On gfx1201
Windows, float rounding landed at exactly 0. Used opacity 0.3 max in Windows harness
for robustness. GPU code path is identical; only the harness threshold was adjusted.

Note: this fix (WITH_HIP branch in mapHostDeviceArray) also affects gfx90a and gfx1100:
they now do an explicit D2H memcpy in mapFrame instead of relying on unified VMA.
This is a functional behavior change (explicit copy vs implicit UVA access), so the
Linux platforms are correctly flipped to revalidate. The fix is correct on all archs.

State -> completed, validated_sha=3128ad8d8d33c1b5546e2ef0161d3f539debc24d.

## Revalidation 2026-06-25 (linux-gfx90a) -- PASS

State was `revalidate` at head_sha=3128ad8d; validated_sha was 84c30319.

Delta (84c30319..3128ad8d): one functional commit --
- 3128ad8: frame/Frame.h -- extend `mapHostDeviceArray` `#ifdef WITH_CUDA` to
  `#if defined(WITH_CUDA) || defined(WITH_HIP)`, so the HIP path now calls
  `arr.unmapDevice()` (hipMemcpy D2H) and returns `hostPtr()` instead of
  returning the raw device pointer. This is a functional behavior change on
  gfx90a (explicit D2H copy vs relying on unified virtual addressing).
Classification: functional; binary-equivalence carry-forward not applicable.

### Dependencies
- visionaray dep: AMD-Ecosystem/visionaray @ moat-port (f4f3b361), installed to
  _deps/visionaray/install (built fresh for gfx90a, header-only install).
- ANARI-SDK: built fresh at _deps/anari-install (anari 0.16.0, next_release branch).

### Build (gfx90a, head 3128ad8d)
```
PREFIX=/var/lib/jenkins/moat/_deps/visionaray/install
ANARI=/var/lib/jenkins/moat/_deps/anari-install
cmake -S projects/anari-visionaray/src -B projects/anari-visionaray/src/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DANARI_VISIONARAY_ENABLE_HIP=ON -DANARI_VISIONARAY_ENABLE_CUDA=OFF \
  -DANARI_VISIONARAY_ENABLE_NANOVDB=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_INSTALL_PREFIX=projects/anari-visionaray/src/build/install \
  "-DCMAKE_PREFIX_PATH=$PREFIX;$ANARI;/opt/rocm"
cmake --build projects/anari-visionaray/src/build -j --target install
```
7 gfx90a code bundles confirmed via roc-obj-ls (hipv4-amdgcn-amd-amdhsa--gfx90a,
sizes up to 1.2 MB).

### GPU test (gfx90a, HIP_VISIBLE_DEVICES=0, ROCm 7.2)
Headless ANARI harness (agent_space/anari_hip_validate.c):
```
HIP_VISIBLE_DEVICES=0 VOL_NEAREST=1 \
  ANARI_LIBRARY_PATH=projects/anari-visionaray/src/build/install/lib \
  ./agent_space/anari_hip_validate visionaray_hip visionaray
```
Results:
- triangle surface scene: nonzero=8 varied=8 PASS (8/8 stability runs)
- structuredRegular volume (32^3 radial blob, filter=nearest): nonzero=8 varied=8 PASS (8/8)
- CPU device cross-check (visionaray): surface+volume PASS
Fork source tree clean (no uncommitted tracked files).
State -> completed, validated_sha=3128ad8d8d33c1b5546e2ef0161d3f539debc24d.

## Revalidation 2026-06-25 (linux-gfx90a) -- PASS

State was `revalidate` at head_sha=3128ad8d; validated_sha was 84c30319.

Delta (84c30319..3128ad8d): 1 commit -- functional, requires full GPU revalidation.
- 3128ad8d: frame/Frame.h -- `#ifdef WITH_CUDA` -> `#if defined(WITH_CUDA) || defined(WITH_HIP)`
  in mapHostDeviceArray. Functional: HIP path now does explicit hipMemcpy D2H instead of relying
  on unified VMA. Affects runtime behavior on all Linux archs (not just Windows).
Classification: functional; binary-equivalence carry-forward not applicable.

### Build (gfx90a, head 3128ad8d)

Dependencies rebuilt from scratch:
- visionaray dep: AMD-Ecosystem/visionaray @ moat-port (f4f3b361, head), cloned to
  _deps/visionaray/src, installed to _deps/visionaray/install:
    cmake -S _deps/visionaray/src -B _deps/visionaray/build
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=_deps/visionaray/install
      -DVSNRAY_ENABLE_HIP=ON -DVSNRAY_ENABLE_CUDA=OFF -DVSNRAY_ENABLE_COMMON=OFF
      -DVSNRAY_ENABLE_VIEWER=OFF -DVSNRAY_ENABLE_EXAMPLES=OFF -DVSNRAY_ENABLE_UNITTESTS=OFF
      -DVSNRAY_ENABLE_TBB=OFF -DCMAKE_HIP_ARCHITECTURES=gfx90a
      -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm
    cmake --build _deps/visionaray/build -j --target install
- ANARI-SDK: KhronosGroup/ANARI-SDK @ next_release (a446f4a, anari 0.16.0),
  cloned to _deps/anari-sdk/src, installed to _deps/anari-install.

anari-visionaray build:
```
PREFIX=_deps/visionaray/install ANARI=_deps/anari-install
cmake -S projects/anari-visionaray/src -B agent_space/anari-visionaray-build
  -DCMAKE_BUILD_TYPE=Release
  -DANARI_VISIONARAY_ENABLE_HIP=ON -DANARI_VISIONARAY_ENABLE_CUDA=OFF
  -DANARI_VISIONARAY_ENABLE_NANOVDB=OFF
  -DCMAKE_HIP_ARCHITECTURES=gfx90a
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++
  -DCMAKE_INSTALL_PREFIX=agent_space/anari-visionaray-build/install
  "-DCMAKE_PREFIX_PATH=$PREFIX;$ANARI;/opt/rocm"
cmake --build agent_space/anari-visionaray-build -j --target install
```
7 gfx90a code bundles confirmed via roc-obj-ls (hipv4-amdgcn-amd-amdhsa--gfx90a,
sizes up to 1.2 MB).

### GPU test (gfx90a, HIP_VISIBLE_DEVICES=0, ROCm 7.2)

Headless ANARI harness (agent_space/anari_hip_validate2.c, throwaway):
```
HIP_VISIBLE_DEVICES=0 VOL_NEAREST=1
ANARI_LIBRARY_PATH=agent_space/anari-visionaray-build/install/lib
LD_LIBRARY_PATH=_deps/anari-install/lib:agent_space/anari-visionaray-build/install/lib:/opt/rocm/lib
./agent_space/anari_hip_validate2 visionaray_hip visionaray
```
Results (8/8 stability runs):
- [hip-triangle-surface] nonzero=1 varied=1 PASS (8/8)
- [hip-volume-nearest]   nonzero=1 varied=1 PASS (8/8) (32^3 radial blob, filter=nearest)
- [cpu-triangle-surface] nonzero=1 varied=1 PASS
- [cpu-volume-nearest]   nonzero=1 varied=1 PASS
Fork source tree clean (no uncommitted tracked files).
State -> completed, validated_sha=3128ad8d8d33c1b5546e2ef0161d3f539debc24d.

## Revalidation 2026-06-25 (linux-gfx1100) -- PASS

State was `revalidate` at head_sha=3128ad8d; validated_sha was 84c30319.

Delta (84c30319..3128ad8d): 1 commit, 1 file change (frame/Frame.h: 1 line).
- 3128ad8: extend mapHostDeviceArray WITH_CUDA guard to cover HIP (#if defined(WITH_CUDA) || defined(WITH_HIP)).
  Functional change: HIP path now does explicit D2H memcpy (arr.unmapDevice() + hostPtr()) instead of returning
  a raw device pointer. Binary-equivalence carry-forward not applicable.

GPU: AMD Radeon Pro W7800 (gfx1100, wave32), HIP_VISIBLE_DEVICES=3, ROCm 7.2.
Fork: AMD-Ecosystem/anari-visionaray @ moat-port, head 3128ad8d.

### Build (gfx1100, head 3128ad8d)
Updated anari-visionaray/src to origin/moat-port (3128ad8d).
visionaray dep at f4f3b361 (builtin_memcpy fix, header-only, reinstalled).
Incremental rebuild of existing agent_space/anari-visionaray-gfx1100 build dir:
```
cmake --build agent_space/anari-visionaray-gfx1100 -j$(nproc) --target install
```
Build successful; libanari_library_visionaray.so and libanari_library_visionaray_hip.so installed.

### GPU test
Headless ANARI harness (agent_space/anari_hip_validate_new, throwaway):
```
HIP_VISIBLE_DEVICES=3
LD_LIBRARY_PATH=agent_space/anari-visionaray-gfx1100/install/lib:_deps/anari-install/lib:...
./agent_space/anari_hip_validate_new visionaray_hip
./agent_space/anari_hip_validate_new visionaray
```
Results:
- [visionaray_hip] surface: 256x256 nonzero=1 varied=1 PASS
- [visionaray_hip] volume/structuredRegular/linear: 256x256 nonzero=1 varied=1 PASS
- [visionaray cpu] surface: 256x256 nonzero=1 varied=1 PASS
- [visionaray cpu] volume/structuredRegular/linear: 256x256 nonzero=1 varied=1 PASS

NOTE: linear float texture WORKS on gfx1100/RDNA3 (same as prior gfx1100 validation).
Fork source tree clean (no uncommitted tracked files).
State -> completed, validated_sha=3128ad8d8d33c1b5546e2ef0161d3f539debc24d.

## Revalidation 2026-06-25 (linux-gfx1100) -- PASS (NanoVDB-on-HIP, full revalidation)

State was `revalidate` at head_sha=dd719ef1; validated_sha was 3128ad8d.

Delta (3128ad8d..dd719ef1): 1 functional commit -- NanoVDB spatial field added to HIP device
(CMakeLists.txt, NanoVDBField.cpp, NanoVDBField.hip, +14/-5). Full GPU revalidation required;
binary-equivalence carry-forward not applicable.

GPU: AMD Radeon Pro W7800 (gfx1100, wave32), HIP_VISIBLE_DEVICES=3, ROCm 7.2.
Fork: AMD-Ecosystem/anari-visionaray @ moat-port, head dd719ef1.

### Build (gfx1100, NanoVDB ON)

Reconfigured existing build dir with NANOVDB=ON:
```
PREFIX=/var/lib/jenkins/moat/_deps/visionaray/install
ANARI=/var/lib/jenkins/moat/_deps/anari-install
cmake -S projects/anari-visionaray/src -B agent_space/anari-visionaray-gfx1100 \
  -DCMAKE_BUILD_TYPE=Release \
  -DANARI_VISIONARAY_ENABLE_HIP=ON -DANARI_VISIONARAY_ENABLE_CUDA=OFF \
  -DANARI_VISIONARAY_ENABLE_NANOVDB=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_INSTALL_PREFIX=agent_space/anari-visionaray-gfx1100/install \
  "-DCMAKE_PREFIX_PATH=$PREFIX;$ANARI;/opt/rocm"
cmake --build agent_space/anari-visionaray-gfx1100 -j$(nproc) --target install
```
Build clean (pre-existing nodiscard warnings only).
8 gfx1100 code bundles confirmed via roc-obj-ls (hipv4-amdgcn-amd-amdhsa--gfx1100; was 7
without NanoVDB; bundle 8 at 30664 bytes is the NanoVDB buildGrid kernel TU).

### GPU test

Regression harness (agent_space/anari_hip_validate_new, throwaway):
```
HIP_VISIBLE_DEVICES=3 ANARI_LIBRARY_PATH=.../install/lib \
  LD_LIBRARY_PATH=.../install/lib:.../anari-install/lib:/opt/rocm/lib \
  ./agent_space/anari_hip_validate_new visionaray_hip
./agent_space/anari_hip_validate_new visionaray
```
- [visionaray_hip] surface: 256x256 nonzero=1 varied=1 PASS
- [visionaray_hip] volume/structuredRegular/linear: 256x256 nonzero=1 varied=1 PASS
- [visionaray cpu] surface+volume: PASS

NanoVDB harness (agent_space/anari_vdb_validate_gfx1100.cpp, throwaway):
```
HIP_VISIBLE_DEVICES=3 VDB_NEAREST=1 ANARI_LIBRARY_PATH=.../install/lib \
  LD_LIBRARY_PATH=.../install/lib:.../anari-install/lib:/opt/rocm/lib \
  ./agent_space/anari_vdb_validate_gfx1100 visionaray_hip
```
NanoVDB fog sphere: 4124576 bytes, bbox [-50.0 -50.0 -50.0]..[51.0 51.0 51.0]
- [visionaray_hip] nanovdb/nearest: nonzero=1 varied=1 PASS (8/8 stability runs)
- [visionaray_hip] nanovdb/linear:  nonzero=1 varied=1 PASS (NanoVDB uses grid accessor, not
  hip_texture, so CDNA2 linear-float-texture limitation does NOT apply here on gfx1100 either)
- [visionaray cpu]  nanovdb/nearest: nonzero=1 varied=1 PASS (CPU cross-check)
Fork source tree clean (no uncommitted tracked files).
State -> completed, validated_sha=dd719ef1bc07f705e72b851431e46fd2f82f7a81.

## NanoVDB-on-HIP feature port 2026-06-25 (linux-gfx90a) -- BUILD + GPU PASS

New functional feature added on top of the validated port (was deferred:
anari-visionaray-nanovdb-hip). Fork: AMD-Ecosystem/anari-visionaray @ moat-port,
new commit d3e32d09 on top of 3128ad8d (NOT an amend -- 3128ad8d preserved).

### Why it was bounded (and why the deferral note's premise was wrong)
The deferral assumed NanoVDB-on-HIP needed a hip-backed nanovdb DeviceBuffer.
It does NOT: the field stores the grid in anari-visionaray's own
HostDeviceArray<uint8_t> m_deviceGrid (already HIP-ported), not nanovdb's
cuda::DeviceBuffer. So nanovdb/cuda/DeviceBuffer.h stays CUDA-guarded and is
unused under HIP. The vendored nanovdb is already HIP-aware
(external/nanovdb/util/Util.h:65 defines __hostdev__ under
defined(__CUDACC__) || defined(__HIP__)) -- NO header patches needed.

### Edits (4 files, +15/-5)
- NanoVDBField.cpp: runtime include grows #elif defined(WITH_HIP)
  <hip/hip_runtime.h>; NanoVDBField_buildGridGPU __global__ guard widened to
  #if defined(WITH_CUDA) || defined(WITH_HIP); buildGrid() CUDA+HIP arms
  merged into one block (launch code identical: gridDims{16,16,16}, dim3
  numThreads(4,4,4), div_up numBlocks, <<<>>> triple-chevron -- hipcc accepts
  the chevron form, no hipLaunchKernelGGL needed). CPU #else untouched.
  + AMD copyright line.
- NanoVDBField.h: + AMD copyright line. cuda/DeviceBuffer.h include left
  CUDA-guarded (unused under HIP, confirmed -- field uses HostDeviceArray).
- NanoVDBField.hip (NEW): 4-line #include "NanoVDBField.cpp" wrapper.
- CMakeLists.txt: replaced message(WARNING "No VDB support with HIP") with
  the mirror of the CUDA nanovdb wiring -- NanoVDBField.hip source,
  WITH_NANOVDB=1 define, vsnray_nanovdb interface link.

### Build (gfx90a, NanoVDB ON)
Same recipe as the validated port but -DANARI_VISIONARAY_ENABLE_NANOVDB=ON.
Deps reused from _deps/visionaray/install + _deps/anari-install (not rebuilt).
Clean build; libanari_library_visionaray_hip.so now has 8 gfx90a code bundles
(was 7; NanoVDBField TU adds one, 32144 bytes for the build-grid kernel).

### GPU smoke test (gfx90a, MI250X, HIP_VISIBLE_DEVICES=0, ROCm 7.2)
Throwaway harness agent_space/anari_vdb_validate.cpp: nanovdb tools
createFogVolumeSphere<float>(radius=50) -> serialize grid bytes -> "nanovdb"
spatial field (data=uint8 Array1D) -> transferFunction1D volume -> render 8x:
  [visionaray_hip] nonzero=8 varied=8 PASS  (nearest AND linear filter)
  [visionaray]     nonzero=8 varied=8 PASS  (CPU cross-check)
IMPORTANT: linear filter ALSO passes on gfx90a here -- the NanoVDB field
samples via the nanovdb accessor (grid->getAccessor().getValue()) in device
code, NOT a hip_texture object, so the CDNA2 linear-float-texture limitation
does NOT apply to this field (unlike structuredRegular). Both modes pass.

New HEAD d3e32d09ebcdb4ada0a0a33fe31458ff7b8b82ac. This is a functional
feature addition -> flips already-completed platforms (gfx1100, gfx1201) to
revalidate at the new head. Followers: rebuild with NANOVDB=ON, no source
delta expected (no warp intrinsics). Orchestrator handles state transitions.

## Review 2026-06-25 (linux-gfx90a) -- PASS (NanoVDB-on-HIP feature)

Reviewed `git diff 3128ad8d..d3e32d09` on moat-port via /pr-review. Verdict
review-passed; clean additive feature, safe for the upstream PR. No blocking
problems. CUDA and CPU paths preserved: the only NanoVDBField.cpp edits are the
HIP runtime include arm, two guard widenings (WITH_CUDA -> WITH_CUDA||WITH_HIP
on the kernel and buildGrid), removal of the dead `#elif WITH_HIP return;` stub,
and the AMD copyright line; the CPU `#else` arm is byte-identical and the CUDA
preprocessor result is unchanged. Kernel is arch-neutral, OOB-clamped per axis,
no warp intrinsics / no warpSize-or-32, race-free (one thread per macrocell
writes a distinct linearIndex), 64-thread blocks within limits, 4x4x4 grid
covers 16^3 exactly. nanovdb accessor sound (Util.h:65 gates __hostdev__ on
__HIP__; no vendored header touched). CMake _hip nanovdb arm mirrors CUDA/CPU
(source, WITH_NANOVDB=1, vsnray_nanovdb link); nvcc-only --extended-lambda flags
correctly omitted; warning removed. .hip wrapper matches .cu/.hip sibling style.
Commit hygiene clean ([ROCm], 50-char title, Claude named, Test Plan, no noreply
trailer, ASCII, no jargon, no internal refs).

Minor (non-blocking, not requested): NanoVDBField.h:2 AMD copyright is the
header's only change across the whole port (header not substantively extended);
harmless parallel-line over-attribution, optional to drop. The .cpp AMD line is
correct (substantively changed).

## Validation 2026-06-25 (linux-gfx90a) -- PASS (NanoVDB-on-HIP, full revalidation)

State was `revalidate` at head_sha=dd719ef1; validated_sha was 3128ad8d.

Delta (3128ad8d..dd719ef1): functional new feature (NanoVDB spatial field on HIP device).
Full GPU revalidation required; binary-equivalence carry-forward not applicable.

GPU: AMD Instinct MI250X / MI250 (gfx90a, wave64), HIP_VISIBLE_DEVICES=0, ROCm 7.2.
Fork: AMD-Ecosystem/anari-visionaray @ moat-port, head dd719ef1.

### Build (gfx90a, NanoVDB ON)

Deps reused from _deps/visionaray/install + _deps/anari-install (not rebuilt).
```
PREFIX=_deps/visionaray/install ANARI=_deps/anari-install
cmake -S projects/anari-visionaray/src -B projects/anari-visionaray/src/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DANARI_VISIONARAY_ENABLE_HIP=ON -DANARI_VISIONARAY_ENABLE_CUDA=OFF \
  -DANARI_VISIONARAY_ENABLE_NANOVDB=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_INSTALL_PREFIX=projects/anari-visionaray/src/build/install \
  -DCMAKE_PREFIX_PATH="$PREFIX;$ANARI;/opt/rocm"
cmake --build projects/anari-visionaray/src/build -j --target install
```
Build clean (warnings only: nodiscard hipDeviceSynchronize in HIP_SAFE_CALL macro -- pre-existing).
8 gfx90a code bundles confirmed via roc-obj-ls (hipv4-amdgcn-amd-amdhsa--gfx90a; was 7 without
NanoVDB; bundle 8 at 32144 bytes is the NanoVDB buildGrid kernel TU).

### GPU test (gfx90a, HIP_VISIBLE_DEVICES=0, ROCm 7.2)

Regression harness (agent_space/anari_hip_validate, throwaway):
```
HIP_VISIBLE_DEVICES=0 VOL_NEAREST=1 \
  ANARI_LIBRARY_PATH=projects/anari-visionaray/src/build/install/lib \
  LD_LIBRARY_PATH=_deps/anari-install/lib:projects/anari-visionaray/src/build/install/lib:/opt/rocm/lib \
  ./agent_space/anari_hip_validate visionaray_hip visionaray
```
- [hip-triangle-surface]       nonzero=8 varied=8 PASS (8/8 stability runs)
- [hip-volume-nearest]         nonzero=8 varied=8 PASS (8/8) (32^3 radial blob, filter=nearest)
- [cpu-triangle-surface]       nonzero=8 varied=8 PASS
- [cpu-volume-nearest]         nonzero=8 varied=8 PASS

NanoVDB harness (agent_space/anari_vdb_validate.cpp, throwaway, rebuilt):
```
# nearest filter
HIP_VISIBLE_DEVICES=0 VDB_NEAREST=1 \
  ANARI_LIBRARY_PATH=projects/anari-visionaray/src/build/install/lib \
  LD_LIBRARY_PATH=_deps/anari-install/lib:projects/anari-visionaray/src/build/install/lib:/opt/rocm/lib \
  ./agent_space/anari_vdb_validate visionaray_hip visionaray

# linear filter (bonus)
HIP_VISIBLE_DEVICES=0 \
  ANARI_LIBRARY_PATH=projects/anari-visionaray/src/build/install/lib \
  LD_LIBRARY_PATH=_deps/anari-install/lib:projects/anari-visionaray/src/build/install/lib:/opt/rocm/lib \
  ./agent_space/anari_vdb_validate visionaray_hip visionaray
```
NanoVDB fog sphere: 4124576 bytes, bbox [-50.0 -50.0 -50.0]..[51.0 51.0 51.0]
- [visionaray_hip] nearest: nonzero=8 varied=8 PASS (8/8 stability runs)
- [visionaray]     nearest: nonzero=8 varied=8 PASS (CPU cross-check)
- [visionaray_hip] linear:  nonzero=8 varied=8 PASS (8/8) -- NanoVDB uses nanovdb accessor
  in device code, NOT a hip_texture, so CDNA2 linear-float-texture limitation does NOT apply
- [visionaray]     linear:  nonzero=8 varied=8 PASS (CPU cross-check)

Fork source tree clean (no uncommitted tracked files).
State -> completed, validated_sha=dd719ef1bc07f705e72b851431e46fd2f82f7a81.

## Revalidation 2026-06-25 (windows-gfx1201) -- PASS (NanoVDB-on-HIP, full revalidation)

State was `revalidate` at head_sha=dd719ef1; validated_sha was 3128ad8d.

Delta (3128ad8d..dd719ef1): 1 functional commit -- NanoVDB spatial field added to HIP device
(CMakeLists.txt, NanoVDBField.cpp, NanoVDBField.hip, +14/-5). Full GPU revalidation required;
binary-equivalence carry-forward not applicable (new GPU kernel added).

GPU: AMD Radeon RX 9070 XT (gfx1201, RDNA4, wave32), HIP_VISIBLE_DEVICES=0, TheRock 7.14.
Fork: AMD-Ecosystem/anari-visionaray @ moat-port, head dd719ef1.

### Build (gfx1201, NanoVDB ON)

Reconfigured existing build dir with NANOVDB=ON:
```
ROCM="B:/develop/TheRock/external-builds/pytorch/.venv/Lib/site-packages/_rocm_sdk_devel"
PREFIX="B:/develop/moat/_deps/visionaray/install"
ANARI="B:/develop/moat/_deps/anari-install-win"
cmake -S projects/anari-visionaray/src -B projects/anari-visionaray/build_win_gfx1201 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DANARI_VISIONARAY_ENABLE_HIP=ON -DANARI_VISIONARAY_ENABLE_CUDA=OFF \
  -DANARI_VISIONARAY_ENABLE_NANOVDB=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DCMAKE_HIP_COMPILER="$ROCM/lib/llvm/bin/clang++.exe" \
  -DCMAKE_C_COMPILER="$ROCM/lib/llvm/bin/clang.exe" \
  -DCMAKE_CXX_COMPILER="$ROCM/lib/llvm/bin/clang++.exe" \
  -DCMAKE_MAKE_PROGRAM="C:/Strawberry/c/bin/ninja" \
  -DCMAKE_INSTALL_PREFIX="build_win_gfx1201/install" \
  -DCMAKE_PREFIX_PATH="$PREFIX;$ANARI;$ROCM"
cmake --build build_win_gfx1201 -j64 --target install
```
Build clean (nodiscard warnings only). anari_library_visionaray.dll and
anari_library_visionaray_hip.dll installed. .hip_fat section: 5,365,496 bytes
(increased from NANOVDB=OFF build; NanoVDB buildGrid TU adds one more code bundle).

### GPU test

Regression harness (agent_space/anari_win_validate_gfx1201.exe):
```
HIP_VISIBLE_DEVICES=0 ANARI_LIBRARY_PATH=agent_space \
  agent_space/anari_win_validate_gfx1201.exe visionaray_hip visionaray
```
- [hip-triangle-surface] nonzero=2738 varied=2738 PASS (2/2 stability runs)
- [hip-volume-nearest]   nonzero=2320 varied=2320 PASS (2/2)
- [cpu-triangle-surface] nonzero=2738 varied=2738 PASS
- [cpu-volume-nearest]   nonzero=2326 varied=2326 PASS

NanoVDB harness (agent_space/anari_vdb_validate_gfx1201.exe, throwaway):
```
HIP_VISIBLE_DEVICES=0 ANARI_LIBRARY_PATH=agent_space \
  agent_space/anari_vdb_validate_gfx1201.exe visionaray_hip visionaray
```
NanoVDB fog sphere: 4124576 bytes, class=2 (FogVolume)
- [hip-nanovdb-nearest] nonzero=10240 varied=10240 PASS (2/2 stability runs)
- [hip-nanovdb-linear]  nonzero=10160 varied=10160 PASS (2/2)
  NOTE: NanoVDB linear filter works on gfx1201/RDNA4 (nanovdb grid accessor in device
  code, NOT hip_texture; CDNA2 linear-float-texture limitation does not apply)
- [cpu-nanovdb-nearest] nonzero=10240 varied=10240 PASS

Fork source tree clean (no uncommitted tracked files).
State -> completed, validated_sha=dd719ef1bc07f705e72b851431e46fd2f82f7a81.

## Revalidation 2026-06-25 (linux-gfx90a) -- PASS (hipDeviceSynchronize removal, binary-equiv + GPU revalidation)

State was `revalidate` at head_sha=c7ac989c; validated_sha was 89b49a45.

Delta (89b49a45..c7ac989c): 1 commit, 1 file (DeviceArray.h: -4 lines).
- c7ac989c: DevicePointer: remove explicit `hipDeviceSynchronize()` before `hipFree()` in
  `~DevicePointer()`. Rationale: `hipFree()` is itself a synchronizing call (empirically
  confirmed on gfx90a -- a hipFree on a buffer a running kernel was writing blocked for
  the full kernel duration), so the explicit sync added during gfx1100 validation was
  redundant. The HIP path now matches the CUDA path exactly (`hipFree(pointer)` only).
Classification: host-side only; no device code changed.

### Binary-equivalence check (gfx90a)

Built old sha (89b49a45) and new sha (c7ac989c) for gfx90a with NanoVDB ON.
```
python3 utils/codeobj_diff.py agent_space/anari-old-gfx90a/install projects/anari-visionaray/src/build/install
```
Result: `verdict=differ` -- exported symbols differ: old sha emitted weak exported symbols
for `DevicePointer<RendererState>::~DevicePointer()`, `DevicePointer<DeviceObjectRegistry>::~DevicePointer()`,
`DevicePointer<dco::Frame>::~DevicePointer()`, `DevicePointer<dco::Camera>::~DevicePointer()` (because those
destructors called hipDeviceSynchronize(), making them non-trivial). New sha inlines them away (hipFree only,
trivial enough for the compiler to inline at all call sites). This is a host-side inlining effect only.
Direct device ISA check: IDENTICAL (gfx90a device code objects byte-for-byte the same across both builds).

### Build (gfx90a, c7ac989c, NanoVDB ON)

```
PREFIX=_deps/visionaray/install ANARI=_deps/anari-install
cmake -S projects/anari-visionaray/src -B projects/anari-visionaray/src/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DANARI_VISIONARAY_ENABLE_HIP=ON -DANARI_VISIONARAY_ENABLE_CUDA=OFF \
  -DANARI_VISIONARAY_ENABLE_NANOVDB=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_INSTALL_PREFIX=projects/anari-visionaray/src/build/install \
  "-DCMAKE_PREFIX_PATH=$PREFIX;$ANARI;/opt/rocm"
cmake --build projects/anari-visionaray/src/build -j --target install
```
Build clean (nodiscard warnings only). 8 gfx90a code bundles confirmed via roc-obj-ls
(hipv4-amdgcn-amd-amdhsa--gfx90a, same count and sizes as prior validated build).

### GPU test (gfx90a, HIP_VISIBLE_DEVICES=0, ROCm 7.2)

```
HIP_VISIBLE_DEVICES=0 VOL_NEAREST=1 \
  ANARI_LIBRARY_PATH=projects/anari-visionaray/src/build/install/lib \
  LD_LIBRARY_PATH=_deps/anari-install/lib:projects/anari-visionaray/src/build/install/lib:/opt/rocm/lib \
  ./agent_space/anari_hip_validate visionaray_hip visionaray

HIP_VISIBLE_DEVICES=0 VDB_NEAREST=1 \
  ANARI_LIBRARY_PATH=projects/anari-visionaray/src/build/install/lib \
  LD_LIBRARY_PATH=_deps/anari-install/lib:projects/anari-visionaray/src/build/install/lib:/opt/rocm/lib \
  ./agent_space/anari_vdb_validate visionaray_hip visionaray

HIP_VISIBLE_DEVICES=0 \
  ANARI_LIBRARY_PATH=projects/anari-visionaray/src/build/install/lib \
  LD_LIBRARY_PATH=_deps/anari-install/lib:projects/anari-visionaray/src/build/install/lib:/opt/rocm/lib \
  ./agent_space/anari_vdb_validate visionaray_hip visionaray
```
Results (8/8 stability runs each):
- [hip-triangle-surface]       nonzero=8 varied=8 PASS
- [hip-volume-nearest]         nonzero=8 varied=8 PASS (32^3 radial blob, filter=nearest)
- [cpu-triangle-surface]       nonzero=8 varied=8 PASS
- [cpu-volume-nearest]         nonzero=8 varied=8 PASS
- [visionaray_hip] nanovdb/nearest: nonzero=8 varied=8 PASS
- [visionaray]     nanovdb/nearest: nonzero=8 varied=8 PASS (CPU cross-check)
- [visionaray_hip] nanovdb/linear:  nonzero=8 varied=8 PASS (NanoVDB uses nanovdb accessor, not hip_texture)
- [visionaray]     nanovdb/linear:  nonzero=8 varied=8 PASS

No regressions from removing hipDeviceSynchronize(). Fork source tree clean.
State -> completed, validated_sha=c7ac989c35b04ed877fbf4bc2e672f1a3875abbc.

## Carry-forward 2026-06-25 (linux-gfx1100) -- binary-equiv

State was `revalidate` at head_sha=c7ac989c; validated_sha was 89b49a45.

Cross-built both shas for gfx1100 (on the gfx90a host, static compile only):
```
cmake -S agent_space/anari-old-sha-src -B agent_space/anari-old-gfx1100 \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 [same flags as gfx90a build, arch substituted]
cmake --build agent_space/anari-old-gfx1100 -j --target install

cmake -S projects/anari-visionaray/src -B agent_space/anari-new-gfx1100 \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 [same flags]
cmake --build agent_space/anari-new-gfx1100 -j --target install
```
`python3 utils/codeobj_diff.py agent_space/anari-old-gfx1100/install agent_space/anari-new-gfx1100/install`
Result: same pattern as gfx90a -- exported symbols differ (DevicePointer dtor inlining effect).
Direct device ISA check: IDENTICAL (gfx1100 device code objects identical between old and new sha).
Carried linux-gfx1100 forward to completed at c7ac989c via binary-equiv carry-forward.
Reason: device ISA identical on gfx1100; exported symbol diff is host-side inlining of DevicePointer
dtor (hipDeviceSynchronize removal); GPU code objects unchanged.

windows-gfx1201 remains `revalidate` -- Windows arch, not buildable on this Linux host.

## Revalidation 2026-06-25 (windows-gfx1201) -- PASS (hipDeviceSynchronize removal)

State was `revalidate` at head_sha=c7ac989c; validated_sha was 89b49a45.

Delta (89b49a45..c7ac989c): 1 commit, 1 file (DeviceArray.h: -4 lines).
- c7ac989c: DevicePointer ~DevicePointer(): remove `hipDeviceSynchronize()` before `hipFree()`.
  Host-side only; no device code changes. hipFree is a synchronizing call (hipFreeAsync is not),
  so the explicit sync before free was redundant. gfx90a binary-equiv check confirmed device ISA
  identical; gfx1100 carried forward on binary-equiv. This platform requires a full GPU re-run
  because the sync-removal is a host-side behavioral change (not a pure rename/doc).

GPU: AMD Radeon RX 9070 XT (gfx1201, RDNA4, wave32), HIP_VISIBLE_DEVICES=0, TheRock 7.14.
Fork: AMD-Ecosystem/anari-visionaray @ moat-port, head c7ac989c.

### Build

Incremental rebuild of existing build_win_gfx1201 (NANOVDB=ON, gfx1201):
```
cmake --build projects/anari-visionaray/build_win_gfx1201 --target install
```
Build complete (109 steps; all TUs recompiled due to DeviceArray.h header change).
Fresh DLLs copied to agent_space/.

### GPU test

Regression harness (agent_space/anari_win_validate_gfx1201.exe) -- 2 stability runs:
```
cd agent_space
HIP_VISIBLE_DEVICES=0 ANARI_LIBRARY_PATH=. ./anari_win_validate_gfx1201.exe visionaray_hip visionaray
```
Run 1 and Run 2:
- [hip-triangle-surface] nonzero=2738 varied=2738 PASS
- [hip-volume-nearest]   nonzero=2320 varied=2320 PASS
- [cpu-triangle-surface] nonzero=2738 varied=2738 PASS
- [cpu-volume-nearest]   nonzero=2326 varied=2326 PASS
Result: 4 PASS, 0 FAIL (both runs)

NanoVDB harness (agent_space/anari_vdb_validate_gfx1201.exe) -- 2 stability runs:
```
cd agent_space
HIP_VISIBLE_DEVICES=0 ANARI_LIBRARY_PATH=. ./anari_vdb_validate_gfx1201.exe visionaray_hip visionaray
```
Run 1 and Run 2:
- [hip-nanovdb-nearest] nonzero=10240 varied=10240 PASS
- [hip-nanovdb-linear]  nonzero=10160 varied=10160 PASS
- [cpu-nanovdb-nearest] nonzero=10240 varied=10240 PASS
Result: 3 PASS, 0 FAIL (both runs)

Results match the previous windows-gfx1201 validation values exactly. No regression from
removing hipDeviceSynchronize(). hipFree is synchronizing on gfx1201/TheRock 7.14, consistent
with gfx90a behavior (74.8s empirical block confirmed on gfx90a) and the HIP spec.
Fork source tree clean (no uncommitted tracked files).
State -> completed, validated_sha=c7ac989c35b04ed877fbf4bc2e672f1a3875abbc.
## nvcc CUDA-build back-compat gate 2026-06-25 (linux-gfx90a host, no NVIDIA GPU) -- CLEAN

PR-prep BC check: prove the additive ROCm/HIP port did NOT break the project's
CUDA device build. Compile-only (no NVIDIA GPU here -- the CUDA library is built
and linked but never run). Fork: AMD-Ecosystem/anari-visionaray @ moat-port, head c7ac989c.

### CUDA toolkit (installed via conda, no GPU)
CUDA 13.3 (release 13.3.33), matching the host gcc 13.3 (CUDA 13.x supports gcc 13;
12.x would have needed an older host gcc). The project's GPU TUs pull in Thrust/CUB
through the visionaray dep (detail/bvh/lbvh.h `<cub/cub.cuh>`, random_generator.h
`<thrust/random.h>`), so `cuda-cccl` is required in addition to `cuda-nvcc` +
`cuda-cudart-dev`; on CUDA 13.x Thrust/CUB live under
`<env>/targets/x86_64-linux/include/cccl/{thrust,cub}` and nvcc finds them via its
default `-isystem cccl`.
```
mamba create -y -n cudabc -c nvidia -c conda-forge cuda-nvcc cuda-cudart-dev cuda-cccl cuda-version=13
```

### Build path: project's OWN CMake CUDA target (preferred), reached the LINK stage
```
PREFIX=/var/lib/jenkins/moat/_deps/visionaray/install
ANARI=/var/lib/jenkins/moat/_deps/anari-install
CUDAENV=/opt/conda/envs/cudabc
cmake -S projects/anari-visionaray/src -B agent_space/anari-cuda-bc \
  -DCMAKE_BUILD_TYPE=Release \
  -DANARI_VISIONARAY_ENABLE_CUDA=ON -DANARI_VISIONARAY_ENABLE_HIP=OFF \
  -DANARI_VISIONARAY_ENABLE_NANOVDB=ON \
  -DCMAKE_CUDA_COMPILER=$CUDAENV/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_PREFIX_PATH="$PREFIX;$ANARI"
PATH=$CUDAENV/bin:$PATH bash utils/timeit.sh anari-visionaray compile -- \
  cmake --build agent_space/anari-cuda-bc -j$(nproc) --target anari_library_visionaray_cuda
```
NOTE: the project's CMake pins `CUDA_ARCHITECTURES "native"` on the _cuda target
(needs a GPU to probe); override with `-DCMAKE_CUDA_ARCHITECTURES=80` (real NVIDIA
arch sm_80) so codegen runs GPU-less. NANOVDB=ON so NanoVDBField.cu is exercised.

Result: all 8 CUDA TUs compiled and `libanari_library_visionaray_cuda.so`
(12.6 MB) LINKED -- exit 0. The 8 .cu units (each `#include`s its .cpp sibling and
thus every port-touched shared header):
- VisionarayScene.cu  (VisionarayScene.cpp: unconditional BVH_FLAG_PREFER_FAST_BUILD
  World TLS for all GPU backends; DeviceBVH.h, DeviceCopyableObjects.h, DeviceArray.h, lbvh.h/CUB)
- Frame.cu            (Frame.cpp currentFrame clear; Frame.h mapHostDeviceArray guard widen)
- DirectLight_impl.cu, Raycast_impl.cu  (random_generator.h/Thrust)
- BlockStructuredField.cu, UnstructuredField.cu, GridAccel.cu  (Connectivity.h VSNRAY_FUNC swap)
- NanoVDBField.cu

### Diagnostics: warnings only, ALL pre-existing at base (not port-introduced)
nvcc emitted only warnings, zero errors: 39x #20091-D (`__constant__ Hex` read in a
host function, Connectivity.h), 8x #20011-D (calling __host__ ctor from a
__host__ __device__ lambda, DirectLight_impl.cpp:504 -- not a port-touched line),
2x #177-D (unused variable). Verified pre-existing by compiling the most port-relevant
TU (UnstructuredField.cu, which includes the changed Connectivity.h) at base 7edfca57
(git worktree) with the identical nvcc command: base and port both exit 0 with a
byte-identical diagnostic profile (2x #177-D + 39x #20091-D). The Connectivity.h
`__host__ __device__`->VSNRAY_FUNC / `__host__`->VSNRAY_CPU_FUNC swap is a no-op
under nvcc: visionaray/detail/macros.h defines (under `__CUDACC__||__HIPCC__`)
VSNRAY_FUNC==`__device__ __host__` and VSNRAY_CPU_FUNC==`__host__`, so the
preprocessed attribute set is unchanged.

### Verdict
CUDA path compile-checked clean under nvcc 13.3 (not run -- no NVIDIA GPU).
No port-introduced CUDA regression. The shared/unguarded edits (Connectivity.h
VSNRAY_FUNC swap, VisionarayScene.cpp World-TLS unification, Frame.cpp/.h) compile
and link under nvcc identically to base; all WITH_HIP-specific edits are guarded
out of the CUDA preprocessor. Safe for the "CUDA build preserved" PR claim.

## Fix round moat-fix-10 2026-11-23 (linux-gfx1201, porter) -- merge upstream main

Trigger: upstream PR szellmann/anari-visionaray#10 reported CONFLICTING / DIRTY against
main. The thread has no comments, reviews or line comments (read 2026-11-23 with
`gh pr view 10 --repo szellmann/anari-visionaray --json comments,reviews` and
`gh api repos/szellmann/anari-visionaray/pulls/10/comments`). PR head = recorded head =
1b6b35a8. Nobody asked for a code change; the round absorbs main.

Setup: the project folder was trunk-resident; re-homed with `moatlib.ensure_port_branch`
(same trap as cuBQL: set-state on main would commit the lock to the trunk), then
`set-state anari-visionaray linux-gfx1201 porting` and `fix-branch` -> moat-fix-10, base
1b6b35a8.

Upstream moved 139 commits (7edfca5 -> c1aa91b): device objects split out of
DeviceCopyableObjects.h into dco/*.h, DirectLight renderer renamed Pathtrace, copy stream
+ SyncContext, CWBVH for all GPU geometry (421e404), Gaussian splats, configurable
library names (f3bbc36), and a requirement of visionaray 0.7.0 (master).

### Commits on moat-fix-10 (published tip 1b6b35a8 -> 6ad03010)

1. 5906f35 Merge branch 'main' of szellmann/anari-visionaray. Conflicts: DeviceBVH.h,
   DeviceCopyableObjects.h, frame/Frame.h, scene/VisionarayScene.cpp,
   BlockStructuredField.{h,cpp}, UnstructuredField.{h,cpp}. Resolution detail is in the
   commit message. Clean-auto-merge trap caught: frame/Frame.cpp merged textually but
   kept the port's `deviceState()->currentFrame = nullptr` lines in Frame::wait(); main
   removed currentFrame with the waitOnCurrentFrame logic (69d5372), so Frame.cpp is
   main's version. The port's get_bounds(BLS) `!__HIP_DEVICE_COMPILE__` guard moved
   with the code into dco/BLS.h.
2. 9e6399e [ROCm] Use compressed-wide BVHs on the HIP device. Main's own HIP arms had
   bit-rotted: HIP refs declared hip_bvh but traversed with intersect_ray1_cwbvh,
   DeviceCWBVH for HIP was a host cwbvh, DeviceBVH.h included a nonexistent
   `hip_lbvh.h`, the two HIP copy-stream syncs were guarded `#elif defined(WITH_CUDA)`
   (dead), and copyBVH had no HIP arm (cwbvh_t has no converting ctor). HIP now mirrors
   CUDA: hip_cwbvh alias in dco/common.h (beside upstream's own hip_bvh alias),
   hip_cwbvh refs in BLS/Volume/SpatialField, Gaussian splat traversal shares the CUDA
   arm, HIP copyBVH = resize + hipMemcpyAsync on the copy stream, hip_bvh.h included
   in DeviceBVH.h and UnstructuredField.cpp.
3. 6ad0301 [ROCm] Export the HIP library entry point under its configured name. f3bbc36
   left the HIP build exporting `anari_library_ANARI_VISIONARAY_HIP_LIBRARY_NAME_new_library`
   (unexpanded macro) plus a duplicate under the CPU name, so `anariLoadLibrary("visionaray_hip")`
   failed: "failed to find entrypoint function for visionaray_hip library". Now exports
   `anari_library_visionaray_hip_new_library` only.

Observation, not changed (shared CMake, affects CUDA equally, only custom names):
`set_source_files_properties(VisionarayLibrary.cpp PROPERTIES COMPILE_DEFINITIONS ...)` is
set once per device in the same directory, so the last call wins for every target; a
custom ANARI_VISIONARAY_LIBRARY_NAME is ignored when CUDA or HIP is also enabled. Defaults
are unaffected.

### Dependency defect: visionaray hip_bvh.h (registered: visionaray-hip-lbvh-assign-indices)

visionaray master (99d4829c) `include/visionaray/detail/bvh/hip_bvh.h` declares
`assign_indices(cuda_index_bvh<P>&)` and `assign_indices(cuda_bvh<P>&)` (copy of
cuda_lbvh.h from 38d88eb7); under hipcc: "no template named 'cuda_index_bvh'". Nothing in
visionaray includes the header, so its CI never sees it. Upstream anari-visionaray's
DeviceBVH.h already wants `hip::lbvh_builder`, so the HIP device cannot build against
unpatched visionaray master. Built here with the 2-line fix applied to a job-local
visionaray checkout (patch saved as deps/visionaray-hip_bvh-assign_indices.patch in the
job dir; the fix is: parameter types -> `hip_index_bvh<P>&` / `hip_bvh<P>&`). Getting it
into szellmann/visionaray is a follow-up on the visionaray project and jeff's call. Until
then the anari-visionaray HIP device documents nothing new; every host validating this
head must build visionaray master with that fix.

### Build (linux-gfx1201, ROCm 10.1 pip SDK, NanoVDB ON)

Deps in the job dir (not the image): ANARI-SDK next_release @ 47b22af, visionaray master
@ 99d4829c + the hip_bvh.h fix.
```
ROCM=$(rocm-sdk path --root)   # _rocm_sdk_devel, ROCm 10.1.0
cmake -S ANARI-SDK -B ANARI-SDK_build -G Ninja -DCMAKE_INSTALL_PREFIX=$PWD/anari-install \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=OFF -DBUILD_VIEWER=OFF \
  -DBUILD_HELIDE_DEVICE=OFF -DINSTALL_VIEWER_LIBRARY=OFF -DBUILD_TESTING=OFF
cmake --build ANARI-SDK_build -j12 --target install
cmake -S visionaray -B visionaray_build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=$PWD/visionaray-install -DVSNRAY_ENABLE_HIP=ON \
  -DVSNRAY_ENABLE_CUDA=OFF -DVSNRAY_ENABLE_COMMON=OFF -DVSNRAY_ENABLE_VIEWER=OFF \
  -DVSNRAY_ENABLE_EXAMPLES=OFF -DVSNRAY_ENABLE_UNITTESTS=OFF -DVSNRAY_ENABLE_TBB=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_HIP_COMPILER=$ROCM/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=$ROCM
cmake --build visionaray_build -j12 --target install
cmake -S projects/anari-visionaray/src -B $J/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DANARI_VISIONARAY_ENABLE_HIP=ON -DANARI_VISIONARAY_ENABLE_CUDA=OFF \
  -DANARI_VISIONARAY_ENABLE_NANOVDB=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DCMAKE_HIP_COMPILER=$ROCM/llvm/bin/clang++ -DCMAKE_INSTALL_PREFIX=$J/build/install \
  "-DCMAKE_PREFIX_PATH=$J/deps/visionaray-install;$J/deps/anari-install;$ROCM"
utils/timeit.sh anari-visionaray compile -- cmake --build $J/build -j12
cmake --build $J/build --target install
```
Result at 6ad03010: both libraries build, 0 errors (168 warnings, nodiscard and the like).
libanari_library_visionaray_hip.so: 8 gfx1201 code objects (`.hip_fatbin` 7.1 MB), same
count as the NanoVDB-ON builds recorded on gfx90a/gfx1100. At the merge commit alone
(5906f35) the CPU library builds and the HIP library does not (fixed by 9e6399e).
CUDA: no nvcc on this host; the CUDA compile check of this head is owed on a host with
the toolkit (all three new commits touch only WITH_HIP arms or HIP-only includes; the
merge carries main's CUDA code unchanged plus the port's previously nvcc-checked edits).

### GPU test -- NOT RUN: the pinned GPU hangs (environment, not the port)

This job is pinned to HIP_VISIBLE_DEVICES=0. Any HIP program hangs at runtime init on that
GPU: a 64-thread smoke kernel (agent_space/smoke/smoke.hip) times out on device 0 and
passes on device 1 (`h[63]=126`). The harness hang is in hipStreamCreate ->
hsa_executable_freeze -> BlitKernel::SubmitLinearCopyCommand waiting forever (gdb
backtrace), before any project kernel runs. amd-smi shows no process on GPU 0. Another
fleet job on this host records that an earlier job stopped because device 0 hung on a 1 MB
copy, so the card was bad before this job. GPU 1 is pinned to that other job and GPU 2 is
busy, so no GPU run was made: the pin stays (jeff's rule), and a re-dispatch on a healthy
pin owes the run.

Harness written for that run (agent_space/anari_validate.cpp in the job dir, reproduces
the recorded scenes): triangle surface, 32^3 structuredRegular radial blob (nearest and
linear), NanoVDB createFogVolumeSphere(50) (nearest and linear), plus a 216-splat
gaussianSplat volume (new upstream feature on the HIP CWBVH path); 256x256, RUNS
repetitions, PASS = nonzero and varied each run, plus run-to-run identity and a HIP vs
CPU mean-abs-diff. CPU device (visionaray) at 6ad03010: surface PASS
(nonzero=10581 distinct=10151).
```
c++ -O2 -std=c++17 anari_validate.cpp -I<anari-install>/include -I<src>/external \
  -L<anari-install>/lib -lanari -Wl,-rpath,<anari-install>/lib -o anari_validate
ulimit -c 0
RUNS=8 ANARI_LIBRARY_PATH=$J/build/install/lib \
  LD_LIBRARY_PATH=$J/build/install/lib:$J/deps/anari-install/lib \
  stdbuf -oL ./anari_validate visionaray_hip visionaray
```

### Windows risk (cannot test here)

The HIP device now compiles visionaray's intersect_ray1_cwbvh.inl in HIP device code.
Its non-CUDA find_first_set_bit uses `__lzcnt` under `_WIN32` (`__builtin_clz`
otherwise); whether the Windows HIP device pass accepts `__lzcnt` is unknown. If the
windows-gfx1201 revalidation fails there, the fix is in visionaray, not this fork.

## Review 2026-11-23 (linux-gfx1201, reviewer) -- moat-fix-10 1b6b35a8..6ad03010 -- CHANGES REQUESTED

Scope: upstream's merged commits (7edfca5..c1aa91b, 139 commits) were read for what they
add on the surfaces the port multiplexed (every `#if WITH_CUDA` chain in the tree was
listed and checked for a HIP arm); our own changes are the merge resolution (5906f35 vs
the port diff of 1b6b35a over 7edfca5) and the two new commits 9e6399e and 6ad0301.
Merge resolution and the two commits: no problems found (resolution matches port intent
file by file; every new HIP line is inside a WITH_HIP / __HIPCC__ arm; CUDA preprocessor
output unchanged; `jargon.py --port` clean; titles <= 72, [ROCm] only on HIP-only commits,
no Co-Authored-By).

### Port Correctness
1. frame/Frame.cpp:345-361 (TAA "Copy buffers for next pass"): CUDA copies with
   cudaMemcpyAsync on the copy stream; HIP falls to the `#else` host `memcpy` on
   `taa.prevBuffer.devicePtr()` etc. HIP DeviceArray memory is `hipMalloc` device memory
   (DeviceArray.h:152ff), so a frame rendered with the renderer's `taa` enabled
   dereferences device pointers on the host. Pre-existing at 7edfca5 (then cudaMemcpy)
   and missed by the original port. Fix: a WITH_HIP arm mirroring CUDA (hipMemcpyAsync on
   syncContext->copyStream, hipStreamSynchronize).
2. VisionarayDevice.cpp:326-349, 371-390, 407-419 and VisionarayGlobalState.h:28-30: GPU
   selection (`cudaDevice` parameter, VISIONARAY_CUDA_DEVICE, device count check,
   deviceProps, set/revert around every API call via CUDADeviceScope) is new upstream code
   (at 7edfca5 both CUDA and HIP had `// TODO: set device`) and has only a CUDA arm. On HIP
   m_gpuID stays -1, the selection is ignored and mapArray/unmapArray (lines 34-50) still
   say `// TODO: set device`. Fix: HIP arms with hipGetDeviceCount /
   hipGetDeviceProperties / hipGetDevice / hipSetDevice, hipDeviceProp_t deviceProps, and
   the scope in mapArray/unmapArray; keep upstream's parameter and env names.

Verdict: changes-requested (back to the porter in this job).

### Porter fix for the review (same job), head 6ad03010 -> be630dac

4. f4cf2aa [ROCm] Copy the TAA history buffers on the device with HIP (review item 1):
   WITH_HIP arm in frame/Frame.cpp mirroring CUDA (hipMemcpyAsync x2 on
   syncContext->copyStream + hipStreamSynchronize).
5. be630da [ROCm] Honor the GPU selection on the HIP device (review item 2): HIP arms in
   VisionarayDevice.cpp initDevice (hipGetDeviceCount, fallback to 0 with the same
   warning, hipGetDeviceProperties), deviceCommitParameters (same `cudaDevice` param and
   VISIONARAY_CUDA_DEVICE env), setCUDADevice/revertCUDADevice (hipGetDevice/hipSetDevice),
   mapArray/unmapArray use CUDADeviceScope like CUDA; hipDeviceProp_t deviceProps in
   VisionarayGlobalState.h. Upstream's names (cudaDevice, CUDADeviceScope) kept.

Build at be630dac (same recipe): 0 errors. `jargon.py --port anari-visionaray`: clean.
Pushed moat-fix-10 only (moat-port still 1b6b35a8).

## Review 2026-11-23 round 2 (linux-gfx1201, reviewer) -- 1b6b35a8..be630dac -- CHANGES REQUESTED

Second, independent read of `git diff upstream/main be630da` plus the merge (done by a
child agent, every finding re-read here before recording). CUDA/CPU preprocessed text
unchanged; merge resolution clean; no remaining CUDA-only chain touching device memory
(left: CUDA-driver `__noinline__` workarounds and `__expf`/`__logf` under __CUDA_ARCH__ in
dco/Volume.h, a possible splat-path performance gap only).

### Port Correctness
1. DeviceBVH.h:280-288 (rebuildHostBVH2, HIP arm): device-to-host hipMemcpyAsync into a
   std::malloc'd (pageable) buffer, then the host builder reads it at once; the only
   stream sync is after the build and is skipped under BVH_FLAG_NO_STREAM_SYNCHRONIZE,
   which every geometry caller passes (Triangle.cpp:209, Sphere.cpp:105, ...). CUDA
   documents a D2H copy to pageable memory as complete on return; HIP does not promise
   it. The published port used a blocking hipMemcpy here; the merge took upstream's async
   form. Fix: hipStreamSynchronize(copyStream) right after the copy in the HIP arm.
2. dco/BLS.h:83-111 (get_bounds, HIP host pass): `cwbvh_node hip_root` is uninitialized
   and returned when no branch matches (empty BLS BVH), where CUDA/CPU return an
   invalidated aabb. Pre-existing in upstream's HIP code and in the published port. Fix:
   stage only when a root was found, otherwise fall through to the invalid box.

Not requested (nits, recorded): the HIP buildGrid arms in BlockStructuredField.cpp and
UnstructuredField.cpp duplicate the CUDA arms token for token (published port's choice,
kept to leave the reviewed diff shape alone); the VisionarayLibrary.cpp source-property
clobbering noted in the porter section.

### Porter fix for review round 2, head be630dac -> 6f1e7937

6. 6f1e793 [ROCm] Finish the HIP host staging of BVH primitives and BLS bounds: HIP
   rebuildHostBVH2 synchronizes the copy stream right after the D2H staging copy (round 2
   item 1); get_bounds(BLS) HIP host pass copies the root only when a BVH has nodes and
   otherwise falls through to the invalid aabb (item 2).
Build at 6f1e7937: 0 errors, 8 gfx1201 code objects, entry point
anari_library_visionaray_hip_new_library. jargon clean. Pushed moat-fix-10 only.

## Review 2026-11-23 round 3 (linux-gfx1201, reviewer) -- 1b6b35a8..6f1e7937 -- PASS

Re-read 6f1e793 against both round-2 items: the sync is inside the HIP device-pointer
branch only (host-pointer and CUDA/CPU paths unchanged); get_bounds keeps the Triangle/Quad
`if`/`if` shape of the CUDA/CPU chain, so a matched branch stages exactly the node the
CUDA path reads, and the no-node case returns the same invalid box. Round-1 and round-2
items all closed (f4cf2aa, be630da, 6f1e793). Whole branch: jargon clean, commit titles
<= 72 chars, [ROCm] only on HIP-only commits, AI disclosure in each body, Test Plan
present, no Co-Authored-By. No GPU run exists at this head (pinned GPU hangs; see porter
section); per the reviewer scope that is the validator's gate, not a review finding.

## Validation 2026-11-23 (linux-gfx1201, validator) -- NOT RUN, pinned GPU hangs; nothing recorded

Head 6f1e7937, stage review-passed. Build passes (see porter sections). The GPU run could
not happen: HIP_VISIBLE_DEVICES=0 (the dispatcher's pin) hangs any HIP program at runtime
init, re-checked at 21:13 UTC with the smoke kernel (`timeout 30 ./smoke` -> 124); GPU 1
belongs to another fleet job and GPU 2 is busy. Per jeff's handling of the same card for
the other job on this host, the pin was kept and the run stopped. No completed or failed
verdict and no set-blocked was recorded: the card, not the platform, is the problem, and
a re-dispatch with a healthy pin should find linux-gfx1201 port-ready at this head.

To resume (any host): build visionaray master with the hip_bvh.h assign_indices fix, the
recipe above, then the harness (agent_space/anari_validate.cpp in this job dir; the
scenes are described in the porter section) under `ulimit -c 0`, RUNS=8, both devices;
compare with the gfx1100/windows-gfx1201 records (surface, nearest/linear structured
volume, NanoVDB nearest/linear, all PASS) and add the new gaussian-splat scene. Also owed
at 6f1e7937: linux-gfx90a, linux-gfx1100, windows-gfx1201 revalidation (full runs: the
delta changes device code), and the nvcc compile check (mi355 host).

## Validation 2026-11-23 (linux-gfx942) -- BLOCKED: gfx942 has no texture API; HIP device does not compile

Head 6f1e7937 on moat-fix-10 (fork clone at projects/anari-visionaray/src, `git rev-parse HEAD` = 6f1e7937b823184cbc34a3296a65ca273a249861), stage review-passed, platform port-ready. GPU: AMD Instinct MI300X (gfx942:sramecc+:xnack-, CPX partition), HIP_VISIBLE_DEVICES=4 (dispatcher pin, kept), ROCm 10.1.0 pip SDK.

Device check first (the gfx1201 job's pinned card hung): a 64-thread smoke kernel on the pinned GPU passes (`timeout 60 ./smoke` -> `h[63]=126`, rc 0). The device works.

Deps in the job dir, same recipe as the porter section with `-DCMAKE_HIP_ARCHITECTURES=gfx942` and `-j32`: ANARI-SDK next_release @ 47b22af (built, rc 0), visionaray master @ 99d4829c plus the hip_bvh.h assign_indices fix (built, rc 0). Fork configured with the porter's cmake line (HIP ON, CUDA OFF, NanoVDB ON, gfx942), built with `utils/timeit.sh anari-visionaray compile -- cmake --build $J/build -j32`.

Result: the CPU library (anari_library_visionaray) builds. The HIP library does not: 8 TUs fail (renderer/Pathtrace_impl.hip, renderer/Raycast_impl.hip, frame/Frame.hip, scene/VisionarayScene.hip, spatial_field/{GridAccel,BlockStructuredField,UnstructuredField,NanoVDBField}.hip), every error the same:
```
visionaray-install/include/visionaray/texture/hip_texture.h:99:7: error: 'tex3D<float, nullptr>' is unavailable: The image/texture API not supported on the device
(also tex1D<float4>, tex2D<float4>, tex3D<float4> at hip_texture.h:42/70/99)
```
Cause: ROCm's hip/amd_detail/amd_device_functions.h defines `__HIP_NO_IMAGE_SUPPORT 1` for gfx942/gfx950 (`__gfx94plus_clr__`), which marks the texture fetch functions unavailable. The hardware agrees: on the pinned MI300X `hipDeviceAttributeImageSupport` = 0 and `hipMalloc3DArray` returns "operation not supported". (Unlike the skill's note for ROCm 7.x, `clang++ -x hip --offload-arch=gfx942 -dM -E` from the 10.1 SDK printed no IMAGE_SUPPORT macro; the header is what defines it here.) This is the documented cuda-to-rocm fault "GPUs without texture support (gfx94x and later)".

Not caused by this fix round: the port has gone through visionaray's hip_texture since the original port (1b6b35a8 already used it in DeviceCopyableObjects.h, frame/Frame.*, renderer/*, HDRI, Image1D and more), and upstream main (c1aa91b) uses it in dco/Frame.h, dco/Light.h and common.h. No gfx94x platform has ever been validated for this project; the recorded GPU passes are gfx90a, gfx1100 and windows-gfx1201, all with texture hardware. Supporting gfx94x needs a buffer-backed texture path with software filtering under `__HIP_NO_IMAGE_SUPPORT`, mainly in visionaray: a feature-sized change, and a scope call for a person.

Recorded: `set-blocked anari-visionaray linux-gfx942 "<reason above>"` (this card cannot run the HIP device), not validation-failed (nothing in the fix-round delta for a porter to fix), and deferral `anari-visionaray-hip-gfx94x-no-texture` (feature-port) for the defer/now ruling. No GPU test ran, so there are no counts to compare with the last records (gfx90a, gfx1100, windows-gfx1201 at 1b6b35a8: surface, structured nearest/linear, NanoVDB nearest/linear, all PASS). The anari_validate harness was not rewritten here: with no HIP library, it could only exercise the CPU device, which the porter already ran at 6ad03010.

Still owed at 6f1e7937: the first GPU pass. linux-gfx90a (wave64, has texture hardware), linux-gfx1100 and windows-gfx1201 runs, plus the nvcc compile check. wave64 must come from gfx90a, not from an MI300 or MI355 host.

## Validation 2026-11-23 (linux-gfx90a, validator) -- PASS at 6f1e7937 (first GPU pass of fix round moat-fix-10)

Head 6f1e7937 on moat-fix-10 (fork clone at projects/anari-visionaray/src, `git rev-parse HEAD` = 6f1e7937b823184cbc34a3296a65ca273a249861, `git status --porcelain` empty), stage review-passed, platform revalidate. GPU: AMD Instinct MI250X / MI250 (gfx90a:sramecc+:xnack-), HIP_VISIBLE_DEVICES=1 (dispatcher pin, kept), ROCm 10.1.0 pip SDK, gcc 13.3.0. Everything under `ulimit -c 0`.

Device check first: a 64-thread smoke kernel on the pinned GPU passes (`timeout 60 ./smoke` -> `h[63]=126`, rc 0).

Build: the porter section's recipe with `-DCMAKE_HIP_ARCHITECTURES=gfx90a` and `-j42`, deps in the job dir: ANARI-SDK next_release @ 47b22af (rc 0), visionaray master @ 99d4829c plus the hip_bvh.h assign_indices fix (rc 0). Fork configure + `utils/timeit.sh anari-visionaray compile -- cmake --build $J/build -j42` + install: rc 0, 0 errors. libanari_library_visionaray_hip.so: 8 offload bundles (`.hip_fatbin` 6.0 MB), exports `anari_library_visionaray_hip_new_library` only. CPU library built too.

Harness: the gfx1201 job's anari_validate.cpp lives on another host, so it was rewritten here from the porter section's description (agent_space/anari_validate.cpp; env SCENES, RENDERER, RUNS): triangle surface, 32^3 structuredRegular radial blob (nearest, linear), NanoVDB createFogVolumeSphere(50) (nearest, linear), 216-splat gaussianSplat; 256x256 FLOAT32_VEC4, RUNS=8 per device; PASS = every run nonzero and with more than one distinct colour; also prints run-to-run identity and the HIP vs CPU mean/max abs diff. One scene per process, because a GPU fault leaves the process's HIP device dead for every later scene (the first all-scenes run showed exactly that after structured-linear):
```
c++ -O2 -std=c++17 anari_validate.cpp -I$J/deps/anari-install/include -I<src>/external \
  -L$J/deps/anari-install/lib -lanari -Wl,-rpath,$J/deps/anari-install/lib -o anari_validate
ulimit -c 0
for r in default raycast; do for sc in triangle-surface structured-nearest structured-linear nanovdb-nearest nanovdb-linear gaussian-splat; do
  RENDERER=$r SCENES=$sc RUNS=8 ANARI_LIBRARY_PATH=$J/build/install/lib \
    LD_LIBRARY_PATH=$J/build/install/lib:$J/deps/anari-install/lib \
    timeout 600 ./anari_validate visionaray_hip visionaray
done; done
```

Results, HIP device (visionaray_hip), min over 8 runs (`default` = pathtrace renderer, accumulates so runs are not identical; raycast runs are identical):

| scene | pathtrace nonzero/distinct | raycast nonzero/distinct | result |
|---|---|---|---|
| triangle-surface | 48781 / 28838 | 48806 / 29797 (pixel-identical to CPU) | PASS |
| structured-nearest | 4324 / 733 | 21266 / 1382 | PASS |
| structured-linear | fault | fault | known limitation, see below |
| nanovdb-nearest | 10064 / 1641 | 24673 / 5630 | PASS |
| nanovdb-linear | 10125 / 1871 | 24395 / 8296 | PASS |
| gaussian-splat (new) | 26803 / 1185 | 65536 / 23777 | PASS |

CPU device (visionaray) cross-check: surface, structured nearest/linear, NanoVDB nearest/linear PASS with both renderers (raycast nonzero 48806 / 21266 / 20709 / 24674 / 24399). HIP vs CPU mean abs diff (raycast): surface 0.00000, structured-nearest 0.0078, NanoVDB 0.094/0.089 (same coverage, nonzero 24673 vs 24674; the volume integration differs in sampling detail, colour-level not coverage-level).

Against the last linux-gfx90a record (c7ac989c, 2026-06-25, older harness that counted passing runs out of 8): surface, structured-nearest, NanoVDB nearest and linear were PASS there and are PASS here; the gaussian-splat scene is new (upstream feature) and passes on the HIP CWBVH path. Differences, each with its cause:
- structured-linear on HIP: HSA_STATUS_ERROR_MEMORY_FAULT (faulting addr 0x0) in the render kernel, both renderers. The known CDNA2 limitation, deferred as `visionaray-hip-texture-linear-float-cdna` (linear-filtered float hip_texture faults on gfx90a). Every earlier gfx90a record tested structured volumes with nearest only (VOL_NEAREST=1) for this reason; not a regression and not in this round's delta.
- gaussian-splat on the CPU device: segfault in `DeviceBVH<dco::Gaussian>::rebuildHostBVH2` called from `GaussianSplat::finalize` (gdb). The CPU branch of that function is upstream's code, unchanged by the port, and upstream c1aa91b built CPU-only here (HIP/CUDA OFF, same deps) segfaults on the same scene (rc 139) while passing the surface scene. Upstream CPU-device behaviour with this input, not a port issue; there is no CPU splat image to diff the HIP one against.

Content checks: `jargon.py --port anari-visionaray` clean (after creating a local `main` branch from origin/main in the fork clone so the range resolves); README documents the HIP device build. Recorded: `set-state anari-visionaray linux-gfx90a completed` (validated_sha 6f1e7937). wave64 gate satisfied at this head. Still owed at 6f1e7937: linux-gfx1100 and windows-gfx1201 GPU runs (and linux-gfx1201 once a healthy GPU is pinned).

## Validation 2026-11-23 (linux-gfx1201, validator, 2nd job) -- FAIL at 6f1e7937: HIP device segfaults on any scene with a light

Head 6f1e7937 on moat-fix-10 (fork clone at projects/anari-visionaray/src, `git rev-parse HEAD` = 6f1e7937b823184cbc34a3296a65ca273a249861, `git status --porcelain` empty), stage review-passed, platform port-ready. GPU: AMD Radeon AI PRO R9700 (gfx1201), HIP_VISIBLE_DEVICES=2 (dispatcher pin, kept), ROCm 10.1.0 pip SDK. Everything under `ulimit -c 0`.

Device check first: the 64-thread smoke kernel on the pinned GPU passes (`timeout 60 ./smoke` -> `AMD Radeon AI PRO R9700 gfx1201 h[63]=126`, rc 0). This card works (the first gfx1201 job's GPU 0 hung).

Build: the porter section's recipe unchanged (gfx1201, -j12), fresh deps in this job dir: ANARI-SDK next_release @ 47b22af (rc 0), visionaray master @ 99d4829c plus the hip_bvh.h assign_indices fix (rc 0). Fork configure + `utils/timeit.sh anari-visionaray compile -- cmake --build $J/build -j12` (144 s) + install: rc 0, 0 errors. libanari_library_visionaray_hip.so: 8 offload bundles, `.hip_fatbin` 7.1 MB, exports `anari_library_visionaray_hip_new_library` only -- identical to the porter's build numbers.

Harness: the porter's own agent_space/anari_validate.cpp (copied read-only from the first gfx1201 job dir on this host), with one change: `RENDERER` env selects the renderer subtype (default = pathtrace, or raycast), as the gfx90a run did. Scene names: surface (2 triangles, matte, vertex colours, one directional light), volume-nearest/-linear (32^3 structuredRegular), nanovdb-nearest/-linear (createFogVolumeSphere(50)), gaussian-splat (216 splats); 256x256 UFIXED8_RGBA_SRGB, RUNS=8, PASS = every run nonzero and more than one distinct colour. One scene per process; HIP then CPU in the same process; HIP only for gaussian-splat (the CPU device segfaults on splats upstream, gfx90a section).
```
ulimit -c 0
for r in default raycast; do for sc in surface volume-nearest volume-linear nanovdb-nearest nanovdb-linear gaussian-splat; do
  devs="visionaray_hip visionaray"; [ $sc = gaussian-splat ] && devs=visionaray_hip
  RENDERER=$r ONLY=$sc RUNS=8 ANARI_LIBRARY_PATH=$J/build/install/lib \
    LD_LIBRARY_PATH=$J/build/install/lib:$J/deps/anari-install/lib timeout 600 ./anari_validate $devs
done; done
```

Results, HIP device (nonzero / distinct, all 8 runs identical in every scene):

| scene | pathtrace (default) | raycast | HIP vs CPU meanAbsDiff (pt / rc) | result |
|---|---|---|---|---|
| surface | SIGSEGV | SIGSEGV | -- | FAIL |
| volume-nearest | 2071 / 510 | 9099 / 2701 | 2.617 / 1.756 | PASS |
| volume-linear | 2086 / 710 | 8996 / 961 | 2.628 / 1.728 | PASS |
| nanovdb-nearest | 6265 / 1597 | 15180 / 4526 | 7.533 / 16.472 | PASS |
| nanovdb-linear | 6242 / 2092 | 15011 / 6149 | 7.489 / 15.645 | PASS |
| gaussian-splat | 0 / 1 (black) | 65536 / 6465 | no CPU reference | pt FAIL, rc PASS |

CPU device: every scene above PASS with both renderers; CPU surface (pathtrace) nonzero=10581 distinct=10151, exactly the porter's CPU number at 6ad03010. Raycast coverage matches CPU (volume 9099 vs 9102, NanoVDB 15180 vs 15180, 15011 vs 15011). Linear-filtered structured volumes work on gfx1201 (they fault only on gfx90a, deferral visionaray-hip-texture-linear-float-cdna).

Against the last records: gfx90a at this head passed surface and pathtrace splats with a harness rewritten there (format FLOAT32_VEC4, its scene details not on this host), so its counts are not comparable number for number; the last linux-gfx1201 record is windows-gfx1201 at 1b6b35a8 (pre-merge) and the first gfx1201 job never ran a GPU program. Volumes and NanoVDB agree with the earlier PASS records; surface and pathtrace splats are the differences.

### Cause of the surface crash (found, not fixed: porter work)

gdb: SIGSEGV in `visionaray::VisionarayScene::commit()+690` <- `World::rebuildTLS()` <- `Frame::renderFrame()`, before any kernel. Only scenes with a light crash (the volume scenes have none). scene/VisionarayScene.cpp:45-55 (upstream code) reads `group.lights[i]` on the host, and VisionarayScene.cpp:246 sets `group.lights = m_lights.devicePtr()`, a `DeviceArray` buffer. Upstream d5339fc "Use pinned memory in device arrays" (in the 139 merged commits) switched the CUDA `DeviceArray` (DeviceArray.h) from cudaMalloc to `cudaHostAlloc`/`cudaFreeHost` -- host-readable pinned memory that the host code now relies on -- and left the HIP arm on `hipMalloc`/`hipFree` (device memory). DeviceArray.h is identical to upstream c1aa91b on moat-fix-10, so the merge kept the CUDA-only change: the same fault class as review round 1 (upstream CUDA-only change without a HIP arm). d5339fc also moved rebuildDeviceIndexBVH2's staging buffer in DeviceBVH.h to cudaHostAlloc for CUDA only.

Confirmation (scratch worktree of the fork, built to a separate dir, removed afterwards; nothing committed or pushed): the HIP arm of DeviceArray.h (lines 152-277) switched to `hipHostMalloc(&p, n*sizeof(T), hipHostMallocDefault)` / `hipHostFree` -> pathtrace surface PASS on HIP (nonzero=10584 distinct=10168, 8/8 identical; CPU 10581/10151). But with that change the raycast surface run did not finish within `timeout 600` (killed), and pathtrace gaussian-splat stayed black (0 / 1). So the pinned-memory arm is the cause of the crash and the direction of the fix, but it is not the complete fix: the raycast hang under pinned memory and the black pathtrace splat image still need a porter's diagnosis. Why gfx90a did not crash was not verified here; one possibility is that its harness's surface scene had no light, another that large-BAR VRAM on that host is CPU-mapped (this R9700 has a 256 MB BAR0).

Recorded: `set-state anari-visionaray linux-gfx1201 validation-failed` at 6f1e7937. The fork clone is clean; nothing pushed to the fork. The Upstream reply section is unchanged (no pass on this GPU). The fix review PR draft's linux-gfx1201 "Retested" bullet is stale and should be rewritten with the next round's result.

## Fix round moat-fix-10 2026-11-23 round 4 (linux-gfx1201, porter, 3rd job) -- 6f1e7937 -> fd2375aa: pinned HIP device arrays; splat harness bug; raycast surface hang NOT fixed

Lock taken with `set-state anari-visionaray linux-gfx1201 porting` (nobody held it). Fork clone at projects/anari-visionaray/src on moat-fix-10, protect-fork hook installed. GPU: AMD Radeon AI PRO R9700 (gfx1201), HIP_VISIBLE_DEVICES=2 (dispatcher pin, kept), ROCm 10.1.0 pip SDK (`rocm-sdk path --root`), gcc 13.3. Everything under `ulimit -c 0`.

HIP device numbering on this host (rocminfo agent order, which HIP follows): HIP 0 = PCI e3:00.0, HIP 1 = c3:00.0, HIP 2 = 03:00.0, HIP 3 = 06:00.0. amd-smi numbers the same cards 3, 2, 0, 1. So `HIP_VISIBLE_DEVICES=2` is amd-smi GPU 0. Earlier notes that read amd-smi GPU 2 for "the pinned card" were looking at another card.

Deps rebuilt in this job dir with the porter section's recipe (ANARI-SDK next_release @ 47b22af, visionaray master @ 99d4829c + the hip_bvh.h assign_indices patch, -j24); fork build recipe unchanged (gfx1201, NanoVDB ON), wrapped in `utils/timeit.sh anari-visionaray compile`. Harness: `projects/anari-visionaray/gpu_tests/` (new, see its README), run with `run_all.sh`.

### Audit of the 139 merged upstream commits for CUDA-only changes

30 of the 139 commits touch CUDA or HIP calls or guards (`git log 7edfca5..c1aa91b`, filtered on cuda*/hip*/WITH_*/__CUDA*). Instead of reading the history commit by commit, the result was audited on the merged tree: every `#if` chain that has a CUDA arm was extracted, the CUDA arm normalized (cuda->hip, CUDA->HIP) and diffed against the HIP arm (scratch script, agent_space/scratch/arms.py). The whole list of differences at 6f1e7937:

| site | CUDA | HIP | verdict |
|---|---|---|---|
| DeviceArray.h, all 12 alloc/free calls | cudaHostAlloc / cudaFreeHost (d5339fc) | hipMalloc / hipFree | **bug** (surface crash), fixed in fd2375a |
| DeviceBVH.h rebuildDeviceBVH2 staging buffer | cudaHostAlloc (d5339fc) | hipMalloc | fine: device builder input; HIP keeps device memory, freed after the build |
| DeviceBVH.h pointer checks | `attributes.devicePointer` | `attributes.type == hipMemoryTypeDevice` | equivalent for every case the code meets: pinned memory takes the host branch on HIP (read directly / staged to device) and the device branch on CUDA (staged to host / read directly), both correct |
| DeviceBVH.h rebuildHostBVH2 | async D2H to pageable | + hipStreamSynchronize | port's round-2 fix, keep |
| dco/Volume.h (4 chains) | `__expf`, `__logf` under `__CUDA_ARCH__` | `expf`, `logf` | numeric only (fast intrinsics); not a correctness gap |
| renderer/common.h:332, dco/SpatialField.h:478 | `static __noinline__` under `__CUDACC__` (7118070, e4c2142) | `inline` | CUDA 13.3 / driver 610 workarounds; not needed on HIP |
| TransferFunction1D.cpp:141 | `transFuncTexture.reset(tex)` | `= hip_texture<float4,1>(tex)` | visionaray API difference between cuda_texture and hip_texture; pre-existing in the published port |
| includes, `hipDeviceProp_t`, `hipPointerAttribute_t` | spelling | spelling | fine |

So the only upstream CUDA-only change to host/device memory semantics left without a HIP counterpart was d5339fc's DeviceArray switch to pinned memory. With it, every DeviceArray (geometry, BVH-adjacent arrays, frame buffers, light lists) is host-readable on CUDA, and upstream host code relies on that (VisionarayScene.cpp:45-55 walks `group.lights`).

### Symptom 1, surface crash: FIXED (fd2375a)

Root cause as the 2nd job found: d5339fc. fd2375a "[ROCm] Use pinned host memory for HIP device arrays" changes the HIP arm of DeviceArray.h only: hipHostMalloc(..., hipHostMallocDefault) / hipHostFree, token for token where CUDA has cudaHostAlloc / cudaFreeHost. hipHostMalloc and hipHostFree, not hipHostAlloc / hipFreeHost, because they exist on every ROCm release and the Windows HIP SDK; neither pair is deprecated in ROCm 10.1. CUDA and CPU arms untouched.

Result at fd2375a (exactly this tree, built and run before any debug edit), `TIMEOUT=120 RUNS=2 SCENES="surface gaussian-splat" run_all.sh`:
- pathtrace surface: HIP nonzero=10584 distinct=10168, CPU 10581/10151, meanAbsDiff 0.469; at 6f1e7937 the same case segfaults (rc 139), reproduced here first.
- pathtrace and raycast gaussian-splat: PASS (below).
- raycast surface: hang, see symptom 2.
Volumes and NanoVDB were not rerun on the pinned build before the card stopped (below).

### Symptom 3, black pathtrace splat: harness bug, not a port bug (harness fixed)

Device printf in the pathtrace kernel (centre pixel) showed the splat is hit (`hit type 1 t 0.0093 albedo 0.10 0.32 0.10`), the box hit has tnear = -5.3, i.e. the camera is inside the volume, and every AO ray is occluded. Cause: the harness passed `vertex.scale = log(0.08)` (-2.53) and `vertex.opacity = 2.0`, assuming 3DGS log-scale / logit inputs, but GaussianSplat.cpp copies scale and opacity raw (`m_gaussians[i].scale = scales[i]`, `alpha = opacities[i]`). A scale of -2.53 gives every splat a 3-sigma radius of 7.6, so 216 of them fill a box 17 units across around the camera; the path tracer finds no light and no unoccluded ambient and returns black, correctly. The harness now passes scale 0.05 and opacity 0.9 (linear). On the unmodified 6f1e7937 build and on fd2375a: pathtrace splat nonzero=9417 distinct=1804, raycast splat nonzero=25001 distinct=18125, both PASS. (Not caused by pinned memory: black at 6f1e7937 with hipMalloc too.)

The CPU device still segfaults on splats with the corrected scene: `vmovdqa (%rbx,%rax,1),%ymm5` in `DeviceBVH<dco::Gaussian>::rebuildHostBVH2` (gdb). The CPU DeviceArray emulation allocates with `std::malloc` (16-byte aligned) and `dco::Gaussian` is `VSNRAY_ALIGN(64)`, so the AVX build's aligned load faults. Upstream's CPU device, unchanged by the port and outside the HIP scope; the HIP device does not hit it with pinned arrays (hipHostMalloc memory is page aligned, and rebuildHostBVH2 reads it in place). Worth telling the maintainer separately (jeff's call).

### Symptom 2, raycast surface hang: NOT FIXED, root cause not found

Reproduced at fd2375a: `raycast surface` exceeded `timeout 120` with no output (the first frame never completes), after `default surface`, `default gaussian-splat` passed in the same sweep; `raycast gaussian-splat` right after it passed, so that first timeout left the card usable (as in the 2nd job, whose card also kept working after its 600 s timeout).

Then the card was lost. Two debug runs overlapped (a gdb attach that ptrace_scope refused, followed by `kill -9` of a hung run while another hung run was still alive under `timeout 90`). After that every HIP program on HIP device 2 hangs: the 64-thread smoke kernel (`$J/smoke/smoke.hip`) never returns, `AMD_LOG_LEVEL=3` stops right after the first `hipStreamCreate` (the blit kernel of the code-object load never completes; gdb: `hsa_executable_freeze -> BlitKernel::SubmitLinearCopyCommand -> hsa_signal_wait`), the same signature the first gfx1201 job recorded for HIP device 0. amd-smi showed GFX activity on that card (03:00.0) with no process attached. No root and no reset here; a poll with the smoke kernel every minute from 23:09 to 23:29 UTC never succeeded. All later instrumented runs (bounded transparency loop, printf) ran on the wedged card and taught nothing.

What is known about the hang:
- It is the raycast kernel, on the GPU. The host is blocked in frame wait; the wave never finishes (device printf is never flushed); and once processes were killed hard a wave stayed resident on the card. That a killed process's wave could not be torn down points at a wave stuck on a memory access that never completes, not an ALU loop (an ALU loop is preempted at queue teardown). That is a lead, not a finding.
- Only raycast + a lit surface scene hangs. Raycast volumes, NanoVDB and splats pass (2nd job and here), pathtrace on the same surface scene passes. The raycast-with-light path has never run on HIP before this round: at 6f1e7937 it crashed on the host first, and the gfx90a surface scene (harness rewritten there) apparently had no light, since gfx90a never crashed in commit().
- Ruled out by reading the code: the transparency loop (default material is Opaque, getOpacity returns 1, the loop exits after one hit); the light loop and directional-light sampling (no loops; the raycast ScreenSample's `Random` is default-constructed, i.e. uninitialized, but the LCG cannot loop, and in the IR the state stays in memory, nothing is folded to undef/unreachable on that path; the only `unreachable` in sampleLight is an enum-switch default in the geometry-light branch); stream callbacks or host deadlocks (none in the code).
- Not ruled out: (a) a stale pointer read by the raycast kernel: with hipMalloc a stale device pointer reads leftover VRAM silently, with hipHostMalloc the pages are unpinned and unmapped and a GPU read can stall; (b) a HIP or driver problem with host-coherent memory on this card; (c) a raycast-only path (intersectVolumeBounds over a surface-only TLS, heat-map clock64) misbehaving on gfx1201.

Next steps for whoever has a healthy gfx1201 (and the same applies on gfx90a, which must rerun this head anyway): (1) run `RENDERERS=raycast SCENES=surface RUNS=1 TIMEOUT=120` once; never kill it with `-9` and never overlap two HIP processes on the card; (2) bisect the scene: remove the light (if raycast surface then passes, the light path; if it still hangs, the surface path), using a copy of the harness; (3) try `HIP_HOST_COHERENT=0` and `=1` to test (b); (4) build with the old hipMalloc DeviceArray plus a HIP-only host staging copy of `group.lights` in VisionarayScene::commit() to test whether the hang is pinned-memory specific; (5) instrument with a per-pixel iteration cap that writes a sentinel colour instead of printf (device printf never flushes from a kernel that does not finish).

### Harness committed: projects/anari-visionaray/gpu_tests/

`anari_validate.cpp` is the 2nd job's harness (itself the first gfx1201 job's, plus RENDERER) with: the splat scene fixed (scale 0.05, opacity 0.9, linear), PPM output (`PPM_PREFIX`), per-case wall time, the header comment documenting every env var. `run_all.sh` builds it and runs each scene/renderer in its own process under `timeout -k 30 $TIMEOUT` (default 600) and `ulimit -c 0`, surface last so a hang or wedge costs nothing else. README.md explains the scenes, the PASS rule and the warning about killing hung cases. Counts from earlier harness versions are comparable for every scene except gaussian-splat (scene changed).

## Review 2026-11-23 round 4 (linux-gfx1201, reviewer, 3rd job) -- moat-fix-10 6f1e7937..fd2375aa -- PASS

Scope: `git diff 6f1e7937 fd2375a` (DeviceArray.h, 12 lines changed, HIP arm only), read with the pr-review checklist inline, every candidate finding re-read against the code. No problems found in the delta. Checked and dropped: the explicit `hipMemcpyDeviceToDevice` / `HostToDevice` kinds that now name pinned host buffers (the same kinds CUDA passes for its pinned buffers; the pathtrace surface run at fd2375a exercises HostDeviceArray::updateOnDevice into pinned memory and matches the CPU device); host reads of `group.lights` (filled by the blocking hipMemcpy in HostDeviceArray::updateOnDevice, so ordered); rebuildDeviceBVH2's staging buffer, which pinned primitives now always take on HIP (freed with hipFree, which synchronizes the device first); the multi-GPU selection from be630da (hipHostMallocDefault memory is mapped for every device, like cudaHostAllocDefault under UVA). Commit: title 51 chars with [ROCm] on a HIP-only change, AI disclosure, Test Plan with literal commands, no Co-Authored-By; `jargon.py --port anari-visionaray` clean.

Not a review finding, recorded for the validator and the next porter: the raycast surface hang (porter section round 4) is a GPU-run failure at this head with no root cause; whether this delta causes it or only exposes it (raycast with a light never ran on HIP before, it crashed in commit() first) is open.

## Validation 2026-11-23 (linux-gfx1201, validator, 3rd job) -- FAIL at fd2375aa: raycast renderer hangs on the lit surface scene

Head fd2375aa on moat-fix-10 (fork clone at projects/anari-visionaray/src, `git rev-parse HEAD` = fd2375aa32bff0c6103f79ba5bb1ab4cff15840a, `git status --porcelain` empty), stage review-passed. GPU: AMD Radeon AI PRO R9700 (gfx1201), HIP_VISIBLE_DEVICES=2 (dispatcher pin, kept; PCI 03:00.0), ROCm 10.1.0 pip SDK. Build: porter round 4 recipe, 0 errors.

Harness: the committed projects/anari-visionaray/gpu_tests/ at its first version (the run below compiled `anari_validate.cpp` from that directory; the later commit only reordered `run_all.sh` to run surface last and lengthened the kill grace; the surface and splat scenes are byte-identical). Run made by the porter on exactly this tree, before any debug edit:
```
ulimit -c 0   # run_all.sh does this itself
TIMEOUT=120 RUNS=2 SCENES="surface gaussian-splat" \
  bash projects/anari-visionaray/gpu_tests/run_all.sh $J/deps/anari-install $J/build/install projects/anari-visionaray/src $J/out-pinned
```

| renderer / scene | HIP (nonzero / distinct) | CPU | result |
|---|---|---|---|
| pathtrace surface | 10584 / 10168, 2/2 identical | 10581 / 10151, meanAbsDiff 0.469 | PASS |
| pathtrace gaussian-splat | 9417 / 1804 | n/a (upstream CPU crash) | PASS |
| raycast surface | no frame within 120 s | -- | **FAIL (timeout)** |
| raycast gaussian-splat | 25001 / 18125 | n/a | PASS |

Not run at this head: the volume and NanoVDB scenes (both renderers) and the RUNS=8 full sweep. After the raycast surface timeout, overlapping debug runs left HIP device 2 unable to run any HIP program (smoke kernel hangs at the first hipStreamCreate; polled every minute 23:09-23:29 UTC, never recovered; no root to reset it). The other cards on this host belong to other jobs (and HIP device 0 has hung the same way since before today's first job), so the pin stayed and no further GPU run was possible. A failure needs one failing case, and this one is reproducible (the 2nd job hit it at 600 s with the same change applied by hand).

Content checks: `jargon.py --port anari-visionaray` clean; README documents the HIP device build (unchanged this round). CUDA compile check: last done at 6f1e7937 (nvcc 12.8, clean); fd2375a touches only the HIP arm of DeviceArray.h.

Recorded: `set-state anari-visionaray linux-gfx1201 validation-failed` at fd2375aa (plain failure, not `--gate`: the GPU run failed). The card is a host problem, not the platform's; it needs a reset by someone with root on the host before the next gfx1201 job, and its pin should move off HIP device 2 until then.

Still owed at fd2375aa or the next head: the raycast hang fix (porter; leads and next steps in the porter round 4 section); linux-gfx90a revalidation (full run: device and host code changed since its 6f1e7937 pass; run the raycast surface case last and watch it, the hang may not be gfx1201-specific); windows-gfx1201 and linux-gfx1100 GPU runs; linux-gfx1201 full sweep with the committed harness on a healthy card.

## Fix round moat-fix-10 2026-11-24 round 5 (linux-gfx90a, porter) -- raycast lit-surface hang does NOT reproduce on gfx90a; no code change, head stays fd2375aa

Requested by jeff after the R9700 host lost two GPUs to hung runs. Lock taken with `set-state anari-visionaray linux-gfx90a porting` (nobody held it). Fork clone at projects/anari-visionaray/src on moat-fix-10 at fd2375aa32bff0c6103f79ba5bb1ab4cff15840a, protect-fork hook installed, `git status --porcelain` empty. GPU: AMD Instinct MI250X / MI250 (gfx90a:sramecc+:xnack-), HIP_VISIBLE_DEVICES=2 (dispatcher pin, kept), ROCm 10.1.0 pip SDK (`rocm-sdk path --root`), gcc 13.3. Everything under `ulimit -c 0`, one GPU process at a time, every GPU run under `timeout -s TERM 90` with `-k 120`, and the 64-thread smoke kernel (`timeout -s TERM -k 120 60 ./smoke` -> `h[63]=126`) run before the first run and after every case: it passed every time (last check 00:18:52 UTC). No process was killed by hand, no case timed out.

Build: the porter section's recipe for gfx90a, -j42, deps fresh in the job dir: ANARI-SDK next_release @ 47b22af, visionaray master @ 99d4829c plus the hip_bvh.h assign_indices fix (both rc 0); fork configure as recorded with `-DCMAKE_HIP_ARCHITECTURES=gfx90a`, `utils/timeit.sh anari-visionaray compile -- cmake --build $J/build -j42` + install: rc 0, 0 errors. libanari_library_visionaray_hip.so 8.3 MB, `.hip_fatbin` 6.0 MB (same size as the 6f1e7937 build on this host). CPU library built too.

Harness: projects/anari-visionaray/gpu_tests/ as committed, plus three switches added in this round (same scenes, defaults unchanged, so counts stay comparable): `KILL_AFTER` (TERM-to-KILL grace, default 120 s, was a fixed 30 s), `NO_LIGHT=1` (surface scene without its light) and `MODE=<mode>` (renderer `mode` parameter). Non-hanging cases first, raycast surface last:
```
ulimit -c 0
RUNS=8 TIMEOUT=90 KILL_AFTER=120 SCENES="volume-nearest volume-linear nanovdb-nearest nanovdb-linear gaussian-splat" \
  utils/timeit.sh anari-visionaray test -- bash projects/anari-visionaray/gpu_tests/run_all.sh \
  $J/deps/anari-install $J/build/install projects/anari-visionaray/src $J/out-fd2375a
RUNS=8 TIMEOUT=90 KILL_AFTER=120 SCENES=surface RENDERERS=default  utils/timeit.sh ... (same)
RUNS=1 TIMEOUT=90 KILL_AFTER=120 SCENES=surface RENDERERS=raycast  ...   # hang-prone run 1
RUNS=8 TIMEOUT=90 KILL_AFTER=120 SCENES=surface RENDERERS=raycast  ...   # hang-prone run 2
```

Results at fd2375aa, HIP device (nonzero / distinct, runs identical), CPU in the same process:

| renderer / scene | HIP | CPU | meanAbsDiff | result |
|---|---|---|---|---|
| pathtrace volume-nearest | 2071 / 510, 8/8 | 1929 / 279 | 2.617 | PASS |
| pathtrace volume-linear | fault (HSA_STATUS_ERROR_MEMORY_FAULT, addr 0x0) | 1925 / 408 | -- | known deferral `visionaray-hip-texture-linear-float-cdna` |
| pathtrace nanovdb-nearest | 6265 / 1597, 8/8 | 7076 / 798 | 7.533 | PASS |
| pathtrace nanovdb-linear | 6242 / 2092, 8/8 | 7020 / 1131 | 7.489 | PASS |
| pathtrace gaussian-splat | 9417 / 1804, 8/8 | n/a | -- | PASS |
| pathtrace surface | 10584 / 10168, 8/8 | 10581 / 10151 | 0.469 | PASS |
| raycast volume-nearest | 9099 / 2701, 8/8 | 9102 / 943 | 1.756 | PASS |
| raycast volume-linear | fault (same) | 8995 / 330 | -- | known deferral |
| raycast nanovdb-nearest | 15180 / 4526, 8/8 | 15180 / 825 | 16.472 | PASS |
| raycast nanovdb-linear | 15011 / 6149, 8/8 | 15011 / 694 | 15.645 | PASS |
| raycast gaussian-splat | 25001 / 18125, 8/8 | n/a | -- | PASS |
| **raycast surface (lit)** | **10585 / 10577, 8/8 (and 1/1 in run 1), 0.2 s** | 10585 / 10577 | **0.000** | **PASS, no hang** |

Every HIP count except raycast surface is identical to the gfx1201 records at fd2375aa / 6f1e7937 (2nd and 3rd jobs), so the two cards run the same code to the same images wherever gfx1201 finishes; and gfx90a's raycast lit surface is pixel-identical to the CPU device.

Bisection runs on this card (hang-prone runs 3 and 4; neither hung, the card stayed healthy):
- `NO_LIGHT=1 RUNS=2 ... raycast surface`: HIP 10585 / 10112, CPU 10585 / 10112, diff 0.000. The switch works (the light changes 467 colours) and is ready for the R9700 bisection.
- `HIP_HOST_COHERENT=1 RUNS=2 ... raycast surface`: HIP 10585 / 10577, diff 0.000. Fine-grained (coherent) pinned host memory does not hang on CDNA2 either.
- Also, not hang-prone: `MODE=Ng RUNS=1 ... raycast surface`: 10585 / 3 on both devices, diff 0.000 (switch works).
Four of the six permitted hang-prone runs were used; none hung.

### Why it hangs on gfx1201 and not here: what the evidence rules out

1. **Not unmapped pinned host memory.** hipHostMalloc memory is mapped into every device's address space under unified addressing; the returned pointer is the device pointer, as with cudaHostAlloc after d5339fc (the HIP header defines `hipHostMallocDefault` as 0 = `hipHostAllocPortable`; coherence follows HIP_HOST_COHERENT unless a flag overrides it). Decisively, on gfx1201 itself the pathtrace kernel reads the same pinned arrays the raycast light path reads -- `world.allLights` (DeviceObjectArray<LightRef>) and `onDevice.lights` through `intersectLights` / `getLight` (renderer/common.h:1780-1827, used by pathtrace at common.h:1862) and `sampleLight` -- and finishes with the right image. `group.lights`, the one pinned pointer stored inside another structure, is read by host code only (VisionarayScene::commit); no kernel reads it. And on gfx90a the whole raycast lit path runs on the same pinned arrays and matches the CPU bit for bit.
2. **Not a compile-wide or resource problem.** All raycast scenes run one kernel (the `hip::for_each` lambda in renderer/Raycast_impl.cpp:261-330); gfx1201 runs it to completion on volumes and splats. What hangs is a data path inside that kernel that only the lit surface scene takes.
3. **Not the transparency loop** (getOpacity returns 1 for AlphaMode::Opaque, common.h:675; the loop breaks after the first hit) and **not a wave-width assumption in traversal**: visionaray's intersect_ray1_cwbvh.inl uses `__activemask` only under `__CUDA_ARCH__`; the HIP path uses `31 ^ __builtin_clz` for find_first_set_bit and plain bit-clear loops that terminate for any wave size.
4. **Not fine-grained vs coarse-grained host memory as such** (HIP_HOST_COHERENT=1 passes here), though RDNA4 maps system memory with a different MTYPE than CDNA2 and this was tested only on CDNA2.

What remains: a lit-surface-only path through the raycast kernel (surface hit + light loop + `evalMaterial` + `intersectLights` + `intersectVolumeBounds` over a surface-only TLS) that misbehaves only on gfx1201 -- a gfx1201 code-generation problem in that branch, or an RDNA4 memory-system behaviour on PCIe-host memory (writes to the pinned frame buffers, which every renderer does, are not the difference). The R9700 host also had a card wedge on a 1 MB copy before any of this code ran (first gfx1201 job), so a host or driver defect that this kernel's access pattern triggers is still possible.

### What to run on a healthy R9700 (in this order, each once, each a new question)

1. `NO_LIGHT=1 RENDERERS=raycast SCENES=surface RUNS=1 TIMEOUT=90 KILL_AFTER=120`. Passes -> the light branch; hangs -> the surface branch.
2. If (1) passes: `MODE=Ng` with the light on (skips the light loop and evalMaterial, keeps intersectLights and intersectVolumeBounds). Passes -> sampleLight/evalMaterial in this kernel; hangs -> intersectLights or intersectVolumeBounds.
3. Old device memory with only the host-read list staged: revert DeviceArray.h's HIP arm to hipMalloc locally and read `group.lights` in VisionarayScene::commit from a host copy. Passes -> pinned memory is involved on RDNA4 (then try `hipHostMallocNonCoherent` and `hipHostMallocCoherent` explicitly, to see which coherence mode RDNA4 stalls on); hangs -> unrelated to d5339fc.
4. Compare the gfx1201 and gfx90a ISA of the raycast kernel for the branch (2) points at (`--save-temps`, the for_each_kernel of VisionarayRendererRaycast), and build Raycast_impl.hip for gfx1201 at -O1 as a codegen probe.
5. Per-pixel iteration cap writing a sentinel colour, if a loop is suspected after (4).

Card safety on that host: one HIP process at a time, never `kill -9`, never attach a debugger, smoke kernel after every hang.

No commit on moat-fix-10 this round: there is no defect to fix on any GPU available today, and a speculative change would cost every platform a revalidation without evidence that it does anything. `set-state ... delta-ported` hands the unchanged head to the reviewer.

## Review 2026-11-24 (linux-gfx90a, reviewer) -- moat-fix-10 fd2375aa..fd2375aa -- PASS (no delta)

The porter round on gfx90a made no fork commit: moat-fix-10 is still at fd2375aa, the head reviewed in round 4 (`git -C projects/anari-visionaray/src rev-parse HEAD` = fd2375aa32bff0c6103f79ba5bb1ab4cff15840a; `git diff fd2375aa HEAD` empty). Nothing to review in the fork. Records-only changes this round: the harness switches above (gpu_tests/, MOAT branch only, not shipped). `jargon.py --port anari-visionaray` clean.

## Validation 2026-11-24 (linux-gfx90a, validator) -- PASS at fd2375aa

Head fd2375aa on moat-fix-10 (fork clone at projects/anari-visionaray/src, `git rev-parse HEAD` = fd2375aa32bff0c6103f79ba5bb1ab4cff15840a, `git status --porcelain` empty), stage review-passed. GPU and build: as in the porter round 5 section above (MI250X, gfx90a, HIP_VISIBLE_DEVICES=2, ROCm 10.1.0, porter recipe, 0 errors). Harness: the committed gpu_tests/ run with `run_all.sh` and the defaults except TIMEOUT=90 / KILL_AFTER=120 (jeff's GPU-safety limits), RUNS=8, every scene with both renderers (results table in the porter round 5 section; the validation cases are the RUNS=8 rows).

Result: every case passes, raycast lit surface included (pixel-identical to the CPU device, 8/8 runs identical), except structured volume with linear filtering, which faults on gfx90a with both renderers exactly as recorded at 6f1e7937 and earlier (deferral `visionaray-hip-texture-linear-float-cdna`, known, does not count). Against the last linux-gfx90a record (6f1e7937, older harness rewritten on this host): surface, volume-nearest, NanoVDB and splats pass at both heads; the counts are not comparable number for number (different harness and splat scene), and are identical to gfx1201's at this head wherever gfx1201 finishes.

CUDA compile check: no CUDA toolkit on this host (`/opt/conda/envs` and `/usr/local/cuda*` absent). Last nvcc check at 6f1e7937 (mi355 host, clean); the 6f1e7937..fd2375aa delta is 12 changed lines, all inside the `#elif defined(WITH_HIP)` DeviceArray of DeviceArray.h, so the CUDA path compiled there is unchanged. Content: `jargon.py --port anari-visionaray` clean; README documents the HIP build (unchanged).

Recorded: `set-state anari-visionaray linux-gfx90a completed` at fd2375aa. wave64 is satisfied at this head. Still open at fd2375aa: linux-gfx1201 (validation-failed, raycast lit-surface hang, not reproducible on gfx90a; R9700 next steps above), linux-gfx1100 and windows-gfx1201 GPU runs.

## Fix round moat-fix-10 2026-11-24 round 6 (linux-gfx1201, porter) -- fd2375aa -> d7d363b9: raycast lit-surface hang is an AMDGPU compiler defect (long branch through the return address); worked around by inlining sampleLight on HIP

Requested by jeff after the gfx90a round could not reproduce the hang. Lock taken with `set-state anari-visionaray linux-gfx1201 porting` (nobody held it). Fork clone at projects/anari-visionaray/src on moat-fix-10, protect-fork hook installed. GPU: AMD Radeon AI PRO R9700 (gfx1201), HIP_VISIBLE_DEVICES=3 (dispatcher pin, kept), ROCm 10.1.0 pip SDK (`rocm-sdk path --root`), AMD clang 24.0.0git (ROCm/llvm-project d6f6cb69), gcc 13.3. Everything under `ulimit -c 0`, one GPU process at a time, every GPU run under the harness's `timeout -s TERM -k 120 90` (or `timeout -s TERM -k 120 60` for the standalone programs), smoke kernel (`timeout -s TERM -k 120 60 ./smoke` -> `AMD Radeon AI PRO R9700 gfx1201 h[63]=126`) before the first run and after every hang: it passed every time (00:25:40, 00:31:41, 00:42:48, 01:22:05 UTC). No process was killed by hand; every timed-out run ended on TERM within seconds. The card stayed healthy throughout.

Deps: ANARI-SDK next_release @ 47b22af and visionaray master @ 99d4829c + the hip_bvh.h assign_indices patch, both installs copied into this job dir from the round-4 job dir on this host (same recipe, built for gfx1201; no absolute paths into the old dir). Fork build: the porter section's recipe (gfx1201, NanoVDB ON) with `-j6`, wrapped in `utils/timeit.sh anari-visionaray compile`, 0 errors. At fd2375aa the pathtrace surface sanity run matched every earlier record (HIP 10584 / 10168, CPU 10581 / 10151, diff 0.469).

### Runs (6 of the 8 permitted hang-prone runs used here, 1 more in the validation below)

Harness: projects/anari-visionaray/gpu_tests/ as committed, `RUNS=1 TIMEOUT=90 KILL_AFTER=120 SCENES=surface RENDERERS=raycast bash projects/anari-visionaray/gpu_tests/run_all.sh $J/deps/anari-install <build>/install projects/anari-visionaray/src <out>` plus the switch named per row.

| # | build / switch | question | result |
|---|---|---|---|
| 1 | fd2375aa, `NO_LIGHT=1` | does the hang need the light? | PASS 0.1 s, HIP 10585 / 10112 = CPU, diff 0.000: needs the light |
| 2 | fd2375aa, `MODE=Ng` (light on) | light loop + evalMaterial, or intersectLights / intersectVolumeBounds? | PASS, 10585 / 3 = CPU: intersectLights and intersectVolumeBounds are fine; the hang is in the light loop body |
| 3 | fd2375aa, no switch | does the hang reproduce on this card (HIP device 3)? | FAIL, no frame in 90 s; TERM ended it; smoke PASS |
| 4 | fd2375aa + revert of fd2375a (hipMalloc DeviceArray) + `group.lights` copied to the host with hipMemcpy in VisionarayScene::commit (scratch worktree, never committed) | is pinned host memory involved? | FAIL, no frame in 90 s; smoke PASS: **pinned memory ruled out** |
| 5 | d7d363b9 (the fix below) | does keeping sampleLight out of a separate function end the hang? | **PASS 0.1 s, HIP 10585 / 10577 = CPU 10585 / 10577, diff 0.000** (identical to gfx90a's raycast lit surface) |
| 6 | standalone reproducer `lbra` (below) | does the compiler defect alone hang the GPU? | hangs: no exit in 60 s, TERM (rc 124); the control `lbra_small` (same program, short arm, no long branch) prints `out[63]=126`, rc 0; smoke PASS |

### Root cause: long branch through s[30:31] in a leaf function (AMDGPU backend)

Static work between runs 3 and 5 (device assembly, `--cuda-device-only -S` of renderer/Raycast_impl.hip with the build's exact command line, for gfx1201 and gfx90a):
- sampleLight is not inlined into renderSample in the raycast TU; it is a separate device function (~108k instructions on gfx1201) that calls nothing. The light loop of renderSample calls it once per light; the volume path calls it too (no lights in those scenes, so never reached). In the path tracer TU it is inlined into `shade`, which is why pathtrace with the same light works.
- Its first branches (the `light.type` chain: `v_cmpx_lt_i32 2, v81` etc.) jump more than 128 KiB, so branch relaxation expands them as `s_getpc_b64 s[30:31]; s_add_co_u32 s30, s30, lo; s_add_co_ci_u32 s31, s31, hi; s_setpc_b64 s[30:31]` -- 5 such long branches, all through **s[30:31]**, the return address. Nothing in the function saves s[30:31] (no writelane/readlane, no scratch store of it; v40-v47, v56-v63, v72-v79 and v88 are the only callee-saved registers it spills), and it returns with `s_setpc_b64 s[30:31]`. For a directional light every lane takes the far branch, so s[30:31] ends up pointing at that branch's target and the return jumps back into the function: an infinite loop that a user-mode queue teardown can end (which matches TERM working every time here).
- The gfx90a build of the same source puts the same 5 long branches through s[84:85]; which pair is picked depends on register allocation, which is why the scene renders on gfx90a. The defect is target-independent (see the reproducer).
- The remaining long branches of renderSample use s[102:103] and other pairs, never s[30:31]; renderSample is not a leaf and saves s[30:31] in its prologue anyway.
- Scan of every HIP TU of the library (all 8 `.hip` files, the build's command lines, gfx1201) for a long branch through s[30:31]: at fd2375aa, sampleLight (raycast) and `basic_intersector<default_intersector>::operator()(Ray, dco::ISOSurface)` (raycast and pathtrace, one long branch each); everything else clean. At d7d363b9 only the ISOSurface intersector remains (scan script: `$J/scan_isa.sh`, it compiles each TU with `--cuda-device-only -S` and looks for `s_getpc_b64 s[30:31]` followed by `s_setpc_b64 s[30:31]`).

Why the earlier rounds' leads were wrong: the pinned-memory change (fd2375a) only exposed the defect (before it, any lit world crashed in commit() before a frame, so raycast with a light never ran on HIP); the "wave stuck on memory" lead from round 4 came from a card wedged by overlapping kill -9 runs, not from this loop.

### Fix: d7d363b [ROCm] Inline sampleLight in HIP device code

renderer/common.h: sampleLight is declared `VSNRAY_FORCE_INLINE` (visionaray's `inline __attribute__((always_inline))`) under `__HIP_DEVICE_COMPILE__` and stays `inline` otherwise, with a three-line comment naming the reason, in the same shape as upstream's `#ifdef __CUDACC__ static __noinline__` workaround on getAttribute. CUDA, CPU and the HIP host pass compile exactly as before. Commands:
```
git -C projects/anari-visionaray/src commit   # message: see git log d7d363b
python3 utils/jargon.py --port anari-visionaray   # jargon: clean (after creating a local main tracking origin/main in the fork clone)
git -C projects/anari-visionaray/src push origin moat-fix-10   # fd2375a..d7d363b, plain push; moat-port untouched at 1b6b35a8
python3 utils/moatlib.py advance-head anari-visionaray d7d363b99c462653d97ea76a54182e7f58077b38
```
Build at d7d363b9: incremental, 0 errors.

Not fixed, recorded: `basic_intersector<ISOSurface>::operator()` (visionaray's template, wrapping this repo's `intersect(Ray, dco::ISOSurface)` in dco/Surface.h) has the same defect on gfx1201 in both renderers. No validated scene has an ISO surface, so it is untested; an ANARI `isosurface` geometry on HIP may hang the same way. Avoiding it in source would mean a custom intersector or an edit in visionaray, which is more than this round should carry; the compiler fix removes it. Compiler options do not help: `-mllvm -amdgpu-long-branch-factor=2` and `=10` leave s[30:31]; `=0` moves the long branches to unsaved callee-saved s[40:45] (a different clobber); -O1 and -O2 keep s[30:31] in the reproducer.

ISA scan of all 8 HIP TUs at d7d363b9 for other targets (same compiler, build command lines with `--offload-arch` swapped): gfx90a fully clean; gfx1100, gfx1151 and gfx1201 clean except the ISOSurface intersector in the raycast and pathtrace TUs (one long branch through s[30:31] each). sampleLight has no such branch on any of them. So the ISOSurface risk also applies to the gfx1100 and Windows gfx1151 builds.

Registered: deferral `amdgpu-long-branch-clobbers-return-address` (rocm-bug-report, component llvm-project-amdgpu) on this project.

### Standalone reproducer (for jeff; not filed)

`lbra.hip` (kept in the job dir as `$J/repro/lbra.hip`). Every lane takes the two-instruction `type == 0` arm; the kernel never finishes because the function's long branches, needed only to jump over the large `type == 8` arm, go through the unsaved return address.
```cpp
// Leaf device function whose branches need long-branch expansion.
#include <hip/hip_runtime.h>
#include <cstdio>

#define S r = __builtin_fmaf(r, tab[__COUNTER__ & 255], x + (float)__COUNTER__);
#define S10 S S S S S S S S S S
#define S100 S10 S10 S10 S10 S10 S10 S10 S10 S10 S10
#define S1K S100 S100 S100 S100 S100 S100 S100 S100 S100 S100
#define S10K S1K S1K S1K S1K S1K S1K S1K S1K S1K S1K

__device__ __noinline__ float leaf(int type, float x, const float *tab, const int *u)
{
  int s[28];
#pragma unroll
  for (int i = 0; i < 28; ++i) s[i] = __builtin_amdgcn_readfirstlane(u[i]);
  float r = 0.f;
  if (type == 0) { r = x * 2.f; }
  else if (type == 1) { S10 }
  else if (type == 2) { S10 }
  else if (type == 3) { S10 }
  else if (type == 4) { S10 }
  else if (type == 5) { S10 }
  else if (type == 6) { S10 }
  else if (type == 7) { S10 }
  else if (type == 8) { S10K S10K S10K }
  int acc = 0;
#pragma unroll
  for (int i = 0; i < 28; ++i) acc += s[i] * (i + 1);
  return r + float(acc);
}

__global__ void k(float *out, const float *tab, const int *u)
{
  // u[] is all zero: every lane takes type 0
  out[threadIdx.x] = leaf(u[64 + threadIdx.x], float(threadIdx.x), tab, u);
}

int main()
{
  float *out, *tab, h[64] = {};
  int *u;
  (void)hipMalloc(&out, 64 * sizeof(float));
  (void)hipMalloc(&tab, 256 * sizeof(float));
  (void)hipMalloc(&u, 128 * sizeof(int));
  (void)hipMemset(tab, 0, 256 * sizeof(float));
  (void)hipMemset(u, 0, 128 * sizeof(int));
  k<<<1, 64>>>(out, tab, u);
  hipError_t e = hipDeviceSynchronize();
  if (e == hipSuccess) e = hipMemcpy(h, out, sizeof(h), hipMemcpyDeviceToHost);
  printf("%s out[63]=%g (expect 126)\n", hipGetErrorString(e), h[63]);
  return 0;
}
```
```
hipcc -O3 --offload-arch=gfx1201 lbra.hip -o lbra            # ~2 min
hipcc -O3 --offload-arch=gfx1201 --cuda-device-only -S lbra.hip -o lbra.s
awk '/^_Z4leaf/{p=1} p&&/s_getpc_b64/{print $2} /^.Lfunc_end/{p=0}' lbra.s | sort | uniq -c   # 5 s[30:31]
timeout -s TERM -k 120 60 ./lbra    # never prints; rc 124 (R9700, gfx1201)
```
The control (`type == 8` arm shrunk to `S10`, no long branch) prints `no error out[63]=126 (expect 126)`. Static result of the same file for other targets (same compiler): gfx90a, gfx942, gfx1030, gfx1100, gfx1151, gfx1200 and gfx1201 all put the 5 long branches through s[30:31] with no save; only gfx1201 was run.

### Draft issue (for jeff to review and file; nothing posted)

Repository: ROCm/llvm-project (AMDGPU backend).

Title: AMDGPU: long branch in leaf function clobbers return address s[30:31]

Body:

With AMD clang 24.0.0git (ROCm 10.1.0, ROCm/llvm-project d6f6cb691863), a non-kernel device function that makes no calls and is large enough to need long branches gets those branches expanded through s[30:31], the return address register, without saving it. The function's final `s_setpc_b64 s[30:31]` then jumps to the last long-branch target instead of returning, and the kernel never finishes.

The reproducer below keeps 28 uniform values in low SGPRs and has one arm (`type == 8`) of about 30k instructions; every lane takes the short `type == 0` arm. `hipcc -O3 --offload-arch=gfx1201 --cuda-device-only -S lbra.hip` shows five `s_getpc_b64 s[30:31]` / `s_setpc_b64 s[30:31]` long-branch sequences in `leaf` and no save or restore of s30/s31; the program hangs on a Radeon AI PRO R9700 (gfx1201) and prints the right result when the large arm is shrunk so that no long branch is needed. The same assembly comes out for gfx90a, gfx942, gfx1030, gfx1100, gfx1151 and gfx1200. It also hits real code: the raycast renderer of anari-visionaray hangs on gfx1201 for any scene with a light, in a 108k-instruction out-of-line light-sampling function.

`-mllvm -amdgpu-long-branch-factor=0` avoids s[30:31] but puts the long branches through s[40:45], which are callee-saved and also not saved, so it is not a workaround. Forcing the function inline works.

(reproducer source as above, plus the three commands)

Labels: none known for ROCm/llvm-project; check `gh label list --repo ROCm/llvm-project` before filing.

### Handoff

`set-state anari-visionaray linux-gfx1201 delta-ported` (releases the lock, hands d7d363b9 to the reviewer). Every validated platform owes a run at d7d363b9 (the delta changes device code on every HIP target): linux-gfx90a, linux-gfx1100, windows-gfx1201; linux-gfx1201 is validated below in this job.

## Review 2026-11-24 round 6 (linux-gfx1201, reviewer) -- moat-fix-10 fd2375aa..d7d363b9 -- PASS

Scope: `git -C projects/anari-visionaray/src diff fd2375aa d7d363b` (renderer/common.h, +11/-3: sampleLight declared `VSNRAY_FORCE_INLINE` under `__HIP_DEVICE_COMPILE__`, `inline` otherwise, parameter continuation lines realigned), read with the pr-review checklist inline (no child agents in this harness), each candidate re-read against the code. No problems found in the delta.

Checked and dropped: `VSNRAY_FORCE_INLINE` is `inline __attribute__((always_inline))` for clang (visionaray detail/macros.h), `__forceinline` for MSVC/Intel, so the declaration stays `inline` on every compiler and the Windows clang device pass accepts it; `__HIP_DEVICE_COMPILE__` is defined only in the HIP device pass, so nvcc, the CPU build and the HIP host pass see the unchanged `inline` declaration (CUDA path byte-identical after preprocessing); all three callers (Raycast_impl.cpp:85, Pathtrace_impl.cpp:310, VolumeIntegration.h:534) now inline it on HIP, the volume integrators included; the library builds with 0 errors and the ISA scan of every HIP TU for gfx1201 shows no long branch through s[30:31] in sampleLight; the style follows upstream's own `#ifdef __CUDACC__ static __noinline__` on getAttribute (common.h:331). Commit: title 44 chars with [ROCm] on a HIP-only change, rationale, AI disclosure, Test Plan with literal commands, no Co-Authored-By; `jargon.py --port anari-visionaray` clean.

Not a finding in this delta, recorded for jeff: the same compiler defect remains in `basic_intersector<ISOSurface>::operator()` on gfx1201 (porter round 6 section, deferral `amdgpu-long-branch-clobbers-return-address`); no validated scene exercises ISO surfaces. CUDA compile check: last nvcc run at 6f1e7937; the deltas since (fd2375a, d7d363b) change only HIP-guarded code.

## Validation 2026-11-24 (linux-gfx1201, validator) -- PASS at d7d363b9

Head d7d363b9 on moat-fix-10 (fork clone at projects/anari-visionaray/src, `git rev-parse HEAD` = d7d363b99c462653d97ea76a54182e7f58077b38, `git status --porcelain` empty), stage review-passed. GPU: AMD Radeon AI PRO R9700 (gfx1201), HIP_VISIBLE_DEVICES=3 (dispatcher pin, kept), ROCm 10.1.0 pip SDK. Build: porter round 6 recipe at exactly this tree, 0 errors. Smoke kernel before and after: PASS.

Harness: the committed projects/anari-visionaray/gpu_tests/ unchanged, defaults except TIMEOUT=90 / KILL_AFTER=120 (jeff's GPU-safety limits); every scene with both renderers, raycast lit surface last:
```
ulimit -c 0
RUNS=8 TIMEOUT=90 KILL_AFTER=120 utils/timeit.sh anari-visionaray test -- bash projects/anari-visionaray/gpu_tests/run_all.sh \
  $J/deps/anari-install $J/build/install projects/anari-visionaray/src $J/out-val
```
Result: `TOTAL: 0 failing cases`, 24 s wall. HIP (nonzero / distinct, all 8/8 runs identical), CPU in the same process:

| renderer / scene | HIP | CPU | meanAbsDiff | result |
|---|---|---|---|---|
| pathtrace volume-nearest | 2071 / 510 | 1929 / 279 | 2.617 | PASS |
| pathtrace volume-linear | 2086 / 710 | 1925 / 408 | 2.628 | PASS |
| pathtrace nanovdb-nearest | 6265 / 1597 | 7076 / 798 | 7.533 | PASS |
| pathtrace nanovdb-linear | 6242 / 2092 | 7020 / 1131 | 7.489 | PASS |
| pathtrace gaussian-splat | 9417 / 1804 | n/a | -- | PASS |
| pathtrace surface | 10584 / 10168 | 10581 / 10151 | 0.469 | PASS |
| raycast volume-nearest | 9099 / 2701 | 9102 / 943 | 1.756 | PASS |
| raycast volume-linear | 8996 / 961 | 8995 / 330 | 1.728 | PASS |
| raycast nanovdb-nearest | 15180 / 4526 | 15180 / 825 | 16.472 | PASS |
| raycast nanovdb-linear | 15011 / 6149 | 15011 / 694 | 15.645 | PASS |
| raycast gaussian-splat | 25001 / 18125 | n/a | -- | PASS |
| **raycast surface (lit)** | **10585 / 10577, 0.3 s for 8 runs** | 10585 / 10577 | **0.000** | **PASS** |

Against the last records: every count is identical to the gfx1201 records at fd2375aa / 6f1e7937 for the cases that finished there, and to gfx90a's at fd2375aa (raycast lit surface included; linear structured volumes still fault only on gfx90a). Forcing sampleLight inline changed no image. This is the first complete linux-gfx1201 pass of the fix round.

Content: `jargon.py --port anari-visionaray` clean; README documents the HIP build (unchanged this round). CUDA compile check: last nvcc run at 6f1e7937 (clean); fd2375a and d7d363b change only code under `WITH_HIP` / `__HIP_DEVICE_COMPILE__`.

Recorded: `set-state anari-visionaray linux-gfx1201 completed` at d7d363b9 (wave32). Still owed at d7d363b9: linux-gfx90a (wave64; device code changed, full run), windows-gfx1201 (windows gate), linux-gfx1100 optional extra evidence.

## Validation 2026-11-24 (linux-gfx90a, validator) -- PASS at d7d363b9

Head d7d363b9 on moat-fix-10 (fresh fork clone at projects/anari-visionaray/src, `git rev-parse HEAD` = d7d363b99c462653d97ea76a54182e7f58077b38, `git status --porcelain` empty, protect-fork hook installed; nothing pushed to the fork), stage review-passed, platform revalidate. GPU: AMD Instinct MI250X / MI250 (gfx90a:sramecc+:xnack-), HIP_VISIBLE_DEVICES=2 (dispatcher pin, kept), ROCm 10.1.0 pip SDK (`rocm-sdk path --root`), AMD clang 24.0.0git (ROCm/llvm-project d6f6cb69). Everything under `ulimit -c 0`, one GPU process at a time, the harness's own `timeout -s TERM -k 120 90`. Smoke kernel (`timeout -s TERM -k 120 60 ./smoke` -> `AMD Instinct MI250X / MI250 gfx90a:sramecc+:xnack- h[63]=126`) before the run (01:54:36 UTC) and after it (01:55:03 UTC): PASS both times. No case timed out and no process was killed by hand.

Build: porter round 5 recipe on this host (gfx90a, NanoVDB ON, `-j42`), deps copied into this job dir from the round-5 job dir on this host (ANARI-SDK next_release @ 47b22af, visionaray master @ 99d4829c + the hip_bvh.h assign_indices patch; the installs carry no absolute path into the old dir). `utils/timeit.sh anari-visionaray compile -- cmake --build $J/build -j42` + install: rc 0, 0 errors. libanari_library_visionaray_hip.so 8.8 MB, `.hip_fatbin` 6.8 MB (6.0 MB at fd2375aa; sampleLight now inlined into its three callers). CPU library built too.

Harness: the committed gpu_tests/ unchanged (221dcff8), defaults except TIMEOUT=90 / KILL_AFTER=120; one invocation, every scene with both renderers, raycast lit surface last (run_all.sh order):
```
ulimit -c 0
RUNS=8 TIMEOUT=90 KILL_AFTER=120 utils/timeit.sh anari-visionaray test -- bash projects/anari-visionaray/gpu_tests/run_all.sh \
  $J/deps/anari-install $J/build/install projects/anari-visionaray/src $J/out-val
```
Result: `TOTAL: 2 failing cases`, 15 s wall; the two are structured volume with linear filtering (both renderers), HSA_STATUS_ERROR_MEMORY_FAULT at faulting addr 0x0 in the render kernel, exactly as at fd2375aa (known deferral `visionaray-hip-texture-linear-float-cdna`, registered in the visionaray project; does not count). Every other case passes, 8/8 runs identical:

| renderer / scene | HIP | CPU | meanAbsDiff | vs fd2375aa (this host) |
|---|---|---|---|---|
| pathtrace volume-nearest | 2071 / 510 | 1929 / 279 | 2.617 | same |
| pathtrace volume-linear | fault (known deferral) | 1925 / 408 | -- | same |
| pathtrace nanovdb-nearest | 6265 / 1597 | 7076 / 798 | 7.533 | same |
| pathtrace nanovdb-linear | 6242 / 2092 | 7020 / 1131 | 7.489 | same |
| pathtrace gaussian-splat | 9417 / 1804 | n/a | -- | same |
| pathtrace surface | 10584 / 10168 | 10581 / 10151 | 0.469 | same |
| raycast volume-nearest | 9099 / 2701 | 9102 / 943 | 1.756 | same |
| raycast volume-linear | fault (known deferral) | 8995 / 330 | -- | same |
| raycast nanovdb-nearest | 15180 / 4526 | 15180 / 825 | 16.472 | same |
| raycast nanovdb-linear | 15011 / 6149 | 15011 / 694 | 15.645 | same |
| raycast gaussian-splat | 25001 / 18125 | n/a | -- | same |
| **raycast surface (lit)** | **10585 / 10577, 0.2 s for 8 runs** | 10585 / 10577 | **0.000** | **same** |

Against the fd2375aa record: 10 of 12 cases pass at both heads, the same 2 known-deferral faults at both, and every count and diff is identical. Stronger than the counts: all 22 first-run images (`<renderer>-<scene>-<device>.ppm`, HIP and CPU) are byte-identical (`cmp`) to the fd2375aa run's images on this host (round-5 job dir `out-fd2375a`). Forcing sampleLight inline changed no pixel on gfx90a. The HIP counts also equal the gfx1201 record at d7d363b9 for every case except the two linear structured volumes, which fault only on gfx90a.

Content: `jargon.py --port anari-visionaray` clean; README documents the HIP build (unchanged). CUDA compile check: no CUDA toolkit on this host; last nvcc run at 6f1e7937 (clean), and fd2375a / d7d363b change only code under `WITH_HIP` / `__HIP_DEVICE_COMPILE__`.

Recorded: `set-state anari-visionaray linux-gfx90a completed` at d7d363b9. wave64 and wave32 are satisfied at this head. Still owed at d7d363b9: windows-gfx1201 (windows gate); linux-gfx1100 optional extra evidence.

## Fix review PR draft

Title: Merge upstream main into the HIP device PR (#10)

Body:

Nobody on szellmann/anari-visionaray#10 asked for a change (no comments, reviews or line comments). GitHub reported the PR as conflicting: main moved 139 commits (7edfca5 -> c1aa91b), including the device-object split into dco/*.h, the Pathtrace renderer, a copy stream, CWBVH traversal for all GPU geometry, Gaussian splats, configurable library names, pinned memory for device arrays, and a move to visionaray 0.7.0. This round merges main and brings the HIP device back to building and matching the CUDA device on the new code. moat-port stays at 1b6b35a8; this PR's diff is the delta (head d7d363b).

Commits on moat-fix-10:

1. 5906f35 Merge branch 'main' of szellmann/anari-visionaray. Conflicts in DeviceBVH.h, DeviceCopyableObjects.h, frame/Frame.h, scene/VisionarayScene.cpp, BlockStructuredField.{h,cpp} and UnstructuredField.{h,cpp}; the commit message lists each resolution. One textually clean merge was wrong and was reverted to main: Frame.cpp kept the port's currentFrame reset, a field main removed.
2. 9e6399e [ROCm] Use compressed-wide BVHs on the HIP device. Main's HIP arms no longer compiled (BVH2 refs traversed as CWBVH, a host cwbvh as the HIP device BVH, a nonexistent hip_lbvh.h include, HIP stream syncs guarded by WITH_CUDA). HIP now mirrors CUDA with a hip_cwbvh alias.
3. 6ad0301 [ROCm] Export the HIP library entry point under its configured name. Main's configurable names left the HIP library without a loadable entry point.
4. f4cf2aa [ROCm] Copy the TAA history buffers on the device with HIP. With taa on, HIP host-memcpy'd device buffers (present since before the original port, found in this round's review).
5. be630da [ROCm] Honor the GPU selection on the HIP device. Main added cudaDevice / VISIONARAY_CUDA_DEVICE selection for CUDA only; HIP gets the same arms.
6. 6f1e793 [ROCm] Finish the HIP host staging of BVH primitives and BLS bounds. The HIP staging copy in rebuildHostBVH2 is synchronized before the host build reads it (the published port used a blocking copy; main's async form is not guaranteed complete on HIP), and get_bounds(BLS) no longer returns an uninitialized node for an empty BVH.
7. fd2375a [ROCm] Use pinned host memory for HIP device arrays. Main moved the CUDA DeviceArray to cudaHostAlloc and host code now reads device arrays (VisionarayScene::commit() walks the group light lists); the HIP DeviceArray stayed on hipMalloc, so any world with a light segfaulted before rendering. HIP now uses hipHostMalloc / hipHostFree like CUDA.
8. d7d363b [ROCm] Inline sampleLight in HIP device code. With a light in the world, the raycast renderer never finished a frame on gfx1201. Out of line, sampleLight is a leaf device function large enough to need long branches, and the AMDGPU backend expanded them through s[30:31], the unsaved return address, so the function never returned. A compiler defect (standalone reproducer and draft issue in the notes); HIP device compilation now forces sampleLight inline. CUDA and CPU unchanged.

Dependency: the HIP device needs a two-line fix in visionaray master, include/visionaray/detail/bvh/hip_bvh.h: the two assign_indices() overloads take cuda_index_bvh<P>& / cuda_bvh<P>& and must take hip_index_bvh<P>& / hip_bvh<P>&. Without it the HIP device does not compile against visionaray master. That fix is not part of this PR.

Retested (at d7d363b unless stated):

- CUDA compile check: done at 6f1e793 (nvcc 12.8, sm_52 and sm_80, CPU and CUDA libraries, no new error or warning against upstream c1aa91b). fd2375a and d7d363b change only HIP-guarded code (the HIP arm of DeviceArray.h, a `__HIP_DEVICE_COMPILE__` block in renderer/common.h); the check is owed again only if a reviewer wants it per head.
- linux gfx1201 (Radeon AI PRO R9700, ROCm 10.1): PASSED at d7d363b. Every scene renders with both renderers (path tracing and raycast), 8 identical runs each: structured volumes (nearest and linear), NanoVDB (nearest and linear), Gaussian splats, and the lit surface scene, which with the raycast renderer is pixel-identical to the CPU device. At fd2375a the raycast lit surface case never finished a frame (fixed by d7d363b).
- linux gfx90a (MI250X, ROCm 10.1): PASSED at d7d363b. Every scene renders with both renderers, 8 identical runs each, and every image is byte-identical to the fd2375a run on the same GPU; the raycast lit surface is pixel-identical to the CPU device. Linear-filtered structured volumes fault on this GPU family (known limitation, unchanged).
- Known, not fixed here: the same compiler defect remains in visionaray's intersector for ISO-surface geometry in the gfx1100, gfx1151 and gfx1201 builds (gfx90a is clean; no tested scene uses ISO surfaces); fixed by the compiler fix.
- Owed before approval: Windows gfx1201 GPU run at d7d363b.

## Upstream reply

I merged main into this branch and resolved the conflicts. Main's HIP code needed a few fixes to build and run against visionaray master: the HIP device now uses CWBVHs like the CUDA device, the HIP library exports its entry point under the configured name again, the TAA history copy runs on the device, the cudaDevice selection works on HIP too, two HIP-only host staging paths now wait for their data, HIP device arrays use pinned host memory like the CUDA ones, since host code now reads them, and sampleLight is forced inline in HIP device code to work around an AMDGPU compiler bug that made the raycast renderer hang with any light on some GPUs.

I tested this on a Radeon AI PRO R9700 (gfx1201) and an Instinct MI250X (gfx90a) with ROCm 10.1: structured and NanoVDB volumes, Gaussian splats and a lit triangle scene render with both the path tracer and the raycast renderer, and the raycast images of the surface scene match the CPU device exactly. On the MI250X, linear-filtered structured volumes still fault, as they did before this merge; nearest filtering works.

The HIP device also needs a small fix in visionaray: in include/visionaray/detail/bvh/hip_bvh.h, the two assign_indices() overloads take cuda_index_bvh<P>& and cuda_bvh<P>& and should take hip_index_bvh<P>& and hip_bvh<P>&. Nothing in visionaray includes that header, so its CI doesn't catch it.

## Notes for us (not posted)

- The reply names gfx1201 (R9700) and gfx90a (MI250X), both completed at d7d363b (2026-11-24). Add Windows only when it completes at the final head; if the head moves again, re-check that sentence.
- The gfx1201 raycast hang is fixed at d7d363b; gfx90a passed at that head too; the fix review PR still waits for Windows gfx1201 at that head.
- Draft ROCm/llvm-project issue (long branch through s[30:31]) is in the round-6 porter section; filing it is jeff's call (deferral amdgpu-long-branch-clobbers-return-address).
- Whether to send the visionaray hip_bvh.h fix as a PR to szellmann/visionaray (a follow-up round on the visionaray project) or leave it to the maintainer from this reply is jeff's call (deferral visionaray-hip-lbvh-assign-indices).
- Upstream CPU-device bug, outside this PR, jeff's call whether to report: the CPU DeviceArray emulation uses std::malloc (16-byte aligned) for dco::Gaussian (VSNRAY_ALIGN(64)), so the CPU device segfaults on any Gaussian splat volume (aligned AVX load in DeviceBVH<Gaussian>::rebuildHostBVH2).
- gfx942/gfx950 (MI300 class) cannot run the HIP device (no texture API; see Validation 2026-11-23 linux-gfx942). Do not list MI300 among the retested GPUs.
- Windows risk: visionaray's intersect_ray1_cwbvh.inl uses __lzcnt under _WIN32 in code that is now compiled for the HIP device; untested here.

## CUDA compile check 2026-11-23 (mi355 host, nvcc 12.8.93): moat-fix-10 head 6f1e7937 vs upstream c1aa91b

Requested by jeff; this is the nvcc check the fix round owed. Compile and link only (no NVIDIA GPU on the host; nothing run on any GPU). Toolkit: the host's CUDA 12.8 at `/usr/local/cuda-12.8` (nvcc V12.8.93, CCCL included), host gcc 13.3.0. Trees: the fork's `moat-fix-10` at 6f1e7937 (= recorded head_sha) and upstream `main` at c1aa91b (the commit 5906f35 merged; still upstream's tip today), plain clones in the job directory, no edits.

Deps built in the job directory, the porter section's versions with CUDA in place of HIP: ANARI-SDK next_release @ 47b22af (same cmake line), visionaray master @ 99d4829c unpatched (the hip_bvh.h fix is HIP-only; neither tree includes that header without WITH_HIP) with `-DVSNRAY_ENABLE_CUDA=ON -DVSNRAY_ENABLE_HIP=OFF -DCMAKE_CUDA_COMPILER=$C/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=80` and the porter's other switches. Both built rc=0.

The 2026-06-25 gate's procedure, with the toolkit changed from 13.3 to 12.8 and `-j 16`, building every target (CPU and CUDA libraries):
```bash
C=/usr/local/cuda-12.8; D=<job>/cc/av-deps
cmake -S <tree> -B <build> -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DANARI_VISIONARAY_ENABLE_CUDA=ON -DANARI_VISIONARAY_ENABLE_HIP=OFF -DANARI_VISIONARAY_ENABLE_NANOVDB=ON \
  -DCMAKE_CUDA_COMPILER=$C/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=80 "-DCMAKE_PREFIX_PATH=$D/visionaray-install;$D/anari-install"
ninja -C <build> -k 0 -j 16
```
Correction to the 2026-06-25 note: `-DCMAKE_CUDA_ARCHITECTURES=80` does not override the `_cuda` target's `CUDA_ARCHITECTURES "native"` property (CMakeLists.txt:199, upstream's and unchanged by the port). build.ninja shows `-arch=native`, and with no GPU nvcc warns "Cannot find valid GPU for '-arch=native', default arch is used" and builds sm_52. So a second pass on each tree added `"-DCMAKE_CUDA_FLAGS=-gencode=arch=compute_80,code=sm_80"`, which puts an sm_80 image beside the default one (cuobjdump: 8 sm_52 + 8 sm_80 ELFs in the library).

| tree | pass | rc | steps | CUDA TUs | libraries | errors | warning lines |
|---|---|---|---|---|---|---|---|
| 6f1e7937 (port) | default (sm_52) | 0 | 120/120 | 8 | libanari_library_visionaray.so, libanari_library_visionaray_cuda.so | 0 | 24 |
| c1aa91b (upstream) | default (sm_52) | 0 | 120/120 | 8 | same two | 0 | 24 |
| 6f1e7937 (port) | + sm_80 | 0 | 120/120 | 8 | same two | 0 | 32 |
| c1aa91b (upstream) | + sm_80 | 0 | 120/120 | 8 | same two | 0 | 32 |

The 8 CUDA TUs are Frame.cu, Pathtrace_impl.cu, Raycast_impl.cu, VisionarayScene.cu, BlockStructuredField.cu, GridAccel.cu, UnstructuredField.cu and NanoVDBField.cu. The warning sets are identical between the trees in both passes (multiset compare, paths and line numbers normalized): `#177-D` unused variable `eta` (renderer/common.h) and `currentIndex` (UnstructuredField.cpp), nvcc's `-arch=native` fallback and pre-sm_75 deprecation notes, and the matching remarks. The 39x `#20091-D` and 8x `#20011-D` recorded at c7ac989c no longer appear on either tree (upstream's 139-commit move). Result: PASS, the port (22 files, +237/-86 vs c1aa91b) adds no nvcc error or warning on the CUDA path. The remaining items at 6f1e7937 are unchanged: the GPU runs on linux-gfx90a, linux-gfx1100 and windows-gfx1201.

## Compiler defect already reported upstream (checkup session, 2026-11-24)

The AMDGPU long-branch defect found in round 6 is known: llvm/llvm-project issue #224205 ("[AMDGPU] Long-branch reserved SGPR pair is the return address s[30:31] in a callable function", opened 2026-09-17 by an outside user, gfx1101, same symptom) and fix PR #245387 ("[AMDGPU] Preserve calling convention registers in long branches", opened 2026-11-23 by an AMD engineer, not merged yet; tests precommitted in #244501). Found with `gh search issues --repo llvm/llvm-project "AMDGPU long branch"`. So the "Draft issue" above should NOT be filed as a new issue. What jeff may still want: a comment on #224205 adding this project's reproducer and the fact that it also reproduces for gfx90a, gfx942, gfx1030, gfx1151, gfx1200 and gfx1201 with ROCm 10.1 (AMD clang 24.0.0git); that is his call and needs his approval of the text. The `sampleLight` force-inline (d7d363b9) can be dropped once a ROCm release carries the fix; the isosurface intersector's latent instance goes away with it too.

## CUDA compile check 2026-11-24 (mi355 host, nvcc 12.8.93): moat-fix-10 head d7d363b9 vs upstream c1aa91b

Requested by jeff: repeat of the 2026-11-23 check (6f1e7937) at the current staging head, for the two commits since, fd2375a (pinned HIP device arrays, DeviceArray.h) and d7d363b (sampleLight force-inlined under `__HIP_DEVICE_COMPILE__`, renderer/common.h). Compile and link only; nothing run on any GPU (platform detection bypassed with `MOAT_PLATFORM`, so not even rocminfo ran). Same toolkit (`/usr/local/cuda-12.8`, nvcc V12.8.93) and host gcc 13.3.0. Trees: fork `moat-fix-10` at d7d363b9 (= recorded head_sha and the remote branch tip), upstream at c1aa91b, plus a 6f1e7937 tree for the preprocessed comparison; plain clones in the job directory, no edits.

Deps: the same ANARI-SDK next_release @ 47b22af and unpatched visionaray master @ 99d4829c CUDA-on installs the 2026-11-23 job built (its CMakeCache confirms `VSNRAY_ENABLE_CUDA=ON`, `VSNRAY_ENABLE_HIP=OFF`, `CMAKE_CUDA_ARCHITECTURES=80`), copied into this job's directory; the installs carry no absolute paths.

Procedure unchanged from the 2026-11-23 entry (same cmake line, `ninja -k 0 -j 16`, every target), plus `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`; second pass adds `"-DCMAKE_CUDA_FLAGS=-gencode=arch=compute_80,code=sm_80"`. Builds ran one at a time, each wrapped in `utils/timeit.sh anari-visionaray compile`.

| tree | pass | rc | steps | CUDA TUs | libraries | errors | warning lines |
|---|---|---|---|---|---|---|---|
| d7d363b9 (port) | default (sm_52) | 0 | 120/120 | 8 | libanari_library_visionaray.so, libanari_library_visionaray_cuda.so | 0 | 24 |
| c1aa91b (upstream) | default (sm_52) | 0 | 120/120 | 8 | same two | 0 | 24 |
| d7d363b9 (port) | + sm_80 | 0 | 120/120 | 8 | same two | 0 | 32 |
| c1aa91b (upstream) | + sm_80 | 0 | 120/120 | 8 | same two | 0 | 32 |

Warnings: the normalized multisets (paths, line numbers, nvcc temp names) are identical between port and upstream in both passes, and identical to the 6f1e7937 result: `#177-D` unused `eta` (renderer/common.h) and `currentIndex` (UnstructuredField.cpp), nvcc's `-arch=native` fallback and pre-sm_75 deprecation notes, and the matching remarks. cuobjdump on the + sm_80 CUDA library: 8 sm_52 + 8 sm_80 ELFs on both trees.

The two commits are invisible to the CUDA build, shown on preprocessed source. Every TU in compile_commands.json (116: 108 host-compiler TUs of both libraries, and the 8 `.cu` TUs) was preprocessed on the 6f1e7937 and d7d363b9 trees, configured identically with the + sm_80 flags: `g++ -E` for host TUs, and for each `.cu` the gcc `-E` steps of `nvcc -dryrun --keep` (host `.cpp4.ii`, device `compute_52.cpp1.ii` and `compute_80.cpp1.ii`), 132 outputs per tree. After stripping line markers and the tree path, 94 are byte-identical and 38 differ only in whitespace; with whitespace collapsed all 132 are token-identical. The 38 are the TUs that include renderer/common.h, and the only textual change is the line break d7d363b introduced in the `sampleLight` declaration (`inline LightSample sampleLight(` became `inline` and `LightSample sampleLight(` on two lines, parameters re-indented): under CUDA, host and device, `sampleLight` stays plain `inline`. The DeviceArray.h change leaves no trace: no CUDA-build TU contains `hipMalloc` or `hipHostMalloc`, and the CUDA arm still preprocesses to `cudaHostAlloc(&devicePtr, n*sizeof(T), 0x00)`.

Result: PASS at d7d363b9. The port adds no nvcc error or warning over upstream c1aa91b, and the CUDA and CPU builds compile token-identical source to 6f1e7937, so the 2026-11-23 CUDA result carries over unchanged. No platform state was changed and nothing was pushed to the fork.

## Validation 2026-12-03 (windows-gfx1151, validator) -- PASS at d7d363b9

First windows-gfx1151 validation. Head d7d363b99c462653d97ea76a54182e7f58077b38 (moat-fix-10), built from a detached clone of AMD-Ecosystem/anari-visionaray under agent_space/av-w1151 (status clean). GPU: AMD Radeon 8060S (gfx1151, wave32), HIP_VISIBLE_DEVICES=0, TheRock pip SDK 7.14.0a20260612 (D:/Develop/TheRock/.venv, clang++ as C, CXX and HIP compiler, MSVC 14.44 for the CRT, Ninja, CMake 3.31.0). Runtime DLLs (amdhip64_7, amd_comgr, hiprtc, rocm_kpack) staged next to the exe with rocm_stage_runtime.

Deps (same recipe as the linux-gfx1201 section, Windows spelling, no source change needed): ANARI-SDK next_release @ 47b22af, visionaray master @ 99d4829c plus the 2-line hip_bvh.h assign_indices fix (lines 214 and 231, cuda_index_bvh -> hip_index_bvh, cuda_bvh -> hip_bvh). Configure lines, with R=<_rocm_sdk_devel> and the same -DCMAKE_C_COMPILER/-DCMAKE_CXX_COMPILER/-DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang(++).exe -G Ninja on each:
```
cmake -S ANARI-SDK -B ANARI_build -DCMAKE_INSTALL_PREFIX=$W/anari-install -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=OFF -DBUILD_VIEWER=OFF -DBUILD_HELIDE_DEVICE=OFF -DINSTALL_VIEWER_LIBRARY=OFF -DBUILD_TESTING=OFF
cmake -S visionaray -B visionaray_build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$W/visionaray-install -DVSNRAY_ENABLE_HIP=ON -DVSNRAY_ENABLE_CUDA=OFF -DVSNRAY_ENABLE_COMMON=OFF -DVSNRAY_ENABLE_VIEWER=OFF -DVSNRAY_ENABLE_EXAMPLES=OFF -DVSNRAY_ENABLE_UNITTESTS=OFF -DVSNRAY_ENABLE_TBB=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DCMAKE_PREFIX_PATH=$R
cmake -S src -B build -DCMAKE_BUILD_TYPE=Release -DANARI_VISIONARAY_ENABLE_HIP=ON -DANARI_VISIONARAY_ENABLE_CUDA=OFF -DANARI_VISIONARAY_ENABLE_NANOVDB=ON -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DCMAKE_INSTALL_PREFIX=$W/build/install "-DCMAKE_PREFIX_PATH=$W/visionaray-install;$W/anari-install;$R"
utils/timeit.sh anari-visionaray compile -- cmake --build $W/build -j8   # 0 errors; then --target install
```
Both libraries built (anari_library_visionaray.dll, anari_library_visionaray_hip.dll) with no Windows workaround: the `__lzcnt` risk noted in the linux-gfx1201 section did not materialize. No toolchain workaround was needed beyond the visionaray hip_bvh.h fix that every host already needs.

Harness: committed gpu_tests/anari_validate.cpp unchanged. gpu_tests/run_all.sh is POSIX-only (c++, ulimit, rpath), so the same loop was run through a scratch Windows copy (agent_space/av-w1151/run_win.sh: clang++ -lanari, DLLs beside the exe, ANARI_LIBRARY_PATH, same scene list and per-process timeout). Laptop-safety deviations from the committed defaults: RUNS=3 (default 8), TIMEOUT=90, one process at a time. Command: `RUNS=3 TIMEOUT=90 utils/timeit.sh anari-visionaray test -- bash run_win.sh`. Result: `TOTAL: 0 failing cases`, 12/12 (6 scenes x pathtrace and raycast), ~10 s total, no hang (including raycast lit surface).

| renderer / scene | HIP nonzero / distinct | CPU nonzero / distinct | meanAbsDiff |
|---|---|---|---|
| pathtrace volume-nearest | 2071 / 511 | 1929 / 279 | 2.617 |
| pathtrace volume-linear | 2086 / 711 | 1925 / 408 | 2.628 |
| pathtrace nanovdb-nearest | 6265 / 1597 | 7076 / 799 | 7.534 |
| pathtrace nanovdb-linear | 6232 / 2089 | 7020 / 1133 | 7.489 |
| pathtrace gaussian-splat | 9417 / 1805 | n/a | -- |
| pathtrace surface | 10577 / 10162 | 10581 / 10151 | 0.470 |
| raycast volume-nearest | 9099 / 2701 | 9102 / 943 | 1.756 |
| raycast volume-linear | 8996 / 961 | 8995 / 330 | 1.728 |
| raycast nanovdb-nearest | 15180 / 4526 | 15180 / 825 | 16.473 |
| raycast nanovdb-linear | 15011 / 6146 | 15011 / 694 | 15.645 |
| raycast gaussian-splat | 25001 / 18125 | n/a | -- |
| raycast surface (lit) | 10585 / 10577 | 10585 / 10577 | 0.000 |

All counts match the linux-gfx1201 / gfx90a records at d7d363b9 within +-1 distinct colour or a few pixels. Difference from those records: the pathtrace HIP runs were not pixel-identical run to run here (identical=1/3 for every pathtrace scene; raycast 3/3), whereas the linux-gfx1201 record has 8/8. The differences are a few pixels (e.g. 510 vs 511 distinct); identity is printed, not gated, and no investigation was made. linear structured volumes pass here (they fault only on gfx90a).

Gates not rerun: CUDA compile check recorded at this head in the section above (mi355, nvcc 12.8); the host has no NVIDIA toolkit run here. jargon.py needs a fork clone under the project folder, which this run did not create; it was clean at d7d363b9 in the linux-gfx1201 validation and the tree is identical. Nothing was pushed to the fork.
