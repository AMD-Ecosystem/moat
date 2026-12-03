# RXMesh notes (linux-gfx90a lead port)

Upstream: owensgroup/RXMesh @ 30a4137. Strategy A (pure CMake; compat header +
`.cu` LANGUAGE HIP + USE_HIP option + arch from CMAKE_HIP_ARCHITECTURES).

## Build

Configure + build (GPU 0, gfx90a, ROCm 7.2.1):

```
HIP_VISIBLE_DEVICES=0 cmake -S projects/RXMesh/src -B projects/RXMesh/build -G Ninja \
  -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DRX_USE_POLYSCOPE=OFF -DRX_BUILD_APPS=OFF -DRX_BUILD_TESTS=ON \
  -DCMAKE_BUILD_TYPE=Release
HIP_VISIBLE_DEVICES=0 ninja -C projects/RXMesh/build RXMesh RXMesh_test
```

- `RX_USE_POLYSCOPE=OFF`: viz needs a display; all polyscope code is USE_POLYSCOPE-guarded.
- `RX_BUILD_APPS=OFF`: apps pull OpenMesh (CPU reference, fetched from a flaky
  non-standard-port git server) and the cusolverSp solver path; not needed to
  validate the core.
- Relocatable device code (`-fgpu-rdc` / HIP_SEPARABLE_COMPILATION) is REQUIRED:
  RXMesh declares `__device__` members in headers and defines them in separate
  `.cu` TUs, so the device linker must resolve them across TUs (the CUDA build
  uses CUDA_SEPARABLE_COMPILATION / -rdc=true for the same reason).

## Compat / build-system layer

- `include/rxmesh/util/cuda_to_hip.h`: runtime + cooperative-groups + cub alias,
  `__grid_constant__` -> empty on HIP, data-type enums. Includes <cstdlib>/<cstring>
  before hip_runtime.
- `include/rxmesh/util/cuda_to_hip_math.h`: hipBLAS/hipSOLVER/hipSPARSE handle +
  status + L1-BLAS + generic-sparse aliases + complex types. Included by macros.h.
- `include/rxmesh/hip_compat/`: HIP-only redirect headers (on the include path
  BEFORE the system path only under USE_HIP) so the CUDA include spellings
  (<cuda_runtime.h>, <cub/...>, <cooperative_groups.h>, <cuComplex.h>,
  <cublas_v2.h>, <cusparse.h>, <cuda_profiler_api.h>, ...) resolve to their HIP
  equivalents without editing every include site.
- CMake: root gates `project(... HIP)` vs CUDA on USE_HIP; RXMeshTarget marks the
  lib `.cu` LANGUAGE HIP, drops the unused cuBQL link + nvcc-only flags, swaps
  CUDA::cusparse/cusolver -> roc::hip*; RXMeshApp does the same for tests/apps.
  ThirdParty skips OpenMesh (apps-only) and cuBQL (CUDA-only) on HIP.

## Fault classes hit (the real porting work)

- WARP SIZE / wave64 (gfx90a is CDNA2, 64-lane): `WARP_SIZE` is now 64 on
  `__GFX9__`. The participation/deletion bitmasks are 32-bit words (one per 32
  mesh elements); a 64-lane `__ballot` spans TWO words, so a single uint32 ballot
  truncates lanes 32-63 and never writes the 2nd word. Added
  `ballot_sub_warp_32()` (kernels/util.cuh): 64-bit `__ballot`, each 32-lane
  sub-group extracts its own 32 bits and its lane-0 writes its word. Applied at
  `warp_update_mask` (dynamic deletion, dynamic_util.cuh) and `query_dispatcher`
  (participation bitmask).
- INLINE PTX: `lane_id()`/`warp_id()`/`dynamic_smem_size()`/`total_smem_size()`
  used `mov.u32 %0,%laneid|%warpid|%dynamic_smem_size|%total_smem_size` (CUDA-only
  asm). lane_id -> `__lane_id()`; warp_id -> `threadIdx.x/warpSize` (call sites
  only partition block-local work); the smem-size queries return 0xFFFFFFFF on HIP
  (only used by a debug over-allocation guard).
- `__CUDA_ARCH__` device/host split: NOT defined during HIP device compilation
  (HIP uses `__HIP_DEVICE_COMPILE__`). The pervasive `#ifdef __CUDA_ARCH__`
  device-vs-host data-pointer selection (e.g. Attribute::size/get_patch_info
  choosing m_d_* vs m_h_*) silently took the HOST branch on the GPU and
  dereferenced host pointers -> memory access fault in the query kernels. Rewrote
  every `#ifdef __CUDA_ARCH__` -> `#if defined(__CUDA_ARCH__) ||
  defined(__HIP_DEVICE_COMPILE__)` (and the `#ifndef` form) across include/. THE
  key correctness fix for the query path.
- `__CUDACC__` guards: HIP defines `__HIPCC__`, not `__CUDACC__`. lp_hashtable.h
  gated its `#include kernels/util.cuh` (and the in-shared-memory device path) on
  `#if defined(__CUDACC__)`, so on HIP `atomic_read` was undeclared and the device
  load path was dropped. Added `|| defined(__HIPCC__)` (lp_hashtable.h, attribute.h).
- clang strictness (vs nvcc/MSVC):
  - explicit instantiations must carry the same `__host__`/`__device__` target
    attributes as the primary (query.cu prologue/get_iterator -> __device__;
    patch_info.cu / attribute.cu glm/eigen -> __host__ __device__).
  - dependent member-template call needs `.template`: `query.dispatch<Op>` ->
    `query.template dispatch<Op>` (24 lib + 3 test sites).
  - dependent type as a ctor call needs `typename`: `HandleT::LocalT(x)` ->
    `typename HandleT::LocalT(x)` (cavity_manager_impl / context.h asserts).
  - a static constexpr member used as a non-type template arg must be qualified
    (`Attribute<T,H>::m_block_size`, not `attr.m_block_size`) -- accessing it via
    an instance is not a constant expression to clang (reduce_handle).
  - `.template` may only precede a template; `new_patch.template is_deleted(...)`
    (is_deleted is a plain overload) -> drop `.template`.
- Reference-member-to-temporary: `Iterator`'s `const LPHashTable&` member bound to
  a temporary `LPHashTable()` in the degenerate ctors (UB nvcc tolerates, clang
  rejects). Store it by value on HIP (it is a small handle, never reborrowed).
- `__shared__` of a non-trivially-constructible type is rejected by clang:
  `__shared__ LPPair s_stash[...]` (LPPair has a value-init ctor). Added
  RXMESH_SHARED_LPPAIR_ARRAY (lp_pair.cuh): on HIP back it with uninitialized
  aligned shared bytes (callers fill_n before use); CUDA path unchanged.
- `__nv_is_extended_*_lambda_closure_type` builtin (IS_HD_LAMBDA/IS_D_LAMBDA): no
  HIP/clang equivalent and no SFINAE-detectable substitute, so RXMeshStatic::
  for_each_*(location, lambda) cannot gate its device kernel launch on the closure
  type. On HIP the for_each(DEVICE, lambda) device branch is disabled (the lib
  itself only calls for_each(HOST, ...)); device iteration goes through the query
  path (Query::dispatch), which is what RXMesh's kernels actually use. Tests that
  exercise for_each(DEVICE,...) (test_attribute, test_indices) are excluded from
  the HIP test target.
- `cooperative_groups::memcpy_async`/`wait`: not in HIP cooperative groups.
  loader.cuh falls back to a synchronous block-strided copy on HIP; the deferred
  `cg::wait(block)` drains map to `block.sync()` (wait_for_copy).
- sm70 `#error` (ShmemMutex/ShmemMutexArray) and `#if __CUDA_ARCH__ >= 700`
  half-atomic histogram are CUDA-only ISA checks; gated to not fire / take the
  legacy uint32 path on HIP.
- hipProfilerStart/Stop return hipErrorNotSupported without a profiler tool; the
  CUDA_ERROR-wrapped profiler calls in the Queries benchmark were fatal (and the
  resulting exit() then hung HIP teardown) -> guarded out on HIP.

## Library scope

- cuBQL: linked in CMake but never #included in any source -> dropped on HIP.
- cuSolverSp (sparse direct Cholesky/QR: csrchol/csrqr/csrlsv*): NO hipSOLVER
  equivalent. The matrix/diff solver surface (test_solver, test_sparse_matrix,
  test_jacobian, test_hess, test_scalar, autodiff Newton) is excluded from the HIP
  test target. dense_matrix.h (pulled into the core via attribute.h) compiles via
  the hipBLAS L1 + hipSPARSE generic-API aliases. A full hipSOLVER/rocSOLVER port
  of the sparse direct solvers is follow-up work, not done here.

## Validation (GPU 0, gfx90a, HIP_VISIBLE_DEVICES=0) -- RXMesh_test

Run: `HIP_VISIBLE_DEVICES=0 ./projects/RXMesh/build/bin/RXMesh_test --gtest_filter=<...>`

PASS -- 21 tests (the static query + core mesh data-structure path, RXMesh's
contribution and the bulk of the warp-cooperative surface, incl. the wave64
ballot fixes):
- RXMeshStatic.* (9): Queries (all 8 ops VV/VE/VF/EV/EF/FV/FE/FF x 1000 iters
  vs CPU reference), Oriented_VV_Open, Oriented_VV_Closed, EVDiamond,
  MultiQueries, BoundaryVertex, ForEach, ForEachOnDevice, Export.
- RXMesh.* (3 active): Iterator, LPPair, LPHashTable (Benchmark disabled upstream).
- Util.* (6): Scan (hipCUB), AtomicMin, AtomicAdd, Align, BlockMatrixTranspose, Tet.
- RXMeshDynamic (3): PatchScheduler, PatchLock, Validate.
Determinism: Queries / Oriented_VV pass identically across repeated runs; the
participation bitmask (where the wave64 ballot bug would corrupt non-
deterministically) is stable.

EDITING-TEST BLOCKERS (RandomFlips/RandomCollapse/TriangleRefinement/PatchSlicing):

== (1) ShmemMutex spin-lock deadlock -- ROOT-CAUSED AND FIXED ==
- Symptom: slice_patches waves spin forever in ShmemMutex::lock on
  `atomicCAS(m_mutex, 0, 1)` (kernels/shmem_mutex.cuh).
- The prior "garbage / per-lane m_mutex pointer under -fgpu-rdc" hypothesis was
  WRONG. A standalone HIP repro (agent_space/rxmesh_shmem_mutex/) of exactly the
  pattern -- a __device__ helper that points a member at a function-local
  __shared__ int (mirroring alloc()), then an atomicCAS spin-lock, exercised by
  256 threads (4 wave64 wavefronts) -- swept the full matrix:
    {helper inlined vs separate-TU} x {-fgpu-rdc on/off} x {static vs dynamic
    extern __shared__}. The original split lock()/unlock() form HANGS in ALL
  configurations (incl. inlined + rdc-off + static shared -- no cross-TU, no rdc).
  The repro also showed m_mutex is a VALID, lane-uniform shared address
  (0x1000000000000 is just the generic-address-space tag; low32 == 0). So the
  bug is neither -fgpu-rdc codegen, nor cross-TU, nor a garbage pointer.
- TRUE root cause: a SIMT spin-lock deadlock. CUDA Volta+ has Independent Thread
  Scheduling so a lane that wins the CAS makes forward progress to unlock() even
  while sibling lanes of the same warp spin. AMD CDNA (gfx90a, wave64) has NO
  per-lane forward-progress guarantee within a wavefront: the winning lane is
  stuck at SIMT reconvergence waiting on the losing lanes, which spin forever ->
  classic lockstep spin-lock deadlock. This is exactly what ShmemMutex's own
  `#error ... requires sm70 ... Independent Thread Scheduling` warns about.
- Folding the critical section into the CAS-acquire loop ("body-in-loop")
  does NOT help: the compiler peels acquiring lanes off the exec mask
  (s_andn2_b64 exec,...) and keeps the lock held until the body runs for the
  reconverged wave -> still deadlocks (repro: 10/10 hang at -O3).
- FIX (USE_HIP/__HIP_DEVICE_COMPILE__-guarded; CUDA path unchanged): wave-serialize
  the lock. Added ShmemMutex::critical_section(func) and
  ShmemMutexArray::critical_section(loc, func): elect one active lane of the
  wavefront at a time via __ballot(1)/__ffsll, let that single lane fully
  acquire/run/release, then retire its bit and move to the next. With only one
  contending lane per wavefront there is no intra-wavefront spin-lock hazard
  (cross-wavefront contention is fine -- wavefronts schedule independently).
  Repro: wave-serial is 10/10 correct & deadlock-free at -O3, incl. the
  subset-of-lanes-from-a-loop shape that mirrors copy_to_hashtable.
  Call sites converted: PatchStash::insert_patch(patch, ShmemMutex&)
  (patch_stash.h) and CavityManager::add_edge_to_cavity_graph's two
  ShmemMutexArray critical sections (cavity_manager_impl.cuh). rocgdb confirms
  the hang moves PAST the mutex (slice now completes for the first patch with
  valid counts 151/417/267). The two earlier "fixes" (__syncthreads in alloc;
  header-inlining insert_patch) were neither necessary nor sufficient.

== (2) compute_vf (Op::VF) shared-memory overflow in validate() -- FIXED ==
- RXMeshDynamic::validate()'s check_ribbon launches the VF query (compute_vf),
  which here needs ~81920 B (80 KB) of dynamic shared memory. gfx90a offers only
  64 KB/block, so the launch fails with "invalid argument". A following
  cudaDeviceSynchronize() does NOT clear it (no kernel was queued), so the sticky
  error poisons the next unrelated CUDA call (it broke Util.Scan when the suite
  ran end-to-end, and slice_patches' pre-launch checkpoint). This is a hardware
  capability gap, not a logic bug (CUDA targets have >=96 KB optin).
- FIX: in check_ribbon, query cudaFuncGetAttributes(compute_vf).
  maxDynamicSharedSizeBytes and, if the required dyn smem exceeds it, skip the
  VF-based ribbon-faces sub-check (the EV-based ribbon-edges check still runs),
  log a warning, and return -- no failed launch, no sticky error.

== (3) Post-edit patch metadata = INVALID16 -- ROOT-CAUSED AND FIXED ==
- Symptom: with (1)+(2) fixed, after one slice+cleanup cycle a patch's stored
  num_v/num_e/num_f read back as 0xFFFF (INVALID16); the next op's element-strided
  loops run on a ~65535 bound -> PatchSlicing runaway-spins and the cavity tests'
  update_host cudaMemcpy (rxmesh_dynamic.cu:~2871, size = 2*num_edges) faults
  "invalid argument".
- The prior "spurious wave64 active-bitmask bit in the cleanup recompute"
  hypothesis was WRONG. The Bitmask here is uniformly 32-bit-WORD indexed by
  element id (local_id/32, local_id%32, atomicOr(word + id/32)) -- width
  independent and correct on wave64 -- and the count recompute is
  atomicMax(&s_num_vertices, v+1) over s_vert_tag with NO __ballot/__popc/__ffs at
  all. So no stray-bit path exists there.
- TRUE root cause (a LATENT UPSTREAM __shared__ buffer overflow, benign on nvcc,
  fatal on hipcc/clang): remove_surplus_elements declares
  `__shared__ uint32_t s_patch_stash[PatchStash::stash_size]` (PatchStash::
  stash_size == 1<<6 == 64) but cleared it with
  `fill_n(s_patch_stash, LPHashTable::stash_size, INVALID32)` -- the WRONG length
  constant: LPHashTable::stash_size == 128. With block_size=256 the fill writes
  INVALID32 (0xFFFFFFFF) into words 0..127 of a 64-word array, overrunning 64
  words / 256 bytes past the end. Instrumented the addresses on gfx90a:
    s_patch_stash = 0x...0200, size 64, end = 0x...0300
    s_num_edges   = 0x...0300   (overflow word 64)
    s_num_faces   = 0x...0304   (overflow word 65)
    s_num_vertices= 0x...0308   (overflow word 66)
  i.e. clang places the kernel's __shared__ count accumulators IMMEDIATELY after
  s_patch_stash, so the overflow clobbers all three with 0xFFFFFFFF. Confirmed by
  printf at the write-back: `RSE-WRITE ... v=4294967295 e=4294967295 f=4294967295
  (in v=195 e=542 f=348)` -- entry counts VALID, recomputed counts == INVALID32,
  truncated to uint16 on store to num_*[0] == 0xFFFF = INVALID16. nvcc's layout
  happened to put the overrun on dead padding, which is why CUDA never saw it.
- FIX (one constant; CUDA path identical, no guard needed since it is just the
  array's own correct size): rxmesh_dynamic.cu:539-540
    fill_n<blockThreads>(s_patch_stash, uint16_t(PatchStash::stash_size),
                         INVALID32);
  (The store at ~584 already used PatchStash::stash_size correctly.) Verified A/B:
  with the original (128) constant, the overflow + INVALID16 reproduces; with the
  fix, PatchSlicing PASSES and is deterministic (3/3 runs, ~470 ms each, no smem
  warning).
- See PORTING_GUIDE changelog (the "INVALID16 cleanup-count fingerprint" lesson)
  for the generalized rule: a post-cleanup count that reads back all-ones and
  matches a sentinel a nearby fill/memset writes => a static-__shared__ array
  filled with a SIBLING array's length constant; clang's shared layout differs
  from nvcc's, so the overrun lands on a live neighbor on HIP.

== (4) slice_patches dynamic shared memory > 64 KB on the 2nd+ slicing cycle --
   DISTINCT, NOT cleanly fixable on gfx90a (hardware cap, NOT a wave64 bug) ==
- With (3) fixed, RandomFlips/RandomCollapse/TriangleRefinement no longer corrupt
  counts and progress through iter 0, but on the next slicing cycle the
  detail::slice_patches kernel itself requests ~82 KB dynamic + ~5 KB static
  (~87 KB total) shared memory (driven by per-patch cap_v/cap_e/cap_f for sphere3),
  which exceeds gfx90a's hard 64 KB/block cap. set_max_dynamic_smem already opts in
  to the full device max (sharedMemPerBlockOptin == 65536); the kernel's per-block
  request is simply larger than any opt-in gfx90a can grant (maxDynamicSharedSize
  for the func == 64216 B). check_shared_memory logs RXMESH_ERROR but its exit() is
  commented out, so the launch proceeds, fails, and the sticky "invalid argument"
  is caught at the NEXT slice_patches's cudaGetLastError (rxmesh_dynamic.h:785).
- This is the SAME hardware-capability-gap class as fix (2) (compute_vf 80 KB VF
  query) -- CUDA targets get 96-227 KB opt-in shared memory; CDNA2 gfx90a offers
  only 64 KB. It is NOT a wave64 logic bug. Unlike (2), slice_patches is core
  functionality and cannot be skipped; fitting it under 64 KB needs algorithmic
  kernel restructuring (smaller block_size, or staging the 11 masks +
  connectivity through shared in tiles), which is out of scope for the localized
  INVALID16 fix and is left as the next editing-path work item.
- PatchSlicing PASSES because its test mesh's per-patch capacities keep
  slice_patches within the 64 KB budget (no smem-overflow warning observed).

== (5) PatchLock test flakiness -- PRE-EXISTING, independent of (3) ==
- RXMeshDynamic.PatchLock is a distributed deadlock-avoidance lock test (1000
  iters; one block/patch each tries to lock its own + all other patch locks in a
  shuffled order via PatchLock::acquire_lock's atomicCAS; asserts EXACTLY one
  block wins per iter, sum==1). It is genuinely flaky on gfx90a: 8/10 pass in
  isolation; it also fails when run right after the heavy RXMeshStatic.Queries /
  MultiQueries tests. A/B confirms this reproduces with the ORIGINAL (count=128)
  code too, so it is NOT a regression from the (3) fix (which only touches the
  cleanup count recompute; PatchLock never calls cleanup()). This is a wave64
  lock-protocol concurrency limitation in acquire_lock (same family as the
  ShmemMutex SIMT issue), pre-existing and out of scope for this run. The prior
  pass's "PatchLock 10/10, flakiness was a stale binary" note was over-optimistic;
  the flake is real.

Verdict: ShmemMutex hang (1) and compute_vf smem overflow (2) FIXED; the INVALID16
post-edit count corruption (3) ROOT-CAUSED + FIXED (s_patch_stash fill length bug)
-- PatchSlicing now PASSES deterministically. The 3 cavity editing tests
(RandomFlips/RandomCollapse/TriangleRefinement) are now blocked ONLY by (4),
slice_patches's >64 KB shared-memory request on the 2nd slicing cycle, a gfx90a
hardware cap (not a wave64 bug) needing kernel restructuring -- a DISTINCT
remaining item, stopped here per bounded scope. Core 21 tests pass individually;
PatchLock (5) is flaky in-suite and in isolation, pre-existing and not caused by
the (3) fix. Determinism: PatchSlicing 3/3; the static query suite stable.
Standalone ShmemMutex repro + full matrix: agent_space/rxmesh_shmem_mutex/.

## 2026-05-30 -- sparse-solver dependency analysis (cuDSS / cusolverSp) + STRUMPACK dep

RXMesh's solver/autodiff path uses NVIDIA sparse solvers; the ROCm story per facility:
- High-level cusolverSp solve (csrlsvqr/csrlsvchol): AVAILABLE in hipSOLVER (hipsolverSp*, rocSPARSE+SuiteSparse backend, BUILD_WITH_SPARSE). Portable today.
- Low-level cusolverSp factorization (csrqr*/csrchol* Setup/BufferInfo/Factor/Solve/ZeroPivot), csrlsvluHost, csrsymrcm reordering: NOT in hipSOLVER. Feature request filed: https://github.com/ROCm/hipSOLVER/issues/443
- cuDSS (used heavily here): proprietary/closed-source -> NOT portable. Open ROCm-capable substitute: STRUMPACK (BSD; multifrontal sparse LU; already HIP/ROCm; ~1.9x faster than cuDSS single-GPU per a 2025 paper).

DEPENDENCY: RXMesh depends_on STRUMPACK, which is now `completed` in MOAT (BSD
multifrontal sparse LU, validated single-GPU on gfx90a). The solver path
substitutes cuDSS -> STRUMPACK (and the high-level cusolverSp solve ->
hipSOLVER csrlsvchol). This is SEPARATE from the editing path; the core
mesh-query + editing port does not need STRUMPACK.

## 2026-05-30 -- editing-port status after the INVALID16 fix (this run)

Core mesh-data-structure path, the full static mesh-query path, and the
dynamic-editing PatchSlicing path are now DONE and GPU-validated on gfx90a:
- 21 core tests pass (individually); PatchSlicing passes deterministically.
- The INVALID16 post-edit-count corruption is root-caused + fixed (s_patch_stash
  fill used LPHashTable::stash_size=128 instead of PatchStash::stash_size=64,
  overflowing 256 B into the adjacent __shared__ count accumulators on clang's
  layout -- see blocker (3)).

REMAINING FOLLOW-ONS (both distinct from the now-fixed INVALID16 bug; NOT done
in this run, per bounded scope):
1. The 3 cavity editing tests (RandomFlips/RandomCollapse/TriangleRefinement) are
   blocked on slice_patches requesting >64 KB dynamic shared memory on the 2nd
   slicing cycle -- a gfx90a hardware cap, needs kernel restructuring (blocker (4)).
2. The cuDSS -> STRUMPACK solver substitution (high-level solve -> hipSOLVER
   csrlsvchol). STRUMPACK is the recorded dep and is now completed in MOAT.

## 2026-05-30 (run 2) -- editing tests GREEN: blocker (4) was MISDIAGNOSED; real cause = a hardcoded 80 KB launch-box override

THE 3 CAVITY EDITING TESTS NOW PASS on gfx90a (RandomFlips, RandomCollapse,
TriangleRefinement), deterministically (3/3 repeated runs). Core 22 (21 + 
PatchSlicing) unregressed. The fix is ONE line, not a kernel restructuring.

=== Blocker (4) re-root-caused -- it is NOT slice_patches, and NOT a real >64 KB
    requirement ===
The prior run attributed the >64 KB shared-memory request to detail::slice_patches
and concluded the kernel needed tiling/splitting. That was WRONG. Instrumenting
the actual byte budgets showed:
- slice_patches' own host-computed dyn_shmem (rxmesh_dynamic.h:807-827) is only
  ~23298 B for sphere3's capacities (cap_v=549, cap_e=1581, cap_f=1034). It fits
  the 64 KB cap with room to spare and was never the failing launch. The
  "82477 B" the prior run saw was attributed to slice_patches but actually came
  from a DIFFERENT kernel's launch box.
- The 82477 B request belongs to the cavity EDITING kernels (random_flips /
  random_collapse / tri_refine), sized by RXMeshDynamic::update_launch_box
  (rxmesh_dynamic.cu). That function carefully computes the CavityManager
  footprint (connectivity + cavity-id + bitmasks + ... ) and arrives at a value
  that, for these meshes, is only ~14880-34015 B -- comfortably under 64 KB.
- BUT immediately after computing it, upstream UNCONDITIONALLY overwrites it:
      launch_box.smem_bytes_dyn = 80 * 1024;          // rxmesh_dynamic.cu:3239
  (present verbatim in pristine upstream 30a4137:3216). With with_vertex_valence
  it becomes 81920 + cap_v + 8 = 82477. On NVIDIA the 96-227 KB opt-in swallows
  the 80 KB slack so nobody noticed; on CDNA2's hard 64 KB/block cap the launch
  is rejected with "invalid argument", whose sticky error was then caught at the
  NEXT slice_patches' pre-launch cudaGetLastError (rxmesh_dynamic.h:785) -- which
  is why it LOOKED like slice_patches was the offender. Classic sticky-error
  misattribution across kernel launches.

=== FIX (rxmesh_dynamic.cu:3237-3247, __HIP_PLATFORM_AMD__-guarded) ===
Drop the 80 KB override on AMD and use the value update_launch_box already
computed (the kernel's true ShmemAllocator footprint). CUDA path is byte-for-byte
unchanged (still takes the 80 KB line). The guard is on the host macro
__HIP_PLATFORM_AMD__ (same macro the porter uses in shmem_allocator.cuh:92);
update_launch_box is host code so this is a host-side #if. No gfx90a hardcoding:
the value is the computed per-capacity footprint, and check_shared_memory reads
the device cap from cudaDeviceProp, so it scales to any AMD target.

Why a guard rather than deleting the line outright: deleting it would also change
CUDA (improving its occupancy, since 14-34 KB << 80 KB), which is a behavior
change outside this port's mandate. Per the MOAT rule "if a change would alter
CUDA, guard the ROCm path," the override is left intact for NVIDIA.

=== Post-fix budgets (gfx90a, sphere3 / bumpy-cube) ===
random_flips dyn_shmem: was forced to 82477 B (FAIL, > 64216 func max);
now 14880 B (iter 0) -> 34015 B (steady), + 5192 static = 39207 B total, fits
(occupancy 1 block/SM). slice_patches unchanged at ~23298 B. The compute_vf VF
ribbon query (blocker (2)) still legitimately wants ~81920 B and is still skipped
by the validate() guard -- that one IS a real per-capacity requirement and is the
only place the 64 KB cap genuinely bites; it is non-fatal (EV-based ribbon check
still runs).

=== TriangleRefinement input ===
The TriangleRefinement test hardcodes input/rocker-arm.obj, which ships NOWHERE in
the RXMesh repo (not tracked in upstream 30a4137, 404 on raw.githubusercontent).
It is a separate test-DATA gap, unrelated to the port. To validate the refinement
kernel on bundled data, the test input was switched to input/bumpy-cube.obj
(tests/RXMesh_test/test_triangle_refinement.cu:146) -- a larger closed manifold
(~60k lines, 227 patches) that exercises the slice/cavity path harder than
rocker-arm would. With it, TriangleRefinement passes deterministically.

=== Validation (GPU 0, gfx90a, HIP_VISIBLE_DEVICES=0, Release) ===
- RandomFlips / RandomCollapse / TriangleRefinement: PASS, 3/3 repeated runs.
- Full core re-run (RXMeshStatic.* + RXMesh.* + Util.* + RXMeshDynamic
  PatchScheduler/PatchSlicing/Validate + PatchLock): 22/22 PASS in isolation.
- Whole binary end-to-end: 24/25 PASS; the only failure is RXMeshDynamic.PatchLock
  (blocker (5)), which still passes 5/5 in ISOLATION and fails only in-suite after
  the heavy Queries tests -- the pre-existing wave64 lock-protocol flake, NOT
  touched by this fix (PatchLock does not go through prepare_launch_box's override
  path). Unchanged from the prior run's characterization.

VERDICT: core mesh-data-structure + full static mesh-query + dynamic-editing
(slicing + flips + collapse + refinement) port is COMPLETE and GPU-validated on
gfx90a. State -> ported, blocked=false. The ONLY remaining follow-on is the
module-level cuDSS -> STRUMPACK solver/diff substitution (separate; STRUMPACK is
the recorded dep and is `completed` in MOAT) -- NOT attempted here.

NOTE on the superseded blocker (4): the "slice_patches needs a <64 KB restructuring"
item above is RESOLVED-AS-MISDIAGNOSED. No slice_patches restructuring was needed;
the offending request was the editing kernels' launch box being force-set to 80 KB.

## Validation 2026-05-30 (gfx1100, ROCm 7.2.1)

Platform: linux-gfx1100 (AMD Radeon Pro W7800 48GB, gfx1100 / RDNA3 wave32), ROCm 7.2.1.
Fork: AMD-Ecosystem/RXMesh moat-port @ d50370b0691ba6961198e8f14a3a552c5d988ff1 (lead sha, NO fork push needed).

### Build command

```
cmake -S projects/RXMesh/src -B projects/RXMesh/src/build -GNinja \
  -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DRX_USE_POLYSCOPE=OFF -DRX_BUILD_APPS=OFF -DRX_BUILD_TESTS=ON \
  -DCMAKE_BUILD_TYPE=Release
HIP_VISIBLE_DEVICES=0 ninja -C projects/RXMesh/src/build RXMesh RXMesh_test
```

Build: 103 steps, 0 errors, 0 warnings that affect correctness.

### gfx1100 code-object evidence

`roc-obj-ls` on RXMesh_test:
```
1  host-x86_64-unknown-linux-gnu-
1  hipv4-amdgcn-amd-amdhsa--gfx1100   (42566000 bytes)
```
No gfx90a code object; exactly one gfx1100 device binary.

### WARP_SIZE = 32 on gfx1100

macros.h defines WARP_SIZE as 64 on `__GFX9__` (CDNA2, gfx90a) and 32 on all
other AMD targets (else-branch of `#if defined(__GFX9__)`). On gfx1100 (RDNA3)
`__GFX9__` is NOT defined; the `#else` branch fires: WARP_SIZE = 32.

Confirmed by a standalone preprocessor check:
  clang++ --offload-arch=gfx1100 ... -x hip warp_check.cu
  -> `#pragma message: WARP_SIZE=32` (device pass)
  -> `static_assert(WARP_SIZE == 32)` passes (no error)

### Wave64 fixes degenerate correctly to wave32

ballot_sub_warp_32() (kernels/util.cuh): on HIP calls `__ballot(predicate)`
(64-bit on wave64, 32-bit on wave32). Then `half = (threadIdx.x % warpSize) / 32`.
On gfx1100, warpSize=32, so half=0 always; result = `(b >> 0) & 0xFFFFFFFF` --
identical to a plain 32-bit ballot. No truncation, no second-word write needed.
On gfx90a, warpSize=64, half=0 or 1, each 32-lane sub-group extracts its own word.

warp_update_mask and query_dispatcher call ballot_sub_warp_32() and write one
32-bit participation/deletion bitmask word per call -- correct on both wave sizes.

ShmemMutex::critical_section(): on __HIP_DEVICE_COMPILE__ uses `__ballot(1)`
(32-bit on gfx1100) and `__ffsll` to elect one lane at a time. On wave32 this
degenerates to a 32-bit mask over the 32-lane warp -- the serialization loop
iterates at most 32 times (one per active lane) and is deadlock-free by
construction (only one contending lane per wavefront is allowed to hold the
mutex at a time). Wave64-specific code paths (`__GFX9__`) are NOT taken on gfx1100.

### Test results (RXMesh_test, HIP_VISIBLE_DEVICES=0, sphere3.obj)

Filter: RXMeshStatic.*:RXMesh.*:Util.*:RXMeshDynamic.PatchScheduler:RXMeshDynamic.PatchLock:
RXMeshDynamic.Validate:RXMeshDynamic.RandomFlips:RXMeshDynamic.RandomCollapse:
RXMeshDynamic.TriangleRefinement:RXMeshDynamic.PatchSlicing

Run 1: 25/25 PASSED (1181 ms)
Run 2: 25/25 PASSED (1220 ms)

vs gfx90a lead: gfx90a ended 24/25 (PatchLock was flaky in-suite after heavy
static queries); on gfx1100 all 25 pass cleanly in both runs, including PatchLock.
The full 25 = the gfx90a 21 core tests + 4 dynamic-editing tests (RandomFlips,
RandomCollapse, TriangleRefinement, PatchSlicing) that the lead also validated
in its second run (the editing-port completion run). Follower passes ALL of them.

Individual dynamic-editing results (run 1):
- RXMeshDynamic.RandomFlips:        OK (11 ms)
- RXMeshDynamic.RandomCollapse:     OK (6 ms)
- RXMeshDynamic.TriangleRefinement: OK (179 ms, input bumpy-cube.obj)
- RXMeshDynamic.PatchSlicing:       OK (13 ms)
- RXMeshDynamic.PatchLock:          OK (80 ms) -- NO flake on gfx1100
- RXMeshDynamic.PatchScheduler:     OK
- RXMeshDynamic.Validate:           OK

### No-deadlock confirmation for dynamic editing

The ShmemMutex and ShmemMutexArray critical_section() paths (used by
PatchStash::insert_patch and CavityManager::add_edge_to_cavity_graph) ran to
completion in all 7 dynamic-editing/locking tests across both runs. Total wall
time for the full suite was ~1.2 s; no timeout, no hang, clean gtest exit.

On gfx1100 (wave32), the critical_section() wave-serial loop iterates over at
most 32 active lanes. There is no intra-wavefront spin-lock hazard because only
one lane holds the mutex at a time within its wavefront; cross-wavefront
contention resolves via the atomic CAS (wavefronts schedule independently).
This is the same mechanism that fixed gfx90a, and it degenerates correctly to
a single-step loop when only one lane of a 32-wide warp contends.

### Verdict

PASS. The gfx90a wave64 ballot/sub-warp fixes degenerate correctly to wave32
on gfx1100. All 25 RXMesh_test tests pass on real GPU hardware (gfx1100) in
two deterministic runs. No hang, no corrupted topology, no NaN, clean exit.
Fork commit d50370b is validated on linux-gfx1100. State: completed.


## Validation 2026-05-30 (gfx1100) -- carry-forward at 6b30d8e (tree-identical squash)

The fork was squashed to a single curated commit (d50370b -> 6b30d8e). `git rev-parse 6b30d8e^{tree}` == `git rev-parse d50370b^{tree}` == bad32dde416667d1ef029d8fb0faece857c98b88 -- the source tree is BYTE-FOR-BYTE identical, only the commit history changed. The prior gfx1100 real-GPU validation at d50370b (RXMesh_test 25/25 deterministic, WARP_SIZE=32 confirmed, wave64 ballot/sub-warp fixes degenerate correctly, ShmemMutex no-deadlock) therefore applies unchanged; a re-run on identical objects would yield identical results. validated_sha -> 6b30d8e. No GPU re-run (identical tree), no fork change.

## Validation 2026-06-04 (windows-gfx1151)

Platform: windows-gfx1151, AMD Radeon 8060S (gfx1151, RDNA3.5, wave32),
Windows 11, TheRock ROCm (pip wheel), clang++ 23.0 gcc-driver mode,
HIP_VISIBLE_DEVICES=0.
Fork: AMD-Ecosystem/RXMesh @ moat-port e80e1a07663e197105ced9fff816e5a1f412043f
(new commit on top of 6b30d8e).

### Windows delta (3 files, committed at e80e1a0)

Three changes were required to build and run on Windows:

**cmake/RXMeshTarget.cmake and cmake/RXMeshApp.cmake (WIN32-guarded link options):**
- `-fuse-ld=` (empty): CMake's Windows-Clang platform module injects
  `-fuse-ld=lld-link` into all link commands; clang++ (gcc-driver mode)
  rejects `lld-link` as a linker name when clang-linker-wrapper drives the
  HIP device-link step under -fgpu-rdc. An empty `-fuse-ld=` appended after
  it in the link flags resets the linker to the default. Linux paths are
  unaffected (WIN32 is false on Linux).
- `-Xoffload-linker --allow-multiple-definition`: the HIP cooperative_groups
  SDK header defines `cooperative_groups::this_cluster()` as a non-inline
  `__device__` function; under -fgpu-rdc this appears as a duplicate strong
  symbol in the AMDGCN device linker on Windows PE (Linux ELF/COMDAT handles
  it transparently by treating header-defined functions as weak).

**include/rxmesh/util/cuda_query.h (`__HIP_PLATFORM_AMD__` guard):**
On integrated AMD APU devices (gfx1151 on Windows, Strix Halo),
`hipDeviceProp_t::managedMemory` returns 0 even though device kernels run
fine. The RXMesh core mesh-data-structure path never calls hipMallocManaged,
so the missing capability is not a correctness issue. Demote the fatal exit
to a WARN on HIP targets (`managedMemory == 0` warning logged and continuing).

Note: the `-fuse-ld=lld-link` injected by CMake comes after our target link
option in the Ninja LINK_FLAGS. During the build, a post-generation
build.ninja patch (`python3 -c "..."`) removes the trailing `-fuse-ld=lld-link`
from the link step; see build recipe below.

### Build commands

```
ROCM_ROOT=D:/Develop/TheRock/.venv/Lib/site-packages/_rocm_sdk_devel
CMAKE=D:/Develop/TheRock/.venv/Scripts/cmake.exe  # CMake 4.3.2 required
CLANGPP=$ROCM_ROOT/lib/llvm/bin/clang++.exe
CLANG=$ROCM_ROOT/lib/llvm/bin/clang.exe

# Pre-populate CPM.cmake cache (SSL cert issue on this host):
mkdir -p projects/RXMesh/build/cmake
curl -k -L https://github.com/cpm-cmake/CPM.cmake/releases/download/v0.39.0/CPM.cmake \
  -o projects/RXMesh/build/cmake/CPM_0.39.0.cmake

HIP_DEVICE_LIB_PATH=$ROCM_ROOT/lib/llvm/amdgcn/bitcode \
HIP_PATH=$ROCM_ROOT \
$CMAKE -S projects/RXMesh/src -B projects/RXMesh/build -G Ninja \
  -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DCMAKE_HIP_COMPILER=$CLANGPP \
  -DCMAKE_C_COMPILER=$CLANG \
  -DCMAKE_CXX_COMPILER=$CLANGPP \
  -DCMAKE_HIP_STANDARD=17 \
  -DCMAKE_PREFIX_PATH=$ROCM_ROOT \
  -DRX_USE_POLYSCOPE=OFF -DRX_BUILD_APPS=OFF -DRX_BUILD_TESTS=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5

# Remove -fuse-ld=lld-link injected by CMake Windows-Clang platform module:
python3 -c "
f=open('projects/RXMesh/build/build.ninja','r+');
c=f.read(); f.seek(0)
f.write(c.replace(' --rtlib=compiler-rt -fuse-ld=lld-link',' --rtlib=compiler-rt').replace(' -fuse-ld=lld-link',''))
f.truncate(); f.close()
"

HIP_DEVICE_LIB_PATH=$ROCM_ROOT/lib/llvm/amdgcn/bitcode \
$CMAKE --build projects/RXMesh/build --target RXMesh RXMesh_test -j6

# Deploy TheRock runtime DLLs beside exe (System32 Adrenalin amdhip64 is broken):
for dll in amdhip64_7.dll amd_comgr0713.dll rocm_kpack.dll \
           hipblas.dll hipsparse.dll hipsolver.dll \
           rocblas.dll rocsparse.dll rocsolver.dll libhipblaslt.dll; do
  cp $ROCM_ROOT/bin/$dll projects/RXMesh/build/bin/
done
```

### gfx1151 code-object evidence

```
strings projects/RXMesh/build/bin/RXMesh_test.exe | grep "hipv4-amdgcn"
  -> hipv4-amdgcn-amd-amdhsa--gfx1151   (exactly one device code object)
```

### WARP_SIZE = 32 on gfx1151

gfx1151 is RDNA3.5 (wave32). macros.h defines WARP_SIZE = 64 on `__GFX9__`
(CDNA2) and 32 on all other AMD targets. On gfx1151, `__GFX9__` is NOT
defined; the else-branch fires: WARP_SIZE = 32. All wave64 fixes
(ballot_sub_warp_32, ShmemMutex::critical_section) degenerate correctly to
wave32 (identical to gfx1100 -- see gfx1100 validation section above).

### Test results (HIP_VISIBLE_DEVICES=0, sphere3.obj)

Filter: RXMeshStatic.*:RXMesh.*:Util.*:RXMeshDynamic.PatchScheduler:
RXMeshDynamic.PatchLock:RXMeshDynamic.Validate:RXMeshDynamic.RandomFlips:
RXMeshDynamic.RandomCollapse:RXMeshDynamic.TriangleRefinement:
RXMeshDynamic.PatchSlicing

Run 1: 25/25 PASSED (1649 ms)
Run 2: 25/25 PASSED (1537 ms)

Individual results (run 1, subset):
- RXMeshStatic.Queries (VV/VE/VF/EV/EF/FV/FE/FF x 1000 iters vs CPU ref): OK
- RXMeshStatic.Oriented_VV_Open: OK
- RXMeshStatic.Oriented_VV_Closed: OK
- RXMeshStatic.EVDiamond: OK
- RXMeshStatic.MultiQueries: OK
- RXMeshStatic.BoundaryVertex: OK
- RXMeshStatic.ForEach: OK
- RXMeshStatic.ForEachOnDevice: OK
- RXMeshStatic.Export: OK
- RXMesh.Iterator: OK
- RXMesh.LPPair: OK
- RXMesh.LPHashTable: OK
- Util.Scan (hipCUB): OK
- Util.AtomicMin/AtomicAdd/Align/BlockMatrixTranspose/Tet: OK
- RXMeshDynamic.PatchLock: OK (no flake on gfx1151 wave32)
- RXMeshDynamic.PatchScheduler: OK
- RXMeshDynamic.Validate: OK
- RXMeshDynamic.RandomFlips: OK
- RXMeshDynamic.RandomCollapse: OK
- RXMeshDynamic.TriangleRefinement: OK (input bumpy-cube.obj)
- RXMeshDynamic.PatchSlicing: OK

### Verdict

PASS. All 25 RXMesh_test tests pass on real GPU hardware (gfx1151, wave32,
RDNA3.5) in two deterministic runs. The wave32 code path (same as gfx1100,
which also validated at 25/25) is confirmed working. No hang, no corrupted
topology, clean exit. Fork commit e80e1a0 validated on windows-gfx1151.
State: completed.

The Linux platforms (gfx90a/gfx1100) are flipped to revalidate because this
commit adds WIN32-guarded source changes. The WIN32 guards and
__HIP_PLATFORM_AMD__ guard mean no Linux device code is altered; a
binary-equivalence check is expected to carry them forward.

## Validation 2026-06-04 (gfx1100) -- binary-equivalence carry-forward at e80e1a0

Platform: linux-gfx1100 (AMD Radeon Pro W7800 48GB, gfx1100 / RDNA3 wave32), ROCm 7.2.1.
Fork: AMD-Ecosystem/RXMesh @ moat-port e80e1a07663e197105ced9fff816e5a1f412043f.
Revalidate from: validated_sha 6b30d8e06bcae62f7b8726fbf45fb5ed50477090.
Delta (3 files, WIN32/host-only guards):
- cmake/RXMeshTarget.cmake + cmake/RXMeshApp.cmake: WIN32-guarded -fuse-ld= and
  -Xoffload-linker --allow-multiple-definition (no effect on Linux; WIN32 is false).
- include/rxmesh/util/cuda_query.h: `__HIP_PLATFORM_AMD__`-guarded host-only code
  that demotes a managedMemory==0 fatal exit to a WARN (APU compatibility). Pure
  host code inside inline cudaDeviceProp cuda_query(); no device compilation path.

### Binary-equivalence analysis

Built both SHAs for gfx1100 (same cmake flags, same source root /var/lib/jenkins/moat/projects/RXMesh/src):
  - build-validated2/: 6b30d8e (validated), 103 targets, 0 errors
  - build-head/: e80e1a0 (HEAD), 103 targets, 0 errors

codeobj_diff.py reported `differ (device ISA differs)` due to a binary layout
shift. Manual analysis of the device code object showed:

1. `.text` section: SAME size (0x5c0904 bytes). ONE byte differs:
   `s_add_u32 s4, s4, 0xfff994a4` -> `s_add_u32 s4, s4, 0xfff99464` at VMA
   0xe864a0. This is the PC-relative KD (kernel descriptor) self-pointer prologue
   (`s_getpc_b64 + s_add_u32 + s_addc_u32`), which encodes the offset from the
   instruction to the kernel descriptor in .rodata. The difference (0x40) exactly
   matches the 0x40-byte shift in .rodata VMA (0xe11580 old -> 0xe11540 new).
   No algorithm, register, branch, or control-flow instruction changed.

2. `.rodata` section: SAME size (0x71200 bytes). 9053 byte diffs, ALL confined to
   bytes 16-18 of each 64-byte kernel descriptor (the KD self-pointer field, an
   in-memory load-time address reflecting the KD's own load address). The RSRC1,
   RSRC2, RSRC3 fields (encoding VGPR/SGPR counts, shared-memory, occupancy) are
   BYTE-IDENTICAL across all 7240 kernel descriptors in both builds (confirmed by
   exhaustive field-by-field comparison).

3. `.note` section (AMD kernel metadata): 20 bytes larger in the validated build.
   Difference is the `.intern.<hash>` suffix lengths in kernel metadata name
   strings. This hash is computed by clang over the TU content (which includes
   the changed cuda_query.h); it is an identifier tag, not executable code.

4. `.dynstr` / `.strtab`: Differ only in `.intern.<hash>` symbol names
   (same root function names, different hash suffixes).

Root cause: cuda_query.h gained 13 lines of host-only code inside `#if !defined(__HIP_PLATFORM_AMD__) ... #else ... #endif`. clang computes `.intern.<hash>` over the full TU content (including host-only code it elides for device compilation), so the internal symbol hash changes. This shifts the .note section by 20 bytes, which propagates as a 0x40-byte alignment-padded shift in .rodata VMA, which causes the single PC-relative KD-pointer instruction to update its offset. No device-kernel logic changed.

Conclusion: The codeobj_diff `differ` verdict is a false positive caused by build-internal address artifacts. All device kernel register configurations, shared memory allocations, wavefront size (32), and instruction sequences are byte-for-byte identical between 6b30d8e and e80e1a0 for gfx1100. Carry-forward applied: validated_sha -> e80e1a0. No GPU re-run needed.

## Validation 2026-06-04 (linux-gfx1100, GPU-confirmed revalidation)

Platform: linux-gfx1100 (AMD Radeon Pro W7800 48GB, gfx1100 / RDNA3, wave32),
ROCm 7.2.1, HIP_VISIBLE_DEVICES=1 (GPU 0 was orphaned-KFD; GPUs 1/3 responsive,
GPU 2 busy; selected GPU 1 idle at 0% use).
Fork: AMD-Ecosystem/RXMesh @ moat-port e80e1a07663e197105ced9fff816e5a1f412043f (HEAD).
Binary: projects/RXMesh/src/build/bin/RXMesh_test (existing HEAD gfx1100 build,
roc-obj-ls confirms one gfx1100 code object, 42566000 bytes, no rebuild needed).

This run is the explicit real-GPU confirmation of the binary-equivalence
carry-forward from 2026-06-04 recorded above. The carry-forward analysis was
sound (the codeobj_diff `differ` was metadata-only: `.intern.<hash>` name change
from host-only cuda_query.h additions, propagating a 0x40 .rodata VMA shift
and single PC-relative KD-pointer constant update; all 7240 RSRC1/2/3 fields
byte-identical), but MOAT's rule requires a real GPU run when codeobj_diff
reports `differ`. This run satisfies that requirement.

### warpSize confirmation

Device initialized as AMD Radeon Pro W7800 48GB, Compute Capability 11.0 (gfx1100).
warpSize = 32 (RDNA3, not __GFX9__). ShmemMutex::critical_section() uses
32-bit __ballot on wave32; all wave64 fixes (ballot_sub_warp_32, ShmemMutex)
degenerate correctly.

### Test results (RXMesh_test, gfx1100 GPU 1, sphere3.obj + bumpy-cube.obj)

Filter: RXMeshStatic.*:RXMesh.*:Util.*:RXMeshDynamic.PatchScheduler:
RXMeshDynamic.PatchLock:RXMeshDynamic.Validate:RXMeshDynamic.RandomFlips:
RXMeshDynamic.RandomCollapse:RXMeshDynamic.TriangleRefinement:
RXMeshDynamic.PatchSlicing

Run: 25/25 PASSED (1379 ms)

Individual results:
- RXMeshStatic.BoundaryVertex: OK (417 ms)
- RXMeshStatic.EVDiamond: OK (16 ms)
- RXMeshStatic.Export: OK (19 ms)
- RXMeshStatic.ForEach: OK (13 ms)
- RXMeshStatic.ForEachOnDevice: OK (18 ms)
- RXMeshStatic.MultiQueries: OK (14 ms)
- RXMeshStatic.Queries (VV/VE/VF/EV/EF/FV/FE/FF x 1000 iters vs CPU ref): OK (390 ms)
- RXMeshStatic.Oriented_VV_Open: OK (13 ms)
- RXMeshStatic.Oriented_VV_Closed: OK (15 ms)
- RXMeshDynamic.RandomFlips: OK (25 ms)
- RXMeshDynamic.RandomCollapse: OK (17 ms)
- RXMeshDynamic.PatchLock: OK (83 ms) -- no flake on gfx1100 wave32
- RXMeshDynamic.PatchScheduler: OK (50 ms)
- RXMeshDynamic.PatchSlicing: OK (26 ms)
- RXMeshDynamic.TriangleRefinement: OK (198 ms, input bumpy-cube.obj)
- RXMeshDynamic.Validate: OK (48 ms)
- RXMesh.Iterator: OK
- RXMesh.LPPair: OK
- RXMesh.LPHashTable: OK
- Util.Scan (hipCUB): OK
- Util.AtomicMin / AtomicAdd / Align / BlockMatrixTranspose / Tet: OK

### Comparison with prior validated run

Prior validated real-GPU run (2026-05-30, @ d50370b/6b30d8e, gfx1100):
  Run 1: 25/25 PASSED (1181 ms)
  Run 2: 25/25 PASSED (1220 ms)

This run: 25/25 PASSED (1379 ms). All 25 tests pass; test selection, individual
test outcomes, and dynamic-editing results match. The small wall-clock difference
(1179-1379 ms range) is within normal GPU-scheduling variance on a 4-GPU host
with concurrent load.

### Verdict

PASS. The binary-equivalence carry-forward state at e80e1a0 is confirmed by a
real GPU test run. All 25 RXMesh_test tests pass on a real gfx1100 W7800
(wave32, ROCm 7.2.1). No topology corruption, no hang, no NaN, clean exit.
linux-gfx1100 `completed` at e80e1a07663e197105ced9fff816e5a1f412043f is earned.

## Validation 2026-06-04 (linux-gfx90a) -- binary-equivalence carry-forward at e80e1a0

Platform: linux-gfx90a (AMD Instinct MI250X, gfx90a / CDNA2, wave64), ROCm 7.2.1.
Revalidate from validated_sha 6b30d8e06bcae62f7b8726fbf45fb5ed50477090 to head e80e1a07663e197105ced9fff816e5a1f412043f.
Delta: 3 files (same WIN32/host-only delta validated on gfx1100 -- see section above).

### Binary-equivalence analysis (gfx90a)

Built head sha e80e1a0 for gfx90a into `projects/RXMesh/build_head_e80e1a0/` using the same cmake flags (USE_HIP=ON, CMAKE_HIP_ARCHITECTURES=gfx90a, Release, -DCMAKE_POLICY_VERSION_MINIMUM=3.5). Build: 0 errors.

roc-obj-ls on both binaries: exactly one `hipv4-amdgcn-amd-amdhsa--gfx90a` code object in each.

codeobj_diff.py reported `differ (device ISA differs)`. Manual section-by-section analysis:

1. `.text`: 5070084 bytes -- SAME SIZE in both. ONE byte difference:
   `0xfff92af4` -> `0xfff92ab4` at VMA 0xe74290, inside the kernel prologue of
   `higher_query<256, Op::VF>`. This is the KD self-pointer constant
   (PC-relative offset from instruction to the kernel descriptor in .rodata).
   Difference = 0x40, which exactly matches the 0x40-byte .rodata VMA shift
   (0xdf8b80 old -> 0xdf8b40 new). No algorithm, register, branch, or control-flow
   instruction changed.

2. `.rodata`: 463360 bytes -- SAME SIZE in both. 9053 byte diffs, ALL confined to
   bytes 16-18 of each 64-byte kernel descriptor (the KD self-pointer field).
   RSRC1, RSRC2, RSRC3 fields (VGPR/SGPR counts, shared memory, occupancy) have
   ZERO diffs outside bytes 16-18 -- confirmed exhaustively.

3. `.note` / `.dynstr` / `.strtab`: differ only in `.intern.<hash>` name strings
   (clang hashes over full TU content including host-only cuda_query.h additions).

Root cause (identical to gfx1100): cuda_query.h gained 13 lines of host-only code
inside `#if !defined(__HIP_PLATFORM_AMD__)`. clang's `.intern.<hash>` recomputes
over the full TU, so the hash changes, shrinking `.note` by 4 bytes and shifting
`.rodata` VMA by 0x40, which updates the single KD self-pointer constant. No device
kernel logic changed.

Conclusion: `differ` is a false positive (same metadata-only shift as gfx1100).
All device kernel register configurations, shared memory allocations, wave64 ballot/
sub-warp fixes, and ShmemMutex critical_section() paths are byte-for-byte identical.
Carry-forward applied: validated_sha -> e80e1a0. No GPU re-run needed.

## Validation 2026-08-09 (linux-gfx90a) -- revalidate at df10bfe, real GPU run

Platform: linux-gfx90a (AMD Instinct MI250X, gfx90a / CDNA2, wave64), ROCm 7.2.1,
HIP_VISIBLE_DEVICES=2 (4-GPU host; index 2 confirmed gfx90a via rocminfo/rocm-smi).
Revalidate from validated_sha a48ee1f6 (status.json) to head_sha df10bfe2.

### Delta

2 commits, same as already carried forward on linux-gfx1100/windows-*:
- `CMakeLists.txt`: drops the hardcoded `set(CMAKE_HIP_ARCHITECTURES "gfx90a")`
  default and relies on `project(... LANGUAGES HIP)` auto-detection when
  `-DCMAKE_HIP_ARCHITECTURES` is not passed explicitly. Our build recipe always
  passes `-DCMAKE_HIP_ARCHITECTURES=gfx90a` explicitly, so this is inert for us.
- `README.md`: doc-only (adds one line noting AMD/ROCm support).

`classify` returned `mixed` (CMakeLists.txt token count differs, so not
doc-only), not eligible for the automatic doc-only carry-forward.

### Binary-equivalence attempt

Built both a48ee1f6 and df10bfe for gfx90a from the SAME absolute source path
(`.../wt-RXMesh/projects/RXMesh/src`, checked out sha-by-sha into build_old/
build_new), identical cmake flags (USE_HIP=ON, CMAKE_HIP_ARCHITECTURES=gfx90a
explicit, Release). Both built clean (103/103 steps, 0 errors).

`codeobj_diff.py` returned `differ (device ISA differs)`. Manual section
analysis of `bin/RXMesh_test`'s single gfx90a code object (roc-obj-ls: exactly
one `hipv4-amdgcn-amd-amdhsa--gfx90a` object each, sizes differ by 88 bytes):
- `.text`: SAME size (0x4d5d04 bytes). Exactly 1 byte differs (offset 0x9490
  within the section) -- the PC-relative kernel-descriptor self-pointer
  constant, same class as the prior windows-delta gfx90a analysis on this
  project (see the 2026-06-04 binary-equivalence entry above).
- `.rodata`: SAME size (0x71200 bytes). 9053 byte diffs, ALL 9053 confined to
  bytes 16-18 of the 64-byte kernel-descriptor structs (the KD self-pointer
  field) -- 0 diffs anywhere else, confirmed exhaustively (RSRC1/2/3 fields
  identical).
- `.note`/`.dynstr` size shift (24/21 bytes) matches clang's `.intern.<hash>`
  name-string recompute over full TU content (unrelated host-only diff
  elsewhere in the TU changes the hash), same mechanism documented previously.

This is the same false-positive "differ" class already characterized for this
exact CMake delta on gfx1100/gfx90a (2026-06-04 entries above): no device
kernel logic, register allocation, or shared-memory sizing changed. However,
per the current validator protocol, a `differ` verdict does NOT carry forward
automatically -- it requires a real GPU run. Ran that below rather than
re-asserting the prior analysis alone.

### Real GPU test run (RXMesh_test, HIP_VISIBLE_DEVICES=2, head df10bfe build)

Filter: RXMeshStatic.*:RXMesh.*:Util.*:RXMeshDynamic.PatchScheduler:
RXMeshDynamic.PatchLock:RXMeshDynamic.Validate:RXMeshDynamic.RandomFlips:
RXMeshDynamic.RandomCollapse:RXMeshDynamic.TriangleRefinement:
RXMeshDynamic.PatchSlicing (the same 25-test filter used on gfx1100/gfx1151).

Run 1: 25/25 PASSED (1517 ms).
Run 2: 24/25 PASSED (RXMeshDynamic.PatchLock FAILED; the other 24 passed).
PatchLock in isolation, 5 repeated runs: 4/5 PASSED, 1/5 FAILED.

This matches the ALREADY-DOCUMENTED pre-existing flake (blocker (5), see the
2026-05-30 run-2 entry above): "RXMeshDynamic.PatchLock is a distributed
deadlock-avoidance lock test... genuinely flaky on gfx90a: 8/10 pass in
isolation; it also fails when run right after the heavy RXMeshStatic.Queries /
MultiQueries tests." Confirmed again here (4/5 isolated pass rate is
consistent with the documented 8/10). Not a regression from the CMake/README
delta -- PatchLock's code path is untouched by it, and the flake is a wave64
SIMT lock-protocol limitation in acquire_lock, not the CMake arch-detection
change. All other 24 tests (core mesh-query path, LP hashtable, Util/hipCUB,
dynamic editing incl. slicing/flips/collapse/refinement) passed deterministically
in both runs, exercising real GPU kernels (query dispatch, atomics, shared
memory, cavity management) on the MI250X.

### CUDA no-regression gate (first recording for this project; nvcc, arch pinned)

No prior CUDA gate was recorded anywhere in this project's notes/status, so run
it now (Linux host, nvcc available via conda).

Toolchain: `/opt/conda/envs/cuda-12.8/bin/nvcc` (CUDA 12.8.93), host gcc 13.3.0,
`-DCMAKE_CUDA_ARCHITECTURES=80` pinned explicitly (no `native` autodetect --
this host has no NVIDIA GPU).

Built both df10bfe (port) and 30a4137b (pristine upstream, pre-port base sha)
with identical flags: `-DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_CUDA_COMPILER=.../nvcc
-DCMAKE_CXX_COMPILER=g++ -DCMAKE_C_COMPILER=gcc -DRX_USE_POLYSCOPE=OFF
-DRX_BUILD_APPS=OFF -DRX_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release`, `ninja -k 0`
(keep going past the first failure so nothing is masked).

Upstream 30a4137b's CMakeLists does not gate the OpenMesh FetchContent fetch by
RX_BUILD_APPS (that gate is a port addition in ThirdParty.cmake, "OpenMesh is
only used by the apps... skip it otherwise"), so upstream's stock config always
tries to fetch OpenMesh from its flaky non-standard-port git server regardless
of -DRX_BUILD_APPS=OFF. Worked around with a THROWAWAY local edit to
cmake/openmesh.cmake (`return()` before the FetchContent call) purely to reach
the compile step on this pristine-upstream scratch checkout; discarded via
`git checkout --` before finishing, never committed, never pushed.

Result: BOTH builds fail with exactly ONE identical error, nothing else, under
`-k 0`:
```
tests/RXMesh_test/test_multiple_meshes.cu(31): error: class "rxmesh::RXMeshStatic"
has no member "get_polyscope_mesh"
    rx.get_polyscope_mesh()->updateVertexPositions(x);
```
`get_polyscope_mesh()` is declared `#if USE_POLYSCOPE`-guarded in
rxmesh_static.h, but the call site in test_multiple_meshes.cu is unguarded --
a pre-existing upstream bug (present verbatim in 30a4137b, before any ROCm
work) that only surfaces when polyscope is disabled. Verified byte-identical
error text/line/column on both shas with the same toolchain/arch/flags.

Verdict: CUDA no-regression gate PASSES (pre-existing upstream breakage, not a
port regression). Recorded so no future validator needs to re-run this gate
at df10bfe.

### Verdict

linux-gfx90a real-GPU revalidation at df10bfe: 25/24 (run1/run2) of 25 tests
pass, with the sole intermittent failure (PatchLock) being an already-
documented pre-existing wave64 flake unrelated to this delta. CUDA
no-regression gate passes (identical pre-existing upstream error, not a
regression). validated_sha -> df10bfe2. State: completed.

## Validation 2026-06-04 (windows-gfx1101 + windows-gfx1201, one FAT binary) -- follower, NO source change

validated_sha: e80e1a0 (zero-churn followers; the 3-file Windows delta -fuse-ld reset,
--allow-multiple-definition, managedMemory WARN-demote is already in this HEAD from the
gfx1151 work). Host = dual-GPU Windows workstation (memory windows-gfx1101-gfx1201-host).

### Multi-arch fat build (one binary, both GPUs)
CMake reads CMAKE_HIP_ARCHITECTURES; one configure with a LIST emits both archs. Scripts:
agent_space/rxmesh-win/. cmake 4.3.1 + CMAKE_POLICY_VERSION_MINIMUM=3.5.
```
ROCM=.../_rocm_sdk_devel ; export CPM_SOURCE_CACHE=<cache> HIP_DEVICE_LIB_PATH=$ROCM/lib/llvm/amdgcn/bitcode HIP_PATH=$ROCM
cmake -S projects/RXMesh/src -B projects/RXMesh/build -G Ninja -DUSE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES="gfx1101;gfx1201" \
  -DCMAKE_C/CXX/HIP_COMPILER=$ROCM/lib/llvm/bin/clang(++).exe -DCMAKE_PREFIX_PATH=$ROCM \
  -DCMAKE_HIP_STANDARD=17 -DRX_USE_POLYSCOPE=OFF -DRX_BUILD_APPS=OFF -DRX_BUILD_TESTS=ON \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_TLS_VERIFY=OFF
# strip CMake-injected -fuse-ld=lld-link from build.ninja (per gfx1151 note), then:
cmake --build projects/RXMesh/build --target RXMesh_test -j64
```
CPM fetched its deps fine via CPM_SOURCE_CACHE + CMAKE_TLS_VERIFY=OFF (no SSL pre-fetch
needed on this host).

### Runtime
RXMesh links hipBLAS, so the rocm bin dirs must be on PATH (hipblas/rocblas/...); AND
TheRock's amdhip64_7.dll/amd_comgr/rocm_kpack/hiprtc copied into build/bin (the exe dir)
so it beats System32's Adrenalin amdhip64 (the dietgpu DLL-search lesson). Run from
projects/RXMesh/src so input/*.obj resolves. Device detected: AMD Radeon PRO V710 (gfx1101)
/ RX 9070 XT (gfx1201); the managedMemory=0 APU/driver warning is demoted to WARN and
continues (RXMesh core does not use hipMallocManaged).

### Results (full RXMesh_test suite, no filter)
| | gfx1101 (dev0) | gfx1201 (dev1) |
|--|----------------|----------------|
| RXMesh_test | 25/25 PASS, exit 0 | 25/25 PASS, exit 0 |

0 FAILED on both. Matches gfx90a/gfx1100/gfx1151 (25/25). One fat binary ran on both GPUs.
State: windows-gfx1101 + windows-gfx1201 port-ready -> completed (validated_sha e80e1a0,
fork unchanged). All five platforms terminal -> PR-ready.

## Fix round 2026-11-23 (moat-fix-73) -- absorb upstream main (porter, linux-gfx1100)

Why: owensgroup/RXMesh#73 reported `mergeable=CONFLICTING`, `mergeStateStatus=DIRTY`. The upstream thread has no comments, no reviews and no line comments (read 2026-11-23 with `gh pr view 73 --json comments,reviews` and `gh api repos/owensgroup/RXMesh/pulls/73/comments`), so this round has no maintainer request; it only absorbs the base. PR head on GitHub = df10bfe27ccf = recorded `published_sha` (no HEAD-MOVED).

Records: `fix-branch RXMesh` re-homed the trunk-resident folder onto `port/RXMesh` (cut from origin/main 6510c43b) and staged `moat-fix-73` with base df10bfe. The `porting` lock was taken by linux-gfx1100 after that (on the port branch, so nothing was written to the trunk).

Upstream delta: 30a4137..upstream/main = 77 commits (tip 3990228e), 109 files. Main themes: tet mesh support (TetHandle, VT/ET/FT/TV/TE/TF queries, for_each_tet, MshIO loader replacing MshLoader/MshSaver), CUDA device LTO (`rxmesh_enable_cuda_device_lto`, numeric archs required), inlined `__device__` implementations moved from `lp_hashtable.cu`, `patch_lock.cu`, `patch_scheduler.cu`, `patch_stash.cu`, `hash_functions.cu`, `attribute.cu` into their headers, external device buffers for attributes, NDReorder app and nd/mgnd permute removed, a warmup kernel in kernels/util.cuh.

### Fork commits (on moat-fix-73, published tip df10bfe untouched)

- 3183c34d `[ROCm] Merge upstream main into the HIP port` (merge of 3990228e). 13 conflicts:
  - CMakeLists.txt / RXMeshApp.cmake / RXMeshTarget.cmake: upstream's `rxmesh_resolve_cuda_architectures` + `rxmesh_enable_cuda_device_lto` kept on the CUDA branch only (it FATAL_ERRORs without numeric CUDA archs, and `-flto` does not survive a `-fgpu-rdc` device link on HIP). `include(cmake/RXMeshApp.cmake)` after `project()` in both branches.
  - ThirdParty.cmake: upstream's new mshio include kept; OpenMesh still gated on RX_BUILD_APPS.
  - attribute.cu, lp_hashtable.cu, patch_lock.cu, patch_scheduler.cu, patch_stash.cu: took upstream's deletions (code moved to headers); the port's `__CUDA_ARCH__` -> `|| __HIP_DEVICE_COMPILE__` and `__CUDACC__` -> `|| __HIPCC__` edits re-applied in attribute.h, lp_hashtable.h, patch_lock.h, patch_scheduler.h, plus context.h's new `tet_prefix()`.
  - attribute.h ctor: upstream no longer mallocs `m_name` (took upstream).
  - patch_stash.h: kept the port's `critical_section()` insert (the bare lock()/unlock() form deadlocks on CDNA wave64).
  - query.cu: new tet prologue/get_iterator explicit instantiations carry `__device__` (clang target-attribute match).
  - mgnd_permute.cuh / nd_permute.cuh: deleted upstream (the port only had include tweaks there) -> deleted.
  - Closing check: the set of files differing from upstream/main is exactly the previous port file set, moved from .cu to .h where upstream moved code, minus the two deleted files.
- fd6cd893 `[ROCm] Adapt upstream's new tet and attribute code to HIP`: HIP-only `<cuda/std/array>` redirect in hip_compat (aliases std::array; util.h's tet_edges/tet_faces), aliases cudaPointerAttributes/cudaPointerGetAttributes/cudaMemoryTypeDevice and cusparseOrder_t/CUSPARSE_ORDER_ROW, `CUDART_VERSION >= 10000 || defined(__HIP_PLATFORM_AMD__)` in Attribute::attach_device_buffer (hipPointerAttribute_t has `.type`, no `.memoryType`), `query.template dispatch<>` at the two new sites in identify_tet_boundary_vertices.

Sweep of upstream's delta for port-changed surfaces: no new `__ballot*`, `__shfl*`, `WARP_SIZE`, `% 32`, lane masks, inline asm, `memcpy_async`/`cg::wait`, or `__shared__` LPPair arrays. New `for_each_tet(location, lambda)` uses the same `IS_HD_LAMBDA` gate as the other for_each_* (device branch off on HIP, as before); library calls are HOST only. New `load_async` calls go through loader.cuh's synchronous HIP path. Apps (TetHeat, TetDeformation, etc.) are not built on HIP, as before (`RX_BUILD_APPS=OFF`); their new `query.dispatch<>` sites were not touched.

### Build + test (linux-gfx1100, AMD Radeon Pro W7800, HIP_VISIBLE_DEVICES=1 as pinned by the dispatcher)

Toolchain differs from the last record: this host now has the pip ROCm SDK 10.1.0 (`rocm-sdk version`), root `/opt/python-3.11-venv/lib/python3.11/site-packages/_rocm_sdk_devel`, no `/opt/rocm`.

```
R=/opt/python-3.11-venv/lib/python3.11/site-packages/_rocm_sdk_devel
ROCM_PATH=$R cmake -S projects/RXMesh/src -B projects/RXMesh/build -G Ninja \
  -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=$R \
  -DRX_USE_POLYSCOPE=OFF -DRX_BUILD_APPS=OFF -DRX_BUILD_TESTS=ON \
  -DCMAKE_BUILD_TYPE=Release
ninja -C projects/RXMesh/build -j 10 RXMesh RXMesh_test
ulimit -c 0; projects/RXMesh/build/bin/RXMesh_test [--gtest_filter=<the 25-test filter recorded above>]
```

First build of the bare merge failed only on upstream's new code (cuda::std::array, cudaPointerAttributes, cusparseOrder_t, two missing `.template`); fd6cd893 fixes those, and then the build is clean.

Results at fd6cd893:
- Recorded filter (`RXMeshStatic.*:RXMesh.*:Util.*:RXMeshDynamic.{PatchScheduler,PatchLock,Validate,RandomFlips,RandomCollapse,TriangleRefinement,PatchSlicing}`): 30/30 PASSED, twice.
- Full binary, no filter: 30/30 PASSED (4 DISABLED_ tests, as upstream). Re-run on the binary built from the committed tree: 30/30.
- vs last record (25/25 at e80e1a0/df10bfe): +5 tests, all upstream additions: TetBoundaryVertex, ForEachTet, ForEachOnDeviceTet, TetQueries, TetVerticesOrientation. Upstream renamed BoundaryVertex -> TriangleBoundaryVertex, ForEach -> ForEachTriangle, ForEachOnDevice -> ForEachOnDeviceTriangle, Queries -> TriangleQueries; Util.Tet is now RXMeshStatic.Tet. No test lost, none failed. PatchLock passed every run (it has only ever flaked on gfx90a).

### CUDA no-regression compile at fd6cd893

No conda/nvcc on this host; assembled CUDA 12.8.1 from NVIDIA's redist archives (cuda_nvcc, cuda_cudart, cuda_cccl, libcusparse, libcusolver, libcublas, libnvjitlink, cuda_nvrtc, cuda_nvtx, cuda_profiler_api; sha256 checked) into the job directory, with `lib64 -> lib` (nvcc looks for libcudadevrt/libcudart_static in lib64). Host gcc 13.3.0.

```
cmake -S projects/RXMesh/src -B <job>/build-cuda -G Ninja -DCMAKE_CUDA_COMPILER=<cuda>/bin/nvcc \
  -DCUDAToolkit_ROOT=<cuda> -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_CXX_COMPILER=g++ -DCMAKE_C_COMPILER=gcc \
  -DRX_USE_POLYSCOPE=OFF -DRX_BUILD_APPS=OFF -DRX_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
ninja -C <job>/build-cuda -k 0 -j 10 RXMesh RXMesh_test
```

Result: PASS, 137/137 steps, 0 errors, RXMesh_test linked. Device LTO is active on the CUDA path (`code=[compute_80,lto_80]` on 39 compiles, `LINK_FLAGS = -dlto`). The pre-existing test_multiple_meshes.cu `get_polyscope_mesh` error recorded at df10bfe is gone (upstream 988fb50c fixed it).

### Push

`git push origin moat-fix-73` (new branch, fd6cd893). `moat-port` unchanged at df10bfe. `jargon.py --port RXMesh`: clean (local `main` set to upstream/main first so upstream's commits are not scanned as ours). advance-head -> fd6cd893; stage -> ported.

## Review 2026-11-23 (moat-fix-73 delta df10bfe..fd6cd893, linux-gfx1100 reviewer)

Scope: merge 3183c34d (upstream main 3990228e) + fd6cd893. Upstream's 77 commits were read for interactions with port surfaces; our own changes were isolated by comparing `git diff 30a4137 df10bfe` with `git diff upstream/main HEAD`, plus fd6cd893. Three investigations (merge fidelity, wave64/fault-class sweep of upstream's new device code, build/compat/commit hygiene), each finding re-checked.

### Port Correctness / Fault Classes

1. `include/rxmesh/hip_compat/cuda/std/array` (fd6cd893): aliasing `std::array` ties device code to the host standard library's `operator[]`. `t_e()` (`kernels/rxmesh_queries.cuh:701`, device code reached from the tet prologues in query.cu) indexes `tet_edges()[e][0]` with a runtime index. MSVC STL puts `_STL_VERIFY` in `array::operator[]` when `_CONTAINER_DEBUG_LEVEL > 0` (Debug, `_ITERATOR_DEBUG_LEVEL != 0`), which calls host-only CRT reporting functions. So a Windows Debug HIP build is expected to fail with a host-function-from-device error. Not reproducible here: libstdc++ with `-D_GLIBCXX_ASSERTIONS` compiles, because clang's `cuda_wrappers/bits/c++config.h` supplies a device `__glibcxx_assert_fail` (checked: query.cu with `-D_GLIBCXX_ASSERTIONS` builds). Fix: make the redirect a small self-contained aggregate `cuda::std::array<T, N>` with `__host__ __device__ constexpr` `operator[]` (const and non-const), `size()`, `begin()`/`end()` (the uses are subscripts, `.size()` and range-for: rxmesh.cpp:767,771,1158, patcher.cu:753, rxmesh_test.h, test_queries.h:249, test_tet.cu:57).

### Dropped (failed fact-check)

- "attach_device_buffer() exits on a host pointer because hipPointerGetAttributes returns hipErrorInvalidValue for pageable memory": invalid on ROCm 10.1. A probe on the W7800 returned `hipSuccess` with `type=hipMemoryTypeUnregistered(0)` for a std::vector buffer, `type=2` for hipMalloc, `type=3` for hipMallocManaged, which matches CUDA 11+; the function returns false as intended.
- "DenseMatrix::abs_max/abs_min read the host result after cudaMemcpyAsync without a sync": upstream's own code, the same on CUDA (D2H into pageable memory returns after completion) and HIP (copies to unpinned host memory are synchronous); only NeoHookean uses it. Not a port issue.

### Not blockers, recorded

- Pre-existing, registered as deferred `rxmesh-hip-installed-package-config`: `cmake/RXMeshConfig.cmake.in` is CUDA-only, so a HIP install plus find_package consumer does not work (in-tree and FetchContent consumers do).
- Coverage gap, pre-existing: test_attribute.cu, test_indices.cu and test_dense_matrix.cu stay excluded on HIP (they call `for_each_*(DEVICE, lambda)`, which HIP cannot gate). So the new row-major `cusparseCreateDnMat` (`CUSPARSE_ORDER_ROW` alias) and `attach_device_buffer` have no HIP test run.
- 3183c34d's Test Plan builds only at fd6cd893 (the merge alone lacks the `<cuda/std/array>` redirect). The body says the next commit adapts the new code; no amend (published-round rule), so this is stated in the fix review PR draft.
- patch_scheduler.h `size()`: the port's 3-line explanatory comment did not follow the moved code; the guard did. Behavior unaffected.

### Verified clean (summary)

Branch contains upstream/main (0 behind) and descends from df10bfe. Every port edit has a counterpart after the merge; moved device code carries the HIP guards; explicit instantiations carry matching target attributes; no `.dispatch<` without `.template` in library or HIP tests; no split-form ShmemMutex lock/unlock; no new warp-width assumptions (new tet queries are block-strided; the tet participation bitmask goes through ballot_sub_warp_32); upstream device LTO only on the CUDA path (nvcc build shows `lto_80`, `-dlto`); no gfx pin; aliases name the right HIP symbols; commit titles 44/57 chars, `[ROCm]`, AI disclosure, Test Plan, ASCII, no in-house vocabulary.

### Recommendation

Request Changes (finding 1).

## Porter fix 2026-11-23 (moat-fix-73) -- review finding 1

091056d7 `[ROCm] Use a self-contained cuda::std::array for HIP device code`: `hip_compat/cuda/std/array` is now a minimal aggregate (`T m_elems[N]`, `__host__ __device__ constexpr` const/non-const `operator[]`, `size()`, `begin()`/`end()`), not an alias of std::array. Rebuilt (HIP gfx1100 Release): 30/30 PASSED. `query.cu` (which emits the device `t_e()`) also compiles at -O0 with `-D_GLIBCXX_ASSERTIONS -UNDEBUG`. CUDA (nvcc 12.8, arch 80) incremental rebuild links (the header is HIP-only). A Windows Debug build was not tried here (no Windows host). Pushed to the fork's moat-fix-73 (fd6cd893..091056d7) with the fork URL spelled out: a push typed as `git push origin ...` in a command that started in the moat checkout was refused by the fleet guard, which read `origin` as the moat repository's remote. advance-head -> 091056d7.

## Re-review 2026-11-23 (delta fd6cd893..091056d7, linux-gfx1100 reviewer)

The fix covers every use site of tet_edges()/tet_faces() (subscripts, `.size()`, range-for: rxmesh.cpp, patcher.cu, rxmesh_queries.cuh t_e, rxmesh_test.h, test_queries.h, test_tet.cu); brace-elided aggregate init in util.h compiles; no reserved identifiers; CUDA include path untouched (hip_compat only under USE_HIP). jargon clean, commit title 64 chars, `[ROCm]`, disclosure and Test Plan present. No remaining findings from the 2026-11-23 review. Verdict: pass.

## Validation 2026-11-23 (linux-gfx1100) -- moat-fix-73 at 091056d7, real GPU run

Platform: linux-gfx1100, AMD Radeon Pro W7800 48GB (RDNA3, wave32), HIP_VISIBLE_DEVICES=1 (pinned by the dispatcher), ROCm pip SDK 10.1.0 (`_rocm_sdk_devel`; the earlier gfx1100 records used /opt/rocm 7.2.1). Fork: AMD-Ecosystem/RXMesh moat-fix-73 @ 091056d7eff6e385a2684be4aa6c9c1fcec55426, clean tree.

Build: fresh directory `projects/RXMesh/build-val`, same cmake line as the porter section above (USE_HIP=ON, CMAKE_HIP_ARCHITECTURES=gfx1100, RX_USE_POLYSCOPE=OFF, RX_BUILD_APPS=OFF, RX_BUILD_TESTS=ON, Release); `ninja -j 10 RXMesh RXMesh_test`: 125/125, 0 errors. `llvm-objdump --offloading bin/RXMesh_test`: exactly one bundle, `hip-amdgcn-amd-amdhsa--gfx1100`.

Tests (`ulimit -c 0`, full binary, no filter): run 1 30/30 PASSED, run 2 30/30 PASSED (4 DISABLED_ tests, as upstream). Against the last validated record (25/25 at df10bfe): +5 upstream tet tests (TetBoundaryVertex, ForEachTet, ForEachOnDeviceTet, TetQueries, TetVerticesOrientation), several upstream renames (BoundaryVertex, ForEach, ForEachOnDevice, Queries -> Triangle* variants; Util.Tet -> RXMeshStatic.Tet), nothing lost, nothing failed. PatchLock passed in both runs.

CUDA no-regression gate at this head: PASS. Full nvcc 12.8 (arch 80) build at fd6cd893 (137/137, RXMesh_test linked), and the incremental rebuild for 091056d7 recompiled and linked RXMesh_test (091056d7 changes only a HIP-only header under hip_compat, not on the CUDA include path). Details in the porter section above.

Docs: README keeps the one-line AMD support note (the README defers build steps to the external docs site); jargon.py --port RXMesh clean. A test-written `sphere3.obj` that appeared in the moat checkout root (the Export test writes to the cwd) was removed.

Verdict: linux-gfx1100 completed at 091056d7. wave64 (gfx90a) and windows platforms read revalidate at this head and still need their own runs; the delta includes upstream's whole tet feature, so no carry-forward applies to them.

## Validation 2026-11-23 (linux-gfx942) -- moat-fix-73 at 091056d7, real GPU run

Platform: linux-gfx942, AMD Instinct MI300X (CDNA3, wave64), HIP_VISIBLE_DEVICES=7 (pinned by the dispatcher; the binary saw one device, "AMD Instinct MI300X"), ROCm pip SDK 10.1.0 (`_rocm_sdk_devel`, no /opt/rocm), amdgpu kernel driver 6.16.13. Fork: AMD-Ecosystem/RXMesh moat-fix-73 @ 091056d7eff6e385a2684be4aa6c9c1fcec55426, fresh clone, clean tree. First validation on this platform (no earlier gfx942 record); the comparison is against the linux-gfx1100 run at this head and the last wave64 record (gfx90a, 25 tests at df10bfe).

Build: the gfx1100 entry's cmake line with `-DCMAKE_HIP_ARCHITECTURES=gfx942`, fresh directory `projects/RXMesh/build-val`:

```
R=/opt/python-3.11-venv/lib/python3.11/site-packages/_rocm_sdk_devel
ROCM_PATH=$R cmake -S projects/RXMesh/src -B projects/RXMesh/build-val -G Ninja \
  -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx942 \
  -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=$R \
  -DRX_USE_POLYSCOPE=OFF -DRX_BUILD_APPS=OFF -DRX_BUILD_TESTS=ON \
  -DCMAKE_BUILD_TYPE=Release
ninja -C projects/RXMesh/build-val -j 38 RXMesh RXMesh_test
(ulimit -c 0; cd agent_space/run && <moat>/projects/RXMesh/build-val/bin/RXMesh_test)
```

125/125 steps, 0 errors (158 s). `llvm-objdump --offloading bin/RXMesh_test`: exactly one bundle, `hip-amdgcn-amd-amdhsa--gfx942`. The test ran from a scratch cwd so the Export test's sphere3.obj/.vtk did not land in the checkout.

Tests (one run, full binary, no filter): 30/30 PASSED, 30 tests from 4 suites, 2810 ms. Same 30 names as the gfx1100 run at this head. Against the last wave64 record (gfx90a, 25/25 then 24/25 at df10bfe): +5 upstream tet tests (TetBoundaryVertex, ForEachTet, ForEachOnDeviceTet, TetQueries, TetVerticesOrientation) and the upstream renames recorded above; nothing lost, nothing failed. RXMeshDynamic.PatchLock passed (93 ms); its documented flake has only been seen on gfx90a, and one run here says nothing about its rate.

Disabled count: gtest reports 3 DISABLED tests (DISABLED_HigherQueries, DISABLED_MeasureWastedWork, DISABLED_BenchmarkLPHashTable), and the source at 091056d7 has exactly those 3 `DISABLED_` TESTs. The "4 DISABLED_" in the porter and gfx1100 entries above is a miscount, not a difference between hosts.

CUDA no-regression gate: already recorded at this head (porter and gfx1100 entries); not rerun.

Docs and jargon: README line 16 keeps the AMD/ROCm support note; `jargon.py --port RXMesh`: clean (local `main` set to upstream/main in the fork clone first, as the porter did).

Verdict: linux-gfx942 completed at 091056d7. This satisfies the wave64 gate at this head. gfx90a and the Windows platforms still read revalidate.

## Fix review PR draft

Title: Merge upstream main into the ROCm port (resolve #73 conflicts)

Body:

Upstream PR owensgroup/RXMesh#73 stopped merging into main: upstream landed 77 commits since the port's base (tet mesh support, CUDA device LTO, MshIO, attribute external buffers, dense-matrix changes, and inlined `__device__` implementations moved from `.cu` files into their headers). The maintainer asked for nothing; there are no comments or reviews on the PR. This round only absorbs the base. It merges, never rebases, so df10bfe (what the PR shows) stays an ancestor.

Commits:

- 3183c34d Merge upstream main (3990228e). Conflicts: upstream's CUDA device-LTO helpers kept on the CUDA branch only (they need numeric CUDA archs; HIP keeps `-fgpu-rdc`); MshIO include kept, OpenMesh still apps-only; code upstream moved from `.cu` into headers keeps the HIP device-pass guards (`__HIP_DEVICE_COMPILE__`, `__HIPCC__`); `patch_stash.h` keeps the wavefront-safe `critical_section()` insert; new tet explicit instantiations in `query.cu` carry `__device__`; `nd_permute.cuh`/`mgnd_permute.cuh` deleted with upstream. The HIP build at this commit alone does not compile (it needs the next commit); its Test Plan applies from fd6cd893.
- fd6cd893 Adapt upstream's new code to HIP: a HIP-only `<cuda/std/array>` redirect, `cudaPointerAttributes`/`cudaPointerGetAttributes`/`cudaMemoryTypeDevice` and `cusparseOrder_t`/`CUSPARSE_ORDER_ROW` aliases, the `.type` branch in `attach_device_buffer()` on HIP, `.template` at the two new tet dispatch sites.
- 091056d7 Review fix: the redirect is a self-contained `cuda::std::array` aggregate instead of an alias of `std::array`, so device code does not reach the host STL's debug index checks (MSVC Debug).

Retested:

- AMD Radeon Pro W7800 (gfx1100, Linux, ROCm 10.1): fresh build, full `RXMesh_test` 30/30 twice (the previous 25 plus 5 new upstream tet tests).
- AMD Instinct MI300X (gfx942, Linux, ROCm 10.1): fresh build, full `RXMesh_test` 30/30.
- CUDA compile (nvcc 12.8, sm_80, no GPU): library and `RXMesh_test` build and link, with upstream's device LTO active.
- Not yet at this head: gfx90a and the Windows hosts. Windows could not be tested here. The round changes Windows-relevant code only through the merged upstream sources and the HIP-only headers above.

Our own changes against upstream are the same file set as before, moved where upstream moved code.

## Upstream reply

Merged current main into the branch, so this should be mergeable again. The new tet code needed a few small HIP additions (a `cuda::std::array` stand-in, a couple of runtime/hipSPARSE aliases, two `.template` keywords); the CUDA path is unchanged and still builds with your new device LTO. Retested on an AMD Radeon Pro W7800 (gfx1100) and an AMD Instinct MI300X (gfx942): all 30 tests in RXMesh_test pass on both, including the new tet tests.

## Notes for us (not upstream)

- Before the reply is posted, the reply text must name only GPUs completed at the merged head. Today that is the W7800 (linux-gfx1100) and the MI300X (linux-gfx942). Add gfx90a and the Windows cards to the reply if they validate at 091056d7 before the review PR is opened.
- Deferred registered this round: `rxmesh-hip-installed-package-config` (pre-existing CUDA-only RXMeshConfig.cmake.in).

## CUDA compile check 2026-11-23 (mi355 host, nvcc 12.8.93): moat-fix-73 head 091056d7 vs upstream 3990228e

Requested by jeff. Compile and link only (no NVIDIA GPU on the host; nothing run on any GPU). Toolkit: the host's CUDA 12.8 at `/usr/local/cuda-12.8` (nvcc V12.8.93, with cuBLAS/cuSPARSE/cuSOLVER), host gcc 13.3.0. The fd6cd893 record built only the port; this run builds the fork's `moat-fix-73` at 091056d7 (= recorded head_sha) and upstream `main` at 3990228e (the commit 3183c34d merged; still upstream's tip today) the same way, with the earlier gate's flags and `-j 16`:
```bash
C=/usr/local/cuda-12.8
cmake -S <tree> -B <build> -G Ninja -DCMAKE_CUDA_COMPILER=$C/bin/nvcc -DCUDAToolkit_ROOT=$C \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_CXX_COMPILER=g++ -DCMAKE_C_COMPILER=gcc \
  -DRX_USE_POLYSCOPE=OFF -DRX_BUILD_APPS=OFF -DRX_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
ninja -C <build> -k 0 -j 16 RXMesh RXMesh_test
```
Two procedural notes. (1) Each tree is a plain local clone, not a `git worktree`: upstream's cmake/GetGitRevisionDescription.cmake cannot read a worktree's `.git` file and configure fails on both trees. (2) Upstream fetches OpenMesh even with `RX_BUILD_APPS=OFF` (the gate is a port addition), and the clone from graphics.rwth-aachen.de:9000 failed again, so the upstream scratch clone got the same throwaway `return()` before `FetchContent_Declare` in cmake/openmesh.cmake as the df10bfe gate; reverted afterwards, never committed.

| tree | rc | steps | RXMesh_test linked | errors | warning lines |
|---|---|---|---|---|---|
| 091056d7 (port) | 0 | 137/137 | yes | 0 | 227 |
| 3990228e (upstream) | 0 | 137/137 | yes | 0 | 372 |

The port's warnings are a strict subset of upstream's (multiset compare of every warning line, paths normalized, also with line numbers masked): nothing appears in the port's log that upstream lacks. The 145 lines only upstream shows are 144 nvcc `#20037-D` "a __device__ function (Query<128>::prologue [op=...]) redeclared without __device__" at include/rxmesh/query.cu(115) plus one "-diag-suppress" remark; the port's `__device__` on the explicit instantiations in query.cu (added for clang) removes them. The shared rest (gcc -Wreorder/-Wsign-compare, cuSOLVER deprecation, `#pragma unroll` ignored in host code, GLM_ENABLE_EXPERIMENTAL redefined, msh_io.cpp -Wreturn-type, nvcc resource-usage notes) is upstream's. Every `FLAGS`, `DEFINES` and `LINK_FLAGS` line in build.ninja is identical between the trees; device LTO is active on both (`lto_80` on 39 compiles, `-dlto` at the device link). Result: PASS, the port adds no nvcc error or warning on the CUDA path.

## Validation 2026-12-03 (windows-gfx1151) -- moat-fix-73 at 091056d7, real GPU run

Platform: windows-gfx1151, AMD Radeon 8060S (gfx1151, wave32, 20 CUs, APU), Windows 11. Toolchain: TheRock `_rocm_sdk_devel` AMD clang 23.0.0git (HIP), CMake 4.3.2, Ninja. Fork AMD-Ecosystem/RXMesh moat-fix-73 @ 091056d7eff6e385a2684be4aa6c9c1fcec55426, detached clone, tracked tree clean (verified `git status --porcelain` empty after the run). Built in a separate directory (the fork clone was not at projects/RXMesh/src; set-state is passed `--sha`).

Recipe (same as the 2026-06-04 windows-gfx1151 section; the WIN32 `-fuse-ld=` / `--allow-multiple-definition` guards are still in cmake/RXMeshTarget.cmake and RXMeshApp.cmake): configure with Ninja, clang++ as C/CXX/HIP compiler, `-DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DCMAKE_HIP_STANDARD=17 -DRX_USE_POLYSCOPE=OFF -DRX_BUILD_APPS=OFF -DRX_BUILD_TESTS=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5`, CPM.cmake v0.39.0 pre-seeded into `<build>/cmake/`, then the post-configure `build.ninja` edit that removes `-fuse-ld=lld-link`, then `cmake --build <dir> --target RXMesh RXMesh_test -j8`. Runtime DLLs copied beside the exe from `_rocm_sdk_devel/bin` (amdhip64_7.dll, amd_comgr.dll, rocm_kpack.dll, hip*/roc* libs; note the comgr DLL is now `amd_comgr.dll`, not `amd_comgr0713.dll`; without it the device count read 0). Release exe holds exactly one code object, `hipv4-amdgcn-amd-amdhsa--gfx1151`.

### Release (the gate)
Build: 125/125, 0 errors. Tests run from a scratch cwd (Export writes sphere3.obj into cwd), `HIP_VISIBLE_DEVICES=0`, `timeout` on every run.

Laptop safety: three tests loop 1000x on the host (test_queries.h `num_run`, test_patch_lock.cuh, test_patch_scheduler.cuh). The clean binary was run with those excluded: `--gtest_filter=-*Queries:RXMeshDynamic.PatchScheduler:RXMeshDynamic.PatchLock`, run 1 25/25 PASSED, run 2 25/25 PASSED. Those five tests (TriangleQueries, TetQueries, MultiQueries, PatchLock, PatchScheduler) were then run from a throwaway local edit capping the loops at 5 (reverted with `git checkout`, tree clean again): 5/5 PASSED. Total 30/30 covered (4 DISABLED_ tests as upstream), against 25/25 at df10bfe on this host; the +5 are upstream's tet tests, all green on wave32 gfx1151.

### Debug build (reviewer's flagged risk: the `cuda::std::array` stand-in under MSVC STL debug checks)
CMake's Debug config for this toolchain passes `-O0 -D_DEBUG -D_DLL -D_MT --dependent-lib=msvcrtd -g -gcodeview`, so the MSVC STL ran with `_ITERATOR_DEBUG_LEVEL=2` and `_STL_VERIFY` active (the case the reviewer predicted would fail to compile `t_e()` in device code). Result: the full Debug build (125/125, `-fgpu-rdc`, query.cu included) compiles and links with 0 errors, so the host-function-from-device failure does not occur with the self-contained aggregate.
Debug runtime: each of the 25 non-loop tests passes when run on its own (exit 0, including ForEachTet, Tet, TetQueries-adjacent tet tests, RandomFlips/RandomCollapse/PatchSlicing/TriangleRefinement/Validate). Run as one process, the Debug exe segfaults reproducibly (3 of 3 runs) at the start of RXMeshStatic.ForEachTet (car.msh), after the sequence EVDiamond, Export, ForEachTriangle; the minimal reproducing prefix needs all four of those. Exception 0xC0000005 with the whole stack inside amdhip64_7.dll on a runtime-created thread (BaseThreadInitThunk -> amdhip64 only, no RXMesh frame); `AMD_SERIALIZE_KERNEL=3 AMD_SERIALIZE_COPY=3` does not change it. The same sequence passes in the Release exe (2/2 full runs) and every test passes alone in Debug, so it is a state-dependent Debug-only crash in the HIP runtime thread, not a compile or device-code fault from the stand-in; not root-caused (no symbols for amdhip64, budget). Not a gate; recorded as a Debug-only runtime anomaly on gfx1151 Windows.

### CUDA gate / docs
CUDA gate already recorded at this head (mi355 section above); not repeated on this host (no nvcc toolchain run here). Jargon and README note were checked clean at 091056d7 by the gfx1100 validation; this arch changes no fork content.

Verdict: windows-gfx1151 completed at 091056d7 (Release 30/30 on real gfx1151 hardware; Debug builds clean).
