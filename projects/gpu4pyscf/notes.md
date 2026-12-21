# gpu4pyscf notes

Older rounds (2026-06-02 to 2026-11-04, the moat-port history before the 2026-11-19 rescope onto upstream's AMD port) are in `notes-archive.md`, moved verbatim on 2026-12-16.

ROCm/HIP port. Lead platform linux-gfx90a (MI250X, ROCm 7.2.1). Fork:
https://github.com/AMD-Ecosystem/gpu4pyscf , branch `moat-port`. Strategy A
(CUDA spelling kept, mapped to HIP via one compat header).

## Milestone status

**Superseded 2026-10-31**: nothing below is deferred any more. Every library, including libxc, solvent, sem and multigrid, is built for ROCm, and gradients and Hessians pass; see the "Porter 2026-10-31" sections at the end. The list below is history.

- **Milestone 1 (HF / integrals) -- DONE on gfx90a.** gint, gvhf, gvhf-rys,
  gvhf-md, cupy_helper, plus the import-/runtime-coupled gecp, gdft and pbc.
  Validated: see Test Plan in the commit. J/K matches CPU PySCF to <1e-11,
  RHF energy to <1e-11 Ha, deterministic to print precision. The gvhf-md
  wave64 J-engine fix is multi-arch (one fat binary holds gfx90a + gfx1100).
- **Deferred (not built under USE_HIP):**
  - CUTLASS grouped GEMM (cupy_helper/grouped_gemm.cu, grouped_dot.cu) ->
    reimplement as a hipBLAS per-group loop or Composable Kernel grouped GEMM.
    Gates the DFT numint path.
  - External libxc-GPU functional library (wxj6000/libxc, CUDA-only) -> a
    separate libxc-HIP port; scaffold as a sibling MOAT project gpu4pyscf
    `depends_on`. Gates all DFT functionals.
  - DFT (gdft kernels build, but the functional eval path needs libxc-HIP;
    gen_grids double3 init was fixed for HIP), analytic gradients/Hessian
    (the gvhf ejk_ip1 derivative engines), solvent, sem, multigrid, periodic
    DFT/df (pbc.scf/pbc.dft, libmgrid). The single failing scf test
    `test_jk_energy_per_atom` is the analytic gradient engine (deferred);
    `test_scf.py::test_to_cpu/test_to_gpu` fail on the DFT RKS path (deferred).

## Build recipe (gfx90a, or multi-arch)

Env (one-time): in the py_3.12 conda env, cupy_rocm_7_0 is broken by a numpy
ABI mismatch (built for numpy 2.x, env had 1.26.4). Align numpy to 2.x:
`pip install 'numpy>=2.0,<2.3'` (satisfies cupy>=2.0, scipy 1.14 <2.3, numba
<2.5, torch). pyscf 2.13 is installed (the CPU reference / validation gold).
Verify: `python -c "import cupy; cupy.linalg.eigvalsh(cupy.eye(4))"` runs on
gfx90a.

```
export HIP_VISIBLE_DEVICES=0
cmake -S gpu4pyscf/lib -B build -DUSE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES="gfx90a;gfx1100" \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DBUILD_CUTLASS=OFF -DBUILD_LIBXC=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
```

The .so are emitted into gpu4pyscf/lib (LIBRARY_OUTPUT_DIRECTORY). The build
also drops unbundled `*.so.0.hipv4-*` / `*.so.0.host-*` RDC offload objects in
that dir -- do not commit them (`.so` is gitignored; the split objects are not,
so `rm -f gpu4pyscf/lib/*.so.0.hipv4-* gpu4pyscf/lib/*.so.0.host-*` before
committing). Run from the repo root with `PYTHONPATH=$PWD`.

Followers: replace the arch list with `gfx1100` (or `gfx1151`). The wave64
J-engine fix is wave-agnostic, so a follower should validate first and only
delta-port on failure.

## Key port facts / gotchas

- gint nr_fill_ao_ints l>=4 (NROOTS 7/8) instantiates a >360 KB per-thread
  gout[] array that overflows the gfx9 scratch frame; those legacy template
  instantiations are #ifndef USE_HIP'd out (the HF path uses gvhf-rys, not this
  legacy engine). nr_fill_ao_ints also compiled at -O1 to fit the frame.
- (OBSOLETE since the 2026-10-29 upstream sync: upstream no longer indexes any pool by get_smid(), and probe_smid_range/pool_slots were removed. Kept for history.)
  get_smid: HIP `__smid()` returns a sparse (SE,CU) id that can exceed
  multiProcessorCount (gfx90a: max 125 vs mpc 104). Any pool indexed as
  `pool + get_smid()*POOL_SIZE` MUST be sized to the smid range, not mpc, or
  blocks on high-id CUs write past it (silent ~4MB OOB on the d-shell int3c2e
  path). Implemented as `__config__.pool_slots`: `probe_smid_range()` in
  gvhf-rys/mole_helper.cu launches a saturating max-occupancy kernel that
  `atomicMax`es `get_smid()`, returns max+1, then the Python rounds up to the
  next power of two (128 on gfx90a) so the slot count provably covers the full
  encodable id range. Used at the two get_smid()-indexed pools:
  df/int3c2e_bdiv.py:192 and pbc/df/ft_ao.py:377. NOT moduloed into [0,workers)
  (that would reintroduce per-CU contention). On CUDA pool_slots == mpc
  (NVIDIA smid < SM count holds). The scf/jk.py and grad/hessian dd_pool pools
  are NOT smid-indexed (blockIdx.x*QUEUE_DEPTH, launched with exactly mpc
  blocks device-side) so they stay at mpc. Proof: sentinel guard after the
  pool stays intact (0 clobbered) with 128 slots; the old mpc=104 sizing
  clobbers 6639 f64 guard entries on the same d-shell aux_e2 run.
- pbc int3c2e uses cub::BlockScan/BlockReduce; hip_compat/cub/cub.cuh aliases
  cub -> hipcub. The wave64 `__ballot` path in int3c2e_create_tasks_o1.cuh is
  NOT compiled (no .cu includes it) and is left for the periodic int3c2e
  milestone.
- -ffp-contract=on pins fp contraction so the J/K fingerprints match CPU to
  the test's 7 d.p.; -fgpu-rdc + -fvisibility=default for the cross-TU device
  globals (Rys-root / index tables); -Wno-register for the C++17 register kw.
- hipSOLVER enums differ from cuSOLVER: HIPSOLVER_EIG_TYPE_1=211,
  EIG_MODE_VECTOR=202, HIPBLAS_FILL_MODE_LOWER=122 (cuSOLVER uses 1/1/0).
  Passing the cuSOLVER values gives HIPSOLVER_STATUS_INVALID_ENUM (10). The
  CuPy `get_cusolver_handle()` is a rocSOLVER handle, NOT a hipSOLVER one, so
  eigh creates its own hipSOLVER handle and binds the current stream.

## Install as a dependency

This is a leaf application (a CuPy plugin loaded via PYTHONPATH), not a base
library other MOAT targets build against. No install-as-dependency section
needed. A future libxc-HIP project would be the dependency gpu4pyscf consumes.

## Validation 2026-06-05 (windows-gfx1101 + windows-gfx1201) -- BLOCKED

Platform: Windows 11 (gfx1101 Radeon PRO V710, gfx1201 RX 9070 XT), ROCm 7.14 TheRock nightly.
Attempted: validate-first follower at fork 8cb88067f726 (moat-port).

### Blocker: CuPy-ROCm has no Windows distribution

gpu4pyscf's Python layer is built entirely on CuPy-ROCm: all GPU arrays are
`cupy.ndarray`, BLAS/solver/sparse access goes through `cupy_backends.cuda.libs.*`,
and the DFT/HF Python driver is built around `cupyx`. The PyPI package
`cupy-rocm-7-0` (14.1.1, the version used on Linux) ships ONLY Linux
`manylinux2014_x86_64` wheels -- confirmed via PyPI JSON API and `pip index versions`.
No Windows wheels exist. There is no other distribution channel with a Windows
CuPy-ROCm build.

The TheRock PyTorch venv (the active MOAT Windows build environment) has no cupy
installed and no mechanism to acquire a Windows CuPy-ROCm wheel. Building CuPy
from source on Windows against the TheRock ROCm SDK is a multi-day effort (CuPy's
Windows build is complex and not tested against a nightly ROCm) and is outside the
scope of a one-attempt validation.

No kernel .dll build was attempted because there is no Python driver to exercise
them: even a successful compile of the 8 HIP shared libraries as Windows DLLs
would leave no way to run the HF/integral test suite (pytest + pyscf + cupy).

Resolution: windows-gfx1101 and windows-gfx1201 both blocked with reason above.
These platforms are non-viable for gpu4pyscf until a Windows CuPy-ROCm wheel is
published. The port itself (linux-gfx90a + linux-gfx1100) is complete and validated.

## Optional dependency: cupy (Windows only), ruling 2026-11-04 (jeff)
gpu4pyscf's Windows support needs CuPy-ROCm on Windows, which is being ported as MOAT project `cupy` (port on ROCm/cupy moat-port, PR to cupy/cupy). It is NOT a hard `depends_on`: the approved windows waiver stands and the Linux PR proceeds on its own. Deferral `gpu4pyscf-windows-after-cupy` tracks validating and offering Windows support once the CuPy Windows port lands.

## Lesson for cuda-to-rocm: entries stranded on this branch's copy of the skill (2026-11-19)

Promoted to cuda-to-rocm/references/faults-wavefront.md, cuda-to-rocm/references/platform-limits.md, cuda-to-rocm/references/libraries.md, cuda-to-rocm/references/diagnosis.md in bb61ae96.

Earlier gpu4pyscf rounds wrote these entries directly into the branch's copy of the skill, before port branches were limited to their own folder. The trunk has since split `fault-classes.md` into `faults-*.md` topic files and never received them, so the 2026-11-19 trunk merge took the trunk's skill files and the text is preserved here verbatim for promotion. The validation.md nvcc-wheel note is already on the trunk and is omitted.

### SKILL.md index bullets (belong in the fault-class index)

- A block collective called in a loop without a barrier races only under concurrent GPU load; the fault surfaces in a later kernel that reads unfilled `-1` indices.
- A kernel that opts in to more than 64 KB of shared memory per block (static plus dynamic) cannot launch on most AMD GPUs; move scratch to a per-block global workspace for those cases.
- rocBLAS `gemv` with more than 65535 batches (m < 2n) returns wrong entries (missing barrier in its batch loop); CuPy's `einsum` reaches it through batched dot products.
- gfx12 work-group IDs y and z are 16 bits: grid y/z above 65536 is rejected or silently wraps, and rocBLAS complex GEMM with n > 2^21 leaves columns unwritten.

### fault-classes.md entries (belong in `faults-wavefront.md`, `build-headers-macros.md`, `libraries.md` and `platform-limits.md` as fits)

The same missing barrier on a multi-wave block is timing-dependent, so it can pass every
serial run. A `BlockScan` called once per loop iteration on the same storage, with no
`__syncthreads()` between iterations, gave some threads wrong offsets only when other
processes shared the GPU (pytest-xdist workers), on wave32 gfx1100. The symptom was
`hipErrorIllegalAddress` in a LATER kernel that read the unwritten `-1` slots as indices.
Before blaming the kernel that faults, check the index arrays it was given for unfilled
entries, and run the producer under concurrent load. Fix it unconditionally: the barrier is
CUB's documented requirement on CUDA too. (gpu4pyscf: `put_pairs_on_blocks_kernel`.)

**A host-side launch heuristic keyed on the register count can break a kernel whose block
width is a compile-time constant.** A launcher that doubles the block when
`cudaFuncGetAttributes(...).numRegs <= 128` is harmless for kernels that read
`blockDim.x`, but a kernel that hard-codes `constexpr int nsq_per_block = 256` then runs
every task twice and overlaps its per-thread shared-memory slices. NVIDIA builds of those
kernels sat above 128 registers, so the mismatch was latent; on gfx90a/gfx942 one landed at
exactly `.vgpr_count: 128` and the analytic gradient came out wrong by orders of magnitude,
different on every run, while gfx1100 passed. When results are wrong and nondeterministic on
one wave size only, compare each launcher's block geometry with the constants inside the
kernel it launches; `llvm-readelf --notes` on the extracted code object gives the VGPR count.
(gpu4pyscf)

**`<complex.h>` defines the macro `I`, which rocPRIM uses as a template parameter name.** A
TU that includes `<complex.h>` before a hipCUB shim fails deep inside
`rocprim/types/tuple.hpp` with `expected ')'` and `_Complex float` conversion errors. If the
TU does not use `I`, `#undef I` in the shim before including hipCUB. (gpu4pyscf)

**CuPy-ROCm gaps a CuPy-based port meets at runtime.** `cupy.cuda.runtime.deviceSetLimit` is a
stub that always raises hipErrorUnknown (`cupy_backends/hip/cupy_hip_runtime.h`); call
`hipDeviceSetLimit` through ctypes from `libamdhip64.so.<major>`, the library CuPy already
loaded (`runtimeGetVersion() // 10000000`). RawKernel sources compile with hiprtc, which has
no `cuComplex.h` (use `hip/hip_complex.h` and alias `cuDoubleComplex`, `make_cuDoubleComplex`,
`cuCreal`, `cuCimag`) and rejects a 32-bit mask in `__shfl_down_sync`; prepend those
definitions on ROCm only, leaving the CUDA source untouched. CuPy-ROCm ships no cuTENSOR
binding (fall back to `cupy.einsum`) and CUTLASS-based extension kernels need a
replacement such as one GEMM per group. (gpu4pyscf)

**Kernels that opt in to more than 64 KB of shared memory per block.** CUDA lets a kernel
raise its dynamic shared memory with `cudaFuncSetAttribute(...MaxDynamicSharedMemorySize...)`
up to `sharedMemPerBlockOptin` (99 KB to 227 KB on recent NVIDIA GPUs). AMD gives a block 64 KB
of LDS on gfx90a, gfx942 and RDNA (gfx950 has 160 KB), and HIP counts the kernel's static
`__shared__` arrays against the same limit, so a launch whose static plus dynamic size exceeds
it fails at `hipFuncSetAttribute` with invalid argument even when the dynamic part alone fits.
Find the cases by computing the driver's size formula over the whole parameter range and
adding each kernel's `.group_segment_fixed_size` (from `llvm-readelf --notes` on the extracted
code object). CuPy-ROCm has no `sharedMemPerBlockOptin`, so a Python guard on it needs a
fallback. Fix for the over-limit cases only, chosen at run time from
`hipDeviceAttributeMaxSharedMemoryPerBlock` plus `hipFuncGetAttributes().sharedSizeBytes`:
move the largest scratch arrays that the inner loop does not read to a per-block
global-memory workspace, size the grid to the resident blocks
(`hipOccupancyMaxActiveBlocksPerMultiprocessor` times CUs) with each block looping over tasks
so the workspace does not scale with the task count, and allocate it with
`hipMallocAsync`/`hipFreeAsync` on the launch stream. Put the variant in a HIP-only file so the
CUDA translation unit stays identical. In gpu4pyscf's ECP derivative kernels the variant gave
bit-identical results and, at a few hundred tasks or more, ran in 0.6x the time of the
LDS-heavy kernel, because its smaller LDS footprint keeps more blocks resident. (gpu4pyscf)

**rocBLAS `gemv` over more than 65535 batches returns wrong entries; `cupy.einsum` reaches it.**
Root cause (https://github.com/ROCm/rocm-libraries/issues/14819): for transA=N and m < 2n,
rocBLAS selects `rocblas_gemvn_kernel<32,16>`, which loops over the batches inside the kernel
in steps of 65535 (the grid z limit) and has no `__syncthreads()` after its shared-memory
reduction, so a wave starting the next batch overwrites partial sums another wave is still
reading. Only non-final loop iterations are corrupted, so batch_count <= 65535 is always
clean, and large m is affected too (m = n = 16 fails, m = 32 with n = 64 fails under load).
`gemv_strided_batched` reaches it on gfx11xx/gfx12xx; on gfx942/gfx90a small shapes take a
different kernel and the rest fail only under heavy load. `gemm_strided_batched_ex` with
m or n = 1 reaches it where rocBLAS routes that call to gemv (gfx1100); on gfx1201 and gfx942
it goes to Tensile, which splits the batch on the host, and is clean. complex128 fails on an
idle RDNA GPU; float64 mostly needs a second process on the GPU, so test-runner parallelism
decides whether CI sees it. CuPy computes each einsum pairwise step as `(B, L, K) @ (B, K, R)`
after dropping size-1 axes, so any step with L or R = 1 is a candidate, for example
`einsum('xg,xg->g')`, and so is a structurally clean contraction whose free index has size 1
(one state, spin set or k-point). Fix in the project, not in CuPy: do not replace
`cupy.matmul` on the CuPy module (a process-global monkeypatch of a third-party library that
misses `@`; a reviewer rejected it). Add a project-local `einsum` that follows CuPy's default
pairwise order and, on ROCm, computes a matrix-vector step with more than 65535 batches as a
broadcast multiply and sum (on CUDA it is `cupy.einsum` itself). The simulation must drop
each operand's size-1 axes before it decides which labels the operands still waiting keep:
CuPy builds a step's kept labels from the squeezed subscripts, so a label of size 1 in an
earlier operand is contracted, not batched. Taking the full subscripts misses steps such as
`'da,deab,dac->'` with the first operand shaped (1, 4), a matrix-vector product over `a`, and
reroutes some steps that are not one. Test the trigger differentially: record the shapes
`cupy.matmul` receives inside `cupy.einsum` (it looks the attribute up per call) over random
patterns with size-1 broadcasting, with the batch threshold lowered so small shapes reach it,
and require the helper to reroute exactly the calls that issue a matrix-vector step.
The recorder sees the pairwise steps only when cuTENSOR is not a CuPy routine accelerator
(CUDA CI often sets `CUPY_ACCELERATORS=cub,cutensor`), so clear the list with
`cupy._core._accelerator.set_routine_accelerators([])` for the test and restore it in a
`finally`; CuPy reads it on every call.
Splitting the batch into chunks of 65535 also avoids the kernel loop, but measured on gfx1201 the multiply and sum is
4x to 250x faster than the rocBLAS call for these shapes. Bind it as the contraction wrapper's
einsum and switch the direct `cupy.einsum` sites to it; find them statically by simulating
CuPy's pairwise order from the subscripts, then judge `numpy.einsum` calls that may receive
CuPy arrays. Do not hunt for sites with an LD_PRELOAD shim on rocBLAS that takes the GIL in
every call: two W7800s wedged (first H2D copy never completes, 95% GFX activity with no
process) during such a run with 8 to 12 workers. (gpu4pyscf; reproducer, site list and
rewrite tool in its notes.)

**gfx12 work-group IDs y and z are 16 bits: grid y/z above 65536 wraps or is rejected, and rocBLAS complex GEMM with n > 2^21 leaves columns unwritten.**
On gfx12 (gfx1200/gfx1201) the compiler reads `blockIdx.y` as `ttmp7 & 0xffff` and
`blockIdx.z` as `ttmp7 >> 16`; gfx11 and gfx9 receive 32-bit IDs in SGPRs (check with
`hipcc --cuda-device-only -S` per arch). `hipGetDeviceProperties` reports
`maxGridSize = (2^31-1, 65535, 65535)`; 65536 still works. Above it the launch API decides
what happens: `hipLaunchKernel`/`hipExtLaunchKernel` return hipErrorInvalidConfiguration and
run nothing (unchecked, that is silently missing output: MIOpen's RNN bias op,
https://github.com/ROCm/rocm-libraries/issues/10551), while `hipModuleLaunchKernel` and
`hipExtModuleLaunchKernel` return success and run every work-group with the y/z index taken
modulo 65536, so work-group 65536 + i redoes work-group i and the tail is never touched.
rocBLAS (5.7.0, TheRock 10.1) has only generic `fallback` Tensile kernels for complex types on
gfx12 (`Cijk_..._ZB/CB_MT32x32x8_..._WG16_16_1_WGM8`), launched through
`hipExtModuleLaunchKernel` with the 32-column tiles of n in grid y: every zgemm/cgemm (all four
transposes) with n > 65536 * 32 = 2^21 returns columns >= 2^21 unwritten (a poisoned output
keeps its poison), independent of m and k. Real GEMMs run hipBLASLt-generated kernels with
the tiles in grid x and are clean to n = 8M; batched complex GEMM over 65536 batches is clean
(the batch is split on the host). `AMD_LOG_LEVEL=3` prints each `hipExtModuleLaunchKernel`
with its global sizes, which shows the grid. CuPy's einsum reaches it through k-point
transforms such as `einsum('Lk,pLqG->kpqG')`, where n = p*q*G is millions. In a CuPy port
fix it in the project-local einsum (above): for a complex pairwise step whose row or column
count exceeds 2^21, split the outermost free output axis of the larger side and recurse. Split
the outermost axis, not the largest: splitting the innermost axis made the strided writes into
the result cost 1.5x, the outermost-axis split costs 1.1x to 1.5x at 3.5M to 6.9M columns and
is 0.26x (faster than the unsplit call) at 26M. Gate the split on the device's
`gcnArchName` starting with `gfx12` (cached per device), so other GPUs keep the path they
validated, and force the gate in the regression tests so CI on any GPU checks the split. A kernel of your own that needs more than
65536 work-groups in y or z must fold them into x. (gpu4pyscf; reproducers in its notes.)


### validation.md entries (belong in `validation.md` / `diagnosis.md`)

That rule is for small, deterministic deviations. An error that is large (orders of
magnitude) or changes from run to run on one wave size is a defect until shown otherwise:
gpu4pyscf's analytic gradients failed only on gfx90a/gfx942 for months and turned out to be
a launch-geometry mismatch (see the register-count heuristic in the fault classes). Reduce
it to the smallest input that still fails (H2/STO-3G reached a single kernel) before
calling it numerical.

#### Seeded `cupy.random` inputs differ between CUDA and ROCm

CuPy-ROCm draws from hipRAND/rocRAND, so `cp.random.seed(n)` gives different numbers than
CUDA's cuRAND. A test that hard-codes a fingerprint of results computed from such inputs
fails on ROCm even when the computation is right. Do not count it as a GPU failure or edit
it away: rerun the same inputs through the CPU reference (or the test's own CPU cross-check
with only the fingerprint assertion disabled, in a scratch copy) and record that comparison.
`np.random`-seeded tests are unaffected. (gpu4pyscf)

- **Proving a real miscompile: catch the faulting instruction, then flip one backend pass.** An `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` is reported imprecisely. Run the process under `rocgdb -batch -ex 'set amdgpu precise-memory on' -ex run -ex 'x/12i $pc-40' -ex 'p/x $v20'` (rocgdb ships in TheRock's `bin/`) to stop on the exact instruction and read its registers per lane. In gpu4pyscf the faulting op was `global_atomic_add v1, v20, v1, s[20:21]` (the persistent-kernel `atomicAdd(head, 1)`). Its zero offset register v20 held garbage in lane 0 only, and `llvm-objdump -d` of the extracted code object showed v20 set to 0 once and then reused as the destination of a predicated `global_load_dwordx2 v[20:21]` inside the loop. Rebuilding with `-mllvm -disable-machine-licm` in `CMAKE_HIP_FLAGS` made results match the CPU reference to 1e-13. `-O1` did not help. The defect was TheRock ROCm 10.1 (AMD clang 24.0.0git) MachineLICM, and the same pattern appears in gfx90a code from that compiler, so it is a toolchain fault, not an architecture fault. It does not reproduce on every target, though: the same compiler and committed flags ran correctly on gfx1100, so before adding the flag, test whether each arch shows the fault with one d-shell run. Under `-fgpu-rdc` device codegen runs at link time, and CMake's HIP link rule reuses `CMAKE_HIP_FLAGS`, so that one setting reaches both; a copy in `CMAKE_SHARED_LINKER_FLAGS` can be silently overwritten by the project (gpu4pyscf's own `set(CMAKE_SHARED_LINKER_FLAGS ...)` did) and protects nothing, so confirm with a verbose build that every compile and link line carries the flag. Carrying a compiler workaround in the port is a person's decision; once made, put it under the HIP build only with a comment naming the compiler version and the arches affected, and the condition for removing it. (gpu4pyscf)

## Upstream sync 2026-11-19 (porter, linux-gfx942 MI300X, fork moat-port @ 5a87452, NOTHING merged) -- STOPPED: upstream merged its own AMD port; a decision for jeff

Requested by jeff: bring moat-port up to upstream master before the upstream PR is prepared. Entered `porting` (lock linux-gfx942), fast-forwarded the fork mirror, ran a trial merge, then stopped, released the lock and left `head_sha` at 5a87452. Nothing was pushed to moat-port.

### What was done
- Fork default branch `master` fast-forwarded 10dcea3 -> 4c56c9f (upstream tip, 40 commits), as a plain push of upstream's own commits.
- Trial `git merge --no-ff upstream/master` into a local throwaway copy of moat-port: **38 conflicted files**. It was aborted and deleted, so moat-port is untouched at 5a87452. Conflicted files: README.md, `__config__.py`, df/df_jk.py, df/grad/rhf.py, dft/libxc.py, dft/mcfun_gpu.py, lib/CMakeLists.txt plus 10 per-library CMakeLists (cupy_helper ecp gdft gint gvhf gvhf-md gvhf-rys pbc sem solvent), lib/cupy_helper.py, lib/cusolver.py, all four lib/hip_compat shims (cuComplex.h, cub/cub.cuh, cuda.h, cuda_runtime.h, as add/add), gdft/gen_grids.cu, gvhf-md/contract_int3c2e.cu, multigrid_v2/evaluation.cuh, pbc/int3c2e_create_tasks.cuh, pbc/x2c/sfx2c1e.py, x2c/x2c.py, and 11 test files.
- The moat-repo port branch was merged with trunk first (cf634a6c). Its stale copies of the skill files gave way to the trunk's, and the entries they carried are preserved above under "Lesson for cuda-to-rocm: entries stranded ...".

### Why it stopped: upstream now ships its own HIP port
`d9a78f71 Adding support for running PySCF on AMD GPUs (#1042)` was committed 2026-11-17 by Deniz Gunceler, co-authored by maintainer Qiming Sun. It is an independent ROCm/HIP port of the whole library, with:
- CMake `USE_HIP` and `enable_language(HIP)`, arch autodetection via rocm_agent_enumerator, and `-fgpu-rdc`; CUTLASS and the CUDA libxc default OFF on HIP ("a HIP-enabled libxc is wired up in a later phase").
- Force-included `hip_compat/gpu_runtime.h` plus a per-arch `lib/warp_size.h` (compile-time WARP_SIZE from `__gfxNNN__`, runtime host sizing via `gpu4pyscf_effective_warp_size()`).
- setup.py backend selection (`USE_HIP=1`, `GPU_TARGET` presets, package name `gpu4pyscf-rocmNx`), a README section "Building for AMD GPUs (ROCm)", and a GPU-free HIP build in their GitHub CI (`.github/workflows/hip_build.yml`).
- Python: a hipSOLVER `syevd` `eigh_std` routed through about 49 call sites, a CuPy grouped-GEMM fallback, XC on the CPU (PySCF libxc) on HIP, a multigrid `to_cpu`, an FFTDF `get_hcore` fallback on HIP (the multigrid PP hang), and an import-order guard against torch.
- Validated by its author on gfx1151 only ("Real CDNA execution is unverified (no hardware)"), with a gfx942 cross-compile.

Its `hip_compat/` directory has the same layout as ours: the same four shim file names, the same `namespace cub = hipcub` with the `#undef I` for `<complex.h>`, and the same `cuDoubleComplex` typedef. Our fork has been public since June.

Other upstream commits in the 40 that touch the port: `93a6a434` (jeff's own upstream PR #1009, the multigrid_v2 `put_pairs_on_blocks_kernel` BlockScan sync, i.e. our 51f6cf0); `ed7e4b99` (#1015, backend-independent RNG test inputs, by Abhishek Bagusetty); `e3b4900b` (#1018, CuPy streams through every kernel interface, hence `cudaMemcpyToSymbolAsync` in many drivers); `67c7a170` (`compute_capability_target`); and new GPU code in multigrid (2D slabs), pbc (gate_charge, dipole correction, PP-SOC) and k-point RPA/GW.

### What our port has that upstream's lacks (grep of upstream/master)
- GPU libxc built with its HIP backend (4a903095); upstream evaluates XC on the CPU.
- The rocBLAS batched-gemv workaround (local einsum, ROCm/rocm-libraries#14819) and the gfx12 complex-GEMM split (e1b8041, 5a87452): absent upstream, so upstream's port can return wrong einsum results on ROCm.
- The g-shell ECP derivative kernels in 64 KB LDS (c8c9acc), the `-mllvm -disable-machine-licm` workaround for the gfx942/gfx90a miscompile (28f2418), `hipDeviceSetLimit` through ctypes (c073679; upstream skips the limit on HIP), the gradient-energy kernel block size (e469394), and wave64 validation on real CDNA (gfx90a, gfx942).

What upstream's port has that ours lacks: hipSOLVER `syevd` `eigh_std`, setup.py/pip integration with arch presets, per-arch WARP_SIZE in one fat binary, and the HIP CI build.

### The question for jeff (not decided here)
A merge "keeping both sides" cannot be mechanical. Every infrastructure file holds two competing designs (`cuda_to_hip.h` vs `gpu_runtime.h` + `warp_size.h`, our CMake vs theirs, our README block vs theirs, our cusolver/libxc/grouped-GEMM handling vs theirs). Resolving them means re-cutting this port as a delta on top of upstream's AMD support. The deliverable stops being "add ROCm support" (one PR) and becomes improvements to existing upstream ROCm support (probably several smaller PRs: GPU libxc on HIP, the rocBLAS einsum workarounds, ECP LDS, the LICM workaround, CDNA fixes). The moat-porting rule for an authoritative but incomplete upstream AMD port is "validate and improve, do not re-port", and the disposition change is a person's call. Decisions needed:
1. Re-scope: rebuild moat-port as a delta on upstream master, adopting upstream's HIP infrastructure (gpu_runtime.h, warp_size.h, setup.py, its README section) and dropping ours. Or record another disposition (for example already-supported upstream, with the unique fixes offered as separate PRs).
2. Feature overlap where the designs disagree: keep our GPU libxc on HIP (upstream's README and CMake say XC runs on the CPU on ROCm, "later phase"), or offer it later as its own PR; and which grouped-GEMM fallback and which eigh path survive.
3. Attribution and coordination: upstream's hip_compat matches our public fork's layout and idioms. Whether to raise this, and whether to coordinate with the #1042 author (and Abhishek Bagusetty, who sent #1015), is jeff's call. No GitHub action was taken.

Once (1) is decided, the next porter merges `upstream/master` (4c56c9f, or the tip of the day) into moat-port as a merge commit and resolves the 38 conflicts toward the chosen design. Re-run the trial first: `git merge --no-ff --no-commit upstream/master` in a clone of moat-port.

### Owed at pull-request preparation (unchanged by this round)
- dc45713's commit body describes a rocBLAS trsm accuracy problem imprecisely. Do not rewrite the commit (validated commits are not rewritten). The pull-request text must describe the trsm workaround using the measured facts in ROCm/rocm-libraries issue 16268.

### State left
`head_sha` 5a87452 (unchanged). Lock released with `port-lock --release` (an agent stopped mid-port). The stage stays `porting`, because the transition table has no exit from it other than `ported`/`delta-ported`, and claiming either would be false. The selector may hand `porting` to the next porter host; that porter must read this section and stop until jeff rules. If jeff wants it parked meanwhile: `python3 utils/moatlib.py set-hold gpu4pyscf on --reason "<...>"`. Reviewer and validator were not run: there is no new head to review or validate.

## Ruling 2026-11-18 (jeff): rescope onto upstream's AMD port

jeffdaily ruled on 2026-11-18, answering question 1 of the "Upstream sync 2026-11-19 ... STOPPED" section: our port is rescoped onto upstream's design. We drop our HIP infrastructure (`cuda_to_hip.h`, our CMake HIP block, our README block, our hip_compat shims), adopt upstream's (`gpu_runtime.h`, `warp_size.h`, setup.py `USE_HIP`/`GPU_TARGET`, its README section), and offer what only our port has as separate small pull requests. Before any porting work, each proposed pull request must rest on a failure observed with upstream's own port on our hardware, not on an assumption. The evidence round below is that observation for gfx942. Questions 2 and 3 of that section (which designs survive where they disagree; attribution and coordination with the #1042 author) stay with jeff. Nothing was said upstream.

## Upstream-port evaluation 2026-11-19 (linux-gfx942 MI300X, upstream master 4c56c9f AS IS, no code of ours) -- evidence for the rescoped pull requests

Requested by jeff. Evidence about upstream's code, not a round of our port: no stage, lock, head or platform record was changed, nothing was pushed to the fork, and no GitHub write was made. The project stays in `porting` with its lock released. All GPU work ran under `ulimit -c 0` on the dispatcher's `HIP_VISIBLE_DEVICES=7` (idle at the start, 0.3 GB VRAM). Scratch was under the fleet job directory (`up/`), outside the MOAT checkout. Build and test commands were not wrapped in `utils/timeit.sh`, because they ran against an upstream clone that is not this project's fork. Wall times are given below instead.

### Environment
- Host: AMD Instinct MI300X HF, `gcnArchName` b'gfx942:sramecc+:xnack-', Linux 6.8.0-110-generic, amdgpu 6.16.13.
- ROCm: TheRock ROCm SDK **10.1.0**, pip-installed (`R=$(/opt/python-3.11-venv/bin/rocm-sdk path --root)`), AMD clang 24.0.0git d6f6cb69, HIP 7.16.26385, rocBLAS 5.7, hipSOLVER 1.4, rocSOLVER 0.12. There is no /opt/rocm on this host.
- Upstream: `git clone https://github.com/pyscf/gpu4pyscf.git` at **4c56c9fda07a98dea72460f1ac3b1bc614137079** (2026-11-18, includes d9a78f71 #1042 and 67c7a170).
- Job venv: numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0 (the newest cupy-rocm wheel), pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1, basis-set-exchange 0.11, MCFun 0.2.6 (the CI's pin), pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0. Upstream's `pytest.toml` (`consider_namespace_packages`) needs pytest 9; its CI image installs the newest pytest. Our earlier gfx942 runs used pytest 7.3.2.
- Upstream's own reported testing (#1042 body, read with `gh pr view`): a 55-case CPU-vs-GPU script, 55/55 pass, on a Radeon 8060S (gfx1151) with **ROCm 10.3.0a20261102 / HIP 7.18**. The pytest suite was not reported, and no CDNA run was made.

### Build: README "Building for AMD GPUs (ROCm)" as written
```
git clone https://github.com/pyscf/gpu4pyscf.git && cd gpu4pyscf
USE_HIP=1 pip install .
```
Prerequisites as the README states them: `hipconfig`/`amdclang++` on PATH (`PATH=$R/bin:$PATH`) and a ROCm build of CuPy (README links CuPy's install page; installed `cupy-rocm-7-0==14.2.0`).

Where it did not work as written, and what was needed:
1. **First attempt failed in 3 s:** `ModuleNotFoundError: No module named 'cmake'` from `venv/bin/cmake`. The repository has no pyproject.toml, so pip builds in an isolated environment. setup.py runs `cmake` from PATH without declaring it as a build requirement. In a venv where cmake was pip-installed, that `cmake` is a Python shim, and it cannot import its own module inside the isolated build. Fix: put a real cmake binary first on PATH (`PATH=/usr/bin:$R/bin:$PATH`, system cmake 3.28.3; CMakeLists needs >= 3.21). The command itself was unchanged. This is a packaging gap upstream could close by declaring cmake as a build requirement, but it only bites in environments like this one.
2. Second attempt: **exit 0 in 3 min 37 s** (setup.py hard-codes `cmake --build -j 8`), 12 libraries, package `gpu4pyscf-rocm7x 1.9.1`. Arch autodetection worked: `rocm_agent_enumerator` listed every GPU in the host, giving `HIP_ARCHITECTURES: gfx942` repeated 8 times (harmless), and 24 `--offload-arch=gfx942` lines, no other arch. `-DBUILD_LIBXC=OFF`, no `-disable-machine-licm`. The libraries are built into the source tree (gpu4pyscf/lib/*.so) and installed into the venv.
3. Runtime: `import cupy` fails with this pip-installed ROCm unless `LD_LIBRARY_PATH=$R/lib` is set. This is an environment fact (no system ROCm on this host), not upstream's. Import prints `UserWarning: GPU libXC is not available on ROCm/HIP; XC functionals are evaluated on CPU via PySCF's libXC.`
4. **The build that the README produces cannot run a d-shell Hartree-Fock on this compiler** (item 4 below): RHF water/def2-svp faults in `rys_k_kernel` and the process then hangs. Every test that builds J/K with d shells hangs, so the as-is suite cannot complete.

To run the suite at all, a second build of the same commit added only the compiler flag, through the setup.py environment hooks, with no source change:
```
USE_HIP=1 CMAKE_CONFIGURE_ARGS="-DCMAKE_HIP_FLAGS=-mllvm=-disable-machine-licm -DCMAKE_SHARED_LINKER_FLAGS=-mllvm=-disable-machine-licm" python setup.py build_py
```
(`-mllvm=` is clang's joined spelling, needed because setup.py splits `CMAKE_CONFIGURE_ARGS` on spaces. Setting `LDFLAGS`/`HIPFLAGS` instead broke CMake's C-compiler check, because gcc rejects `-mllvm`.) Exit 0 in 2 min 40 s. The flag is on 100/100 HIP compile lines and 12/12 `--hip-link` lines. This is called the **flag build** below.

### Test suite (upstream CI selection)
CI command (`.github/workflows/unittest.yml`): `pytest -n 4 --dist loadfile -m 'not slow and not benchmark and not special' -k 'not _high_cost'`, with `OMP_NUM_THREADS=2`. It was run per test directory (41 directories), with `-p no:cpp -p no:cacheprovider -q -rfEs --tb=line --timeout 1800 --junitxml`, from the source tree (`PYTHONPATH=<src>`), with `LD_LIBRARY_PATH=$R/lib`. Counts are taken from the junit files.

**As-is build (no flag):** cc/tests 0/3/0/0 (`fill_int4c2e`, cause D below), df/hessian/tests 24/0/0/0. Then df/tests reached 87% (155 passed, 44 failed, 1 error, 2 skipped) and hung, with three workers spinning at 100% CPU and 0% GPU for 12 minutes. A separate as-is run of scf/tests with `--timeout 120` returned 57 passed, 1 skipped, then all four workers hung for 11 minutes; pytest-timeout never fired, because the main thread waits in `multi_gpu.run` after the HSA queue aborts. The as-is suite was stopped there. The rest of the tree was run only on the flag build.

**Flag build, full tree: 1747 passed / 460 failed / 104 skipped / 52 errors** (wall 24 min 43 s). passed/failed/skipped/errors:

| directory | flag build |
|---|---|
| cc | 0/3/0/0 |
| df/hessian | 24/0/0/0 |
| df | 170/50/2/1 |
| dft | 133/3/9/0 |
| dispersion | 17/0/0/0 |
| fci | 5/0/0/0 |
| geomopt | 0/0/5/0 |
| grad | 107/0/0/0 |
| gto | 74/4/0/0 |
| gw | 12/0/0/0 |
| hessian | 93/0/1/0 |
| lib | 71/0/5/0 |
| mcscf | 8/0/0/0 |
| md | 46/4/0/0 |
| mp | 16/8/0/0 |
| nac | 41/0/1/0 |
| pbc/df | 25/113/6/4 |
| pbc/dft | 134/48/38/0 |
| pbc/grad | 116/78/2/0 |
| pbc/gto/pseudo | 8/0/3/0 |
| pbc/gto | 16/0/0/0 |
| pbc/gw | 0/0/0/21 |
| pbc/hessian | 0/0/6/0 |
| pbc/lib | 6/0/0/0 |
| pbc/properties/berry | 7/3/2/0 |
| pbc/scf | 74/83/2/13 |
| pbc/tools | 25/0/0/0 |
| pbc/x2c | 5/2/0/0 |
| pop | 2/0/0/0 |
| properties | 14/6/5/0 |
| qmmm/pbc | 3/0/0/0 |
| qmmm | 25/0/0/0 |
| scf | 155/44/14/13 |
| sem/dmp, sem/grad, sem/gto, sem/integral | 1/0/0/0, 3/0/0/0, 15/0/0/0, 26/0/0/0 |
| solvent | 130/0/2/0 |
| tdscf | 122/10/0/0 |
| tests | 0/0/0/0 (nothing collected) |
| x2c | 18/1/1/0 |
| **total** | **1747/460/104/52** |

`--tb=line` does not record the location of a failure in the junit file. So all 512 failed or errored tests were rerun per directory with `--tb=short` (`-n 4 --dist loadfile`) and classified from the tracebacks (6 min 55 s). 72 of them passed when rerun: these were follow-on failures in the full run (a worker whose HIP queue or rocBLAS handle was already broken by an earlier test). Root causes, with each confirmed by running a representative test on its own:

| cause | tests | evidence |
|---|---|---|
| A. `ft_ao_scheme` asserts on wave64 | 288 | `assert np.all(nsp_max > 0)`, pbc/df/ft_ao.py:746. Upstream sets `nGv_per_block = WARP_SIZE` (64 on CDNA). With `THREADS = 256` that leaves `rem_threads = 4`, and for GOUT_WIDTH 30 the (li,lj) = (3,4), (4,3), (4,4) entries have `gout_stride = 8`, so `nsp_max = 0`. The assert covers the whole table, so every periodic FT call fails on wave64, for any basis. On wave32 (gfx1151) `rem_threads = 8` and no entry is 0, which is why upstream's testing did not see it. Our port keeps `nGv_per_block = 32` on every arch. |
| B. `eigh_std` routes all HIP eigh to a 2-D float64/complex128-only `syevd` | 59 | `assert a.ndim == 2` (lib/cusolver.py:270) for batched density matrices (`df_jk.decompose_rdm1_svd`, every DF NAC/TDDFT-gradient path and FSSH), and `assert a.dtype in (float64, complex128)` (line 271) for float32 RIS Krylov (`_krylov_tools.krylov_solver`). This is in upstream's HIP Python path and does not depend on the arch. Our port has no `eigh_std`. |
| C. hipSOLVER calls on CuPy's own handle break CuPy's later solver calls | 40 | Upstream passes `device.get_cusolver_handle()` (CuPy's rocBLAS/rocSOLVER handle) to `hipsolverDnDsygvd`/`syevd`. Afterwards `cupy.linalg.solve`/`inv` (CuPy `gesv`) raise `CUSOLVERError: rocblas_status_memory_error` whenever they need more workspace than the hipSOLVER call sized. Standalone (`up/scripts/solve_after_eigh.py`): solve n=200 OK before; after a hipSOLVER eigh of n=10, solve fails for n=10, 50, 200 and 1000; after an eigh of n=300, n<=200 work and n=1000 fails. Hits DFT+U (`rkspu._make_minao_lo`), CDFT, TDDFT subspace inverse, k-point HF. Our port creates its own hipSOLVER handle (`hipsolverCreate`, lib/cusolver.py) and does not have this. Not arch-dependent. |
| D. `shm_size` on HIP leaves no room for static LDS | 13 | `Failed to set CUDA shm size 65496: invalid argument` then `RuntimeError: fill_int4c2e kernel for (pp\|ps) failed` (cc, mp2, CCSD ERIs). Upstream's `__config__` sets `shm_size = sharedMemPerBlock` (65536) on HIP. The kernel's static `__shared__` usage counts against the same 64 KB. Our port subtracts 1024 on HIP (in 45d80530). |
| E. ECP derivative kernels need more than 64 KB LDS | 4 | `cudaFuncSetAttribute ECP_ip_cart (li,lj,lc = 4,4,4): invalid argument` and `ECP_ipipv_cart (4,2,4)`; the other two fail in `block_diag` on the leftover error. These are exactly the four failures our port had before c8c9acc. Upstream's test skip `shm_size < 64*1024` does not apply on HIP (shm_size = 65536). |
| F. follow-on `hipErrorIllegalAddress` in the rerun | 9 | All df tests. Three run alone: test_df_gks test_to_cpu and test_df_tduhf_grad test_grad_tda_spinconserve_numerical fail at cause B; test_df_tdrhf_grad test_jk_energy_per_atom fails 3.17e-10 against 3e-10 (a margin, see below). |
| G. XC CPU fallback hands collinear rho to PySCF `NumInt2C` | 7 | `IndexError: index 3 is out of bounds for axis 0 with size 2` (pyscf/dft/numint2c.py:263). Upstream's `eval_xc_eff` fallback calls `ni.to_cpu().eval_xc_eff`; for a GKS numint that is `NumInt2C`, which expects 4-component rho, while the GPU `nr_uks` path passes 2-component rho. All PBC GKS/KGKS tests and GHF<->GKS conversion. Our port evaluates XC on the GPU and never takes this path. |
| H. Cholesky failure not detected on ROCm | 2 | mp test_get_j2c_decomp_linear_dependency `assert 'cd' == 'eig'`; pbc/df test_decompose_j2c_linear_dependency `assert 'CD' == 'ED'`. `cupy.linalg.cholesky(diag(4, -1e-5, 1))` on ROCm returns `diag(2, -1e-5, 1)` with no NaN, because rocSOLVER `potrf` stops at the pivot without writing NaN. The code's NaN test (cuSOLVER behaviour) therefore keeps a wrong factor. **Our port has the same NaN test** (mp/dfmp2_addons.py:408), and the tests arrived upstream later (#1015). Neither port fixes this. |
| I. d-aug-cc-pvdz basis missing | 2 | `BasisNotFoundError`: test_rhf_df_against_qchem, test_rtda_ris_diffuse. Environment; also in our reference set. |
| individual | 16 | listed below |

The 16 individual failures:
- Margins and noise floor, also seen on our port: df test_j_energy_per_atom 3.78e-12 against 1e-12 (rocBLAS trsm, our reference set); pbc/df test_ft_ao_strain_deriv 3.77e-8 against 3e-8 (our reference set); x2c test_sfx2c1e_cart 6.0e-11 against 10 places (fails on our gfx1100, passes on our gfx942); pbc/scf test_pbc_gdm_krks_uniform_grid 2.7e-9 against 1e-9 (new test); scf test_stability_rhf_unstable (passes when run alone).
- **dft test_mcol_gks_mgga is noise-floor, not a defect:** mo_energy fingerprint -28.18822722 against -28.18821530. Run alone it fails the same way, and our port passes (-28.18821547). CPU PySCF reproduces the reference exactly (-28.18821529668). Every one of the five `cupy.einsum` calls in mcfun_gpu agrees with numpy.einsum to <= 9e-16 relative in the real SCF (`up/scripts/mcol_m06l_diff.py`). Replacing them with host numpy.einsum gives -28.18821544. Adding 1e-15 relative noise to each einsum result moves the fingerprint by up to 4e-6 and the energy by 1e-7 across seeds (`mcol_m06l_noise.py`). The test's 5-place check on this case passes or fails depending on summation order.
- Upstream's own HIP design choices fail its own tests: pbc/scf test_get_rho_rhf_built and test_get_rho_krhf_built (`None is not an instance of MultiGridNumInt`: hf.py skips multigrid on HIP because of the MgO pseudopotential hang); pbc/x2c test_to_cpu (`TypeError not raised`: `to_cpu` returns a CPU numint on HIP so the XC fallback can work).
- Not isolated (new PBC code; none of these tests is in our tree except the stress test): pbc/grad test_multigrid_image_boundary_strain_deriv **0.0717 against 1e-3** (r2scan through multigrid_v2 with XC on the CPU; **passes on our port** on this GPU); pbc/dft test_multigrid_v3 test_scf_2d_against_fft 5.4e-7 against 2e-8; pbc/grad test_pbc_grad_slabdipole test_automatic_cut_and_scanner 1.36e-5 against 1e-5 and test_scf_finite_difference; test_pbc_grad_slabgate test_fractional_scf_finite_difference; pbc/scf test_pbc_scf_ghf test_gamma_scf_properties[gdf] and test_kpoint_scf_properties[gdf] (O(0.1) matrix mismatch). Whether these pass on upstream's own CUDA CI or gfx1151 was not checked.

### The five questions
**1. XC on the GPU (cost).** DF-B3LYP/def2-TZVPP, vitamin C (benchmarks/molecules/organic/020_Vitamin_C.xyz, 20 atoms, nao 484, 247808 grid points, 13 cycles), after a warm-up, `OMP_NUM_THREADS=32`, idle GPU, flag build (the as-is build cannot run a d-shell basis). Script `up/scripts/xc_time.py` wraps `NumInt.nr_rks` (density on the grid + XC + Vxc matrix) and `NumInt.eval_xc_eff` (the functional; on upstream ROCm this is PySCF libxc on the CPU including the device<->host copies), each synchronized:

| tree | SCF kernel | nr_rks | eval_xc_eff | E |
|---|---|---|---|---|
| upstream, run 1 | 2.34 s | 1.36 s (58%) | 0.31 s (13.5%) | -684.9998788268 |
| upstream, run 2 | 1.86 s | 0.86 s (46%) | 0.34 s (18.1%) | -684.9998788268 |
| our port 5a87452, run 1 | 8.74 s | 0.66 s | 0.02 s | -684.9998788269 |
| our port 5a87452, run 2 | 8.66 s | 0.52 s | 0.02 s | -684.9998788269 |

So on upstream's port the CPU XC is **0.31-0.34 s, 13-18% of this SCF**. GPU libxc does the same work in 0.02 s, which would make this SCF roughly 0.3 s (15-18%) faster. The share grows with grid size and functional cost and shrinks with more CPU threads. Correctness is not at issue for this case (both energies agree to 1e-10). Separately, the CPU fallback causes the 7 cause-G failures and is the most likely cause of the multigrid stress failure.

**Our port is 4.6x slower overall here, and the reason is eigh, not XC.** cProfile puts 6.6 s in `get_occ`, which is the host waiting for the queued generalized eigensolve: our port reaches `cupy.linalg.eigh`, which on ROCm is Jacobi `syevj`. Measured on this GPU: `cupy.linalg.eigh` 547 ms at n=484 and 5188 ms at n=1000; upstream's hipSOLVER `syevd` 11.8 ms and 23.3 ms. Upstream's `eigh_std` is a real gain to keep, after cause B and cause C are fixed.

**2. rocBLAS gemv/einsum workaround and gfx12 complex-GEMM split: no wrong result found on gfx942.** What was tried with upstream's `contract` (which on ROCm falls back to `cupy.einsum`) and with `cupy.einsum` itself, against numpy, 20 calls each, while the full test suite loaded the same GPU (`up/scripts/einsum_check.py`): the issue-14819 regime shapes 'gp,pg->p' c128 (3,347395); 'bk,bk->b' c128 k=3 B=347395 and f64 k=64 B=262144; 'bk,bkr->br' c128/f64 (200000,16,16); 'bkr,bk->br' c128 (200000,16,6) and f64 (131072,64,32); the gfx942 gemvn_kernel<32,16> shapes 'bk,bkr->br'/'bkr,bk->br' with m=1, k=64, B=262144 (c128 and f64); 'xgo,xgo->go' f64 (5,10240,160); 'xg,xgi->gi' f64 (4,409600,4); and the gfx12 shape 'Lk,pLqG->kpqG' c128 n = 3.5M > 2^21. All 26 combinations: 0/20 wrong, worst relative error 1.2e-15. The full suite shows no einsum-shaped wrong results either. This matches the earlier gfx942 root-cause work (claude-shared plan rocblas-gemv-strided-batched-small-m-gfx942.md): on gfx942 CuPy's `gemm_strided_batched_ex` with n = 1 goes to Tensile MFMA kernels that split the batch on the host, and only direct `gemv_strided_batched` under heavy multi-process contention showed the race. The gfx12 grid-y limit cannot occur on gfx942 (32-bit work-group IDs). So on gfx942 neither workaround has a failure to point to; their evidence stays on gfx1100 (gemv) and gfx1201 (complex GEMM), which this round did not run.

**3. ECP derivative kernels and the 64 KB LDS limit: they build, but 4 of 7 ECP tests fail.** gto/tests/test_ecp.py on the flag build: test_ecp_cart_ipipv, test_ecp_cart_ipvip_cart, test_ecp_sph_ipnuc, test_ecp_sph_iprinv fail (cause E); test_ecp_cart, test_ecp_sph, test_ecp_cart_ip1 pass. Upstream's README claims g-shell support and #1042's ECP integral case passed, but the g-shell derivative drivers do not fit in 64 KB on gfx942. That is the same defect c8c9acc fixes. (gfx1151's LDS limit is also 64 KB, but upstream's 55-case script ran no g-shell ECP derivative.)

**4. `-disable-machine-licm`: the fault occurs with upstream's build here.** As-is build, RHF water vs CPU PySCF (`up/scripts/rhf_water.py`): sto-3g 1.3e-12; **def2-svp: `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`, faulting kernel `rys_k_kernel`**, raised from `scf/jk.py:907 get_k`, after which the process hangs in `multi_gpu.run` (faulthandler stack after 90 s) instead of aborting; cc-pvtz the same. Flag build: def2-svp 1.7e-11, cc-pvtz 6.1e-12, which are our port's 28f2418 numbers exactly. This is the fault the notes describe (machine LICM clobbering the atomicAdd offset register in the persistent Rys J/K loop, a register-coalescer bug in the ROCm 10.1 compiler fixed in LLVM 8c6e07731faf and in ROCm 10.2). Upstream's author tested with ROCm 10.3.0a, which has the fix, so the bug could not appear there. With upstream's build on ROCm 10.1, every d-shell J/K hangs.

**5. Other failures on this GPU that upstream's own testing did not hit:** causes A (wave64 FT, 288 tests), B (eigh_std inputs, 59), C (shared solver handle, 40), D (static-LDS reserve, 13), G (XC fallback for GKS, 7), the hang itself (item 4), plus H, which neither port fixes. A is wave64-only. B, C and G are arch-independent Python bugs that upstream's script did not exercise (no batched or float32 eigh, no `cupy.linalg.solve` after an eigh, no PBC GKS). D shows on gfx942 with the CI's CCSD/MP2 tests, which upstream's script does not run.

### Against our port at 5a87452 on this GPU
Our 2026-11-04 gfx942 run of 5a87452 (pytest 7.3.2, same selection apart from `-k 'not _high_cost'`) recorded **1842/16/68/0**, the 16 reference failures only. On the directories both trees share, upstream's port fails where ours passed: cc 0/3 (ours 4/0), df 50 failed + 1 error (ours 5 failed), gto 4 failed (ours 0), mp 8 (ours 1), md 4 (ours 0), pbc/df 113 + 4 errors (ours 1), pbc/dft 48 (ours 0), pbc/grad 78 (ours 0), pbc/scf 83 + 13 errors (ours 2), scf 44 + 13 errors in the full run (ours 2; most pass when rerun), properties 6 (ours 0), tdscf 10 (ours 2). Upstream's tree also has more tests (40 commits newer). Failures in both: d-aug-cc-pvdz (environment), df test_j_energy_per_atom / test_jk_energy_per_atom margins, pbc/df test_ft_ao_strain_deriv, the Cholesky NaN test (our code has it; our tree lacks the test). What upstream's port has that measured better here: hipSOLVER syevd (46x to 220x faster than our `cupy.linalg.eigh`), which our port lacks.

### Not run
- The rest of the as-is tree after the df hang (everything was run on the flag build instead; the as-is results are cc, df/hessian, partial df, partial scf).
- gfx90a, gfx1100, gfx1201: the gemv workaround (gfx1100) and the gfx12 complex-GEMM split (gfx1201) need those hosts for their evidence.
- The CUDA build of upstream (no NVIDIA GPU here), so the "individual" PBC failures were not checked against CUDA.
- The individual PBC failures (slab dipole/gate, multigrid 2D, GHF GDF properties) were not root-caused.

### Files (fleet job directory, not durable)
`up/build1.log`, `build2.log` (README build), `build-licm.log` (flag build), `res-licm/` (full run, junit + logs), `res-licm-tb/` (`--tb=short` reruns), `res-asis/`, `res-up/`, `res-up-partial-df.log` (as-is), `xc-time.txt`, `einsum-up-underload.txt`, `rhf-water-*.txt`, scripts in `up/scripts/` (runtree.sh, rerun_fails.sh, junit_sum.py, classify.py, report.py, xc_time.py, prof_scf.py, einsum_check.py, rhf_water.py, solve_after_eigh.py, mcol_m06l*.py, mcfun_shapes.py).

### Full failure list (flag build, 512 failed or errored tests; cause from the --tb=short rerun, first error line per group unless shown)

**A wave64 ft_ao_scheme nsp_max assert** (288; first error line `AssertionError` unless shown)

- pbc.df.tests.test_pbc_aft.FactorizedExchange: test_exchange_linearity, test_occupied_density_time_reversal_disabled, test_occupied_density_time_reversal_enabled, test_transition_density_time_reversal_disabled, test_transition_density_time_reversal_enabled
- pbc.df.tests.test_pbc_aft.KnownValues: test_aft_derivative_with_kpts, test_aft_get_nuc, test_aft_get_pp, test_aft_j, test_aft_k, test_aft_k1, test_aft_k2, test_aft_k3, test_ej_ip1_gamma_point, test_ej_ip1_kpts, test_ej_strain_deriv_gamma_point, test_ej_strain_deriv_kpts, test_ek_derivatives_off_gamma, test_ek_ip1_gamma_point, test_ek_ip1_kpts, test_ek_strain_deriv_gamma_point, test_ek_strain_deriv_kpts, test_gamma_matrices_and_cpu_conversion, test_get_jk_preserves_density_shape, test_jk, test_jk_complex_dm, test_jk_off_gamma, test_vk_kpts_vs_fft
- pbc.df.tests.test_pbc_df.HcoreWithDFBackend: test_scf_hcore_df_backend
- pbc.df.tests.test_pbc_df.KnownValues: test_get_k2, test_get_k3, test_jk, test_jk1, test_jk_gamma_point, test_jk_off_gamma, test_jk_preserves_density_shape, test_range_separated_j_only_then_k
- pbc.df.tests.test_pbc_df_derivatives: test_ej_derivatives_gamma_point_with_long_range, test_ej_derivatives_gamma_point_without_long_range, test_ej_derivatives_kpts_with_long_range, test_ej_derivatives_kpts_without_long_range, test_ejk_derivatives_gamma_point_with_long_range, test_ejk_derivatives_gamma_point_without_long_range, test_ejk_derivatives_kpts_with_long_range, test_ejk_derivatives_kpts_with_long_range1, test_gamma_diffuse_only[-0.4-0], test_gamma_diffuse_only[-0.4-1], test_gamma_diffuse_only[0-0], test_gamma_diffuse_only[0-1], test_kpts_diffuse_only_coulomb[-0.4], test_kpts_diffuse_only_coulomb[0], test_mixed_dd_unrestricted_derivatives[gamma-full-range] (`failed on setup with "AssertionError"`) [error], test_mixed_dd_unrestricted_derivatives[gamma-short-range] (`failed on setup with "AssertionError"`) [error], test_mixed_dd_unrestricted_derivatives[two-kpoints-full-range] (`failed on setup with "AssertionError"`) [error], test_mixed_dd_unrestricted_derivatives[two-kpoints-short-range] (`failed on setup with "AssertionError"`) [error], test_rhf_ejk_derivatives, test_uhf_ejk_derivatives_kpts_with_long_range, test_uhf_ejk_derivatives_kpts_with_long_range1
- pbc.df.tests.test_pbc_ft_ao.KnownValues: test_contract_dm, test_fourier_cached_gamma_shape, test_fourier_gamma_and_cached_sampling, test_fourier_nonzero_single_and_batch, test_ft_ao_batch_evaluation, test_ft_aopair_gamma_point, test_ft_aopair_kpt, test_ft_aopair_kpt_no_aosym, test_ft_aopair_kpts, test_ft_aopair_kpts_nosym, test_ft_aopair_kpts_with_KPoints, test_gen_ft_kernel, test_gen_ft_kernel_off_gamma, test_j
- pbc.df.tests.test_pbc_hcore_derivatives.KnownValues: test_gdf_hcore_derivatives_krhf, test_gdf_hcore_derivatives_rhf, test_gdf_hcore_derivatives_rks, test_gdf_hcore_derivatives_uhf
- pbc.df.tests.test_pbc_int3c2e: test_int3c2e_batch_evaluation
- pbc.df.tests.test_rsdf_builder: test_build_cderi_off_gamma, test_diffuse_only, test_gamma_point, test_general_contraction[-0.4-gamma-False], test_general_contraction[-0.4-gamma-True], test_general_contraction[-0.4-j_only-False], test_general_contraction[-0.4-j_only-True], test_general_contraction[-0.4-kk-False], test_general_contraction[-0.4-kk-True], test_general_contraction[None-gamma-False], test_general_contraction[None-gamma-True], test_general_contraction[None-j_only-False], test_general_contraction[None-j_only-True], test_general_contraction[None-kk-False], test_general_contraction[None-kk-True], test_general_contraction_gdf_jk[False], test_general_contraction_gdf_jk[True], test_j_only_compressed, test_kpts, test_kpts_compressed, test_kpts_compressed1, test_kpts_compressed_general_contraction, test_kpts_compressed_linear_dep, test_kpts_compressed_off_gamma, test_kpts_j_only, test_separate_dd_for_small_overlap, test_sr_gamma_point_compressed, test_sr_j_only, test_sr_kpts, test_unpack_cderi[1-False], test_unpack_cderi[2-False], test_unpack_cderi[2-True], test_unpack_cderi[3-False], test_unpack_cderi[3-True]
- pbc.dft.tests.test_multigrid_v3.AdditionalModes: test_pp_gamma_batch_shapes, test_pp_gamma_shapes
- pbc.dft.tests.test_pbc_grids.KnownValues: test_becke_grid_atom_grid, test_becke_grid_level, test_xc_gradient_gga_with_response, test_xc_gradient_lda_with_response, test_xc_gradient_mgga_with_response
- pbc.dft.tests.test_pbc_rks.KnownValues: test_camb3lyp_rsjk, test_cambl3yp_krks_density_fit, test_cambl3yp_krks_rsjk, test_gga_gdf, test_gga_gdf1, test_hse06_krks_density_fit, test_hse06_krks_rsjk, test_hse06_rsjk, test_hse06_rsjk_density_fit, test_kpts_gga_gdf, test_lda_gdf, test_lda_krks_rsjk, test_lda_rsjk, test_pbe0_krks_density_fit, test_pbe0_krks_rsjk, test_pbe0_rsjk, test_rsh_gdf, test_rsh_gdf1, test_rsh_short_range_only, test_wb97_krks_rsjk, test_wb97_rsjk
- pbc.dft.tests.test_pbc_uks.KnownValues: test_kpts_gga_gdf, test_rsh_gdf, test_rsjk, test_rsjk_kuks
- pbc.grad.tests.test_pbc_grad_krhf.KnownValues: test_df_krhf_grad, test_df_krhf_grad_with_pseudo, test_df_rhf_grad, test_df_rhf_grad_with_pseudo, test_krhf_grad1, test_krhf_grad_with_pseudo, test_rhf_grad, test_rhf_with_pseudo_grad, test_rsjk_df_mixed_krhf_grad
- pbc.grad.tests.test_pbc_grad_krks.KnownValues: test_camb3lyp_grad, test_df_pbe0_grad, test_df_rsh_grad, test_df_sr_rsh_grad, test_df_wb97_grad, test_hybrid_grad, test_pbe0_grad, test_rsh_grad, test_sr_rsh_grad, test_wb97_grad, test_wb97_grad_without_pseudo
- pbc.grad.tests.test_pbc_grad_kuhf.KnownValues: test_df_kuhf_grad, test_df_kuhf_grad_with_pseudo, test_df_uhf_grad, test_df_uhf_grad_with_pseudo, test_kuhf_grad_with_pseudo, test_rsjk_df_mixed_kuhf_grad, test_uhf_grad, test_uhf_with_pseudo_grad
- pbc.grad.tests.test_pbc_grad_kuks.KnownValues: test_camb3lyp_grad, test_camb3lyp_grad_without_pseudo, test_df_pbe0_grad, test_df_rsh_grad, test_df_wb97_grad, test_hybrid_grad, test_pbe0_grad, test_rsh_grad, test_sr_rsh_grad, test_wb97_grad
- pbc.grad.tests.test_pbc_grad_rks.KnownValues: test_camb3lyp_grad, test_df_pbe0_grad, test_df_rsh_grad, test_df_sr_rsh_grad, test_df_wb97_grad, test_hybrid_grad, test_pbe0_grad, test_sr_rsh_grad, test_wb97_grad
- pbc.grad.tests.test_pbc_grad_uks.KnownValues: test_camb3lyp_grad, test_hybrid_grad, test_wb97_grad, test_wb97_grad_without_pseudo
- pbc.grad.tests.test_pbc_krhf_stress.KnownValues: test_gdf_krhf_vs_finite_difference, test_gdf_rhf_vs_finite_difference, test_krhf_vs_finite_difference, test_rhf_vs_finite_difference
- pbc.grad.tests.test_pbc_krks_stress.KnownValues: test_gdf_hse_vs_finite_difference, test_gdf_pbe0_vs_finite_difference, test_gdf_pbe_vs_finite_difference, test_pbe0_vs_finite_difference
- pbc.grad.tests.test_pbc_kuhf_stress.KnownValues: test_gdf_kuhf_vs_finite_difference, test_gdf_uhf_vs_finite_difference, test_kuhf_vs_finite_difference, test_uhf_vs_finite_difference
- pbc.grad.tests.test_pbc_kuks_stress.KnownValues: test_gdf_hse_vs_finite_difference, test_gdf_pbe0_vs_finite_difference, test_gdf_pbe_vs_finite_difference, test_pbe0_vs_finite_difference
- pbc.grad.tests.test_pbc_rks_stress.KnownValues: test_gdf_pbe0_vs_finite_difference, test_gdf_pbe_vs_finite_difference, test_pbe0_vs_finite_difference
- pbc.grad.tests.test_pbc_uks_stress.KnownValues: test_gdf_pbe0_vs_finite_difference, test_gdf_pbe_vs_finite_difference, test_pbe0_vs_finite_difference
- pbc.gw.tests.test_krgw_ac.KnownValues: test_krgwac (`failed on setup with "AssertionError"`) [error], test_krgwac_fc (`failed on setup with "AssertionError"`) [error], test_krgwac_fc_frozen_core (`failed on setup with "AssertionError"`) [error], test_krgwac_fc_full_rdm_gf (`failed on setup with "AssertionError"`) [error], test_krgwac_metal (`failed on setup with "AssertionError"`) [error], test_krgwac_metal_frozen_core (`failed on setup with "AssertionError"`) [error], test_krgwac_metal_full_gf (`failed on setup with "AssertionError"`) [error], test_krgwac_metal_outcore (`failed on setup with "AssertionError"`) [error], test_krgwac_outcore (`failed on setup with "AssertionError"`) [error]
- pbc.gw.tests.test_krpa.KnownValues: test_krpa (`failed on setup with "AssertionError"`) [error], test_krpa_fc (`failed on setup with "AssertionError"`) [error], test_krpa_fc_outcore (`failed on setup with "AssertionError"`) [error], test_krpa_frozen_core (`failed on setup with "AssertionError"`) [error], test_krpa_frozen_core_outcore (`failed on setup with "AssertionError"`) [error], test_krpa_metal (`failed on setup with "AssertionError"`) [error], test_krpa_metal_acfd_exx (`failed on setup with "AssertionError"`) [error], test_krpa_metal_frozen_core (`failed on setup with "AssertionError"`) [error], test_krpa_metal_frozen_core_acfd_exx (`failed on setup with "AssertionError"`) [error], test_krpa_metal_frozen_core_outcore (`failed on setup with "AssertionError"`) [error], test_krpa_metal_outcore (`failed on setup with "AssertionError"`) [error], test_krpa_outcore (`failed on setup with "AssertionError"`) [error]
- pbc.properties.berry.tests.test_wannier_polarization.KnownValues: test_atomic_limit_centers_and_total_polarization, test_gpu_mmn_matches_pyscf_ft_aopair, test_shifted_gpu_mmn_matches_cpu
- pbc.scf.tests.test_pbc_gdm.KnownValues: test_pbc_gdm_krhf_gamma, test_pbc_gdm_kuhf, test_pbc_gdm_kuks_beckegrid
- pbc.scf.tests.test_pbc_scf_diffuse_orbital.KnownValues: test_krks_aftdf
- pbc.scf.tests.test_pbc_scf_ghf: test_gamma_jk_matches[gdf], test_gamma_jk_seperate_calls[gdf], test_gamma_nonhermitian_spin_transition_density[gdf], test_kpoint_gdf_j, test_kpoint_jk_matches[gdf], test_kpoint_jk_seperate_calls[gdf], test_kpoint_nonhermitian_spin_transition_density[gdf]
- pbc.scf.tests.test_pbc_scf_hf.KnownValues: test_density_fit, test_j_engine, test_krhf_gdf_off_gamma
- pbc.scf.tests.test_pbc_scf_j_engine: test_j_engine_lr_contracted_basis, test_vj_hermi0_gamma_point_vs_fft, test_vj_hermi0_kpts_vs_fft, test_vj_hermi1_gamma_point_vs_fft, test_vj_hermi1_kpts_vs_fft
- pbc.scf.tests.test_pbc_scf_jk: test_ejk_ip1_per_atom_gamma_point, test_ejk_sr_derivatives_gamma_point, test_ejk_strain_deriv_gamma_point, test_ejk_strain_deriv_kpts, test_get_ejk_lr_derivatives_off_gamma, test_get_ek_lr_off_gamma, test_j_sr_kpts_single_and_batch, test_k_sr_kpts_single_and_batch, test_lr_jk_contracted_basis, test_q_cond, test_rsh_exxdiv, test_sr_vk_hermi0_kpts_vs_fft, test_sr_vk_hermi1_gamma_point_vs_fft, test_supmol_double_lattice_sum_kpts, test_vj_hermi1_gamma_point_vs_fft, test_vj_hermi1_kpts_vs_fft, test_vk_hermi0_gamma_point_vs_fft, test_vk_hermi0_kpts_vs_fft, test_vk_hermi1_gamma_point_vs_fft, test_vk_hermi1_kpts_vs_aft, test_vk_hermi1_kpts_vs_fft
- pbc.scf.tests.test_pbc_scf_uhf.KnownValues: test_density_fit, test_rsjk, test_rsjk_with_df
- pbc.scf.tests.test_pbc_soscf.KnowValues: test_complex_hessian_reconstruction, test_nr_kuhf, test_nr_kuks_hybrid, test_nr_uhf, test_nr_uks_rsh

**B eigh_std->syevd rejects batched/float32 input** (59; first error line `AssertionError` unless shown)

- df.tests.test_df_ghf.KnownValues: test_ghf, test_to_cpu
- df.tests.test_df_ghf.SmallBatchedSpinDensity: test_df_jk_batch
- df.tests.test_df_jk.KnownValues: test_ghf_get_jk_real
- df.tests.test_df_rhf_grad.KnownValues: test_quasi_lindep_auxbasis, test_uhf_jk_energy_per_atom
- df.tests.test_df_tdrhf_nac_batch.KnownValues: test_df_nac_grad_tda_singlet, test_df_nac_grad_tda_target_state_singlet, test_df_nac_grad_tdhf_singlet, test_df_nac_tda_singlet, test_df_nac_tdhf_singlet
- df.tests.test_df_tdrks_nac_batch.KnownValues: test_df_nac_grad_tda_singlet_b3lyp, test_df_nac_grad_tda_singlet_b3lyp_target_state, test_df_nac_grad_tda_singlet_b3lyp_target_state_ris_zvector_solver, test_df_nac_grad_tda_singlet_camb3lyp, test_df_nac_grad_tda_singlet_svwn, test_df_nac_grad_tda_singlet_tpss, test_df_nac_grad_tddft_singlet_b3lyp, test_df_nac_tda_singlet_b3lyp, test_df_nac_tda_singlet_camb3lyp, test_df_nac_tda_singlet_svwn, test_df_nac_tda_singlet_tpss, test_df_nac_tddft_singlet_b3lyp
- df.tests.test_df_tdrks_ris_nac_batch.KnownValues: test_df_nac_grad_tda_singlet_b3lyp, test_df_nac_grad_tda_singlet_b3lyp_rissolver, test_df_nac_grad_tda_singlet_camb3lyp, test_df_nac_grad_tda_singlet_svwn, test_df_nac_grad_tda_singlet_tpss, test_df_nac_grad_tddft_singlet_b3lyp, test_df_nac_grad_tddft_singlet_b3lyp_target_state, test_df_nac_tda_singlet_b3lyp, test_df_nac_tda_singlet_b3lyp_rissolver, test_df_nac_tda_singlet_camb3lyp, test_df_nac_tda_singlet_svwn, test_df_nac_tda_singlet_tpss, test_df_nac_tddft_singlet_b3lyp
- md.tests.test_fssh.KnownValues: test_fssh_kTDC, test_fssh_restart, test_fssh_td_ris, test_fssh_tdrhf
- pbc.df.tests.test_pbc_df_derivatives: test_ejk_derivatives_kpts_without_long_range, test_uhf_ejk_derivatives_gamma_point_with_long_range, test_uhf_ejk_derivatives_gamma_point_without_long_range, test_uhf_ejk_derivatives_kpts_without_long_range
- properties.tests.test_eda.KnownValues: test_almo_eda_2_hf_svp_df
- properties.tests.test_polarizability.KnownValues: test_rks_wb97xv_df_response_without_nlc
- scf.tests.test_gdm.KnownValues: test_gdm_uks_spin_neq_0
- scf.tests.test_init_guess.KnownValues: test_sad_guess_uhf, test_sad_guess_uks, test_sad_hf_guess_uks
- tdscf.tests.test_diffuse_orbital_tdscf.KnownValues: test_rtddft_ris_diffuse
- tdscf.tests.test_krylov.KnownValues: test_krylov_eigenvalue, test_krylov_shifted_linear
- tdscf.tests.test_ris.KnownValues: test_tda_pbe, test_tda_pbe0, test_tda_wb97x, test_tddft_pbe, test_tddft_pbe0, test_tddft_wb97x

**C hipSOLVER call on CuPy handle -> rocblas_status_memory_error** (40; first error line `cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error` unless shown)

- df.tests.test_df_jk.KnownValues: test_jk_hermi0
- dft.tests.test_dftu.KnownValues: test_RKSpU_linear_response, test_UKSpU_linear_response
- pbc.dft.tests.test_pbc_krkspu.KnownValues: test_KRKSpU_linear_response, test_get_veff
- pbc.dft.tests.test_pbc_kucdft.KnownValues: test_atom_cons
- pbc.dft.tests.test_pbc_kukspu.KnownValues: test_get_veff
- pbc.grad.tests.test_pbc_grad_kucdft.KnownValues: test_ref_cdft_grad
- pbc.scf.tests.test_pbc_scf_ghf: test_kpoint_scf_properties[fft]
- pbc.scf.tests.test_pbc_scf_smearing.KSCFSmearing: test_kuhf_smearing_energy_and_gradient
- pbc.scf.tests.test_pbc_scf_smearing.KnownValues: test_krhf_fermi_and_occupations, test_krhf_smearing, test_kuhf_fermi_and_occupations
- pbc.scf.tests.test_pbc_scf_uhf.KnownValues: test_kuhf_bands, test_uhf_bands
- pbc.scf.tests.test_pbc_scf_uhf.UnrestrictedSCFProperties: test_get_rho_kuhf_built (`failed on setup with "cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error"`) [error], test_get_rho_uhf_built (`failed on setup with "cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error"`) [error], test_kpts_without_gamma (`failed on setup with "cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error"`) [error], test_kuhf_default_fock (`failed on setup with "cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error"`) [error], test_single_band_shape_and_normalization (`failed on setup with "cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error"`) [error]
- pbc.scf.tests.test_pbc_soscf.KnowValues: test_exxdiv_treatment_newton, test_nr_krhf, test_nr_krks_gga, test_nr_krks_lda, test_nr_krks_rsh, test_nr_kuks_gga, test_nr_kuks_lda, test_nr_rhf, test_nr_rks_gga, test_nr_rks_lda, test_nr_uks_gga, test_nr_uks_lda, test_rks_gen_g_hop, test_uks_gen_g_hop
- pbc.x2c.tests.test_pbc_x2c.SmallScalarX2C: test_xmat_decoupling_and_hcore_reconstruction
- properties.tests.test_eda.KnownValues: test_almo_eda_2_hf_svp, test_almo_eda_2_three_Li_edgecase, test_almo_eda_2_two_Li_edgecase
- scf.tests.test_diffuse_orbital.KnownValues: test_uhf_solvent
- scf.tests.test_init_guess.KnownValues: test_sad_guess_rhf_pcm

**D shm_size: no static-LDS reserve (int4c2e)** (13; first error line `RuntimeError: fill_int4c2e kernel for (pp|ps) failed` unless shown)

- cc.tests.test_ccsd.KnownValues: test_ccsd_incore_kernel, test_ccsd_incore_update_amps, test_eris
- mp.tests.test_mp2.KnownValues: test_mp2, test_mp2_frozen, test_to_cpu, test_to_gpu
- mp.tests.test_mp2.MP2Amplitudes: test_mp2_energy_and_gamma_utilities
- mp.tests.test_mp2.OrbitalInitialization: test_default_eris_with_frozen_orbitals, test_explicit_numpy_orbitals_rebuild_fock
- scf.tests.test_int4c2e.KnownValues: test_int4c2e (`RuntimeError: fill_int4c2e kernel for (ps|pp) failed`), test_int4c2e_ovov (`RuntimeError: fill_int4c2e kernel for (ps|pp) failed`), test_range_separated_int4c2e (`RuntimeError: fill_int4c2e kernel for (ps|pp) failed`)

**E ECP derivative kernels > 64 KB LDS** (4; first error line `RuntimeError: ECP CUDA kernel failed.` unless shown)

- gto.tests.test_ecp.KnownValues: test_ecp_cart_ipipv, test_ecp_cart_ipvip_cart (`RuntimeError: failed in block_diag kernel`), test_ecp_sph_ipnuc, test_ecp_sph_iprinv (`RuntimeError: failed in block_diag kernel`)

**F follow-on sticky HIP error** (9; first error line `cupy_backends.cuda.api.runtime.CUDARuntimeError: hipErrorIllegalAddress: an illegal memory access was encountered` unless shown)

- df.tests.test_df_gks.KnownValues: test_to_cpu
- df.tests.test_df_int3c2e: test_general_contraction
- df.tests.test_df_tdrhf_grad.KnownValues: test_jk_energy_per_atom
- df.tests.test_df_tduhf_grad.KnownValues: test_grad_tda_spinconserve_numerical, test_grad_tdhf_spinconserve_numerical
- df.tests.test_df_tduks_grad.KnownValues: test_grad_camb3lyp_tdhf_spinconserve_numerical
- df.tests.test_df_ucdft.KnownValues: test_vs_direct (`failed on setup with "cupy_backends.cuda.api.runtime.CUDARuntimeError: hipErrorIllegalAddress: an illegal memory access was encountered"`) [error]
- df.tests.test_df_ucdft_grad.KnownValues: test_grad_cons_atom, test_grad_cons_orbital

**G XC CPU fallback: NumInt2C for collinear rho** (7; first error line `IndexError: index 3 is out of bounds for axis 0 with size 2` unless shown)

- pbc.dft.tests.test_pbc_gks.KnownValues: test_KGKS, test_collinear_gks_gga, test_collinear_kgks_gga, test_collinear_kgks_lda, test_veff_vs_cpu
- pbc.scf.tests.test_pbc_scf_ghf: test_gamma_hf_conversion, test_kpoint_hf_conversion

**H Cholesky failure not detected on ROCm** (2; first error line `AssertionError: assert 'cd' == 'eig'` unless shown)

- mp.tests.test_dfmp2_utilities.DFMP2Utilities: test_get_j2c_decomp_linear_dependency
- pbc.df.tests.test_rsdf_builder: test_decompose_j2c_linear_dependency[False] (`AssertionError: assert 'CD' == 'ED'`)

**I d-aug-cc-pvdz basis missing (env)** (2; first error line `pyscf.lib.exceptions.BasisNotFoundError: Unknown basis format or basis name` unless shown)

- scf.tests.test_diffuse_orbital.KnownValues: test_rhf_df_against_qchem
- tdscf.tests.test_diffuse_orbital_tdscf.KnownValues: test_rtda_ris_diffuse

**Y passed when rerun (follow-on in the full run)** (72; first error line `cupy_backends.cuda.api.runtime.CUDARuntimeError: hipErrorIllegalAddress: an illegal memory access was encountered` unless shown)

- df.tests.test_df_tdrks_nac.KnownValues: test_nac_b3lyp_tddft_singlet_ee_vs_direct (`RuntimeError: decompress_and_fill failed`), test_nac_b3lyp_tddft_singlet_ge_vs_direct (`RuntimeError: decompress_and_fill failed`), test_nac_b3lyp_tddft_singlet_ris_zvector_solver (`RuntimeError: decompress_and_fill failed`), test_nac_camb3lyp_tddft_singlet_ee_vs_direct (`RuntimeError: decompress_and_fill failed`)
- pbc.dft.tests.test_pbc_dftu.KnownValues: test_KRKSpU (`cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error`), test_KUKSpU (`cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error`), test_get_veff (`cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error`)
- pbc.dft.tests.test_pbc_uks.KnownValues: test_kpts_gga_fft (`cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error`), test_kpts_rsh_fft (`cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error`), test_rsh_fft (`cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error`)
- pbc.scf.tests.test_pbc_gdm.KnownValues: test_pbc_gdm_kuks_multigrid (`cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error`), test_pbc_gdm_linear_dependent_basis (`cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error`)
- pbc.scf.tests.test_pbc_scf_ghf: test_checkpoint_basis_projection (`cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error`), test_kpoint_jk_matches[fft] (`cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error`), test_kpoint_jk_seperate_calls[fft] (`cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error`), test_kpoint_nonhermitian_spin_transition_density[fft] (`cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error`)
- pbc.scf.tests.test_pbc_scf_hf.KnownValues: test_kpts_without_gamma (`cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error`), test_krhf_bands (`cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error`), test_rhf_exx_ewald (`cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error`)
- pbc.scf.tests.test_pbc_scf_hf.RestrictedSCFProperties: test_get_rho_krks (`failed on setup with "cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error"`) [error], test_get_rho_rks (`failed on setup with "cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error"`) [error], test_krhf_default_fock (`failed on setup with "cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error"`) [error], test_single_band_krhf (`failed on setup with "cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error"`) [error], test_single_band_rhf (`failed on setup with "cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error"`) [error], test_uneven_unoccupied_orbitals (`failed on setup with "cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error"`) [error]
- properties.tests.test_eda.EDAResponse: test_uncoupled_ferf_subspace (`assert (4, 1) == (4, 3)`)
- scf.tests.test_cphf.KnownValues: test_cphf, test_cphf_with_guess, test_ucphf
- scf.tests.test_diffuse_orbital.KnownValues: test_uhf
- scf.tests.test_fermi_smearing.KnownValues: test_df_uhf_gradient (`failed on setup with "cupy_backends.cuda.api.runtime.CUDARuntimeError: hipErrorIllegalAddress: an illegal memory access was encountered"`) [error], test_gradient (`failed on setup with "cupy_backends.cuda.api.runtime.CUDARuntimeError: hipErrorIllegalAddress: an illegal memory access was encountered"`) [error], test_to_gpu (`failed on setup with "cupy_backends.cuda.api.runtime.CUDARuntimeError: hipErrorIllegalAddress: an illegal memory access was encountered"`) [error]
- scf.tests.test_fermi_smearing.UHFSmearing: test_uhf_fermi_occupations_and_entropy (`failed on setup with "cupy_backends.cuda.api.runtime.CUDARuntimeError: hipErrorIllegalAddress: an illegal memory access was encountered"`) [error], test_uhf_gaussian_occupations_and_entropy (`failed on setup with "cupy_backends.cuda.api.runtime.CUDARuntimeError: hipErrorIllegalAddress: an illegal memory access was encountered"`) [error], test_uhf_reconfigure_and_inplace_smearing (`failed on setup with "cupy_backends.cuda.api.runtime.CUDARuntimeError: hipErrorIllegalAddress: an illegal memory access was encountered"`) [error], test_uhf_smearing_energy_and_gradient (`failed on setup with "cupy_backends.cuda.api.runtime.CUDARuntimeError: hipErrorIllegalAddress: an illegal memory access was encountered"`) [error]
- scf.tests.test_gdm.KnownValues: test_gdm_linear_dependent_basis (`AssertionError: assert np.float64(0.7808934119248931) < 1e-10`), test_gdm_rhf (`RuntimeError: decompress_and_fill failed`), test_gdm_rks (`RuntimeError: failed in transpose_sum kernel`), test_gdm_rks_pcm (`cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error`)
- scf.tests.test_ghf.KnownValues: test_get_jk_complex (`failed on setup with "cupy_backends.cuda.api.runtime.CUDARuntimeError: hipErrorIllegalAddress: an illegal memory access was encountered"`) [error], test_get_jk_real (`failed on setup with "cupy_backends.cuda.api.runtime.CUDARuntimeError: hipErrorIllegalAddress: an illegal memory access was encountered"`) [error], test_ghf_scf (`failed on setup with "cupy_backends.cuda.api.runtime.CUDARuntimeError: hipErrorIllegalAddress: an illegal memory access was encountered"`) [error], test_ghf_scf_complex_dm (`failed on setup with "cupy_backends.cuda.api.runtime.CUDARuntimeError: hipErrorIllegalAddress: an illegal memory access was encountered"`) [error], test_multipoles (`failed on setup with "cupy_backends.cuda.api.runtime.CUDARuntimeError: hipErrorIllegalAddress: an illegal memory access was encountered"`) [error], test_to_cpu (`failed on setup with "cupy_backends.cuda.api.runtime.CUDARuntimeError: hipErrorIllegalAddress: an illegal memory access was encountered"`) [error]
- scf.tests.test_hf_lowmem.KnownValues: test_diis_on_cpu, test_rhf_scf
- scf.tests.test_hf_lowmem.SmallLowMemoryContracts: test_default_fock, test_incremental_potential_densities, test_incremental_potential_density_to_wavefunction, test_incremental_potential_wavefunction_to_density, test_incremental_potential_wavefunctions, test_kernel_zero_cycles, test_level_shift_with_packed_overlap
- scf.tests.test_scf.KnownValues: test_rhf, test_rhf_cart, test_screening, test_to_cpu, test_to_gpu, test_uhf, test_uhf_cart
- scf.tests.test_scf_ecp.KnownValues: test_rhf
- scf.tests.test_scf_j_engine: test_general_contraction, test_irregular_angular_momemtum, test_j_engine, test_j_engine_8fold_symmetry, test_j_engine_integral_screen, test_j_engine_multiple_dms, test_j_engine_one_density_tail, test_sparse_dm

**Z individual: gpu4pyscf/df/tests/test_df_tdrhf_grad.py:252** (1; first error line `assert np.float64(3.7765346405649325e-12) < 1e-12` unless shown)

- df.tests.test_df_tdrhf_grad.KnownValues: test_j_energy_per_atom

**Z individual: gpu4pyscf/dft/tests/test_gks.py:132** (1; first error line `AssertionError: np.float64(-28.188227223930294) != -28.188215296679516 within 5 places (np.float64(1.1927250778143161e-05) difference)` unless shown)

- dft.tests.test_gks.KnownValues: test_mcol_gks_mgga

**Z individual: gpu4pyscf/pbc/df/tests/test_pbc_ft_ao.py:328** (1; first error line `assert np.float64(3.774897816555267e-08) < 3e-08` unless shown)

- pbc.df.tests.test_pbc_ft_ao.KnownValues: test_ft_ao_strain_deriv

**Z individual: gpu4pyscf/pbc/dft/tests/test_multigrid_v3.py:269** (1; first error line `AssertionError: np.float64(-0.9666031517428196) != np.float64(-0.9666036936695668) within 2e-08 delta (np.float64(5.419267471440392e-07) dif` unless shown)

- pbc.dft.tests.test_multigrid_v3.KnownValues: test_scf_2d_against_fft

**Z individual: gpu4pyscf/pbc/grad/tests/test_pbc_grad_slabdipole.py:125** (1; first error line `AssertionError: False is not true` unless shown)

- pbc.grad.tests.test_pbc_grad_slabdipole.KnownValues: test_scf_finite_difference

**Z individual: gpu4pyscf/pbc/grad/tests/test_pbc_grad_slabdipole.py:176** (1; first error line `AssertionError: np.float64(-0.05146650639485384) != np.float64(-0.05145288579200269) within 1e-05 delta (np.float64(1.3620602851149854e-05) ` unless shown)

- pbc.grad.tests.test_pbc_grad_slabdipole.KnownValues: test_automatic_cut_and_scanner

**Z individual: gpu4pyscf/pbc/grad/tests/test_pbc_grad_slabgate.py:182** (1; first error line `AssertionError: False is not true` unless shown)

- pbc.grad.tests.test_pbc_grad_slabgate.KnownValues: test_fractional_scf_finite_difference

**Z individual: gpu4pyscf/pbc/grad/tests/test_pbc_krks_stress.py:300** (1; first error line `assert np.float64(0.07168639747212711) < 0.001` unless shown)

- pbc.grad.tests.test_pbc_krks_stress.KnownValues: test_multigrid_image_boundary_strain_deriv

**Z individual: gpu4pyscf/pbc/scf/tests/test_pbc_gdm.py:214** (1; first error line `AssertionError: assert np.float64(2.749317218331271e-09) < 1e-09` unless shown)

- pbc.scf.tests.test_pbc_gdm.KnownValues: test_pbc_gdm_krks_uniform_grid

**Z individual: gpu4pyscf/pbc/scf/tests/test_pbc_scf_ghf.py:225** (1; first error line `AssertionError: ` unless shown)

- pbc.scf.tests.test_pbc_scf_ghf: test_gamma_scf_properties[gdf]

**Z individual: gpu4pyscf/pbc/scf/tests/test_pbc_scf_ghf.py:293** (1; first error line `AssertionError: ` unless shown)

- pbc.scf.tests.test_pbc_scf_ghf: test_kpoint_scf_properties[gdf]

**Z individual: gpu4pyscf/pbc/scf/tests/test_pbc_scf_hf.py:473** (2; first error line `AssertionError: None is not an instance of <class 'gpu4pyscf.pbc.dft.multigrid_v3.MultiGridNumInt'>` unless shown)

- pbc.scf.tests.test_pbc_scf_hf.RestrictedSCFProperties: test_get_rho_krhf_built [error], test_get_rho_rhf_built [error]

**Z individual: gpu4pyscf/pbc/x2c/tests/test_pbc_x2c.py:113** (1; first error line `AssertionError: TypeError not raised` unless shown)

- pbc.x2c.tests.test_pbc_x2c.KnownValues: test_to_cpu

**Z individual: gpu4pyscf/scf/tests/test_stability.py:255** (1; first error line `AssertionError: assert np.float64(0.00019900999999999947) < 2e-06` unless shown)

- scf.tests.test_stability.KnownValues: test_stability_rhf_unstable

**Z individual: gpu4pyscf/x2c/tests/test_x2c.py:81** (1; first error line `AssertionError: np.float64(5.982414563732164e-11) != 0 within 10 places (np.float64(5.982414563732164e-11) difference)` unless shown)

- x2c.tests.test_x2c.KnownValues: test_sfx2c1e_cart

### Candidate pull requests onto upstream's port

| candidate pull request | observed failure it fixes on gfx942 (upstream 4c56c9f) | size in our port | stands alone |
|---|---|---|---|
| Machine-LICM workaround for the ROCm 10.1 compiler (`-mllvm -disable-machine-licm` on HIP compile and link) | Yes: RHF/DFT with any d-shell basis faults in `rys_k_kernel` (APERTURE_VIOLATION) and hangs; the as-is suite cannot finish | 28f2418 + 1e6d12c: 2 files, about +12 lines (CMake + README). On upstream it goes in its CMake HIP block. ROCm 10.2+ does not need it, and CMake cannot tell 10.1 from 10.2 by version. | Yes |
| Keep `nGv_per_block = 32` in `ft_ao_scheme` on wave64 (or size `nsp_max` for 64-wide) | Yes: 288 PBC tests, `assert np.all(nsp_max > 0)`, every periodic FT call on wave64 | Not a commit in our port (we keep upstream's original 32); a few lines in pbc/df/ft_ao.py, checked against the device kernel's NG_PER_BLOCK | Yes |
| `eigh_std`: fall back to `cupy.linalg.eigh` for batched (ndim > 2) and float32 input on HIP | Yes: 59 tests (DF NAC, TDDFT gradients, FSSH, RIS Krylov) | Not in our port (we have no `eigh_std`); about 5 lines | Yes |
| Own hipSOLVER handle for `sygvd`/`syevd` instead of CuPy's | Yes: 40 tests, `rocblas_status_memory_error` from CuPy `gesv` after any hipSOLVER eigh (DFT+U, CDFT, TDDFT, k-point HF) | Part of 8cb88067: `hipsolverCreate` + `hipsolverSetStream`, about 15 of the 50 lines it adds to lib/cusolver.py | Yes |
| Reserve static LDS in `shm_size` on HIP (`-= 1024`) | Yes: 13 tests (CCSD, MP2 `fill_int4c2e`: `Failed to set CUDA shm size 65496`) | Part of 45d80530: 4 lines in `__config__.py` | Yes |
| ECP derivative kernels for g shells in 64 KB LDS | Yes: 4 of 7 test_ecp.py tests (ECP_ip_cart (4,4,4), ECP_ipipv_cart (4,2,4) invalid argument) | c8c9acc: 3 files, +478/-5 (new ecp_type2_lowmem.cu, driver selection, test skips) | Yes (needs upstream's ECP test skip relaxed on HIP) |
| GPU libxc on HIP (XC on the GPU) | Cost: CPU XC is 0.31-0.34 s = 13-18% of a DF-B3LYP/def2-TZVPP SCF on vitamin C (GPU libxc 0.02 s). Failures: 7 GKS tests (NumInt2C fallback), likely the multigrid r2scan stress test (0.0717). Upstream says this is its "later phase". | 4a903095 (+22/-36, 4 files) plus the stack limit through HIP (c073679, +15) | Mostly: it replaces upstream's fallback design. A small fix to the fallback (give `to_cpu` a collinear CPU NumInt for 2-component rho; not tried) would likely fix cause G without it. |
| rocBLAS batched-gemv einsum workaround (ROCm/rocm-libraries#14819) | No failure observed on gfx942 (26 shapes x 20 calls under load; full suite). Evidence exists only on gfx1100/gfx1201, not rerun this round. | 3e00881 + 5c1f918 + fae6a22 + b7c39b6 + fb95c20: 137 files, about +929/-719 (helper about 200 lines; the rest rewrites 621 call sites) | Helper yes; the call-site rewrite touches most of the tree |
| gfx12 complex-GEMM split | No failure observed (cannot occur on gfx942; gfx1201-only) | e1b8041 + 5a87452: about +148/-9, cutensor.py + test | Needs the einsum helper |
| `hipDeviceSetLimit` through ctypes, gradient-kernel block size | No failure observed (grad 107/0, hessian 93/0; upstream skips the stack limit on HIP) | c073679 +15; e469394 +24 | Yes; no evidence to offer them alone |
| Detect a failed Cholesky on ROCm (check potrf info, not NaN) | Yes: 2 tests; a silent wrong j2c factor for linearly dependent auxiliary bases | Neither port; about 5 lines in mp/dfmp2_addons.py and pbc/df | Yes |

## Upstream evaluation 2026-11-19 (fleet job, linux-gfx1100 W7800, upstream master 4c56c9f, no code of ours) -- PARTIAL: the pinned GPU wedged during hessian/tests

Requested by jeff, under his rescope ruling of 2026-11-18 (recorded above in "Ruling 2026-11-18 (jeff)"; the gfx942 evaluation above is the same request on wave64): build upstream master as it is with its README's ROCm procedure, run its test suite as its CI does, and test each thing our notes say only our port has. No change to stage, lock, head or any platform record; nothing pushed to the fork; no GitHub write. Host: AMD Radeon Pro W7800 48GB, gfx1100, `HIP_VISIBLE_DEVICES=3` from the dispatcher (amd-smi GPU 1, BDF 26:00.0), `sharedMemPerBlock` 65536. Threadripper PRO 5975WX (64 threads). ROCm: TheRock ROCm SDK 10.1.0 (HIP 7.16.26385, AMD clang 24.0.0; pip SDK, no `/opt/rocm`), the same toolchain our port's gfx1100 validations used. All GPU work under `ulimit -c 0`; no JIT extension builds. Upstream clone `https://github.com/pyscf/gpu4pyscf` at 4c56c9fda07a98dea72460f1ac3b1bc614137079 (contains d9a78f71, #1042), in the job directory; our fork at 5a87452 cloned beside it read-only for comparison.

**Result, in one paragraph:** upstream's port builds here with two environment steps the README does not mention, and basic DFT is correct (B3LYP/def2-svp water vs CPU PySCF 1.1e-11 Ha). But its CI selection fails on this GPU where our port at 5a87452 passed on the same card model: cc 0/3 (an LDS sizing bug our port fixed in 45d8053), df 74 passed / 131 failed / 16 errors (an illegal-address cascade), dft 9 failures (8 `rocblas_status_memory_error`, 1 the M06 multicollinear deviation our einsum workaround fixed), gto 2 failures and 2 hangs (the 64 KB ECP derivative case, then a hung worker), and hessian/tests hung and then left the GPU wedged (100% GFX activity, 28 MB VRAM, no process, a trivial CuPy op on it times out). The run stopped there: 10 of 41 test directories have counts. Every further GPU item (serial reruns, the XC timing on the GPU, the einsum attribution run) is not done and needs the card reset by someone with host access.

### Build: README "Building for AMD GPUs (ROCm)" as written
Environment (job venv `$FLEET_VENV`, Python 3.11.17): `pip install 'numpy>=2.0,<2.3' 'scipy>=1.13' cupy-rocm-7-0==14.2.0 pyscf==2.14.0 pytest pytest-xdist pytest-timeout pyscf-dispersion geometric MCFun==0.2.6 wheel` -> numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, mcfun 0.2.6 (upstream CI installs it; our gfx1100 runs did not), pytest 7.3.2, pytest-xdist 3.3.1, pytest-timeout 2.4.0. Then, in the clone: `USE_HIP=1 $FLEET_VENV/bin/pip install . -v`.

Where the documented procedure did not work as written, and what was needed:
1. **First attempt failed: `ModuleNotFoundError: No module named 'cmake'`.** setup.py calls `cmake` from PATH. With the venv's `bin` first on PATH, that is the venv's pip-installed cmake shim, whose `cmake` module pip's build isolation hides. Fix: leave the venv off PATH, so `cmake` resolved to the toolchain's (cmake 3.31.6). An environment interaction, not an upstream defect; a `pyproject.toml` declaring cmake as a build requirement would avoid it.
2. **Import failed: `libamdhip64.so.7: cannot open shared object file`** (from CuPy-ROCm). The pip ROCm SDK has no `/opt/rocm`, so CuPy needs `LD_LIBRARY_PATH=$(rocm-sdk path --root)/lib`. Same step our port's validations needed; the README's "a working ROCm install" covers it only implicitly.
3. Not failures, but worth knowing: `GPU_TARGET=native` runs `rocm_agent_enumerator`, which ignores `HIP_VISIBLE_DEVICES` and listed all four host GPUs (`HIP_ARCHITECTURES: gfx1100;gfx1100;gfx1100;gfx1100`, `--offload-arch=gfx1100` four times per line; harmless on a single-arch host, a fat build on a mixed one). The package is named `gpu4pyscf-rocm7x` on ROCm 10.1, because it takes the HIP version (7.16) from `hipconfig --version`. setup.py builds with `-j 8` unless `CMAKE_BUILD_ARGS` is set (not in the README).

Second attempt: exit 0 in 235 s. 12 libraries (cupy_helper gdft gecp gint gvhf gvhf_md gvhf_rys mgrid_v2 mgrid_v3 pbc sem solvent), no libxc (setup.py passes `-DBUILD_LIBXC=OFF`), gfx1100 only, `-disable-machine-licm` on 0 lines; wheel 15.5 MB. At import: "using cupy as the tensor contraction engine" and "GPU libXC is not available on ROCm/HIP; XC functionals are evaluated on CPU". Smoke test: B3LYP/def2-svp water, conv_tol 1e-12, GPU -76.3581494546424 vs CPU PySCF -76.3581494546532 (1.08e-11 Ha).

### Test suite: upstream CI selection, per directory
Upstream CI (`.github/workflows/unittest.yml`) runs `pytest -n 4 --dist loadfile -m 'not slow and not benchmark and not special' -k 'not _high_cost'`. Run per directory, one GPU, from the clone root: `python -m pytest <dir> -n 4 --dist loadfile -m 'not slow and not benchmark and not special' -k 'not _high_cost' -q -rfEs --tb=line -p no:cacheprovider --timeout 1800 --junitxml=...`, a CuPy liveness check before each directory. Counts are from the junit files. The comparison column is our port at 5a87452 on gfx1100 (Validation 2026-11-03, table from commit 19ab320a). Our runner had no `-k 'not _high_cost'` and upstream's tests changed in the 40 commits since 10dcea3, so totals differ by test count even where nothing failed.

| directory | upstream 4c56c9f, gfx1100 p/f/s/e | our port 5a87452, gfx1100 p/f/s/e |
|---|---|---|
| cc/tests | 0/3/0/0 | 4/0/0/0 |
| df/hessian/tests | 24/0/0/0 | 24/0/0/0 |
| df/tests | 74/131/2/16 | 201/4/3/0 |
| dft/tests | 127/9/9/0 | 112/1/9/0 |
| dispersion/tests | 17/0/0/0 | 16/0/0/0 |
| fci/tests | 5/0/0/0 | 3/0/0/0 |
| geomopt/tests | 0/0/5/0 | 0/0/5/0 |
| grad/tests | 107/0/0/0 | 115/2/0/0 |
| gto/tests | 62/2/0/3 (2 hung, killed at 45 min) | 62/0/0/0 |
| gw/tests | 12/0/0/0 | (not in 10dcea3) |
| hessian/tests | hung; killed at 22 min, no counts | 91/0/1/0 |
| lib/tests and the 29 directories after it | not run (GPU wedged) | 1213/10/50/0 over those directories |

**Failures and errors, with the first error line of each** (grouped where the first line is identical):
- cc/tests:
  - `RuntimeError: fill_int4c2e kernel for (pp|ps) failed` (3): test_ccsd::test_ccsd_incore_kernel, test_ccsd::test_ccsd_incore_update_amps, test_ccsd::test_eris
- df/tests:
  - `AssertionError` (5): test_df_ghf::test_ghf, test_df_gks::test_to_cpu, test_df_ghf::test_to_cpu, test_df_ghf::SmallBatchedSpinDensity::test_df_jk_batch, test_df_ghf::SmallBatchedSpinDensity::test_df_jk_batch
  - `cupy_backends.cuda.api.runtime.CUDARuntimeError: hipErrorIllegalAddress: an illegal memory access was encountered` (126): test_df_ecp::test_rks_gradient, test_df_ecp::test_rks_hessian, test_df_ecp::test_rks_scf, test_df_jk::test_get_j, test_df_jk::test_get_k_with_omega, test_df_jk::test_ghf_get_jk_complex, test_df_jk::test_ghf_get_jk_real, test_df_jk::test_jk_cpu, test_df_jk::test_jk_hermi0, test_df_jk::test_jk_mo, test_df_jk::test_limited_mem, test_df_jk::SmallMetricAndResponse::test_get_j_linear_dependent_auxbasis, test_df_jk::SmallMetricAndResponse::test_only_dfj_rsh_unrestricted_long_range, test_df_jk::SmallMetricAndResponse::test_only_dfj_rsh_unrestricted_mixed_range, test_df_jk::SmallMetricAndResponse::test_only_dfj_rsh_unrestricted_short_range, test_df_rhf::test_cart, test_df_rhf::test_rhf, test_df_rhf::test_rhf_d3, test_df_rhf::test_rhf_d4, test_df_rhf::test_rohf, test_df_rhf::test_to_cpu, test_df_rhf::test_to_gpu, test_df_rhf_grad::test_grad_cart, test_df_rhf_grad::test_grad_sph, test_df_rhf_grad::test_j_energy_per_atom, test_df_rhf_grad::test_jk_energy_per_atom, test_df_rhf_grad::test_quasi_lindep_auxbasis, test_df_rhf_grad::test_uhf_jk_energy_per_atom, test_df_rks_grad::test_grad_cart, test_df_rks_grad::test_grad_d3, test_df_rks_grad::test_grad_d4, test_df_rks_grad::test_grad_gga, test_df_rks_grad::test_grad_hybrid, test_df_rks_grad::test_grad_lda, test_df_rks_grad::test_grad_mgga, test_df_rks_grad::test_grad_nlc, test_df_rks_grad::test_grad_rsh, test_df_rks_grad::test_grad_wb97m_d3bj, test_df_tddft_ris::test_get_Tpq_limited_memory, test_df_tddft_ris::test_tda_pbe_singlet, test_df_tddft_ris::test_tdaris_pbe0_singlet, test_df_tdrhf_nac::test_get_nacv_ee, test_df_tdrhf_nac::test_nac_tda_singlet_df_fdiff, test_df_tdrhf_nac::test_nac_tda_singlet_ee_vs_direct, test_df_tdrhf_nac::test_nac_tda_singlet_ge_vs_direct, test_df_tdrhf_nac::test_nac_tdhf_singlet_ee_vs_direct, test_df_tdrhf_nac::test_nac_tdhf_singlet_ge_vs_direct, test_df_tdrhf_nac_batch::test_df_nac_grad_tda_singlet, test_df_tdrhf_nac_batch::test_df_nac_grad_tda_target_state_singlet, test_df_tdrhf_nac_batch::test_df_nac_grad_tdhf_singlet, test_df_tdrhf_nac_batch::test_df_nac_tda_singlet, test_df_tdrhf_nac_batch::test_df_nac_tdhf_singlet, test_df_tdrks_grad::test_grad_b3lyp_tda_ris_zvector_solver, test_df_tdrks_grad::test_grad_b3lyp_tda_singlet_numerical, test_df_tdrks_grad::test_grad_camb3lyp_tdhf_singlet_numerical, test_df_tdrks_grad::test_grad_svwn_tda_singlet_numerical, test_df_tdrks_grad::test_grad_tpss_tda_singlet_numerical, test_df_tdrks_nac::test_nac_b3lyp_tddft_singlet_ee_vs_direct, test_df_tdrks_nac::test_nac_b3lyp_tddft_singlet_ge_vs_direct, test_df_tdrks_nac::test_nac_b3lyp_tddft_singlet_ris_zvector_solver, test_df_tdrks_nac::test_nac_camb3lyp_tda_singlet_ge_vs_direct, test_df_tdrks_nac::test_nac_camb3lyp_tddft_singlet_ee_vs_direct, test_df_tdrks_nac::test_nac_pbe_tda_singlet_ee_vs_direct, test_df_tdrks_nac::test_nac_pbe_tddft_singlet_ge_vs_direct, test_df_tdrks_nac_batch::test_df_nac_grad_tda_singlet_b3lyp, test_df_tdrks_nac_batch::test_df_nac_grad_tda_singlet_b3lyp_target_state, test_df_tdrks_nac_batch::test_df_nac_grad_tda_singlet_b3lyp_target_state_ris_zvector_solver, test_df_tdrks_nac_batch::test_df_nac_grad_tda_singlet_camb3lyp, test_df_tdrks_nac_batch::test_df_nac_grad_tda_singlet_svwn, test_df_tdrks_nac_batch::test_df_nac_grad_tda_singlet_tpss, test_df_tdrks_nac_batch::test_df_nac_grad_tddft_singlet_b3lyp, test_df_tdrks_nac_batch::test_df_nac_tda_singlet_b3lyp, test_df_tdrks_nac_batch::test_df_nac_tda_singlet_camb3lyp, test_df_tdrks_nac_batch::test_df_nac_tda_singlet_svwn, test_df_tdrks_nac_batch::test_df_nac_tda_singlet_tpss, test_df_tdrks_nac_batch::test_df_nac_tddft_singlet_b3lyp, test_df_tdrks_ris_grad::test_grad_b3lyp_tda_singlet_df, test_df_tdrks_ris_nac_batch::test_df_nac_grad_tda_singlet_b3lyp, test_df_tdrks_ris_nac_batch::test_df_nac_grad_tda_singlet_b3lyp_rissolver, test_df_tdrks_ris_nac_batch::test_df_nac_grad_tda_singlet_camb3lyp, test_df_tdrks_ris_nac_batch::test_df_nac_grad_tda_singlet_svwn, test_df_tdrks_ris_nac_batch::test_df_nac_grad_tda_singlet_tpss, test_df_tdrks_ris_nac_batch::test_df_nac_grad_tddft_singlet_b3lyp, test_df_tdrks_ris_nac_batch::test_df_nac_grad_tddft_singlet_b3lyp_target_state, test_df_tdrks_ris_nac_batch::test_df_nac_tda_singlet_b3lyp, test_df_tdrks_ris_nac_batch::test_df_nac_tda_singlet_b3lyp_rissolver, test_df_tdrks_ris_nac_batch::test_df_nac_tda_singlet_camb3lyp, test_df_tdrks_ris_nac_batch::test_df_nac_tda_singlet_svwn, test_df_tdrks_ris_nac_batch::test_df_nac_tda_singlet_tpss, test_df_tdrks_ris_nac_batch::test_df_nac_tddft_singlet_b3lyp, test_df_tduhf_grad::test_grad_tda_spinconserve_numerical, test_df_tduhf_grad::test_grad_tdhf_spinconserve_numerical, test_df_tduks_grad::test_grad_camb3lyp_tdhf_spinconserve_numerical, test_df_tduks_grad::test_grad_svwn_tdhf_spinconserve_numerical, test_df_tduks_grad::test_grad_tpss_tda_spinconserve_numerical, test_df_ucdft_grad::test_grad_cons_atom, test_df_ucdft_grad::test_grad_cons_orbital, test_df_uhf::test_cart, test_df_uhf::test_grad_cart, test_df_uhf::test_grad_uhf, test_df_uhf::test_grad_uhf_d3, test_df_uhf::test_grad_uhf_d4, test_df_uhf::test_to_cpu, test_df_uhf::test_to_gpu, test_df_uhf::test_uhf, test_df_uhf::test_uhf_d3, test_df_uks::test_to_cpu, test_df_uks::test_to_gpu, test_df_uks::test_uks_b3lyp, test_df_uks::test_uks_b3lyp_d3, test_df_uks::test_uks_b3lyp_d4, test_df_uks::test_uks_cart, test_df_uks::test_uks_lda, test_df_uks::test_uks_m06, test_df_uks::test_uks_pbe, test_df_uks::test_uks_wb97, test_df_uks::test_uks_wb97m_d3bj, test_df_uks::test_uks_wb97m_v, test_range_separation_in_kernel::test_range_separation_in_kernel_lr_rks_integrated, test_range_separation_in_kernel::test_range_separation_in_kernel_mr_rks_hessian, test_range_separation_in_kernel::test_range_separation_in_kernel_mr_rks_integrated, test_range_separation_in_kernel::test_range_separation_in_kernel_mr_rks_numerical_gradient, test_range_separation_in_kernel::test_range_separation_in_kernel_mr_uks_hessian, test_range_separation_in_kernel::test_range_separation_in_kernel_mr_uks_integrated, test_range_separation_in_kernel::test_range_separation_in_kernel_mr_uks_numerical_gradient, test_range_separation_in_kernel::test_range_separation_in_kernel_sr_rks_integrated
  - `(setup) cupy_backends.cuda.api.runtime.CUDARuntimeError: hipErrorIllegalAddress: an illegal memory access was encountered` (16): test_df_tddft_ris_nac::test_nac_camb3lyp_tdaris_singlet_vs_ref_ge, test_df_tddft_ris_nac::test_nac_camb3lyp_tddft_singlet_vs_ref_ee, test_df_tddft_ris_nac::test_nac_pbe0_tddft_singlet_vs_ref_ee, test_df_tddft_ris_nac::test_nac_pbe0_tddftris_singlet_vs_ref_ge, test_df_tddft_ris_nac::test_nac_pbe_tda_singlet_vs_ref_ee, test_df_tddft_ris_nac::test_nac_pbe_tdaris_singlet_vs_ref_ge, test_df_tdrhf_grad::test_grad_tda_singlet_numerical, test_df_tdrhf_grad::test_grad_tdhf_singlet_numerical, test_df_tdrhf_grad::test_j_energy_per_atom, test_df_tdrhf_grad::test_j_energy_per_atom_dm_pairs, test_df_tdrhf_grad::test_jk_energy_per_atom, test_df_tdrhf_grad::test_jk_energy_per_atom_dm_pairs, test_df_tdrhf_grad::SmallPhysicalProtocols::test_tda_gradient_state_zero, test_df_tdrhf_grad::SmallPhysicalProtocols::test_tda_gradient_without_td_kernel, test_df_tdrhf_grad::SmallPhysicalProtocols::test_tdhf_gradient_with_xy, test_df_ucdft::test_vs_direct
  - `pyscf.lib.exceptions.BasisNotFoundError: Unknown basis format or basis name` (1): tests::test_df_int3c2e::test_general_contraction
- dft/tests:
  - `cupy_backends.cuda.libs.cusolver.CUSOLVERError: rocblas_status_memory_error` (8): test_dftu::test_RKSpU_linear_response, test_dftu::test_UKSpU_linear_response, test_ucdft::test_charge_potential_signs, test_ucdft::test_mixed_charge_and_spin_potential_signs, test_ucdft::test_precompute_projectors_caching, test_ucdft::test_spin_potential_signs, test_ucdft::PenaltyDensityContracts::test_charge_spin_penalty_orbital_derivative, test_ucdft::PenaltyDensityContracts::test_penalty_fock_damping_and_level_shift
  - `AssertionError: np.float64(9.783432572167341e-08) != 0 within 10 places (np.float64(9.783432572167341e-08) difference)` (1): test_numint2c::test_eval_xc_eff_fp
- gto/tests:
  - `RuntimeError: ECP CUDA kernel failed.` (1): test_ecp::test_ecp_cart_ipipv
  - `RuntimeError: failed in block_diag kernel` (1): test_ecp::test_ecp_cart_ipvip_cart
  - hung, worker killed at 45 min (reported as `worker crashed`) (2): test_ecp::test_ecp_sph, test_int1e_grids_ip::test_int1e_grids_ip2_charge_contracted
  - pytest-xdist `internal error` after the kill (1, counted as an error in the junit)
- hessian/tests: no junit (run killed); the last test to start is not known

### What each failure is
- **cc (3), `Failed to set CUDA shm size 65496: invalid argument`** (stderr from `RYS_fill_int4c2e`). On HIP, upstream's `__config__.py` falls back to `shm_size = sharedMemPerBlock` = 65536 with no reserve, so `int4c2e_kernel` is asked for nearly all 64 KB as dynamic LDS on top of its static `__shared__` and `hipFuncSetAttribute` refuses. Our port's fix is in 45d8053: on HIP the fallback subtracts 1024 (notes line "test_int4c2e failed with `Failed to set CUDA shm size 65448`"). Reproduced alone: `pytest gpu4pyscf/cc/tests/test_ccsd.py -k test_eris -s`. Whether upstream's gfx1151 testing ran cc/tests is not stated in #1042.
- **gto, test_ecp_cart_ipipv: `RuntimeError: ECP CUDA kernel failed.`** Upstream keeps the `skipIf(shm_size < 64*1024)` on the five ECP derivative tests, and with `shm_size` = 65536 on HIP they now run. test_ecp_cart and test_ecp_cart_ip1 passed; ipipv failed at the g-shell case, which is the 64 KB LDS limit our c8c9acc low-memory kernels exist for (2026-10-31 notes: "(4,4,4) asks for 62680 B dynamic plus the kernel's static ..."). test_ecp_cart_ipvip_cart then failed in the same worker with `failed in block_diag kernel`, and test_ecp_sph hung in that worker (killed at 45 min). The hang after a failed launch is not root-caused; test_ecp_sph_ipnuc and _iprinv never ran. Our port at 5a87452 on gfx1100: 7/7 test_ecp, with the low-memory kernels taking the g-shell cases.
- **gto, test_int1e_grids_ip.py::test_int1e_grids_ip2_charge_contracted: hung** (the other worker killed at 45 min, GPU still at 53% GFX activity while it spun). Not root-caused. It passes in our port's tree on this card.
- **dft (8), `CUSOLVERError: rocblas_status_memory_error`** in test_dftu (2) and test_ucdft (6). Our port passes the same tests here. The responsible call and the difference in our port are not identified: the runner's `--tb=line` gives only the exception, and the rerun with a traceback was not possible after the wedge.
- **dft, test_numint2c::test_eval_xc_eff_fp: 9.78e-8 against 1e-10** (MGGA M06, multicollinear). This is the test and the signature that exposed the rocBLAS M=N=1 batched-GEMM defect on gfx1100 (Validation 2026-10-31 at e1ad6bc: 2.7e-8 here, bisected to `cp.einsum('xgo,xgo->go')` and `cp.einsum('xbygo,xgo->bygo')` in dft/mcfun_gpu.py). Upstream's mcfun_gpu.py lines 119 and 126 make the same two calls through plain `cupy.einsum`, and upstream's `contract` uses `cupy.einsum` on HIP. Not re-attributed on this run: the planned rerun with a GEMM-free einsum preload (`ue/scripts/diag_einsum/sitecustomize.py`) needed the GPU.
- **df: 131 failed + 16 setup errors with `hipErrorIllegalAddress`.** A cascade: the error is sticky per process, and every test file in the poisoned xdist workers fails from its first test (test_df_ecp, test_df_jk, test_df_rhf, test_df_rhf_grad, test_df_rks_grad, the td*/nac* files, test_df_uhf, test_df_uks, test_range_separation_in_kernel). The originating kernel is not identified; it needs a serial rerun. Candidates by content: test_df_ecp (ECP gradient/Hessian kernels, see the gto item) and the d-shell DF paths. **df GHF/GKS (5), bare `AssertionError`** (test_df_ghf test_ghf, test_to_cpu, test_df_jk_batch twice, test_df_gks test_to_cpu): in workers without the illegal-address error, so possibly real; not examined further for the same reason.
- **df test_df_int3c2e::test_general_contraction: `BasisNotFoundError`** (d-aug-cc-pvdz missing from PySCF 2.14). Environment; also fails in our port.
- **hessian/tests: hung, then the GPU wedged.** 28 tests passed (1 skipped) in the first ~10 minutes; then three workers each spun one core with the GPU at 100% GFX activity and nothing completed for 15 minutes. After the run was killed at 22 minutes, the card stayed at 100% GFX activity with 28 MB VRAM and no process; `cupy.ones(1000).sum()` times out (checked 07:00 to 07:28Z). That is the same signature as the two W7800 wedges recorded in the 2026-10-31 porter sections. **In all three wedges the einsum workaround was absent** (removed for the call-site diagnostic then; never present upstream), and none of the plain full-tree runs with the workaround wedged a card. A correlation over three events, not a proven cause. A serial `-v` rerun started just after the kill timed out on its first GPU test (test_large_exponent::test_hessian_large_exp_one_atom_rhf), but the GPU was already wedged, so that names nothing.

### The candidates our notes say only our port has
1. **XC on the GPU (GPU libxc built with its HIP backend).** Correctness is fine (water B3LYP 1.1e-11 Ha). The GPU timing (`ue/scripts/xc_timing.py`: Inosine, def2-TZVPP, B3LYP, density fitting, (99,590), SCF + gradient, with `numint.eval_xc_eff` timed) was written but **not run**: the GPU was wedged first. What was measured is the CPU side of upstream's fallback, the exact call it makes (`pyscf.dft.numint.NumInt().eval_xc_eff` on the host copy of rho), on the same molecule's full grid (989,976 points, nao 757), via `ue/scripts/xc_cpu_cost.py`:

   | functional | deriv 1 (each SCF cycle, each gradient) | deriv 2 (response, Hessian) | threads |
   |---|---|---|---|
   | B3LYP | 0.039 s | 0.134 s | 64 |
   | B3LYP | 0.041 s | 0.123 s | 8 |
   | B3LYP | 0.233 s | 0.416 s | 1 |
   | M06 | 0.071 s | 0.206 s | 64 |
   | wB97M-V | 0.058 s | 0.183 s | 64 |

   Add the host-device copies: 30 MiB of rho down and about 30 MiB of vxc up per cycle for a GGA (45 MiB each for an MGGA), a few ms over PCIe 4. So on a host with 8 or more cores, XC costs upstream about 0.05 s per SCF cycle for a 31-atom def2-TZVPP calculation, under 1 s for a 15-cycle SCF. The fraction of the total could not be measured without the GPU run. The SCF of this calculation spends its time in DF J/K and grid work that takes seconds per cycle on any current GPU, so XC on the CPU is plausibly a few percent of it. **This is an estimate, not an observation.** The performance case for GPU libxc on HIP looks weak for SCF and stronger for Hessians and TDDFT response (deriv 2 and 3, and many more points per calculation) and on a host with few cores. It is to be decided with the GPU timing once the card is back, and hessian/tests' wall time was not usable evidence because that directory hung.
2. **The rocBLAS gemv/einsum workaround and the gfx12 complex-GEMM split.** The gfx12 split cannot be tested on gfx1100 (it is gated to gfx12 in our port, and the defect it works around was observed on gfx1201 only). For the gfx1100 rocBLAS M=N=1 batched defect: **one wrong result observed with upstream's port**, dft/test_numint2c.py::test_eval_xc_eff_fp, 9.78e-8 against 1e-10 in the MGGA multicollinear GKS path, same test and same magnitude class as the defect's original evidence, through the same two upstream `cupy.einsum` calls. The attribution run (GEMM-free einsum preload) and the multigrid_v2 GGA/MGGA vxc tests (the complex `"gp, pg -> p"` contraction, still at upstream multigrid_v2.py:1592/1595, which failed on an idle gfx1100 in our notes) were not reached: pbc/dft/tests comes after the wedge. The CuPy-only reproducer in the 2026-10-31 validation section needs no gpu4pyscf code and is the smallest case to run once the card is back.
3. **ECP derivative kernels and the 64 KB LDS limit.** Upstream's ECP gradient/Hessian tests build, run here (upstream's `shm_size` skip does not fire on HIP), and **fail**: test_ecp_cart_ipipv `ECP CUDA kernel failed.` at the g-shell case, the failure our c8c9acc fixes. test_ecp_cart_ip1 passes. Remaining ECP tests failed or did not run because of the worker hang that followed.
4. **`-mllvm -disable-machine-licm`.** The fault (machine LICM clobbering the atomicAdd offset in the persistent Rys J/K loop; every d-shell basis crashes with APERTURE_VIOLATION in `rys_k_kernel`) was caught on gfx942 and gfx90a, and our notes already record that gfx1100 does not show it. With upstream's build (no flag) on this card: the def2-svp water RKS smoke test passed, and df/hessian (24/0), grad (107/0) and dft (127 passed) all exercise d-shell direct J/K through the Rys kernels without an APERTURE_VIOLATION. **The fault does not occur on gfx1100 with upstream's build**, as expected. This card cannot show whether upstream's build has it on CDNA; that needs a gfx942 or gfx90a host.
5. **Other things that fail here** (upstream's #1042 reports its testing on gfx1151 without per-test results, so "passes in upstream's testing" cannot be checked test by test): the cc int4c2e LDS sizing (our 45d8053 `shm_size -= 1024`; not listed among "only ours" before this run), the dft `rocblas_status_memory_error` (8 tests, cause not identified), the df illegal-address cascade and GHF/GKS assertions (origin not identified), and the gto and hessian hangs with the GPU wedge.

### What was not run, and how to resume
Not run: lib/tests and the 29 directories after it (mcscf, md, mp, nac, pbc/*, pop, properties, qmmm/*, scf, sem/*, solvent, tdscf, tests, x2c); serial reruns of df, dft (with `--tb=long`), gto and hessian to name the originating faults; the GEMM-free einsum attribution of test_numint2c; the multigrid_v2 vxc tests; the GPU XC timing. All need the W7800 at BDF 26:00.0 reset (or another pinned gfx1100). The job directory holds the upstream build (`ue/src`, installed in the job venv), our fork's build (`ue/ours`, libxc on, for the timing comparison), the scripts (`ue/scripts/runtree.sh`, `xc_timing.py`, `xc_cpu_cost.py`, `junit_summary.py`, `diag_einsum/sitecustomize.py`) and the junit files; it is container-local, so a resuming job recreates them from the commands above. Run df and gto serially with `--timeout-method=thread` so a hung kernel names its test instead of stalling the worker.

### Candidate pull requests
Sizes are in our fork (10dcea3..5a87452). "Stands alone" means it applies to upstream master without another candidate.

| candidate pull request | observed failure it fixes, upstream 4c56c9f on gfx1100 | size in our port | stands alone |
|---|---|---|---|
| Reserve static LDS in the HIP `shm_size` fallback (`__config__.py`) | cc/tests 0/3: `Failed to set CUDA shm size 65496: invalid argument` in `RYS_fill_int4c2e` | 5 added lines (part of 45d8053) | yes |
| Low-LDS g-shell ECP derivative kernels, and the ECP test skips keyed to them | gto test_ecp_cart_ipipv `ECP CUDA kernel failed.` (64 KB LDS); followed by a hung worker | 478+/5- (c8c9acc, test skips included) | yes: the low-memory variant is chosen at run time from the kernel's own attributes (`type2_fits_shared_memory`), not from `shm_size`; its `#ifdef USE_HIP` guards become upstream's HIP macro |
| Local einsum for contractions that reach rocBLAS M=N=1 batched GEMM | dft test_numint2c::test_eval_xc_eff_fp 9.78e-8 vs 1e-10 (not yet re-attributed on this run); multigrid_v2 vxc not reached | about 960 insertions and 720 deletions over 3982189, 3e008817, 5c1f9180, fae6a227, b7c39b6, fb95c20 (5c1f9180 and fae6a227 touch 97 and 35 files) | yes in principle, but it is large and its call-site rewrites conflict with upstream's 40 newer commits; worth an upstream rocBLAS fix first |
| gfx12 complex-GEMM split | not testable on gfx1100 (gfx12-only defect) | 148+/9- (e1b8041, 5a87452) | depends on the local einsum helper above |
| GPU libxc with its HIP backend | no failure observed (correctness); performance not measured on the GPU; CPU XC costs about 0.04 s per SCF cycle at 1M points with 8+ threads | 22+/36- (4a903095) plus the libxc build glue | yes |
| `-mllvm -disable-machine-licm` for HIP | no failure observed on gfx1100 (expected; the fault is gfx942/gfx90a) | 10+ (28f2418) and 11+/9- (1e6d12c) | yes; evidence must come from a CDNA host |
| `hipDeviceSetLimit` through ctypes | no failure observed (upstream skips the limit on HIP) | 15+/1- (c073679) | yes |
| Gradient-energy kernel block size | no failure observed (grad/tests 107/0) | 24+ (e469394) | yes |
| (unknown) dftu/ucdft `rocblas_status_memory_error` | dft 8 failures; our port passes them | not identified | unknown |
| (unknown) df illegal-address origin, GHF/GKS assertions, gto/hessian hangs | df 131+16, df 5, gto 2 hangs, hessian hang and GPU wedge | not identified | unknown |

### State left
`head_sha` 5a87452, stage `porting`, lock released, every platform record unchanged; nothing pushed to the fork; no GitHub write. The W7800 at BDF 26:00.0 (HIP device 3 in this container) is wedged and needs a reset by someone with host access before any GPU work runs on it.

## Upstream conversation opened 2026-11-19

jeff filed https://github.com/pyscf/gpu4pyscf/issues/1054 ("ROCm port (#1042): test results on MI300X and Radeon PRO W7800, and fixes we can send"). It reports the two evaluation runs above, offers the six small fixes and the ECP kernels as pull requests, and asks whether upstream would take GPU libxc on HIP. Watch it for the answer before any GPU libxc work; pull requests wait for jeff.
## Rulings 2026-11-19 (jeff): rescope round scope

jeffdaily ruled on 2026-11-19, in the request that dispatched the porter round below:
1. The port is rescoped onto upstream's own AMD port (upstream PR 1042, on master): we drop our HIP infrastructure and adopt theirs.
2. The first work is six small, independent fixes, each to become its own upstream pull request: (a) `ft_ao_scheme` on 64-wide wavefronts (cause A), (b) `eigh_std` batched/float32 inputs (cause B), (c) a separate hipSOLVER handle (cause C), (d) a static shared-memory reserve in the HIP `shm_size` (cause D), (e) Cholesky failure detection from potrf's info (cause H), (f) the ROCm 10.1 `-mllvm -disable-machine-licm` workaround as its own easily declined commit (jeff is asking upstream whether they want it in the build).
3. After those: the low-shared-memory g-shell ECP derivative kernels.
4. HELD, not to be ported this round: GPU libxc on HIP (until upstream answers a question jeff is asking them), and the rocBLAS einsum call-site rewrite (in favour of a rocBLAS fix).

No upstream pull request of ours is open, so `moat-port` is private and the porter pushes it directly. jeff opens the conversation with upstream himself and approves every upstream-visible word; no GitHub write other than pushing the fork's branches.

## Porter 2026-11-19 (porter, linux-gfx942 MI300X, fork moat-port 5a87452 -> 7cbd3d2, pushed) -- rescope onto upstream's AMD port, six fixes

Took the lock (`set-state gpu4pyscf linux-gfx942 porting`). `HIP_VISIBLE_DEVICES=6` from the dispatcher (idle at start). TheRock ROCm SDK 10.1.0 (pip, no /opt/rocm), AMD clang 24.0.0, cmake 3.28.3 (/usr/bin, first on PATH, because pip's build isolation breaks the venv's cmake shim). Job venv: numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, MCFun 0.2.6, pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0 (the evaluation's set).

### Step 1: fork brought to upstream
- Fork mirror `master` fast-forwarded 4c56c9f -> 61c2a1e (upstream tip; one new commit, #1051 MANIFEST.in), plain push of upstream's commit.
- `git merge --no-ff --no-commit upstream/master` into moat-port: 38 conflicted files (the same set as the trial). Resolved by taking upstream's tree entirely (`git read-tree --reset -u upstream/master`), which also removed everything of our old port that upstream's design replaces: `lib/cuda_to_hip.h`, `lib/cuda_to_hip_shfl.h`, our four `lib/hip_compat` shims (upstream ships its own files under the same names), our CMake HIP logic in lib/CMakeLists.txt and the 10 per-library CMakeLists, our README block, our cusolver/libxc/grouped-GEMM handling, the local einsum and its call-site rewrites, the gfx12 complex-GEMM split, and `lib/ecp/ecp_type2_lowmem.cu`. Merge commit **a8b4c30e** ("Merge upstream master; adopt upstream's AMD GPU support"), parents 5a87452 and 61c2a1e.
- Result: `git diff 61c2a1e a8b4c30e --stat` is **empty**. The merged tree is upstream master's tree exactly; no file differs.

### What was dropped, and where each piece went (inventory of 10dcea3..5a87452, 156 files, checked with git show/grep against upstream 61c2a1e)

Categories: REPLACED by upstream's design; FIX in this round; HELD by jeff; NEXT round; DROPPED (not in upstream, not held), for jeff to decide later.

| what | our commits | where it went |
|---|---|---|
| Compat header, hip_compat shims, popcount-width shuffle shim | 8cb88067, 899ec268, dc45713 | REPLACED: hip_compat/gpu_runtime.h (force-included, lib/CMakeLists.txt:161) and warp_size.h; same four shim files |
| CMake HIP block (HIP language, .cu retag, -fgpu-rdc, -Wno-register, arch, CUTLASS off) and the per-library CMakeLists | 8cb88067, cdd8b8b0, 45d80530, 13e3500f, dc45713 | REPLACED: lib/CMakeLists.txt:26-69, 152-217, 229-233 (`gpu4pyscf_configure_gpu_target`) |
| README ROCm block | 066e91ee and later | REPLACED: README "Building for AMD GPUs (ROCm)" |
| `sharedMemPerBlockOptin` fallback, hipSOLVER library and enums, CUTLASS grouped GEMM fallback, vec_dot, multigrid_v3 RawKernels, get_smid, double9 initializers, the wave64 shuffle/reduction fixes in ecp, gvhf-rys, gvhf-md contract_int3c2e, pbc, solvent, multigrid_v2 | 8cb88067, cdd8b8b0, 45d80530, dc45713 | REPLACED: upstream has an equivalent in each file (checked line by line) |
| multigrid_v2 BlockScan sync | 51f6cf0c | REPLACED: upstream 93a6a434 (#1009, jeff's), identical |
| Gradient-energy kernel block size | e469394 | REPLACED: upstream 5fde9813 (#1024) reads `blockDim.x` in every kernel `adjust_threads` doubles (gvhf-rys/unrolled_kernels.cuh:51). Upstream gfx942: grad 107/0, hessian 93/0 |
| Building solvent, sem, multigrid | dc45713 | REPLACED: upstream builds all 12 libraries |
| ft_ao nGv_per_block | (none: our ft_ao.cuh kept WARP_SIZE 32) | FIX (a) |
| Own hipSOLVER handle | 8cb88067 | FIX (c) |
| shm_size static-LDS reserve | 45d80530 | FIX (d) |
| -mllvm -disable-machine-licm | 28f24186, 13e3500f, 5c603116, 1e6d12cb | FIX (f) |
| GPU libxc with its HIP backend | 4a903095 | HELD (jeff) |
| Local einsum for rocBLAS batched gemv, call-site rewrites | 3982189a, 3e008817, 5c1f9180, fae6a227, b7c39b6e, fb95c20e | HELD (jeff): rocBLAS fix preferred |
| gfx12 complex-GEMM split | e1b8041b, 5a87452f | HELD with the einsum helper it needs |
| Low-LDS g-shell ECP derivative kernels | c8c9acc3 | NEXT round (ruling 3) |

DROPPED, not in upstream and not held (jeff to decide later):

| what | our commit | upstream state | evidence status |
|---|---|---|---|
| `hipDeviceSetLimit(hipLimitStackSize, 128)` through ctypes in `release_gpu_stack` | c073679 | lib/cupy_helper.py:60-66 returns early on HIP, so the stack trim is skipped (called from dft/numint.py 567/727/1012; not libxc-specific) | No failure observed with upstream's skip (gfx942 eval: dft 133/3 with other causes, grad 107/0, hessian 93/0). Ours fixed CuPy-ROCm's `deviceSetLimit` stub raising hipErrorUnknown, which upstream avoids by skipping. The memory benefit of the trim on HIP was never measured. |
| 64-bit wave64 lane mask in the J-engine | 45d80530 (gvhf-md/md_contract_j.cu) | md_contract_j.cu:101 and :431 keep `unsigned int` shifted by `group_id*threadsx` (shift reaches 32..63 on wave64, undefined behaviour) | No failure observed. Inert in practice but not by construction (corrected by the 2026-11-19 review): the mask feeds `__shfl_down_sync` (md_contract_j.cu:335, :677, :717-718, :776-779) and HIP's `__hip_check_mask` loop, which is not compiled out under NDEBUG; it is harmless only because the optimizer deletes that loop (no `v_readfirstlane_b32` in md_j_1dm_kernel or md_j_4dm_kernel on gfx942). The 32..63-bit shift on wave64 remains undefined behaviour upstream. Ours needed the fix because our shim took the width from popcount(mask). Found in LLVM IR (poison shl) by the 2026-10-29 review. |
| `-ffp-contract=on` | 8cb88067 | absent (clang HIP default) | Rationale only; no failing run recorded. RHF water matches CPU to 1e-11 without it. |
| hiprtc preamble for the `indexed_scale` RawKernel (hip_complex aliases) | dc45713 (pbc/df/grad/rhf.py, `kernel_source` in cupy_helper.py) | pbc/df/grad/rhf.py:922-923 still `#include <cuComplex.h>` with no HIP handling | Not exercised by the 2026-11-19 evaluations (PBC DF gradients failed earlier at cause A). **Measured in this round's full run: it does not compile (`'cuComplex.h' file not found`), 47 tests fail** (Step 3). Now an observed failure; a candidate seventh pull request for jeff. |
| "rocBLAS trsm workaround" | none in code | n/a | There never was a code change: dc45713 only classified three tolerance misses in its body (rocm-libraries#16268). Nothing to port. The owed PR-text correction about it lapses with the old commit. |

### Step 2: six commits on top of the merge, each cherry-picks cleanly onto upstream master alone
Checked by `git cherry-pick --no-commit <sha>` of each onto a detached 61c2a1e worktree: all six clean. `python3 utils/jargon.py --port gpu4pyscf`: clean. `git diff 61c2a1e 7cbd3d2 --stat`: 7 files, +51/-44.

| fix | commit | files | targeted test result on this GPU |
|---|---|---|---|
| (a) ft_aopair_kernel Gv tile 32 on wave64 | 6a0f3f24 | lib/pbc/ft_ao.cu, pbc/df/ft_ao.py | test_pbc_ft_ao + test_pbc_aft: 48 passed / 1 skipped / 1 failed (test_ft_ao_strain_deriv 3.77e-8 vs 3e-8, does not use ft_aopair; known margin) |
| (b) eigh_std falls back for ndim > 2 and non-f64/c128 | 7998a680 | lib/cusolver.py | 57 passed / 1 skipped / 2 failed over the cause-B files (test_sad_guess_rhf_pcm: cause C, fixed by (c); test_krylov_eigenvalue: see below) |
| (c) eigh (sygvd/hegvd) on a dedicated hipSOLVER handle on HIP | eac332be | lib/cusolver.py | standalone: `cupy.linalg.solve` n=10..1000 after a 10x10 `cusolver.eigh` all fail before (rocblas_status_memory_error), all pass after. Cause-C files: 71 passed / 1 skipped / 2 failed (test_get_rho_{uhf,kuhf}_built: upstream's deliberate multigrid skip on HIP) |
| (d) `shm_size -= 1024` on HIP | 3bb435b2 | __config__.py | cc + mp + test_ecp before: 15 failed / 20 passed (cc 3, test_mp2.py 7 with fill_int4c2e, ECP 4); after (with test_scf_jk): 58 passed / 8 skipped / 1 failed (cause H) |
| (e) j2c Cholesky failure from potrf info | fa3c484b | mp/dfmp2_addons.py, pbc/df/rsdf_builder.py | mp + test_rsdf_builder + test_pbc_df: 73 passed / 5 skipped |
| (f) -mllvm -disable-machine-licm (option HIP_DISABLE_MACHINE_LICM, default ON) | 7cbd3d2f | lib/CMakeLists.txt | verbose build: flag once on 100/100 HIP compile lines and 12/12 --hip-link lines (CMAKE_HIP_FLAGS only; link rule reuses it). RHF water vs CPU: sto-3g 3.6e-12, def2-svp 9.7e-12, cc-pvtz 2.8e-11 |

Details worth keeping:
- **(a) is a device-side fix too.** Upstream's ft_aopair_kernel had `nGv_per_block = WARP_SIZE` (64 on CDNA via warp_size.h) with `WARPS` fixed at 8 and THREADS 256, so on wave64 only 4 groups exist while `nsp_per_block = WARPS / gout_stride` assumes 8, and `img_counts[4..7]` are read unwritten. A host-only change (nsp_max) would have exposed that. The kernel now uses `THREADS / WARPS` (32) on every GPU, ft_ao_scheme defaults to 32, and `PBC_warp_size()` (no other user) is removed. NVIDIA unchanged (WARP_SIZE was 32).
- **(b) test_krylov_eigenvalue is a margin, not the eigensolver.** Hidden behind cause B before. Double-precision Krylov eigenvectors miss the reference by 1.336e-5 against places=5. The same 1.3359e-5 results when the subspace solver is numpy.linalg.eigh, cupy.linalg.eigh or syevd (`agent_space/gpu4pyscf/krylov_sub.py`), and the syevj reference agrees with numpy to 4.6e-12. So it is the solver's conv_tol=1e-8 on this random matrix (CuPy-ROCm's RNG gives a different matrix from CUDA's).
- **(c)** Upstream's syevd already had its own handle (`_syevd_handle`, with a comment describing exactly this problem); its sygvd `eigh` did not. Renamed to `_dn_handle`. CUDA keeps CuPy's handle.
- **(d)** Static LDS of the kernels sized from shm_size on gfx942 (from the code objects' `.group_segment_fixed_size`): int4c2e_kernel 96 B, rys_jk/rys_k 104 B; the request that failed was 65496 dynamic. Side effect: shm_size 64512 < 65536 makes the five test_ecp.py derivative tests skip on HIP ("Not enough shared memory") instead of 4 failing. The ECP round (ruling 3) will need to relax that skip as c8c9acc did.
- **(d) commit-message correction owed at PR preparation:** the 3bb435b2 body says "8 DF-MP2 failures"; the measured 8 are in mp/tests/test_mp2.py (conventional MP2 ERIs through fill_int4c2e), not DF-MP2. The commit was not amended (no amend rule); fix the wording when it is cherry-picked onto its PR branch.
- **(e)** `cupy.linalg.cholesky(diag(4,-1e-5,1))` on this GPU returns diag(2,-1e-5,1), no NaN; `lib.cusolver.cholesky` raises LinAlgError. Complex 50x50 Hermitian: the two factors agree exactly. The mp test passed in one run before (e) and failed in another; it was not investigated further, since (e) makes it pass deterministically.
- **(f) versions:** needed with ROCm 10.1 only (ROCm/llvm-project release/therock-10.1 = d6f6cb69). Fixed by LLVM 8c6e07731faf, which release/therock-10.2, the 10.3 branch and amd-staging contain (branch ancestry plus a static check with d6f6cb69 + that cherry-pick; no ROCm 10.2 runtime run; claude-shared plan therock-10-1-machinelicm-vgpr-clobber-reduce.md). Not seen on gfx1100. CMake cannot tell 10.1 from 10.2 (both clang 24.0.0), hence the unconditional default with an option to turn it off.

### Step 3: upstream's CI test selection at the new head (7cbd3d2) on this GPU
Build: upstream's procedure, `USE_HIP=1 GPU_ARCHITECTURES=gfx942 CMAKE_BUILD_ARGS="--parallel 56" python setup.py build_py` from a clean `build/` (no extra configure args; the flag now comes from fix (f)), wrapped in `utils/timeit.sh gpu4pyscf compile`: exit 0, 12 libraries, `--offload-arch=gfx942` only. Run: the evaluation's runner (per test directory, 41 directories, `python -m pytest <dir> -p no:cpp -p no:cacheprovider -n 4 --dist loadfile -m 'not slow and not benchmark and not special' -k 'not _high_cost' -q -rfEs --tb=short --timeout 1800 --junitxml`, `OMP_NUM_THREADS=2`, `PYTHONPATH=<src>`, `LD_LIBRARY_PATH=$R/lib`), wrapped in `utils/timeit.sh gpu4pyscf test`. Wall 1610 s. Counts from the junit files. Same 2363 tests as the evaluation's run (upstream's tree differs only by MANIFEST.in).

**7cbd3d2: 2171 passed / 83 failed / 109 skipped / 0 errors**, against the evaluation's **1747 / 460 / 104 / 52** (upstream 4c56c9f, flag build). No hang, no follow-on HIP error.

| directory | eval 4c56c9f (flag build) | head 7cbd3d2 |
|---|---|---|
| cc | 0/3/0/0 | 3/0/0/0 |
| df/hessian | 24/0/0/0 | 24/0/0/0 |
| df | 170/50/2/1 | 218/3/2/0 |
| dft | 133/3/9/0 | 135/1/9/0 |
| dispersion, fci, geomopt, grad, gw, hessian, lib, mcscf, nac | unchanged | unchanged (17, 5, 0/0/5, 107, 12, 93/0/1, 71/0/5, 8, 41/0/1) |
| gto | 74/4/0/0 | 73/0/5/0 (the 5 ECP derivative tests skip, fix (d)) |
| md | 46/4/0/0 | 50/0/0/0 |
| mp | 16/8/0/0 | 24/0/0/0 |
| pbc/df | 25/113/6/4 | 121/21/6/0 |
| pbc/dft | 134/48/38/0 | 176/6/38/0 |
| pbc/grad | 116/78/2/0 | 163/31/2/0 |
| pbc/gw | 0/0/0/21 | 21/0/0/0 |
| pbc/properties/berry | 7/3/2/0 | 10/0/2/0 |
| pbc/scf | 74/83/2/13 | 154/16/2/0 |
| pbc/x2c | 5/2/0/0 | 6/1/0/0 |
| properties | 14/6/5/0 | 20/0/5/0 |
| scf | 155/44/14/13 | 211/1/14/0 |
| tdscf | 122/10/0/0 | 130/2/0/0 |
| x2c | 18/1/1/0 | 18/1/1/0 |
| pbc/gto, pbc/gto/pseudo, pbc/hessian, pbc/lib, pbc/tools, pop, qmmm, qmmm/pbc, sem/*, solvent, tests | unchanged | unchanged |
| **total** | **1747/460/104/52** | **2171/83/109/0** |

All 83 failing tests also failed in the evaluation's run (no newly failing test name). Classified from the `--tb=short` tracebacks:

| class | tests | what |
|---|---|---|
| **New cause, from dropped work: hiprtc cannot compile the `indexed_scale` RawKernel** | 47 | `HIPRTC_ERROR_COMPILATION: 'cuComplex.h' file not found`, from pbc/df/grad/rhf.py:922-923 (`#include <cuComplex.h>` in a CuPy RawKernel; hiprtc has no such header). All PBC GDF gradient, stress and hcore-derivative tests (pbc/df 20: test_pbc_df_derivatives 17, test_pbc_hcore_derivatives 3; pbc/grad 26; pbc/scf 1; pbc/grad test_pbc_grad_{krhf,kuhf,krks,kuks,rks}, the GDF stress tests; pbc/scf test_pbc_gdm_krhf_gamma). Hidden behind cause A before. Our old port fixed this (dc45713, a hiprtc preamble through `cupy_helper.kernel_source`); it is in the DROPPED list above and was **not carried**, per the request. It is now an observed failure, so it is a candidate for a seventh small pull request, for jeff to decide. |
| Held work: GPU libxc (the CPU XC fallback hands collinear rho to PySCF NumInt2C) | 7 | cause G, unchanged: pbc/dft test_pbc_gks/kgks (5), pbc/scf test_pbc_scf_ghf gamma/kpoint_hf_conversion (2). A small fix to upstream's fallback (not GPU libxc) would likely also fix them; not tried. |
| Environment: d-aug-cc-pvdz missing from PySCF 2.14 | 3 | cause I (df test_general_contraction, scf test_rhf_df_against_qchem, tdscf test_rtda_ris_diffuse) |
| Upstream's own HIP design choices fail its tests | 5 | pbc/scf test_get_rho_{rhf,krhf,uhf,kuhf}_built (multigrid not selected on HIP), pbc/x2c test_to_cpu |
| Individual failures already listed by the evaluation (margins, noise floor, unresolved PBC) | 13 | df test_j_energy_per_atom 3.86e-12 vs 1e-12 and test_jk_energy_per_atom 3.17e-10 vs 3e-10; dft test_mcol_gks_mgga (noise floor); pbc/df test_ft_ao_strain_deriv 3.77e-8; x2c test_sfx2c1e_cart 6.0e-11; pbc/scf test_pbc_gdm_krks_uniform_grid 2.7e-9; pbc/dft test_multigrid_v3 test_scf_2d_against_fft 5.4e-7; pbc/grad test_multigrid_image_boundary_strain_deriv 0.0717; slabdipole test_automatic_cut_and_scanner and test_scf_finite_difference; slabgate test_fractional_scf_finite_difference; pbc/scf ghf test_gamma/kpoint_scf_properties[gdf] |
| Newly reached, previously hidden behind A/B/C; not caused by this round | 8 | **pbc/scf test_pbc_soscf** test_nr_krhf, nr_kuhf, nr_krks_lda, nr_krks_rsh, nr_kuks_lda: the GPU energy equals the GPU reference SCF (first assert passes) but misses the hard-coded value by about 1.0e-8 at 8 places. CPU PySCF 2.14 gives the same energy as the GPU for test_nr_krhf's KRHF (GPU-CPU 6.8e-11; both 1.05e-8 from the hard-coded -10.293741125853439, `agent_space/gpu4pyscf/soscf_cpu.py`), so the reference value does not match this PySCF, not a GPU defect. **pbc/scf test_pbc_gdm_kuhf** 2.5e-8 vs 1e-10 and **pbc/grad test_pbc_grad_krks test_sr_rsh_grad** 2.5e-6 vs 2e-6: not root-caused. **tdscf test_krylov_eigenvalue** 1.34e-5 vs places=5: solver convergence, independent of the eigensolver (fix (b) notes). |
| **total** | **83** | |

The 47 in the hiprtc row are exactly the tests whose traceback ends in `CompileException`/`HIPRTC_ERROR_COMPILATION`.

Relative to the evaluation's causes: A (288), B (59), C (40), D (13), H (2), the follow-on errors F (9) and the 72 rerun-passes Y are all gone. E (4 ECP derivative failures) became 5 skips. G (7) and I (2, now 3 counted in this run) remain.

**Tests that pass only because of fix (f).** A second build of the same head with `-DHIP_DISABLE_MACHINE_LICM=OFF` (git worktree in agent_space, no flag on any compile or link line) was used to check:
- RHF water (`agent_space/gpu4pyscf/rhf_water.py`): sto-3g 3.7e-12 from CPU; **def2-svp: `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` in `rys_k_kernel`, then the process hung** (killed at 150 s). With the flag: def2-svp 9.7e-12, cc-pvtz 2.8e-11.
- grad/tests without the flag (`--timeout 90 --timeout-method=thread`, otherwise the CI selection): 3 passed, 4 failed, then pytest-xdist stopped with an INTERNALERROR after replacing crashed workers. With the flag: 107/0.
- hessian/tests without the flag: 12 workers went down ("node down: Not properly terminated") within about 20 minutes and the run was stopped by hand. With the flag: 93/0/1.
- The GPU was healthy afterwards (`cupy.ones(1000).sum()` returns).
So, on gfx942 with ROCm 10.1, **every test that builds J/K with d shells through the Rys kernels passes only because of fix (f)**. That is most of the 2171 (all molecular SCF/DFT/gradient/Hessian/TDDFT tests with a polarized basis); the as-is evaluation could not finish df or scf for the same reason. The whole-tree no-flag count was not attempted: it hangs.

### CUDA no-regression compile
nvcc 12.8.93 (`/usr/local/cuda-12.8` on this host): `cmake -S gpu4pyscf/lib -B <b> -DCMAKE_CUDA_ARCHITECTURES=80 -DCUDAToolkit_ROOT=/usr/local/cuda-12.8 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc -DCMAKE_BUILD_TYPE=Release -DBUILD_LIBXC=OFF -DBUILD_CUTLASS=OFF` on the head tree: configure exit 0 (`USE_HIP:BOOL=OFF`); `cmake --build <b> --target pbc`: exit 0, ft_ao.cu (the only changed CUDA source) compiled and the library linked. The other changes are Python behind `cupy.cuda.runtime.is_hip`, CMake inside `if(USE_HIP)`, or backend-neutral Python (fix (e)).

### Owed / next
- Seventh candidate for jeff (not carried, per the request): the hiprtc `cuComplex.h` include in pbc/df/grad/rhf.py `indexed_scale` (47 tests on gfx942).
- Next round per ruling 3: the low-LDS g-shell ECP derivative kernels (c8c9acc on our old branch: ecp_type2_lowmem.cu, nr_ecp_driver.cu selection, and relaxing test_ecp.py's `shm_size < 64*1024` skip on HIP, which fix (d) now trips).
- 3bb435b2 message wording ("8 DF-MP2 failures" should read "7 failures in mp/tests/test_mp2.py") to fix at cherry-pick time.
- Wave32 (gfx1100/gfx1201) and gfx90a have not run this head; the reviewer and validators will.

## Review 2026-11-19 (reviewer, linux-gfx942, fork moat-port @ 7cbd3d2 vs upstream/master 61c2a1e) -- CHANGES REQUESTED

Scope: `git diff 61c2a1e...7cbd3d2` (7 files, +51/-44), each of the six commits read as a standalone upstream PR, plus the porter's 2026-11-19 classification and dropped inventory. The code is not at fault: every finding below is upstream-visible text (applied when each commit is cherry-picked onto its PR branch, since moat-port is not amended), a measurement the text relies on, or a correction to these notes. Cross-checked against the porter's junit files (agent_space/gpu4pyscf/res-head) and the evaluation's (fleet job upstream-eval-prompt, up/res-licm and up/res-licm-tb).

### Commit text and test plans (fix when cherry-picking each onto its PR branch)
1. **6a0f3f24 Test Plan, "before this change every test below fails at `assert np.all(nsp_max > 0)`", is not true.** Evaluation run (upstream 4c56c9f, flag build), test_pbc_ft_ao.py + test_pbc_aft.py: 43 of the 50 fail at that assert, 6 pass, 1 is skipped, and test_ft_ao_strain_deriv fails on its 3e-8 bound (which the body itself says two lines later). Say "43 of these 50 tests fail at ...".
2. **eac332be Test Plan "After: 71 passed, 1 skipped, 2 failed" was measured with 6a0f3f24 and 7998a680 underneath, so it does not hold for the PR it describes (upstream master plus this commit alone).** On upstream master the listed files also fail at cause B (4 tests, AssertionError in syevd: test_init_guess.py test_sad_guess_uhf, test_sad_guess_uks, test_sad_hf_guess_uks, and test_df_jk.py test_ghf_get_jk_real) and cause A (3 tests in test_pbc_scf_uhf.py: test_density_fit, test_rsjk, test_rsjk_with_df), per the evaluation's --tb=short rerun. Re-run the command on a 61c2a1e + eac332be tree (a worktree, `git cherry-pick --no-commit`) and put those counts in the body, or narrow the command to the tests the handle fixes.
3. **fa3c484b Test Plan "After: 73 passed, 5 skipped" has the same problem, larger.** Alone on upstream master, test_pbc_df.py and test_rsdf_builder.py still carry the cause-A ft_ao_scheme assert (about 45 in the evaluation's --tb=short rerun of these two files, e.g. test_rsdf_builder test_kpts and test_pbc_df test_jk) and mp/tests/test_mp2.py the cause-D fill_int4c2e failures (7 to 8). Either narrow the command to the two tests the commit fixes (`mp/tests/test_dfmp2_utilities.py::...::test_get_j2c_decomp_linear_dependency` and `pbc/df/tests/test_rsdf_builder.py::...::test_decompose_j2c_linear_dependency`) or re-measure on 61c2a1e + fa3c484b.
4. **fa3c484b body states as deterministic something these notes contradict.** "rocSOLVER's potrf stops at the first non-positive pivot and leaves the rest of the matrix as it was, so on ROCm no NaN appears": the porter's own record (Details, (e)) is that test_get_j2c_decomp_linear_dependency passed in one run before the change and failed in another, i.e. the NaN test sometimes did fire. Say the factor "need not contain NaN" (the diag(4, -1e-5, 1) example stands), and do not present the "Before" failure of the mp test as reproducible every run.
5. **The owed 3bb435b2 correction is incomplete.** "DF-MP2" appears twice in that body: in the Test Plan ("8 DF-MP2 failures", already recorded) and in the first paragraph ("which breaks the CCSD and DF-MP2 integral setup"). RYS_fill_int4c2e is called only from scf/int4c2e.py (used by mp/mp2.py, conventional MP2) and cc/ccsd_incore.py, so no DF-MP2 path reaches it; fix both places ("CCSD and MP2 integral setup").
6. **7998a680 body: "which the next change (a separate hipSOLVER handle) addresses".** As one of six independent PRs there is no "next change"; name it as a separate change (and link its PR once open).
7. **7cbd3d2f turns machine LICM off for every HIP kernel by default, including on toolchains and GPUs that do not need it (ROCm 10.2+, gfx1100), and its runtime cost was never measured.** The body and these notes give only correctness evidence. The cost is what a maintainer weighs against keeping a compiler workaround in the build. Measure it on gfx942 with the two builds the porter already made (flag and `-DHIP_DISABLE_MACHINE_LICM=OFF`) on work that runs correctly without the flag (for example RHF/DFT water with sto-3g or 6-31g, which do not hit the d-shell fault, and an ft_ao/DF build), record the numbers here, and state the result in the body.

### Notes corrections
8. **Classification table, hiprtc row: "pbc/df test_pbc_df_derivatives 15, test_pbc_hcore_derivatives 3" should read 17 and 3.** From res-head: 20 hiprtc failures in pbc/df (17 + 3), 26 in pbc/grad, 1 in pbc/scf (test_pbc_gdm), total 47. The 47 total, the 83 total and "no newly failing test name" (83 of 83 also fail in the evaluation's 512) all check out.
9. **Dropped inventory, J-engine lane mask: "the mask feeds only asserts compiled out under NDEBUG" is wrong.** In md_contract_j.cu the mask (lines 101 and 431) is passed to `__shfl_down_sync` at :335, :677, :717-718 and :776-779, and HIP's `__shfl_down_sync` runs `__hip_check_mask(mask)` (amd_warp_sync_functions.h:132-147 in this SDK), a waterfall loop over `__hip_readfirstlane(MASK)` and `__ballot` that is not under NDEBUG; only its two `__hip_assert`s are. It is inert in the validated build because the optimizer deletes that side-effect-free loop: the gfx942 code objects of md_j_1dm_kernel and md_j_4dm_kernel contain no `v_readfirstlane_b32` (checked with llvm-objdump on libgvhf_md.so at 7cbd3d2). Record it as "inert because the mask's only consumer, HIP's mask check loop, is optimized away in this build; the shift by 32..63 on wave64 remains undefined behaviour in upstream".

Checked and not findings (recorded so the next reviewer does not redo them): each commit cherry-picks cleanly onto 61c2a1e (`git merge-tree --write-tree --merge-base=<c>^ 61c2a1e <c>`); jargon clean; commit gate clean (titles 58-67 chars, "Authored with Claude." prose, no trailer, fenced Test Plans); ft_aopair_kernel has no cross-lane operation other than the 8-lane img_counts reduction, and THREADS/WARPS = 32 matches ft_ao.py's THREADS // nGv_per_block = 8; no remaining user of PBC_warp_size, `ft_ao.WARP_SIZE` or `_syevd_handle`; lib.cusolver.cholesky zeroes the upper triangle and matches cupy.linalg.cholesky's layout for the C-contiguous inputs both call sites pass; the HIP shm_size reserve doubles up with the existing `SHM_SIZE = shm_size - 1024` in scf/jk.py:53, scf/j_engine.py:42 and pbc/dft/multigrid.py:65, which matches CUDA's opt-in path (global 2048 plus the same per-module 1024), so it is consistent rather than a defect.

## Porter 2026-11-19 (porter, linux-gfx942 MI300X, fork moat-port @ 7cbd3d2, unchanged) -- answers to the 2026-11-19 review

Took the lock again (`set-state ... porting`). The review found no code defect; every finding is commit text, a missing measurement, or notes. moat-port is not amended or rewritten (jeff's no-amend rule), so its head stays at 7cbd3d2 and the commit bodies there stay as they are. The corrected text below is what each commit carries when it is cherry-picked onto its own pull-request branch; it supersedes the moat-port body. Each Test Plan number below was measured **standalone**: upstream master 61c2a1e plus that one commit only, on this GPU, with the CI marker selection (`-n 4 --dist loadfile -m 'not slow and not benchmark and not special' -k 'not _high_cost'`). Trees: a 61c2a1e worktree built with `CMAKE_CONFIGURE_ARGS=-DCMAKE_HIP_FLAGS=-mllvm=-disable-machine-licm` (so d-shell tests do not hang; the flag is commit (f)'s subject, so a Test Plan that depends on it says so), one 61c2a1e + 6a0f3f24 tree built the same way, and the Python-only commits applied with `git cherry-pick -n` onto a 61c2a1e worktree carrying the upstream libraries. Scripts: `agent_space/gpu4pyscf/sa_run.sh`, logs `sa-*.log`.

### Standalone measurements (findings 1, 2, 3)
| commit | command (files) | upstream 61c2a1e | + this commit only |
|---|---|---|---|
| 6a0f3f24 (a) | test_pbc_ft_ao.py, test_pbc_aft.py | 10 passed, 47 failed (46 at `assert np.all(nsp_max > 0)`, 1 = test_ft_ao_strain_deriv tolerance), 1 skipped | 48 passed, 1 failed (test_ft_ao_strain_deriv 3.77e-8 vs 3e-8), 1 skipped |
| 7998a680 (b) | the seven files of its Test Plan | 34 passed, 27 failed, 1 skipped | 57 passed, 2 failed (test_sad_guess_rhf_pcm: cause C; test_krylov_eigenvalue: convergence margin), 1 skipped |
| eac332be (c) | the ten files of its Test Plan | 46 passed, 22 failed, 5 errors, 1 skipped | 64 passed, 9 failed, 1 skipped. Remaining: cause B (test_sad_guess_uhf, _uks, test_sad_hf_guess_uks, test_df_jk test_ghf_get_jk_real), cause A (test_pbc_scf_uhf test_density_fit, test_rsjk, test_rsjk_with_df), upstream's multigrid choice (test_get_rho_uhf_built, _kuhf_built) |
| 3bb435b2 (d) | cc/tests, mp/tests, test_ecp.py, test_scf_jk.py | 49 passed, 15 failed (cc 3, test_mp2.py 7, test_ecp 4, and 1 subtest failure, cause H), 3 skipped | 58 passed, 1 failed (the cause-H subtest), 8 skipped |
| fa3c484b (e) | the two linear-dependency tests (`-k linear_dependency` on test_dfmp2_utilities.py, test_rsdf_builder.py) | 2 failed, 2 passed | 3 passed (the subtests counted together) |

Correction to the earlier porter section: "The mp test passed in one run before (e)" was wrong. In that run the failure was a `SUBFAILED` line (pytest-subtests), which my `^FAILED` filter did not show; test_get_j2c_decomp_linear_dependency failed in every run before (e). Finding 4's wording change is still taken: the body says the factor "need not contain NaN".

### LICM cost (finding 7)
Same head, flag build (projects/gpu4pyscf/src) against the `-DHIP_DISABLE_MACHINE_LICM=OFF` build (agent_space/gpu4pyscf/noflag), s/p-only 6-31G basis so both builds are correct, `OMP_NUM_THREADS=16`, idle GPU, script `agent_space/gpu4pyscf/licm_perf.py` (converged SCF, then 5 synchronized `get_jk` or `get_veff` calls, min and median; then a fresh SCF wall time):

| case | flag: get_jk/get_veff min | no flag | flag SCF | no-flag SCF |
|---|---|---|---|---|
| Inosine RHF direct (nao 195) | 66.5 ms | 68.6 ms | 1.50 s | 1.54 s |
| Inosine B3LYP DF | 102.2 ms | 101.4 ms | 2.25 s | 2.34 s |
| Tamoxifen RHF direct (nao 310) | 127.3 ms | 130.5 ms | 1.96 s | 2.01 s |
| Tamoxifen B3LYP DF | 189.0 ms | 187.6 ms | 2.84 s | 2.81 s |

Energies identical to 1e-10 between the builds. Direct J/K is 2-3% faster with the flag; DF Vxc within 1%. No cost found on gfx942. Not measured on wave32 or on ROCm 10.2+.

### Corrected commit messages for the pull-request branches
**(a) 6a0f3f24** title unchanged. Test Plan paragraph replaced by: "On an MI300X (gfx942), `pytest gpu4pyscf/pbc/df/tests/test_pbc_ft_ao.py gpu4pyscf/pbc/df/tests/test_pbc_aft.py -n 4 --dist loadfile -m 'not slow and not benchmark and not special' -k 'not _high_cost'`: before, 10 passed, 47 failed (46 at `assert np.all(nsp_max > 0)` in ft_ao_scheme), 1 skipped; after, 48 passed, 1 skipped, 1 failed (test_ft_ao_strain_deriv, 3.77e-8 against a 3e-8 bound, which does not use ft_aopair and fails the same way before). The same assert was behind 288 failures across gpu4pyscf/pbc on that GPU with the CI selection."
**(b) 7998a680** body sentence "which the next change (a separate hipSOLVER handle) addresses" becomes "a separate problem (CuPy's solver handle after a hipSOLVER call), addressed separately". Test Plan counts: before 34 passed, 27 failed, 1 skipped; after 57 passed, 2 failed, 1 skipped (as measured standalone).
**(c) eac332be** Test Plan counts: before 46 passed, 22 failed, 5 errors, 1 skipped; after 64 passed, 9 failed, 1 skipped, with the remaining 9 named as other, separately addressed problems (batched eigh inputs, the 64-wide ft_ao layout) or the multigrid selection on HIP. The standalone solve-after-eigh check stays as written.
**(d) 3bb435b2** paragraph 1: "which breaks the CCSD and DF-MP2 integral setup" becomes "which breaks the CCSD and MP2 integral setup (int4c2e is used by cc/ccsd_incore.py and, through scf/int4c2e.py, mp/mp2.py)". Test Plan: "Before: 49 passed, 15 failed (cc/tests 3, mp/tests/test_mp2.py 7 with "fill_int4c2e kernel for (pp|ps) failed", test_ecp.py 4), 3 skipped. After: 58 passed, 8 skipped, 1 failed (a test_dfmp2_utilities subtest, a separate Cholesky-failure detection problem on ROCm)." Add: "These runs used a build with -mllvm -disable-machine-licm, without which d-shell J/K faults with the ROCm 10.1 compiler on this GPU."
**(e) fa3c484b** body: "so on ROCm no NaN appears" becomes "so on ROCm the factor need not contain NaN". Test Plan becomes: "`pytest gpu4pyscf/mp/tests/test_dfmp2_utilities.py gpu4pyscf/pbc/df/tests/test_rsdf_builder.py -k linear_dependency`: before, test_get_j2c_decomp_linear_dependency (`assert 'cd' == 'eig'`) and test_decompose_j2c_linear_dependency[False] (`assert 'CD' == 'ED'`) fail; after, both pass."
**(f) 7cbd3d2f** add a paragraph: "Cost: on gfx942, with an s/p-only basis that runs correctly either way, direct J/K is 2-3% faster with the flag (Inosine 6-31G 66.5 vs 68.6 ms, Tamoxifen 127.3 vs 130.5 ms per get_jk) and DF Vxc is unchanged within 1%; not measured on other GPUs or newer ROCm."

All six bodies still need `utils/prose.py` and `jargon.py` on the final text when the branches are cut, and the pull requests themselves wait for jeff.

### Notes corrections (findings 8, 9)
Applied in place: the hiprtc row now reads pbc/df 20 (test_pbc_df_derivatives 17, test_pbc_hcore_derivatives 3), pbc/grad 26, pbc/scf 1; the J-engine mask row now says the mask feeds `__shfl_down_sync` and HIP's `__hip_check_mask` loop (not compiled out under NDEBUG; deleted by the optimizer on gfx942), and the wave64 shift remains undefined behaviour upstream.

## Review 2026-11-19 follow-up (reviewer, linux-gfx942, fork moat-port @ 7cbd3d2 unchanged; porter answers above) -- REVIEW PASSED

Verified:
- Findings 1-3: the standalone summary lines in agent_space/gpu4pyscf/sa-{a,b,c,d}-{before,after}.log match the porter's table exactly (a 10/47/1 -> 48/1/1; b 34/27/1 -> 57/2/1; c 46/22+5E/1 -> 64/9/1; d 49/15/3 -> 58/1/8). The remaining 9 in (c) are the 4 cause-B, 3 cause-A and 2 multigrid tests, as named. Pytest counts subtests in its failed totals, which is why (a) before (58 items) and after (50) do not add up to the same total; the numbers are pytest's own summary lines and reproduce as written.
- (e): sa-e-*.log contain no results (sa_run.sh appends its own `-k 'not _high_cost'` after the caller's `-k linear_dependency`, so nothing of interest ran there). I reran it myself on copies of the 61c2a1e tree (agent_space/review-e/{before,after}, after = fa3c484b applied with patch), `pytest gpu4pyscf/mp/tests/test_dfmp2_utilities.py gpu4pyscf/pbc/df/tests/test_rsdf_builder.py -k linear_dependency`, HIP_VISIBLE_DEVICES=6: before "2 failed, 2 passed" (SUBFAILED test_get_j2c_decomp_linear_dependency `'cd' == 'eig'`, FAILED test_decompose_j2c_linear_dependency[False] `'CD' == 'ED'`), after "3 passed". The porter's (e) numbers and the SUBFAILED correction stand.
- Finding 7: licm_perf.py measures what the table says (converged SCF, 5 synchronized get_jk/get_veff, fresh SCF wall time; s/p 6-31G so both builds are correct). Accepted as stated, including its limits (gfx942 and ROCm 10.1 only).
- Findings 8 and 9: applied in place (classification row and dropped-inventory row read correctly now).

Recording the corrected messages in notes rather than rewriting moat-port resolves findings 1-6: moat-port is not amended, and each commit reaches upstream only through its own cherry-picked branch, which is where the corrected body is applied and where a person approves it on the fork review PR. Owed at that step, in addition to the porter's list:
- The standalone runs for (a), (b) and (c) also used builds carrying `-mllvm -disable-machine-licm`; (b) and (c) include d-shell molecular tests that hang without it on ROCm 10.1. Add the same sentence the porter wrote for (d) to the (a), (b) and (c) Test Plans.
- The earlier "Owed / next" line in the porter's rescope section still says "8 failures in mp/tests/test_mp2.py"; the corrected (d) text (7) supersedes it.
- Run `jargon.py` and `prose.py` on each final body, and the commit gate on each branch.

## Pull request preparation for issue 1054 (2026-11-19, fleet job, linux-gfx942 MI300X, upstream master 61c2a1e)

Requested by jeff: one pull request per item of the Tracking checklist in https://github.com/pyscf/gpu4pyscf/issues/1054, each cut from upstream's current master and tested alone. This round changed no stage, lock, head or platform record and did not touch `moat-port` (still 7cbd3d2f after the push). The only GitHub write was pushing the six `pr-1054-*` branches to AMD-Ecosystem/gpu4pyscf. No pull request was opened and nothing was posted on the issue: jeff opens each pull request himself after reading the drafts below. GPU work ran under `ulimit -c 0` on the dispatcher's `HIP_VISIBLE_DEVICES=0`. Scratch was under the fleet job directory (`w/`, `res/`, `agent/`), not durable.

### Inputs checked
- Fork `moat-port` at the start: merge a8b4c30e then 6a0f3f24, 7998a680, eac332be, 3bb435b2, fa3c484b, 7cbd3d2f, exactly the list in the request. The porter had not added or changed commits.
- Upstream master `61c2a1e4` (#1051) at the start and again just before the push (`git ls-remote`).
- Each commit cherry-picks cleanly onto 61c2a1e alone, and each pr branch's patch is identical to its moat-port commit (`git patch-id --stable`). The commits were then re-made on the pr branches with corrected messages (`git cherry-pick -n` + `git commit -F`, before the first push, tree unchanged).
- The 2026-11-19 review of 7cbd3d2 (section above, which landed while this round ran) was reconciled against the pushed messages: items 1, 2, 3, 5 and 6 are fixed in them (counts re-measured on each branch alone, "every test fails" corrected, "DF-MP2" corrected in both places, no "next change"). Item 4 (Cholesky "no NaN appears" stated as deterministic) was checked and holds on this host: `cupy.linalg.cholesky(diag(4,-1e-5,1))` gave `diag(2,-1e-5,1)` with no NaN in 20 of 20 calls, likewise a 50x50 and a 200x200 indefinite matrix, and test_get_j2c_decomp_linear_dependency failed 5 of 5 runs on master (the porter's single pass was not reproduced); the message was left as it is. Item 7 (LICM cost) was measured, see fix (f); the result is in the PR draft, not in the already pushed commit body.

### Environment
MI300X (gfx942:sramecc+:xnack-), TheRock ROCm SDK 10.1.0 pip (AMD clang 24.0.0 d6f6cb69, HIP 7.16), no /opt/rocm, cmake 3.28.3 from /usr/bin first on PATH. Job venv: numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, MCFun 0.2.6, pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0 (the evaluation's set).

### Builds
In-tree, upstream's setup.py path, one git worktree per tree, run in parallel: `USE_HIP=1 CMAKE_BUILD_ARGS=--verbose python setup.py build_py`, plus for the **flag build** `CMAKE_CONFIGURE_ARGS="-DCMAKE_HIP_FLAGS=-mllvm=-disable-machine-licm -DCMAKE_SHARED_LINKER_FLAGS=-mllvm=-disable-machine-licm"` (the evaluation's spelling). Trees: master as-is (no flag), master flag build, branches (a)-(e) flag build, branch (f) with no environment flag, and two local-only comparison trees (b+c together, and all six = moat-port). Every build exit 0 in 161-172 s, 12 libraries, 100 HIP compile lines and 12 `--hip-link` lines; `-disable-machine-licm` on 100/100 and 12/12 in every flag build and in branch (f), on 0 in master as-is.

### Test method, and why it differs from the evaluation's
The CI marker selection (`-m 'not slow and not benchmark and not special' -k 'not _high_cost'`, `OMP_NUM_THREADS=2`, `PYTHONPATH=<tree>`, `LD_LIBRARY_PATH=$R/lib`) with **one pytest process per test file** (`-p no:xdist`, four files at a time, `agent/run2.sh`). The first attempt used the evaluation's per-directory `-n 4 --dist loadfile` and gave counts that moved between runs of identical code (scf+dft: 32 failures on master, 39 on the ft-ao branch, which touches neither): an xdist worker that hits cause C keeps the broken rocBLAS handle for whatever file it gets next, so the failure set depends on how files are dealt to workers. With a process per file, cascades stay inside their file and the counts repeat (scf+dft 336/12/23/0 on master and on the ft-ao branch). Counts are passed/failed/skipped/errors from the junit files. Three test streams shared the GPU; the reruns quoted below ran alone.

Known noise in the sanity set: scf/tests/test_stability.py test_stability_rhf_unstable fails intermittently on unmodified master (3 runs of the file alone: 10/0, 10/0, 9/1), so a 335/13 against master's 336/12 that differs only by it is not a regression.

| tree | scf + dft (passed/failed/skipped/errors) | differs from master by (+ now passes, - now fails) |
|---|---|---|
| master, flag build | 336/12/23/0 | (12: dftu linear response x2, mcol_gks_mgga noise floor, d-aug basis, gdm_uks_spin_neq_0, SAD guess x4, int4c2e x3) |
| (a) ft-ao-wave64 | 336/12/23/0 | nothing |
| (b) eigh-std-fallback | 338/10/23/0 | +gdm_uks, +3 SAD UHF/UKS; -sad_guess_rks, -sad_guess_rks_vv10 (intermittent, see (b)) |
| (c) hipsolver-handle | 338/10/23/0 | +dftu x2, +sad_guess_rhf_pcm; -stability flake |
| (d) hip-shm-size | 338/10/23/0 | +int4c2e x3; -stability flake |
| (e) cholesky-info | 335/13/23/0 | -stability flake |
| (f) hip-machine-licm, no environment flag | 335/13/23/0 | -stability flake |
| b+c together (local only) | 342/6/23/0 | the 6: mcol noise floor, d-aug basis, int4c2e x3, stability flake |

### Found on the way (not in the six; for jeff)
- **The hiprtc `cuComplex.h` RawKernel (pbc/df/grad/rhf.py `indexed_scale`) is a real failure behind cause A**: with (a) alone, 39 tests in pbc/{df,grad,scf} fail with `HIPRTC_ERROR_COMPILATION ... 'cuComplex.h' file not found` (the porter counted 47 over the whole tree at 7cbd3d2). This is the seventh candidate the porter recorded; it is not in the issue's checklist.
- **k-point SOSCF energies miss their hard-coded 8-place references by about 1e-8** (pbc/scf test_pbc_soscf test_nr_krhf, nr_kuhf, nr_krks_lda, nr_krks_rsh, nr_kuks_lda), also with all six fixes applied (14/5/0/0); the porter showed CPU PySCF 2.14 gives the GPU's value, so the references do not match this PySCF. Cause C hid them before.
- **A failed hipSOLVER call on CuPy's handle can leave silently wrong results**, not only exceptions: test_df_jk.py test_ghf_get_jk_real gave a K matrix 1.44 off after test_jk_hermi0's rocblas_status_memory_error in the same process, and passes alone. This strengthens the case for (c).
- **Upstream's AI policy** (AI_POLICY.md, "Disclosure") asks a pull request to say which tool was used and briefly how. The requested closing sentence names no tool; the commit bodies say "Authored with Claude.", which names it. jeff may want to add the tool name to the sentence.
- Upstream has no pull request template; CONTRIBUTING.md asks for tests against PySCF and CUDA sm_70 compatibility; recent upstream titles carry no bracket prefix. The drafts keep the `[ROCm]` prefix on the five ROCm-specific changes per jeff's commit rule.

### CUDA impact, how it was checked
There is no nvcc on this host (the porter's host had nvcc 12.8 and built the `pbc` target at 7cbd3d2; see its section). pip's nvidia-cuda-nvcc wheels carry ptxas but no nvcc driver, so ft_ao.cu, the only CUDA source any of the six changes, was checked with the ROCm SDK's clang in CUDA mode against pip-installed CUDA 12.9 headers (`amdclang++ -x cuda --cuda-path=<pip cuda root> --cuda-gpu-arch=sm_70`): `-fsyntax-only` passes on master and on (a), and `--cuda-device-only -S -emit-llvm -O2` gives **byte-identical device LLVM IR** for master and (a) (this clang has no NVPTX backend, so no PTX). The removed `#include "../warp_size.h"` leaves nothing undefined on CUDA: ft_ao.cu no longer uses WARP_SIZE or the warp-size helper, and ft_ao.cuh keeps its own `WARP_SIZE 32` fallback.

### (a) ft_aopair_kernel Gv tile on 64-wide wavefronts (cause A)
- Branch `pr-1054-ft-ao-wave64`, tip **756fca851a8a6d0d16856b48c06ba2dd40e5dc69** (from moat-port 6a0f3f24). Stands alone: yes.
- Message changes: Test Plan rewritten (environment flag stated, counts measured on this branch alone, "every test fails" corrected per review item 1). Title and cause paragraphs unchanged.
- Tests: pbc/{df,dft,grad,gw,scf,properties} (all 53 test files) before **366/315/50/38**, 269 failures + 25 setup errors at `ft_ao.py:746 nsp_max` assert; after **595/111/50/13**, 0 at the assert. The 124 left: 58 rocblas_status_memory_error (C), 39 hiprtc cuComplex.h, 8 + 4 setup syevd assert (B), 7 NumInt2C (G), the rest the evaluation's individual margins and unresolved PBC tests. scf+dft 336/12/23/0 before and after.
- CUDA impact: touches code CUDA runs (lib/pbc/ft_ao.cu kernel, pbc/df/ft_ao.py default). WARP_SIZE was 32 on CUDA, so `THREADS / WARPS` = 32 is the same value; device LLVM IR for sm_70 is byte-identical before and after (clang CUDA mode, see above); the porter's nvcc 12.8 build of the `pbc` target at 7cbd3d2 passed. Not run on an NVIDIA GPU.

````markdown
Title: [ROCm] Keep ft_aopair_kernel's Gv tile at 32 on 64-wide wavefronts

On GCN/CDNA GPUs (64-wide wavefronts, e.g. MI300X), every periodic Fourier-transform call fails at `assert np.all(nsp_max > 0)` in `ft_ao_scheme` (pbc/df/ft_ao.py), for any basis. On an MI300X this is 269 failures and 25 setup errors across pbc/{df,dft,grad,gw,scf,properties}.

Cause: `ft_aopair_kernel` tiles its 256-thread block as `WARPS` (8) groups of `nGv_per_block` threads, and `nGv_per_block` was `WARP_SIZE`, which is 64 on these GPUs. The host side then gets `rem_threads = 256 // 64 = 4`, so the (3,4), (4,3) and (4,4) scheme entries (gout_stride 8) get `nsp_max = 0`. The device side does not match either: only 4 of the 8 groups exist, `nsp_per_block` is twice what the host sized shared memory for, and `img_counts[4..7]` are read unwritten. RDNA GPUs (32-wide) are not affected, which is why it did not show on gfx1151.

Change: the Gv group is `THREADS / WARPS` = 32 threads on every GPU (nothing in the kernel needs it to be a hardware wavefront), `ft_ao_scheme` defaults to 32 again, and the now unused `PBC_warp_size()` is removed. CUDA is unchanged: `WARP_SIZE` was already 32 there, and the CUDA device code for ft_ao.cu compiles to the same LLVM IR before and after (clang in CUDA mode, sm_70).

Test plan, MI300X (gfx942), ROCm 10.1.0, CuPy 14.2.0, PySCF 2.14.0, CI marker selection, one pytest process per test file, built with `-mllvm -disable-machine-licm` passed through `CMAKE_CONFIGURE_ARGS` (without it the ROCm 10.1 compiler miscompiles the Rys J/K kernels; see the separate pull request):

| tests | master | this branch |
|---|---|---|
| pbc/{df,dft,grad,gw,scf,properties} (passed/failed/skipped/errors) | 366/315/50/38 | 595/111/50/13 |
| of which at the nsp_max assert | 294 | 0 |
| scf, dft | 336/12/23/0 | 336/12/23/0 |

The remaining pbc failures have other causes (solver calls after a hipSOLVER call, batched `eigh_std` input, a RawKernel that includes cuComplex.h under hiprtc, the CPU XC fallback for GKS, tolerance misses).

Also run on a Radeon AI PRO R9700 (gfx1201, 32-wide wavefronts) with the same ROCm, packages, build and selection. There `WARP_SIZE` is already 32, so this change should do nothing, and it does nothing: the same pbc files give 591/115/50/13 on master and on this branch, with the same failing tests and the same values, none of them at the nsp_max assert.

Part of #1054.

This pull request was prepared with the help of an AI coding agent and was read and approved by a person before it was opened.
````

### (b) eigh_std batched and float32 inputs (cause B)
- Branch `pr-1054-eigh-std-fallback`, tip **2e2d8a5c1db34c6524cde692a50d6f1b8341db92** (from 7998a680). Applies and builds alone and fixes its 60 tests alone. **Decision for jeff: it should land after (c), or travel with it.** With (b) alone, tests that used to stop at the syevd assert get far enough to reach cause C: in one of three runs of scf/tests/test_init_guess.py, test_sad_guess_rks and test_sad_guess_rks_vv10 (which pass on master) then failed with wrong values (0.19 against 1e-7) after a rocblas_status_memory_error; in the other two only test_sad_guess_rhf_pcm (cause C, failing on master too) failed: 23/1/0/0 against master's 20/4/0/0. With b+c together (local tree, not pushed) test_init_guess.py passes in full and scf+dft is 342/6/23/0. Nothing in (b)'s code depends on (c); the dependency is through the test outcome only. The PR draft says this ordering.
- Message changes: "the next change (a separate hipSOLVER handle)" replaced (review item 6); Test Plan rewritten with this branch's counts.
- Tests: the 15 cause-B files (df test_df_ghf, test_df_jk, test_df_rhf_grad, test_df_tdrhf_nac_batch, test_df_tdrks_nac_batch, test_df_tdrks_ris_nac_batch; md test_fssh; pbc/df test_pbc_df_derivatives; properties test_eda, test_polarizability; scf test_gdm, test_init_guess; tdscf test_diffuse_orbital_tdscf, test_krylov, test_ris) before **52/83/3/4**, 60 at the syevd assert; after **105/30/3/4**, 0 at the assert. Left: 25 cause A (test_pbc_df_derivatives), 6 cause C, test_ghf_get_jk_real (follow-on of C, passes alone), d-aug basis, test_krylov_eigenvalue margin (1.336e-5 vs places=5). b+c together: 112/23/3/4 (A 25, basis, krylov). scf+dft 338/10/23/0.
- CUDA impact: none; the change is inside `if cupy.cuda.runtime.is_hip`.

````markdown
Title: [ROCm] Keep batched and float32 eigh_std inputs on cupy.linalg.eigh

On ROCm, batched density matrices (`df_jk.decompose_rdm1_svd`, used by the DF NAC, TDDFT-gradient and FSSH paths) and the single-precision Krylov subspace in tdscf/_krylov_tools.py fail with a bare `AssertionError` on any AMD GPU.

Cause: `eigh_std` sends every HIP input to the hipSOLVER `syevd`/`heevd` path, which asserts a 2-D float64 or complex128 matrix.

Change: only the inputs `syevd` takes go to `syevd`; batched and other-dtype inputs stay on `cupy.linalg.eigh`, as on CUDA. The square float64/complex128 fast path is unchanged, and so is CUDA (the change is inside the HIP branch).

Test plan, MI300X (gfx942), ROCm 10.1.0, CuPy 14.2.0, PySCF 2.14.0, CI marker selection, one pytest process per test file, built with `-mllvm -disable-machine-licm` passed through `CMAKE_CONFIGURE_ARGS` (see the separate pull request):

| tests | master | this branch |
|---|---|---|
| 15 files with batched or float32 eigh (df, md, pbc/df, properties, scf, tdscf) | 52/83/3/4 | 105/30/3/4 |
| of which at the syevd assert | 60 | 0 |
| scf, dft | 336/12/23/0 | 338/10/23/0 |

Most remaining failures are the separate `ft_ao_scheme` wave64 assert (25) and `rocblas_status_memory_error` after a hipSOLVER call on CuPy's handle (6). That second problem has its own pull request, and this one should go in after it: with this change alone, the SAD-guess UHF tests in test_init_guess.py get far enough to hit that error, and in one of three runs it then left test_sad_guess_rks and test_sad_guess_rks_vv10 failing. With both changes, test_init_guess.py passes in full. test_krylov_eigenvalue now runs and misses its eigenvector bound by 1.34e-5 against places=5; the miss is the same with numpy.linalg.eigh as the subspace solver.

Also run on a Radeon AI PRO R9700 (gfx1201, 32-wide wavefronts) with the same ROCm, packages, build and selection: the 15 files give 50/89/3/0 on master (61 at the syevd assert) and 112/27/3/0 on this branch (none at it). Most of the remaining failures there are the RawKernel that includes cuComplex.h (17, separate pull request) and `rocblas_status_memory_error` after a hipSOLVER call (6). The ordering above matters more on that GPU: in two of four runs of test_init_guess.py with this change alone, the process aborted or hung after that error, while with every change from #1054 applied the file passes in full.

Part of #1054.

This pull request was prepared with the help of an AI coding agent and was read and approved by a person before it was opened.
````

### (c) Own hipSOLVER handle for sygvd/hegvd (cause C)
- Branch `pr-1054-hipsolver-handle`, tip **3778b1226b6dd5f0d138efc0fa1ca167e3ef978f** (from eac332be). Stands alone: yes.
- Message changes: Test Plan rewritten with counts on this branch alone (review item 2) and a standalone reproducer, run here: master raises rocblas_status_memory_error, the branch prints ok.
- Tests: the 14 cause-C files (df test_df_jk; dft test_dftu; pbc/dft test_pbc_krkspu, test_pbc_kucdft, test_pbc_kukspu; pbc/grad test_pbc_grad_kucdft; pbc/scf test_pbc_scf_ghf, test_pbc_scf_smearing, test_pbc_scf_uhf, test_pbc_soscf; pbc/x2c test_pbc_x2c; properties test_eda; scf test_diffuse_orbital, test_init_guess) before **56/67/2/5**, 38 rocblas_status_memory_error + 9 hipErrorIllegalAddress follow-ons (test_init_guess.py aborted at exit in that run with a rocBLAS handle-destructor error, after writing its junit); after **96/32/2/0**, 0 rocblas errors. Left: 15 cause A, 5 cause B, 2 G, 2 multigrid-not-selected-on-HIP, 2 GDF GHF properties, 4 SOSCF 1e-8 references, PBC X2C to_cpu, d-aug basis. scf+dft 338/10/23/0.
- CUDA impact: none at run time; the CUDA branch of `eigh` is unchanged and the handle it creates at import (`_dn('Create')`) already existed upstream as `_syevd_handle`, only renamed.

````markdown
Title: [ROCm] Run the HIP sygvd/hegvd eigh on its own hipSOLVER handle

On ROCm, after any `lib.cusolver.eigh` call, CuPy's own solver routines (`cupy.linalg.solve`, `inv`) fail with `CUSOLVERError: rocblas_status_memory_error` whenever they need more workspace than the hipSOLVER call left. This breaks DFT+U linear response, CDFT, the TDDFT subspace inverse, k-point HF smearing and SOSCF, ALMO-EDA and the PCM SAD guess. A failed call can also leave wrong results in later calculations in the same process.

Cause: `eigh` passes CuPy's handle (`device.get_cusolver_handle()`, a rocBLAS handle) to `hipsolverDnDsygvd`/`Zhegvd`. The module already gives `syevd` a dedicated handle for this reason; `eigh` was not changed with it.

Change: on HIP, `eigh` uses that dedicated handle (renamed `_dn_handle`) with the current stream set on it. CUDA keeps CuPy's handle and is unchanged.

Test plan, MI300X (gfx942), ROCm 10.1.0, CuPy 14.2.0, PySCF 2.14.0, CI marker selection, one pytest process per test file, built with `-mllvm -disable-machine-licm` passed through `CMAKE_CONFIGURE_ARGS` (see the separate pull request):

```
python -c "import cupy; from gpu4pyscf.lib import cusolver; a = cupy.random.rand(10, 10); a = a + a.T; cusolver.eigh(a, cupy.eye(10)); [cupy.linalg.solve(cupy.eye(n) * 2, cupy.ones(n)) for n in (10, 50, 200, 1000)]; print('ok')"
```
master: `rocblas_status_memory_error`; this branch: `ok`.

| tests | master | this branch |
|---|---|---|
| 14 files with solver calls after eigh (df, dft, pbc/dft, pbc/grad, pbc/scf, pbc/x2c, properties, scf) | 56/67/2/5 | 96/32/2/0 |
| of which rocblas_status_memory_error | 38 (plus 9 follow-on hipErrorIllegalAddress) | 0 |
| scf, dft | 336/12/23/0 | 338/10/23/0 |

The remaining failures have other causes (the `ft_ao_scheme` wave64 assert, batched `eigh_std` input, the CPU XC fallback for GKS, the multigrid numint the HIP build does not select, k-point SOSCF energies 1e-8 from their 8-place references). The scf/dft difference is three fixed tests (DFT+U linear response x2, PCM SAD guess) and test_stability_rhf_unstable, which also fails intermittently on master (1 run in 3).

Also run on a Radeon AI PRO R9700 (gfx1201, 32-wide wavefronts) with the same ROCm, packages, build and selection: the reproducer fails on master and prints ok on this branch, and the 14 files give 58/65/2/5 on master (49 at `rocblas_status_memory_error`, 10 more follow-on `hipErrorIllegalAddress`) and 110/18/2/0 on this branch (none). test_init_guess.py gives 21 passed and 3 failed in each of four runs on this branch (the three are the batched `eigh_std` input); on master it gives 19 or 20 passed in three runs and 10 in the fourth, which ended in an illegal-address cascade.

Part of #1054.

This pull request was prepared with the help of an AI coding agent and was read and approved by a person before it was opened.
````

### (d) Static shared-memory reserve in the HIP shm_size (cause D)
- Branch `pr-1054-hip-shm-size`, tip **5be4ebdc7b5df1dd07f2bb2f318bc08c04572508** (from 3bb435b2). Stands alone: yes.
- Message changes: "DF-MP2" corrected to "conventional MP2 (fill_int4c2e)" in the first paragraph and the Test Plan (owed correction and review item 5); counts re-measured.
- Tests: cc/tests, mp/tests, scf/tests/test_int4c2e.py, gto/tests/test_ecp.py before **19/18/0/0** (13 fill_int4c2e, 4 ECP derivative, test_get_j2c_decomp_linear_dependency); after **31/1/5/0** (the 5 ECP derivative tests skip; the one failure is cause H). scf+dft 338/10/23/0.
- CUDA impact: none; inside `if cupy.cuda.runtime.is_hip` in the non-opt-in branch.

````markdown
Title: [ROCm] Leave room for static shared memory in the HIP shm_size

On ROCm, CCSD, conventional MP2 and `int4c2e` fail with `Failed to set CUDA shm size 65496: invalid argument` followed by `RuntimeError: fill_int4c2e kernel for (pp|ps) failed`.

Cause: HIP reports no `sharedMemPerBlockOptin`, so `__config__.shm_size` falls back to `sharedMemPerBlock`, the full 64 KB of LDS. Kernels whose dynamic shared buffer is sized from it then ask for almost all of it on top of their static `__shared__` variables (96 bytes for `int4c2e_kernel` on gfx942), and `hipFuncSetAttribute` refuses.

Change: on HIP, subtract 1 KB from the fallback, the counterpart of the 2 KB reserve on the CUDA opt-in path. CUDA is unchanged. A side effect: with `shm_size` below 64 KB, the five ECP derivative tests in gto/tests/test_ecp.py skip ("Not enough shared memory") on AMD GPUs instead of running; four of them fail there today because the g-shell ECP derivative kernels need more than 64 KB of LDS, which is what the skip is for.

Test plan, MI300X (gfx942), ROCm 10.1.0, CuPy 14.2.0, PySCF 2.14.0, CI marker selection, one pytest process per test file, built with `-mllvm -disable-machine-licm` passed through `CMAKE_CONFIGURE_ARGS` (see the separate pull request):

| tests | master | this branch |
|---|---|---|
| cc/tests, mp/tests, scf/tests/test_int4c2e.py, gto/tests/test_ecp.py | 19/18/0/0 | 31/1/5/0 |
| of which fill_int4c2e | 13 | 0 |
| scf, dft | 336/12/23/0 | 338/10/23/0 |

The one failure left is test_get_j2c_decomp_linear_dependency (Cholesky failure detection, separate pull request). The scf/dft difference is the three test_int4c2e.py tests and test_stability_rhf_unstable, which also fails intermittently on master (1 run in 3).

Also run on a Radeon AI PRO R9700 (gfx1201, 32-wide wavefronts) with the same ROCm, packages, build and selection: the same files give the same counts, 19/18/0/0 on master (13 at fill_int4c2e, 4 ECP derivative failures) and 31/1/5/0 on this branch, and the failure left is the same Cholesky test.

Part of #1054.

This pull request was prepared with the help of an AI coding agent and was read and approved by a person before it was opened.
````

### (e) j2c Cholesky failure from potrf's info (cause H)
- Branch `pr-1054-cholesky-info`, tip **2c1fc334ca1ba5221889246bf2883fce25540635** (from fa3c484b). Stands alone: yes.
- **Prefix dropped**: the title is now "Detect a failed j2c Cholesky from potrf's info, not from NaN" (60 chars). The change replaces a check of cuSOLVER-specific behaviour with a generic one and runs on CUDA as well, so it is not ROCm-specific. "The behaviour on CUDA is unchanged" softened to "should be unchanged" and "Not run on CUDA." added; counts re-measured on this branch alone (review item 3). Review item 4 checked and left as written (see "Inputs checked").
- Tests: mp/tests and pbc/df/tests/test_rsdf_builder.py before **19/43/0/0**, after **21/41/0/0**: test_get_j2c_decomp_linear_dependency and test_decompose_j2c_linear_dependency[False] fail before, pass after; the other 41 are 34 cause A and 7 cause D, the same on both. scf+dft 335/13/23/0 (stability flake).
- CUDA impact: **yes, this path runs on CUDA.** `lib.cusolver.cholesky` calls CuPy's cuSOLVER `dpotrf`/`zpotrf` bindings and raises `LinAlgError` on a nonzero info; on CUDA a non-PD j2c that used to give NaN now raises and takes the same fallback. Not run on CUDA (no NVIDIA GPU or nvcc here). Two things for jeff to weigh, from reading the code: `lib.cusolver.cholesky` has no other caller in the tree (`cupy_helper.cholesky` aliases it, unused), so this makes it live on CUDA for the first time; and both call sites keep the `except ValueError` that #1015 added for dpnp (Intel), but `lib.cusolver.cholesky` uses `cupy_backends` cuSOLVER bindings that a dpnp backend may not provide. Whether dpnp runs these modules at all was not checked (the modules already import `eigh_std` from lib.cusolver).

````markdown
Title: Detect a failed j2c Cholesky from potrf's info, not from NaN

On ROCm, a linearly dependent j2c metric is factorized with a wrong Cholesky factor instead of falling back to the eigendecomposition. test_dfmp2_utilities.py::test_get_j2c_decomp_linear_dependency (`assert 'cd' == 'eig'`) and test_rsdf_builder.py::test_decompose_j2c_linear_dependency (`assert 'CD' == 'ED'`) fail.

Cause: `get_j2c_decomp` (mp/dfmp2_addons.py) and `cholesky_decomposed_metric` (pbc/df/rsdf_builder.py) call `cupy.linalg.cholesky`, which raises nothing on a matrix that is not positive definite, and look for NaN in the factor. That is cuSOLVER's behaviour; rocSOLVER's `potrf` stops at the first non-positive pivot and leaves the rest of the matrix as it was. `cupy.linalg.cholesky(diag(4, -1e-5, 1))` returns `diag(2, -1e-5, 1)` on an MI300X.

Change: use `lib.cusolver.cholesky`, which already checks `potrf`'s info value and raises `LinAlgError`, in both places. It returns the same lower factor as `cupy.linalg.cholesky`. On CUDA a failure that used to show up as NaN now raises `LinAlgError` and takes the same fallback. This path also runs on CUDA, and I could not test it there.

Test plan, MI300X (gfx942), ROCm 10.1.0, CuPy 14.2.0, PySCF 2.14.0, CI marker selection, one pytest process per test file, built with `-mllvm -disable-machine-licm` passed through `CMAKE_CONFIGURE_ARGS` (see the separate pull request):

| tests | master | this branch |
|---|---|---|
| mp/tests, pbc/df/tests/test_rsdf_builder.py | 19/43/0/0 | 21/41/0/0 |
| scf, dft | 336/12/23/0 | 335/13/23/0 |

The two tests above fail on master and pass here. The other 41 failures are unrelated and the same on both (34 at the `ft_ao_scheme` wave64 assert, 7 at the `fill_int4c2e` shared-memory request; separate pull requests). The scf/dft difference is test_stability_rhf_unstable, which also fails intermittently on master (1 run in 3).

Also run on a Radeon AI PRO R9700 (gfx1201, 32-wide wavefronts) with the same ROCm, packages, build and selection: 53/9/0/0 on master, 55/7/0/0 on this branch. The same two tests fail on master and pass here; the 7 left are the `fill_int4c2e` failures in test_mp2.py (the `ft_ao_scheme` assert does not occur on 32-wide GPUs). rocSOLVER behaves the same there: `cupy.linalg.cholesky(diag(4, -1e-5, 1))` returns `diag(2, -1e-5, 1)` with no NaN.

Part of #1054.

This pull request was prepared with the help of an AI coding agent and was read and approved by a person before it was opened.
````

### (f) -mllvm -disable-machine-licm for the ROCm 10.1 compiler
- Branch `pr-1054-hip-machine-licm`, tip **e647eb2fa92122d3430da63c940d30fbc66812be** (from 7cbd3d2f). Stands alone: yes; tested with no environment flag.
- Message changes: Test Plan rewritten with this round's measurements (in-tree build command, RHF water, scf as-is vs branch). The cause and version paragraphs are unchanged. The LICM cost (review item 7) is in the PR draft, measured after the push.
- Tests: RHF water vs CPU PySCF, master as-is: sto-3g 1.3e-12, def2-svp `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` in `rys_k_kernel` then hang (faulthandler at 150 s, in scf/jk.py:907 get_k). Branch: sto-3g 1.3e-12, def2-svp 1.7e-11, cc-pvtz 6.0e-12. scf directory (19 files, 150 s limit per file) master as-is: 7 files hang (test_hf_lowmem, test_init_guess, test_rhf, test_scf, test_scf_j_engine, test_scf_jk, test_uhf), 2 abort with hipErrorIllegalAddress (test_ghf, test_scf_ecp), the 12 that write junit give 83/18/8/0; branch 202/10/14/0 over all 19. scf+dft on the branch 335/13/23/0 (= master flag build plus the stability flake).
- Cost: master as-is against master flag build on vitamin C/6-31g (no d shells, runs correctly without the flag), `OMP_NUM_THREADS=32`, two repeats: get_jk best of 10 0.0451/0.0451 s without, 0.0438/0.0438 s with; RHF best of 3 0.922/0.924 s without, 0.910/0.906 s with; DF-B3LYP 0.776/0.790 s without, 0.771/0.745 s with; energies identical (-680.6109869656). No slowdown found on gfx942; gfx1100 and ROCm 10.2+ cost not measured.
- CUDA impact: none; inside `if(USE_HIP)` in lib/CMakeLists.txt.

````markdown
Title: [ROCm] Build HIP kernels with -mllvm -disable-machine-licm

With ROCm 10.1 on gfx942 (MI300X) and gfx90a (MI200), any Hartree-Fock or DFT calculation with d shells faults in `rys_k_kernel` (`HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`) and the process then hangs instead of exiting. RHF water with def2-svp is enough to show it. The CI test selection cannot finish on these GPUs.

Cause: a compiler bug, not a gpu4pyscf bug. In the ROCm 10.1 compiler (AMD clang 24.0.0, release/therock-10.1 at d6f6cb69), machine LICM hoists the zero used as the atomicAdd offset out of the persistent loop of the Rys J/K kernels, and a register coalescer bug then lets a load inside the loop overwrite it. LLVM 8c6e07731faf fixes it; ROCm 10.2 and newer contain the fix (from branch ancestry and a static check of the compiled kernel, not a 10.2 run). gfx1100 with ROCm 10.1 did not show the fault, and #1042 was tested with ROCm 10.3.

Change: pass `-mllvm -disable-machine-licm` to HIP compiles, behind a CMake option `HIP_DISABLE_MACHINE_LICM` (default ON). It is on for every HIP build because the 10.1 and 10.2 compilers both report clang 24.0.0, so CMake cannot select by version. Under `-fgpu-rdc` the device code is generated at link time, and CMake's HIP link rule passes `CMAKE_HIP_FLAGS` there too. CUDA builds are unaffected. This is a workaround for an old compiler; if you would rather not carry it, close this and ROCm 10.1 users can pass the flag themselves through `CMAKE_CONFIGURE_ARGS`.

Test plan, MI300X (gfx942), ROCm 10.1.0 (HIP 7.16), CuPy 14.2.0, PySCF 2.14.0, built as the README describes with no extra flags; CI marker selection, one pytest process per test file:

```
python -c "from pyscf import gto; from gpu4pyscf import scf; mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='def2-svp'); print(scf.RHF(mol).kernel())"
```

| | master | this branch |
|---|---|---|
| RHF water, def2-svp | faults in rys_k_kernel, hangs | -75.96097516696524 (1.7e-11 from CPU PySCF) |
| RHF water, cc-pvtz | not reached (the def2-svp run hangs) | 6.0e-12 from CPU PySCF |
| scf directory, 19 test files (passed/failed/skipped/errors) | 7 files hang (stopped after 150 s each), 2 abort with hipErrorIllegalAddress after the fault; the 12 that report give 83/18/8/0 | 202/10/14/0, all 19 files |
| scf, dft | cannot finish | 335/13/23/0 |

Cost of the flag, measured on work that runs correctly without it (vitamin C from benchmarks/molecules, 6-31g, no d shells, nao 124; best of 10 or 3 runs, repeated twice): `get_jk` 0.0451 s without the flag and 0.0438 s with it, RHF 0.922 s and 0.908 s, DF-B3LYP 0.78 s and 0.75-0.77 s (within run-to-run noise), with identical energies. So no slowdown was found on gfx942.

The verbose build log shows the flag on 100/100 HIP compile lines and 12/12 `--hip-link` lines. The branch's scf/dft result matches master built with the flag passed from the environment (336/12/23/0), apart from test_stability_rhf_unstable, which also fails intermittently there (1 run in 3).

Also run on a Radeon AI PRO R9700 (gfx1201, 32-wide wavefronts) with the same ROCm and packages, master built as the README describes and this branch as above. That GPU does not show the miscompile, so the flag should change nothing there, and the tests see no change: RHF water is 1.7e-11 (def2-svp) and 5.8e-12 (cc-pvtz) from CPU PySCF with and without the flag, and scf and dft outside test_init_guess.py and test_stability.py give 306/8/23/0 on both, the same 8 tests. Those two files fail intermittently on unmodified master on that GPU, so each was run four times on both trees: test_init_guess.py had 4 or 5 failures per run on both (plus, on master, one run that ended in an illegal-address cascade), and test_stability_rhf_unstable failed in 2 of 4 runs on master and 1 of 4 on this branch.

Part of #1054.

This pull request was prepared with the help of an AI coding agent and was read and approved by a person before it was opened.
````

### (g) hiprtc cannot compile the `indexed_scale` RawKernel (`cuComplex.h`), added 2026-11-19 per jeff's ruling
- Branch `pr-1054-hiprtc-cucomplex`, tip **0e23c1e1e0164fac0473eff59b052c007b041dfc** (from moat-port 0647712; `git patch-id --stable` identical; re-made with `git cherry-pick -n` + `git commit -F` so its Test Plan carries the standalone counts). Parent upstream master 61c2a1e4 (still upstream's tip at the push). Stands alone: yes (applies and builds alone; built in its own worktree with the flag build, exit 0, 12 libraries). Same fleet job as the porter round of this date, `HIP_VISIBLE_DEVICES=1`, same environment and test method as above (one pytest process per test file, `agent/run.sh`).
- Title has no prefix in the commit either: the change is shared code (a non-portable include) and its added lines name no HIP or ROCm (AGENTS.md commit rule, commit gate OK). Per jeff's ruling the pull-request title carries no prefix in any case.
- **It shows nothing alone on gfx942.** On master every test that calls `indexed_scale` stops at the cause-A `nsp_max` assert first (232 failures there), so pbc/{df,grad,scf} is 221/268/10/17 with and without it. The measured effect is with fix (a) underneath (local trees master + 6a0f3f24, with and without this commit): 396/97/10/13 -> 432/61/10/13, hiprtc failures 39 -> 0, no newly failing test; 3 of the 39 then miss a finite-difference bound (RSH GDF gradients, see the porter section of this date). Like (b) after (c), it is best merged after (a), though nothing in the code depends on it. On wave32 cause A is absent, so the hiprtc error should be the first failure on master there; not run (no wave32 GPU in this job). Direct reproducer: master raises the hiprtc error, the branch prints 0.0. scf+dft 336/12/23/0 on master and the branch, the same 12 failures.
- CUDA impact: none. `cuDoubleComplex` is `typedef double2` in CUDA's cuComplex.h; NVRTC 12.9 (pip, through ctypes) gives byte-identical PTX for the old and new kernel source at compute_70/80/90 (1462 bytes; the reviewer reran it). Not run on an NVIDIA GPU.
- Checks on the final text: `prose.py` and `jargon.py` clean on this draft; `jargon.py --commits/--diff 61c2a1e4..pr-1054-hiprtc-cucomplex` clean.

````markdown
Title: Use double2 instead of cuComplex.h in the indexed_scale RawKernel

On ROCm, every periodic GDF gradient, stress and hcore-derivative calculation fails with `CompileException: HIPRTC_ERROR_COMPILATION ... fatal error: 'cuComplex.h' file not found`, raised from `indexed_scale` in pbc/df/grad/rhf.py. On an MI300X this is 47 tests in pbc/df, pbc/grad and pbc/scf once the other fixes from #1054 are in.

Cause: the RawKernel source includes `<cuComplex.h>`, a CUDA Toolkit header that NVRTC finds and the ROCm runtime compiler (hipRTC) does not have. The kernel only uses `cuDoubleComplex` and its `.x`/`.y` members.

Change: drop the include and declare the array as `double2`, the built-in vector type both runtime compilers provide, the same change #1042 made in the multigrid_v3 kernels (`add_j3c_oo` in pbc/df/grad/krhf.py is written this way too). CUDA's cuComplex.h has `typedef double2 cuDoubleComplex;`, so the CUDA kernel is the same: NVRTC 12.9 gives byte-identical PTX for the old and new source at compute_70, compute_80 and compute_90.

Test plan, MI300X (gfx942), ROCm 10.1.0, CuPy 14.2.0, PySCF 2.14.0, CI marker selection, one pytest process per test file, built with `-mllvm -disable-machine-licm` passed through `CMAKE_CONFIGURE_ARGS` (see the separate pull request):

```
python -c "import cupy; from gpu4pyscf.pbc.df.grad.rhf import indexed_scale; a = cupy.random.rand(4, 8) + 1j * cupy.random.rand(4, 8); b = cupy.random.rand(8); r = a.get(); r[[1, 3]] *= b.get(); print(abs(indexed_scale(a, [1, 3], b).get() - r).max())"
```
master: `fatal error: 'cuComplex.h' file not found`; this branch: `0.0`.

| tests (passed/failed/skipped/errors) | master | this branch |
|---|---|---|
| pbc/df, pbc/grad, pbc/scf | 221/268/10/17 | 221/268/10/17 |
| same, with the `ft_ao_scheme` fix applied to both | 396/97/10/13 | 432/61/10/13 |
| of which at the hipRTC error | 39 | 0 |
| scf, dft | 336/12/23/0 | 336/12/23/0 |

On 64-wide GPUs these tests first stop at the separate `ft_ao_scheme` assert (232 of the master failures), which hides this error, so the first row does not move; the second row is measured on master plus that pull request, with and without this change. On 32-wide GPUs that assert does not occur, and this change works alone (next paragraph). Three of the 39 now run to the end and miss a finite-difference bound (test_df_rsh_grad in test_pbc_grad_krks.py and test_pbc_grad_kuks.py, 1.08e-5; test_df_sr_rsh_grad in test_pbc_grad_rks.py, 3.5e-6), as test_sr_rsh_grad already does on master (2.5e-6); they miss by the same amount without multigrid numint, and `indexed_scale` itself matches NumPy exactly. No test that passes on master fails here.

Also run on a Radeon AI PRO R9700 (gfx1201, 32-wide wavefronts) with the same ROCm, packages, build and selection, this branch alone: the reproducer fails on master and prints 0.0 here. pbc/df, pbc/grad and pbc/scf give 392/101/10/13 on master, 39 of them at the hipRTC error, and 426/67/10/13 on this branch, none at it and no newly failing test. scf and dft give 306/8/23/0 on both, the same tests (leaving out test_init_guess.py and test_stability.py, which vary between runs of unmodified master on that GPU). Of the 39, 34 pass; the three range-separated gradient tests above miss by the same amounts there, and two k-point derivative tests (test_ejk_derivatives_kpts_with_long_range and its UHF version) go on to a separate rocBLAS complex GEMM problem on that GPU.

Part of #1054.

This pull request was prepared with Claude Code (Anthropic), which wrote the change and ran the tests on our hardware; I read and approved it before opening.
````

Checklist line to add to the issue's Tracking section (draft; nothing posted), placed before the ECP line since the ECP kernels come after the small fixes:

```
- [ ] `cuComplex.h` in the `indexed_scale` RawKernel (pbc/df/grad/rhf.py), which hipRTC cannot compile
```

The six drafts above still carry the `[ROCm]` title prefix (on (a)-(d) and (f)) and the old closing sentence; jeff's ruling of 2026-11-19 (section "Ruling 2026-11-19 (jeff): the seventh candidate becomes a seventh pull request") replaces both when each is opened. The six pushed branches were not touched.

### Radeon AI PRO R9700 (linux-gfx1201, wave32) evidence for the six branches, 2026-11-19 (fleet job)

Requested by jeff: the same evidence as the MI300X figures above, on a 32-wide GPU, because upstream will be told each fix was tested on both. Evidence about the branches only: no stage, lock or platform record was changed by this part, nothing was pushed to the fork, and no GitHub write was made. The six `pr-1054-*` tips were the ones recorded above (756fca85, 2e2d8a5c, 3778b122, 5be4ebdc, 2c1fc334, e647eb2f), each one commit on upstream master 61c2a1e4, which was still upstream's tip (`git ls-remote`). All GPU work under `ulimit -c 0`. Scratch under the fleet job directory (`w/`, `res/`, `agent/`, `logs/`), not durable.

**Environment.** AMD Radeon AI PRO R9700 (`gcnArchName` gfx1201, warpSize 32, sharedMemPerBlock 65536, 32 GB), `HIP_VISIBLE_DEVICES=0` from the dispatcher. Linux 6.11.0-26. TheRock ROCm SDK 10.1.0 pip (HIP 7.16.26385, AMD clang 24.0.0), no /opt/rocm, `LD_LIBRARY_PATH=$R/lib`. Job venv, the MI300X set exactly: numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, MCFun 0.2.6, pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0. The venv's pip cmake 3.31.6 works with `python setup.py build_py` (no build isolation), so no PATH change was needed.

**Builds.** One worktree per tree, each Test Plan's command: `USE_HIP=1 CMAKE_BUILD_ARGS=--verbose python setup.py build_py`, plus the `CMAKE_CONFIGURE_ARGS` flag spelling for the flag builds. Trees: master as-is, master flag build (the "before" for (a)-(e)), (a)-(e) flag builds, (f) with no environment flag. Every build exit 0 in 179-192 s, 12 libraries, 100 HIP compile and 12 `--hip-link` lines, `--offload-arch=gfx1201` only (`rocm_agent_enumerator` lists the four gfx1201 cards of the host). `-disable-machine-licm` on 100/100 and 12/12 in master flag, (a)-(e) and (f); on 0 in master as-is.

**Method.** The MI300X method: CI marker selection, one pytest process per test file (`-p no:xdist`), `OMP_NUM_THREADS=2`, `PYTHONPATH=<tree>`, `-v --tb=short --junitxml`; counts from the junit files (from the `-v` log where a killed process wrote none). Master flag build ran the union of every Test Plan's files (106); each branch ran its own Test Plan's files plus scf and dft; master as-is ran scf and dft. Three files at a time per stream, up to two streams (six processes) on the GPU, part of the time beside the validator's tree run. Per-file limit `timeout -k 30 1800`; a watchdog killed any process still alive 120 s after writing its junit (hung at exit); a CuPy liveness check followed every abnormal exit and never failed. Because scf/tests/test_init_guess.py and test_stability.py vary between runs of identical code on this GPU, both were run three more times on every tree (one file at a time per tree, `timeout 900`).

| fix | files (passed/failed/skipped/errors) | MI300X master | MI300X branch | R9700 master | R9700 branch | of which at the fix's own signature, R9700 master -> branch |
|---|---|---|---|---|---|---|
| (a) ft-ao-wave64 | pbc/{df,dft,grad,gw,scf,properties}, 53 files | 366/315/50/38 | 595/111/50/13 | 591/115/50/13 | 591/115/50/13 | nsp_max assert 0 -> 0 |
| (b) eigh-std-fallback | the 15 cause-B files | 52/83/3/4 | 105/30/3/4 | 50/89/3/0 | 112/27/3/0 | syevd assert 61 -> 0 |
| (c) hipsolver-handle | the 14 cause-C files | 56/67/2/5 | 96/32/2/0 | 58/65/2/5 | 110/18/2/0 | rocblas_status_memory_error 49 (5 of them setup errors) + 10 follow-on hipErrorIllegalAddress -> 0 |
| (d) hip-shm-size | cc/tests, mp/tests, test_int4c2e.py, test_ecp.py | 19/18/0/0 | 31/1/5/0 | 19/18/0/0 | 31/1/5/0 | fill_int4c2e 13 -> 0; 4 ECP derivative failures -> 5 skips |
| (e) cholesky-info | mp/tests, test_rsdf_builder.py | 19/43/0/0 | 21/41/0/0 | 53/9/0/0 | 55/7/0/0 | Cholesky NaN check 2 -> 0 |
| (f) hip-machine-licm | RHF water, def2-svp / cc-pvtz vs CPU PySCF | master as-is faults in rys_k_kernel, hangs | 1.7e-11 / 6.0e-12 | master as-is 1.73e-11 / 5.77e-12 (no fault) | 1.73e-11 / 5.61e-12 | not applicable on this GPU |
| (f) | scf directory, 19 files | as-is: 7 files hang, 2 abort, rest 83/18/8/0 | 202/10/14/0 | as-is 192/20/14/0 (11 of the 20 an illegal-address cascade in test_init_guess.py) | 201/11/14/0 | |

scf and dft, the sanity set every Test Plan names, over the 30 files other than test_init_guess.py and test_stability.py (those two are in the next table): master flag build and master as-is **306/8/23/0**, the same 8 (test_dftu linear response x2: cause C; test_rhf_df_against_qchem: d-aug basis; test_gdm_rhf: 5.9e-8 to 6.2e-8 against 5e-8, gfx1201-only and passing in some runs; test_gdm_uks_spin_neq_0: cause B; test_int4c2e.py x3: cause D). (a) 307/7 (test_gdm_rhf passed in that run), (b) 307/7 (+ gdm_uks), (c) 308/6 (+ the two DFT+U linear-response tests), (d) 310/4 (+ the three int4c2e tests, + gdm_rhf in that run), (e) 306/8, (f) 306/8. **No branch fails a test that passes on master.** test_mcol_gks_mgga, the MI300X noise-floor failure, passes on this GPU in every tree.

The two files that vary, four runs each (the main run, then three repeats): passed/failed for test_init_guess.py (24 tests) and failures in test_stability.py (10 tests).

| tree | test_init_guess.py, four runs | test_stability_rhf_unstable failed |
|---|---|---|
| master as-is | 11/13 (illegal-address cascade, then the process spun at exit after `HSA_STATUS_ERROR_MEMORY_FAULT`; junit complete; killed by hand after 8 min), 20/4, 20/4, 20/4 | 2 of 4 |
| master flag | 10/14 (cascade, spun at exit, watchdog), 19/5, 20/4, 19/5 | 1 of 4 |
| (a) | hang (below), 20/4, 11/13 (cascade), 19/5 | 3 of 4 |
| (b) | 22/2, abort, hang, 23/1 | 2 of 4 |
| (c) | 21/3, 21/3, 21/3, 21/3 | 1 of 4 |
| (d) | 19/5, 10/14 (cascade, spun at exit, watchdog), 20/4, 20/4 | 1 of 4 |
| (e) | 20/4 in all four | 1 of 4 |
| (f) | 19/5, 20/4, 19/5, 19/5 | 1 of 4 |

On master the 4 are test_sad_guess_rhf_pcm (cause C) and test_sad_guess_uhf, _uks, test_sad_hf_guess_uks (cause B); the fifth, when present, is test_sad_guess_rks or _rks_vv10 failing after the C error (NaN or a wrong value), the gfx942 pattern. (c) removes the C failure and with it the cascades and the variation; the three B tests remain until (b). (b) alone removes the B tests but lets the file run on into cause C, and on this GPU two of four runs then did not finish (below). The ordering advice in (b)'s draft holds more strongly here. With all six applied (validator run at 7cbd3d2, below) test_init_guess.py passes in full. test_stability_rhf_unstable fails about one run in three on every tree including master, as on gfx942.

**Hangs and aborts, each killed and recorded; the GPU stayed healthy (liveness check passed after each, no reset needed):**
- Exit spins (three times: master as-is and master flag main runs, (d) repeat 1): every test had reported and junit was written, then the process spun at 100% CPU in native teardown (`hipModuleUnload failed: an illegal memory access`, hipBLASLt `Hip error ... (700)` at unload) after an illegal-address cascade. SIGABRT gave no Python stack.
- (a) main run, test_init_guess.py: hung in its second test, test_hcore_guess_rks, for 12.7 min at 100% CPU. SIGABRT's faulthandler stack: `cupy/cuda/compiler.py:1063 _compile_with_cache_hip` (`mod.load(binary)`, i.e. `hipModuleLoadData` of a cached einsum kernel), from `lib/cutensor.py:64 _contract_einsum` <- `df/df_jk.py:586` <- `get_jk`. (a) does not touch this path, and the three repeats of the file on (a) did not hang. It ran while six other test processes and the validator's tree run shared the GPU. Not root-caused; recorded as an intermittent module-load hang under load.
- (b) repeat 1: native abort (rc 134, no junit) in test_sad_hf_guess_uks, after test_sad_guess_rhf_pcm's rocblas_status_memory_error. (b) repeat 2: hung in test_sad_guess_uhf after test_sad_guess_rks_vv10 failed, stopped by the 900 s limit. Both are cause C reached once (b) lets the file run on.
- No hang in any hessian file. hessian/tests (93/0/1/0) and df/hessian/tests (24/0/0/0) passed in the validator runs below on this GPU, where the gfx1100 evaluation of upstream 4c56c9f hung and wedged the card.

**Fixes expected to change nothing on a 32-wide GPU, and confirmed to do no harm:**
- (a): gfx1201 has `WARP_SIZE` 32, so the tile was already 32. The 53 pbc files give 591/115/50/13 on master and on (a) with the identical failing-test set and identical failure values (e.g. test_ej_ip1_kpts 11.021139291181452 on both); scf+dft unchanged apart from the varying files.
- (f): the LICM miscompile does not occur on gfx1201 with ROCm 10.1 (RHF water def2-svp and cc-pvtz correct without the flag, and d-shell J/K runs throughout the as-is scf/dft files). With the flag, the same energies to 1e-13 and the same scf+dft failures. The flag's cost was not measured on this GPU.
- The other four fix real failures on this GPU as well: (b) 61 syevd asserts, (c) 49 solver-handle failures plus their cascades, (d) 13 int4c2e and the 4 ECP derivative failures (now skips), (e) the 2 Cholesky tests.

**gfx1201 findings outside the six (for jeff):**
- The **gfx12 rocBLAS complex-GEMM defect** (filed: deferred `rocblas-complex-gemm-gfx12-grid-y-16bit`) shows on master and every branch: test_pbc_aft test_ej_ip1_kpts 11.02, test_vk_kpts_vs_fft 1.435, test_pbc_scf_jk test_vk_hermi1_kpts_vs_aft 0.0462, test_pbc_grad_krhf test_krhf_grad_with_pseudo off by 0.0036 to 0.0053 (varies from run to run); the first three identical on master and (a). Rechecked at this ROCm: `cupy` (n,6)@(6,6) complex128 is exact for n = 2097152 and wrong in exactly 64 rows from row 2097152 for n = 2097216. test_ej_ip1_kpts issues one complex GEMM with n > 2^21 (`ROCBLAS_LAYER=2`). Our old port's gfx12 split (e1b8041, 5a87452) was dropped in the rescope with the einsum helper it depends on. None of the six touches it; it decides the validator verdict below.
- test_ft_ao_strain_deriv misses by 4.52e-7 against 3e-8 on master and on (a) here (3.05e-8 on our old port on this card, 3.77e-8 on gfx942); it issues no big-n complex GEMM. Not root-caused.
- test_gdm_rhf misses 5e-8 by up to 25% on this GPU in most runs (never seen on gfx942).
- test_raman_hf_densityfitting (`assert mf.converged` in raman.py:100) and test_rtddft_ris_diffuse (`assert np.all(td.converged)`) fail on unmodified master on this GPU when run alone (two of two runs each); both passed on our old port here. Not root-caused.

**(g) `pr-1054-hiprtc-cucomplex` (0e23c1e1), added after the request was written, same method, as extra evidence.** The seventh branch appeared while this round ran (section "(g)" above); its draft said no 32-wide GPU had run it. Flag build exit 0 in 182 s, 12 libraries, flag on 100/100 and 12/12. Reproducer: master `fatal error: 'cuComplex.h' file not found`, branch `0.0`. pbc/df, pbc/grad, pbc/scf (36 files): master 392/101/10/13 (39 at `cuComplex.h`), branch **426/67/10/13** (0 at it), no newly failing test. Of the 39: 34 pass; 3 reach the RSH GDF finite-difference misses recorded on gfx942 (krks/kuks test_df_rsh_grad 1.08e-5, rks test_df_sr_rsh_grad 3.46e-6, the same values); 2 reach the gfx12 complex GEMM defect (test_ejk_derivatives_kpts_with_long_range 7.05e-5, test_uhf_ejk_derivatives_kpts_with_long_range 4.79e-4, the 1e6d12c values). scf and dft (30 files) 306/8/23/0 as master, test_init_guess.py 19/5 and test_stability.py 10/0 in its one run. So on wave32 the fix alone takes effect, which the gfx942 measurement could only show with (a) underneath.

### Left undone
- No run on gfx1100 or gfx90a for these branches, and no NVIDIA run. gfx1201 (wave32) was run on 2026-11-19, subsection above.
- The LICM cost was not added to commit 7cbd3d2f's or e647eb2f's body (the branch was already pushed; no force-push). It is in the PR draft.

### Reconciliation with the porter's review answers (landed concurrently)
The porter's "answers to the 2026-11-19 review" section and the passing follow-up review were committed while this round ran; the pushed pr branches were written without them. They agree on substance: the corrected (d) wording, no "next change" in (b), the environment-flag sentence in every Test Plan of (a)-(e) (which the follow-up review asked for), and the LICM cost (porter: direct J/K 2-3% faster with the flag on Inosine and Tamoxifen 6-31G; here: 3% on vitamin C 6-31G). Differences for jeff to settle when reading the drafts:
- **(e) wording.** The porter planned "the factor need not contain NaN" for finding 4. The pushed commit keeps "leaves the rest of the matrix as it was, so on ROCm no NaN appears", because finding 4 rested on the porter's "passed once" record, which the porter has since withdrawn (a SUBFAILED line its filter missed), and because 20 of 20 calls here returned no NaN. Changing the pushed commit would need a force-push of the fork branch, which was not done. The PR draft states the measured example and can still be edited before it is opened.
- **(e) prefix.** Dropped here (generic behaviour, runs on CUDA); the porter's corrected text kept the title as it was.
- **Counts.** The porter's standalone numbers use its own Test Plan file lists with `-n 4 --dist loadfile`; the pushed Test Plans and the drafts use whole cause-table file sets, one process per file, and add the scf/dft sanity set. Both are standalone on 61c2a1e; they are not comparable number for number.
## Validation 2026-11-19 (validator, linux-gfx942 MI300X, fork moat-port @ 7cbd3d2) -- COMPLETED

Run in the same fleet job as the porter round, after the review passed at 7cbd3d2. The evidence is the full run recorded in the porter section "Step 3": `projects/gpu4pyscf/src` checked out at 7cbd3d2 (== head_sha), clean `build/`, built with upstream's documented procedure (`USE_HIP=1 GPU_ARCHITECTURES=gfx942 python setup.py build_py`, no extra configure arguments; `utils/timeit.sh gpu4pyscf compile`), 12 libraries for gfx942 only, `-mllvm -disable-machine-licm` from the committed CMake option on every HIP compile and link line. Tests: upstream's CI selection per directory (`utils/timeit.sh gpu4pyscf test`), GPU AMD Instinct MI300X (gfx942:sramecc+:xnack-), `HIP_VISIBLE_DEVICES=6`, TheRock ROCm SDK 10.1.0, CuPy-ROCm 14.2.0, PySCF 2.14.0, pytest 9.2.0.

Result: **2171 passed / 83 failed / 109 skipped / 0 errors** (upstream as-is with the flag: 1747/460/104/52). None of the 83 is caused by the six commits; each is classified in the Step 3 table: 47 hiprtc `cuComplex.h` (upstream code; our old fix dropped per jeff's request, a candidate seventh pull request), 7 XC CPU fallback (held GPU libxc work), 3 missing basis (environment), 5 upstream HIP design choices, 13 margins/noise/unresolved PBC already listed by the evaluation, 8 newly reached margins or reference values (soscf reference matches CPU PySCF; gdm_kuhf, sr_rsh_grad not root-caused; krylov convergence). Every failing test also failed in the evaluation's upstream run. No hang, no sticky HIP error; GPU healthy afterwards.

Gates at this head: CUDA no-regression compile passed (nvcc 12.8.93, `pbc` target with the changed ft_ao.cu; porter section). `python3 utils/jargon.py --port gpu4pyscf`: clean. Documentation: the ROCm build is upstream's own README section "Building for AMD GPUs (ROCm)", unchanged and still accurate (the LICM flag is on by default, so the documented command needs nothing new). Integrity: `git -C projects/gpu4pyscf/src status --porcelain` empty (build output is gitignored; the test-generated from_h5.xyz was removed).

Not covered by this record: wave32 (gfx1100, gfx1201) and gfx90a have not run 7cbd3d2.

## Ruling 2026-11-19 (jeff): the seventh candidate becomes a seventh pull request

jeffdaily ruled on 2026-11-19, in the request that dispatched the round below: the hiprtc `cuComplex.h` failure of the `indexed_scale` RawKernel (pbc/df/grad/rhf.py, 47 tests on gfx942 at 7cbd3d2; the "seventh candidate" above) becomes a seventh pull request for issue 1054, fixed by one new commit on `moat-port` and cut onto upstream master by itself like the six. In the same request he ruled, for all seven pull-request drafts: the pull-request title carries no `[ROCm]` bracket prefix (upstream's titles have none; a commit keeps its prefix), and the closing disclosure sentence is exactly "This pull request was prepared with Claude Code (Anthropic), which wrote the change and ran the tests on our hardware; I read and approved it before opening." "Part of #1054." stays.

## Porter 2026-11-19 (porter, linux-gfx942 MI300X, fork moat-port 7cbd3d2 -> 0647712, pushed) -- seventh fix: hiprtc `cuComplex.h` in `indexed_scale`

Took the lock (`set-state gpu4pyscf linux-gfx942 porting`). `HIP_VISIBLE_DEVICES=1` from the dispatcher; GPU work under `ulimit -c 0`. Environment as in the pull-request preparation section (TheRock ROCm SDK 10.1.0 pip, cmake 3.28.3 from /usr/bin first on PATH; job venv numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, MCFun 0.2.6, pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0). Scratch under the fleet job directory (`agent/`, `w/`, `res/`), not durable.

### Change: one commit, 0647712 "Use double2 instead of cuComplex.h in the indexed_scale RawKernel"
pbc/df/grad/rhf.py, +2/-3: the RawKernel source drops `#include <cuComplex.h>` and declares `double2 *a` / `double2 val` instead of `cuDoubleComplex`. The kernel used only `.x`/`.y`, so nothing else changes. No prefix: the change is shared code (a non-portable header include), and its added lines name no HIP or ROCm (AGENTS.md commit rule; the commit gate agrees, `audit-commits` OK).
- **Upstream's convention, followed rather than our old machinery.** Upstream's own AMD port (#1042, d9a78f71) fixed the same defect in multigrid_v3.py's `apply_Gv_1j` / `contract_Gv_1j` by exactly this: drop `<cuComplex.h>`, use `double2` and `.x`/`.y`. pbc/df/grad/krhf.py `add_j3c_oo` (upstream) is written with `double2` too. Upstream has no helper for HIP kernel source in `cupy_helper` (its two `is_hip` uses there are the stack-limit skip and a cuBLAS/hipBLAS choice), so our old `kernel_source()` preamble (dc45713) was not brought back.
- **CUDA unchanged, and how that is known.** CUDA's cuComplex.h has `typedef double2 cuDoubleComplex;` (line 186 in the CUDA 12.9 header), so the type is the same. NVRTC 12.9 (pip `nvidia-cuda-nvrtc-cu12`, what CuPy uses on CUDA; `agent/nvrtc_cmp.py` through ctypes) compiles the old source (with the CUDA include path) and the new source to **byte-identical PTX** at compute_70, compute_80 and compute_90 (1462 bytes each). No NVIDIA GPU run.
- **Other runtime-compiled sources checked** (all `RawKernel`, `RawModule`, `ElementwiseKernel`, `cupy.fuse` and every `#include` in a .py file of the tree): the only CUDA-only header is this one. multigrid.py:794 and multigrid_v3.py:1175, 1261, 1409 include `<cupy/complex.cuh>`, which CuPy ships for both backends and hiprtc resolves (multigrid_v3 tests pass on this GPU). No other source uses `cuDoubleComplex`, `cuCreal`/`cuCimag`, `cuda_fp16`, `cub` or `cooperative_groups`. fci/direct_spin1.py's RawModule, the cupy_helper, multigrid_v3, krhf and cuest_wrapper kernels include nothing. Nothing else to fix.
- Direct check (`agent/repro7.py`): at 7cbd3d2 `indexed_scale` raises `CompileException ... fatal error: 'cuComplex.h' file not found` (`HIPRTC_ERROR_COMPILATION (6)`); at 0647712 it matches NumPy's `a[idx] *= b` exactly (max diff 0.0).

### Build
`USE_HIP=1 GPU_ARCHITECTURES=gfx942 CMAKE_BUILD_ARGS="--parallel 48 --verbose" python setup.py build_py` in projects/gpu4pyscf/src (fresh clone), wrapped in `utils/timeit.sh gpu4pyscf compile`: exit 0 in 140 s, 12 libraries, `--offload-arch=gfx942` and `-disable-machine-licm` (from the committed CMake option) on every compile and link line. The change is Python only, so the libraries equal 7cbd3d2's.

### Affected directories, one pytest process per file (`agent/run.sh`, CI marker selection, four files at a time)
pbc/df, pbc/grad, pbc/scf (36 files). "Before" is a 7cbd3d2 worktree carrying the same built libraries.

| directory | 7cbd3d2 | 0647712 |
|---|---|---|
| pbc/df | 121/21/6/0 | 141/1/6/0 |
| pbc/grad | 163/31/2/0 | 186/8/2/0 |
| pbc/scf | 154/16/2/0 | 155/15/2/0 |
| **total** | **438/68/10/0** (47 at `cuComplex.h`) | **482/24/10/0** (0 at it) |

The 7cbd3d2 counts equal the recorded Step 3 table for these directories. All 47 hiprtc tests now get past the kernel: 44 pass, and **3 newly reached tests miss a finite-difference bound**: test_pbc_grad_krks.py and test_pbc_grad_kuks.py `test_df_rsh_grad` (analytic -2.756104 vs FD -2.756115, 1.08e-5 against delta 1e-5 and 4e-6) and test_pbc_grad_rks.py `test_df_sr_rsh_grad` (3.46e-6 vs 2e-6). Same family as the already failing `test_sr_rsh_grad` (2.5e-6 vs 2e-6, not root-caused at 7cbd3d2): range-separated hybrids with GDF. Not the kernel (exact against NumPy) and not multigrid: the krks case without `multigrid_numint()` misses by 1.10e-5 too (`agent/rsh_fd.py`). Not root-caused; recorded as newly reached. No test that passed at 7cbd3d2 fails now.

### Whole upstream CI selection at 0647712, one pytest process per file
All 254 test files under 42 directories, `utils/timeit.sh gpu4pyscf test`, wall 1499 s: **2218 passed / 39 failed / 109 skipped / 0 errors**. The 42nd directory is gpu4pyscf/sem/scf/test (named `test`, 3 tests, all pass), which the earlier per-directory runner's 41 directories did not include; on the same 2363 tests the result is **2215/39/109/0 against the recorded 2171/83/109/0 at 7cbd3d2**. Every directory other than pbc/df, pbc/grad and pbc/scf has the same counts as the Step 3 table. No timeout, no hang, no sticky HIP error.

The 39, against the Step 3 classification: 7 XC CPU fallback (G), 3 missing d-aug basis (I), 5 upstream HIP design choices, 13 margins/noise/unresolved PBC, the 8 earlier newly reached (soscf 5, gdm_kuhf, sr_rsh_grad, krylov), and the 3 new RSH GDF gradient misses above. 83 - 47 + 3 = 39.

### Standalone measurements for the pull-request branch (upstream master 61c2a1e, flag build)
Four trees, each built alone with upstream's command plus `CMAKE_CONFIGURE_ARGS="-DCMAKE_HIP_FLAGS=-mllvm=-disable-machine-licm -DCMAKE_SHARED_LINKER_FLAGS=-mllvm=-disable-machine-licm"` as for the six (each exit 0, about 143 s): master, master + this commit (the branch tree), and, local only, master + 6a0f3f24 (fix (a)) with and without this commit. One process per file.

| tests | master | master + this | master + (a) | master + (a) + this |
|---|---|---|---|---|
| pbc/{df,grad,scf} | 221/268/10/17 | 221/268/10/17 | 396/97/10/13 | 432/61/10/13 |
| of which at `cuComplex.h` | 0 | 0 | 39 | 0 |
| of which at `nsp_max > 0` (cause A) | 232 | 232 | 0 | 0 |
| scf, dft | 336/12/23/0 | 336/12/23/0 (same 12) | | |

**On gfx942 the fix alone changes no count**: every test that calls `indexed_scale` stops at the ft_ao wave64 assert (cause A) first. With (a) underneath it fixes 36 of the 39 and the other 3 are the RSH misses above; no newly failing test. On 32-wide GPUs (gfx1100, gfx1151) cause A does not exist, so there the hiprtc error should be the first failure on master; not run here (no wave32 GPU in this job). The direct reproducer fails on master and passes on the branch.

### Gates
`jargon.py --port gpu4pyscf`: clean. `prose.py` on both commit bodies: clean. `audit-commits gpu4pyscf`: OK. Integrity: `git -C projects/gpu4pyscf/src status --porcelain` shows only untracked build output.

## Review 2026-11-19 (reviewer, linux-gfx942, fork moat-port @ 0647712 delta from 7cbd3d2) -- REVIEW PASSED

Scope: `git diff 7cbd3d2f..06477124`, one commit (pbc/df/grad/rhf.py `indexed_scale`, `cuDoubleComplex` -> `double2`, `#include <cuComplex.h>` dropped). No findings. The porter's claims were checked independently:
- CUDA unchanged: `typedef double2 cuDoubleComplex;` is at line 186 of the CUDA 12.9 cuComplex.h (cudapip). agent/rhf_{old,new}.py are byte-identical to the 7cbd3d2f and 06477124 blobs; rerunning agent/nvrtc_cmp.py (NVRTC 12.9.86) gives identical 1462-byte PTX at compute_70/80/90.
- No other runtime-compiled source in the tree includes a CUDA-only header or uses cuComplex types: the only `#include` lines in any .py are the four `<cupy/complex.cuh>` (multigrid.py:794, multigrid_v3.py:1175/1261/1409); the remaining kernel sites are `cp.fuse` (gw, pbc/gw, dft/numint), the `__init__` ElementwiseKernel probe, and include-free RawKernel/RawModule sources.
- Upstream convention: d9a78f71 (#1042) replaced `<cuComplex.h>`/`cuDoubleComplex` with `double2` in multigrid_v3 `apply_Gv_1j`/`contract_Gv_1j` the same way.
- Kernel on this GPU (HIP_VISIBLE_DEVICES=1, fresh CuPy cache so hipRTC compiled it): exact against NumPy (max diff 0.0) for (4x8, idx [1,3]), (50x3001, 4 rows; exercises the blockDim stride loop past 1024), (10x1024, all rows) and an empty idx.
- Commit message: title 65 chars, no prefix (shared code, added lines name no HIP/ROCm; correct per the rule), cause/change rationale, "Authored with Claude.", no Co-Authored-By or noreply, ASCII, fenced Test Plan. `jargon.py --port gpu4pyscf` clean, `audit-commits gpu4pyscf` OK, fork tree clean apart from untracked build output.
- Numbers against res/ (junit_sum2.py): before-pbc 438/68/10/0, head-pbc 482/24/10/0, head-all 2218/39/109/0, sa-master-pbc = sa-pr7-pbc 221/268/10/17 with identical failure and error sets, sa-a-pbc 396/97/10/13 -> sa-a7-pbc 432/61/10/13, scf+dft 336/12/23/0 both sides with the same 12. No test fails at head that passed before (fork and standalone (a)+this).
- The 3 newly reached RSH GDF gradient misses (krks/kuks test_df_rsh_grad, rks test_df_sr_rsh_grad) failed at the hipRTC compile before and at an FD bound now; the kernel they newly reach is exact, so the classification "not caused by this change, not root-caused" stands. The no-multigrid 1.10e-5 rerun (agent/rsh_fd.py) was taken as recorded, not repeated.

Not covered: wave32 and Windows have not run 0647712 (validator's job). The pr-1054-hiprtc-cucomplex branch (0e23c1e1) was read only, not reviewed as part of this delta; its Test Plan already carries the standalone numbers above.

## Validation 2026-11-19 (validator, linux-gfx942 MI300X, fork moat-port @ 0647712) -- COMPLETED

Same fleet job as the porter round, after the review of the 7cbd3d2..0647712 delta passed. Evidence: the runs in the porter section "seventh fix" above. projects/gpu4pyscf/src checked out at 0647712 (== head_sha). Built with upstream's documented procedure (`USE_HIP=1 GPU_ARCHITECTURES=gfx942 python setup.py build_py`, no extra configure arguments, `utils/timeit.sh gpu4pyscf compile`) from a fresh clone: 12 libraries for gfx942. The tree built is the head's tree (the commit was made after the build, with no content change). GPU: AMD Instinct MI300X (gfx942:sramecc+:xnack-), `HIP_VISIBLE_DEVICES=1`, TheRock ROCm SDK 10.1.0, CuPy-ROCm 14.2.0, PySCF 2.14.0, pytest 9.2.0.

Result, upstream CI selection, one pytest process per test file over all 254 files (`utils/timeit.sh gpu4pyscf test`): **2218 passed / 39 failed / 109 skipped / 0 errors**, or 2215/39/109/0 over the 2363 tests of the 7cbd3d2 record (2171/83/109/0). Each of the 39 is classified in the porter section (36 from the 7cbd3d2 classification, 3 RSH GDF gradient finite-difference misses newly reached when the hiprtc error went away). No test that passed at 7cbd3d2 fails. No hang, no sticky HIP error.

CUDA no-regression gate at this head: no nvcc on this host. The delta changes no compiled CUDA source (`git diff --stat 7cbd3d2 0647712`: pbc/df/grad/rhf.py only), so the nvcc 12.8.93 build at 7cbd3d2 (porter section of the rescope round) covers every .cu file at this head. The one changed runtime-compiled kernel was compiled with NVRTC 12.9 to PTX byte-identical with the old source at compute_70/80/90 (reviewer reran it).

Other gates: `jargon.py --port gpu4pyscf` clean. Documentation: upstream's README "Building for AMD GPUs (ROCm)" unchanged and still accurate (nothing new is needed to build). Integrity: `git -C projects/gpu4pyscf/src status --porcelain` shows only untracked build output.

Not covered: wave32 (gfx1100, gfx1201) and gfx90a have not run 0647712.

## Validation 2026-11-20 (validator, linux-gfx1201 Radeon AI PRO R9700, fork moat-port @ 0647712) -- VALIDATION FAILED: the gfx12 complex GEMM wrong results are back; a decision for jeff

Same fleet job as the gfx1201 pull-request evidence above (subsection "Radeon AI PRO R9700 (linux-gfx1201, wave32) evidence for the six branches"); environment as recorded there. Dispatched by the selector as `revalidate` (gfx1201 last validated 5a87452). The head moved from 7cbd3d2 to 0647712 (the seventh fix) while this job ran, so both heads were run; the record is for 0647712.

**Build.** projects/gpu4pyscf/src at 06477124 (== head_sha), fresh `build/`, upstream's procedure: `USE_HIP=1 GPU_ARCHITECTURES=gfx1201 CMAKE_BUILD_ARGS=--verbose python setup.py build_py` in `utils/timeit.sh gpu4pyscf compile`. Exit 0, 12 libraries, `--offload-arch=gfx1201` only, `-mllvm -disable-machine-licm` (committed CMake option) on 100/100 HIP compile and 12/12 `--hip-link` lines. Same result at 7cbd3d2.

**Tests.** Upstream CI selection per test directory in `utils/timeit.sh gpu4pyscf test` (agent/runtree2.sh): `python -m pytest <dir> -p no:cpp -p no:cacheprovider -n 4 --dist loadfile -m 'not slow and not benchmark and not special' -k 'not _high_cost' -q -rfEs --tb=short --timeout 1800 --junitxml=...`, `OMP_NUM_THREADS=2`, `PYTHONPATH=<src>`, `LD_LIBRARY_PATH=$R/lib`, outer `timeout 3600` per directory, a CuPy liveness check before each directory. 42 directories (the 41 earlier ones plus gpu4pyscf/sem/scf/test, which the gfx942 round found missing). Counts from junit. Wall 4205 s (4652 s at 7cbd3d2, which shared the GPU with the branch runs).

| head | passed/failed/skipped/errors |
|---|---|
| 7cbd3d2 (41 directories) | 2165/89/109/0 |
| **0647712 (42 directories)** | **2211/46/109/0**; 2208/46/109/0 over the same 2363 tests |
| gfx942 at 0647712, for comparison | 2218/39/109/0 |

Directories that differ between the two heads: pbc/df 119/23/6/0 -> 137/5/6/0, pbc/grad 162/32/2/0 -> 185/9/2/0, pbc/scf 153/17/2/0 -> 154/16/2/0, tdscf 128/4 -> 129/3, plus sem/scf/test 3/0. 36 tests fixed by the seventh commit (34 at `cuComplex.h`, 2 that went on to other failures before), none newly failing apart from one noise-floor test (test_wb97xv_tda, below). No hang, no follow-on HIP error, GPU healthy throughout.

**The 46 failures at 0647712:**
- **gfx12 rocBLAS complex GEMM wrong results (6), the reason for the verdict:** pbc/df test_pbc_aft test_ej_ip1_kpts 11.02 against 1e-8, test_vk_kpts_vs_fft 1.435, test_pbc_df_derivatives test_ejk_derivatives_kpts_with_long_range 7.05e-5 and test_uhf_ejk_derivatives_kpts_with_long_range 4.79e-4; pbc/scf test_pbc_scf_jk test_vk_hermi1_kpts_vs_aft 0.0462; pbc/grad test_pbc_grad_krhf test_krhf_grad_with_pseudo off by 0.0036 to 0.0053 (varies run to run). These are the values the 2026-11-02 root cause recorded at fb95c20/1e6d12c, before the gfx12 split (e1b8041, 5a87452) went in. The rescope (ruling 2026-11-18, carried out 2026-11-19) dropped that split along with the einsum helper it depends on, and ruling 4 of 2026-11-19 holds the einsum call-site rewrite in favour of a rocBLAS fix. The ROCm defect is still present in this host's ROCm 10.1: `cupy` (n,6)@(6,6) complex128 is exact at n = 2097152 and wrong in exactly 64 rows from row 2097152 at n = 2097216. The bug report is filed (deferred `rocblas-complex-gemm-gfx12-grid-y-16bit`). Unmodified upstream master fails the same tests with the same values on this card (master flag build, pull-request section), so none of the seven commits causes them; but the platform returns silently wrong k-point AFT energies and gradients at this head, which 5a87452 did not.
- XC CPU fallback for GKS, cause G (7): pbc/dft test_KGKS, collinear gks/kgks x3, test_veff_vs_cpu; pbc/scf ghf gamma/kpoint_hf_conversion.
- d-aug-cc-pvdz missing from PySCF 2.14 (3): df test_general_contraction, scf test_rhf_df_against_qchem, tdscf test_rtda_ris_diffuse.
- Upstream's HIP design choices (5): pbc/scf test_get_rho_{rhf,krhf,uhf,kuhf}_built (multigrid not selected on HIP), pbc/x2c test_to_cpu.
- Margins and unresolved PBC tests listed on gfx942 (11): df test_j_energy_per_atom 1.07e-12; pbc/df test_ft_ao_strain_deriv 4.52e-7 against 3e-8 (larger than gfx942's 3.77e-8; same on unmodified master here; no big-n complex GEMM in it); pbc/dft test_scf_2d_against_fft 5.4e-7; slabdipole test_automatic_cut_and_scanner 1.36e-5 and test_scf_finite_difference; slabgate test_fractional_scf_finite_difference; test_multigrid_image_boundary_strain_deriv 0.0717; ghf test_gamma/kpoint_scf_properties[gdf]; test_pbc_gdm_krks_uniform_grid 2.7e-9; x2c test_sfx2c1e_cart 5.98e-11.
- Newly reached on gfx942 at 7cbd3d2 (8): pbc/scf test_pbc_soscf nr_krhf/nr_kuhf/nr_krks_lda/nr_krks_rsh/nr_kuks_lda (about 1e-8 from their hard-coded references, the gfx942 values to all digits); test_pbc_gdm_kuhf 2.5e-8; test_sr_rsh_grad 2.5e-6; tdscf test_krylov_eigenvalue 1.336e-5.
- RSH GDF gradient misses reached through the seventh fix (3): krks and kuks test_df_rsh_grad 1.08e-5, rks test_df_sr_rsh_grad 3.46e-6 (the gfx942 values).
- gfx1201 convergence and noise floor (3): scf test_gdm_rhf 5.89e-8 against 5e-8 (passes in some runs here, never seen on gfx942); properties test_raman_hf_densityfitting (`assert mf.converged`, raman.py:100; fails on unmodified master alone too, 2 of 2); tdscf test_wb97xv_tda (`test_tdrks_vv10.py` alone at this head: 3/0, then 2/1; at 7cbd3d2 its _triplet twin failed in the tree run instead). test_rtddft_ris_diffuse failed at 7cbd3d2 in the tree run and on master alone, and passed in this run.

**Gates.** CUDA no-regression compile: recorded at this head (nvcc 12.8 at 7cbd3d2 plus NVRTC for the 0647712 kernel, gfx942 validation section); not repeated (no CUDA toolkit needed here). `python3 utils/jargon.py --port gpu4pyscf`: clean (after creating the local `master` branch in the fork clone, which the tool needs). Documentation: upstream's README ROCm section, unchanged. Integrity: `git -C projects/gpu4pyscf/src status --porcelain` empty (the test-generated from_h5.xyz removed).

**Verdict and why.** `set-state gpu4pyscf linux-gfx1201 validation-failed` at 0647712. The build and the rest of the GPU run are fine, and nothing in the seven commits is at fault. But a validator marks `completed` only for a real pass, and this head returns wrong k-point AFT results on gfx12. `--gate` does not apply because the failure is in the GPU run. A waiver does not apply either: the obstacle is a ROCm library defect, not the operating system. linux-gfx1201 is not a required gate (wave32 can be satisfied by linux-gfx1100, which has not run 0647712 yet).

**For jeff (the porter must not act before this is ruled):** the selector now offers a porter for linux-gfx1201. There is nothing for a porter to do inside the current rulings, because the fix is exactly the held work. The choices:
1. Bring back a gfx12 complex GEMM workaround as an eighth small pull request. Our old e1b8041 + 5a87452 split depends on the held local einsum helper, so it would need rewriting over plain `cupy.matmul`/`einsum` chunking of the n dimension below 2^21 (only complex dtypes, only gfx12). It would be the first pull request that works around a ROCm library defect rather than a gpu4pyscf one.
2. Ship without it: record `set-blocked gpu4pyscf linux-gfx1201 '<reason>'` with the reason (rocBLAS complex GEMM on gfx12, filed upstream), which lets pr-ready pass for this platform once wave32 is satisfied elsewhere.
3. Wait for the rocBLAS fix. Then revalidate gfx1201 on a ROCm that has it.

## Ruling 2026-11-20 (jeff): the gfx12 complex GEMM workaround becomes an eighth pull request

jeffdaily ruled on 2026-11-20, answering the three choices of the gfx1201 validation above: "send the seven as they are and bring the workaround back as an eighth pull request, rewritten without the held helper". So the seven `pr-1054-*` fixes go upstream unchanged; the gfx12 complex GEMM workaround returns as an eighth fix written over plain CuPy calls; the local einsum helper and its call-site rewrites stay held (he prefers a rocBLAS fix for those), and no part of them comes back. For the eighth draft: no `[ROCm]` prefix in the pull-request title (the commit keeps it), closing lines "Part of #1054." and the Claude Code sentence of the 2026-11-19 ruling, and the body says plainly that this works around a rocBLAS defect and when it can be removed.

## Porter 2026-11-20 (porter, linux-gfx1201 R9700, fork moat-port @ 0647712, NOTHING committed or pushed) -- eighth fix: gfx12 complex GEMM split over plain CuPy calls; STOPPED: the pinned GPU wedged

Dispatched by jeff with the ruling above. Took the lock (`set-state gpu4pyscf linux-gfx1201 porting`, from validation-failed). Fleet job on the R9700 host, `HIP_VISIBLE_DEVICES=0` from the dispatcher, all GPU work under `ulimit -c 0`. TheRock ROCm SDK 10.1.0 pip (HIP 7.16.26385, rocBLAS 5.7.0.39d8d603, AMD clang 24.0.0), no /opt/rocm, `LD_LIBRARY_PATH=$R/lib`. Job venv: the 2026-11-19 set (numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, MCFun 0.2.6, h5py 3.16.0, pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0), cmake 3.31.6 from the venv. Fresh fork clone, `protect-fork` run. Head build: `USE_HIP=1 GPU_ARCHITECTURES=gfx1201 CMAKE_BUILD_ARGS=--verbose python setup.py build_py` (`utils/timeit.sh gpu4pyscf compile`), exit 0 in 176 s, 12 libraries, `--offload-arch=gfx1201` only, `-disable-machine-licm` (committed option) on 100/100 compile and 12/12 link lines. Scratch under the fleet job directory (`agent/`, `res/`, `w/`, `logs/`), not durable.

### Reproduced at 0647712, and the installed ROCm is not fixed
- Smallest case (`agent/repro.py`): `cupy` `(n, k) @ (k, m)` on this GPU. complex128: n = 2097152 exact; n = 2097153 one wrong row, first wrong row 2097152; n = 2097216 64 wrong rows; n = 4194404 2097252 wrong rows. complex64 the same (first wrong row 2097152). float64 and float32 exact at every n up to 4194404. Independent of k and m (k = m = 1, 2; k = 64, m = 128: still exactly one wrong row at n = 2097153). The large dimension as the result's column count instead, `(6, 6) @ (6, 2097216)`, is exact (5.6e-16): only rocBLAS's n (the row count of the row-major result) is affected.
- So the trigger is: complex dtype (zgemm/cgemm, through `gemm_strided_batched_ex` with `f64_c`/`f32_c` here), rocBLAS n > 2^21, on gfx12. The rows from index 2^21 on are never written. rocBLAS 5.7.0.39d8d603 in this host's ROCm 10.1.0 is the build of the 2026-11-02 root cause; the defect is unchanged. ROCm/rocm-libraries#14983 is open, and none of its 10 comments reports a rocBLAS fix (rocSOLVER and rocSPARSE fixes are discussed there). So the work went ahead.
- The six tests at 0647712, one pytest process per file (`agent/six.sh`): all six fail with the validation's values (test_ej_ip1_kpts 11.0211, test_vk_kpts_vs_fft 1.43503, test_ejk_derivatives_kpts_with_long_range 7.047e-5, test_uhf_ejk_derivatives_kpts_with_long_range 4.790e-4, test_vk_hermi1_kpts_vs_aft 0.0462, test_krhf_grad_with_pseudo 0.0155 vs 0.0201 in that run).

### Where gpu4pyscf makes the affected products
Found with two independent logs on the six tests: rocBLAS's own call log (`ROCBLAS_LAYER=2`, `ROCBLAS_LOG_BENCH_PATH` per file, `agent/scanrb.py` lists complex calls with n > 2^21) and a pytest plugin wrapping `cupy.einsum`/`matmul`/`dot` that records the calling gpu4pyscf line and operand shapes (`agent/plug/cgemmlog.py`). They agree call for call:

| test file | complex calls with rocBLAS n > 2^21 (m, n, k) | gpu4pyscf line |
|---|---|---|
| test_pbc_aft.py | 4 x (6, 3515625, 6), 1 x (6, 5334336, 6) | pbc/df/ft_ao.py:601 `contract('Lk,pLqG->kpqG', expLk, out, out=tmp)` |
| test_pbc_df_derivatives.py | 16 x (6, 3272481, 6) | pbc/df/grad/krhf.py:443, :445 and pbc/df/grad/kuhf.py:447, :449 (`'Lk,kpqG->LqpG'`, `'Lk,kpqG->LpqG'`), 4 each |
| test_pbc_grad_krhf.py | 52 x (2, 6892100, 2) | pbc/df/ft_ao.py:601 |
| test_pbc_scf_jk.py | 6 x (3, 4194304, 3) | pbc/df/ft_ao.py:601 |

79 calls, two code sites (the krhf/kuhf pair is one site in two files). n = nao*nao*nGv in every case (the free size of the large operand). A trap worth keeping: pbc/df/rsdf_builder.py:1029 `contract('iLjk,LK->Kijk', cderi, expLk_j)` also has a free size of 3272481 in the derivative tests, but CuPy maps it to rocBLAS **m** = 3272481, n = 6 (logged), which is not affected, and it is correct on this GPU (8.9e-16 against NumPy). My first cut patched it by mistake; the rocBLAS log corrected that before anything was committed.

Wider audit (`agent/plug/cgemmaudit.py`, every pbc test directory, CI selection, per directory `-n 4 --dist loadfile`): every complex two-operand product whose larger free size exceeds 2^19, per site, largest seen: ft_ao.py:601 6892100; grad/krhf.py:443/445 and kuhf.py:447/449 3272481; rsdf_builder.py:1029 3272481 (m side); aft_jk.py:642 and :651 (`'Lk,kjig->Ljig'`, `'Lk,kjig->Lijg'` in the AFT exchange strain derivative) 1638400. Nothing else passes 2^19 in the tests. But aft_jk.py:642/651 have n = nao^2 * nGv with nGv capped at 16384, so they pass 2^21 from nao = 12, and other G-blocked products (aft_jk.py:267/277/300 `'ngij,snjk->sngik'` and friends, n = nGv*nao) can pass it for large bases. **The eighth fix covers what the test suite drives past the limit, not every product that can pass it**; covering all of them would need a guard in the one function every contraction goes through, which is the held design. For jeff to weigh.

### Change (not yet committed): pbc/df/ft_ao.py, pbc/df/grad/krhf.py, pbc/df/grad/kuhf.py, +55/-7
- ft_ao.py, beside the other module constants: `COMPLEX_GEMM_MAX_N` (None, or `1 << 21` when `cp.cuda.runtime.is_hip` and `gpu_specs.get('gcnArchName', b'').startswith(b'gfx12')`), with a comment naming the defect in plain words and the public issue, and `complex_gemm_blocks(n0, n1, n2)`, which yields (i0, i1, k0, k1) blocks of axes 0 and 2 of an (n0, n1, n2) array with at most `COMPLEX_GEMM_MAX_N` elements each (axis 0 first; axis 2 too only when one row is wider than the limit).
- The three call sites keep their line verbatim in an `else:` branch and, when `COMPLEX_GEMM_MAX_N` is set and nao*nao*nGv exceeds it, run the same `contract` on slices of the large operand and of the output. krhf/kuhf do the `'->LqpG'` loop to completion before the `beta=1` `'->LpqG'` loop: interleaving them per block would accumulate into entries the first product has not written yet.
- **GPU check: cheap and robust.** `gpu_specs` is `__config__.props`, device 0's properties, already read at import and already imported by ft_ao.py (upstream sizes several things from it), so the check costs nothing. CuPy-ROCm returns `gcnArchName` as bytes (`b'gfx1201'` here). Every gfx12 target reads work-group IDs y/z as 16 bits: device ISA of a kernel indexing `blockIdx.y`/`z`, built with this SDK's clang (`agent/isa/`): gfx1200 and gfx1201 `s_and_b32 s2, ttmp7, 0xffff` / `s_lshr_b32 s3, ttmp7, 16`, gfx1250 the same plus cluster arithmetic; gfx1100, gfx942, gfx950 take them as full SGPRs. So the prefix `gfx12` is right, not just gfx1201. Limitation: a host mixing gfx12 with other GPUs is judged by device 0, like upstream's other `__config__` settings.
- **Nothing on CUDA, and how that is known:** on CUDA `cp.cuda.runtime.is_hip` is False, so `COMPLEX_GEMM_MAX_N` is None and each site runs its original line in the `else:` branch; `complex_gemm_blocks` is never called. No compiled source changes. Not run on an NVIDIA GPU.
- Cost if it were applied on every HIP device instead: the split itself costs what the timing below shows, about nothing; the gate is there because the defect is gfx12-only, not for speed.
- Lint: ruff 0.15 (the version upstream's lint workflow pins) with both workflow invocations, and flake8 with the repository config: clean, as on the base.

### Timing of one affected call (`agent/bench.py`, R9700, the product alone, median of 10, one call vs split; error against NumPy)
| product | n | one call | split |
|---|---|---|---|
| `'Lk,pLqG->kpqG'` nk 6, nao 15, nG 15625 | 3515625 | 15.21 ms, err 1.5 | 15.65 ms (2 blocks), 6.7e-16 |
| nk 6, nao 24, nG 9261 | 5334336 | 25.20 ms, err 1.4 | 23.52 ms (3), 5.6e-16 |
| nk 3, nao 16, nG 16384 | 4194304 | 17.53 ms, err 0.82 | 10.82 ms (2), 3.3e-16 |
| nk 2, nao 10, nG 68921 | 6892100 | 11.16 ms, err 0.64 | 9.98 ms (4), 1.2e-16 |
| nk 2, nao 10, nG 16384 (below the limit, not split) | 1638400 | 2.51 ms | 2.36 ms (1) |
| nk 8, nao 40, nG 16384 | 26214400 | 1006.5 ms, err 2.0 | 239.6 ms (14), 1.1e-15 |
`complex_gemm_blocks(3, 5, 2**20)` (one row wider than the limit): 9 blocks, largest 2097150 elements.

### Results with the change (worktree at 0647712 plus the diff, the head's built libraries)
- The six tests: **6 passed** (plus the two `..._long_range1` siblings the `-k` also selects), wall 24 s. rocBLAS log: **0** complex calls with n > 2^21 in the four files (79 before).
- Affected directories, one pytest process per file (`agent/runfiles.sh`, CI marker selection, three files at a time per tree, the two trees side by side):

| directory | 0647712 | with the change |
|---|---|---|
| pbc/df (7 files) | 137/5/6/0 | **141/1/6/0** |
| pbc/grad (18 files) | 185/9/2/0 | **186/8/2/0** |
| pbc/scf (11 files) | incomplete (GPU wedged, below) | incomplete |

Both "before" rows equal the gfx1201 validation's per-directory counts at 0647712. The failures removed are exactly the five targets in these directories; the 1 + 8 left are identical by name and value on both sides (test_ft_ao_strain_deriv 4.52e-7; krks/kuks test_df_rsh_grad, rks test_df_sr_rsh_grad, krks test_sr_rsh_grad; slabdipole x2, slabgate; test_multigrid_image_boundary_strain_deriv 0.0717). pbc/scf before the wedge: test_pbc_scf_ghf 18/4 both sides, test_pbc_scf_hf 18/2/1 with the change; the sixth target (test_vk_hermi1_kpts_vs_aft) passed in the six-test run.

### The wall: the pinned GPU wedged at about 19:35 UTC and did not recover
Six pytest processes (three per tree) in pbc/scf stopped making progress at about 19:35 UTC (test_pbc_gdm, test_pbc_scf_diffuse_orbital and test_pbc_scf_hf on 0647712; test_pbc_gdm, test_pbc_scf_diffuse_orbital and test_pbc_scf_j_engine with the change), each at 100% CPU. The unmodified tree hung the same way as the changed one, so the change is not the cause. amd-smi showed the card at 100% GFX activity with little memory in use. SIGABRT faulthandler stacks: pbc/dft/krks.py:73 `get_veff` inside the GDM solver; cupy/fft `_get_cufft_plan_nd` from pbc/df/fft_jk.py:192; cupy `_compile_with_cache_hip` -> `mod.load` (`hipModuleLoadData`). After killing all six, with no process on the card and 57 MB of VRAM in use, `hipMalloc` still returns at once, but `hipMemcpy` of 1 MB host to device and `hipModuleLoadData` never return (also with a fresh `CUPY_CACHE_DIR`). A poller retrying that memcpy every 150 s (`agent/gpupoll.sh`) saw it hang on all 45 tries, 19:58 to 21:48 UTC. GFX activity drifted from 100% down to 0-2%. No reset was attempted: passwordless sudo exists on the host, but resetting a consumer card can take the driver down for every job on the host, so it is jeff's call. One diagnostic touched another card: a single 1 MB memcpy with `HIP_VISIBLE_DEVICES=1` returned at once, which shows the wedge is confined to the pinned card; that card belongs to the running espresso job (found out afterwards), and nothing else was run on it. This is the second wedge of this kind on these cards (the gfx1100 evaluation of 2026-11-19 wedged during hessian/tests, and the 2026-11-19 gfx1201 job recorded an intermittent `hipModuleLoadData` hang under load). Six concurrent test processes on one card may be what triggers it; a rerun should use two or three.

**Needed from a person: reset or reboot this host's R9700 behind HIP device 0 of this job (amd-smi GPU 3, BDF not recorded) before the next gfx1201 job.**

### Not done (everything below needs a working GPU)
1. pbc/scf before/after, then commit on `moat-port` (message below, `@@COUNTS@@` filled) and push, `advance-head`, `delta-ported`.
2. Whole upstream CI selection at the new head, one pytest process per file, against 0647712 (2211/46/109/0 per directory): not run.
3. `pr-1054-gfx12-complex-gemm`: worktree cut from upstream master **61c2a1e4** (still upstream's tip at 20:00 UTC, `git ls-remote`; it has not moved), the diff applies cleanly, flag build done (exit 0 in 176 s, 12 libraries, flag on 100/100 and 12/12; master flag build likewise, 190 s). Not committed, not tested alone, not pushed.
4. Reviewer for the one-commit delta, validator on gfx1201 at the new head. Owed afterwards: an MI300X (gfx942) run of the new head (the change is inert there: `COMPLEX_GEMM_MAX_N` is None), and wave32 by gfx1100.

State left: stage `porting`, lock held by linux-gfx1201 (the next gfx1201 job resumes it with `set-state gpu4pyscf linux-gfx1201 porting`). head_sha 0647712; nothing pushed to the fork; `projects/gpu4pyscf/src` clean at 0647712. No GitHub write.

### The change, exactly (`git diff 06477124`, also applies to upstream master 61c2a1e4 unchanged)
```diff
diff --git a/gpu4pyscf/pbc/df/ft_ao.py b/gpu4pyscf/pbc/df/ft_ao.py
index b6815195..f9324403 100644
--- a/gpu4pyscf/pbc/df/ft_ao.py
+++ b/gpu4pyscf/pbc/df/ft_ao.py
@@ -56,6 +56,24 @@ GOUT_WIDTH = 30
 THREADS = 256
 POOL_SIZE = 65536
 
+# On gfx12 GPUs, rocBLAS complex GEMM leaves the columns from n = 2**21 on of the
+# result unwritten and still reports success: the kernel indexes its n tiles
+# with a 16-bit work-group ID (ROCm/rocm-libraries#14983). Complex products
+# that can be wider than that are split below it. Remove this and its uses
+# once rocBLAS is fixed.
+COMPLEX_GEMM_MAX_N = None
+if cp.cuda.runtime.is_hip and gpu_specs.get('gcnArchName', b'').startswith(b'gfx12'):
+    COMPLEX_GEMM_MAX_N = 1 << 21
+
+def complex_gemm_blocks(n0, n1, n2):
+    '''Blocks (i0, i1, k0, k1) of axes 0 and 2 of an (n0, n1, n2) array, each
+    with at most COMPLEX_GEMM_MAX_N elements'''
+    blk0 = max(1, COMPLEX_GEMM_MAX_N // (n1 * n2))
+    blk2 = min(n2, COMPLEX_GEMM_MAX_N // n1)
+    for i0, i1 in lib.prange(0, n0, blk0):
+        for k0, k1 in lib.prange(0, n2, blk2):
+            yield i0, i1, k0, k1
+
 def ft_aopair(cell, Gv, kpti_kptj=None, q=None):
     if kpti_kptj is None:
         kptj = np.zeros((1, 3))
@@ -598,7 +616,13 @@ class FTOpt:
                     expLk = cp.exp(1j*asarray(self.bvkmesh_Ls).dot(kpts.T))
                 nkpts = expLk.shape[1]
                 tmp = ndarray((nkpts,nao,nao,nGv), dtype=out.dtype, buffer=out_buf[1])
-                out = contract('Lk,pLqG->kpqG', expLk, out, out=tmp)
+                if COMPLEX_GEMM_MAX_N is not None and nao*nao*nGv > COMPLEX_GEMM_MAX_N:
+                    for p0, p1, g0, g1 in complex_gemm_blocks(nao, nao, nGv):
+                        contract('Lk,pLqG->kpqG', expLk, out[p0:p1,:,:,g0:g1],
+                                 out=tmp[:,p0:p1,:,g0:g1])
+                    out = tmp
+                else:
+                    out = contract('Lk,pLqG->kpqG', expLk, out, out=tmp)
                 if (kj_idx is not None and
                     self.permutation_symmetry and not ki_kj_identical):
                     # Using the identity FW(i[ki], j[kj], G+q) == FW(j[-kj], i[-ki], G+q),
diff --git a/gpu4pyscf/pbc/df/grad/krhf.py b/gpu4pyscf/pbc/df/grad/krhf.py
index 7879e3ac..865ecb6c 100644
--- a/gpu4pyscf/pbc/df/grad/krhf.py
+++ b/gpu4pyscf/pbc/df/grad/krhf.py
@@ -440,9 +440,21 @@ def _get_ejk_derivatives(int3c2e_opt, dm, kpts=None, hermi=0, j_factor=1., k_fac
                 contract('kijG,kpi->kpjG', dm_ooG, dm_factor_r, out=tmp)
                 contract('kpjG,kqj->kpqG', tmp, dm_factor_l[kj_idx], -.5*k_factor, out=dm_vG)
                 LpqG = ndarray((bvk_ncells,nao,nao,nGv), dtype=np.complex128, buffer=scratch2)
-                contract('Lk,kpqG->LqpG', expLk[:,kj_idx], dm_vG, out=LpqG)
-                if ft_opt.permutation_symmetry:
-                    contract('Lk,kpqG->LpqG', expLk_conj, dm_vG, beta=1, out=LpqG)
+                if (ft_ao.COMPLEX_GEMM_MAX_N is not None and
+                    nao*nao*nGv > ft_ao.COMPLEX_GEMM_MAX_N):
+                    blocks = list(ft_ao.complex_gemm_blocks(nao, nao, nGv))
+                    expLk_j = expLk[:,kj_idx]
+                    for i0, i1, g0, g1 in blocks:
+                        contract('Lk,kpqG->LqpG', expLk_j, dm_vG[:,i0:i1,:,g0:g1],
+                                 out=LpqG[:,:,i0:i1,g0:g1])
+                    if ft_opt.permutation_symmetry:
+                        for i0, i1, g0, g1 in blocks:
+                            contract('Lk,kpqG->LpqG', expLk_conj, dm_vG[:,i0:i1,:,g0:g1],
+                                     beta=1, out=LpqG[:,i0:i1,:,g0:g1])
+                else:
+                    contract('Lk,kpqG->LqpG', expLk[:,kj_idx], dm_vG, out=LpqG)
+                    if ft_opt.permutation_symmetry:
+                        contract('Lk,kpqG->LpqG', expLk_conj, dm_vG, beta=1, out=LpqG)
                 if j_factor != 0 and kp == 0:
                     vG = auxvec.dot(auxG_conj) * j_factor
                     if ft_opt.permutation_symmetry:
diff --git a/gpu4pyscf/pbc/df/grad/kuhf.py b/gpu4pyscf/pbc/df/grad/kuhf.py
index c3a5de4e..9135600b 100644
--- a/gpu4pyscf/pbc/df/grad/kuhf.py
+++ b/gpu4pyscf/pbc/df/grad/kuhf.py
@@ -444,9 +444,21 @@ def _get_ejk_derivatives(int3c2e_opt, dm, kpts=None, hermi=0, j_factor=1., k_fac
                 contract('skijG,skpi->skpjG', dm_ooG, dm_factor_r, out=tmp)
                 contract('skpjG,skqj->kpqG', tmp, dm_factor_l[:,kj_idx], -k_factor, out=dm_vG)
                 LpqG = ndarray((bvk_ncells,nao,nao,nGv), dtype=np.complex128, buffer=scratch2)
-                contract('Lk,kpqG->LqpG', expLk[:,kj_idx], dm_vG, out=LpqG)
-                if ft_opt.permutation_symmetry:
-                    contract('Lk,kpqG->LpqG', expLk_conj, dm_vG, beta=1, out=LpqG)
+                if (ft_ao.COMPLEX_GEMM_MAX_N is not None and
+                    nao*nao*nGv > ft_ao.COMPLEX_GEMM_MAX_N):
+                    blocks = list(ft_ao.complex_gemm_blocks(nao, nao, nGv))
+                    expLk_j = expLk[:,kj_idx]
+                    for i0, i1, g0, g1 in blocks:
+                        contract('Lk,kpqG->LqpG', expLk_j, dm_vG[:,i0:i1,:,g0:g1],
+                                 out=LpqG[:,:,i0:i1,g0:g1])
+                    if ft_opt.permutation_symmetry:
+                        for i0, i1, g0, g1 in blocks:
+                            contract('Lk,kpqG->LpqG', expLk_conj, dm_vG[:,i0:i1,:,g0:g1],
+                                     beta=1, out=LpqG[:,i0:i1,:,g0:g1])
+                else:
+                    contract('Lk,kpqG->LqpG', expLk[:,kj_idx], dm_vG, out=LpqG)
+                    if ft_opt.permutation_symmetry:
+                        contract('Lk,kpqG->LpqG', expLk_conj, dm_vG, beta=1, out=LpqG)
                 if j_factor != 0 and kp == 0:
                     vG = auxvec.dot(auxG_conj) * j_factor
                     if ft_opt.permutation_symmetry:
```

### Commit message for `moat-port` and the pull-request branch (draft; `@@COUNTS@@` to be filled with the pbc/df, pbc/grad, pbc/scf before/after counts)
````text
[ROCm] Split wide complex k-point products on gfx12 GPUs

On gfx12 GPUs (Radeon RX 9000 series, Radeon AI PRO R9700), several k-point AFT and GDF results are wrong without any error. On an R9700, test_ej_ip1_kpts in test_pbc_aft.py misses by 11.0 and test_vk_kpts_vs_fft by 1.4, test_ejk_derivatives_kpts_with_long_range in test_pbc_df_derivatives.py and its UHF version by 7.0e-5 and 4.8e-4, test_vk_hermi1_kpts_vs_aft in test_pbc_scf_jk.py by 0.046, and test_krhf_grad_with_pseudo in test_pbc_grad_krhf.py by about 0.005.

Cause: a rocBLAS defect, not a gpu4pyscf one. On these GPUs, rocBLAS complex GEMM (zgemm and cgemm, also through gemm_ex) with n > 2**21 leaves every column from 2**21 on unwritten and returns success. Its complex GEMM kernel places the n tiles of 32 columns in grid y, and gfx12 passes the work-group IDs y and z to the kernel as 16-bit values, so the tiles past 65536 * 32 = 2**21 never run. Real-valued GEMMs are not affected. It is reported as ROCm/rocm-libraries#14983. The k-point transforms `contract('Lk,pLqG->kpqG', ...)` in FTOpt (pbc/df/ft_ao.py) and `contract('Lk,kpqG->LqpG', ...)` / `'Lk,kpqG->LpqG'` in the k-point GDF ejk derivatives (pbc/df/grad/krhf.py, kuhf.py) reach rocBLAS with n = nao*nao*nGv, between 3.3 and 6.9 million in these tests.

Change: on HIP devices whose gcnArchName starts with gfx12 (from the device properties `__config__` already reads), these products are split along the first AO axis, and also along G when a single AO row is wider than 2**21, so that no call exceeds 2**21. Each piece is the same `contract` call on slices of the operands and of the output. Other GPUs and CUDA run the existing line unchanged, because COMPLEX_GEMM_MAX_N stays None there. When rocBLAS is fixed, COMPLEX_GEMM_MAX_N, complex_gemm_blocks and the three branches that use them can be deleted.

Cost on the R9700, the product alone (median of 10): n = 3.5 million 15.2 -> 15.7 ms, 5.3 million 25.2 -> 23.5 ms, 6.9 million 11.2 -> 10.0 ms, 26 million 1007 -> 240 ms (the single call is slow at that size).

Authored with Claude.

Test Plan:

On a Radeon AI PRO R9700 (gfx1201), ROCm 10.1.0, CuPy 14.2.0, PySCF 2.14.0, CI marker selection, one pytest process per test file:

```
pytest gpu4pyscf/pbc/df/tests/test_pbc_aft.py -p no:xdist -m 'not slow and not benchmark and not special' -k 'not _high_cost'
```

and likewise for every test file in gpu4pyscf/pbc/df, gpu4pyscf/pbc/grad and gpu4pyscf/pbc/scf.

@@COUNTS@@

With `ROCBLAS_LAYER=2`, rocBLAS logs no complex GEMM with n > 2**21 from the six tests after the change (79 before).
````
`jargon.py` and `prose.py`: clean on this text.

### (h) gfx12 rocBLAS complex GEMM: split wide complex k-point products (draft, added 2026-11-20 per jeff's ruling)
- Branch `pr-1054-gfx12-complex-gemm`, to be cut from upstream master 61c2a1e4 (unmoved as of 20:00 UTC), one commit. Not yet pushed; standalone counts pending (see "Not done").
- Title has no prefix, per the 2026-11-19 ruling; the commit title keeps `[ROCm]` (its added lines name HIP and gfx12).
- `@@TABLE@@`: master vs this branch, flag build, one process per file, for pbc/df, pbc/grad and pbc/scf, plus the six tests by name. `@@OTHERGPU@@`: an MI300X (gfx942) run showing no change there, if jeff wants the same two-GPU evidence as the other seven.
- `prose.py` and `jargon.py`: clean on this draft.

````markdown
Title: Split wide complex k-point products on gfx12 GPUs

On gfx12 GPUs (Radeon RX 9000 series, Radeon AI PRO R9700), several k-point AFT and GDF results are silently wrong. On an R9700, test_ej_ip1_kpts in test_pbc_aft.py misses by 11.0 and test_vk_kpts_vs_fft by 1.4, test_ejk_derivatives_kpts_with_long_range in test_pbc_df_derivatives.py and its UHF version by 7.0e-5 and 4.8e-4, test_vk_hermi1_kpts_vs_aft in test_pbc_scf_jk.py by 0.046, and test_krhf_grad_with_pseudo in test_pbc_grad_krhf.py by about 0.005. No error is raised.

This works around a rocBLAS defect, not a problem in gpu4pyscf. On these GPUs, rocBLAS complex GEMM (zgemm and cgemm, also through gemm_ex) with n > 2**21 leaves every column from 2**21 on unwritten and returns success; real-valued GEMMs are not affected. Its complex GEMM kernel places the n tiles of 32 columns in grid y, and gfx12 passes the work-group IDs y and z to the kernel as 16-bit values, so the tiles past 65536 * 32 = 2**21 never run. It is reported as ROCm/rocm-libraries#14983. The k-point transforms `contract('Lk,pLqG->kpqG', ...)` in FTOpt (pbc/df/ft_ao.py) and `contract('Lk,kpqG->LqpG', ...)` / `'Lk,kpqG->LpqG'` in the k-point GDF ejk derivatives (pbc/df/grad/krhf.py, kuhf.py) reach rocBLAS with n = nao*nao*nGv, between 3.3 and 6.9 million in these tests.

Change: on HIP devices whose gcnArchName starts with gfx12 (from the device properties `__config__` already reads), these products are split along the first AO axis, and also along G when a single AO row is wider than 2**21, so no call exceeds 2**21. Each piece is the same `contract` call on slices of the operands and the output. Other GPUs and CUDA run the existing line unchanged, because COMPLEX_GEMM_MAX_N stays None there. The split costs at most 3% on the R9700 at the sizes the tests reach (the product alone, median of 10: n = 3.5 million 15.2 -> 15.7 ms, 5.3 million 25.2 -> 23.5 ms, 6.9 million 11.2 -> 10.0 ms; at 26 million the single call takes 1007 ms and the split 240 ms).

This can be removed once a ROCm release ships a rocBLAS that writes all columns on gfx12: delete COMPLEX_GEMM_MAX_N, complex_gemm_blocks and the three branches that use them. Until then it covers the products the test suite drives past 2**21; other complex products in the k-point AFT code can pass that width for larger systems than the tests use.

Test plan, Radeon AI PRO R9700 (gfx1201), ROCm 10.1.0, CuPy 14.2.0, PySCF 2.14.0, CI marker selection, one pytest process per test file:

@@TABLE@@

With `ROCBLAS_LAYER=2`, rocBLAS logs 79 complex GEMM calls with n > 2**21 from these six tests on master and none on this branch.

@@OTHERGPU@@

Part of #1054.

This pull request was prepared with Claude Code (Anthropic), which wrote the change and ran the tests on our hardware; I read and approved it before opening.
````

## Ruling 2026-11-20 (jeffdaily): the three dropped differences

jeffdaily ruled on 2026-11-20, in the request that dispatched the round below, on the three entries of the porter's "DROPPED, not in upstream and not held (jeff to decide later)" table (Porter 2026-11-19 section): the **64-bit wave64 lane mask in the J-engine** (old commit 45d80530) goes upstream as one more small pull request under issue 1054, cut from upstream master by itself like (a) to (h); the **HIP stack-size trim** (`hipDeviceSetLimit(hipLimitStackSize, 128)`, old commit c073679) and the **`-ffp-contract=on` flag** (old commit 8cb88067) are **dropped for good** (no failing case, no measurement). The same rulings as for (a) to (h) apply to the draft: no `[ROCm]` prefix in the pull-request title, #1055 named by number for the compiler flag, and the closing lines "Part of #1054." and the Claude Code disclosure sentence.

## Pull request preparation (i), 2026-11-20 (fleet job, linux-gfx942 MI300X, upstream master 61c2a1e) -- J-engine lane mask

A parallel fix branch, not a pipeline round: no stage, lock, head or platform record was changed, and the fork's `moat-port` was not touched (06477124 before and after; another job holds the porting lock for the eighth fix). The only GitHub write was pushing `pr-1054-md-j-lane-mask` to AMD-Ecosystem/gpu4pyscf. No pull request opened, nothing posted on issue 1054. GPU work ran under `ulimit -c 0` on the dispatcher's `HIP_VISIBLE_DEVICES=0`. Scratch under the fleet job's `agent_space/g/` (not durable): `build.sh`, `run.sh`, `junit_sum.py`, `ir.sh`, `assert_build.sh`, `jrepro.py`, `jtime.py`, `nv/nvrtc_ptx.py`.

### Environment
MI300X (gfx942:sramecc+:xnack-), TheRock ROCm SDK 10.1.0 pip (AMD clang 24.0.0), cmake 3.28.3 from /usr/bin. Job venv: numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, MCFun 0.2.6, pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0 (the set of (a) to (g)); for the CUDA comparison nvidia-cuda-nvrtc-cu12 12.9.86 (plus the 12.9 runtime, cccl and nvcc wheels, unused in the end).

### The defect, checked against upstream master 61c2a1e (unchanged since the 2026-11-19 review; `git ls-remote` before the push)
- `gpu4pyscf/lib/gvhf-md/md_contract_j.cu:101` (md_j_1dm_kernel) and `:431` (md_j_4dm_kernel): `int lane_id = t_id % warpSize; int group_id = lane_id / threadsx; unsigned int mask = ((1 << threadsx) - 1) << group_id * threadsx;`. The line numbers in the request were right. Consumers: `__shfl_down_sync(mask, ...)` at :335, :677, :717-718, :776-779, as the review said.
- `threadsx` is `scheme[0]` = `ij` from `_md_j_engine_quartets_scheme` (scf/j_engine.py:320): at most 16 (nsq <= 256, kl = nearest power of 2 of sqrt(nsq)), so `1 << threadsx` itself is fine. The block is `dim3(threadsx*threadsy, gout_stride)` and `t_id = gout_id*nsq + sq_id`, so on a 64-wide wavefront lanes 32-63 have `group_id*threadsx` = 32..63: undefined behaviour for the 32-bit shift on every generic-kernel launch, for every `threadsx`. On 32-wide hardware the count stays <= 32 - threadsx: no UB on CUDA or RDNA.
- HIP side (this SDK's `amd_warp_sync_functions.h`): `__shfl_down_sync` is a template that `static_assert`s a 64-bit mask type; upstream's force-included `hip_compat/gpu_runtime.h:62` widens every mask argument with `(unsigned long long)(mask)`, so the 32-bit value is zero-extended. The function then runs `__hip_adjust_mask_for_wave32` and `__hip_check_mask(mask)`, a waterfall loop over `__hip_readfirstlane(MASK)` whose only effect, `__hip_assert(MASK == __ballot(true))`, is compiled out under NDEBUG; then `__shfl_down(var, delta, width)`, which ignores the mask. CUDA side: `__shfl_down_sync(unsigned mask, T var, unsigned delta, int width)`; the mask is a real operand of `shfl.sync.down.b32` in the PTX (its fourth operand).

### Fix and why this shape
`lane_mask_t` is `unsigned long long` when `WARP_SIZE == 64` and `unsigned int` otherwise, and both kernels compute `(((lane_mask_t)1 << threadsx) - 1) << group_id * threadsx`; md_contract_j.cu now includes `../warp_size.h` like contract_int3c2e.cu (on HIP it is already force-included; the header guard makes the include a no-op there). Branch tip **b04593e09c332833d5579d29b0f0668d08434502**, parent 61c2a1e4, one file, +11/-2.
- **Why not 64-bit everywhere:** CUDA's mask parameter is `unsigned`, so a 64-bit mask would be narrowed at every call, and the 64-bit shift can not be narrowed by the compiler (a 64-bit shift by >= 32 is defined, a 32-bit one is not), so the CUDA code would change for no benefit. On 32-wide AMD GPUs the HIP mask is widened to 64 bits by the shim anyway and `__hip_adjust_mask_for_wave32` masks it back to 32.
- **Why WARP_SIZE and not `#ifdef USE_HIP`:** WARP_SIZE is the wavefront width the device code is compiled for (per `__gfxNNN__`, or -DWARP_SIZE=64 under the USE_WAVE64 option), which is exactly what decides whether the group can start at lane 32. It is also the selection upstream already uses for `WARP_FULL_MASK` in the same directory (contract_int3c2e.cu:34-38). Under it the CUDA and wave32 preprocessed kernels are token-identical to master.

### Evidence: the defect in the compiled code (gfx942) and its absence after
Per-TU device compile with the build's own flags (`ir.sh`: the CMake compile line, `--offload-device-only -fno-gpu-rdc`).
- **Front-end IR (-Xclang -disable-llvm-passes):** master md_j_1dm_kernel `%385 = shl i32 1, %384; %386 = sub nsw i32 %385, 1; %389 = mul nsw i32 %387, %388; %390 = shl i32 %386, %389` with `%389 = group_id*threadsx`, 32..63 for lanes 32-63, so the shift result is poison; branch: `zext` to i64, `shl i64 1, ...`, `shl i64 %387, %391`.
- **Release ISA (-O3 -DNDEBUG), as shipped:** identical before and after for gfx942, gfx90a, gfx1100 and gfx1201 apart from the `__hip_cuid` symbol; no `v_readfirstlane_b32` in either kernel (the check loop is deleted). Also at -O1 and -O2 with NDEBUG: no readfirstlane, nothing alive to misbehave. In the actually built `libgvhf_md.so` (flag build, -fgpu-rdc, link-time code generation), the gfx942 disassembly of both kernels (10858 lines) differs only in 4 `s_getpc_b64`-relative `s_add_u32` constants (data placement moved by 0x40 bytes); every instruction is otherwise the same.
- **Assert build (-O3 without -DNDEBUG), the build setting under which the unfixed code misbehaves:** the check loop stays (master: 1 + 7 `v_readfirstlane_b32` in the two kernels, branch 2 + 14 because the mask now has a high half). Master computes the mask with `s_lshl_b32 s0, -1, s44; s_not_b32 s0, s0; v_lshlrev_b32_e64 v74, v0, s0` and `v_mov_b32 v75, 0`: a 32-bit shift, which the hardware does modulo 32, so a group starting at lane 32+k*threadsx gets the mask of the group at lane k*threadsx, and the high half is zero. The check then compares `v[74:75]` with `exec` (`v_cmp_ne_u64 vcc, exec, v[74:75]`) and traps. Branch: `v_lshlrev_b64 v[74:75], v0, s[4:5]`.
- **At runtime with that setting:** `assert_build.sh` rebuilds libgvhf_md with the release flags and only md_contract_j.cu recompiled with `-UNDEBUG` (only that file, because the unrolled kernels have their own wave64 mask problem, listed below, and would trap in both trees). `jrepro.py`: J for two water molecules in def2-tzvp (f shells, so the generic kernels run) against CPU PySCF. Master: `HSA_STATUS_ERROR_EXCEPTION: An HSAIL operation resulted in a hardware exception. code: 0x1016 ... kernel: md_j_1dm_kernel` (one density matrix) and the same in `md_j_4dm_kernel` (four), then hipErrorLaunchFailure and a hang until the 300 s timeout. Branch: max |J - J(PySCF)| 1.508e-12 (one DM) and 1.163e-12 (four), so the check passes, which also confirms each group's new mask equals the lanes that execute the shuffle together. Release builds of both trees: 1.508e-12.
- Not claimed: no wrong result in any release build was found or is expected with this compiler; the undefined behaviour is exploited by nothing today. -O0 was not built.

### Tests (flag build per #1055, one pytest process per file, CI marker selection, four files at a time, master and branch side by side on the same GPU)
Builds: `USE_HIP=1 CMAKE_CONFIGURE_ARGS="-DCMAKE_HIP_FLAGS=-mllvm=-disable-machine-licm -DCMAKE_SHARED_LINKER_FLAGS=-mllvm=-disable-machine-licm" python setup.py build_py`, exit 0, 12 libraries, flag on every HIP compile and link line; master 3m00s, branch 2m52s.

| tree | scf/tests + dft/tests + df/tests/test_df_int3c2e.py + pbc/scf/tests/test_pbc_scf_j_engine.py (passed/failed/skipped/errors, 34 files) | of which scf + dft |
|---|---|---|
| master 61c2a1e | 362/19/23/0 | 335/13/23/0 |
| branch b04593e | 363/18/23/0 | 336/12/23/0 |

The failing sets are identical apart from test_stability_rhf_unstable (failed on master only in this run). Reran test_stability.py three times on each tree: master 10/0, 9/1, 10/0; branch 10/0, 10/0, 9/1, the known intermittent failure. The other 18: dftu linear response x2, mcol_gks_mgga, diffuse_orbital qchem, gdm_uks_spin_neq_0, SAD guess x4, int4c2e x3 (the 12 of the earlier sections), test_df_int3c2e test_general_contraction (BasisNotFoundError, a basis file missing from this PySCF install), and all 5 failures of test_pbc_scf_j_engine.py at the `ft_ao_scheme` nsp_max assert (cause A, fixed by (a)). J-engine tests proper: test_scf_j_engine.py 8/0/0/0 on both.

Timing (`jtime.py`, vitamin C from benchmarks/molecules, def2-tzvp, nao 420, prebuilt `_VHFOpt`, best of 10, two repeats, GPU otherwise idle): one DM 0.8690/0.8698 s master, 0.8704/0.8704 s branch; four DMs 0.9629/0.9622 s master, 0.9607/0.9621 s branch; J sums identical to 11 digits. No difference, as expected from the identical code.

### CUDA impact, how it was checked
No nvcc on this host. Assembling a private nvcc from NVIDIA's redist archives (as the porter did in earlier rounds) was refused by this session's permission layer, so the comparison used NVRTC 12.9.86 (pip, through ctypes; CUDA's own device front end and NVVM): the device part of md_contract_j.cu (everything before the host launchers, `int md_j_unrolled(`), with stub system headers and `-default-device`, compiled from master and from the branch to **byte-identical PTX** at compute_70, compute_80 and compute_90 (397812 bytes each; the mask is the `shfl.sync.down.b32` membermask operand, computed by `shl.b32`). Not checked: an nvcc build of the `gvhf_md` target (host code, `-fgpu-rdc`, SASS). Not run on an NVIDIA GPU: jeff's session runs the branch on a V100 afterwards.

V100 run to do (CUDA build as upstream documents, branch b04593e and master 61c2a1e):
- build: `pip install -e .` or `python setup.py build_py` with the CUDA toolchain; confirm `gvhf_md` compiles without new warnings (`CMAKE_BUILD_ARGS=--verbose`), and compare `cuobjdump -sass libgvhf_md.so` for `md_j_1dm_kernel` and `md_j_4dm_kernel` between the two trees (expected identical);
- tests, one pytest process per file, CI selection: `gpu4pyscf/scf/tests/test_scf_j_engine.py`, `gpu4pyscf/scf/tests/test_rhf.py`, `gpu4pyscf/scf/tests/test_uhf.py`, `gpu4pyscf/scf/tests/test_scf_jk.py`, `gpu4pyscf/dft/tests/test_rks.py`, `gpu4pyscf/dft/tests/test_uks.py`, `gpu4pyscf/df/tests/test_df_int3c2e.py`, `gpu4pyscf/pbc/scf/tests/test_pbc_scf_j_engine.py`, with `-m 'not slow and not benchmark and not special' -k 'not _high_cost'`;
- J against CPU PySCF for one and four density matrices (the scratch `jrepro.py` is not durable; this is its content): `python -c "import numpy as np, cupy as cp; from pyscf import gto, scf; from gpu4pyscf.scf import j_engine; mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587; O 3 0 0; H 3 -0.757 0.587; H 3 0.757 0.587', basis='def2-tzvp'); r = np.random.default_rng(1); d = r.random((4, mol.nao, mol.nao)) - .5; d = d + d.transpose(0, 2, 1); ref = np.array([scf.hf.get_jk(mol, x, with_k=False)[0] for x in d]); print(abs(j_engine.get_j(mol, cp.asarray(d[:1])).get() - ref[:1]).max(), abs(j_engine.get_j(mol, cp.asarray(d)).get() - ref).max())"` (MI300X: 1.5e-12 and 1.2e-12), and one J build timed before and after (vitamin C from benchmarks/molecules/organic, def2-tzvp, `j_engine.get_j` with a prebuilt `j_engine._VHFOpt(mol).build()`, best of 10).

### Other lane-mask sites in `lib/` (grep for masks built by shifting, and every `mask =` and `__activemask()`), for jeff
None has the same idiom (a 32-bit value shifted by a count that reaches 32 on 64-wide wavefronts), so none is in this commit.
- **Wrong lanes, no UB: the unrolled J kernels.** `gvhf-md/unrolled_md_j.cu` lines 55, 253, 456, 714, 935, 1256, 1771, 2027, 2455, 3214, 3534, 4137 (12 kernels) and `gvhf-md/unrolled_md_j_4dm.cu` lines 50, 350, 721, 1486, 2013, 3039, 5209, 5853, 7742, 8321, 9955 (11 kernels): `unsigned int lane_id = thread_id % 32; unsigned int group_id = lane_id / 16; unsigned int mask = 0xffff << (group_id * 16);` with `dim3 threads(16,16)`. The shift is 0 or 16, so it is defined, but the lane index is taken modulo 32, so on a 64-wide wavefront lanes 32-63 pass masks naming lanes 0-31. Harmless in release builds for the same reason (the mask is unused after the check); an assert build would trap there too (inferred from the same check, not run separately). The fix would be `% warpSize` plus a 64-bit type: a different change to 23 generated-looking kernels (no generator script is in the repository), better as its own pull request if jeff wants it.
- **A 64-bit `__activemask()` stored in 32 bits** (HIP returns 64 bits; CUDA 32): `gvhf-rys/int3c2e_recontract.cu:53` (`unsigned mask`, all lanes of the wavefront active, so lanes 32-63 drop out of the mask on 64-wide hardware) and `ecp/common.cu:139` (`tid < warpSize`, same). `solvent/pcm.cu:116` has the same truncation but `static_assert(THREADS <= 32)`, so lanes 32-63 are never active there: harmless. The masks feed `__shfl_down_sync` only, so again only an assert build would notice.
- **Correct:** the low-bit `constexpr` masks `(1u << n) - 1` with n <= 16 (`pbc/contract_ft_ao.cu:40, 42, 328, 330`, `gvhf-md/contract_int3c2e.cu:536`, `pbc/int3c2e_create_tasks.cuh:375`, `pbc/ft_ao.cu:297`), `WARP_FULL_MASK` in contract_int3c2e.cu, and the multigrid_v3 `__shfl_down_sync(__activemask(), ...)` calls (passed directly, not stored).

### (i) J-engine lane mask on 64-wide wavefronts (draft)
- **Re-cut 2026-11-23 on upstream master 5f609f6a** (section "Open pull requests against upstream master 5f609f6a"): open the pull request from branch `pr-1054-md-j-lane-mask-5f609f6a`, tip **4a30918d87410c35f5555f58cdac9c7807291d1b**, parent 5f609f6a, with the include fixed to `"warp_size.h"` (#1066 moved the header). The numbers in the draft below are from that re-cut. The original `pr-1054-md-j-lane-mask` (b04593e, parent 61c2a1e4) is unchanged and no longer compiles for CUDA once merged with current master. Stands alone: yes.
- Commit title has no prefix: shared kernel source, the CUDA code is unchanged, and the added lines name no HIP, ROCm or AMD target (the same reasoning as (g)). Commit body: problem, cause, change, "Authored with Claude.", fenced Test Plan; no trailer. `jargon.py --commits` and `--diff 61c2a1e4..pr-1054-md-j-lane-mask`: clean.
- The placeholder paragraph in the draft below must be replaced by the V100 result before the pull request is opened.

````markdown
Title: Use a 64-bit lane mask in the MD J kernels on 64-wide wavefronts

On GPUs with 64-wide wavefronts (MI200, MI300), `md_j_1dm_kernel` and `md_j_4dm_kernel` in gvhf-md/md_contract_j.cu build their `__shfl_down_sync` lane mask by shifting a 32-bit value by up to 63 bits. No test fails today, for the reason below; this pull request removes undefined behaviour that the compiler currently happens to hide.

Cause: the mask of each group of `threadsx` lanes is `((1 << threadsx) - 1) << group_id * threadsx` in an `unsigned int`, with `group_id = (t_id % warpSize) / threadsx`. On a 64-wide wavefront the shift count is 32 to 63 for lanes 32 to 63, which is undefined for a 32-bit type. The compiled gfx942 code shifts by the count modulo 32, so groups in the upper half of the wavefront get the mask of a group in the lower half, one that does not contain the calling lanes.

Why nothing fails: the shuffle itself does not use the mask on ROCm. Its only reader is HIP's mask check in `__shfl_down_sync`, a loop whose only effect is an assert, and in a release build (NDEBUG) the optimizer removes the loop, so the wrong mask is never looked at. Built with device asserts enabled (md_contract_j.cu compiled without NDEBUG), both kernels stop with a hardware exception on an MI300X (`HSA_STATUS_ERROR_EXCEPTION ... kernel: md_j_1dm_kernel`, and the same for `md_j_4dm_kernel`); with this change the check passes and the J matrix matches PySCF to 1.5e-12. The code is correct today only because of how the current compiler handles the undefined shift and the dead loop.

Change: the mask type is `unsigned long long` when `WARP_SIZE` is 64 and stays `unsigned int` otherwise, the same selection `WARP_FULL_MASK` uses in contract_int3c2e.cu, and md_contract_j.cu includes warp_size.h as that file does. CUDA's `__shfl_down_sync` takes an `unsigned` mask, so the CUDA type is left as it is rather than narrowing a 64-bit value at every call. On CUDA and on 32-wide AMD GPUs the kernels preprocess to the same code as before.

Test plan, MI300X (gfx942), ROCm 10.1.0, CuPy 14.2.0, PySCF 2.14.0, built with `-mllvm -disable-machine-licm` (see #1055) and the CI marker selection, one pytest process per test file:

```
GPU4PYSCF_BACKEND=hip CMAKE_CONFIGURE_ARGS="-DCMAKE_HIP_FLAGS=-mllvm=-disable-machine-licm -DCMAKE_SHARED_LINKER_FLAGS=-mllvm=-disable-machine-licm" python setup.py build_py
python -m pytest gpu4pyscf/scf/tests/test_scf_j_engine.py -p no:xdist -m 'not slow and not benchmark and not special' -k 'not _high_cost'
```

| | master | this branch |
|---|---|---|
| scf/tests, dft/tests, df/tests/test_df_int3c2e.py, pbc/scf/tests/test_pbc_scf_j_engine.py (passed/failed/skipped/errors) | 363/18/23/0 | 363/18/23/0 |
| scf/tests/test_scf_j_engine.py | 8/0/0/0 | 8/0/0/0 |
| J, two water molecules, def2-tzvp, md_contract_j.cu built without NDEBUG | hardware exception in both kernels | 1.5e-12 (one density matrix), 1.2e-12 (four) from PySCF |
| one J build, vitamin C, def2-tzvp (nao 420), best of 10 | 0.860 s (one DM), 0.960 s (four) | 0.860 s, 0.961 s |

The failing tests are the same on both. In a release build the device code of md_contract_j.cu is the same instruction for instruction before and after (gfx942 and gfx90a), which is why results and timing do not change.

CUDA: clang in CUDA mode gives identical device LLVM IR for md_contract_j.cu before and after for sm_70, sm_80 and sm_90, and the gfx1100 and gfx1201 (32-wide) device code is also identical. [PLACEHOLDER, to be replaced before opening: the result of building this branch with nvcc and running the J-engine, scf and dft tests on a V100.]

Part of #1054.

This pull request was prepared with Claude Code (Anthropic), which wrote the change and ran the tests on our hardware; I read and approved it before opening.
````

Checklist line for the issue's Tracking section (draft; nothing posted):

```
- [ ] 32-bit lane mask shifted by up to 63 bits in the MD J kernels (gvhf-md/md_contract_j.cu) on 64-wide wavefronts
```

## Open pull requests against upstream master 5f609f6a (2026-11-23, fleet job, linux-gfx942 MI300X)

Requested by jeff: maintenance of the open issue-1054 pull requests after upstream master moved, not a pipeline round. No stage, lock, head or platform record was changed (another job holds the lock), `moat-port` was not touched (06477124 before and after), and no branch behind an open pull request was pushed: every `pr-1054-*` tip is the one recorded above. The only GitHub writes were new staging branches on AMD-Ecosystem/gpu4pyscf (listed in the table) and this commit. Nothing was posted. GPU work ran under `ulimit -c 0` on the dispatcher's `HIP_VISIBLE_DEVICES=0`. Scratch under the job's `agent_space/` (`g/` scripts, `res/` junit, `logs/`), not durable.

### What changed upstream, verified with read-only queries
- At the start (about 17:20 UTC) upstream master was **5f609f6a** with the seven commits named in the request (5135bbb3 #1044 LNO-CCSD, 4d8962fe #1039 SYCL, cdbe95b1 #1063 backend selection, 6cd76af2 #1053 ECP, 6cf69ba3 #1059 ours, 5bbe06ac #1066 compat headers, 5f609f6a #1062 FT-AO batching). PR states were as the request said: #1055, #1056 and #1060 CONFLICTING (#1060 and #1061 approved by sunqm on 2026-11-20), #1057, #1058 and #1061 mergeable, #1059 merged.
- **It moved again during this session.** sunqm approved #1061 a second time and **merged it at 18:23 UTC**: master is now **871a54a7** (#1061 on top of 5f609f6a, touching only mp/dfmp2_addons.py and pbc/df/rsdf_builder.py, no file of any other pull request). At 17:37 and 17:45 sunqm left one inline review comment each on **#1057** (cusolver.py:198) and **#1058** (__config__.py:45), the same text in both: "use `gpu4pyscf.BACKEND == 'hip'`". No other comment on any of them. Answering those two was not in the request; staging branches for them were prepared the same way (below) so jeff can decide.
- **Build interface change (#1063):** `USE_HIP=1` no longer selects HIP. On current master `USE_HIP=1 python setup.py build_py` builds the CUDA backend; HIP is `GPU4PYSCF_BACKEND=hip`. `CMAKE_CONFIGURE_ARGS` is still forwarded to the CMake configure line, and lib/CMakeLists.txt still appends to `CMAKE_HIP_FLAGS` inside `if(USE_HIP)` (now set from `GPU4PYSCF_BACKEND`), so the flag build is unchanged: `GPU4PYSCF_BACKEND=hip CMAKE_CONFIGURE_ARGS="-DCMAKE_HIP_FLAGS=-mllvm=-disable-machine-licm -DCMAKE_SHARED_LINKER_FLAGS=-mllvm=-disable-machine-licm" python setup.py build_py`. The commit Test Plans of the open branches spell `USE_HIP=1`; on current master that line builds CUDA. The pull-request bodies do not quote the command (only (f)'s one-liner, which is a Python run).
- **Include path change (#1066):** `warp_size.h` moved to `lib/compat/`, which is now on the include path; files include it as `"warp_size.h"`.

### Environment and method
MI300X (gfx942:sramecc+:xnack-), TheRock ROCm SDK 10.1.0 pip (AMD clang 24.0.0), cmake 3.28.3 (/usr/bin). Job venv, the set of the earlier rounds: numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, MCFun 0.2.6, pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0. Builds: one git worktree per tree, in-tree `python setup.py build_py` with `GPU4PYSCF_BACKEND=hip` and `CMAKE_BUILD_ARGS="--verbose --parallel 18"`, plus the `CMAKE_CONFIGURE_ARGS` flag for every tree except master as is and the (f) staging tree. Every build exit 0 in 85-102 s, 11 libraries (12 at 61c2a1e), 96 HIP compile and 11 `--hip-link` lines, `--offload-arch=gfx942`; `-disable-machine-licm` on 96/96 and 11/11 in every flag build and in the (f) staging tree without any environment flag, on 0/0 in master as is. Tests: the method of the original preparation, CI marker selection (`-m 'not slow and not benchmark and not special' -k 'not _high_cost'`), one pytest process per test file (`-p no:xdist`), `OMP_NUM_THREADS=2`, `PYTHONPATH=<tree>`, counts passed/failed/skipped/errors from the junit files; usually two streams of three or four files shared the GPU.

### New baseline: the whole upstream CI selection on master 5f609f6a as is (flag build)
All 255 test files (`find gpu4pyscf -name 'test_*.py'`; 254 at 0647712, plus the new LNO test), four at a time, wall 1182 s: **1787 passed / 411 failed / 105 skipped / 39 errors**. No hang, no timeout, no abort (exit codes: 170 pass, 71 fail, 14 nothing selected). Failures and errors by signature (`g/classify.py`, one cause per test):

| cause (letters of the 2026-11-19 evaluation) | tests on 5f609f6a | fixed by |
|---|---|---|
| A `ft_ao_scheme` nsp_max assert | 288 | #1056 |
| B `syevd` assert (batched or float32 `eigh_std`) | 63 | #1060 |
| C `rocblas_status_memory_error` after a hipSOLVER call on CuPy's handle | 55 | #1057 |
| D `fill_int4c2e` shared-memory request | 13 | #1058 |
| E g-shell ECP derivative kernels over 64 KB LDS, plus a `block_diag: invalid argument` follow-on | 6 in test_ecp.py (4 before; the new test_ecp_ipip_per_atom_non_leading_ecp_atoms from #1053 and one follow-on) | become skips with #1058 |
| G CPU XC fallback for GKS (NumInt2C) | 7 | none |
| I d-aug basis missing from this PySCF | 3 | none (environment) |
| H j2c Cholesky detected from NaN | 2 | #1061, now merged |
| other: margins, noise floor and the unresolved PBC tests of the earlier tables | 13 | none |

**What is gone because of #1059 and the upstream changes:** only the hiprtc `cuComplex.h` failure. On gfx942 it is hidden behind cause A on master, so it shows only with A fixed: the #1056 staging tree (A fixed) has **0** tests at `HIPRTC_ERROR_COMPILATION ... 'cuComplex.h'` in pbc/{df,dft,grad,gw,scf,properties}, where master + (a) at 61c2a1e had 39. No other cause is fixed upstream: A, B, C, D, E and H are all still there at 5f609f6a in the same numbers (A 288 against the evaluation's 288, D 13 against 13, H 2 against 2; B and C slightly higher because new tests call those paths: B now also fails test_df_gks, test_df_tduhf_grad and test_df_tduks_grad, 4 tests, which pass with #1060), and the ROCm 10.1 LICM miscompile still breaks every build without the flag (below). The follow-on hipErrorIllegalAddress class (F) did not appear in this run. Since 18:23 #1061 removes H on master; the 871a54a7 runs below show it.

### #1060 (approved, was conflicting): still needed
- **Conflict:** one hunk in `eigh_std` (gpu4pyscf/lib/cusolver.py). #1063 replaced `cupy.cuda.runtime.is_hip` with `BACKEND == 'hip'` in the line this pull request changes. Nothing else in cusolver.py moved under #1063 (the import of `BACKEND`, the two module-level backend tests and this line). **Resolution:** `if (BACKEND == 'hip' and a.ndim == 2 and a.dtype in (np.float64, np.complex128)):`. The merge's diff against master is exactly the pull request's change with `BACKEND == 'hip'` in place of `is_hip` (+5/-2).
- **Still needed:** yes. The batched and float32 callers still reach `syevd` on master and fail at its assert: 59 tests in the pull request's 15 files and 4 more elsewhere.
- **Staging branch:** `pr-1054-eigh-std-fallback-merge-5f609f6a`, tip **4e2861dc**, a merge of 5f609f6a into 2e2d8a5c (the existing commit untouched). Merge message: title, the resolution in one paragraph, "Authored with Claude."; jargon and prose clean.
- **Tests, staging tree against master 5f609f6a, both flag builds:**

| tests (passed/failed/skipped/errors) | master 5f609f6a | staging 4e2861dc |
|---|---|---|
| the body's 15 files | 53/82/3/4 | 106/29/3/4 |
| of which at the syevd assert | 59 | 0 |
| test_df_gks, test_df_tduhf_grad, test_df_tduks_grad (syevd assert on master, not in the body) | 7/4/1/0 | 11/0/1/0 |
| scf, dft (32 files) | 336/12/23/0 | 340/8/23/0 |

No test that passes on master fails on the staging tree. Left in the 15 files: 25 cause A (test_pbc_df_derivatives), 6 cause C (test_df_jk test_jk_hermi0, four ALMO-EDA tests, test_sad_guess_rhf_pcm), the d-aug basis test, and test_krylov_eigenvalue (1.336e-5 against places=5, as before). test_ghf_get_jk_real, a follow-on of C at 61c2a1e, passes now. scf+dft: test_gdm_uks_spin_neq_0 and the three SAD-guess UHF/UKS tests now pass. test_init_guess.py: three reruns gave 23/1 each (only test_sad_guess_rhf_pcm, cause C); the first run, inside the 45-file stream, failed test_sad_guess_rks_vv10 after the cause-C error and then hung in test_sad_guess_uhf (stopped; the R9700 pattern of (b) without (c)). Master gave 20/4 in all four runs.
- **#1057 and #1060 together:** they still apply together. A local tree of the #1060 staging merge plus pr-1054-hipsolver-handle merges without conflict (the two touch different functions of cusolver.py: `eigh` and the handle against `eigh_std`), builds, and test_init_guess.py gives **24/0 in three of three runs** (master 20/4, #1060 alone 23/1). The ordering advice in #1060's body stands: land after #1057 or together with it.
- **Drafted comment for jeff to post when he fast-forwards the branch:**

> I merged current master into this branch. The only conflict was the condition in `eigh_std`, where #1063 replaced `cupy.cuda.runtime.is_hip` with `BACKEND == 'hip'`; it now reads `BACKEND == 'hip'` plus this change's 2-D float64/complex128 check, and I updated the numbers in the description for the new master.

- **Body: replacement lines** (the table and the two sentences after it; the R9700 paragraph is from 61c2a1e and was not rerun):

```
| 15 files with batched or float32 eigh (df, md, pbc/df, properties, scf, tdscf) | 53/82/3/4 | 106/29/3/4 |
| of which at the syevd assert | 59 | 0 |
| scf, dft | 336/12/23/0 | 340/8/23/0 |
```

```
Most remaining failures are the separate `ft_ao_scheme` wave64 assert (25) and `rocblas_status_memory_error` after a hipSOLVER call on CuPy's handle (6). That second problem has its own pull request, and this one should go in after it: with this change alone, the SAD-guess UHF tests in test_init_guess.py get far enough to hit that error, and in one of four runs it then left test_sad_guess_rks_vv10 failing and the next test hanging. With both changes, test_init_guess.py passes in full (three of three runs). test_krylov_eigenvalue now runs and misses its eigenvector bound by 1.34e-5 against places=5; the miss is the same with numpy.linalg.eigh as the subspace solver. On current master three more files hit the same assert (test_df_gks.py, test_df_tduhf_grad.py, test_df_tduks_grad.py, 4 tests); all pass with this change.
```

### #1056 (was conflicting): still needed
- **Conflict:** three hunks in gpu4pyscf/lib/pbc/ft_ao.cu, all from #1062 (and #1066 for the include): (1) the `#include "warp_size.h"` line, which this pull request deletes and #1066 rewrote from `"../warp_size.h"`; (2) the start of `ft_aopair_kernel`, which #1062 rewrote for the SYCL launch macros (`setup_context()`, `DECLARE_SHARED`, `threadIdx_x`); (3) `build_ft_ao`, which #1062 rewrote with new arguments, next to `PBC_warp_size`. pbc/df/ft_ao.py merged without conflict (#1062 added 13 lines in `ft_ao()`; the pull request's hunks there apply unchanged).
- **Is the wave64 defect still there?** Yes. #1062 rewrote `ft_ao_bdiv_kernel` (now persistent, batched by angular momentum, `nGv_per_block = WARP_SIZE` with `FT_AO_THREADS`), but `ft_aopair_kernel` still has `constexpr int nGv_per_block = WARP_SIZE;` and `ft_ao_scheme` still defaults to the device's `PBC_warp_size()` (64 here). On master 5f609f6a as is (flag build) test_pbc_ft_ao.py gives 1/15/1/0 with 14 at `assert np.all(nsp_max > 0)` (ft_ao.py:759), and the 53 pbc files of the body have 294 failures and setup errors there (269 + 25, testcases counted once: 288). Not closable. The new `ft_ao_bdiv_kernel` is self-consistent on 64-wide wavefronts (its host side does not depend on the tile; shared size is fixed by `FT_AO_THREADS`), so the pull request does not need to touch it.
- **Resolution (smallest):** take #1062's code in all three hunks and apply only this pull request's two edits to it: `constexpr int nGv_per_block = THREADS / WARPS;` with its two-line comment in `ft_aopair_kernel`, and the removal of `PBC_warp_size`. The `warp_size.h` include now **stays**, because #1062's `ft_ao_bdiv_kernel` uses `WARP_SIZE` (on CUDA ft_ao.cuh's fallback is also 32, but keeping master's line is the smaller change and keeps SYCL as master has it). Diff of the merge against master: ft_ao.cu +3/-10, ft_ao.py +1/-9, the pull request's change exactly minus the include removal.
- **CUDA check:** clang 24 in CUDA mode with pip CUDA 12.9 headers (`-x cuda --cuda-gpu-arch=sm_70 --cuda-device-only -S -emit-llvm -O2`): the device LLVM IR of ft_ao.cu is identical for master 5f609f6a and the staging merge apart from the source path. No nvcc here.
- **Staging branch:** `pr-1054-ft-ao-wave64-merge-5f609f6a`, tip **865dbb4d** (merge of 5f609f6a into 756fca85).
- **Tests:**

| tests (passed/failed/skipped/errors) | master 5f609f6a | staging 865dbb4d |
|---|---|---|
| pbc/{df,dft,grad,gw,scf,properties}, 53 files | 341/314/50/38 | 606/74/50/13 |
| of which at the nsp_max assert | 294 | 0 |
| of which at the hiprtc `cuComplex.h` error | hidden behind the assert | 0 (39 on 61c2a1e with this fix; gone with #1059) |
| scf, dft | 336/12/23/0 | 336/12/23/0 (the same 12) |
| test_pbc_ft_ao.py alone | 1/15/1/0 | 15/1/1/0 (test_ft_ao_strain_deriv 3.77e-8 against 3e-8, the known margin) |

No newly failing test in the 53 files. The 87 left: 58 cause C, 8 cause B, 7 cause G, 14 margins and unresolved (test_ft_ao_strain_deriv, test_scf_2d_against_fft, the four RSH GDF gradients, slabdipole x2, slabgate, gdm krks_uniform_grid and kuhf, the two GDF GHF property tests).
- **Drafted comment:**

> I merged current master into this branch. #1062 rewrote the start of `ft_aopair_kernel` but kept `nGv_per_block = WARP_SIZE`, so the `nsp_max` assert still fails on 64-wide GPUs; the merge keeps #1062's code, sets `nGv_per_block = THREADS / WARPS` there and removes `PBC_warp_size`, and leaves the `warp_size.h` include that the new `ft_ao_bdiv_kernel` uses.

- **Body: replacement lines** (first paragraph unchanged: still 269 failures and 25 setup errors):

```
| pbc/{df,dft,grad,gw,scf,properties} (passed/failed/skipped/errors) | 341/314/50/38 | 606/74/50/13 |
| of which at the nsp_max assert | 294 | 0 |
| scf, dft | 336/12/23/0 | 336/12/23/0 |
```

```
The remaining pbc failures have other causes (solver calls after a hipSOLVER call, batched `eigh_std` input, the CPU XC fallback for GKS, tolerance misses).
```

(The second line drops "a RawKernel that includes cuComplex.h under hiprtc", fixed by #1059. The R9700 paragraph is from 61c2a1e and was not rerun.)

### #1055 (was conflicting): still needed
- **Conflict:** one hunk in gpu4pyscf/lib/CMakeLists.txt. #1066 changed the `set(CMAKE_HIP_FLAGS ... -include .../compat/hip/gpu_runtime.h -include .../compat/warp_size.h)` line directly above the pull request's option block. **Resolution:** #1066's line, then the option block unchanged. Diff against master: the pull request's 12 added lines exactly.
- **Does #1063 move where the option belongs?** No. #1063 replaced the `USE_HIP` option by `GPU4PYSCF_BACKEND` (cache string; `USE_HIP` is now a plain variable set from it), moved architecture selection before `enable_language(HIP)`, and added the SYCL block, but HIP compile flags are still set in lib/CMakeLists.txt inside `if(USE_HIP)` by appending to `CMAKE_HIP_FLAGS`, in the same place. setup.py builds no HIP flags of its own (it adds the compiler, `-DCMAKE_BUILD_TYPE=Release`, `CMAKE_CONFIGURE_ARGS` and `-DGPU4PYSCF_BACKEND`). The option is in the right place, and the flag still reaches the 11 `--hip-link` lines.
- **Does the miscompile still reproduce on new master without the flag?** Yes. Master 5f609f6a as is, RHF water: sto-3g 1.34e-12 from CPU PySCF; **def2-svp `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` in `rys_k_kernel`, then a hang** (faulthandler dump after 240 s in multi_gpu.py:37 <- scf/jk.py:907 get_k). With the flag (master flag build) and on the staging branch with no environment flag: def2-svp -75.96097516696526, 1.72e-11 from CPU PySCF.
- **Staging branch:** `pr-1054-hip-machine-licm-merge-5f609f6a`, tip **8be5c6f0** (merge of 5f609f6a into e647eb2f).
- **Tests (staging built with no environment flag):**

| | master 5f609f6a as is | staging 8be5c6f0 |
|---|---|---|
| RHF water, def2-svp | faults in rys_k_kernel, hangs | -75.96097516696526 (1.7e-11 from CPU PySCF) |
| scf directory, 19 files | 7 files hang (stopped after 150 s each: test_hf_lowmem, test_init_guess, test_rhf, test_scf, test_scf_j_engine, test_scf_jk, test_uhf), 2 abort (test_ghf, test_scf_ecp, SIGABRT after the fault); the 12 that report give 83/18/8/0 | 203/9/14/0, all 19 files |
| scf, dft | cannot finish | 336/12/23/0, the same 12 failing tests as master built with the flag from the environment |

- **Drafted comment:**

> I merged current master into this branch. #1066 moved the force-included headers to `compat/`, which changed the line just above the new option; the option block itself is unchanged and still belongs in lib/CMakeLists.txt after #1063, and on current master built without the flag RHF water/def2-svp still faults in `rys_k_kernel` on an MI300X.

- **Body: replacement lines:**

```
Test plan, MI300X (gfx942), ROCm 10.1.0 (HIP 7.16), CuPy 14.2.0, PySCF 2.14.0, built as the README describes (`GPU4PYSCF_BACKEND=hip`) with no extra flags; CI marker selection, one pytest process per test file:
```

```
| scf directory, 19 test files (passed/failed/skipped/errors) | 7 files hang (stopped after 150 s each), 2 abort after the fault; the 12 that report give 83/18/8/0 | 203/9/14/0, all 19 files |
| scf, dft | cannot finish | 336/12/23/0 |
```

```
The verbose build log shows the flag on 96/96 HIP compile lines and 11/11 `--hip-link` lines. The branch's scf/dft result matches master built with the flag passed from the environment (336/12/23/0, the same tests).
```

(The cc-pvtz row, the LICM cost paragraph and the R9700 paragraph are from 61c2a1e and were not rerun.)

### #1057 and #1058 (mergeable; review comments arrived during this session)
Both merge cleanly with master and needed no conflict work. sunqm asked on each to test `gpu4pyscf.BACKEND == 'hip'` instead of `cupy.cuda.runtime.is_hip`. `BACKEND` exists only since #1063, so each staging branch is a merge of master 871a54a7 (no conflict) plus one commit:
- `pr-1054-hipsolver-handle-merge-871a54a7`, tip **ad31c137**: merge 30b9fe8f, then "[ROCm] Select eigh's solver handle with BACKEND == 'hip'" (cusolver.py already imports `BACKEND` on master; one line). No `is_hip` left in cusolver.py.
- `pr-1054-hip-shm-size-merge-871a54a7`, tip **a0a39b6c**: merge d7804234, then "[ROCm] Select the HIP shm_size reserve with BACKEND == 'hip'" (`from gpu4pyscf import BACKEND` in __config__.py, which other modules use the same way; the package sets `BACKEND` before any submodule import).
- Reproducer from #1057's body on master 871a54a7: `rocblas_status_memory_error`; on ad31c137: `ok`.
**Tests** (flag builds; before = master 871a54a7, which differs from 5f609f6a only by #1061):

| tests (passed/failed/skipped/errors) | master 871a54a7 | staging |
|---|---|---|
| #1057: the body's 14 files | 64/59/2/5 | 96/32/2/0 (ad31c137) |
| of which rocblas_status_memory_error | 38 (no follow-on hipErrorIllegalAddress in this run) | 0 |
| #1057: scf, dft | 335/13/23/0 | 339/9/23/0 |
| #1058: cc/tests, mp/tests, test_int4c2e.py, test_ecp.py | 19/19/0/0 | 32/0/6/0 (a0a39b6c) |
| of which fill_int4c2e | 13 | 0 |
| #1058: scf, dft | 335/13/23/0 | 336/12/23/0 |

#1057 scf/dft: the two DFT+U linear-response tests and test_sad_guess_rhf_pcm pass; the 13th on master is test_stability_rhf_unstable, the known intermittent failure. Remaining in the 14 files on ad31c137: 15 cause A, 6 cause B and the other known ones (no newly failing test). #1058: the 6 test_ecp.py skips are the 4 g-shell derivative tests of the body, its fifth, and the new test_ecp_ipip_per_atom_non_leading_ecp_atoms (#1053); the Cholesky failure the body mentions is gone because #1061 is merged. #1058 scf/dft: the three test_int4c2e.py tests pass; test_init_guess.py had two extra failures (test_sad_guess_rks_vv10, test_sad_hf_guess_rhf) after a rocblas_status_memory_error in that run, and 20/4 (master's four) in three reruns on the staging tree and on master each, so they are the intermittent cause-C pattern.

**Body replacement lines** (only if jeff takes the staging branches; the R9700 paragraphs are from 61c2a1e):

#1057:
```
| 14 files with solver calls after eigh (df, dft, pbc/dft, pbc/grad, pbc/scf, pbc/x2c, properties, scf) | 64/59/2/5 | 96/32/2/0 |
| of which rocblas_status_memory_error | 38 | 0 |
| scf, dft | 335/13/23/0 | 339/9/23/0 |
```

#1058:
```
| cc/tests, mp/tests, scf/tests/test_int4c2e.py, gto/tests/test_ecp.py | 19/19/0/0 | 32/0/6/0 |
| of which fill_int4c2e | 13 | 0 |
| scf, dft | 335/13/23/0 | 336/12/23/0 |
```
and in place of "The one failure left is test_get_j2c_decomp_linear_dependency (Cholesky failure detection, separate pull request)." and the scf/dft sentence: "No failure is left in these files; the six ECP derivative tests in test_ecp.py now skip. The scf/dft difference is the three test_int4c2e.py tests." (The side-effect sentence in the change paragraph should say six ECP derivative tests, not five.)
- **Drafted comments:**

> #1057: I merged current master to pick up `gpu4pyscf.BACKEND` and changed the check to `BACKEND == 'hip'` as you suggested.

> #1058: I merged current master to pick up `gpu4pyscf.BACKEND` and changed the check to `BACKEND == 'hip'` as you suggested.

### #1059 and #1061
Merged by sunqm (2026-11-22 and 2026-11-23 18:23 UTC). Nothing to do. On 871a54a7, test_get_j2c_decomp_linear_dependency passes (mp/tests run above); the other Cholesky test (test_rsdf_builder.py) was not rerun.

### Lane-mask fix (i) re-cut on master 5f609f6a
- **Defect still there:** yes. #1039/#1063 reworked md_contract_j.cu for SYCL (launch macros, `rt2_off`/`efg_off` arguments in place of the `pRt2_kl_ij`/`efg_phase` pointers, dynamic shared memory through `DYNAMIC_SHARED_PTR`), but both kernels still compute `unsigned int mask = ((1 << threadsx) - 1) << group_id * threadsx;` from `lane_id = t_id % warpSize`, and the shuffles still pass it. The front-end IR on gfx942 is still `shl i32 1, ...` (branch: `shl i64`).
- **Re-cut:** `git cherry-pick b04593e` onto 5f609f6a applies without conflict, but **the result does not compile on CUDA**: its `#include "../warp_size.h"` names the old location. On HIP it compiled only by accident (the quoted include is found relative to the `compat/hip` include directory, as `compat/hip/../warp_size.h`); in clang CUDA mode with the CUDA include directories (`lib`, `lib/compat`) it fails with `'../warp_size.h' file not found`. The re-cut uses `#include "warp_size.h"`, as contract_int3c2e.cu does since #1066. The SYCL shim's `__shfl_down_sync` ignores the mask, and the SYCL device pass defines no `__gfx9*__` macro, so `lane_mask_t` stays `unsigned int` there. Commit message: the original, with the build command changed to `GPU4PYSCF_BACKEND=hip`, the include named, the counts below, and the CUDA sentence stating the clang check made here in place of the NVRTC one made at 61c2a1e. Branch **`pr-1054-md-j-lane-mask-5f609f6a`**, tip **4a30918d**, parent 5f609f6a, one file +11/-2; jargon and prose clean. The old `pr-1054-md-j-lane-mask` (b04593e) is unchanged.
- **Release build, identical code:** md_contract_j.cu compiled device-only with the build's flags (`g/ir.sh`, -O3 -DNDEBUG): the ISA is identical before and after for gfx942, gfx90a, gfx1100 and gfx1201 apart from the `__hip_cuid` symbol, with no `v_readfirstlane` in either. CUDA: clang CUDA-mode device IR identical for sm_70, sm_80 and sm_90; the re-cut also passes `-fsyntax-only` for sm_70. The linked `libgvhf_md.so` disassembly was not compared this time.
- **Assert build** (`g/assert_build.sh`: release flags, md_contract_j.cu alone with `-UNDEBUG`): master traps in both kernels (`HSA_STATUS_ERROR_EXCEPTION ... code: 0x1016 ... kernel: md_j_1dm_kernel`, and the same for `md_j_4dm_kernel`, then hangs to the 300 s limit); the re-cut gives max |J - J(PySCF)| **1.508e-12** (one density matrix) and **1.163e-12** (four). Release builds of both trees: 1.508e-12 and 1.163e-12.
- **Tests** (flag builds, the 34 files of (i)): master 5f609f6a **363/18/23/0**, re-cut **363/18/23/0**, the same 18 failing tests (the 12 scf/dft of the earlier sections, test_general_contraction for the missing basis, and 5 in test_pbc_scf_j_engine.py at the nsp_max assert). test_scf_j_engine.py 8/0/0/0 on both. test_init_guess.py 20/4 in three runs on each tree; its first run on the re-cut tree, inside the 34-file stream, hung in test_sad_hf_guess_rhf after the cause-C failures and was stopped by hand after 6 min (cause C, not this change: the three reruns and every master run finished). test_stability_rhf_unstable did not fail in this session.
- **Timing** (`g/jtime.py`, vitamin C def2-tzvp, nao 420, best of 10, two repeats, GPU otherwise idle): one DM 0.8600/0.8593 s master, 0.8597/0.8603 s re-cut; four DMs 0.9605/0.9601 s master, 0.9611/0.9608 s re-cut; J sums identical to 11 digits.
- Draft (i) above was updated in place to these numbers and the new base (marked there). The V100 placeholder is left for jeff's session.

### Draft (h) (another job owns it; not touched)
Of its three files, only gpu4pyscf/pbc/df/ft_ao.py changed upstream (#1062: +13 lines in `ft_ao()`, not near the FTOpt product (h) splits); pbc/df/grad/krhf.py and kuhf.py are unchanged since 61c2a1e. The three `contract('Lk,...')` lines (h) wraps are still at ft_ao.py:619, krhf.py:443/445 and kuhf.py:447/449, and the recorded diff (section "The change, exactly") applies to 5f609f6a with `git apply --check`. `pr-1054-gfx12-complex-gemm` does not exist on the fork.

### Summary table

| PR | still needed | staging branch, tip | test result on this GPU | drafted comment |
|---|---|---|---|---|
| #1060 eigh_std (approved) | yes: 59 + 4 syevd asserts on 5f609f6a | `pr-1054-eigh-std-fallback-merge-5f609f6a` 4e2861dc | 15 files 53/82/3/4 -> 106/29/3/4 (syevd 59 -> 0); scf+dft 336/12 -> 340/8; with #1057 test_init_guess 24/0 x3 | above (#1063's `BACKEND` condition kept) |
| #1056 ft_aopair Gv tile | yes: 294 nsp_max failures on 5f609f6a | `pr-1054-ft-ao-wave64-merge-5f609f6a` 865dbb4d | 53 pbc files 341/314/50/38 -> 606/74/50/13 (nsp_max 294 -> 0); scf+dft 336/12 both | above (#1062 kept `WARP_SIZE`) |
| #1055 machine LICM flag | yes: def2-svp RHF faults and hangs without it on 5f609f6a | `pr-1054-hip-machine-licm-merge-5f609f6a` 8be5c6f0 | scf as-is 7 hang + 2 abort + 83/18/8/0 -> 203/9/14/0; scf+dft 336/12 | above (#1066 header move) |
| #1057 hipSOLVER handle | yes: reproducer fails on 871a54a7 | `pr-1054-hipsolver-handle-merge-871a54a7` ad31c137 (review request) | reproducer fails on master, ok here; 14 files 64/59/2/5 -> 96/32/2/0 (rocblas 38 -> 0); scf+dft 335/13 -> 339/9 | above |
| #1058 HIP shm_size | yes: 13 fill_int4c2e failures on 5f609f6a | `pr-1054-hip-shm-size-merge-871a54a7` a0a39b6c (review request) | cc/mp/int4c2e/ecp 19/19/0/0 -> 32/0/6/0 (fill_int4c2e 13 -> 0); scf+dft 335/13 -> 336/12 | above |
| #1061 Cholesky info | merged 2026-11-23 | none | test_get_j2c_decomp_linear_dependency passes on 871a54a7 | none |
| #1059 hiprtc cuComplex.h | merged 2026-11-22 | none | its 39 tests have no hiprtc error with #1056 applied | none |
| (i) lane mask, not opened | yes: 32-bit shift still in both kernels | `pr-1054-md-j-lane-mask-5f609f6a` 4a30918d | 363/18/23/0 both; assert build traps on master, 1.5e-12 on the re-cut | not opened yet; draft (i) updated |

### For jeff
- Fast-forward each real branch to its staging tip (`git push <fork> <staging-tip>:pr-1054-<name>`, a fast-forward since every staging tip descends from the current branch tip), then post the drafted comment and, where listed, edit the body lines. The three conflict merges are on 5f609f6a; master has since gained #1061, which touches none of their files, so GitHub should show them mergeable without another merge.
- #1057 and #1058: the review request is answered only on the staging branches; whether to take it as is is jeff's call.
- The open branches' commit Test Plans say `USE_HIP=1`, which builds CUDA on current master (#1063). They are pushed commits and were left alone (no amend, no force-push); the drafted body lines use `GPU4PYSCF_BACKEND=hip`.
## Porter 2026-11-23 (porter, linux-gfx1201 R9700, fork moat-port 0647712 -> e34356b, pushed) -- eighth fix: gfx12 complex GEMM split over plain CuPy calls

Dispatched by jeff with his ruling of 2026-11-20, which is recorded above under "Ruling 2026-11-20 (jeff): the gfx12 complex GEMM workaround becomes an eighth pull request" (jeffdaily, 2026-11-20: "send the seven as they are and bring the workaround back as an eighth pull request, rewritten without the held helper"). This round resumes the stopped 2026-11-20 porter (section "Porter 2026-11-20 ... STOPPED: the pinned GPU wedged"): `set-state gpu4pyscf linux-gfx1201 porting` re-stamped that job's lock to this one, as jeff intended. Nothing of the held einsum helper or its call-site rewrites came back.

**Pinned GPU checked first.** Fleet job, `HIP_VISIBLE_DEVICES=1` from the dispatcher (a different card from the one that wedged on 2026-11-20 and hung an earlier job of 2026-11-23 on a 1 MB copy). A 1 MB `hipMemcpy` host to device and back through ctypes on `libamdhip64.so` returned at once with the data intact (0.95 s including runtime start). All GPU work under `ulimit -c 0`. No hang, no liveness failure (12 liveness checks after non-0/1 pytest exits, all answered) and no reset in this round.

**Environment.** Radeon AI PRO R9700 (`gcnArchName` b'gfx1201'). TheRock ROCm SDK 10.1.0 pip (HIP runtime 7.16.26385, rocBLAS 5.7.0.39d8d603, AMD clang 24.0.0), no /opt/rocm, `LD_LIBRARY_PATH=$(rocm-sdk path --root)/lib`. Job venv (`FLEET_VENV`): numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, MCFun 0.2.6, h5py 3.16.0, pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0, cmake 3.31.6; ruff 0.15 and flake8 for lint. Scratch under the fleet job directory (`agent/`, `res/`, `w/`), not durable.

**Build at 0647712.** Fresh clone of moat-port in projects/gpu4pyscf/src, `protect-fork` run. `USE_HIP=1 GPU_ARCHITECTURES=gfx1201 CMAKE_BUILD_ARGS='--parallel 24 --verbose' python setup.py build_py` in `utils/timeit.sh gpu4pyscf compile`: exit 0 in 160 s, 12 libraries, `--offload-arch=gfx1201` only, `-mllvm -disable-machine-licm` (committed option) on 100/100 HIP compile and 12/12 `--hip-link` lines. The new commit is Python only, so these libraries are the new head's.

### The defect, reproduced on this card at 0647712 with CuPy alone (`agent/repro.py`)
`cupy` `(n, k) @ (k, m)` against NumPy, rows of the result that are wrong:

| dtype | n = 2^21 | n = 2^21 + 1 | n = 2^21 + 64 |
|---|---|---|---|
| complex128 | 0 | 1 (first wrong row 2097152) | 64 (first 2097152) |
| complex64 | 0 | 1 (first 2097152) | 64 (first 2097152) |
| float64, float32 | 0 | 0 | 0 |

Independent of k and m: (k, m) = (1, 1) and (64, 128) at n = 2^21 + 1 give one wrong row too. The large dimension as the result's column count, `(6, 6) @ (6, 2^21 + 64)`, is exact (2.7e-15). **Trigger, precisely:** complex dtype (rocBLAS zgemm/cgemm, reached here through `gemm_strided_batched_ex` with `f64_c`/`f32_c`), rocBLAS's n (the row count of CuPy's row-major result) greater than 2^21, on a gfx12 GPU; every column from index 2^21 on is left unwritten and the call returns success. This is the 2026-11-02 root cause (gfx12 reads work-group IDs y/z as 16 bits; rocBLAS puts complex GEMM n tiles of 32 in grid y), unchanged.

**The installed ROCm is not fixed:** ROCm 10.1.0, rocBLAS 5.7.0.39d8d603, the build of the 2026-11-02 root cause. ROCm/rocm-libraries#14983 is open (read-only `gh issue view`, 10 comments, the last on 2026-11-17, about rocSOLVER; none reports a rocBLAS fix). So the work went ahead.

The six tests at 0647712, one pytest process per file (`agent/six.sh`): all six fail, test_ej_ip1_kpts 11.0211, test_vk_kpts_vs_fft 1.43503, test_ejk_derivatives_kpts_with_long_range 7.047e-5, test_uhf_ejk_derivatives_kpts_with_long_range 4.790e-4, test_vk_hermi1_kpts_vs_aft 0.0462, test_krhf_grad_with_pseudo 0.01470 vs 0.02009.

### Change: one commit, e34356b2 `[ROCm] Split wide complex k-point products on gfx12 GPUs` (pbc/df/ft_ao.py, pbc/df/grad/krhf.py, pbc/df/grad/kuhf.py, +55/-7)
The 2026-11-20 porter's diff ("The change, exactly" above), applied unchanged to 0647712 except for the comment, reworded to "On gfx12 GPUs, rocBLAS complex GEMM with n > 2**21 leaves the result's columns from 2**21 on unwritten and still reports success: the kernel indexes its n tiles with a 16-bit work-group ID (ROCm/rocm-libraries#14983). Complex products that can be wider than that are split below it. Remove this and its uses once rocBLAS is fixed." Its design, as recorded there: one module constant `COMPLEX_GEMM_MAX_N` (None, or `1 << 21` on a gfx12 HIP device) and one block generator `complex_gemm_blocks` in ft_ao.py; the two code sites that drive complex products past 2^21 in the tests (ft_ao.py FTOpt `'Lk,pLqG->kpqG'`; the krhf/kuhf ejk-derivative pair `'Lk,kpqG->LqpG'` and `'->LpqG'`) run the same `contract` call on slices of the large operand and of the output when the constant is set and nao*nao*nGv exceeds it, and their original line, verbatim, in the `else:` branch. No new abstraction over `contract`; the held einsum helper is not used.
- **Telling the GPUs apart, and the cost:** `gpu_specs` is `__config__.props` (device 0's `getDeviceProperties`), already imported by ft_ao.py, so the check costs nothing at import. CuPy-ROCm returns `gcnArchName` as bytes; CuPy itself decodes it that way (`cupyx/_runtime.py:402`), so `startswith(b'gfx12')` follows CuPy's own contract. Every gfx12 target has the 16-bit IDs (2026-11-20 ISA check: gfx1200, gfx1201, gfx1250), so the prefix, not just gfx1201, is right. Limitation: a host mixing gfx12 with other GPUs is judged by device 0, like upstream's other `__config__` settings. If it were applied on every HIP device instead, the cost would be the split itself, which the timing below shows is nil or a gain at these sizes; the gate exists because the defect is gfx12-only.
- **Nothing on CUDA, and how that is known:** on CUDA (and any non-gfx12 GPU) `COMPLEX_GEMM_MAX_N` is None, so each site takes its `else:` branch, whose line is byte-for-byte the original (the diff shows it moved, not changed), and `complex_gemm_blocks` is never called. No compiled source changes. Not run on an NVIDIA GPU.
- **Easy to delete:** the comment says what to remove and when; the deletion is the constant, the generator and three `if` branches, keeping each `else:` line.
- Coverage limit, unchanged from the 2026-11-20 audit: this covers the products the test suite drives past 2^21. Other G-blocked complex products in the AFT code (aft_jk.py:642/651 from nao = 12, and others for large bases) can pass 2^21 for larger systems; covering them all would need the guard inside `contract`, which is the held design.
- Lint: `ruff check --config .ruff.toml --unsafe-fixes gpu4pyscf` and `ruff check --select NPY --ignore NPY002 gpu4pyscf` (ruff 0.15, upstream's lint workflow) and flake8 with the repository config: clean.

### Gate results at e34356b2 (all one pytest process per file, CI marker selection `-m 'not slow and not benchmark and not special' -k 'not _high_cost'`, `-p no:xdist`, `OMP_NUM_THREADS=2`, `PYTHONPATH=<tree>`, per-file `timeout -k 30 1800`, a watchdog for exit spins (never fired), counts from junit)
- **The six tests: 6 passed** (with the two `..._long_range` siblings the `-k` selects, 8 passed). rocBLAS call log (`ROCBLAS_LAYER=2`, `ROCBLAS_LOG_BENCH_PATH` per file, `agent/scanrb.py`): complex GEMM calls with n > 2^21 from the four files **79 before** (test_pbc_aft 4 x (6, 3515625, 6) + 1 x (6, 5334336, 6); test_pbc_df_derivatives 16 x (6, 3272481, 6); test_pbc_grad_krhf 52 x (2, 6892100, 2); test_pbc_scf_jk 6 x (3, 4194304, 3)), **0 after**.
- **Affected directories**, 0647712 and e34356b2 side by side (a 0647712 worktree carrying the same libraries), two files at a time per tree:

| directory | 0647712 | e34356b2 |
|---|---|---|
| pbc/df (7 files) | 137/5/6/0 | 141/1/6/0 |
| pbc/grad (18 files) | 185/9/2/0 | 186/8/2/0 |
| pbc/scf (11 files) | 154/16/2/0 | 155/15/2/0 |
| **total** | **476/30/10/0** | **482/24/10/0** |

The 0647712 rows equal the 2026-11-20 validation's per-directory counts. Per test, the only differences are the six targets (failed -> passed). The 24 left are all in the recorded 0647712 classification: pbc/df test_ft_ao_strain_deriv; pbc/grad krks/kuks test_df_rsh_grad, rks test_df_sr_rsh_grad, krks test_sr_rsh_grad, slabdipole x2, slabgate, test_multigrid_image_boundary_strain_deriv; pbc/scf get_rho_*_built x4, ghf x4, soscf x5, gdm krks_uniform_grid and kuhf.
- **Whole upstream CI selection at e34356b2** (all 254 files in 42 directories, wall 3576 s; to save GPU time the 0647712 tree was stopped after the affected directories and the rest compared with the 2026-11-20 run by test name): **2217/40/109/0** over 2366 tests, against **2211/46/109/0** recorded at 0647712 over the same 2366 (that run used per-directory `-n 4 --dist loadfile`). Directories other than the three above have the recorded counts except: properties 20/0 (test_raman_hf_densityfitting passed), scf 209/3 (test_stability_rhf_unstable failed, test_gdm_rhf and test_rhf_df_against_qchem as recorded), tdscf 129/3 (test_rtddft_ris_diffuse failed, test_wb97xv_tda passed). Those four are the tests the 2026-11-19/20 gfx1201 rounds recorded as varying between runs of identical code, unmodified master included, and they are molecular code that never imports pbc/df/ft_ao.py (only pbc modules and the SYCL dpnp helper do). **No new failure.**
- **Cost of one affected call** (`agent/bench.py`, the product `contract('Lk,pLqG->kpqG')` alone, median of 10, one call vs the split, max error against NumPy):

| nk, nao, nGv | rocBLAS n | one call | split |
|---|---|---|---|
| 6, 15, 15625 | 3515625 | 15.17 ms, err 7.2 | 15.54 ms (2 blocks), 3.6e-15 |
| 6, 24, 9261 | 5334336 | 25.07 ms, err 7.4 | 23.36 ms (3), 3.6e-15 |
| 3, 16, 16384 | 4194304 | 17.39 ms, err 4.0 | 10.79 ms (2), 1.4e-15 |
| 2, 10, 68921 | 6892100 | 11.06 ms, err 2.8 | 9.91 ms (4), 9.0e-16 |
| 2, 10, 16384 (below the limit) | 1638400 | 2.49 ms | 2.49 ms (1) |
| 8, 40, 16384 | 26214400 | 1007.08 ms, err 9.7 | 238.99 ms (14), 5.3e-15 |

At most +2.4% (the 3.5 million case), faster elsewhere; the same as the 2026-11-20 figures.

**Other gates.** `jargon.py --port gpu4pyscf`: clean. `prose.py` and `jargon.py -` on the commit message: clean; ASCII; title 56 characters; AI disclosure ("Authored with Claude."), fenced Test Plan, no Co-Authored-By. `audit-commits gpu4pyscf`: OK. Integrity: `git -C projects/gpu4pyscf/src status --porcelain` empty (build output untracked and ignored). Pushed plainly, 06477124..e34356b2; `advance-head gpu4pyscf e34356b2`.

**Owed after this round:** the reviewer for the one-commit delta; the validator on linux-gfx1201 at e34356b2 (the record is validation-failed at 0647712); then **an MI300X (linux-gfx942) run of e34356b2** (the change is inert there: `COMPLEX_GEMM_MAX_N` is None on gfx942, so no product is split; still owed because the head moved); wave32 is still owed by linux-gfx1100, and gfx90a has not run the rescoped heads.

## Review 2026-11-23 (reviewer, linux-gfx1201, fork moat-port @ e34356b delta from 0647712) -- CHANGES REQUESTED

Fleet job on the R9700 host (gfx1201), `HIP_VISIBLE_DEVICES=1`, GPU checks under `ulimit -c 0`, one GPU process at a time, no rebuild (libraries from the porter's build). Scope: the one commit e34356b2 `[ROCm] Split wide complex k-point products on gfx12 GPUs` over 06477124, reviewed with the pr-review skill in local-branch mode (`git diff 06477124...e34356b2`), fact-check done inline.

### Port Correctness

1. **The same rocBLAS defect still corrupts the k-point AFT exchange derivatives at realistic sizes, and the new comment says it does not.** gpu4pyscf/pbc/df/aft_jk.py:642 `contract('Lk,kjig->Ljig', expLk, dm_k)` and :651 `contract('Lk,kjig->Lijg', expLk[:,idx].conj(), dm_k)` (in `get_ek_derivatives`, reached by `get_ek_ip1` and `get_ek_strain_deriv`, aft_jk.py:501/506) are the same `'Lk,k...->L...'` complex product as the krhf/kuhf sites this commit splits, with rocBLAS n = nao*nao*nGv and nGv up to `blksize = min(..., ngrids, 16384)` (aft_jk.py:554). So n > 2**21 from nao = 12 whenever there are at least 16384 grid points, i.e. for nearly any real k-point AFT gradient or stress, not only large bases. Checked on this card at e34356b2 with gpu4pyscf's own `contract` (agent_space/rev_check2.py, L = k = 8, nao = 12, g = 16384, n = 2359296): both patterns return max error 24.9 against a per-row reference, i.e. silently wrong. The CI tests only reach n = 1638400 there (nao = 10; porter audit of 2026-11-20), which is why the six-test evidence does not show it. The porter recorded this coverage limit ("For jeff to weigh", Porter 2026-11-20; repeated 2026-11-23) but no ruling on it follows in notes.md, and the commit went out without one. Meanwhile the upstream-visible comment at gpu4pyscf/pbc/df/ft_ao.py:62-63 ("Complex products that can be wider than that are split below it") reads as covering every such product, which is false.
   Fix, either way needs jeff (question below): (a) split aft_jk.py:642/651 the same way, behind the same `ft_ao.COMPLEX_GEMM_MAX_N` guard with the original lines verbatim in `else:` (preallocate `dm_vG` as (bvk_ncells, nao, nao, nGv), run the whole `'->Ljig'` loop with `out=` slices over blocks of `complex_gemm_blocks(nao, nao, nGv)` on axes j and g, then the `'->Lijg'` loop with `beta=1`, exactly as krhf.py:446-453 already does), and audit the other G-blocked complex products the 2026-11-20 audit named (aft_jk.py:267/277/300, n = nGv*nao) at the same time; or (b) if jeff keeps the scope to the sites the tests reach, reword ft_ao.py:58-63 to name only the products split here and say in the commit body that other k-point products (the AFT exchange derivatives from nao = 12) remain affected until rocBLAS is fixed.

**Question for jeff (headless, nobody to ask):** the gfx12 split as committed leaves `get_ek_derivatives` (k-point AFT exchange gradients and stress) silently wrong on gfx12 from nao = 12. Extend the eighth fix to aft_jk.py:642/651 (about 12 more lines, same pattern and generator), or keep it to the tested sites and document the limitation in the comment and commit body?

### Checks that hold (fact-checked)
- `complex_gemm_blocks` (ft_ao.py:68-75): run with COMPLEX_GEMM_MAX_N = 2**21 over (26,26,5000), (52,52,2000), (10,10,30000), (3,300,10000), (7,1,2**22), (100,100,1), (1,5000,1000): every (axis0, axis2) element covered exactly once and every block at most 2**21 elements (agent_space/rev_check.py). blk0 >= 1 always; blk2 = 0 only when n1 > 2**21 (nao > 2 million), where `lib.prange` raises ValueError from `range(..., 0)` rather than looping.
- krhf.py:443-457 / kuhf.py:447-461 `beta=1` split: the whole `'->LqpG'` loop (writes LpqG[:, :, i-block, g-block]) finishes before the `'->LpqG'` accumulation (LpqG[:, i-block, :, g-block]), which is required because each accumulated block needs first-loop writes from every p block. On this card, with n = 2.7 million: split result exact (0.0) against a narrow-call reference, the unsplit pair wrong by 25.3; the ft_ao `'Lk,pLqG->kpqG'` split exact (0.0). On HIP `contract` is `_contract_einsum` (no cuTENSOR), which writes `out[...] =` and, for beta != 0, `out *= beta; out += tmp` into the strided slices, so the views are written in place.
- Aliasing at ft_ao.py:618-625: `out` lives in `out_buf[0]`, `tmp` in `out_buf[1]` (ft_ao.py:578-581), distinct as in the original call; `out = tmp` equals the original's return value. In krhf/kuhf `LpqG` (scratch2) and `dm_vG` (ao_buf) are distinct; the earlier `tmp` in scratch2 is consumed before.
- CUDA and non-gfx12: `cp.cuda.runtime.is_hip` short-circuits on CUDA, COMPLEX_GEMM_MAX_N stays None, each site runs its `else:` line, identical in text to the removed line (diff checked). No compiled source changed.
- Detection: on this card `is_hip` True, `props['gcnArchName']` = `b'gfx1201'` (bytes), COMPLEX_GEMM_MAX_N = 2097152; `props` is device 0 of `__config__`, already imported by ft_ao.py as `gpu_specs`.
- Commit text: `jargon.py --port gpu4pyscf` clean, `prose.py` on the message clean, ASCII (message and added lines), title 56 characters, `[ROCm]` correct (gfx12/rocBLAS-specific), "Authored with Claude.", fenced Test Plan, no Co-Authored-By, no AMD-internal references. The figures in the body (six test misses, 476/30/10/0 -> 482/24/10/0 over 36 files, 79 -> 0 logged calls, the four timings) match the porter's 2026-11-23 record.
- Footprint: Python only, three files, no helper over `contract`, nothing of the held einsum helper.

## Porter 2026-11-23 (porter, linux-gfx1201 R9700, fork moat-port e34356b -> 7d87782, pushed) -- answer to the 2026-11-23 review: the AFT exchange-derivative products

Same fleet job, environment and method as the porter section above. Took the lock back (`set-state gpu4pyscf linux-gfx1201 porting`, from changes-requested).

**Why this went ahead without a ruling.** The review offered (a) split aft_jk.py:642/651 too, or (b) keep the scope and reword, and wrote the choice for jeff. jeff's request already asks for the workaround "only where gpu4pyscf makes the affected complex products"; aft_jk.get_ek_derivatives is such a place, reached from nao = 12, and covering it is the same plain `contract` chunking under the same guard, not a new design. So this round took (a) and audited the rest. If jeff prefers (b), the new commit can be reverted by itself.

### What the audit found (rocBLAS call logs, `ROCBLAS_LAYER=2`, small cases with the split at its default; `agent/kmap.py`, `agent/kmap2.py`)
- `get_k_kpts` (`_update_vk_` and, through a KRHF SCF with AFTDF, `_update_vk_dmf`), the aft_jk.py:267/277/300 products the review named: the G-by-AO size (74088 = 9261 x 8 at nao 8) lands on rocBLAS **m** or **k**, never n. Not affected; no change.
- get_ek_derivatives: `'Lk,kjig->Ljig'` / `'Lk,kjig->Lijg'` put nao*nao*nGv on n (the review's finding; nGv up to 16384 per block, so from nao = 12). **And** the first step, `'snjk,nlkg->snjlg'` (k-point) and `'sjk,lkg->sjlg'` (Gamma), puts nao*nGv on n (logged `-m 8 -n 74088 -k 8`). With that function's block size `min(0.8*avail/(32*nao^2*bvk_ncells), 16384)`, nao*nGv passes 2^21 for nao from 129 to about 340 at the Gamma point on a 32 GB card (less with more BvK cells). Confirmed: a Gamma-point cell of 13 He atoms with s, p, d shells (130 Cartesian AOs), mesh 26^3, logged one complex call (130, 2129920, 130) and **get_ek_derivatives was off by 13.0** without the split (`agent/ekbig.py`). The same cell with 16 atoms (160 AOs) logged (160, 2621440, 160) and then ran out of GPU memory in upstream's next contraction (card shared with two test processes), so it was not compared.
- `vkG = cp.einsum(...)` and the other calls in the function: n = nGv <= 16384 or small. Not affected.

### Change: one commit, 7d877821 `[ROCm] Split the AFT exchange-derivative complex products on gfx12` (pbc/df/aft_jk.py +34/-6, pbc/df/ft_ao.py comment)
- aft_jk.py imports `COMPLEX_GEMM_MAX_N` and `complex_gemm_blocks` from ft_ao. `'Lk,kjig->Ljig'` then `'->Lijg'` are split like the krhf/kuhf pair (preallocated `dm_vG`, the whole first loop before the `beta=1` loop), when nao*nao*nGv exceeds the limit; `'snjk,nlkg->snjlg'` and `'sjk,lkg->sjlg'` are split along G alone (`lib.prange(0, nGv, COMPLEX_GEMM_MAX_N // nao)`) when nao*nGv exceeds it. Each `else:` branch holds the original lines verbatim; the existing comment block about the second transformation now sits above the `if`.
- The ft_ao.py comment now names where the constant is used instead of claiming every product ("The k-point transforms here and in grad/krhf.py and grad/kuhf.py, and the products in aft_jk.get_ek_derivatives, can be wider than that and are split below it."), answering the review's wording point.
- Lint: ruff 0.15 (both workflow invocations) and flake8: clean.

### Checks (`agent/ekcheck.py`, `agent/ekcheck2.py`, `agent/ekbig.py`; get_ek_derivatives, max abs difference of the (natm+3, 3) result)

| case | rocBLAS n reached | unsplit vs fine split | default split vs fine split |
|---|---|---|---|
| k-point 2x1x1, nao 8, threshold forced to 4096 (both G-only and AO splits exercised; unsplit still correct) | 592704 | 1.05e-15 | 7.8e-16 |
| Gamma, nao 8, threshold 4096 | 74088 | 3.8e-15 | 6.7e-16 |
| k-point 2x1x1, nao 16, mesh 25^3 | 4000000 | **3.26** | 4.4e-15 |
| Gamma, 130 Cartesian AOs, mesh 26^3 | 2129920 | **13.0** | 1.1e-13 |

Time at the 130-AO case: unsplit 11.3 s, default split 11.1 s. The translational sum rule on the ek gradient (`abs(ek.sum(axis=0))`) stays at 1e-14 even when the result is wrong, so it does not detect this defect.

### Tests at 7d877821
- All 62 pbc test files, one process per file, CI selection (aft_jk is imported only by pbc modules): **750/31/59/0**, the same result for every test as e34356b2's run of the same files. So the whole upstream CI selection at 7d877821 is **2217/40/109/0**: the e34356b2 run outside pbc (code that cannot import the change) plus this pbc run; against 0647712's 2211/46/109/0, no new failure.
- `jargon.py --port gpu4pyscf`: clean; `prose.py` and `jargon.py -` on the message: clean; ASCII; title 66 characters; `audit-commits`: OK. Pushed 7d877821 plainly; `advance-head gpu4pyscf 7d877821`. `git -C projects/gpu4pyscf/src status --porcelain` empty (test-generated from_h5.xyz removed).

## Review 2026-11-23 follow-up (reviewer, linux-gfx1201, fork moat-port @ 7d87782 delta from e34356b) -- REVIEW PASSED

Same fleet job and limits as the review above (no rebuild, one GPU process at a time, `ulimit -c 0`, fork read-only). Scope: 7d877821 `[ROCm] Split the AFT exchange-derivative complex products on gfx12` over e34356b2, and the two commits together against 06477124 (`git diff 06477124 7d877821`: aft_jk.py, ft_ao.py, grad/krhf.py, grad/kuhf.py, +87/-13). This answers the one finding of the review above with option (a). No new findings.

### Checks that hold (fact-checked)
- **G-only split shapes** (aft_jk.py:607-613 Gamma, :647-653 k-point): `dms` is (n_dm, nkpts, nao, nao) after `apply_C_mat_CT` (aft_jk.py:540-544, `nao` rebound there to the transformed size), `pqG_conj` is (nkpts, nao, nao, nGv); `tmp` (n_dm, nao, nao, nGv) matches `'sjk,lkg->sjlg'` and `dm_k` (n_dm, nkpts, nao, nao, nGv) matches `'snjk,nlkg->snjlg'`. Block step `COMPLEX_GEMM_MAX_N // nao` keeps each call at nao*blk <= 2**21; zero only for nao > 2**21. On this card with the limit forced to 4096 (agent_space/rev_check3.py), real `dms` with complex `pqG`: both G splits equal the reference to 0.0.
- **dtype**: `np.result_type(dms, pqG_conj)` accepts CuPy arrays and gives complex128 for real or complex `dms`, the type `contract` returns unsplit. `dm_vG` uses `dm_k.dtype` (complex128, as `expLk` is); the same as the unsplit result here.
- **`'Lk,kjig->Ljig'` / `'->Lijg'` split** (aft_jk.py:662-672): the whole first loop writes `dm_vG[:, j-block, :, g-block]` before the `beta=1` loop accumulates into `dm_vG[:, :, j-block, g-block]`; shape (len(expLk), nao, nao, nGv). With the limit forced to 4096, 18 blocks: equal to the unsplit pair to 0.0 (agent_space/rev_check4.py).
- **else: branches verbatim**: the three `else:` bodies are the removed lines character for character; moving `dm_vG = contract('Lk,kjig->Ljig', ...)` below the unchanged comment block only changes where the comment sits, not the order of operations on the CUDA / non-gfx12 path (the comment describes the second transformation, which still follows it).
- **get_k_kpts audit claim**: `_update_vk_` products at aft_jk.py:268 `'ngij,snjk->sngik'` and :293 `'snli,ngij->snglj'` run with g*i = 2.2 million (> 2**21) on this card at the real limit: both exact (0.0) against narrow-call references, so the G-by-AO size does not reach rocBLAS n there, as the porter's call logs say. The `'sngik,nglk->snil'` / `'snglj,nglk->snkj'` products contract over g (k side).
- **Comment** (ft_ao.py:58-64): now names the four places that use the constant; accurate.
- **Commit text of 7d877821**: jargon clean (`jargon.py --port`), `prose.py` clean, ASCII (message and added lines), title 66 characters, `[ROCm]` correct, "Authored with Claude.", fenced Test Plan, no Co-Authored-By. The figures (3.26 / 13.0 off unsplit, 750/31/59/0 over 62 pbc files) match the porter's record. Fork clone `status --porcelain` empty.
- **Scope without a ruling**: jeff can still take option (b) by reverting 7d877821 alone; the e34356b2 commit does not depend on it apart from the comment wording, which would then need the review's rewording.

## Pull request preparation (h), 2026-11-23 (fleet job, linux-gfx1201 R9700, upstream master 871a54a7)

### (h) gfx12 rocBLAS complex GEMM: split wide complex k-point products (final draft; supersedes the 2026-11-20 "(h)" draft above, which was never pushed)
- Branch `pr-1054-gfx12-complex-gemm`, tip **cb7cd14ed77b5fe5b23d3a35797f57c6b07d7b82**, one commit on upstream master **871a54a7** (#1061), upstream's tip at the push (`git ls-remote`). The other `pr-1054-*` branches and their `-merge-*` staging branches were not touched.
- **Upstream moved twice since the drafts:** 61c2a1e -> 5f609f6a (the base jeff named) -> 871a54a7. Between them: #1063 unified backend selection (`gpu4pyscf.BACKEND`, `GPU4PYSCF_BACKEND=hip`, `HIP_ARCHITECTURES`; every `cupy.cuda.runtime.is_hip` in the package replaced by `BACKEND`), #1066 regrouped the compatibility headers, #1062 rewrote the FT-AO kernel, and **two of our seven merged: #1059 (g, indexed_scale double2) and #1061 (e, Cholesky info)**. Of the files this change touches, only **pbc/df/ft_ao.py** changed upstream (#1062 added shell-batch arguments to `ft_ao()`, far from the edited lines; the change applies cleanly); pbc/df/grad/krhf.py, pbc/df/grad/kuhf.py and pbc/df/aft_jk.py are unchanged since 61c2a1e.
- **The one difference from moat-port (e34356b2 + 7d877821):** the gate reads `if BACKEND == 'hip' and ...` with `from gpu4pyscf import BACKEND`, upstream's idiom since #1063, instead of `cp.cuda.runtime.is_hip` (on SYCL builds `cupy` is a stub, and upstream no longer uses `is_hip` anywhere). The rest of the patch is identical line for line (diff of the two patches' +/- lines). One commit here, two on moat-port (the second answering the 2026-11-23 review); the message covers both.
- Stands alone: yes. Built: `GPU4PYSCF_BACKEND=hip HIP_ARCHITECTURES=gfx1201 CMAKE_CONFIGURE_ARGS='-DCMAKE_HIP_FLAGS=-mllvm=-disable-machine-licm -DCMAKE_SHARED_LINKER_FLAGS=-mllvm=-disable-machine-licm' CMAKE_BUILD_ARGS='--parallel 24 --verbose' python setup.py build_py` in a master worktree: exit 0 in 74 s, **11** libraries (upstream now leaves multigrid-v2 off by default, `ENABLE_MULTIGRID_V2`), 96 HIP compile and 11 `--hip-link` lines, flag on all, gfx1201 only. The change is Python only, so the branch worktree used copies of those libraries (and the generated `_build_config.py`).
- Tests, master and branch side by side, all 62 pbc test files (code outside pbc does not import ft_ao.py or aft_jk.py; only pbc modules and the SYCL dpnp helper do), one pytest process per file, CI marker selection, two files at a time per tree: master **661/81/59/13**, branch **667/75/59/13**; per test, the six targets are the only differences (master's first run had one more failure, test_jk_complex_dm, an out-of-memory error while my 160-AO probe shared the card; test_pbc_aft.py rerun alone on master: that test passes, the two targets fail). rocBLAS log of the six tests: 79 complex calls with n > 2^21 on master (the same 79 as at 0647712), 0 on the branch.
- Lint: ruff 0.15 (both workflow invocations) and flake8 clean on master and branch. `jargon.py -C <worktree> --commits/--diff 871a54a7..pr-1054-gfx12-complex-gemm`: clean. `prose.py` and `jargon.py -` on the commit message and this draft: clean; ASCII.
- CUDA impact: none. `BACKEND == 'cuda'` leaves COMPLEX_GEMM_MAX_N None and every site runs its original line in its `else:` branch; no compiled source changes. Not run on an NVIDIA GPU.
- Not run on a second GPU. An MI300X (gfx942) run would show nothing changing there (the gate is off on gfx942); jeff may want it for the same two-GPU wording as the other seven.
- Per the rulings: no `[ROCm]` in the pull-request title (the commit title keeps it), closing lines "Part of #1054." and the Claude Code sentence, and the body says it works around a rocBLAS defect and when it can be removed.

````markdown
Title: Split wide complex k-point products on gfx12 GPUs

On gfx12 GPUs (Radeon RX 9000 series, Radeon AI PRO R9700), several k-point AFT and GDF results are silently wrong. On an R9700, test_ej_ip1_kpts in test_pbc_aft.py misses by 11.0 and test_vk_kpts_vs_fft by 1.4, test_ejk_derivatives_kpts_with_long_range in test_pbc_df_derivatives.py and its UHF version by 7.0e-5 and 4.8e-4, test_vk_hermi1_kpts_vs_aft in test_pbc_scf_jk.py by 0.046, and test_krhf_grad_with_pseudo in test_pbc_grad_krhf.py by about 0.005. The AFT exchange gradients and stress (aft_jk.get_ek_derivatives) are wrong the same way at sizes the tests do not reach. No error is raised.

This works around a rocBLAS defect, not a problem in gpu4pyscf. On these GPUs, rocBLAS complex GEMM (zgemm and cgemm, also through gemm_ex) with n > 2**21 leaves every column from 2**21 on unwritten and returns success; real-valued GEMMs are not affected. Its complex GEMM kernel places the n tiles of 32 columns in grid y, and gfx12 passes the work-group IDs y and z to the kernel as 16-bit values, so the tiles past 65536 * 32 = 2**21 never run. It is reported as ROCm/rocm-libraries#14983. These `contract` calls reach rocBLAS with n above 2**21:

- `'Lk,pLqG->kpqG'` in FTOpt (pbc/df/ft_ao.py) and `'Lk,kpqG->LqpG'` / `'Lk,kpqG->LpqG'` in the k-point GDF ejk derivatives (pbc/df/grad/krhf.py, kuhf.py): n = nao*nao*nGv, 3.3 to 6.9 million in the tests above.
- `'Lk,kjig->Ljig'` / `'Lk,kjig->Lijg'` in aft_jk.get_ek_derivatives: n = nao*nao*nGv with up to 16384 G vectors per block, so from nao = 12 on (off by 3.3 with nao = 16 and 15625 G vectors).
- `'snjk,nlkg->snjlg'` and, at the Gamma point, `'sjk,lkg->sjlg'` in the same function: n = nao*nGv, from nao = 129 on when memory allows the full G block (off by 13.0 at the Gamma point with 130 AOs and 16384 G vectors).

Change: when gpu4pyscf is built for HIP and the device's gcnArchName starts with gfx12 (from the device properties `__config__` already reads), these products are split so that no call exceeds 2**21: along the first AO axis, and also along G when a single AO row is wider than 2**21, or along G alone for the last two. Each piece is the same `contract` call on slices of the operands and the output; where a second product accumulates into the first, the first runs to completion before the second starts. Other GPUs and CUDA run the existing lines unchanged, because COMPLEX_GEMM_MAX_N stays None there. The other complex products in the AFT exchange code put the large dimension on rocBLAS m or k, which the defect does not affect. The split costs nothing measurable on the R9700 (`'Lk,pLqG->kpqG'` alone, median of 10: n = 3.5 million 15.2 -> 15.5 ms, 5.3 million 25.1 -> 23.4 ms, 6.9 million 11.1 -> 9.9 ms, and 1007 -> 239 ms at 26 million; get_ek_derivatives with 130 AOs 11.3 -> 11.1 s).

This can be removed once a ROCm release ships a rocBLAS that writes all columns on gfx12: delete COMPLEX_GEMM_MAX_N, complex_gemm_blocks and the branches that use them, keeping each `else:` line.

Test plan, Radeon AI PRO R9700 (gfx1201), ROCm 10.1.0, CuPy 14.2.0, PySCF 2.14.0, built with `GPU4PYSCF_BACKEND=hip HIP_ARCHITECTURES=gfx1201 python setup.py build_py` plus `-mllvm -disable-machine-licm` passed through `CMAKE_CONFIGURE_ARGS` (see #1055), CI marker selection, one pytest process per test file:

```
pytest gpu4pyscf/pbc/df/tests/test_pbc_aft.py -p no:xdist -m 'not slow and not benchmark and not special' -k 'not _high_cost'
```

| tests (passed/failed/skipped/errors) | master | this branch |
|---|---|---|
| pbc/df | 129/13/6/0 | 133/9/6/0 |
| pbc/grad | 184/9/3/0 | 185/8/3/0 |
| pbc/scf | 114/43/2/13 | 115/42/2/13 |
| the other 26 pbc test files | 234/16/48/0 | 234/16/48/0 |

The six tests named above are the only tests whose result changes; the other master failures are the separate issues listed in #1054. With `ROCBLAS_LAYER=2`, rocBLAS logs 79 complex GEMM calls with n > 2**21 from these six tests on master and none on this branch. get_ek_derivatives with the split threshold forced down to 4096 matches the unsplit path to 1e-15 at sizes below the limit (k-point and Gamma); past the limit the split matches a finer split to 1e-13 where the unsplit path is off by 3.3 and 13.0. Code outside pbc does not import the changed modules.

Part of #1054.

This pull request was prepared with Claude Code (Anthropic), which wrote the change and ran the tests on our hardware; I read and approved it before opening.
````

Checklist line for the issue's Tracking section (draft; nothing posted):

```
- [ ] rocBLAS complex GEMM leaves columns past 2**21 unwritten on gfx12 (ROCm/rocm-libraries#14983): split the wide k-point products in pbc/df until it is fixed
```

### (h) on MI300X (gfx942), 2026-11-24 (fleet job, linux-gfx942 MI300X, evidence for the draft above; nothing pushed, no `pr-1054-*` branch touched)
Requested by jeff: the draft's second-GPU paragraph. The branch was read at cb7cd14e (`git ls-remote`/fetch; tip unchanged) and checked out detached in a scratch worktree beside a detached 871a54a7 worktree; nothing was committed or pushed on either.
- **Environment.** AMD Instinct MI300X (`gcnArchName` b'gfx942:sramecc+:xnack-'), `HIP_VISIBLE_DEVICES=0` from the dispatcher, all GPU work under `ulimit -c 0`. TheRock ROCm SDK 10.1.0 pip, `LD_LIBRARY_PATH=$(rocm-sdk path --root)/lib`; job venv numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, MCFun 0.2.6, h5py 3.16.0, pytest 9.2.0, pytest-timeout 2.4.0, cmake 3.31.6.
- **Build, once, in the master worktree:** `GPU4PYSCF_BACKEND=hip HIP_ARCHITECTURES=gfx942 CMAKE_CONFIGURE_ARGS='-DCMAKE_HIP_FLAGS=-mllvm=-disable-machine-licm -DCMAKE_SHARED_LINKER_FLAGS=-mllvm=-disable-machine-licm' CMAKE_BUILD_ARGS='--verbose --parallel 28' python setup.py build_py`: exit 0 in 94 s, 11 libraries, `--offload-arch=gfx942` only, the flag on 96/96 HIP compile and 11/11 `--hip-link` lines. The branch changes only Python (`git diff --stat 871a54a7 cb7cd14e`: pbc/df/aft_jk.py, ft_ao.py, grad/krhf.py, grad/kuhf.py), so the branch worktree got copies of the 11 libraries and the generated `_build_config.py` (`BACKEND = 'hip'`).
- **The gate is off here:** with `PYTHONPATH=<branch worktree>`, `gpu4pyscf.BACKEND` = 'hip' and `gpu4pyscf.pbc.df.ft_ao.COMPLEX_GEMM_MAX_N` = **None** (on master the name does not exist). **And the defect is absent on this GPU**, so off is right: the CuPy reproducer `(n, 6) @ (6, 6)` against NumPy, complex128 and complex64 at n = 2^21, 2^21 + 1 and 2^21 + 64, gives 0 wrong rows in every case (on the R9700 it gave 1 and 64).
- **Tests:** all 62 pbc test files, one pytest process per file, CI marker selection (`-p no:xdist -m 'not slow and not benchmark and not special' -k 'not _high_cost'`, `OMP_NUM_THREADS=2`, `timeout -k 30 1800` per file, `--timeout 1500`), two files at a time per tree, both trees at once (`utils/timeit.sh gpu4pyscf test`, 605 s). Counts from junit:

| directory | master 871a54a7 | branch cb7cd14e |
|---|---|---|
| pbc/df | 26/112/6/4 | 26/112/6/4 |
| pbc/dft | 113/44/37/0 | 113/44/37/0 |
| pbc/grad | 116/77/3/0 | 116/77/3/0 |
| pbc/scf | 80/77/2/13 | 80/77/2/13 |
| pbc/gw | 0/0/0/21 | 0/0/0/21 |
| pbc/gto, hessian, lib, properties, tools, x2c | 67/5/11/0 | 67/5/11/0 |
| **total (814 tests)** | **402/315/59/38** | **402/315/59/38** |

  **Per test: 0 differences** (same outcome for all 814 test ids). test_multigrid_v2.py exits 5 on both (its one test is skipped: multigrid-v2 is off by default upstream).
- **Limit of this evidence, stated in the paragraph:** on gfx942, 294 of master's failures stop at `assert np.all(nsp_max > 0)` in `ft_ao_scheme` (gpu4pyscf/pbc/df/ft_ao.py:759, cause A, fixed by #1056), and **the six target tests are among them, on both trees**. So on master alone these runs show that nothing changes, but they do not drive the changed products on this GPU; the paragraph says so rather than implying more.

Paragraph for the draft body (after the test-plan table; ASCII, one line):

```
Also run on an AMD Instinct MI300X (gfx942, 64-wide wavefronts) with the same ROCm, packages, build (`HIP_ARCHITECTURES=gfx942`) and selection. That GPU does not have the defect (a complex `(n, 6) @ (6, 6)` is exact past n = 2**21), COMPLEX_GEMM_MAX_N is None there, and nothing changes: the 62 pbc test files give 402/315/59/38 on master and on this branch, with the same result for every test. On that GPU the six tests above, and most of the other pbc failures, stop earlier at the `ft_ao_scheme` assert that #1056 fixes, so they do not reach the changed products on master.

## Validation 2026-11-23 (validator, linux-gfx1201 Radeon AI PRO R9700, fork moat-port @ 7d87782) -- COMPLETED

Same fleet job as the porter rounds above, after the follow-up review passed at 7d877821 (`reviewed_sha` == `head_sha`). Environment as in "Porter 2026-11-23 ... eighth fix"; `HIP_VISIBLE_DEVICES=1`, `ulimit -c 0`; the GPU answered throughout (every liveness check passed, no hang, no reset).

**Build.** projects/gpu4pyscf/src at 7d877821 (== head_sha), `build/` and every in-tree `.so` deleted first, the fork README's ROCm procedure: `USE_HIP=1 GPU_ARCHITECTURES=gfx1201 CMAKE_BUILD_ARGS='--parallel 24 --verbose' python setup.py build_py` in `utils/timeit.sh gpu4pyscf compile`: exit 0 in 176 s, 12 libraries, `--offload-arch=gfx1201` only, `-mllvm -disable-machine-licm` on 100/100 compile and 12/12 link lines. **The 12 libraries are byte-identical (sha256) to the ones every test run of this job used**, which were built at 0647712 (the commits since are Python only). (A first `timeit.sh ... compile` call named a script not yet written and logged a 0-second exit-127 phase; nothing was built by it.)

**Tests (evidence for the exact binaries above):**
- Whole upstream CI selection, one pytest process per file (method in the porter section): **2217/40/109/0** over 2366 tests. Outside pbc this is the e34356b2 run (code that does not import the changed modules); pbc is the 7d877821 run of all 62 pbc files (750/31/59/0, identical per test to e34356b2). Against 0647712 (2211/46/109/0): the six gfx12 targets now pass, nothing else is new.
- On this fresh build (`utils/timeit.sh gpu4pyscf test`): the six targets **6 passed** (8 with the two `_long_range1` siblings). The four tests recorded as varying from run to run on this GPU, rerun once more: test_stability.py 10/0; test_diffuse_orbital_tdscf.py test_rtddft_ris_diffuse passed and test_rtda_ris_diffuse failed (missing d-aug basis, as always); test_tdrks_vv10.py test_wb97xv_tda_triplet failed (its non-triplet twin failed at 0647712, the triplet at 7cbd3d2); test_raman_intensity.py test_raman_hf_densityfitting failed (`mf.converged`; it passed in the full run and fails on unmodified master alone). None is in pbc or imports the change.
- The 40 failures, by class (all in the 0647712 classification): XC CPU fallback for GKS 7; missing d-aug basis 3; upstream HIP design choices 5 (get_rho_*_built x4, pbc x2c test_to_cpu); margins and unresolved PBC 11; newly reached at 7cbd3d2 8 (soscf x5, gdm_kuhf, sr_rsh_grad, krylov); RSH GDF gradient misses 3; gfx1201 convergence and noise 3 (test_gdm_rhf, test_stability_rhf_unstable, test_rtddft_ris_diffuse in that run).

**Gates.** CUDA no-regression compile: not repeated. The deltas since 0647712 change only Python (pbc/df/ft_ao.py, aft_jk.py, grad/krhf.py, grad/kuhf.py), whose CUDA path is the original lines in each `else:` branch; the compiled sources are those of 0647712, whose CUDA gate is recorded (nvcc 12.8 at 7cbd3d2 plus NVRTC for the 0647712 kernel). `python3 utils/jargon.py --port gpu4pyscf`: clean. Documentation: the fork README's ROCm section, unchanged by these commits and the procedure used above. Integrity: `git -C projects/gpu4pyscf/src status --porcelain` empty.

**Verdict:** completed at 7d877821.

**Owed:** an MI300X (linux-gfx942) run of 7d877821 (the gate is off there, so the code is inert, but the head moved past its 0647712 validation); linux-gfx1100 (wave32) and linux-gfx90a have not run the rescoped heads.

## Validation 2026-11-24 (validator, linux-gfx942 MI300X, fork moat-port @ 7d87782) -- COMPLETED

Fleet job dispatched by jeff, after the (h) evidence above (same job, environment and venv as that section). Method of the 2026-11-19 linux-gfx942 validation at 0647712, a full run (no carry-forward: `classify 0647712 7d87782` says `mixed`, four Python files).
- **Build.** projects/gpu4pyscf/src a fresh clone of moat-port at 7d877821 (== head_sha), the fork README's procedure: `USE_HIP=1 GPU_ARCHITECTURES=gfx942 CMAKE_BUILD_ARGS='--parallel 28 --verbose' python setup.py build_py`, no extra configure arguments, in `utils/timeit.sh gpu4pyscf compile`: exit 0 in 158 s, 12 libraries, `--offload-arch=gfx942` only, `-mllvm -disable-machine-licm` (the committed CMake option) on 100/100 HIP compile and 12/12 `--hip-link` lines. GPU AMD Instinct MI300X (gfx942:sramecc+:xnack-), `HIP_VISIBLE_DEVICES=0`, `ulimit -c 0`.
- **Tests.** Upstream's CI selection, one pytest process per test file over all 254 files in 42 directories (`-p no:xdist -m 'not slow and not benchmark and not special' -k 'not _high_cost'`, `OMP_NUM_THREADS=2`, `timeout -k 30 1800` per file, four files at a time), `utils/timeit.sh gpu4pyscf test`, wall 1311 s: **2217 passed / 40 failed / 109 skipped / 0 errors** (0647712 on this platform: 2218/39/109/0). No timeout, no hang, no sticky HIP error; 12 files exit 5 (everything deselected or skipped by the selection), as before.
- **Per test against the per-test record of 7cbd3d2 on this platform** (junit of the 2026-11-19 rescope job): the only test failing now that was not failing then is tdscf test_diffuse_orbital_tdscf.py `test_rtddft_ris_diffuse` (`assert np.all(td.converged)`), the fp32 eigensolver noise-floor test recorded under "The 17th failure" (fails often under concurrent load on gfx942). Rerun alone three times on the same build: **passed 3 of 3**. It is molecular code that does not import the changed pbc modules. The other 39 are the 0647712 classification (7 XC CPU fallback, 3 missing d-aug basis, 5 upstream HIP design choices, 13 margins/noise/unresolved PBC, 8 newly reached at 7cbd3d2, 3 RSH GDF gradient misses).
- **The gfx12 change is inert here, as intended:** `COMPLEX_GEMM_MAX_N` is None on gfx942 and the rocBLAS defect is absent (CuPy reproducer, 0 wrong rows past n = 2^21; (h) section). The six gfx12 target tests (test_ej_ip1_kpts, test_vk_kpts_vs_fft, test_ejk_derivatives_kpts_with_long_range and its UHF version, test_vk_hermi1_kpts_vs_aft, test_krhf_grad_with_pseudo) **all pass** at 7d877821 on this GPU, through the unsplit `else:` lines.
- **CUDA no-regression gate:** not repeated, no nvcc on this host and nothing compiled changed: `git diff --stat 0647712 7d87782` over README.md, `*.cu`, `*.h`, `*.cuh`, `*.cpp`, `CMakeLists.txt` and setup.py is empty; the CUDA path of the four Python files is the original line in each `else:` branch. The nvcc 12.8 gate at 7cbd3d2 plus the NVRTC check of 0647712's kernel cover the compiled sources.
- **Other gates.** `python3 utils/jargon.py --port gpu4pyscf`: clean. Documentation: the fork README's "Building for AMD GPUs (ROCm)" section, unchanged since 0647712, is the procedure used above. Integrity: `git -C projects/gpu4pyscf/src status --porcelain` empty (the test-generated `from_h5.xyz` removed; build output ignored).

**Verdict:** completed at 7d877821.

**Not covered:** wave32 is satisfied by linux-gfx1201 at this head; linux-gfx1100 and linux-gfx90a have not run the rescoped heads.

**For the (h) draft, if jeff wants it** (not in the paragraph, because the fork is not master plus this pull request): with #1056's fix and the other open fixes underneath, as on the fork head, the six target tests pass on the MI300X with the split off, so there the changed files are reached and change nothing.

## README known issue instead of #1055, 2026-11-24 (fleet job, linux-gfx942 MI300X, upstream master c9eea22a; not a pipeline round)

Requested by jeff after sunqm's reply on #1055 (2026-11-24): compiler bugs should not be handled by changing code or build configuration; document the affected ROCm version and GPUs as a known issue in the README and link #1055 for the workaround. jeff agreed: a small README pull request, and #1055 is closed and stays as the reference. No stage, platform record, lock or `moat-port` touched.

### Environment
MI300X (`gcnArchName` gfx942:sramecc+:xnack-), `HIP_VISIBLE_DEVICES=6` from the dispatcher, all GPU work under `ulimit -c 0`. TheRock ROCm SDK 10.1.0 pip (HIP 7.16.26385, AMD clang 24.0.0 d6f6cb69), `LD_LIBRARY_PATH=$(rocm-sdk path --root)/lib` at run time. Job venv: numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, MCFun 0.2.6 (CI's pin; see below), pytest 9.2.0, pytest-timeout 2.4.0. Upstream master c9eea22a (still upstream's tip at the push, `git ls-remote`).

### How CMake flags reach the README install path
- setup.py (no pyproject.toml; pip uses the setuptools legacy backend, builds in-tree): `CMAKE_CONFIGURE_ARGS` is appended to the configure command with `configure_args.split(' ')`, so it is split on spaces. `-DCMAKE_HIP_FLAGS=-mllvm -disable-machine-licm` would become two arguments; the flag must be written `-mllvm=-disable-machine-licm` (clang accepts the `=` form). `CMAKE_BUILD_ARGS` goes to `cmake --build` (after a hard-coded `-j 8`). These are the only two pass-through variables, besides `HIP_ARCHITECTURES`.
- `CMAKE_HIP_FLAGS` alone is enough. The 11 HIP libraries link with `-fgpu-rdc --hip-link` (target_link_options), so device code is generated at link time, and CMake's HIP link rule puts `CMAKE_HIP_FLAGS` on that line. `CMAKE_SHARED_LINKER_FLAGS` is useless anyway: lib/CMakeLists.txt:211 overwrites it with `-Wl,--no-as-needed`.
- Proof, verbose build (`... CMAKE_BUILD_ARGS=--verbose pip install -v --no-deps --prefix <dir> .`, same flags): configure line ends `-DCMAKE_HIP_FLAGS=-mllvm=-disable-machine-licm -DGPU4PYSCF_BACKEND=hip`; `-mllvm=-disable-machine-licm` on **96/96** HIP `.cu` compile lines and **11/11** `--hip-link` lines (each also has `-fgpu-rdc`); `--offload-arch=gfx942` only. The exact README-command install's own build tree agrees: CMakeCache `CMAKE_HIP_FLAGS:STRING=-mllvm=-disable-machine-licm`, the flag in 11/11 `link.txt` and 11/11 `flags.make`. No-flag build tree: 0 occurrences.
- Host note, not for the README: this job venv's `cmake` is a Python shim from a symlinked base env that pip's isolated build cannot import (`ModuleNotFoundError: No module named 'cmake'`); a `bin/cmake` symlink to the real 3.31.6 binary was put first on PATH. A normal user's cmake does not have this problem.

### Runs (each install fresh: the README command into the job venv; the no-flag one with `--prefix` and `PYTHONPATH`)
- README command `GPU4PYSCF_BACKEND=hip CMAKE_CONFIGURE_ARGS="-DCMAKE_HIP_FLAGS=-mllvm=-disable-machine-licm" pip install .`: exit 0 in 121 s, package `gpu4pyscf-rocm7x 1.9.1`, 11 libraries. Plain `GPU4PYSCF_BACKEND=hip pip install .`: exit 0 in 126 s.
- RHF water/def2-svp (#1055's one-liner): flag install **-75.96097516696526**, CPU PySCF -75.96097516698238 (1.7e-11), 30 s. No-flag install: **`HSA_STATUS_ERROR_MEMORY_FAULT`, faulting kernel `rys_k_kernel`**, GPU hang analysis, then hung until `timeout 300` killed it (rc 124). (Earlier rounds saw `MEMORY_APERTURE_VIOLATION` for the same fault; the README says "memory access fault", which covers both.)
- scf and dft, flag install, one pytest process per file, `--import-mode=importlib` from an empty directory so the installed package is tested (checked: `gpu4pyscf.__file__` in the venv), `-p no:xdist -m 'not slow and not benchmark and not special' -k 'not _high_cost'`, `OMP_NUM_THREADS=4`, four files at a time, `timeout -k 30 1800` per file, 286 s: **401 passed / 1 failed / 23 skipped / 0 errors over all 32 files** (scf 221/0/14/0, 19 files; dft 180/1/9/0, 13 files). No fault, no hang. The one failure: test_gks.py::test_mcol_gks_mgga, -28.188227223930294 vs -28.188215296679516 (1.2e-5, places=5); multi-collinear meta-GGA through the CPU libXC fallback, not a d-shell kernel.
- MCFun: the first run had MCFun 0.3.0 (unpinned), which gave 16 more failures in test_gks.py and test_numint2c.py (`TypeError: eval_xc_eff() got an unexpected keyword argument 'collinear_threshold'`). Upstream CI pins `MCFun==0.2.6`; with it those two files give 10/1 and 12/0 (+6 subtests). The counts above use the 0.2.6 rerun of those two files and the first run for the other 30.

### ROCm 10.2
No ROCm 10.2 or newer toolchain on this host (only the TheRock 10.1.0 SDK; three public ROCm wheel indexes probed for gfx94X `rocm-sdk-devel` list no 10.x wheel at all). So no new check of a 10.2-compiled kernel and no 10.2 run; the README and drafts state the fix as "in ROCm 10.2 and later, by branch history and a static check of the compiled kernel (d6f6cb69 plus 8c6e07731faf), not confirmed by a 10.2 run" (claude-shared plan therock-10-1-machinelicm-vgpr-clobber-reduce.md).

### The change: branch `pr-1054-readme-rocm-10-1` on AMD-Ecosystem/gpu4pyscf, tip **e241b11f10ff5f16c4dbefb23525b10afd81b03e** (one commit on upstream master c9eea22a, pushed)
README.md +12: a `> [!WARNING]` block after the two ROCm `[!NOTE]` blocks in "Building for AMD GPUs (ROCm)", hard-wrapped like the rest of the README. Commit `[ROCm] Document the ROCm 10.1 d-shell fault on MI200/MI300 in README` (68 characters; `[ROCm]` kept on the commit per jeff's 2026-11-19 ruling, none on the PR title). The first local commit had no prefix; the branch was re-cut from master before any push (nothing published was rewritten). `jargon.py -C <clone> --commits/--diff upstream/master..pr-1054-readme-rocm-10-1`: clean; `prose.py` on the commit body: clean; ASCII only. The README text itself is hard-wrapped on purpose (file style, not a GitHub body).

```
> [!WARNING]
> Known issue with ROCm 10.1 on MI200 and MI300 series GPUs (gfx90a, gfx942): a
> compiler bug miscompiles the Rys J/K kernels, so calculations with d shells
> (for example RHF/def2-svp) fail with a GPU memory access fault and then hang.
> Radeon GPUs did not show it. The compiler fix is in ROCm 10.2 and later (from
> the compiler sources and the compiled kernel; not yet confirmed by a run on
> these GPUs). With ROCm 10.1, build with machine LICM disabled
> (see [#1055](https://github.com/pyscf/gpu4pyscf/pull/1055)):
> ```sh
> GPU4PYSCF_BACKEND=hip CMAKE_CONFIGURE_ARGS="-DCMAKE_HIP_FLAGS=-mllvm=-disable-machine-licm" pip install .
> ```
```

### Draft pull request for jeff (nothing posted; head AMD-Ecosystem:pr-1054-readme-rocm-10-1, base pyscf:master). `prose.py` and `jargon.py`: clean.

Title: Document the ROCm 10.1 d-shell fault on MI200/MI300 in the README

````markdown
With ROCm 10.1 on MI200 and MI300 series GPUs (gfx90a, gfx942), the compiler miscompiles the Rys J/K kernels: any calculation with d shells (RHF water/def2-svp is enough) faults with a GPU memory access violation in `rys_k_kernel` and then hangs. Radeon GPUs (gfx1100, gfx1201) did not show it. The compiler fix (LLVM 8c6e07731faf) is in ROCm 10.2 and later, by the compiler's branch history and a static check of the compiled kernel; it has not been confirmed by a ROCm 10.2 run on these GPUs.

As discussed in #1055, this documents the issue instead of changing the build: a known-issue note in "Building for AMD GPUs (ROCm)" with the affected ROCm release and GPUs, what users see, and the one-line build command that disables machine LICM, linking #1055 for the details. The flag is written as `-mllvm=-disable-machine-licm` because setup.py splits `CMAKE_CONFIGURE_ARGS` on spaces, and `CMAKE_HIP_FLAGS` is enough: CMake's HIP link rule passes it to the `-fgpu-rdc` link step, where the device code is generated.

Tested on an MI300X (gfx942) with ROCm 10.1.0, CuPy 14.2.0, PySCF 2.14.0 at master c9eea22a, each install in a fresh environment:

```
GPU4PYSCF_BACKEND=hip CMAKE_CONFIGURE_ARGS="-DCMAKE_HIP_FLAGS=-mllvm=-disable-machine-licm" pip install .
python -c "from pyscf import gto; from gpu4pyscf import scf; mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='def2-svp'); print(scf.RHF(mol).kernel())"
```

- With the command from the note: RHF water/def2-svp gives -75.96097516696526 (1.7e-11 from CPU PySCF); scf and dft with the CI marker selection, one pytest process per file, give 401 passed, 1 failed (test_mcol_gks_mgga, 1.2e-5 from its reference), 23 skipped. The verbose build log has the flag on all 96 HIP compile lines and all 11 `--hip-link` lines.
- With plain `GPU4PYSCF_BACKEND=hip pip install .`: the same RHF run faults with `HSA_STATUS_ERROR_MEMORY_FAULT` in `rys_k_kernel` and hangs until killed.

This pull request was prepared with Claude Code (Anthropic), which wrote the change and ran the tests on our hardware; I read and approved it before opening.

Part of #1054.
````

The body ends with the disclosure sentence of jeff's 2026-11-19 ruling and then "Part of #1054." (the request asked for the body to end with that line; both are kept by putting the disclosure first).

### Draft reply on #1055 for jeff (post after the new pull request is open, fill in its number, then close #1055). `prose.py` and `jargon.py`: clean.

```
The known issue is now documented in the README in #<NEW_PR>, which links back here, so I'm closing this pull request; it stays as the reference for the workaround.
```

### For jeff
1. Open the pull request from `pr-1054-readme-rocm-10-1` with the title and body above.
2. Post the #1055 reply with the new number and close #1055 (not merged).
3. The 1054 tracking issue's checklist line for #1055 may want a note that it became the README known issue; not drafted.
## Pull request preparation (h), refresh 2026-11-24 (fleet job, linux-gfx1201 R9700, upstream master c9eea22a) -- branch `pr-1054-gfx12-complex-gemm-2`

### Ruling 2026-11-24 (jeffdaily): send (h) as a code change, wider scope kept
jeffdaily, 2026-11-24: send this as a code change ("A"), with the wider scope kept (all four affected products, the two in `aft_jk.py` included). Context he weighed: on https://github.com/pyscf/gpu4pyscf/pull/1055 the maintainer sunqm wrote that handling compiler bugs by changing code is not the right solution; this change differs because the results are silently wrong and no released ROCm has the rocBLAS fix, and the description must say plainly how to remove the workaround once rocBLAS is fixed.

Not a pipeline round: no stage, platform record or lock was changed; the fork's `moat-port` and every other `pr-1054-*` branch were not touched (`pr-1054-gfx12-complex-gemm` still at cb7cd14e). Nothing was posted on GitHub; the only writes are the new fork branch and this record.

### The branch
- `pr-1054-gfx12-complex-gemm-2` on AMD-Ecosystem/gpu4pyscf, tip **a94d9e0f69ccd65ea8090250b8f39e24896bc88a**, one commit on upstream master **c9eea22a** (#1060), upstream's tip at the push and still its tip afterwards (`git ls-remote`). New branch, plain push.
- **Upstream's six commits since 871a54a7:** 1d216e2c (#1068, CONTRIBUTING.md and `agent-recipes/`), f5034237 (#1071, SYCL CI and rawkernel prelude), ce364268 (#1058, HIP shm_size reserve), 9381d76a (#1056, ft_aopair Gv tile 32), 2fb89cf0 (#1057), c9eea22a (#1060). Of the four files this change touches only `pbc/df/ft_ao.py` changed: #1056 removed `libpbc.PBC_warp_size` / `WARP_SIZE` (five lines just above the block this change adds) and made `ft_ao_scheme`'s `nGv_per_block` default 32; neither is near an edited line. **What had to change because of them: nothing.** `git cherry-pick cb7cd14e` onto c9eea22a merged automatically; the only effect is a -5 line offset of the two ft_ao.py hunks. The +/- lines of the new commit are identical to cb7cd14e's (diff of the two patches' +/- lines empty). aft_jk.py, grad/krhf.py and grad/kuhf.py are unchanged upstream since 871a54a7.
- **Commit message** changed from cb7cd14e: the Change paragraph names `gpu4pyscf.BACKEND` and the SYCL backend; the Cause paragraph adds "no ROCm release has the fix yet"; the removal instruction is its own paragraph ("Removing it: once a ROCm release ships a rocBLAS that writes all columns on gfx12, delete COMPLEX_GEMM_MAX_N, complex_gemm_blocks and every `if COMPLEX_GEMM_MAX_N is not None ...` branch, keeping the line in each `else:`. Nothing else depends on them."); the Test Plan shows the full build line with `CMAKE_CONFIGURE_ARGS` and the per-file loop, and carries the new counts; the cost line carries the re-measured numbers. Title unchanged (57 characters), "Authored with Claude.", no Co-Authored-By, ASCII.

### Upstream's CONTRIBUTING.md and coding-style recipe, point by point
CONTRIBUTING.md points GPU-kernel, backend-dispatch and build changes at `agent-recipes/skills/gpu4pyscf-coding-style.template.md`; its other points (PySCF parity, CuPy/NumPy mixing, `to_cpu`, sm_70) do not bear on this change.
- **"Use only `gpu4pyscf.BACKEND` ... to select backend-specific Python code. Test supported backends explicitly."** Met. The gate is `if BACKEND == 'hip' and gpu_specs.get('gcnArchName', b'').startswith(b'gfx12'):` in ft_ao.py with `from gpu4pyscf import BACKEND` (the import `__config__.py` uses since #1058). The backend is tested first with an explicit `== 'hip'`, as in `__config__.py` and multigrid_v3.py; `and` short-circuits, so the device's architecture name is read only on a HIP build, never on CUDA or SYCL. `gpu_specs` is `__config__.props`, already imported by ft_ao.py, so nothing new runs at import. No `cupy.cuda.runtime.is_hip` anywhere. The architecture check is a property of the device, which `BACKEND` cannot express; it refines a branch already selected by `BACKEND`, so it does not compete with it.
- **Compact code, follow nearby code, smallest complete change, no refactor of existing helpers.** Met: each site keeps its original line verbatim in an `else:`; one module constant and one small generator are added; no existing helper (`contract` included) is changed; no renaming or reformatting.
- **"Ask when an unresolved scientific convention ... materially affects the result."** Not applicable: the split is exact re-blocking of the same product (agreement to 1e-15 or better where both paths are correct).
- **`threadIdx_x` macros, warp width, lane masks, CMake.** Not applicable: no kernel, CMake or compiled source changes.
- **Nothing else in the recipe asks for a change.**

### Build and tests on this GPU (Radeon AI PRO R9700, gfx1201, `HIP_VISIBLE_DEVICES=1`, `ulimit -c 0`)
Environment: TheRock ROCm SDK 10.1.0 pip (rocBLAS 5.7), `LD_LIBRARY_PATH=$(rocm-sdk path --root)/lib`; job venv numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, MCFun 0.2.6, h5py 3.16.0, pytest 9.2.0, pytest-timeout 2.4.0, cmake 3.31.6, ruff 0.15.0, flake8 7.5.0. Scratch scripts are copies of the 2026-11-23 job's (`runfile.sh`, `sixlog.sh`, `scanrb.py`, `count.py`, `ekcheck2.py`, `ekbig.py`, `bench.py`), not durable.
- **Build, both trees** (master worktree at c9eea22a and the branch), each `GPU4PYSCF_BACKEND=hip HIP_ARCHITECTURES=gfx1201 CMAKE_CONFIGURE_ARGS='-DCMAKE_HIP_FLAGS=-mllvm=-disable-machine-licm -DCMAKE_SHARED_LINKER_FLAGS=-mllvm=-disable-machine-licm' CMAKE_BUILD_ARGS='--parallel 12 --verbose' python setup.py build_py` in `utils/timeit.sh gpu4pyscf compile`: exit 0 in 77 s each, 11 libraries, `--offload-arch=gfx1201` only, the flag on 96/96 HIP compile and 11/11 `--hip-link` lines. (This time the branch was built rather than given master's libraries; the compiled sources are identical, the .so files differ only by build path.)
- **Tests:** all 62 pbc test files (same list as (h)), one pytest process per file, `-p no:xdist -m 'not slow and not benchmark and not special' -k 'not _high_cost'`, `OMP_NUM_THREADS=2`, `timeout -k 30 1800` per file, two files at a time per tree, both trees at once (`utils/timeit.sh gpu4pyscf test`, wall 2217 s). Counts from junit (passed/failed/skipped/errors):

| directory | master c9eea22a | branch a94d9e0f |
|---|---|---|
| pbc/df (7 files) | 137/5/6/0 | 141/1/6/0 |
| pbc/grad (18 files) | 185/8/3/0 | 186/7/3/0 |
| pbc/scf (11 files) | 154/16/2/0 | 155/15/2/0 |
| the other 26 pbc files (dft, gto, gw, hessian, lib, properties, tools, x2c) | 243/7/48/0 | 243/7/48/0 |
| **total (814 tests)** | **719/36/59/0** | **725/30/59/0** |

  Per test, the six targets (test_ej_ip1_kpts, test_vk_kpts_vs_fft, test_ejk_derivatives_kpts_with_long_range, test_uhf_ejk_derivatives_kpts_with_long_range, test_vk_hermi1_kpts_vs_aft, test_krhf_grad_with_pseudo) go failed -> passed and nothing else changes. One correction is folded into the branch column: in the joint run, test_pbc_numint.py test_eval_ao_kpt and test_eval_ao_kpts failed on the branch with `hipErrorOutOfMemory` in numint's own `contract('Lks,cLig->kcigs', ...)` (unchanged code; numint imports only `libpbc` and `PBCIntEnvVars` from ft_ao) while four test processes shared the 32 GB card; rerun alone on each tree, the file passes **32/32 on master and on the branch**. Raw branch column before the rerun: 723/32/59/0. test_multigrid_v2.py exits 5 on both (its test is skipped; multigrid-v2 is off by default). No liveness failure, no hang.
- **Against (h) at 871a54a7:** the 13 pbc/scf setup errors are gone on both trees (master now 0 errors), and master has 45 fewer failures (81 -> 36), from upstream's commits since 871a54a7 (not attributed per test); the change's effect is the same six tests.
- **rocBLAS (`ROCBLAS_LAYER=2`, the six tests, `sixlog.sh` + `scanrb.py`):** complex GEMM calls with n > 2^21: **master 79** (test_pbc_aft 4 x (6, 3515625, 6) + 1 x (6, 5334336, 6); test_pbc_df_derivatives 16 x (6, 3272481, 6); test_pbc_grad_krhf 52 x (2, 6892100, 2); test_pbc_scf_jk 6 x (3, 4194304, 3)), the same 79 as at 871a54a7 and 0647712; **branch 0**. Six tests on master: 6 failed; on the branch: 6 passed (8 with the two `_long_range` siblings).
- **Split checks re-run on the branch:** `ekcheck2.py` (get_ek_derivatives, threshold forced to 4096 vs default vs none): k-point nao 8 and Gamma nao 8 agree to 1.3e-15 and 8.3e-16; k-point nao 16 with 15625 G (n = 4.0M) unsplit off by 3.26, default split 8.9e-15. `ekbig.py` (Gamma, 117 AOs, 17576 G): unsplit off by 13.0, default split 8.5e-14 vs a 2^18 split; 11.3 s unsplit, 10.4 s split. `bench.py` (`'Lk,pLqG->kpqG'`, median of 10): n = 3.5M 15.19 -> 15.52 ms, 5.3M 25.18 -> 23.36 ms, 4.2M 17.29 -> 10.74 ms, 6.9M 11.07 -> 9.91 ms, 26M 1006.1 -> 240.4 ms; split errors 9e-16 to 5.3e-15, unsplit 2.8 to 9.7.
- **Lint:** `ruff check --config .ruff.toml --unsafe-fixes gpu4pyscf` and `ruff check --select NPY --ignore NPY002 gpu4pyscf` (ruff 0.15.0, upstream's lint workflow): all checks passed; flake8 on the four files: clean. `jargon.py -C <clone> --commits upstream/master..HEAD` and `--diff`: clean. `prose.py` on the commit message and on the draft body below: clean; ASCII.
- **CUDA and SYCL:** `BACKEND != 'hip'` leaves COMPLEX_GEMM_MAX_N None and every site runs its original line in its `else:`; no compiled source changes. Not run on an NVIDIA GPU or a SYCL device.

### Draft title and body for `pr-1054-gfx12-complex-gemm-2` (supersedes the (h) draft above; nothing posted)
Changes from the (h) draft: the numbers (table, rocBLAS count unchanged at 79, cost line re-measured); "no released ROCm has the fix" added to the cause; the gate described through `gpu4pyscf.BACKEND`; the removal paragraph made explicit; "the other master failures are the separate issues listed in #1054" rewritten (master's remaining 36 pbc failures were not re-matched against #1054's list); the MI300X paragraph, whose claim that the tests stop at the `ft_ao_scheme` assert is no longer true now that #1056 has merged, replaced by a marked placeholder. **V100:** the recorded (h) draft has no V100 paragraph (searched the whole notes.md: the only V100 text is in draft (i), the J-engine lane mask). If jeff's copy of the draft carries one, it goes where the second placeholder is, marked as measured at 871a54a7.

````markdown
Title: Split wide complex k-point products on gfx12 GPUs

On gfx12 GPUs (Radeon RX 9000 series, Radeon AI PRO R9700), several k-point AFT and GDF results are silently wrong. On an R9700, test_ej_ip1_kpts in test_pbc_aft.py misses by 11.0 and test_vk_kpts_vs_fft by 1.4, test_ejk_derivatives_kpts_with_long_range in test_pbc_df_derivatives.py and its UHF version by 7.0e-5 and 4.8e-4, test_vk_hermi1_kpts_vs_aft in test_pbc_scf_jk.py by 0.046, and test_krhf_grad_with_pseudo in test_pbc_grad_krhf.py by about 0.005. The AFT exchange gradients and stress (aft_jk.get_ek_derivatives) are wrong the same way at sizes the tests do not reach. No error is raised.

This works around a rocBLAS defect, not a problem in gpu4pyscf. On these GPUs, rocBLAS complex GEMM (zgemm and cgemm, also through gemm_ex) with n > 2**21 leaves every column from 2**21 on unwritten and returns success; real-valued GEMMs are not affected. Its complex GEMM kernel places the n tiles of 32 columns in grid y, and gfx12 passes the work-group IDs y and z to the kernel as 16-bit values, so the tiles past 65536 * 32 = 2**21 never run. It is reported as ROCm/rocm-libraries#14983, and no ROCm release has the fix yet. Because the wrong results come with no error, I think a contained workaround is worth carrying until then. These `contract` calls reach rocBLAS with n above 2**21:

- `'Lk,pLqG->kpqG'` in FTOpt (pbc/df/ft_ao.py) and `'Lk,kpqG->LqpG'` / `'Lk,kpqG->LpqG'` in the k-point GDF ejk derivatives (pbc/df/grad/krhf.py, kuhf.py): n = nao*nao*nGv, 3.3 to 6.9 million in the tests above.
- `'Lk,kjig->Ljig'` / `'Lk,kjig->Lijg'` in aft_jk.get_ek_derivatives: n = nao*nao*nGv with up to 16384 G vectors per block, so from nao = 12 on (off by 3.3 with nao = 16 and 15625 G vectors).
- `'snjk,nlkg->snjlg'` and, at the Gamma point, `'sjk,lkg->sjlg'` in the same function: n = nao*nGv, from nao = 129 on when memory allows the full G block (off by 13.0 at the Gamma point with 130 AOs and 16384 G vectors).

Change: when `gpu4pyscf.BACKEND` is `'hip'` and the device's gcnArchName starts with gfx12 (from the device properties `__config__` already reads), these products are split so that no call exceeds 2**21: along the first AO axis, and also along G when a single AO row is wider than 2**21, or along G alone for the last two. Each piece is the same `contract` call on slices of the operands and the output; where a second product accumulates into the first, the first runs to completion before the second starts. Other GPUs and the CUDA and SYCL backends run the existing lines unchanged, because COMPLEX_GEMM_MAX_N stays None there. The other complex products in the AFT exchange code put the large dimension on rocBLAS m or k, which the defect does not affect. The split costs nothing measurable on the R9700 (`'Lk,pLqG->kpqG'` alone, median of 10: n = 3.5 million 15.2 -> 15.5 ms, 5.3 million 25.2 -> 23.4 ms, 6.9 million 11.1 -> 9.9 ms, and 1006 -> 240 ms at 26 million; get_ek_derivatives at the Gamma point with 117 AOs 11.3 -> 10.4 s).

How to remove it: once a ROCm release ships a rocBLAS that writes all columns on gfx12, delete COMPLEX_GEMM_MAX_N and complex_gemm_blocks from pbc/df/ft_ao.py and every `if COMPLEX_GEMM_MAX_N is not None ...` branch in ft_ao.py, aft_jk.py, grad/krhf.py and grad/kuhf.py, keeping the line in each `else:`. Nothing else depends on them.

Test plan, Radeon AI PRO R9700 (gfx1201), ROCm 10.1.0, CuPy 14.2.0, PySCF 2.14.0, built with `-mllvm -disable-machine-licm` passed through `CMAKE_CONFIGURE_ARGS` (see #1055), CI marker selection, one pytest process per test file:

```
GPU4PYSCF_BACKEND=hip HIP_ARCHITECTURES=gfx1201 CMAKE_CONFIGURE_ARGS="-DCMAKE_HIP_FLAGS=-mllvm=-disable-machine-licm -DCMAKE_SHARED_LINKER_FLAGS=-mllvm=-disable-machine-licm" python setup.py build_py
for f in $(find gpu4pyscf/pbc -name 'test_*.py'); do
  pytest $f -p no:xdist -m 'not slow and not benchmark and not special' -k 'not _high_cost'
done
```

| pbc tests (passed/failed/skipped/errors) | master | this branch |
|---|---|---|
| pbc/df | 137/5/6/0 | 141/1/6/0 |
| pbc/grad | 185/8/3/0 | 186/7/3/0 |
| pbc/scf | 154/16/2/0 | 155/15/2/0 |
| the other 26 pbc test files | 243/7/48/0 | 243/7/48/0 |

The six tests named above are the only tests whose result changes; the other failures occur on master too and do not involve the changed code. With `ROCBLAS_LAYER=2`, rocBLAS logs 79 complex GEMM calls with n > 2**21 from these six tests on master and none on this branch. get_ek_derivatives with the split threshold forced down to 4096 matches the unsplit path to 1e-15 at sizes below the limit (k-point and Gamma); past the limit the split matches a finer split to 1e-13 where the unsplit path is off by 3.3 and 13.0. Code outside pbc does not import the changed modules.

[PLACEHOLDER, MI300X, to be filled from jeff's session on the gfx942 host before opening: the result of the same build (`HIP_ARCHITECTURES=gfx942`) and selection on master c9eea22a and this branch, and whether COMPLEX_GEMM_MAX_N is None there. With #1056 merged, the six tests now reach the changed products on that GPU, so the paragraph can say whether they pass on both trees.]

[PLACEHOLDER, V100: no V100 paragraph is recorded for this pull request. If one is added, it was measured at the old base 871a54a7 and must say so.]

Part of #1054.

This pull request was prepared with Claude Code (Anthropic), which wrote the change and ran the tests on our hardware; I read and approved it before opening.
````

Checklist line for the issue's Tracking section, unchanged from (h) (draft; nothing posted):

```
- [ ] rocBLAS complex GEMM leaves columns past 2**21 unwritten on gfx12 (ROCm/rocm-libraries#14983): split the wide k-point products in pbc/df until it is fixed
```

**Open for jeff:** (1) the sentence "Because the wrong results come with no error, I think a contained workaround is worth carrying until then." is new, written in his voice as the answer to sunqm's #1055 point; drop it if he prefers the body without it. (2) The "130 AOs" in the third bullet is the (h) measurement at 0647712/871a54a7 (code path unchanged since); this job's Gamma check used 117 AOs (off by 13.0 through the nao*nao product). (3) The MI300X placeholder.

## MI300X run of `pr-1054-gfx12-complex-gemm-2`, 2026-11-24 (fleet job, linux-gfx942 MI300X, upstream master c9eea22a vs branch a94d9e0f; not a pipeline round)

Requested by jeff to fill the MI300X placeholder in the draft above. Evidence only: no stage, platform record or lock changed; nothing pushed to the fork; nothing posted on GitHub.

### Environment
AMD Instinct MI300X (`gcnArchName` gfx942:sramecc+:xnack-), `HIP_VISIBLE_DEVICES=7` from the dispatcher, every GPU command under `ulimit -c 0`. TheRock ROCm SDK 10.1.0 pip, `LD_LIBRARY_PATH=$(rocm-sdk path --root)/lib`. Job venv: numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, MCFun 0.2.6, h5py 3.16.0, pytest 9.2.0, pytest-timeout 2.4.0, cmake 3.31.6 (the same versions as the R9700 job). Fresh clone of AMD-Ecosystem/gpu4pyscf, branch `pr-1054-gfx12-complex-gemm-2` checked out at **a94d9e0f** (parent c9eea22a; `git ls-remote` upstream master still c9eea22a), master in a worktree at **c9eea22a**. Scratch scripts in `agent_space/h2/` (`runfile.sh`, `runall.sh`, `count.py`, `scanrb.py`), not durable.

### Build, both trees
`GPU4PYSCF_BACKEND=hip HIP_ARCHITECTURES=gfx942 CMAKE_CONFIGURE_ARGS='-DCMAKE_HIP_FLAGS=-mllvm=-disable-machine-licm' CMAKE_BUILD_ARGS='--parallel 18 --verbose' python setup.py build_py`, the two trees at once, in `utils/timeit.sh gpu4pyscf compile`: exit 0 in 84 s (master) and 87 s (branch), 11 libraries each, `--offload-arch=gfx942` only, `-mllvm=-disable-machine-licm` on 96/96 HIP compile lines and 11/11 `--hip-link` lines in each verbose log. (`utils/timeit.sh` runs from the MOAT root, so the command is `bash -c "cd <tree> && python setup.py build_py"`.)

### The change is inert here
- `gpu4pyscf.BACKEND` is `hip` and `gpu4pyscf.pbc.df.ft_ao.COMPLEX_GEMM_MAX_N` is **None** on this GPU (branch tree).
- The defect is absent: CuPy complex128 `(6, 6)^T @ (6, n)` with n = 2**21 + 4096 against NumPy, 0 wrong columns, max error 1.8e-15 past column 2**21.
- `ROCBLAS_LAYER=2` (bench log, `scanrb.py`) over the six targets in test_pbc_aft.py, test_pbc_df_derivatives.py, test_pbc_scf_jk.py and test_pbc_grad_krhf.py (the `-k` also picks up the two `_long_range` siblings, 8 tests): **34 complex GEMM calls with n > 2**21 on master and the same 34 on the branch** (all `gemm_strided_batched_ex` f64_c: 4 x (6, 3515625, 6) + 1 x (6, 5334336, 6) in test_pbc_aft, 16 x (6, 3272481, 6) in test_pbc_df_derivatives, 6 x (3, 4194304, 3) in test_pbc_scf_jk, 7 x (2, 6892100, 2) in test_pbc_grad_krhf), 8531 rocBLAS calls in total on each; 8 passed on each tree. So with #1056 merged the tests do reach the changed products on this GPU, and the branch runs them unsplit through the `else:` lines. The R9700 job counted 79 on master, 52 of them in test_pbc_grad_krhf against 7 here; the other three files match call for call. Not investigated (the R9700 `sixlog.sh` selection is not recorded; the SCF iteration count may differ between GPUs); it does not bear on this result, because both trees here make the same calls.

### Tests
All 62 pbc test files, one pytest process per file, `-p no:xdist -m 'not slow and not benchmark and not special' -k 'not _high_cost'`, `OMP_NUM_THREADS=2`, `timeout -k 30 1800` per file, four files at a time per tree, both trees at once (8 processes on the 192 GB GPU), `utils/timeit.sh gpu4pyscf test`, wall 615 s. No timeout, no out-of-memory, no hang, nothing rerun. Exit codes per tree: 47 x 0, 14 x 1, 1 x 5 (test_multigrid_v2.py, its test skipped, as on the R9700). Counts from junit (passed/failed/skipped/errors):

| directory | master c9eea22a | branch a94d9e0f |
|---|---|---|
| pbc/df (7 files) | 141/1/6/0 | 141/1/6/0 |
| pbc/grad (18 files) | 186/7/3/0 | 186/7/3/0 |
| pbc/scf (11 files) | 155/15/2/0 | 155/15/2/0 |
| the other 26 pbc files (dft, gto, gw, hessian, lib, properties, tools, x2c) | 243/7/48/0 | 243/7/48/0 |
| **total (814 tests)** | **725/30/59/0** | **725/30/59/0** |

**Per test: 0 differences** between master and the branch (814 test cases keyed by file, class and name; `count.py`). The six gfx12 targets pass on both trees. These counts equal, directory by directory, the R9700 branch column; the per-test lists were not compared across GPUs.

Against the old MI300X run (402/315/59/38 at 871a54a7): the `ft_ao_scheme` assert failures and setup errors are gone (#1056 and upstream's other commits since), 0 errors now.

The 30 failures, the same on both trees (none in a file the change touches except test_pbc_ft_ao.py's test_ft_ao_strain_deriv, the 3e-8 bound miss recorded since 2026-11-19, which does not use the changed products): pbc/df test_pbc_ft_ao `test_ft_ao_strain_deriv`; pbc/dft test_multigrid_v3 `test_scf_2d_against_fft`, test_pbc_gks `test_KGKS`, `test_collinear_gks_gga`, `test_collinear_kgks_gga`, `test_collinear_kgks_lda`, `test_veff_vs_cpu`; pbc/grad test_pbc_grad_krks `test_df_rsh_grad`, `test_sr_rsh_grad`, test_pbc_grad_kuks `test_df_rsh_grad`, test_pbc_grad_rks `test_df_sr_rsh_grad`, test_pbc_grad_slabdipole `test_automatic_cut_and_scanner`, `test_scf_finite_difference`, test_pbc_grad_slabgate `test_fractional_scf_finite_difference`; pbc/scf test_pbc_gdm `test_pbc_gdm_krks_uniform_grid`, `test_pbc_gdm_kuhf`, test_pbc_scf_ghf `test_gamma_hf_conversion`, `test_gamma_scf_properties[gdf]`, `test_kpoint_hf_conversion`, `test_kpoint_scf_properties[gdf]`, test_pbc_scf_hf `test_get_rho_krhf_built`, `test_get_rho_rhf_built`, test_pbc_scf_uhf `test_get_rho_kuhf_built`, `test_get_rho_uhf_built`, test_pbc_soscf `test_nr_krhf`, `test_nr_krks_lda`, `test_nr_krks_rsh`, `test_nr_kuhf`, `test_nr_kuks_lda`; pbc/x2c test_pbc_x2c `test_to_cpu`. Not classified in this job (not needed for an identical-results comparison).

### Replacement for the MI300X placeholder in the draft body
`prose.py` and `jargon.py` on the paragraph: clean; ASCII only.

```
Also run on an AMD Instinct MI300X (gfx942) with the same ROCm, packages, build (`HIP_ARCHITECTURES=gfx942`) and selection. That GPU does not have the defect (a complex GEMM with n just past 2**21 matches NumPy in every column), COMPLEX_GEMM_MAX_N is None there, and nothing changes: the 62 pbc test files give 725 passed, 30 failed, 59 skipped on master and on this branch, with the same result for every test. The six tests named above pass on both trees, through the existing lines; rocBLAS logs the same 34 complex GEMM calls with n > 2**21 from them on both.
```

**For jeff:** the paragraph replaces the `[PLACEHOLDER, MI300X, ...]` block; the V100 placeholder is untouched. Nothing else in the draft changes.
## ROCm 10.2 check of the README known issue, 2026-11-24 (fleet job, linux-gfx942 MI300X, upstream master c9eea22a; not a pipeline round) -- STOPPED before the README rewrite: ROCm 10.2 still miscompiles gpu4pyscf

Requested by jeff: confirm by running that ROCm 10.2 fixes the 10.1 miscompile, instead of the README saying "not yet confirmed by a run on these GPUs". No stage, platform record, lock, `moat-port` or `pr-1054-readme-rocm-10-1` touched. **Result: ROCm 10.2.0 fixes the 10.1 d-shell fault, but it has a second miscompile: without `-disable-machine-licm`, nuclear-gradient J/K comes out silently wrong (NaN, 1e102). The 10.3 nightly compiler fixes that. Per the request ("if the 10.2 build still faults, stop and record it: that changes the README"), no README branch was cut or pushed; a draft is below for jeff.**

### Environment
MI300X (`gfx942:sramecc+:xnack-`), `HIP_VISIBLE_DEVICES=6` from the dispatcher, every GPU run under `ulimit -c 0` and `timeout`. Job-private venvs created with `/usr/bin/python3.11 -m venv` under `$FLEET_VENV/v102` and `$FLEET_VENV/v103` (the job venv's own ROCm 10.1 packages are symlinks into the image's shared `/opt/python-3.11-venv`, so upgrading in place would have deleted shared files).
- **ROCm 10.2.0** from the stable index (`pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ 'rocm[libraries,devel,device-gfx942]==10.2.*'`, a release, not an RC): rocm, rocm-sdk-core, -devel, -libraries, -device-gfx942 all 10.2.0. HIP 7.17.26434. `clang --version`: `AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git bdc35841c97ff51400273b91d7bc05c96e19c2d9)`. **It contains LLVM 8c6e07731faf** ("[CodeGen][RegCoalescer] Preserve valid lanes when keeping IMPLICIT_DEF (#215272)"): `gh api repos/ROCm/llvm-project/compare/8c6e07731faf...bdc35841` gives status `ahead`, behind_by 0, merge base 8c6e0773. Same query for 10.1's d6f6cb69: `diverged` (lacks it).
- **ROCm 10.3.0a20261124** from the nightly index (`--pre 'rocm[libraries,devel,device-gfx942]==10.3.0a20261124'`): HIP 7.18.26470, AMD clang 24.0.0git 424729dba65359a5e521ab2e729af131c8a5b0d4.
- Python 3.11.17, numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, MCFun 0.2.6, pytest 9.2.0, pytest-timeout 2.4.0, cmake 3.31.6 (pinned to the earlier README job's versions). CuPy has no ROCm-10.2-specific build; the `cupy-rocm-7-0` wheel runs on whatever HIP runtime `LD_LIBRARY_PATH` names. **Full 10.2 stack**: with `LD_LIBRARY_PATH=<10.2 root>/lib`, `/proc/self/maps` during an RHF run lists libamdhip64.so.7, libhsa-runtime64, libamd_comgr, libhiprtc, librocblas, libhipblas, libhipblaslt, librocsolver, libhipsolver all from the 10.2 SDK.
- As in the earlier job, pip's build of setup.py cannot run the cmake Python shim, so `agent_space/bin/cmake` (symlink to the wheel's real 3.31.6 binary) was first on PATH. `ROCM_PATH=<SDK root>` and `<SDK root>/bin` on PATH; no other ROCm on PATH.

### Build with the 10.2 compiler (README command, no LICM flag)
`GPU4PYSCF_BACKEND=hip CMAKE_BUILD_ARGS=--verbose pip install -v --no-deps <clone>` (the README command plus logging only), exit 0 in 124 s, 11 libraries. Configure line `-DCMAKE_HIP_COMPILER=<10.2 SDK>/llvm/bin/clang++`; `The HIP compiler identification is Clang 24.0.0`; **96/96 HIP compile lines and 11/11 `--hip-link` lines use the 10.2 clang++**, `--offload-arch=gfx942` only, 0 occurrences of `licm`. Producer strings: the gfx942 code object unbundled from `.hip_fatbin` of **all 11 installed libraries** has `.comment` `AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git bdc35841...)`, and libgvhf_rys also `Linker: AMD LLD 24.0.0 (... bdc35841...)`.
- Side observation, not a README matter: the package is named `gpu4pyscf-rocm3x` here (10.1 gave `rocm7x`). With pip-installed ROCm, `hipconfig` on PATH is a Python entry point that fails inside pip's build environment (`from rocm_sdk_core._cli import hipconfig` ImportError, in the build log), so `get_rocm_version()` falls back to a regex over the ROCm path and matches the `3` of `python3.11`.

### Static check (the 10.1 defect)
A scratch script (agent_space, not kept): parse `llvm-objdump -d` of one kernel, build the CFG from branch targets, and from the work-queue `global_atomic_add` (returning form, `atomicAdd(head, 1)`) walk back to every write that can reach its offset VGPR, following copies and scratch spill/reload slots. Validated on the bug: a standalone device compile (`-fno-gpu-rdc --cuda-device-only -c -save-temps`, the build's own -D/-I/-include/-O3 flags) with the **10.1** compiler reports for `rys_jk_kernel` the offset v20 reached by `v_mov 0` **and six in-loop `global_load_dwordx2 v[20:21]`**, and for `rys_k_kernel` (rys_contract_k.cu) v20 reached by four such loads: the recorded defect. **10.2**, same compile: only the zero reaches (`rys_jk_kernel` v51, `rys_k_kernel` v1). **10.2 installed build** (gfx942 object of libgvhf_rys.so): `rys_jk_kernel` offset v51 is set by `v_mov_b32 v51, 0` and reloaded from scratch slot 0 in one place; tracing the slot, every origin is the zero. `rys_k_kernel` offset v1: only the zero. The same trace over all 151 functions of that object (every kernel with a work-queue atomic: rys_j/k/jk, the unrolled rys_k_*/rys_jk_*, vjk_ip1, ejk_ip1, ejk_ip2, int3c2e, int4c2e): origins `ZERO` in every one. So the 10.1 register clobber is gone in 10.2.

### Runs with the 10.2 build
- RHF water/def2-svp (#1055's one-liner), full 10.2 stack: **-75.96097516696523**, CPU PySCF -75.96097516698244 (1.7e-11), 46 s, rc 0. No fault.
- scf and dft, CI marker selection, exactly as the earlier job: one pytest process per file, `--import-mode=importlib` from an empty directory (checked `gpu4pyscf.__file__` is the installed copy), `-p no:xdist -m 'not slow and not benchmark and not special' -k 'not _high_cost'`, `OMP_NUM_THREADS=4`, four files at a time, `timeout -k 30 1800` per file, 4 min. **339 passed / 9 failed / 23 skipped / 0 errors over 32 files** (scf 203/9/14, dft 136/0/9; the counts here exclude pytest subtests, which the earlier job's 401 seems to include). No fault, no hang. Failures:
  - **Wrong gradient J/K** (compiler, see below): test_scf_jk.py::test_jk_energy_per_atom (`9.48e+102 < 5e-12`); test_fermi_smearing.py::test_gradient (GPU gradient x components NaN); test_diffuse_orbital.py test_rhf, test_rhf_lowmem, test_rhf_soscf, test_rks_lowmem, test_uhf_solvent (gradients off by 1e-2, one 6.6e+130).
  - Environment: test_diffuse_orbital.py::test_rhf_df_against_qchem (`BasisNotFoundError: d-aug-cc-pvdz`, not in pyscf 2.14; recorded in earlier rounds).
  - Varies run to run: test_stability.py::test_stability_rhf_unstable (2e-4 on one eigenvalue); rerun alone 3 times on this build, 1 more failure; 3/3 pass on the flagged build below. Not attributed.

### The 10.2 gradient miscompile: isolation
`test_jk_energy_per_atom` reproduces in 0.7 s, with different garbage every run (0.70, 0.82, 1.02, 9.5e102). Each variant built from the same master c9eea22a in its own worktree into its own prefix (`pip install --no-deps --no-build-isolation --prefix`), verbose logs checked for compiler path and flag on all 96 compile and 11 link lines:

| build compiler | `-mllvm=-disable-machine-licm` | runtime | test_jk_energy_per_atom |
|---|---|---|---|
| 10.2 (bdc35841) | no | 10.2 | fails 3/3 |
| 10.2 | no | 10.1 | fails 2/2 (so it follows the compiled code, not the runtime) |
| 10.2 | yes | 10.2 | passes 2/2 |
| 10.1 (d6f6cb69) | yes | 10.2 | passes 2/2 |
| 10.3.0a20261124 (424729db) | no | 10.2 | passes 2/2 |

Probe (`agent_space/ip1probe.py`): `_jk_energy_per_atom` on O2 against `int2e_ip1` contracted on the CPU, J and K separately, bases sto-3g, 6-31g, def2-svp, cc-pvtz. 10.2 without the flag: **K wrong in every basis including sto-3g** (atom-0 ratios like 0.897, 0.324, -0.882, 1.6e78), J likewise off its constant ratio. sto-3g only has s and p shells, which take the unrolled `rys_ejk_ip1_*` kernels, so this is not limited to the generic d-shell kernel. 10.2 with the flag and 10.3 without: K matches to 1e-12 (cc-pvtz 6e-11), and J sits at a constant -2.0 ratio in all four bases, which is my J reference's normalization, identical in both good builds. Energies are not affected (RHF energy correct, scf/dft energy tests pass); the gradient J/K (ip1) path is. The atomic-offset clobber is absent from these kernels in 10.2 (trace above), so this is a different defect that machine LICM also triggers. Not narrowed to an instruction. gfx90a and Radeon with 10.2: not checked (no such GPU on this host).

- 10.2 with the flag, full scf/dft run as above: **347 passed / 1 failed / 23 skipped / 0 errors** (scf 211/1/14, dft 136/0/9); the one failure is d-aug-cc-pvdz (environment).

### ROCm 10.3 nightly (10.3.0a20261124)
- Build without the flag: exit 0 in 133 s; 96/96 compile and 11/11 link lines use the 10.3 clang; libgvhf_rys gfx942 `.comment` names 424729db.
- **Full 10.3 stack fails before any gpu4pyscf kernel**: CuPy 14.2.0's runtime kernel compilation through the 10.3 hiprtc fails (`HIPRTC_ERROR_COMPILATION`, `HIP_VERSION_MINOR` redefined 17 vs 18, then host libstdc++ `initializer_list` parse errors) on the first elementwise op of the SCF init guess. A CuPy x 10.3 nightly problem, not this compiler question.
- So per the request, the 10.3-compiled build ran on the **10.2 runtime**: RHF water/def2-svp **-75.96097516696527**, rc 0; ip1 probe correct as above; test_jk_energy_per_atom 2/2 pass; scf/dft full run **347 passed / 1 failed (d-aug) / 23 skipped**, identical to 10.2 with the flag.

### What this means for the README
"ROCm 10.2 fixes it" would be false: 10.2 fixes the fault but computes wrong gradients with no error, which is worse for users. The workaround (`-mllvm=-disable-machine-licm`) fixes both releases. The fix is not in a release yet (10.3 is a nightly), so the README can't name a fixed release. Draft for jeff, **not committed or pushed** (branch `pr-1054-readme-rocm-10-1-v2` not created):

```
> [!WARNING]
> Known issue with ROCm 10.1 and 10.2 on AMD Instinct GPUs: compiler bugs
> miscompile the Rys J/K kernels. With ROCm 10.1 on MI200 and MI300 series GPUs
> (gfx90a, gfx942), calculations with d shells (for example RHF/def2-svp) fail
> with a GPU memory access fault and then hang. With ROCm 10.2 on MI300 series
> GPUs (gfx942), energies are correct but nuclear gradients are wrong, with no
> error. Radeon GPUs did not show the ROCm 10.1 fault. With either release, build
> with machine LICM disabled (see [#1055](https://github.com/pyscf/gpu4pyscf/pull/1055)):
> ```sh
> GPU4PYSCF_BACKEND=hip CMAKE_CONFIGURE_ARGS="-DCMAKE_HIP_FLAGS=-mllvm=-disable-machine-licm" pip install .
> ```
```

Draft pull request title (69 characters): `Document the ROCm 10.1 and 10.2 miscompiles on Instinct in the README`. The body would replace the first paragraph of the earlier draft with the two defects and add the 10.2 evidence (the table above, condensed: plain 10.2 install gives 9 scf failures, all gradient; with the flag 347 passed / 1 failed for a missing basis). Not written out in full: whether the README names a nightly at all, and whether MI200 is claimed for 10.2 without a run there, are jeff's calls. The #1055 reply draft stays true as written.

### For jeff
1. ROCm 10.2.0 does not make the workaround unnecessary; it turns the 10.1 crash into silently wrong gradients on MI300X. Decide the README wording (draft above) and whether a gfx90a 10.2 run should come first (a wave64 MI200 host can repeat `test_scf_jk.py -k test_jk_energy_per_atom` with a plain 10.2 install in a few minutes).
2. The 10.2 defect is fixed in the 10.3 nightly compiler (424729db), so an upstream ROCm report may not be needed; registered as deferred `rocm-10-2-machinelicm-wrong-gradient-jk` for your ruling.
3. Separate from gpu4pyscf: CuPy 14.2.0 cannot JIT on the ROCm 10.3 nightly runtime (hiprtc errors above).

## Lesson for cuda-to-rocm: confirm a compiler fix with the full test run, not the original symptom

Promoted to cuda-to-rocm/references/diagnosis.md in ef228038.

Before dropping a compiler workaround (here `-mllvm -disable-machine-licm`) because a newer ROCm contains the upstream LLVM fix, build without it on the new release and run the whole GPU test selection, not just the reproducer. In gpu4pyscf, ROCm 10.2's compiler contained the fix for the 10.1 register clobber, the original crash was gone and a static check of the kernel was clean, yet the same flag was still needed: 10.2 had a different miscompile that produced wrong nuclear gradients with no error, visible only in the gradient tests. Isolate compiler from runtime by running the new-compiler build on the old runtime and vice versa, and by rebuilding with the workaround flag on the new compiler. (gpu4pyscf)

## ROCm 10.2 on the MI200 (gfx90a) (2026-11-24)

Fleet job requested by jeff, evidence only (not a pipeline round): which ROCm releases the README known issue must name for the MI200. No stage, platform record, lock, `moat-port` or README branch touched; nothing pushed to the fork. **Result: on gfx90a, ROCm 10.2.0 without `-mllvm=-disable-machine-licm` no longer faults on RHF water/def2-svp, but the nuclear-gradient J/K path with d shells (`test_jk_energy_per_atom`) hangs the GPU; the flag fixes it (scf/dft identical to the MI300X flagged run). ROCm 10.1 still faults on RHF/def2-svp here. So both 10.1 and 10.2 are affected on MI200, with different symptoms from the MI300X 10.2 one (a hang, not silently wrong numbers).**

### Environment
MI200 series (`gcnArchName` `gfx90a:sramecc+:xnack-`), `HIP_VISIBLE_DEVICES=1` from the dispatcher, every GPU run under `ulimit -c 0` and `timeout`. Upstream master c9eea22a, one fresh worktree and install prefix per build. Python 3.11.17 venvs under `$FLEET_VENV` with numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, MCFun 0.2.6, pytest 9.2.0, pytest-timeout 2.4.0, cmake 3.31.6 (the MI300X job's pins).
- **ROCm 10.2.0**: `$FLEET_VENV/v102/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ 'rocm[libraries,devel,device-gfx90a]==10.2.0'` (rocm, rocm-sdk-core, -devel, -libraries, -device-gfx90a all 10.2.0). HIP 7.17.26434; clang `AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git bdc35841c97ff51400273b91d7bc05c96e19c2d9)`, the same compiler as the MI300X 10.2 run.
- **ROCm 10.1.0**: the image's own TheRock SDK (`/opt/python-3.11-venv`, `rocm 10.1.0`, HIP 7.16.26385, clang d6f6cb691863e9258034ab48c1dfce21689d5606), used read-only as compiler and runtime; the Python packages above in a separate `$FLEET_VENV/v101`.
- Each build and run: `PATH=<venv>/bin:<SDK root>/bin:/usr/bin:/bin`, `ROCM_PATH=HIP_PATH=<SDK root>`, `LD_LIBRARY_PATH=<SDK root>/lib` (SDK root = `rocm-sdk path --root`), so the runtime matches the compiler. Here the venv's own `cmake` worked inside pip's build (no shim problem), and the package name came out `gpu4pyscf-rocm7x` for both.

### Builds (README command; `--prefix` and logging only added)
```
cd <worktree at c9eea22a>
GPU4PYSCF_BACKEND=hip CMAKE_BUILD_ARGS="--verbose -j 64" pip install -v --no-deps --prefix <prefix> .
GPU4PYSCF_BACKEND=hip CMAKE_CONFIGURE_ARGS="-DCMAKE_HIP_FLAGS=-mllvm=-disable-machine-licm" CMAKE_BUILD_ARGS="--verbose -j 64" pip install -v --no-deps --prefix <prefix> .
```
All three exit 0 (about 2.5 min each at `-j 64` = this job's `MAX_JOBS`), 11 libraries each. Verbose logs: `CMAKE_HIP_COMPILER` is the 10.2 SDK's `llvm/bin/clang++` for both 10.2 builds and the image SDK's for the 10.1 build; 96 HIP compile lines and 11 `--hip-link` lines each, `--offload-arch=gfx90a` only; `disable-machine-licm` on 96/96 and 11/11 in the flag build, 0 in the others. Producer string (`clang-offload-bundler --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx90a` of `.hip_fatbin` from libgvhf_rys.so, then `llvm-readelf -p .comment`): both 10.2 builds `AMD clang version 24.0.0git (... bdc35841...)` and `AMD LLD 24.0.0 (... bdc35841...)`; the 10.1 build `d6f6cb69...`.

### Runs
RHF one-liner from #1055's description under `timeout -k 30 300`; the seven tests one pytest process each (`pytest -p no:cacheprovider -p no:xdist --import-mode=importlib -q <src>/gpu4pyscf/scf/tests/<file>::<test>`, from an empty directory with `PYTHONPATH=<prefix>/lib/python3.11/site-packages`, `gpu4pyscf.__file__` checked to be the install), `timeout -k 30 180` (the first plain-10.2 attempt used 600); `OMP_NUM_THREADS=4`.

| build (compiler = runtime) | RHF water/def2-svp | test_jk_energy_per_atom | fermi_smearing::test_gradient + 5 diffuse_orbital tests | scf + dft, CI selection |
|---|---|---|---|---|
| 10.2.0 plain | -75.96097516696526, rc 0 | **GPU hang, killed by timeout, 3/3** (600 s, 180 s, 900 s in the file run) | 6/6 pass, 3/3 repetitions | 346 passed / 1 failed / 23 skipped / 0 errors + the hang (scf 210/1/14, dft 136/0/9) |
| 10.2.0 + `-mllvm=-disable-machine-licm` | -75.96097516696526, rc 0 | pass (1.0 s) | 6/6 pass | **347 passed / 1 failed / 23 skipped / 0 errors** (scf 211/1/14, dft 136/0/9) in 232 s |
| 10.1.0 plain (image SDK) | **`HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` in `rys_k_kernel`**, GPU hang analysis, then hung until `timeout` (rc 124) | pass (1.0 s) | 6/6 pass | not run (not requested) |

- The one scf failure in both 10.2 builds is test_diffuse_orbital.py::test_rhf_df_against_qchem (`BasisNotFoundError` d-aug-cc-pvdz, not in pyscf 2.14; environment, as in every earlier round). The flagged result is identical to the MI300X 10.2 flagged run (347/1/23).
- scf/dft command, one process per file, four files at a time (counts exclude pytest subtests):
```
ls <src>/gpu4pyscf/scf/tests/test_*.py <src>/gpu4pyscf/dft/tests/test_*.py | xargs -P 4 -I{} \
  timeout -k 30 900 pytest -p no:cacheprovider -p no:xdist --import-mode=importlib -q -rfE \
    -m "not slow and not benchmark and not special" -k "not _high_cost" {}
```
- Plain 10.2: test_scf_jk.py stopped after 11 passing tests (the 12th in file order is test_jk_energy_per_atom) and was killed at 900 s; rerun with `-k "not _high_cost and not test_jk_energy_per_atom"`: 28 passed / 3 skipped / 1 deselected. All other 31 files finished, no fault.
- Isolation probe (`_jk_energy_per_atom` on the test's O2 geometry and random antisymmetric density, one process per case, `timeout 90`), plain 10.2: K matches the CPU `int2e_ip1` contraction to all printed digits for sto-3g and 6-31g, and J equals the flag build's value exactly; **def2-svp hangs for both J-only and K-only** (GPU hang analysis, grid [6656,4,1], workgroup [64,4,1]). Flag build, def2-svp: K matches CPU, no hang. So on gfx90a the 10.2 defect shows only once d shells reach the ip1 kernels, and as a hang rather than the MI300X's wrong values (which hit sto-3g too). Not narrowed to a kernel or instruction.
- The diffuse_orbital and fermi_smearing gradient tests, which failed with wrong values on the MI300X 10.2 plain build, pass on gfx90a in 3/3 runs.

### What this means for the README
On MI200 (gfx90a): ROCm 10.1 faults on any d-shell energy; ROCm 10.2 fixes that but hangs in the d-shell nuclear-gradient J/K; `-mllvm=-disable-machine-licm` fixes both releases on both Instinct GPUs tested. A README line for 10.2 covering gfx90a and gfx942 would need to say "wrong nuclear gradients or a hang", or more simply that gradient calculations with d shells are broken. The 10.3 nightly was not tried here (not requested). README wording is jeff's call; nothing drafted beyond this.

## ROCm 10.2 on the Radeon R9700 (gfx1201) (2026-11-24)

Fleet job requested by jeff, evidence only (not a pipeline round): which ROCm releases the README known issue must name for the Radeon R9700. No stage, platform record, lock, `moat-port` or README branch touched; nothing pushed to the fork. **Result: on gfx1201, plain ROCm 10.2.0 passes RHF water/def2-svp and all seven gradient tests that failed on the MI300X, but it faults in J/K builds with bigger basis sets: `HSA_STATUS_ERROR_MEMORY_FAULT` in `rys_k_1111` (the unrolled all-p-shell exchange kernel) in test_rhf, test_uhf, test_scf_jk and test_scf_j_engine, and then the process aborts or hangs. `-mllvm=-disable-machine-licm` fixes it (scf + dft: 346 passed, no fault). Plain ROCm 10.1.0 does not fault on this GPU (same four files pass), so for Radeon the known issue is 10.2 only.** So RHF water/def2-svp, the README's example symptom, does not catch the gfx1201 10.2 defect: a 6-atom def2-tzvp `get_jk` (test_scf_jk::test_jk_hermi1) is enough to hit it.

### Environment
AMD Radeon AI PRO R9700 (`gcnArchName` gfx1201), `HIP_VISIBLE_DEVICES=1` from the dispatcher, every GPU run under `ulimit -c 0` and `timeout`. Upstream master c9eea22a, one worktree and install prefix per build. Python 3.11.17 venvs `$FLEET_VENV/v102` and `$FLEET_VENV/v101` (`/usr/bin/python3.11 -m venv`) with numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, MCFun 0.2.6, pytest 9.2.0, pytest-timeout 2.4.0, cmake 3.31.6.
- **ROCm 10.2.0**: `$FLEET_VENV/v102/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ 'rocm[libraries,devel,device-gfx1201]==10.2.0'`. The requested `device-gfx120X` extra does not exist in 10.2.0 (pip: `rocm 10.2.0 does not provide the extra 'device-gfx120x'`; the metadata has per-target `device-gfx1200` and `device-gfx1201`), so `device-gfx1201` was used. rocm, rocm-sdk-core, -devel, -libraries, -device-gfx1201 all 10.2.0; HIP 7.17.26434; `AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git bdc35841c97ff51400273b91d7bc05c96e19c2d9)`, the same compiler as the MI300X and MI200 10.2 runs.
- **ROCm 10.1.0**: the image's TheRock SDK (`/opt/python-3.11-venv/.../_rocm_sdk_devel`, HIP 7.16.26385, clang d6f6cb691863e9258034ab48c1dfce21689d5606), read-only, as compiler and runtime.
- Build and run: `PATH=<SDK root>/bin:<venv>/bin:/usr/bin:/bin`, `ROCM_PATH=<SDK root>`, `LD_LIBRARY_PATH=<SDK root>/lib`. `/proc/self/maps` of a CuPy + gpu4pyscf process: libamdhip64, libhsa-runtime64, librocblas, libhipblas, librocsolver all from the 10.2 SDK for the 10.2 builds and from the image SDK for the 10.1 build. As in the MI300X job, the venv's `cmake` entry point cannot import its module inside pip's isolated build, so `agent_space/bin/cmake` (symlink to the wheel's real 3.31.6 binary) was first on PATH for the builds.

### Builds (README command; `--prefix`, logging and a job cap added; HIP_ARCHITECTURES unset, native detection)
```
cd <worktree at c9eea22a>
GPU4PYSCF_BACKEND=hip CMAKE_BUILD_ARGS="--verbose -j 6" pip install -v --no-deps --prefix <prefix> .
GPU4PYSCF_BACKEND=hip CMAKE_CONFIGURE_ARGS="-DCMAKE_HIP_FLAGS=-mllvm=-disable-machine-licm" CMAKE_BUILD_ARGS="--verbose -j 6" pip install -v --no-deps --prefix <prefix> .
```
The two 10.2 builds ran side by side (`-j 6` each, `MAX_JOBS` 12), 149 s and 130 s; the 10.1 plain build 123 s. All exit 0, `gpu4pyscf-rocm7x 1.9.1`, 11 libraries. Verbose logs: `CMAKE_HIP_COMPILER` is the 10.2 SDK's `llvm/bin/clang++` in both 10.2 builds and the image SDK's in the 10.1 build; 96 HIP compile lines and 11 `--hip-link` lines each, `--offload-arch=gfx1201` only (107/107); `disable-machine-licm` on 96/96 and 11/11 in the flag build, 0 in the others. Producer: the gfx1201 code object unbundled from `.hip_fatbin` of libgvhf_rys.so (`llvm-objcopy --dump-section`, `clang-offload-bundler --unbundle --targets=hip-amdgcn-amd-amdhsa--gfx1201`) has `.comment` `AMD clang version 24.0.0git (... bdc35841...)` for both 10.2 builds and `(... d6f6cb69...)` for the 10.1 build.

### Runs
RHF one-liner from #1055's description under `timeout -k 10 300`. The seven tests as exact node ids (`test_scf_jk.py::test_jk_energy_per_atom`, `test_fermi_smearing.py::KnownValues::test_gradient`, `test_diffuse_orbital.py::KnownValues::{test_rhf,test_rhf_lowmem,test_rhf_soscf,test_rks_lowmem,test_uhf_solvent}`), three pytest processes per repetition, `pytest --import-mode=importlib -p no:xdist -p no:cacheprovider -v` from an empty directory with `PYTHONPATH=<prefix>/lib/python3.11/site-packages` (checked: `gpu4pyscf.__file__` is the install), sources from the c9eea22a clone. scf + dft: one process per file, four at a time, `OMP_NUM_THREADS=4`, `timeout -k 30 1800`:
```
ls <src>/gpu4pyscf/scf/tests/test_*.py <src>/gpu4pyscf/dft/tests/test_*.py | xargs -P 4 -I{} \
  timeout -k 30 1800 pytest --import-mode=importlib -p no:xdist -p no:cacheprovider -rfE \
    -m "not slow and not benchmark and not special" -k "not _high_cost" {}
```

| build (compiler = runtime) | RHF water/def2-svp | the seven tests | scf + dft, CI selection |
|---|---|---|---|
| 10.2.0 plain | -75.96097516696508, rc 0 (also -75.9609751669652 in a second run) | 7/7 pass, 4/4 repetitions | **memory fault in `rys_k_1111`** in 4 scf files: test_rhf 5 passed / 18 failed (abort, rc 134), test_uhf 3 passed / 8 failed (rc 134), test_scf_jk 0 passed / 29 failed and test_scf_j_engine 4 passed / 4 failed (both hung after the summary, killed). The other 28 files: dft 136 passed / 0 failed / 9 skipped, scf 152 / 1 (d-aug) / 14 |
| 10.2.0 + `-mllvm=-disable-machine-licm` | -75.96097516696517, rc 0 | 7/7 pass, 2/2 | **346 passed / 2 failed / 23 skipped / 0 errors** in 263 s (scf 210/2/14, dft 136/0/9), no fault |
| 10.1.0 plain (image SDK) | -75.96097516696508, rc 0 | 7/7 pass, 2/2 | the four faulting files only (not asked for the full run): test_scf_jk 29 passed / 3 skipped, test_scf_j_engine 8/0, test_uhf 11/0/3, test_rhf 23/0 in 2/2 reruns; no fault |

- The four 10.2 fault files were rerun one at a time (no other GPU process) with `timeout 600`: the same `HSA_STATUS_ERROR_MEMORY_FAULT`, faulting kernel `rys_k_1111(RysIntEnvVars, JKMatrix, BoundsInfo, ...) [clone .intern]` in each, same counts; test_scf_j_engine and test_scf_jk hung to the timeout (rc 124), test_rhf and test_uhf aborted (rc 134, `rocBLAS error during freeing of allocated memory in handle destructor`). The first faulting test per file: test_rhf/test_uhf `KnownValues::test_get_jk` (water/cc-pvtz), test_scf_jk `test_jk_hermi1` (6 atoms, def2-tzvp), test_scf_j_engine `test_j_engine_integral_screen` (its `jk.get_jk` reference, 17 atoms with s, p, f shells). Every later test in the process fails on the poisoned context, so the per-test counts above overstate the separate failures. test_jk_energy_per_atom passes alone (above) but is among the post-fault failures in its file.
- The first plain-10.1 test_rhf run aborted once with `hipErrorLaunchFailure` in `j_engine.get_j` (test_chkfile, then every later test, rc 134, no HSA fault line); two reruns of the file passed 23/23. Not attributed; recorded only.
- The two flag-build failures are environment and noise: test_diffuse_orbital.py::test_rhf_df_against_qchem (`BasisNotFoundError` d-aug-cc-pvdz, pyscf 2.14, as every earlier round) and test_gdm.py::test_gdm_rhf (gradient 6.08e-8 against 5e-8, 3/3 serial reruns). That test is the known gfx1201 noise-floor case (2026-11-20 and earlier sections): run alone once on each build it failed on 10.1 plain (5.89e-8) and 10.2 plain (6.08e-8) and passed on the flag build, so it does not follow the compiler.

### Static check of `rys_k_1111` (is it the 10.1 work-queue clobber?)
`agent_space/trace_atomic.py` (scratch, not kept): from the returning `global_atomic_add` of the work-queue loop, walk the CFG backwards and list every instruction whose value can reach the atomic's offset VGPR, following `v_mov` copies and scratch spill slots. Validated on the known bug: `rys_contract_k.cu` compiled device-only for gfx942 with the 10.1 compiler (the build's own compile line, `--offload-arch=gfx942 -fno-gpu-rdc --cuda-device-only -save-temps`) gives for `rys_k_kernel` offset v20 reached by `v_mov_b32 v20, 0` **and four in-loop `global_load_dwordx2 v[20:21]`**, the defect recorded on the MI300X; the 10.2 compile of the same file: only the zero. On the installed gfx1201 objects, `rys_k_1111` (the faulting clone, `.intern.eabeab02644f42e2`): 10.2 plain offset v22, 10.2 flag v1, 10.1 plain v42, **only the zero reaches it in all three**. So the gfx1201 10.2 fault is not the 10.1 atomic-offset clobber; it is another machine-LICM-sensitive miscompile in `rys_k_1111`, not narrowed to an instruction.

### What this means for the README
- Radeon R9700 (gfx1201): ROCm 10.1 is not affected (no fault in RHF def2-svp, the seven gradient tests, or the four J/K files that fault under 10.2); ROCm 10.2 is affected, with a GPU memory fault (then abort or hang) in J/K with larger basis sets (cc-pvtz, def2-tzvp) even though RHF water/def2-svp passes; `-mllvm=-disable-machine-licm` fixes it.
- Across the three GPUs now run with 10.2.0 plain: MI300X wrong nuclear gradients with no error, MI200 a hang in the d-shell gradient J/K, R9700 a memory fault in energy-level J/K. The workaround fixes all three. A README line naming 10.2 must therefore include Radeon gfx1201 and cannot limit 10.2 to gradients; "ROCm 10.2 on MI200 and MI300 series and Radeon AI PRO R9700 GPUs (gfx90a, gfx942, gfx1201): wrong results, a GPU memory fault or a hang in the J/K integrals" (only the GPUs actually run) would cover what was observed. The 10.1 sentence ("Radeon GPUs did not show it") stays true for gfx1201.
- Not run here: the ROCm 10.3 nightly on gfx1201 (it fixed the MI300X 10.2 defect; whether it fixes this one is unknown), and gfx1100 with 10.2.

### For jeff
1. The README wording (draft line above), now that 10.2 is broken on all three GPU families tested, each differently.
2. Whether to check the 10.3 nightly compiler on gfx1201 before saying 10.3 fixes it (the MI300X job ran the 10.3-compiled build on the 10.2 runtime because CuPy 14.2.0 cannot JIT on the 10.3 runtime; the same recipe would work here), and whether gfx1100 needs a 10.2 run.
3. The deferred `rocm-10-2-machinelicm-wrong-gradient-jk` describes the MI300X symptom only; the gfx1201 `rys_k_1111` fault (and the gfx90a hang) are further 10.2 machine-LICM symptoms, which may matter if an upstream ROCm report is filed.

## ROCm 10.2 on the Radeon W7800 (gfx1100) (2026-11-24)

Fleet job requested by jeff, evidence only (not a pipeline round): which ROCm releases the README known issue must name for the Radeon W7800. No stage, platform record, lock, `moat-port` or README branch touched; nothing pushed to the fork. **Result: on gfx1100 no build shows any defect. Plain ROCm 10.2.0, ROCm 10.2.0 with `-mllvm=-disable-machine-licm`, and plain ROCm 10.1.0 all give the correct RHF water/def2-svp energy, pass the seven tests that fail on the MI300X 10.2 plain build, and give the identical scf + dft result (347 passed / 1 failed for the missing d-aug-cc-pvdz basis / 23 skipped), with no fault or hang. The four files that fault on the R9700 (gfx1201) with plain 10.2 pass here. So the W7800 is affected by neither release, and the README should not list gfx1100 for 10.1 or 10.2.**

### Environment
AMD Radeon PRO W7800 (`gcnArchName` gfx1100), `HIP_VISIBLE_DEVICES=0` from the dispatcher (all four cards idle at start, `gpu_busy_percent` 0), every GPU run under `ulimit -c 0` and `timeout`. Upstream master c9eea22a, one worktree and install prefix per build. Python 3.11.17 venvs `$FLEET_VENV/v102` and `$FLEET_VENV/v101` (`/usr/bin/python3.11 -m venv`) with numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, MCFun 0.2.6, pytest 9.2.0, pytest-timeout 2.4.0, cmake 3.31.6.
- **ROCm 10.2.0**: `$FLEET_VENV/v102/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ 'rocm[libraries,devel,device-gfx1100]==10.2.0'`. The requested `device-gfx110X` extra does not exist in 10.2.0 (pip: `rocm 10.2.0 does not provide the extra 'device-gfx110x'`, as for gfx120X on the R9700), so the per-target `device-gfx1100` was used. rocm, rocm-sdk-core, -devel, -libraries, -device-gfx1100 all 10.2.0; HIP 7.17.26434 (`hipconfig --version`; CuPy `runtimeGetVersion()` 71726434); `AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git bdc35841c97ff51400273b91d7bc05c96e19c2d9)`, the same compiler as the MI300X, MI200 and R9700 10.2 runs.
- **ROCm 10.1.0**: the image's TheRock SDK (`/opt/python-3.11-venv/.../_rocm_sdk_devel`, HIP 7.16.26385, clang d6f6cb691863e9258034ab48c1dfce21689d5606), read-only, as compiler and runtime.
- Build and run: `PATH=<venv>/bin:<SDK root>/bin:/usr/bin:/bin` (for builds `<job dir>/work/bin/cmake`, a symlink to the cmake wheel's real 3.31.6 binary, first, because the venv's cmake entry point fails inside pip's build), `ROCM_PATH=HIP_PATH=<SDK root>`, `LD_LIBRARY_PATH=<SDK root>/lib`. `/proc/self/maps` of a CuPy + gpu4pyscf process on the 10.2 build: libamdhip64, libhsa-runtime64, libamd_comgr, librocblas, libhipblas, libhipblaslt, librocsolver all from the 10.2 SDK in `$FLEET_VENV/v102`; on the 10.1 build from `/opt/python-3.11-venv`.

### Builds (README command; `--prefix`, logging and a job cap added; HIP_ARCHITECTURES unset, native detection)
```
cd <worktree at c9eea22a>
GPU4PYSCF_BACKEND=hip CMAKE_BUILD_ARGS="--verbose -j 10" pip install -v --no-deps --prefix <prefix> .
GPU4PYSCF_BACKEND=hip CMAKE_CONFIGURE_ARGS="-DCMAKE_HIP_FLAGS=-mllvm=-disable-machine-licm" CMAKE_BUILD_ARGS="--verbose -j 10" pip install -v --no-deps --prefix <prefix> .
```
The three builds (10.2 plain, 10.2 flag, 10.1 plain) ran side by side at `-j 10` each (`MAX_JOBS` 32): 118 s, 107 s, 121 s, all exit 0, `gpu4pyscf-rocm7x 1.9.1`, 11 libraries. Verbose logs: `CMAKE_HIP_COMPILER` is `$FLEET_VENV/v102/.../_rocm_sdk_devel/llvm/bin/clang++` in both 10.2 builds and the image SDK's in the 10.1 build; 96 HIP compile lines and 11 `--hip-link` lines each, `--offload-arch=gfx1100` only (107/107); `disable-machine-licm` on 107/107 in the flag build, 0 in the others. Producer (`llvm-objcopy --dump-section=.hip_fatbin=...` of libgvhf_rys.so, `clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx1100`, `llvm-readelf -p .comment`): both 10.2 builds `AMD clang version 24.0.0git (... bdc35841...)` and `AMD LLD 24.0.0 (... bdc35841...)`; the 10.1 build `d6f6cb69...` for both.

### Runs
RHF one-liner from #1055's description, from an empty directory with `PYTHONPATH=<prefix>/lib/python3.11/site-packages` (checked: `gpu4pyscf.__file__` is the install), `OMP_NUM_THREADS=4`:
```
timeout -k 10 300 python -c "from pyscf import gto; from gpu4pyscf import scf; mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='def2-svp'); print(scf.RHF(mol).kernel())"
```
The seven tests as exact node ids (`test_scf_jk.py::test_jk_energy_per_atom`, `test_fermi_smearing.py::KnownValues::test_gradient`, `test_diffuse_orbital.py::KnownValues::{test_rhf,test_rhf_lowmem,test_rhf_soscf,test_rks_lowmem,test_uhf_solvent}`), three pytest processes per repetition, `timeout -k 10 300 pytest --import-mode=importlib -p no:xdist -p no:cacheprovider -q -rfE <ids>`, two repetitions per build. scf + dft: one process per file, four at a time:
```
ls <src>/gpu4pyscf/scf/tests/test_*.py <src>/gpu4pyscf/dft/tests/test_*.py | xargs -P 4 -I{} \
  timeout -k 30 1800 pytest --import-mode=importlib -p no:xdist -p no:cacheprovider -rfE \
    -m "not slow and not benchmark and not special" -k "not _high_cost" {}
```

| build (compiler = runtime) | RHF water/def2-svp | the seven tests | scf + dft, CI selection |
|---|---|---|---|
| 10.2.0 plain | -75.96097516696528, rc 0 | 7/7 pass, 2/2 repetitions | **347 passed / 1 failed / 23 skipped / 0 errors** in 161 s (scf 211/1/14, dft 136/0/9), no fault, every file rc 0 or 1 |
| 10.2.0 + `-mllvm=-disable-machine-licm` | -75.96097516696523, rc 0 | 7/7 pass, 2/2 | 347 / 1 / 23 / 0 in 141 s (scf 211/1/14, dft 136/0/9) |
| 10.1.0 plain (image SDK) | -75.96097516696523, rc 0 | 7/7 pass, 2/2 | 347 / 1 / 23 / 0 in 160 s (scf 211/1/14, dft 136/0/9); run beyond the request, it costs under 3 min |

- The one failure in all three is test_diffuse_orbital.py::test_rhf_df_against_qchem (`BasisNotFoundError` d-aug-cc-pvdz, pyscf 2.14; environment, as in every earlier round).
- The four files that fault in `rys_k_1111` with plain 10.2 on the R9700 (test_rhf, test_uhf, test_scf_jk, test_scf_j_engine) were rerun serially on the 10.2 plain build with nothing else on the GPU (`timeout -k 30 600`, CI selection): 23 passed; 11 passed / 3 skipped; 29 passed / 3 skipped; 8 passed. No fault.
- Not checked: whether the 10.2 plain gfx1100 code differs from the flag build in the kernels that miscompile elsewhere (no static diff was made; the request was the run result). Correct results here do not prove the gfx1100 code is free of the LICM defect, only that it does not show in the scf/dft CI selection, the seven gradient tests or the README example.

### What this means for the README
- Radeon PRO W7800 (gfx1100): neither ROCm 10.1 nor 10.2 shows the problem; the workaround changes nothing observable. The 10.1 sentence "Radeon GPUs did not show it" stays true for gfx1100.
- Across the four GPUs run with 10.2.0 plain: MI300X (gfx942) wrong nuclear gradients with no error, MI200 (gfx90a) a hang in the d-shell gradient J/K, R9700 (gfx1201) a memory fault in J/K with larger basis sets, W7800 (gfx1100) correct. A 10.2 README line should list gfx90a, gfx942 and gfx1201 and not gfx1100; any wording such as "all Radeon GPUs" for 10.2 would be false for the W7800, and "Radeon GPUs are not affected" would be false for the R9700.

### For jeff
1. README wording for 10.2: name MI200, MI300 series and the Radeon AI PRO R9700 (gfx90a, gfx942, gfx1201); gfx1100 was run and is not affected.

## ROCm 10.3 nightly compiler on the MI200 (gfx90a) (2026-11-24)

Fleet job requested by jeff, evidence only (not a pipeline round): does the 10.3 nightly compiler, which built correct code on the MI300X, also fix the 10.2 machine-LICM miscompile on gfx90a? No stage, platform record, lock, `moat-port` or README branch touched; nothing pushed to the fork. **Result: no. Built by the 10.3.0a20261124 clang (424729db) without `-mllvm=-disable-machine-licm` and run on the 10.2.0 runtime, gpu4pyscf c9eea22a no longer hangs on gfx90a, but the nuclear-gradient J/K (ip1) path returns garbage (1e94 to 1e282) in `test_jk_energy_per_atom` (3/3) and in four diffuse_orbital gradient tests. The same compiler with the flag is correct (scf + dft identical to flagged 10.2). Here the defect hits 6-31g too (s and p shells only), not just d shells.**

### Environment
MI200 series (gfx90a), `HIP_VISIBLE_DEVICES=1` from the dispatcher, every GPU run under `ulimit -c 0` and `timeout`. Upstream master c9eea22a (fresh clone, one worktree and install prefix per build). Two job-private venvs (`/usr/bin/python3.11 -m venv $FLEET_VENV/v102`, `$FLEET_VENV/v103`), each with numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, MCFun 0.2.6, pytest 9.2.0, pytest-timeout 2.4.0, cmake 3.31.6.
- **ROCm 10.3.0a20261124** (the exact build is still on the index): `$FLEET_VENV/v103/bin/pip install --pre --index-url https://nightly.repo.amd.com/rocm/whl-next/ 'rocm[libraries,devel,device-gfx90a]==10.3.0a20261124'`; rocm, rocm-sdk-core, -devel, -libraries, -device-gfx90a all 10.3.0a20261124; HIP 7.18.26470; `AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git 424729dba65359a5e521ab2e729af131c8a5b0d4)`, the compiler that was correct on the MI300X. (The MI300X section does not spell out the nightly index URL; this is the one the cuda-to-rocm references name.)
- **ROCm 10.2.0** (runtime for every run, and compiler of the 10.2 control): `$FLEET_VENV/v102/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ 'rocm[libraries,devel,device-gfx90a]==10.2.0'`; HIP 7.17.26434, clang bdc35841.
- Builds: `PATH=<venv>/bin:<SDK root>/bin:/usr/bin:/bin`, `ROCM_PATH=HIP_PATH=<SDK root>`, `LD_LIBRARY_PATH=<SDK root>/lib` with the compiler's own SDK (SDK root = `rocm-sdk path --root`). The venv's own cmake worked inside pip's build. Runs: the same with the **10.2** SDK and venv, `PYTHONPATH=<prefix>/lib/python3.11/site-packages`, `OMP_NUM_THREADS=4`, from an empty directory; `gpu4pyscf.__file__` is the install, CuPy `runtimeGetVersion()` 71726434, and `/proc/self/maps` lists libamdhip64, libhsa-runtime64, libamd_comgr, librocblas, libhipblaslt and librocsolver all from the 10.2 SDK in `$FLEET_VENV/v102`. (Per the MI300X section, CuPy 14.2.0 cannot JIT on the 10.3 runtime, so the 10.3 runtime was not tried.)

### Builds (README command; `--prefix` and logging added)
```
cd <worktree at c9eea22a>
GPU4PYSCF_BACKEND=hip CMAKE_BUILD_ARGS="--verbose -j 64" pip install -v --no-deps --prefix <prefix> .
GPU4PYSCF_BACKEND=hip CMAKE_CONFIGURE_ARGS="-DCMAKE_HIP_FLAGS=-mllvm=-disable-machine-licm" CMAKE_BUILD_ARGS="--verbose -j 64" pip install -v --no-deps --prefix <prefix> .
```
- 10.3 plain (the build asked for): exit 0 in 144 s, `gpu4pyscf-rocm7x 1.9.1`, 11 libraries. Configure `-DCMAKE_HIP_COMPILER=$FLEET_VENV/v103/lib/python3.11/site-packages/_rocm_sdk_devel/llvm/bin/clang++`, `The HIP compiler identification is Clang 24.0.0`; **96/96 HIP compile lines and 11/11 `--hip-link` lines run that 10.3 clang++**, `--offload-arch=gfx90a` on 107/107, `licm` 0 times. Producer: `llvm-objcopy --dump-section=.hip_fatbin=fb.bin libgvhf_rys.so`, `clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx90a`, `llvm-readelf -p .comment`: `AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git 424729dba65359a5e521ab2e729af131c8a5b0d4)` and `Linker: AMD LLD 24.0.0 (... 424729dba65359a5e521ab2e729af131c8a5b0d4)`.
- Controls, built side by side at `-j 64` each (`MAX_JOBS` 128): 10.3 + flag and 10.2 + flag, both exit 0; each log has 96/96 compile and 11/11 link lines with its own SDK's clang++ and `disable-machine-licm` on all 107.

### Runs (all on the 10.2.0 runtime)
```
timeout -k 10 300 python -c "from pyscf import gto; from gpu4pyscf import scf; mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='def2-svp'); print(scf.RHF(mol).kernel())"
timeout -k 30 180 pytest -p no:cacheprovider -p no:xdist --import-mode=importlib -q <src>/gpu4pyscf/scf/tests/test_scf_jk.py::test_jk_energy_per_atom
timeout -k 30 600 pytest -p no:cacheprovider -p no:xdist --import-mode=importlib -q -rfE <src>/gpu4pyscf/scf/tests/test_fermi_smearing.py::KnownValues::test_gradient <src>/gpu4pyscf/scf/tests/test_diffuse_orbital.py::KnownValues::{test_rhf,test_rhf_lowmem,test_rhf_soscf,test_rks_lowmem,test_uhf_solvent}
ls <src>/gpu4pyscf/scf/tests/test_*.py <src>/gpu4pyscf/dft/tests/test_*.py | xargs -P 4 -I{} \
  timeout -k 30 900 pytest -p no:cacheprovider -p no:xdist --import-mode=importlib -q -rfE \
    -m "not slow and not benchmark and not special" -k "not _high_cost" {}
```

| build compiler (runtime 10.2.0) | flag | RHF water/def2-svp | test_jk_energy_per_atom | fermi_smearing::test_gradient + 5 diffuse_orbital | scf + dft, CI selection |
|---|---|---|---|---|---|
| 10.3.0a20261124 (424729db) | no | -75.96097516696523, rc 0 | **fails 3/3**, wrong values (9.5e94), 0.9 s, no hang | 6/6 in 4 of 6 serial repetitions; the other 2: 2 failed, then test_rks_lowmem failed (gradient 1.45e238) | **342 passed / 6 failed / 23 skipped / 0 errors** in 249 s (scf 206/6/14, dft 136/0/9), no fault, no hang |
| 10.3.0a20261124 | yes | not run | pass 3/3 (1.0 s) | 6/6, 3/3 | **347 passed / 1 failed / 23 skipped** in 218 s (scf 211/1/14, dft 136/0/9) |
| 10.2.0 (bdc35841) | yes | not run here | pass 3/3 | 6/6, 3/3 | (previous section: 347 / 1 / 23) |
| 10.2.0, previous section | no | -75.96097516696526 | **GPU hang**, 3/3 | 6/6, 3/3 | 346 / 1 / 23 + the hang |

- The plain-10.3 scf failures: test_scf_jk.py::test_jk_energy_per_atom, and test_diffuse_orbital.py test_rhf_lowmem, test_rhf_soscf, test_rks_lowmem, test_uhf_solvent (gradients 6.1e192, 1.9e279, 3.8e280, 3.3e277 against 1e-5), plus test_rhf_df_against_qchem (`BasisNotFoundError` d-aug-cc-pvdz; environment, failed in every build and round). The four diffuse_orbital gradient failures are intermittent: they fail in the four-files-at-a-time full run and in some serial reruns, and never with the flag. These are the MI300X 10.2 symptoms (silently wrong gradients), now on gfx90a with the 10.3 compiler.
- Probe (`ip1probe.py`, in the job's scratch area, not kept): `_jk_energy_per_atom` on the test's O2 geometry, J-only (`dm.dot(dm.T)`) and K-only (antisymmetric dm, against the CPU `int2e_ip1` contraction the test uses), one process per case, `timeout -k 10 90`:

| basis | 10.3 plain J | 10.3 plain K max error | 10.3 + flag J | 10.3 + flag K max error |
|---|---|---|---|---|
| sto-3g | [0.0388, -2.9617, -1.0481] | 3.1e-13 | identical | 3.1e-13 |
| 6-31g | ~1e252 | 1.6e251 | [-0.442, -26.47, -6.952] | 6.0e-13 |
| def2-svp | ~1e251 | 7.0e248 | [-7.894, -66.57, -11.23] | 1.6e-12 |
| cc-pvtz | ~1e282 | 9.2e278 | [233.2, -2624.1, -253.8] | 9.6e-12 |

  No case hung. So on gfx90a the 10.3 compiler changes the 10.2 symptom (a hang once d shells reach the ip1 kernels, with 6-31g still correct) into wrong values that start at 6-31g, which has only s and p shells but more than one shell per angular momentum. sto-3g is correct in every build. Not narrowed to a kernel or instruction.

### What this means
- The 10.3 nightly compiler (424729db) fixes the machine-LICM gradient miscompile on the MI300X (gfx942, previous section) but not on the MI200 (gfx90a): same compiler, same source, same 10.2 runtime, and the flag alone turns the result correct. So a ROCm report is still needed, and this GPU has a short reproducer: `test_scf_jk.py::test_jk_energy_per_atom` (0.9 s, wrong in 3/3), or the probe with 6-31g K-only against `int2e_ip1`.
- The deferred `rocm-10-2-machinelicm-wrong-gradient-jk` says the defect is fixed in the 10.3 nightly; that holds for gfx942 only. Not amended here (evidence-only job); the correction is jeff's to make with `deferred.py amend`.

Fixed in the 10.3 nightly on this GPU: no.

## ROCm 10.3 nightly compiler on the R9700 (gfx1201) (2026-11-24)

Fleet job requested by jeff, evidence only (not a pipeline round): does the 10.3 nightly compiler fix the 10.2 `rys_k_1111` memory fault on the Radeon R9700? No stage, platform record, lock, `moat-port` or README branch touched; nothing pushed to the fork. **Result: yes on this GPU. Built by the 10.3.0a20261124 clang (424729db) without `-mllvm=-disable-machine-licm` and run on the 10.2.0 runtime, gpu4pyscf c9eea22a gives no fault: the first faulting tests of the four files that fault with plain 10.2 pass 2/2, and scf + dft give 346 passed / 2 failed / 23 skipped, identical to the flagged-10.2 row of the R9700 10.2 section, both failures the recorded environment and noise-floor cases. A plain-10.2 control built and run the same way on the same card still faults in `rys_k_1111`.** (Contrast: the same 10.3 compiler does not fix the gfx90a symptom, previous section.)

### Environment
AMD Radeon AI PRO R9700 (gfx1201), `HIP_VISIBLE_DEVICES=3` from the dispatcher, every GPU run under `ulimit -c 0` and `timeout`. Upstream master c9eea22a (fresh clone of pyscf/gpu4pyscf, one worktree and install prefix per build). Two job-private venvs (`/usr/bin/python3.11 -m venv $FLEET_VENV/v103`, `$FLEET_VENV/v102`).
- **ROCm 10.3.0a20261124** (the exact build is still on the index): `$FLEET_VENV/v103/bin/pip install --pre --index-url https://nightly.repo.amd.com/rocm/whl-next/ 'rocm[libraries,devel,device-gfx1201]==10.3.0a20261124'`; rocm, rocm-sdk-core, -devel, -libraries, -device-gfx1201 all 10.3.0a20261124; `AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git 424729dba65359a5e521ab2e729af131c8a5b0d4)`, the MI300X and MI200 10.3 compiler. Used only as the compiler.
- **ROCm 10.2.0** (runtime of every run, and compiler of the control): `$FLEET_VENV/v102/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ 'rocm[libraries,devel,device-gfx1201]==10.2.0'`; clang bdc35841. Same venv: numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, MCFun 0.2.6, pytest 9.2.0, pytest-timeout 2.4.0, cmake 3.31.6.
- Builds: `PATH=<job>/work/bin:<compiler SDK root>/bin:$FLEET_VENV/v102/bin:/usr/bin:/bin` (`work/bin/cmake` a symlink to the cmake wheel's real 3.31.6 binary, because the venv's cmake entry point fails inside pip's isolated build, as in the earlier R9700 job), `ROCM_PATH=HIP_PATH=<compiler SDK root>`, `LD_LIBRARY_PATH=<compiler SDK root>/lib` (SDK root = `rocm-sdk path --root`). Runs: `PATH=$FLEET_VENV/v102/bin:<10.2 root>/bin:/usr/bin:/bin`, `ROCM_PATH=HIP_PATH=<10.2 root>`, `LD_LIBRARY_PATH=<10.2 root>/lib`, `PYTHONPATH=<prefix>/lib/python3.11/site-packages`, `OMP_NUM_THREADS=4`, from an empty directory. Checked: `gpu4pyscf.__file__` is the install, CuPy `runtimeGetVersion()` 71726434 (10.2), `gcnArchName` gfx1201, and `/proc/self/maps` lists libamdhip64, libhsa-runtime64, libamd_comgr, librocblas, libhipblas, libhipblaslt, librocsolver all from `$FLEET_VENV/v102`.

### Builds (README command; `--prefix`, logging and the job cap added; HIP_ARCHITECTURES unset, native detection)
```
cd <worktree at c9eea22a>
GPU4PYSCF_BACKEND=hip CMAKE_BUILD_ARGS="--verbose -j 6" pip install -v --no-deps --prefix <prefix> .
```
- 10.3 plain (the build asked for): exit 0, `gpu4pyscf-rocm7x 1.9.1`, 11 libraries. Configure `-DCMAKE_HIP_COMPILER=$FLEET_VENV/v103/lib/python3.11/site-packages/_rocm_sdk_devel/llvm/bin/clang++`, `The HIP compiler identification is Clang 24.0.0`; **96/96 HIP compile lines and 11/11 `--hip-link` lines run that 10.3 clang++**, 0 mentions of the 10.2 SDK's llvm, `--offload-arch=gfx1201` on 107/107, `licm` 0 times. Producer: `llvm-objcopy --dump-section=.hip_fatbin=rys.fatbin libgvhf_rys.so /dev/null`, `clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx1201`, `llvm-readelf -p .comment`: `AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git 424729dba65359a5e521ab2e729af131c8a5b0d4)` and `Linker: AMD LLD 24.0.0 (https://github.com/ROCm/llvm-project.git 424729dba65359a5e521ab2e729af131c8a5b0d4)`.
- 10.2 plain control, same command with the 10.2 SDK: exit 0; 96/96 compile and 11/11 link lines with the 10.2 clang++, `licm` 0; libgvhf_rys gfx1201 `.comment` names bdc35841.

### Runs (all on the 10.2.0 runtime)
```
timeout -k 10 300 python -c "from pyscf import gto; from gpu4pyscf import scf; mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='def2-svp'); print(scf.RHF(mol).kernel())"
timeout -k 10 300 pytest --import-mode=importlib -p no:xdist -p no:cacheprovider -q -rfE <src>/gpu4pyscf/scf/tests/<id>    # one process per id, 2 repetitions
ls <src>/gpu4pyscf/scf/tests/test_*.py <src>/gpu4pyscf/dft/tests/test_*.py | xargs -P 4 -I{} \
  timeout -k 30 1800 pytest --import-mode=importlib -p no:xdist -p no:cacheprovider -rfE \
    -m "not slow and not benchmark and not special" -k "not _high_cost" {}
```
The ids: `test_rhf.py::KnownValues::test_get_jk`, `test_uhf.py::KnownValues::test_get_jk`, `test_scf_jk.py::test_jk_hermi1`, `test_scf_j_engine.py::test_j_engine_integral_screen` (the first faulting test of each file with plain 10.2, per the R9700 10.2 section) and `test_scf_jk.py::test_jk_energy_per_atom`.

| build compiler (runtime 10.2.0) | flag | RHF water/def2-svp | the 5 tests | test_rhf / test_uhf / test_scf_jk / test_scf_j_engine files | scf + dft, CI selection |
|---|---|---|---|---|---|
| **10.3.0a20261124 (424729db)** | no | -75.96097516696513, rc 0 | **5/5 pass, 2/2 repetitions**, no fault | 23 passed; 11 passed / 3 skipped; 29 passed / 3 skipped; 8 passed | **346 passed / 2 failed / 23 skipped / 0 errors** in 290 s (scf 210/2/14, dft 136/0/9), every file rc 0 or 1, no fault, no hang |
| 10.2.0 plain, control in this job (same card, same env) | no | not run | test_jk_hermi1 and test_rhf test_get_jk: **`HSA_STATUS_ERROR_MEMORY_FAULT` in `_ZL10rys_k_1111...intern`**, then hung to `timeout` (rc 124); test_rhf rerun once alone: same fault, rc 124 | not run | not run |
| 10.2.0 plain, R9700 10.2 section | no | -75.96097516696508 | fault | fault (rc 134 or hung) | 288 passed in the other 28 files + fault in these 4 |
| 10.2.0 + flag, R9700 10.2 section | yes | -75.96097516696517 | pass | pass | 346 / 2 / 23 / 0 |

- The two failures with the 10.3 build are the same two the flagged-10.2 build had: test_diffuse_orbital.py::test_rhf_df_against_qchem (`BasisNotFoundError` d-aug-cc-pvdz, pyscf 2.14; environment) and test_gdm.py::test_gdm_rhf (gradient 6.078e-8 against 5e-8; 2/2 serial reruns 6.078e-8), the known gfx1201 noise-floor case that the 10.2 section saw on 10.1 plain and 10.2 plain too.
- Not checked: the 10.3 runtime (CuPy 14.2.0 cannot JIT on it, MI300X section), and a static diff of `rys_k_1111` between the 10.2 and 10.3 objects.

### What this means
- On gfx1201 the 10.2 machine-LICM fault in `rys_k_1111` is gone with the 10.3 nightly compiler (424729db), with no flag, and the scf/dft result matches the flagged 10.2 build exactly. With the MI300X (fixed) and the MI200 (not fixed, wrong gradients) results, 10.3 fixes two of the three GPUs that showed a 10.2 defect; the gfx90a section is the one that argues for a ROCm report, and its reproducer (`test_jk_energy_per_atom`, 6-31g K-only probe) is the one to file with, not this GPU's.

Fixed in the 10.3 nightly on this GPU: yes.

## Issue reproducer check, gfx90a (2026-11-24)

Fleet job requested by jeff, evidence only (not a pipeline round): run the shell block planned as the reproducer of the ROCm compiler issue for the gfx90a machine-LICM miscompile (previous MI200 10.3 section) verbatim, so a reader can paste it as is. No stage, platform record, lock, `moat-port` or README branch touched; nothing pushed to the fork; nothing posted. **Result: the block works as written, no correction needed. All 8 lines exit 0 except the last, whose test fails as expected (`1 failed`, error 1.28e200); the install line repeated with `CMAKE_CONFIGURE_ARGS="-DCMAKE_HIP_FLAGS=-mllvm=-disable-machine-licm"` into a separate prefix gives `1 passed`.**

### Environment
MI200 series (gfx90a), `HIP_VISIBLE_DEVICES=1` from the dispatcher, every GPU run under `ulimit -c 0` and `timeout 300`. Run from a new empty directory inside the job directory. `python3.11` on PATH is a Python 3.11 venv interpreter of the image (a venv created from it worked). Outside the block's text, only `CMAKE_BUILD_PARALLEL_LEVEL=$MAX_JOBS` (128) was exported. Lines 1 to 7 ran in one bash shell exactly as written (each followed by an exit-code echo); line 8 ran as `timeout 300 bash -c '<line 8>'` with `W`, `R102`, `R103` exported, so its text is unchanged.

### The block, as run (unchanged)
```
W=$PWD
python3.11 -m venv v103 && v103/bin/pip install --pre --index-url https://nightly.repo.amd.com/rocm/whl-next/ 'rocm[libraries,devel,device-gfx90a]==10.3.0a20261124'
python3.11 -m venv v102 && v102/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ 'rocm[libraries,devel,device-gfx90a]==10.2.0'
v102/bin/pip install cupy-rocm-7-0==14.2.0 pyscf==2.14.0 pytest
R103=$(v103/bin/rocm-sdk path --root); R102=$(v102/bin/rocm-sdk path --root)
git clone https://github.com/pyscf/gpu4pyscf src && git -C src checkout c9eea22a
cd $W/src && PATH=$W/v103/bin:$R103/bin:$PATH ROCM_PATH=$R103 HIP_PATH=$R103 LD_LIBRARY_PATH=$R103/lib GPU4PYSCF_BACKEND=hip pip install --no-deps --prefix $W/inst .
cd /tmp && PATH=$W/v102/bin:$R102/bin:$PATH ROCM_PATH=$R102 HIP_PATH=$R102 LD_LIBRARY_PATH=$R102/lib PYTHONPATH=$W/inst/lib/python3.11/site-packages pytest --import-mode=importlib -q $W/src/gpu4pyscf/scf/tests/test_scf_jk.py::test_jk_energy_per_atom
```

| line | result | time |
|---|---|---|
| 1 `W=$PWD` | rc 0 | 0 s |
| 2 v103 venv + ROCm 10.3.0a20261124 | rc 0; `Successfully installed rocm-10.3.0a20261124 rocm-sdk-core-10.3.0a20261124 rocm-sdk-devel-10.3.0a20261124 rocm-sdk-device-gfx90a-10.3.0a20261124 rocm-sdk-libraries-10.3.0a20261124` | 100 s |
| 3 v102 venv + ROCm 10.2.0 | rc 0; `Successfully installed rocm-10.2.0 rocm-sdk-core-10.2.0 rocm-sdk-devel-10.2.0 rocm-sdk-device-gfx90a-10.2.0 rocm-sdk-libraries-10.2.0` | 103 s |
| 4 cupy, pyscf, pytest | rc 0; `Successfully installed cupy-rocm-7-0-14.2.0 h5py-3.16.0 iniconfig-2.3.1 numpy-2.4.6 packaging-26.4 pluggy-1.7.0 pygments-2.21.0 pyscf-2.14.0 pytest-9.2.0 scipy-1.17.1` | 38 s |
| 5 SDK roots | rc 0 | 10 s |
| 6 clone + checkout c9eea22a | rc 0 | 2 s |
| 7 build with the 10.3 compiler | rc 0; `Successfully built gpu4pyscf-rocm3x` / `Successfully installed gpu4pyscf-rocm3x-1.9.1` | 183 s |
| 8 test on the 10.2 runtime | rc 1 (the expected failure) | 18 s |

Line 8 output:
```
>       assert abs(ejk[0] - ref).max() < 5e-12
E       assert np.float64(1.2776214127454851e+200) < 5e-12
E        +      where array([1.27762141e+200, 9.42347438e+198, 6.71708544e+199]) = abs((array([-1.27762141e+200,  9.42347438e+198, -6.71708544e+199]) - array([ 0.31798304, -1.30002441,  0.18646394])))
FAILED .../src/gpu4pyscf/scf/tests/test_scf_jk.py::test_jk_energy_per_atom
1 failed, 2 warnings in 16.20s
```
Two more runs of line 8 (with `-p no:cacheprovider` added, same install): `1 failed` each, errors 9.13e248 and 6.95e250 in 0.89 s. The wrong value changes from run to run; it is huge every time. The installed `libgvhf_rys.so` gfx90a code object's `.comment` names `AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git 424729dba65359a5e521ab2e729af131c8a5b0d4)` and the matching AMD LLD, the compiler of the previous section.

### Control: the install line with the flag
In the same directory after the block, `W`, `R103`, `R102` set as in lines 1 and 5:
```
cd $W/src && PATH=$W/v103/bin:$R103/bin:$PATH ROCM_PATH=$R103 HIP_PATH=$R103 LD_LIBRARY_PATH=$R103/lib GPU4PYSCF_BACKEND=hip CMAKE_CONFIGURE_ARGS="-DCMAKE_HIP_FLAGS=-mllvm=-disable-machine-licm" pip install --no-deps --prefix $W/inst-licm .
cd /tmp && PATH=$W/v102/bin:$R102/bin:$PATH ROCM_PATH=$R102 HIP_PATH=$R102 LD_LIBRARY_PATH=$R102/lib PYTHONPATH=$W/inst-licm/lib/python3.11/site-packages pytest --import-mode=importlib -q $W/src/gpu4pyscf/scf/tests/test_scf_jk.py::test_jk_energy_per_atom
```
Install rc 0 in 171 s (a full recompile; it reuses `src/build`, whose `CMakeCache.txt` then carries `disable-machine-licm`), `Successfully installed gpu4pyscf-rocm3x-1.9.1`; `libgvhf_rys.so` and `libgvhf.so` differ from the plain install. Test: `1 passed, 2 warnings in 0.97s`, rc 0; 2 more runs `1 passed` each.

### Notes for the issue text
- The block needs no correction on this host. A reader needs `python3.11`, `git` and network access to both AMD wheel indexes, GitHub and PyPI; pip's isolated build fetches cmake and the other build requirements itself.
- The package name comes out as `gpu4pyscf-rocm3x` here (the earlier MI200 job's verbose build said `gpu4pyscf-rocm7x`). `setup.py` `get_rocm_version()` falls back to the first `<digits>.` in the ROCm path when `hipconfig --version` gives nothing usable inside pip's build, and the pip SDK path contains `python3.11`. Cosmetic, not related to the miscompile; `hipconfig --version` outside pip prints `7.18.26470-0000000`.
- numpy resolved to 2.4.6 here (earlier jobs: 2.2.6); the result is the same.

Reproducer runs as written on gfx90a: yes.

## Porter 2026-12-09 (porter, linux-gfx1201 R9700, fork moat-port 7d87782 -> bbb0e63 -> ae9c410, pushed) -- sync with upstream master fd7d7331; nothing of ours is left

Requested by jeff: merge upstream master into `moat-port` and find out what, if anything, is still ours alone. Fleet job, `HIP_VISIBLE_DEVICES=1` (no pin from the dispatcher; both cards idle by `amd-smi process`, card 1 picked), every GPU run under `ulimit -c 0`, one GPU process at a time.

**State before.** `pr-state gpu4pyscf`: `none` (no upstream PR recorded, so `moat-port` is not frozen); `protect-fork gpu4pyscf` installed on the fresh clone. `set-state gpu4pyscf linux-gfx1201 porting` from review-passed. All ten pull requests of tracking issue pyscf/gpu4pyscf#1054 are merged (read-only `gh pr view`): #1009 93a6a434, #1055 6f021080, #1056 9381d76a, #1057 2fb89cf0, #1058 ce364268, #1059 6cf69ba3, #1060 c9eea22a, #1061 871a54a7, #1069 e921ea19, #1075 77b04df9; #1054 itself is still open. Upstream master fd7d7331 was 34 commits past the merge base 61c2a1e4. `git diff 61c2a1e4 7d877821` (what moat-port carried) touched 11 files.

**Environment.** Radeon AI PRO R9700 (`gcnArchName` b'gfx1201'; this card reports 16 GB, `memGetInfo` 17.1e9 total, unlike the 32 GB of earlier rounds' card). TheRock ROCm 10.1.0 SDK from the image (`/opt/python-3.11-venv/.../_rocm_sdk_devel`, read-only) as compiler and runtime (`ROCM_PATH`, `PATH`, `LD_LIBRARY_PATH=<sdk>/lib`). Job venv `$FLEET_VENV/g4p` (`/usr/bin/python3.11 -m venv`): numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, MCFun 0.2.6, pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0, cmake 3.31.6. Scratch under the fleet job directory (`work/`), not durable.

### The merge: bbb0e63b `Merge upstream master fd7d7331 into the ROCm branch` (parents 7d877821, fd7d7331)
`git merge --no-ff upstream/master` conflicted in the five files jeff named. Resolution:
- `__config__.py`, `lib/cusolver.py` (x2): `cupy.cuda.runtime.is_hip` vs master's `BACKEND == 'hip'` (#1063). Master's version.
- `lib/CMakeLists.txt`: our `hip_compat/` include paths and 10.1-only LICM comment vs master's `compat/hip/` paths (#1066) and 10.1+10.2 comment (#1055). Master's version.
- `lib/pbc/ft_ao.cu`: master's rewritten FT-AO kernels (#1062), which already carry #1056's Gv tile. Master's version.
- `pbc/df/aft_jk.py`: imports and the comment block above the ek transformation. Master's imports plus our `COMPLEX_GEMM_MAX_N, complex_gemm_blocks` import and master's comment text; our call-site split itself kept, so the merge commit drops nothing of the branch and the split removal is its own commit.
- Auto-merged to master's content: `mp/dfmp2_addons.py`, `pbc/df/grad/rhf.py`, `pbc/df/rsdf_builder.py` (upstream had merged our change there before 61c2a1e4's descendants touched them).
- **After the merge, `git diff fd7d7331 bbb0e63b` is exactly the four call-site-split files** (pbc/df/ft_ao.py, aft_jk.py, grad/krhf.py, grad/kuhf.py; 87+/13-). No upstream-missing hunk anywhere else, so no conflict needed our side kept for the HIP build.

**Build at bbb0e63b** (`utils/timeit.sh gpu4pyscf compile`): `GPU4PYSCF_BACKEND=hip HIP_ARCHITECTURES=gfx1201 CMAKE_BUILD_ARGS='--parallel 24 --verbose' python setup.py build_py`: exit 0, 11 libraries (multigrid-v2 off by default upstream), 114 lines with `--offload-arch=gfx1201` and the same 114 with `-mllvm -disable-machine-licm` (master's `HIP_DISABLE_MACHINE_LICM` option, ON by default since #1055, so no `CMAKE_CONFIGURE_ARGS` needed). Smoke test: `contract('ij,jk->ik')` with a (6, 2**21+64) complex operand exact; `cutensor.COMPLEX_GEMM_MAX_N` = 2097152, `contract_engine` 'cupy'.

### Are the call-site splits (e34356b2, 7d877821) still needed beside #1075's central split? No.
Three trees on the same 11 libraries (copied with `_build_config.py`): **master** (fd7d7331 = the merge minus the call-site splits), **nofix** (master with #1075's `lib/cutensor.py` block reverted by `git show 77b04df9 -- gpu4pyscf/lib/cutensor.py | git apply -R`), and **merge** (bbb0e63b, call-site and central splits).
1. **The four test files the splits were written for** (test_pbc_aft.py, test_pbc_df_derivatives.py, test_pbc_grad_krhf.py, test_pbc_scf_jk.py), one pytest process per file, `-p no:xdist -m 'not slow and not benchmark and not special' -k 'not _high_cost'`, `OMP_NUM_THREADS=2`:

| file | master (no call-site split) | nofix (no split at all) |
|---|---|---|
| test_pbc_aft.py | 33 passed | 29 / 4 failed: test_ej_ip1_kpts, test_vk_kpts_vs_fft, test_aft_get_nuc, test_aft_get_pp |
| test_pbc_df_derivatives.py | 26 passed | 24 / 2: test_ejk_derivatives_kpts_with_long_range, test_uhf_... |
| test_pbc_grad_krhf.py | 13 passed, 1 skipped | 12 / 1: test_krhf_grad_with_pseudo |
| test_pbc_scf_jk.py | 34 passed | 33 / 1: test_vk_hermi1_kpts_vs_aft |

So the tests still see the defect, and #1075's central split alone fixes all eight.
2. **rocBLAS call log on master** (`ROCBLAS_LAYER=2`, `ROCBLAS_LOG_BENCH_PATH` per file, the same four files, same counts as above): complex GEMM calls 930 / 18575 / 2969 / 944 = 23418, **none with n > 2**21** (largest n 2097152).
3. **The aft_jk sizes the tests do not reach.** Every pattern a call-site split covered, through `gpu4pyscf.lib.cupy_helper.contract` (it is `cutensor.contract`, checked), at rocBLAS n past 2**21, against a reference made of four real `cupy.einsum`s (real GEMM is unaffected), plain and with `alpha=.5, beta=2., out=`:

| pattern (site) | shapes | master | nofix |
|---|---|---|---|
| `Lk,pLqG->kpqG` (ft_ao FTOpt) | L=k=8, nao 12, G 16384 (n 2.36M) | 9.0e-16 / 5.6e-16 | 2.00 / 1.00 |
| `Lk,kpqG->LqpG` (grad krhf/kuhf) | same | 6.8e-16 / 5.6e-16 | 1.68 / 0.84 |
| `Lk,kpqG->LpqG` (grad krhf/kuhf) | same | 7.0e-16 / 5.6e-16 | 1.76 / 0.88 |
| `Lk,kjig->Ljig` (aft_jk ek) | same | 8.9e-16 / 5.6e-16 | 1.89 / 0.95 |
| `Lk,kjig->Lijg` (aft_jk ek) | same | 6.8e-16 / 5.2e-16 | 1.71 / 0.85 |
| `sjk,lkg->sjlg` (aft_jk ek, Gamma) | j 4, k 8, l 130, G 16384 (n 2.13M) | 7.1e-16 / 5.0e-16 | 1.62 / 0.81 |
| `snjk,nlkg->snjlg` (aft_jk ek, k-points) | n 2, j 4, k 8, l 130, G 16384 | 7.0e-16 / 5.6e-16 | 1.53 / 0.77 |

The merge tree gives master's numbers to the digit. The G-only patterns were shrunk in j and k (they only set rocBLAS m and k, not n) because the full 130-AO operands are 4.4 GB each and this card has 16 GB.
4. **get_ek_derivatives end to end**, 2 He, s s p p per atom (16 AOs), 2x1x1 k-points, mesh 25^3 (rocBLAS n = 4.0M): against a finer central split (`cutensor.COMPLEX_GEMM_MAX_N = 2**17`), master 1.4e-14, merge 3.6e-15, nofix **7.35** (|ek| max 9.5). The earlier Gamma 130-Cartesian-AO case (13 He, s p d, mesh 26^3) runs out of GPU memory on this 16 GB card in every tree, nofix included (inside CuPy's einsum transpose of the `'sjk,lkg->sjlg'` operands), so it was replaced by the pattern check in 3.

### Change: ae9c4105 `[ROCm] Drop the gfx12 complex GEMM splits at the k-point call sites`
`git checkout upstream/master -- gpu4pyscf/pbc/df/ft_ao.py gpu4pyscf/pbc/df/aft_jk.py gpu4pyscf/pbc/df/grad/krhf.py gpu4pyscf/pbc/df/grad/kuhf.py` (13+/87-). **`git diff fd7d7331 ae9c4105` prints nothing: moat-port's tree is identical to upstream master.** No other hunk existed to check.

**Gates.** `jargon.py --port gpu4pyscf`: clean (after `git branch -f master upstream/master` in the clone; the fork's own `master` mirror on GitHub is still at 61c2a1e4, so a fresh clone must fast-forward its local `master` first or jargon and `audit-commits` scan upstream's 34 commits as ours). `prose.py` and `jargon.py -` on both commit messages: clean; titles 52 and 68 characters; "Authored with Claude.", fenced Test Plan, no Co-Authored-By. `audit-commits gpu4pyscf`: our two commits pass; every flag it prints is an upstream commit (each checked an ancestor of upstream/master), for the stale-mirror reason above. Integrity: `git -C projects/gpu4pyscf/src status --porcelain` shows only untracked build output. Pushed plainly 7d877821..ae9c4105 (protect-fork hook passed); `advance-head gpu4pyscf ae9c4105`.

**What is left on moat-port, file by file: nothing.** Every change the port carried is in upstream master in its merged pull-request form, and the one piece that was not literally upstream (the per-call-site gfx12 splits) is superseded by #1075's central split, shown above to cover every site.

## Review 2026-12-09 (reviewer, linux-gfx1201, fork moat-port @ ae9c410: sync merge bbb0e63 + split removal, over 7d87782) -- REVIEW PASSED

Same fleet job as the porter round above; lock taken with `set-state gpu4pyscf linux-gfx1201 reviewing --agent reviewer`, fork read-only. pr-review skill, local-branch mode, fact-check inline. Scope: `git diff 7d877821 ae9c4105` (the merge of upstream master fd7d7331 and ae9c4105) and the branch against upstream master. No findings.

Checks that hold (each re-run by the reviewer, not taken from the porter record):
- **The CUDA path is upstream's, everywhere.** `git ls-remote https://github.com/pyscf/gpu4pyscf refs/heads/master` = fd7d7331 (upstream has not moved), `git diff upstream/master ae9c4105` is empty, `git rev-list --count ae9c4105..upstream/master` = 0. So no CUDA, CPU or SYCL line differs from master.
- **Ancestry.** `merge-base --is-ancestor upstream/master ae9c4105` and `merge-base --is-ancestor 7d877821 ae9c4105` both hold: a merge, no rewrite of the previously pushed tip; bbb0e63b's parents are 7d877821 and fd7d7331.
- **Nothing of the port was lost by resolving to master.** For the seven files outside the call-site split (`__config__.py`, `lib/CMakeLists.txt`, `lib/cusolver.py`, `lib/pbc/ft_ao.cu`, `mp/dfmp2_addons.py`, `pbc/df/grad/rhf.py`, `pbc/df/rsdf_builder.py`), every added line of `git diff 61c2a1e4 7d877821` was looked up in master's file: all present except `cupy.cuda.runtime.is_hip` (three sites, master's `BACKEND == 'hip'` from #1063, same meaning on HIP) and the LICM comment and option description in CMakeLists.txt (master's #1055 text, wider: 10.1 and 10.2; the option is still ON by default and still appends `-mllvm -disable-machine-licm` to CMAKE_HIP_FLAGS). ft_ao.cu's `nGv_per_block = THREADS / WARPS` (#1056) is in master's rewritten kernel.
- **The removed splits leave no dangling use.** No `complex_gemm_blocks` or `ft_ao.COMPLEX_GEMM_MAX_N` reference remains; every `contract` import resolves to `lib/cutensor.py`'s (directly or through cupy_helper), where #1075's wrapper is defined at module end, so callers get the wrapped function.
- **Central split covers the removed sites:** the porter's evidence (8 target tests pass on master and fail without #1075; 0 of 23418 logged complex GEMMs past 2**21; the seven patterns at n > 2**21 exact to 1e-15 with and without alpha/beta/out, 1.5-2.0 off with no split; the k-point ek case 1.4e-14 vs 7.35) is consistent with reading the wrapper: it slices b and out along the largest b-only output index, which for each of the seven patterns is G or the AO index that the call-site split sliced.
- **Commit hygiene.** bbb0e63b "Merge upstream master fd7d7331 into the ROCm branch" (52 chars, no prefix, correct for a merge) and ae9c4105 "[ROCm] Drop the gfx12 complex GEMM splits at the k-point call sites" (68 chars; ROCm-specific removal): "Authored with Claude.", fenced Test Plans with commands that were run, no Co-Authored-By, no AMD-internal references; the figures in ae9c4105's body match the porter record. `jargon.py --port gpu4pyscf` clean (local `master` fast-forwarded to upstream first).
- **Docs.** README's "Building for AMD GPUs (ROCm)" section is master's; nothing to add.

## Validation 2026-12-09 (validator, linux-gfx1201 Radeon AI PRO R9700, fork moat-port @ ae9c410 = upstream master fd7d7331's tree) -- COMPLETED

Same fleet job and environment as the porter round above (ROCm 10.1.0 TheRock SDK, CuPy 14.2.0, PySCF 2.14.0, `$FLEET_VENV/g4p`), `HIP_VISIBLE_DEVICES=1`, `ulimit -c 0`, one GPU process at a time throughout, no hang, no reset.

**Build.** projects/gpu4pyscf/src at ae9c4105 (== head_sha, == reviewed_sha), `build/` and every in-tree `.so` deleted first, master's README procedure in `setup.py` form: `GPU4PYSCF_BACKEND=hip HIP_ARCHITECTURES=gfx1201 CMAKE_BUILD_ARGS='--parallel 24 --verbose' python setup.py build_py` in `utils/timeit.sh gpu4pyscf compile`: exit 0, 11 libraries, 103 HIP compile lines and 11 `--hip-link` lines, `--offload-arch=gfx1201` only, `-mllvm -disable-machine-licm` on 103/103 and 11/11. **ROCm 10.2 machine-LICM deferral:** master now builds with that flag by default (#1055's `HIP_DISABLE_MACHINE_LICM` option, ON, with a comment naming 10.1 and 10.2), so this build carries the workaround the 2026-11-24 gfx1201 10.2 runs showed is needed (the `rys_k_1111` fault); this run used ROCm 10.1.0, where gfx1201 is not affected either way. `rocm-10-2-machinelicm-wrong-gradient-jk` stays open as a ROCm compiler report; nothing on the branch depends on it any more.

**Tests.** Whole upstream CI selection: every `gpu4pyscf/**/tests/test_*.py` (258 files), one pytest process per file, serially, `python -m pytest <file> -p no:xdist -p no:cacheprovider -q -rfE -m 'not slow and not benchmark and not special' -k 'not _high_cost'`, `OMP_NUM_THREADS=2`, `timeout -k 30 1800` per file, junit per file, under `utils/timeit.sh gpu4pyscf test` (one runner was stopped at its 2-hour limit after 218 files and a resuming runner finished the other 40; no file was cut short, none timed out). **2242 passed / 43 failed / 111 skipped / 0 errors** over 2396 tests. (7d877821, 2026-11-23, on the older upstream base: 2217/40/109/0 over 2366 tests in 254 files.) The eight gfx12 complex-GEMM targets all pass.

The 43 failures, by class:
- In the 7d877821 classification, same tests: XC CPU fallback for GKS 7 (pbc test_pbc_gks x5, test_pbc_scf_ghf hf_conversion x2); missing d-aug-cc-pvdz basis 3 (test_df_int3c2e general_contraction, test_diffuse_orbital rhf_df_against_qchem, test_diffuse_orbital_tdscf rtda_ris_diffuse); upstream HIP design choices 5 (test_get_rho_{rhf,krhf,uhf,kuhf}_built, pbc x2c test_to_cpu; the three dropped differences of the 2026-11-20 ruling); margins and unresolved PBC 11 (pbc ghf scf_properties[gdf] x2, test_ft_ao_strain_deriv, krks/kuks test_df_rsh_grad, rks test_df_sr_rsh_grad, krks test_sr_rsh_grad, slabdipole x2, slabgate fractional_scf_finite_difference, gdm krks_uniform_grid); newly reached at 7cbd3d2 8 (pbc soscf x5, gdm_kuhf, krylov_eigenvalue, and the sr_rsh above counted once); gfx1201 noise 3 (test_gdm_rhf 6.2e-8 vs 5e-8, test_rtddft_ris_diffuse, test_raman_hf_densityfitting).
- Not in that list, checked on this card against a fresh 7d877821 build (`USE_HIP=1 GPU_ARCHITECTURES=gfx1201 CMAKE_BUILD_ARGS='--parallel 24 --verbose' python setup.py build_py`, 12 libraries, flag on 112/112), the five files run once more on each tree:

| test | ae9c4105 full run | 7d877821 | ae9c4105 rerun | class |
|---|---|---|---|---|
| test_multigrid_v3 test_scf_2d_against_fft | 5.42e-7 vs 2e-8 | 5.42e-7 (fail) | fail | same value on both: gfx1201 margin, not the sync |
| test_x2c test_sfx2c1e_cart | 5.98e-11, 10 places | 5.98e-11 (fail) | fail | same value: margin |
| test_pbc_numint eval_ao_kpts, knumint_nr_rks, knumint_nr_uks | 3 x hipErrorOutOfMemory | 3 x OOM | 1 x OOM | this card has 16 GB; also on 7d877821, which has no central split |
| test_df_tdrhf_grad test_j_energy_per_atom | 1.20e-12 vs 1e-12 | 1.09e-12 (fail) | pass | margin, intermittent |
| test_range_separation_in_kernel mr_rks_numerical_gradient | not converged | pass | pass | intermittent convergence |

So no failure is attributable to the merge or to dropping the call-site splits.

**Gates.** CUDA compile: not run here. The tree is byte-identical to upstream master fd7d7331, so the CUDA path is upstream's own; an nvcc compile of ae9c4105 is still owed for the record (below). `python3 utils/jargon.py --port gpu4pyscf`: clean. Documentation: master's README "Building for AMD GPUs (ROCm)" section, the procedure used above. Integrity: `git -C projects/gpu4pyscf/src status --porcelain` shows only untracked build output.

**Verdict:** completed at ae9c4105.

**Owed at ae9c4105 (jeff dispatches separately):** linux-gfx90a (wave64, last validated 5a87452f), linux-gfx942 MI300X (wave64, last 7d877821), linux-gfx1100 W7800 (wave32, last 5a87452f), and the nvcc CUDA compile check (mi355 fleet host). windows stays waived (no CuPy-ROCm on Windows).

## Summary for jeff, 2026-12-09: gpu4pyscf after the upstream sync

**What upstream has.** Everything. All ten pull requests under pyscf/gpu4pyscf#1054 are merged (#1009, #1055, #1056, #1057, #1058, #1059, #1060, #1061, #1069, #1075), and upstream master fd7d7331 builds and runs the HIP backend on gfx1201 with its own README procedure. #1075's central split in `lib/cutensor.py` covers every complex product the two per-call-site gfx12 commits (e34356b2, 7d877821) split: the eight target tests pass on master and fail with #1075's block reverted, rocBLAS logs no complex GEMM past n = 2**21 in those tests, and all seven contraction patterns are exact at n > 2**21 through `contract`.

**What remains on moat-port.** Nothing. moat-port is now 7d877821, the merge bbb0e63b, and ae9c4105 (drops the call-site splits), and `git diff upstream/master moat-port` is empty, file by file.

**Follow-up pull request: not warranted.** There is no code left to send.

Two loose ends, both yours to decide: (1) pyscf/gpu4pyscf#1054, the tracking issue, is still open although every PR it lists is merged; closing it is an upstream-visible action. (2) The fork's `master` mirror on GitHub is still at 61c2a1e4, 34 commits behind upstream; a fresh clone must `git branch -f master upstream/master` before `jargon.py --port` or `audit-commits` read the range correctly (both otherwise scan upstream's own commits as the port's).

## Validation 2026-12-09 (linux-gfx942, validator): upstream-sync head ae9c4105

Fleet job dispatched by jeff to show that upstream's own code works on the MI300X. Head ae9c4105 is the merge bbb0e63b of upstream master fd7d7331 plus the split removal; `git diff fd7d7331 ae9c4105` is empty, so the tree built here is upstream master fd7d7331. (Upstream master has since moved to 24902ae6, adding ca323a73 #1099 and 24902ae6 #1098; neither is on the fork and neither was tested here.) Full run, no carry-forward: `classify gpu4pyscf 7d877821 ae9c4105` says `mixed` (the 34-commit upstream sync).

**Environment.** AMD Instinct MI300X in CPX mode (`gcnArchName` gfx942:sramecc+:xnack-; each partition reports 25.8 GB from `memGetInfo`, against the whole 192 GB card of the 2026-11-24 run). `HIP_VISIBLE_DEVICES=21` (the dispatcher set no pin; `amd-smi process` showed every partition idle; `fuser` is not installed in the image). `ulimit -c 0`, one GPU process at a time throughout. TheRock ROCm 10.1.0 SDK from the image (`/opt/python-3.11-venv/.../_rocm_sdk_devel`, clang d6f6cb69) as compiler and runtime: `ROCM_PATH=HIP_PATH=<sdk>`, `LD_LIBRARY_PATH=<sdk>/lib`, `PATH=<job>/work/bin:$FLEET_VENV/g4p/bin:<sdk>/bin:/usr/bin:/bin` (`work/bin/cmake` a symlink to the cmake wheel's binary). Job venv `$FLEET_VENV/g4p` (`/usr/bin/python3.11 -m venv`): numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, MCFun 0.2.6, h5py 3.16.0, pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0, cmake 3.31.6 (the versions of the gfx1201 entry).

**Clone.** `git clone -b moat-port https://github.com/AMD-Ecosystem/gpu4pyscf projects/gpu4pyscf/src`, `upstream` remote added and fetched, `git branch -f master upstream/master` (the fork's `master` mirror is stale, see the gfx1201 entry), `moatlib.py protect-fork gpu4pyscf` (hook installed). `git rev-parse HEAD` = ae9c41058aae (== head_sha == reviewed_sha); `git ls-remote origin refs/heads/moat-port` the same.

**Build** (master's README procedure in `setup.py` form, gfx942 only, `utils/timeit.sh gpu4pyscf compile`):
```
cd projects/gpu4pyscf/src
GPU4PYSCF_BACKEND=hip HIP_ARCHITECTURES=gfx942 CMAKE_BUILD_ARGS='--parallel 32 --verbose' python setup.py build_py
```
Exit 0 in 77 s, fresh clone so no stale `build/`. 11 libraries, 103 HIP compile lines and 11 `--hip-link` lines, `--offload-arch=gfx942` on 114/114 and nothing else, `-mllvm -disable-machine-licm` (master's `HIP_DISABLE_MACHINE_LICM`, ON by default) on 114/114.

**Tests.** Whole upstream CI selection: every `gpu4pyscf/**/tests/test_*.py` (258 files, found with `find gpu4pyscf -path '*/tests/test_*.py'`), one pytest process per file, serially, from the source tree, under `utils/timeit.sh gpu4pyscf test` (wall 4754 s):
```
OMP_NUM_THREADS=2 timeout -k 30 1800 python -m pytest <file> -p no:xdist -p no:cacheprovider -q -rfE -m 'not slow and not benchmark and not special' -k 'not _high_cost' --junitxml=<file>.xml
```
**2250 passed / 35 failed / 111 skipped / 0 errors** over 2396 tests (junit). Exit codes: 226 x 0, 18 x 1, 14 x 5 (everything deselected or skipped). No timeout, no out-of-memory on the 25.8 GB partition, no hang, no sticky HIP error. (7d877821 on this platform, 2026-11-24, whole card, four files at a time: 2217/40/109/0 over 2366 tests in 254 files.)

The 35, all in this platform's classification (2026-11-19 rescope table, plus the 3 RSH GDF misses of 0647712):
- XC CPU fallback for GKS 7: pbc test_pbc_gks x5 (test_KGKS, collinear_gks_gga, collinear_kgks_gga, collinear_kgks_lda, veff_vs_cpu), test_pbc_scf_ghf gamma/kpoint_hf_conversion.
- Upstream HIP design choices 5: test_get_rho_{rhf,krhf,uhf,kuhf}_built, pbc x2c test_to_cpu.
- Margins, noise floor, unresolved PBC 12: df test_j_energy_per_atom (3.38e-12 vs 1e-12) and test_jk_energy_per_atom (3.17e-10 vs 3e-10); dft test_mcol_gks_mgga (mo_energy fp 1.19e-5 at 5 places, the MI300X noise-floor case); test_ft_ao_strain_deriv; x2c test_sfx2c1e_cart; test_pbc_gdm_krks_uniform_grid; test_multigrid_v3 test_scf_2d_against_fft; slabdipole test_automatic_cut_and_scanner and test_scf_finite_difference; slabgate test_fractional_scf_finite_difference; pbc ghf test_gamma/kpoint_scf_properties[gdf].
- Newly reached at 7cbd3d2 8: pbc soscf test_nr_{krhf,kuhf,krks_lda,krks_rsh,kuks_lda}, test_pbc_gdm_kuhf, krks test_sr_rsh_grad, tdscf test_krylov_eigenvalue.
- RSH GDF gradient finite-difference misses 3: krks and kuks test_df_rsh_grad, rks test_df_sr_rsh_grad.

Against the 40 at 7d877821, five no longer fail, none for a code reason: the three d-aug-cc-pvdz tests (df test_general_contraction, scf test_rhf_df_against_qchem, tdscf test_rtda_ris_diffuse) pass because this venv's PySCF 2.14 resolves `d-aug-cc-pvdz` (`gto.basis.load('d-aug-cc-pvdz','O')` returns 9 shells), and they pass on the 7d877821 build in this venv too (3 passed); test_multigrid_image_boundary_strain_deriv no longer exists (removed from test_pbc_krks_stress.py by upstream #1039); test_rtddft_ris_diffuse, the fp32 noise-floor test that failed under concurrent load in the 2026-11-24 run, passed in this serial run.

**Per-file comparison with 7d877821 on this host.** The previous run's per-file junit is not durable, so every file with a failure here (18 files) was run on a fresh 7d877821 build in the same venv, the same command, serially (`utils/timeit.sh gpu4pyscf test`, 692 s). Build: `git clone <the clone above> agent_space/v/old`, `git checkout 7d877821`, `USE_HIP=1 GPU_ARCHITECTURES=gfx942 CMAKE_BUILD_ARGS='--parallel 32 --verbose' python setup.py build_py`: exit 0, 12 libraries, `--offload-arch=gfx942` and `-disable-machine-licm` on 112/112. Result: **the same 35 tests fail on both trees, none on one tree only** (237/35/10/0 on 7d877821 over these files' 282 tests). Per file (passed/failed/skipped/errors, ae9c4105 then 7d877821), identical failure counts in every file: test_df_tdrhf_grad 7/2/0/0, 7/2/0/0; test_gks 10/1/0/0, 10/1/0/0; test_pbc_ft_ao 15/1/1/0, 15/1/1/0; test_multigrid_v3 48/1/1/0, 49/1/0/0; test_pbc_gks 1/5/6/0, 1/5/6/0; test_pbc_grad_krks 20/2/0/0, 20/2/0/0; test_pbc_grad_kuks 19/1/0/0, 19/1/0/0; test_pbc_grad_rks 16/1/0/0, 16/1/0/0; slabdipole 4/2/0/0, 4/2/0/0; slabgate 6/1/0/0, 6/1/0/0; test_pbc_gdm 4/2/0/0, 4/2/0/0; test_pbc_scf_ghf 18/4/0/0, 18/4/0/0; test_pbc_scf_hf 19/2/1/0, 18/2/1/0; test_pbc_scf_uhf 10/2/1/0, 10/2/1/0; test_pbc_soscf 14/5/0/0, 14/5/0/0; test_pbc_x2c 6/1/0/0, 6/1/0/0; test_krylov 2/1/0/0, 2/1/0/0; test_x2c 18/1/1/0, 18/1/1/0. (The pass and skip differences in test_multigrid_v3 and test_pbc_scf_hf are upstream test edits between the two trees.) So no file newly fails: nothing here is a regression from the sync or from dropping the call-site splits.

**Gates.** CUDA compile: not run, no CUDA toolkit or conda on this host; the tree is upstream master fd7d7331, so the CUDA path is upstream's own, and the nvcc compile of ae9c4105 stays owed (mi355 host), as the gfx1201 entry records. `python3 utils/jargon.py --port gpu4pyscf`: clean. Documentation: master's README "Building for AMD GPUs (ROCm)" section, the procedure used above. Integrity: `git -C projects/gpu4pyscf/src status --porcelain` empty after removing the test-generated `from_h5.xyz`; build output is ignored.

**Verdict:** completed at ae9c4105 on linux-gfx942.

**Still owed at ae9c4105:** linux-gfx90a and linux-gfx1100 (last 5a87452f), and the nvcc CUDA compile check. wave64 and wave32 are now both satisfied at head (gfx942, gfx1201); windows stays waived.
## Validation 2026-12-09 (linux-gfx90a, validator): upstream-sync head ae9c4105 -- COMPLETED

Requested by jeff: evidence on gfx90a at the head whose tree is upstream master fd7d7331, so the record shows upstream's own code works here. Fleet job, AMD Instinct MI250X GCD (`gcnArchName` b'gfx90a:sramecc+:xnack-'), `HIP_VISIBLE_DEVICES=0` (none set by the dispatcher; `fuser` is not installed, so the card was picked as idle by `amd-smi process` and `amd-smi metric` showing 0 % and 10 MB; a concurrent job on this host holds card 2). Every GPU run under `ulimit -c 0`, one GPU process at a time, no hang, no reset. `classify gpu4pyscf 5a87452f ae9c4105` (this platform's validated_sha): mixed, so a full run; no carry-forward.

**Environment.** TheRock ROCm 10.1.0 SDK from the image (`/opt/python-3.11-venv/lib/python3.11/site-packages/_rocm_sdk_devel`, read-only; HIP 7.16.26385, AMD clang 24.0.0git d6f6cb69) as compiler and runtime: `ROCM_PATH=HIP_PATH=<sdk>`, `PATH=$FLEET_VENV/g4p/bin:<sdk>/bin:/usr/bin:/bin`, `LD_LIBRARY_PATH=<sdk>/lib`, `OMP_NUM_THREADS=2`. Job venv `$FLEET_VENV/g4p` (`/usr/bin/python3.11 -m venv`): numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, MCFun 0.2.6, pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0, cmake 3.31.6 (the gfx1201 entry's versions).

**Fork clone.** Fresh `git clone https://github.com/AMD-Ecosystem/gpu4pyscf projects/gpu4pyscf/src`, `moat-port` = origin/moat-port, `git rev-parse HEAD` = ae9c41058aae103eff71830f4801ded625d60c9c = head_sha = reviewed_sha; `protect-fork gpu4pyscf` installed; local `master` set to upstream/master. `git diff fd7d7331 HEAD` is empty. (Upstream master has since moved to 24902ae6, two commits past fd7d7331: #1099 and #1098; neither is in this head.)

**Build** (master's README procedure in `setup.py` form, `build/` absent, no in-tree `.so`), in `utils/timeit.sh gpu4pyscf compile`:
```
GPU4PYSCF_BACKEND=hip HIP_ARCHITECTURES=gfx90a CMAKE_BUILD_ARGS='--parallel 32 --verbose' python setup.py build_py
```
Exit 0 in 145 s. 11 libraries (cupy_helper gdft gecp gint gvhf gvhf_md gvhf_rys mgrid_v3 pbc sem solvent; multigrid-v2 off by default upstream). 103 HIP compile lines plus 11 `--hip-link` lines; `--offload-arch=gfx90a` on all 114 and no other arch; `-mllvm -disable-machine-licm` on 114/114 (master's `HIP_DISABLE_MACHINE_LICM`, ON by default). That flag is the workaround the 2026-11-24 MI200 runs showed both ROCm 10.1 and 10.2 need on gfx90a; with it in master's default build, the README procedure no longer faults here.

**Tests.** The whole upstream CI selection, as the gfx1201 entry ran it: every `gpu4pyscf/**/tests/test_*.py` (258 files), one pytest process per file, serially, from the fork root with `PYTHONPATH=<fork>`:
```
timeout -k 30 1800 python -m pytest <file> -p no:xdist -p no:cacheprovider -q -rfE -m 'not slow and not benchmark and not special' -k 'not _high_cost' --junitxml=<out>/<file>.xml
```
Run under `utils/timeit.sh gpu4pyscf test`. The first runner reached its 2-hour background limit after 218 files and was stopped between files (no orphan process, no xml missing, so its timeit record was not written); a resuming runner skipped files with a junit result and ran the other 40 (1230 s). Per-file wall times add up to 8321 s. No file timed out. Ten files collect nothing (pytest rc 5: all deselected by the marks or skipped at module level, e.g. test_cublas, test_lno, test_multigrid_v2).

**Result: 2249 passed / 36 failed / 111 skipped / 0 errors over 2396 tests** (counts from the junit files). At 5a87452 on this platform: 1840/18/68/0 by directory with `-n 4`, on the older upstream base; the gfx1201 run of this head: 2242/43/111/0 over the same 2396 tests.

Per directory (p/f/s/e): cc 3/0/0/0, df 228/2/2/0, df/hessian 24/0/0/0, dft 136/0/9/0, dispersion 17/0/0/0, fci 5/0/0/0, geomopt 0/0/5/0, grad 107/0/0/0, gto 75/0/6/0, gw 12/0/0/0, hessian 93/0/1/0, lib 71/0/5/0, lno 0/0/1/0, mcscf 8/0/0/0, md 50/0/0/0, mp 23/1/0/0, nac 41/0/1/0, pbc/df 146/1/6/0, pbc/dft 151/6/37/0, pbc/grad 186/7/3/0, pbc/gto 16/0/0/0, pbc/gto/pseudo 8/0/3/0, pbc/gw 21/0/0/0, pbc/hessian 0/0/6/0, pbc/lib 10/0/0/0, pbc/properties/berry 11/0/2/0, pbc/scf 167/15/2/0, pbc/tools 28/0/0/0, pbc/x2c 6/1/0/0, pop 2/0/0/0, properties 20/0/5/0, qmmm 25/0/0/0, qmmm/pbc 3/0/0/0, scf 232/1/14/0, sem/dmp 1/0/0/0, sem/grad 3/0/0/0, sem/gto 15/0/0/0, sem/integral 26/0/0/0, solvent 130/0/2/0, tdscf 130/2/0/0, x2c 19/0/1/0.

**The 18 failures of the 5a87452 entry, at this head:**
- Pass now (10): the seven RNG-fingerprint tests (df test_jk_energy_per_atom, df and nac test_get_nacv_ee, grad tdrhf/tduhf test_grad_elec, pbc soscf test_rks_gen_g_hop and test_uks_gen_g_hop), df test_grad_hybrid, dft test_sparse_index, x2c test_sfx2c1e_cart.
- Gone from upstream's tests (1): scf test_rks_df_against_qchem.
- Still fail, same class (7): d-aug-cc-pvdz missing from PySCF 2.14 (df test_int3c2e test_general_contraction, scf test_diffuse_orbital test_rhf_df_against_qchem, tdscf test_diffuse_orbital_tdscf test_rtda_ris_diffuse); DF-MP2 margin mp test_dfmp2_kernel_multi_gpu (1.053e-7 against 7 places; 1.07e-7 before); pbc/df test_ft_ao_strain_deriv (3.046e-8 against 3e-8, the same value as before); tdscf test_krylov_eigenvalue (1.3359e-5, the same value); df test_df_tdrhf_grad test_j_energy_per_atom (2.367e-12 against upstream's now 2e-12 tolerance; 1.12e-12 against 1e-12 before, so in the file comparison below).

**The other 29 failures are new to this platform** (5a87452 predates the 7cbd3d2 rescope onto upstream's AMD port and upstream's newer tests), in 13 files plus test_df_tdrhf_grad. These are the 14 files run on a fresh 7d877821 build on this host: a separate worktree at 7d8778219124daf2eebc7e3752f086983d168c0e, built `USE_HIP=1 GPU_ARCHITECTURES=gfx90a CMAKE_BUILD_ARGS='--parallel 32 --verbose' python setup.py build_py` (exit 0, 12 libraries with mgrid_v2, `--offload-arch=gfx90a` and `disable-machine-licm` on 112/112), same environment, same pytest command (1331 s):

| file | ae9c4105 p/f/s/e | 7d877821 p/f/s/e | failing tests (same set on both trees) |
|---|---|---|---|
| df test_df_tdrhf_grad | 8/1/0/0 | 8/1/0/0 | test_j_energy_per_atom 2.367e-12 / 2.342e-12 vs 2e-12 |
| pbc/dft test_multigrid_v3 | 48/1/1/0 | 49/1/0/0 | test_scf_2d_against_fft 5.419e-7 vs 2e-8 on both (the gfx1201 value) |
| pbc/dft test_pbc_gks | 1/5/6/0 | 1/5/6/0 | test_KGKS, collinear_gks_gga, collinear_kgks_gga, collinear_kgks_lda, veff_vs_cpu: `IndexError: index 3 is out of bounds` |
| pbc/grad test_pbc_grad_krks | 20/2/0/0 | 20/2/0/0 | test_df_rsh_grad 1.0768e-5 vs 1e-5, test_sr_rsh_grad 2.517e-6 vs 2e-6 |
| pbc/grad test_pbc_grad_kuks | 19/1/0/0 | 19/1/0/0 | test_df_rsh_grad 1.0768e-5 vs 4e-6 |
| pbc/grad test_pbc_grad_rks | 16/1/0/0 | 16/1/0/0 | test_df_sr_rsh_grad 3.464e-6 vs 2e-6 |
| pbc/grad test_pbc_grad_slabdipole | 4/2/0/0 | 4/2/0/0 | test_automatic_cut_and_scanner 1.362e-5 vs 1e-5, test_scf_finite_difference |
| pbc/grad test_pbc_grad_slabgate | 6/1/0/0 | 6/1/0/0 | test_fractional_scf_finite_difference |
| pbc/scf test_pbc_gdm | 4/2/0/0 | 4/2/0/0 | krks_uniform_grid 2.749e-9 vs 1e-9; kuhf 2.497e-8 (vs 5e-10 at head, 1e-10 in 7d877821's file) |
| pbc/scf test_pbc_scf_ghf | 18/4/0/0 | 18/4/0/0 | gamma/kpoint_scf_properties[gdf], gamma/kpoint_hf_conversion (IndexError) |
| pbc/scf test_pbc_scf_hf | 19/2/1/0 | 18/2/1/0 | test_get_rho_rhf_built, test_get_rho_krhf_built |
| pbc/scf test_pbc_scf_uhf | 10/2/1/0 | 10/2/1/0 | test_get_rho_uhf_built, test_get_rho_kuhf_built |
| pbc/scf test_pbc_soscf | 14/5/0/0 | 14/5/0/0 | test_nr_krhf, nr_krks_lda, nr_krks_rsh, nr_kuhf, nr_kuks_lda: about 1.0e-8 against 8 places, identical digits on both |
| pbc/x2c test_pbc_x2c | 6/1/0/0 | 6/1/0/0 | test_to_cpu (TypeError not raised) |

Every failing value matches between the trees to at least five significant digits, most to all printed digits. The two count differences come from upstream's test files, not the code under test: test_kpts_diis_damp is new in master and passes, and test_v2_singlet_triplet_response skips at head with "multigrid v2 kernels not compiled", because master builds without multigrid-v2 by default and the 7d877821 build included it. These failures fall in the classes the gfx1201 and gfx942 entries name for 7d877821: XC CPU fallback for GKS (pbc gks x5, ghf hf_conversion x2), upstream HIP design choices (get_rho_*_built x4, pbc x2c test_to_cpu: the three dropped differences of the 2026-11-20 ruling), margins and unresolved PBC (ghf scf_properties[gdf] x2, krks/kuks df_rsh_grad, rks df_sr_rsh_grad, krks sr_rsh_grad, slabdipole x2, slabgate, gdm krks_uniform_grid), and newly reached at 7cbd3d2 (pbc soscf nr_* x5, gdm_kuhf). The multigrid_v3 2D slab margin (5.42e-7) is the one gfx1201 found on both of its trees too. **So no failure is attributable to the merge or to dropping the call-site splits.**

The gfx1201-only items of that entry do not appear here: test_pbc_numint passes (the MI250X GCD has 64 GB, so no hipErrorOutOfMemory), x2c test_sfx2c1e_cart and test_range_separation_in_kernel pass, and the gfx1201 noise-floor tests (test_gdm_rhf, test_rtddft_ris_diffuse, test_raman_hf_densityfitting) pass.

**Gates.** CUDA compile: not run here; this host has no CUDA toolkit (no `/opt/conda/envs/cuda-12.8`, no `nvcc`). The tree is byte-identical to upstream master fd7d7331, so the CUDA path is upstream's own; the nvcc compile of ae9c4105 is still owed on the mi355 fleet host, as the gfx1201 entry says. `python3 utils/jargon.py --port gpu4pyscf`: clean. Documentation: master's README "Building for AMD GPUs (ROCm)" section, the procedure used above. Integrity: `git -C projects/gpu4pyscf/src status --porcelain` shows only untracked `from_h5.xyz` (a test output file).

**Verdict:** completed at ae9c4105 on linux-gfx90a.
## Validation 2026-12-09 (linux-gfx1100, validator): upstream-sync head ae9c4105 -- COMPLETED

Requested by jeff: evidence on this platform at the sync head, whose tree equals upstream master fd7d7331, so the record shows upstream's own code works on wave32 RDNA3. Fleet job; no pin from the dispatcher, HIP device 1 of amd-smi's order (BDF 26:00.0) busy with another job, so `HIP_VISIBLE_DEVICES=0` (BDF 43:00.0, idle by `amd-smi process`); AMD Radeon Pro W7800 48GB, `gcnArchName` b'gfx1100'. Every GPU run under `ulimit -c 0`, one GPU process at a time throughout. **No hang, no timeout, no wedge** in any run (the 2026-11-19 upstream evaluation on this card model wedged a W7800 in hessian/tests; this time hessian/tests and everything after it ran clean, with a CuPy liveness check before every file).

**Environment.** TheRock ROCm 10.1.0 SDK from the image (`/opt/python-3.11-venv/.../_rocm_sdk_devel`) as compiler and runtime (`ROCM_PATH`, `PATH`, `LD_LIBRARY_PATH=<sdk>/lib`). Job venv `$FLEET_VENV/g4p` (`/usr/bin/python3.11 -m venv`): numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0, cmake 3.31.6, and **MCFun 0.2.6** (see the mcfun item below: an unpinned install picks MCFun 0.3.0, which PySCF 2.14 cannot call). `OMP_NUM_THREADS=2`.

**Clone.** Fresh `git clone -b moat-port https://github.com/AMD-Ecosystem/gpu4pyscf projects/gpu4pyscf/src`, `protect-fork gpu4pyscf` installed, `git rev-parse HEAD` = ae9c41058aae103eff71830f4801ded625d60c9c = head_sha = reviewed_sha. `git diff fd7d7331 HEAD` is empty. (Upstream master has since moved to 24902ae6, two commits: #1099 UKS tagged-dm attributes and #1098 SYCL pbc build; not part of this head.) `classify gpu4pyscf 5a87452f ae9c4105` (this platform's validated_sha): mixed, so a full run.

**Build** (`utils/timeit.sh gpu4pyscf compile`, 94 s, exit 0), master's README procedure, no prior build dir:
```
GPU4PYSCF_BACKEND=hip HIP_ARCHITECTURES=gfx1100 CMAKE_BUILD_ARGS='--parallel 16 --verbose' python setup.py build_py
```
11 libraries; 114 lines with `--offload-arch=gfx1100` and no other arch; `-mllvm -disable-machine-licm` on the same 114 (master's `HIP_DISABLE_MACHINE_LICM`, ON by default). Smoke: water B3LYP/def2-svp RKS on the GPU vs CPU PySCF, 7.2e-12 Ha.

**Tests** (`utils/timeit.sh gpu4pyscf test`), the gfx1201 entry's selection: every `gpu4pyscf/**/tests/test_*.py` (258 files), one pytest process per file, serially:
```
timeout -k 30 1800 python -m pytest <file> -p no:xdist -p no:cacheprovider -q -rfE -m 'not slow and not benchmark and not special' -k 'not _high_cost' --junitxml=<per-file>
```
The first runner hit its 2-hour limit after 218 files during scf/test_smearing_soscf.py (as on gfx1201); a resuming runner re-ran that file from the start and finished the other 40. No file timed out; 224 files rc 0, 20 rc 1, 14 rc 5 (everything deselected). test_smearing_soscf.py took 1140 s (CPU contention from another job on the host), the longest file.

**Full run: 2239 passed / 46 failed / 111 skipped / 0 errors over 2396 tests** (gfx1201 at this head: 2242/43/111/0 over the same 2396).

**13 of the 46 are the environment: MCFun 0.3.0.** df test_df_gks test_to_cpu, dft test_gks (6: get_veff_complex, get_veff_real, mcol_x2c_gks_b3lyp, mcol_x2c_gks_pbe, to_cpu, to_gpu), dft test_numint2c (6: eval_xc_eff, mcol_{lda,gga,mgga}_vxc_mat, mcfun_spin_{lda,gga}) all fail with `TypeError: eval_xc_eff() got an unexpected keyword argument 'collinear_threshold'` raised at pyscf/dft/numint2c.py:312, before any GPU work. With `pip install mcfun==0.2.6` (the gfx1201 entry's version) the three files give df_gks 6/0/1, test_gks 11/0/0, test_numint2c 12/0/0 on ae9c4105, and the same on 7d877821. **With the corrected environment: 2252 passed / 33 failed / 111 skipped / 0 errors.**

**Comparison with this platform's previous entry (5a87452, 2026-11-03).** That run was per directory with `-n 4` and no `-k 'not _high_cost'`, on the 10dcea3-era upstream base, with GPU libxc built (master evaluates XC on the CPU on HIP), so the counts are not comparable file by file; failures are compared by name. Of its 17 failures, these pass now: the RNG fingerprints (df jk_energy_per_atom, df/nac get_nacv_ee, grad tdrhf/tduhf grad_elec, pbc soscf gen_g_hop x2), the d-aug-cc-pvdz basis tests, mp dfmp2, df grad_hybrid, dft test_sparse_index and x2c test_sfx2c1e_cart. Still failing: pbc/df test_ft_ao_strain_deriv (3.046e-8 vs 3e-8, the same value as 5a87452) and tdscf test_krylov_eigenvalue (1.336e-5, same value). Every file that fails now but did not fail at 5a87452 (18 files: the three mcfun files plus df test_df_tdrhf_grad, pbc test_pbc_gks, test_multigrid_v3, test_pbc_grad_{krks,kuks,rks,slabdipole,slabgate}, test_pbc_gdm, test_pbc_scf_{ghf,hf,uhf}, test_pbc_soscf, test_pbc_x2c, tdscf test_diffuse_orbital_tdscf) was rerun on ae9c4105 and on a fresh 7d877821 build on this card (`USE_HIP=1 GPU_ARCHITECTURES=gfx1100 CMAKE_BUILD_ARGS='--parallel 8 --verbose' python setup.py build_py` in a `git worktree` of the clone, 12 libraries, 112/112 lines with the LICM flag), same command per file, MCFun 0.2.6:

| file | ae9c4105 full run | ae9c4105 rerun | 7d877821 | failing tests (both trees unless noted) |
|---|---|---|---|---|
| df test_df_tdrhf_grad | 8/1/0 | 8/1/0 | 8/1/0 | test_j_energy_per_atom (2.41e-12 vs 2e-12) |
| pbc/dft test_pbc_gks | 1/5/6 | 1/5/6 | 1/5/6 | test_KGKS, collinear_gks_gga, collinear_kgks_{gga,lda}, veff_vs_cpu (`IndexError: index 3 is out of bounds for axis 0 with size 2`, the XC CPU fallback for GKS) |
| pbc/dft test_multigrid_v3 | 48/1/1 | 48/1/1 | 49/1/0 | test_scf_2d_against_fft (5.42e-7 vs 2e-8, same value as on gfx1201) |
| pbc/grad test_pbc_grad_krks | 20/2/0 | 20/2/0 | 20/2/0 | test_df_rsh_grad (1.08e-5 vs 1e-5), test_sr_rsh_grad (2.52e-6 vs 2e-6) |
| pbc/grad test_pbc_grad_kuks | 19/1/0 | 19/1/0 | 19/1/0 | test_df_rsh_grad |
| pbc/grad test_pbc_grad_rks | 16/1/0 | 16/1/0 | 16/1/0 | test_df_sr_rsh_grad |
| pbc/grad test_pbc_grad_slabdipole | 4/2/0 | 4/2/0 | 4/2/0 | automatic_cut_and_scanner (1.36e-5 vs 1e-5), scf_finite_difference |
| pbc/grad test_pbc_grad_slabgate | 6/1/0 | 6/1/0 | 6/1/0 | fractional_scf_finite_difference |
| pbc/scf test_pbc_gdm | 4/2/0 | 4/2/0 | 4/2/0 | krks_uniform_grid (1.29e-3 vs 1e-9), kuhf (2.50e-8 vs 5e-10) |
| pbc/scf test_pbc_scf_ghf | 18/4/0 | 18/4/0 | 18/4/0 | gamma/kpoint scf_properties[gdf], gamma/kpoint hf_conversion |
| pbc/scf test_pbc_scf_hf | 19/2/1 | 19/2/1 | 18/2/1 | get_rho_{rhf,krhf}_built (`None is not an instance of MultiGridNumInt`) |
| pbc/scf test_pbc_scf_uhf | 10/2/1 | 10/2/1 | 10/2/1 | get_rho_{uhf,kuhf}_built |
| pbc/scf test_pbc_soscf | 14/5/0 | 14/5/0 | 14/5/0 | nr_krhf, nr_krks_lda, nr_krks_rsh, nr_kuhf, nr_kuks_lda |
| pbc/x2c test_pbc_x2c | 6/1/0 | 6/1/0 | 6/1/0 | test_to_cpu (`TypeError not raised`) |
| tdscf test_diffuse_orbital_tdscf | 2/1/0 | 2/1/0 | **3/0/0** | test_rtddft_ris_diffuse, **ae9c4105 only** |

So 32 of the 33 fail identically on the previous head on this card; they are the gfx1201 entry's classes (XC CPU fallback for GKS, upstream HIP design choices, PBC margins, the tests newly reached at 7cbd3d2), arriving with upstream's code at the 7cbd3d2 rescope, not with this sync.

**The one difference: tdscf test_rtddft_ris_diffuse fails on ae9c4105 and passes on 7d877821, deterministically on this card** (single-test reruns: ae9c4105 failed 3/3, 7d877821 passed 3/3). It is a convergence-margin failure of the single-precision ris Krylov solver, not a wrong answer. Probe of the test's own steps on both trees (CH3F aug-cc-pvdz PBE0 DF, `overlap_zero_eigenvalue_threshold = 1e-3`, ris TDDFT nstates 3, conv_tol 1e-6, "Using single precision"): SCF energy -139.59047580019518 vs -139.59047580019524 (6e-14); the residuals are identical through iteration 8 (3.95e-6 vs 3.98e-6); then 7d877821 ends at iteration 9 or 10 with max|R| 7.8e-7 / 9.5e-7, while ae9c4105 stalls between 1.0e-6 and 6.6e-6 until max_iter (25), leaving states 2 and 3 marked unconverged; excitation energies 8.104543 / 8.386085 / 8.599413 eV vs 8.104545 / 8.385995 / 8.599417 eV (at most 9e-5 eV apart). ris.py, math_helper.py and the test file are unchanged between the trees; the one _krylov_tools.py change (#1039's eigenvector phase alignment) returns early unless the backend is SYCL. The residual floor of the fp32 solver sits at the 1e-6 tolerance, and something in upstream's 34 commits between 61c2a1e4 and fd7d7331 tips it to the wrong side on this card; the call-site splits ae9c4105 removed are not involved (complex products only, in the PBC AFT paths). gfx1201 recorded the same test failing at this head ("gfx1201 noise"); on this platform it was one of the noise-floor tests that passed at 5a87452. Not a GPU correctness finding; not traced further.

**Gates.** CUDA compile: not run here (no CUDA toolkit on this host; the tree is upstream master's, and the nvcc check of ae9c4105 stays owed to the mi355 host, as the gfx1201 entry says). `python3 utils/jargon.py --port gpu4pyscf`: clean (local `master` fast-forwarded to upstream/master first). Documentation: master's README "Building for AMD GPUs (ROCm)", the procedure used above. Integrity: `git -C projects/gpu4pyscf/src status --porcelain` shows only untracked `from_h5.xyz` (test output).

**Verdict:** completed at ae9c4105 on linux-gfx1100. Upstream master's own HIP code builds with its README procedure and passes upstream's CI selection on gfx1100 except for failures that reproduce on the previous head on this card, plus one fp32 Krylov convergence margin.

## Delivered as split PRs (2026-12-10, ruled by jeffdaily)

The port reached upstream as ten merged PRs tracked in pyscf/gpu4pyscf#1054: #1009, #1055, #1056, #1057, #1058, #1059, #1060, #1061, #1069, #1075. `moat-port` ae9c4105 has upstream master fd7d7331's tree (sync round 2026-12-09), validated on gfx90a, gfx942, gfx1100 and gfx1201. Recorded with `moatlib.py set-landed-split gpu4pyscf <10 URLs> --by jeffdaily` (new command, main 9a1d8e66): pr_url = #1075 (last merged, 2026-12-08T22:44:55Z), pr_state merged, published_sha = ae9c4105. Open items for jeff: a comment on #1054 (every listed PR merged; its #1069 box is unticked) and whether to report the gfx1100 `test_rtddft_ris_diffuse` margin.

## Porter 2026-12-10 (porter, linux-gfx90a MI250X GCD, new fork branch hip-ecp-gshell @ 17117e33 on upstream master d8f67019, pushed) -- g-shell ECP derivative kernels for the follow-up PR of #1054

Requested by jeff (ruling 2026-12-10): send the lower-memory g-shell ECP derivative kernels promised in pyscf/gpu4pyscf#1054 as one small follow-up PR against upstream master. Fleet job on the MI200 host, AMD Instinct MI250X GCD (`gcnArchName` b'gfx90a:sramecc+:xnack-'), `HIP_VISIBLE_DEVICES=1` (none set by the dispatcher; all four cards idle by `amd-smi process`, card 1 picked), every GPU run under `ulimit -c 0`, one GPU process at a time.

**Record.** The folder was on the trunk with no `port/gpu4pyscf`; re-homed with `moatlib.ensure_port_branch('gpu4pyscf')` from Python (the moat-porting trap for a follow-up round on a merged project), then `set-state gpu4pyscf linux-gfx90a porting` from review-passed. After the push: `advance-head gpu4pyscf 17117e33b7365f467d0d8f9bfd1666e7e1eccb45`, then `set-fork-branch gpu4pyscf hip-ecp-gshell --by jeffdaily --reason "follow-up PR for the g-shell ECP kernels promised in #1054; ruled 2026-12-10"`. That order is forced: `set-fork-branch` accepts a recorded head only when the new branch's tip on the fork already IS head_sha (it is a rename, so validations keep describing what ships), so it refused before the advance. `archive-pr` was not needed for either command; the split delivery (`pr_split`, pr_state merged, published_sha ae9c4105) is still in the record and `moat-port` was not touched.

**Fork master mirror: NOT fast-forwarded.** Upstream master is d8f67019, three commits past the fork's `master` 24902ae6 (#1099, #1098, #1100; a fast-forward). Both the plain `git push origin upstream/master:refs/heads/master` and `python3 utils/moatlib.py mirror-branch gpu4pyscf` (whose dry run said exactly `master: would fast-forward 24902ae62e85 -> d8f670192519`, `moat-port: exists ... left alone`) were refused by this job's permission layer, so I stopped there. **For jeff:** run `python3 utils/moatlib.py mirror-branch gpu4pyscf` (or the plain push) once; until then a fork review PR `master...hip-ecp-gshell` would also show those three upstream commits. The local clone's `master` was pointed at upstream/master so `jargon.py --port` scans only our commit.

**Environment.** TheRock ROCm 10.1.0 SDK from the image (`/opt/python-3.11-venv/lib/python3.11/site-packages/_rocm_sdk_devel`, read-only) as compiler and runtime: `ROCM_PATH=HIP_PATH=<sdk>`, `PATH=$FLEET_VENV/g4p/bin:<sdk>/bin:/usr/bin:/bin`, `LD_LIBRARY_PATH=<sdk>/lib`, `OMP_NUM_THREADS=2`. Job venv `$FLEET_VENV/g4p` (`/usr/bin/python3.11 -m venv`): numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange, pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0, cmake 3.31.6. `shm_size` from `__config__` is 64512 here.

**Recovered work.** `git log --all -- gpu4pyscf/lib/ecp/ecp_type2_lowmem.cu` on the fork: only c8c9acc3 (`[ROCm] Fit the g-shell ECP derivative kernels in 64 KB shared memory`, 3 files +478/-5, the 2026-11-01 round above). Upstream has since split libgecp into several translation units (#1084), added the SYCL backend macros (#1039: `setup_context`, `threadIdx_x`, `DECLARE_SHARED`, `DYNAMIC_SHARED_PTR`, `LAUNCH_KERNEL`), passes a stream to every launcher (#1018), and maps CUDA spellings to HIP in `lib/compat/hip/gpu_runtime.h` instead of USE_HIP blocks. `type2_cart_kernel` itself is unchanged since c8c9acc (same `type2_facs_omega`, `type2_facs_rad`, `block_reduce`, `type2_ang` calls), so the variant's arithmetic carried over as is.

**Reproduced on master d8f67019** (build below, test_ecp.py with the six `skipIf(shm_size < 64*1024)` removed in a scratch copy): 3 passed, 6 failed. Run one at a time: test_ecp_sph_iprinv and test_ecp_sph_ipnuc `CUDA Error in cudaFuncSetAttribute ECP_type2_ip_cart (li,lj,lc = 4,4,4): invalid argument`; test_ecp_cart_ipipv and test_ecp_ipip_per_atom_non_leading_ecp_atoms `... ECP_type2_ipipv_cart (4,2,4) ...`; test_ecp_cart_ipvip_cart `... ECP_type2_ipvip_cart (4,4,4) ...`; test_ecp_sph passes alone and failed in the file run only on the error left behind. As upstream ships them, the six skip on HIP (shm_size 64512).

### Commit 17117e33 `Run g-shell ECP derivative kernels within 64 KB of shared memory` (64 chars, no prefix)
4 files, +437/-12: gpu4pyscf/lib/ecp/ecp_type2_ip.cuh +190, ecp_type2_ip.cu +71/-2, ecp_type2_ipip.cu +169/-4, gpu4pyscf/gto/tests/test_ecp.py +7/-6.
- **Selection by the actual limit, not by platform** (jeff's condition). In the three general branches (`ECP_type2_ip_cart` default case, `ECP_type2_ipipv_cart`, `ECP_type2_ipvip_cart`) the existing `cudaFuncSetAttribute(<general kernel>, MaxDynamicSharedMemorySize, ...)` used to print and `return 1` on refusal; now a refusal clears the error (`cudaGetLastError()`) and runs the variant through `type2_launch_lowmem<kernel>`. The runtime is the oracle: on HIP `hipFuncSetAttribute` refuses static plus dynamic above 64 KB, on CUDA `cudaFuncSetAttribute` refuses dynamic above the opt-in limit minus static. Every case the device accepts keeps the existing kernel and launch, byte for byte the same host calls; CUDA GPUs with 99 KB or more never reach the new code for these l values, and the variant also covers CUDA GPUs with 64 KB opt-in (untested there). No `#ifdef` anywhere.
- **SYCL.** The SYCL shim defines `cudaFuncSetAttribute(...)` as `(cudaSuccess)`, so the variant is never selected there and SYCL behaves exactly as on master (its own `LAUNCH_KERNEL` shared-memory check still rejects an oversized launch). The new code only uses calls the SYCL shim provides (`cudaGetDevice`, `cudaGetDeviceProperties` -> `multiProcessorCount`, `cudaMalloc`, `cudaFree`, `cudaStreamSynchronize`, `cudaGetLastError`, `LAUNCH_KERNEL` with a kernel template argument, the work-item macros), so it should compile with icpx, but **no SYCL compiler was available here: SYCL build not checked.** The six tests keep their skip on SYCL only: `skipIf(BACKEND == 'sycl' and shm_size < 64*1024, ...)`, `from gpu4pyscf import BACKEND`.
- **Variant** (in ecp_type2_ip.cuh, which both TUs include): `type2_cart_kernel_lowmem<orderi,orderj>` is `type2_cart_kernel` with omegai/omegaj in a global workspace and angi placed right after rad_all; `type2_omega_size`, `type2_lowmem_smem_size`, `type2_lowmem_work_size` are the c8c9acc formulas. Kernels `type2_cart_ip1_lowmem` (ecp_type2_ip.cu) and `type2_cart_ipipv_lowmem`, `type2_cart_ipvip_lowmem` (ecp_type2_ipip.cu) are the general kernels' bodies inside `for (task_id = blockIdx_x; task_id < ntasks; task_id += gridDim_x)` with a trailing `__syncthreads()`, in the SYCL-neutral spelling.
- **Launcher changes against c8c9acc** (which used `hipOccupancyMaxActiveBlocksPerMultiprocessor` and `hipMallocAsync`/`hipFreeAsync` on stream 0 under USE_HIP): the occupancy and async-allocation calls are not in the SYCL shim (and the async pair not in the HIP shim), so the grid is `min(ntasks, 2 * multiProcessorCount)` and the workspace is `cudaMalloc`, launch on the caller's stream, `cudaStreamSynchronize(stream)`, `cudaFree`. The extra host synchronization happens only on the over-limit path (5 driver calls for the test molecule). Workspace at the worst case (ipipv (4,4,4), 6111 doubles per block): 2 x 110 CUs x 48888 B = 10.8 MB on this GCD.

**Build** (master's README procedure, `utils/timeit.sh gpu4pyscf compile`): `GPU4PYSCF_BACKEND=hip HIP_ARCHITECTURES=gfx90a CMAKE_BUILD_ARGS='--parallel 64 --verbose' python setup.py build_py`: exit 0, 11 libraries; the incremental rebuild of libgecp after the edit compiled 13 HIP lines, `--offload-arch=gfx90a` and `-mllvm -disable-machine-licm` on 13/13. Master's libraries from the same procedure kept in agent_space for the reproduction above.

### Results (gfx90a, all under `ulimit -c 0`)
- **gto/tests/test_ecp.py: 9 passed, 0 skipped** (master as shipped: 3 passed, 6 skipped; master with the skips removed: 3 passed, 6 failed).
- **Which kernel runs** (`AMD_LOG_LEVEL=4`, `ShaderName` counts over get_ecp_ip + get_ecp_ipip ipipv + ipvip of the test's Na2 molecule): branch default `type2_cart_ip1_general` 147 + `type2_cart_ip1_lowmem` 1, `type2_cart_ipipv` 177 + `_lowmem` 3, `type2_cart_ipvip` 179 + `_lowmem` 1. So the variant runs exactly the five over-limit cases of the 2026-11-01 table (ip (4,4,4); ipipv (4,2,4), (4,3,4), (4,4,4); ipvip (4,4,4)) and nothing else. rocprofv3 could not be used: under it CuPy's `hipcc -x hip -E -v /dev/null` probe exits 2.
- **Variant forced everywhere** (a scratch copy of the tree outside the checkout, built the same way, with `|| getenv("ECP_FORCE_LOWMEM")` added to the three refusal conditions only in that copy): with the switch, 148/180/180 launches, all `_lowmem`. Full matrices, default vs forced, Na2 and the 2x2x2 Na8 cube (2.5 A): max |difference| = 0 for ip, ipipv and ipvip (default vs a second default run also 0). Against CPU PySCF (`ECPscalar_ipnuc_sph`, `ECPscalar_ipipnuc` comp 9, `ECPscalar_ipnucip` comp 9), norm of the difference, default = forced: Na2 7.52e-12 / 5.87e-11 / 3.50e-11; Na8 7.25e-10 / 5.76e-09 / 3.88e-09 (max |value| 73 / 353 / 60; test tolerance 1e-8 on Na2). Same values as the 2026-11-01 gfx942 round.
- **End to end** (NaH, Na with the test's g basis and G-projector ECP, H cc-pvdz, RHF conv_tol 1e-12, against CPU PySCF): energy 8.0e-14, gradient max diff 4.58e-11 (max |g| 0.046), Hessian max diff 7.90e-10 (max |h| 0.013). On master the gradient stops at the ip (4,4,4) refusal.
- **Touched directories, the upstream CI selection** (one pytest process per file, serially: `timeout -k 30 1800 python -m pytest <file> -p no:xdist -p no:cacheprovider -q -rfE -m 'not slow and not benchmark and not special' -k 'not _high_cost' --junitxml=...`, 57 files of gto, grad, hessian, df/hessian, scf, under `utils/timeit.sh gpu4pyscf test`): **537 passed / 1 failed / 15 skipped / 0 errors**. Per directory against this platform's ae9c4105 run of 2026-12-09 (upstream fd7d7331; the three later upstream commits touch pbc and UKS only): df/hessian 24/0/0/0 (same), grad 107/0/0/0 (same), gto 81/0/0/0 (was 75/0/6/0: the six ECP tests), hessian 93/0/1/0 (same), scf 232/1/14/0 (same; the failure is test_diffuse_orbital test_rhf_df_against_qchem, `BasisNotFoundError` d-aug-cc-pvdz, the known PySCF 2.14 basis gap). Three grad files collect nothing (rc 5), as before.

### Checks
`python3 utils/jargon.py --port gpu4pyscf` (master d8f67019 .. hip-ecp-gshell): clean. `utils/prose.py` and `jargon.py -` on the commit message: clean. No HIP, ROCm or AMD name in the added lines (the commit gate's `[ROCm]` trigger), so no prefix: the change is not ROCm-specific. Fork `git status --porcelain`: no tracked modifications. Pushed `hip-ecp-gshell` (new branch, plain push); `moat-port` untouched. No JIT extension builds.

### Owed
- nvcc compile of 17117e33 (separate job on the mi355 host): the new launcher is a `template <auto kernel>` host function whose `LAUNCH_KERNEL((kernel), ...)` expands to `((kernel))<<<...>>>` on CUDA, and `cudaFuncSetAttribute(kernel, ...)` uses CUDA's `T*` overload; clang/HIP accepts both, nvcc has not seen them yet.
- linux-gfx1100 validation (separate job); linux-gfx942 and linux-gfx1201 revalidation at the new head (see the validation entry for what carry-forward allowed).
- SYCL compile not checked (no icpx on any fleet host I know of).

## Follow-up PR draft: g-shell ECP kernels

Drafted 2026-12-10 by the porter round above; rewritten 2026-12-16 by the porter round at d49852bc, and updated 2026-12-16 by the porter round at b6181e19 (upstream sync to c878f637; entries at the end of this file) to describe the branch as it now is. For jeff to review; nothing posted. Base pyscf/gpu4pyscf master **c878f637**, head AMD-Ecosystem/gpu4pyscf `hip-ecp-gshell` @ **b6181e19** (our commits 17117e33, 2c97d382, d49852bc on d8f67019, then the merge of upstream master c878f637 b8f81042 and b6181e19, which reads the SM count with `cudaDeviceGetAttribute` as upstream #1110 does; the squash below folds our four commits into one on c878f637). Against c878f637 the branch is 6 files, +523/-12: new gpu4pyscf/lib/ecp/ecp_type2_lowmem.cu (+481), ecp_launchers.h +22, ecp_type2_ipip.cu +8/-4, ecp_type2_ip.cu +4/-2, CMakeLists.txt +1, gto/tests/test_ecp.py +7/-6; ecp_type2.cuh and ecp_type2_ip.cuh are master's.

**Left to the nvcc check at b6181e19 (runs after this round; the check at d49852bc against d8f67019 found every pre-existing libgecp kernel's SASS identical, but the sentence waits for the check at the head that will be sent, against c878f637):** the body deliberately says nothing about the existing kernels' CUDA device code. If that check finds the SASS of all pre-existing libgecp functions identical to master's (the 2026-12-15 prototype result), one sentence may be added to the Change paragraph, e.g. "With nvcc 12.8 (sm_80, sm_90) every existing kernel in libgecp compiles to the same SASS as on master." If it does not, the body stays as is and the finding goes to jeff. On HIP the existing kernels' arithmetic is unchanged but their ISA is not byte-identical, because the HIP build links all of libgecp's device code together (-fgpu-rdc) and a new translation unit perturbs register allocation elsewhere (porter entry 2026-12-16); the body makes no HIP codegen claim either.

`utils/prose.py` and `jargon.py -` clean on the body; jargon clean on the title.

Title: `Run g-shell ECP derivative kernels within 64 KB of shared memory`

Body:

Follow-up to #1054: the lower-memory g-shell ECP derivative kernels.

Problem: ECP gradients and Hessians stop with "ECP CUDA kernel failed" when a g shell meets a g projector on a GPU that gives a block 64 KB of shared memory, which includes AMD Instinct and Radeon GPUs. On an AMD Instinct MI250, `cudaFuncSetAttribute ECP_type2_ip_cart (li,lj,lc = 4,4,4): invalid argument`, and the same for ipipv (4,2,4) and ipvip (4,4,4). The six derivative tests in gto/tests/test_ecp.py skip there today because `shm_size` is below 64 KB.

Cause: `type2_cart_ip1_general`, `type2_cart_ipipv` and `type2_cart_ipvip` keep all of `type2_cart_kernel`'s scratch in shared memory. For ip (4,4,4), ipipv (4,2,4), (4,3,4), (4,4,4) and ipvip (4,4,4) that is 67 to 85 KB per block, static plus dynamic.

Change: when `cudaFuncSetAttribute` refuses the general kernel's shared memory, the launcher calls a fallback that runs a variant of the same kernel, which keeps the angular factors `omegai` and `omegaj` in a per-block global-memory workspace (the largest case then needs 35 KB of shared memory). The variant's grid is at most two blocks per multiprocessor, each looping over tasks, so the workspace stays small. The variant kernels and their launchers (`ECP_type2_ip_cart_lowmem`, `ECP_type2_ipipv_cart_lowmem`, `ECP_type2_ipvip_cart_lowmem`, declared in ecp_launchers.h) are in a new ecp_type2_lowmem.cu, so ecp_type2_ip.cu and ecp_type2_ipip.cu change only in the host-side branch that handles the refusal. Every case the device accepts keeps the existing kernel and launch. The arithmetic is unchanged. On SYCL `cudaFuncSetAttribute` always succeeds, so the variant is never selected there and the tests keep their skip on SYCL.

Tests on an AMD Instinct MI250 (gfx90a, ROCm 10.1):
- gto/tests/test_ecp.py: 9 passed (master: 3 passed, 6 skipped; 5 of the 6 fail on master with the skip removed).
- With the variant forced for every general case through a local debug switch, the ip, ipipv and ipvip matrices are bit-identical to the existing kernels' and match CPU PySCF to 7.5e-12, 5.9e-11 and 3.5e-11.
- RHF gradient and Hessian of NaH with the test's g basis and G projector on Na: 4.6e-11 and 7.9e-10 from CPU PySCF.
- The HIP build emits the same warnings as master.
- All 259 test files of the repository, one pytest process per file with the CI markers: 2262 passed, 40 failed, 105 skipped; every test has the same outcome as before this change apart from the six ECP tests (none of the failures involves ECP; they fail the same way without this change, e.g. d-aug-cc-pvdz missing from PySCF 2.14, and the four tests of the new dft/tests/test_vv10.py, which also fail on master here).

On an AMD Radeon PRO W7800 (gfx1100, ROCm 10.1): gto/tests/test_ecp.py 9 passed; every other test of the repository has the same outcome as before this change.

This work was authored with the assistance of Claude, an AI assistant.

### Squashed commit for the PR (folds 17117e33, 2c97d382, d49852bc, b6181e19 onto c878f637)

Drafted 2026-12-16 for the PR-preparation squash; updated 2026-12-16 after the sync: one commit whose parent is upstream master c878f637 and whose tree must equal b6181e19's (the merge b8f81042 brings only upstream's tree, so the squash is c878f637 plus our diff). Same rule as the body: no claim about the existing kernels' CUDA device code unless the nvcc check at b6181e19 confirms it (then the same one sentence may be added after "Every case whose shared memory the device accepts keeps the existing kernel and launch."). `utils/prose.py` and `jargon.py -` clean; title 64 chars, no `[ROCm]` (the added lines name no HIP, ROCm or AMD target).

```
Run g-shell ECP derivative kernels within 64 KB of shared memory

ECP first and second derivative integrals fail when a g shell meets a g projector on a GPU that gives a block 64 KB of shared memory, which includes AMD Instinct and Radeon GPUs. type2_cart_ip1_general, type2_cart_ipipv and type2_cart_ipvip keep all of the scratch of type2_cart_kernel in shared memory, and for (li,lj,lc) = (4,4,4) in ECP_type2_ip_cart, (4,2,4), (4,3,4) and (4,4,4) in ECP_type2_ipipv_cart, and (4,4,4) in ECP_type2_ipvip_cart that is 67352 to 84632 bytes per block, static plus dynamic. cudaFuncSetAttribute refuses the request and the call stops with "ECP CUDA kernel failed". The tests of these integrals skip when shm_size is below 64 KB.

When cudaFuncSetAttribute refuses the general kernel's shared memory, the launcher now clears the error and calls a fallback launcher (ECP_type2_ip_cart_lowmem, ECP_type2_ipipv_cart_lowmem, ECP_type2_ipvip_cart_lowmem, declared in ecp_launchers.h) that runs a variant of the same kernel. The variant keeps the angular factors omegai and omegaj, the largest scratch arrays, in a per-block global-memory workspace; the radial and angular tables read in the inner loop stay in shared memory, so the largest case needs 35744 bytes. Its grid is at most two blocks per multiprocessor and each block loops over its tasks, so the workspace (up to 48888 bytes per block) does not grow with the number of tasks. The variant kernels, type2_cart_kernel_lowmem and the fallback launchers are in a new translation unit, ecp_type2_lowmem.cu, so ecp_type2_ip.cu and ecp_type2_ipip.cu change only in the host-side branch that handles the refusal. Every case whose shared memory the device accepts keeps the existing kernel and launch. The arithmetic is unchanged, only where omega lives. Ignored runtime return values in the new code are cast to void, so the HIP build, where hipError_t is nodiscard, emits the same warnings as before. On the SYCL backend cudaFuncSetAttribute always succeeds, so the variant is never selected there and those tests keep their skip on SYCL.

Results on an AMD Instinct MI250 (gfx90a, 64 KB per block, ROCm 10.1): the six skipped tests in gto/tests/test_ecp.py run and pass (five failed with "invalid argument" with the skip removed). With the variant forced for every general case through a local debug switch (not part of this change), the ip, ipipv and ipvip matrices of the test molecule and of an 8-atom Na cube are bit-identical to the existing kernels' and agree with CPU PySCF to 7.5e-12, 5.9e-11 and 3.5e-11 (Na2). An RHF gradient and Hessian of NaH with the test's g basis and G projector on Na agree with CPU PySCF to 4.6e-11 and 7.9e-10. On an AMD Radeon PRO W7800 (gfx1100, ROCm 10.1) gto/tests/test_ecp.py also passes 9 of 9, and every other test of the repository has the same outcome as before this change.

Authored with Claude.

Test Plan:

    MAKEFLAGS=-Otarget GPU4PYSCF_BACKEND=hip HIP_ARCHITECTURES=gfx90a CMAKE_BUILD_ARGS='--parallel 48 --verbose' python setup.py build_py
    python -m pytest gpu4pyscf/gto/tests/test_ecp.py -v
    for f in $(find gpu4pyscf -path '*/tests/test_*.py' | sort); do python -m pytest $f -p no:xdist -q -m 'not slow and not benchmark and not special' -k 'not _high_cost'; done
```
(In the real commit message the Test Plan commands go in a ``` fence; they are indented here only because this block is itself fenced.)

## Review 2026-12-10 (reviewer, linux-gfx90a, fork hip-ecp-gshell @ 17117e33; delta from published ae9c4105 = upstream fd7d7331) -- REVIEW PASSED

Requested by jeff: review the delta from the published tip to the new tip with the pr-review skill. Work lock taken (`ported -> reviewing`, linux-gfx90a). Scope: `git diff ae9c4105 17117e33` is 25 files; ae9c4105's tree is upstream fd7d7331, and the delta is upstream's own #1099, #1098, #1100 (ca323a73, 24902ae6, d8f67019; not reviewed as ours) plus our one commit 17117e33 (4 files, +437/-12). Two independent read-only child reviews (device code; host side and CUDA/HIP/SYCL compile surface), then each candidate re-checked against the code here. No findings.

Checks that hold (evidence):
- `type2_cart_kernel_lowmem` is `type2_cart_kernel` line for line except `omegai/omegaj` at the global `omega` (offset `type2_omega_size` = the original omegai->omegaj offset, matching the `(LI+LC+2)/2*(2LC+1)` block stride of `type2_facs_omega`/`type2_ang` in ecp_type2.cuh) and `angi` right after `rad_all`; `type2_lowmem_smem_size` = rad_all+angi+angj exactly, `type2_lowmem_work_size` = omegai+omegaj.
- Grid-stride loops: every shared buffer and the omega workspace is rewritten only after a barrier that follows its last read in the previous task (the trailing `__syncthreads()` covers ipipv's `LI > 1` branch); the loop bound is block-uniform, so all barriers are reached by every thread.
- Sizes: both size functions grow with LI/LJ, so the launcher's (li+1,lj), (li+2,lj), (li+1,lj+1) are the maxima over each kernel's calls; the `max(..., 3*NF1_MAX*NF0_MAX)` covers the dynamic `buf` uses (945 doubles). Worst case ipipv (4,4,4): 31360 B dynamic + 3360 B static buf1 + 1 KB block_reduce, 48888 B workspace per block.
- Wavefront: nothing new depends on 32 or 64 lanes; THREADS=128, `r128[threadIdx_x]` and `block_reduce` are the unchanged originals (correct on wave32 and wave64).
- CUDA path: every accepted case runs the identical `cudaFuncSetAttribute` + `LAUNCH_KERNEL`; only the refusal branch changed. A refusal not about shared memory (sticky fault, no kernel image) is not masked: the variant's own `cudaFuncSetAttribute` or launch fails and returns 1, and the driver's `cudaGetLastError()` still reports kernel faults.
- Compile surface: `template <auto kernel>` + `LAUNCH_KERNEL((kernel), ...)` and CUDA's `cudaFuncSetAttribute(T*, ...)` are valid C++17 for nvcc (the CUDA sources already need C++17); every runtime call used exists in the HIP shim and the SYCL shim with a compatible signature; host `min(int,int)` uses the same mechanism as the existing host `max` in these launchers. Read only: nvcc and icpx were not run (owed, see porter entry).
- Commit hygiene: title 64 chars, no `[ROCm]` (no HIP/ROCm/AMD in the added lines; the change is limit-gated shared code), rationale, "Authored with Claude.", fenced Test Plan of commands actually run, no Co-Authored-By or noreply, ASCII. `jargon.py --port gpu4pyscf` clean.

Candidates dropped after the fact-check:
- `cudaMalloc` failure returns 1 without clearing the pending `cudaErrorMemoryAllocation` (ecp_type2_ip.cuh, type2_launch_lowmem): the same convention as upstream's existing error returns in these launchers (the pre-change refusal branch printed and returned 1 without clearing either), so not introduced by this change.
- `cudaGetDeviceProperties` per fallback call and a raw `cudaMalloc`/`cudaStreamSynchronize`/`cudaFree` outside CuPy's pool: speed only, on the over-limit path only (5 calls for the test molecule), and the only device-property and allocation calls the SYCL shim provides.

## Validation 2026-12-11 (linux-gfx90a, validator): hip-ecp-gshell 17117e33 -- COMPLETED

Requested by jeff: the notes' GPU test set on the pinned GPU at the new head. Same fleet job, host, card and environment as the porter entry above (MI250X GCD, `HIP_VISIBLE_DEVICES=1`, TheRock ROCm 10.1.0, `$FLEET_VENV/g4p`), every GPU run under `ulimit -c 0`, one GPU process at a time, no hang, no reset. Clone at 17117e33b7365f467d0d8f9bfd1666e7e1eccb45 = head_sha = reviewed_sha, built with the README procedure (porter entry; the tests ran on that build, tree unchanged since).

**Tests.** The whole upstream CI selection as in the 2026-12-09 entry: all 258 `gpu4pyscf/**/tests/test_*.py`, one pytest process per file, serially, `timeout -k 30 1800 python -m pytest <file> -p no:xdist -p no:cacheprovider -q -rfE -m 'not slow and not benchmark and not special' -k 'not _high_cost' --junitxml=<out>`, under `utils/timeit.sh gpu4pyscf test`. The 57 files of gto/grad/hessian/df-hessian/scf are the porter's run at this same commit and build (reused, not rerun); the other 201 ran after it (resumable runner). Per-file wall times add to 7847 s; no file timed out. MCFun was missing from this job's venv at first, so test_gks.py, test_numint2c.py and test_df_gks.py skipped their GKS cases; MCFun 0.2.6 (the version of the earlier rounds) was added and those three files rerun, and their results replace the first ones.

**Result: 2255 passed / 36 failed / 105 skipped / 0 errors over 2396 tests**, against 2249/36/111/0 at ae9c4105 on this platform (2026-12-09). The only per-directory difference is gto 75/0/6/0 -> 81/0/0/0: the six ECP derivative tests that skipped now run and pass. Every other directory has the same counts as the 2026-12-09 table (cc 3/0/0, df 228/2/2, df/hessian 24/0/0, dft 136/0/9, ..., pbc/scf 167/15/2, scf 232/1/14, tdscf 130/2/0), including the pbc and UKS directories touched by upstream's #1099/#1098/#1100. The 36 failures are the 2026-12-09 set by name and value: d-aug-cc-pvdz missing x3; df test_j_energy_per_atom 2.379e-12 vs 2e-12; mp test_dfmp2_kernel_multi_gpu 1.053e-7; pbc/df test_ft_ao_strain_deriv 3.046e-8; tdscf test_krylov_eigenvalue 1.3359e-5; multigrid_v3 test_scf_2d_against_fft 5.419e-7; pbc gks x5 and ghf hf_conversion x2 (IndexError); krks/kuks df_rsh_grad, krks sr_rsh_grad, rks df_sr_rsh_grad; slabdipole x2, slabgate; gdm krks_uniform_grid 2.749e-9, kuhf 2.497e-8; ghf scf_properties[gdf] x2; get_rho_*_built x4; pbc soscf nr_* x5 (about 1.0e-8); pbc x2c test_to_cpu. None involves ECP.

**ECP specifics at this head** (porter entry): test_ecp.py 9/0/0; the variant runs exactly the five over-limit cases; forced everywhere it is bit-identical to the existing kernels; NaH RHF gradient/Hessian vs CPU 4.6e-11 / 7.9e-10.

**Gates.** CUDA compile: not run here (no nvcc, no `/opt/conda/envs/cuda-12.8` on this host); owed at 17117e33 on the mi355 host (see the porter entry for what nvcc has not yet seen). `python3 utils/jargon.py --port gpu4pyscf` (master d8f67019..hip-ecp-gshell): clean. Documentation: the build is unchanged and master's README "Building for AMD GPUs (ROCm)" section is the procedure used. Integrity: `git -C projects/gpu4pyscf/src status --porcelain` shows only untracked `from_h5.xyz` (a test output).

**Other platforms.** `classify gpu4pyscf ae9c4105 17117e33`: mixed (our ECP files plus upstream's pbc/dft/multigrid changes), arch_independent False, so `carry-forward` does not apply and nothing was carried. Owed at 17117e33: linux-gfx1100 (wave32; the separate job jeff named), linux-gfx942 and linux-gfx1201 (both completed at ae9c4105 only), and the nvcc compile. The windows gates stay as recorded (waiver; blocked platforms).

**Verdict:** completed at 17117e33 on linux-gfx90a.

## CUDA compile check 2026-12-14 (nvcc 12.8): hip-ecp-gshell 17117e33

Requested by jeff: the nvcc compile and link check owed at 17117e33 (porter and validation entries above). Fleet job on the mi355 host, no NVIDIA GPU, so compile and link only. Nothing pushed to the fork, no gh writes.

**Toolchain.** nvcc 12.8.93 (`/usr/local/cuda-12.8`, `Build cuda_12.8.r12.8/compiler.35583870_0`), host gcc 13.3.0, cmake 3.31.6. For SASS inspection only, `cuda_nvdisasm` 12.8.90 from NVIDIA's redist (redistrib_12.8.1.json, sha256 `8ac63f40...12ae` checked `OK`) unpacked into the job's agent_space; the image's toolkit has no nvdisasm, so `cuobjdump -sass` fails without it.

**Trees.** Fresh `git archive` exports of d8f67019 (upstream master the branch is cut from) and 17117e33 (fork `hip-ecp-gshell`, one commit on d8f67019; fork tip checked = 17117e33). Upstream master has since moved to 9cb99738; not relevant to this check.

**Build** (master's README "Direct CMake Builds" route, default options, so libxc and CUTLASS ExternalProjects included), each tree in its own build dir, under `utils/timeit.sh gpu4pyscf compile`:
```
cmake -S <tree>/gpu4pyscf/lib -B <bdir> -DCUDA_ARCHITECTURES="80-real;90-real" -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda-12.8 -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build <bdir> -j 64 -- VERBOSE=1
```
**Result: both exit 0**, each linked the same 11 libraries (cupy_helper gdft gecp gint gvhf gvhf_md gvhf_rys mgrid_v3 pbc sem solvent) plus libxc.so.15. nvcc accepts the new launcher: `template <auto kernel> static int type2_launch_lowmem(...)` with `cudaFuncSetAttribute(kernel, ...)` (CUDA's `T*` template overload) and `LAUNCH_KERNEL((kernel), ...)` -> `((kernel))<<<...>>>` compiles and links, with no warning, for sm_80 and sm_90. `nm -C libgecp.so` shows the host instantiations `type2_launch_lowmem<&type2_cart_ipipv_lowmem>` and `<&type2_cart_ipvip_lowmem>` (the ip1 instantiation has no symbol of its own; its only caller is `ECP_type2_ip_cart`, so presumably inlined).

**Compile commands.** `compile_commands.json`: 119 entries in each tree (105 nvcc), and after replacing the tree and build-dir paths all 119 commands are identical, including the 7 ECP TUs (nr_ecp_driver, ecp_type1, ecp_type1_ip, ecp_type1_ipip, ecp_type2, ecp_type2_ip, ecp_type2_ipip). The ECP command, for the record: `nvcc -forward-unknown-to-host-compiler -Dgecp_EXPORTS --options-file CMakeFiles/gecp.dir/includes_CUDA.rsp --ptxas-options=-v -Xfatbin=-compress-all -O2 -g -DNDEBUG -std=c++17 "--generate-code=arch=compute_80,code=[sm_80]" "--generate-code=arch=compute_90,code=[sm_90]" -Xcompiler=-fPIC -x cu -c .../ecp/ecp_type2_ip.cu`.

**Warnings.** Every `warning`/`error` line of the two build logs, paths normalized, sorted and counted: 174 distinct lines each, identical sets (all in CUTLASS conv3d_problem_size.h and libxc maple2c sources). None in any ECP TU, base or head.

**New kernels (ptxas -v, from the head build).**

| kernel | arch | regs | stack | spill st/ld (B) | static smem |
|---|---|---|---|---|---|
| type2_cart_ip1_lowmem | sm_80 | 255 | 2112 | 52/96 | 8944 |
| type2_cart_ipipv_lowmem | sm_80 | 255 | 2208 | 156/372 | 4384 |
| type2_cart_ipvip_lowmem | sm_80 | 255 | 2192 | 124/272 | 4560 |
| type2_cart_ip1_lowmem | sm_90 | 255 | 3680 | 132/244 | 8944 |
| type2_cart_ipipv_lowmem | sm_90 | 255 | 4048 | 244/540 | 4384 |
| type2_cart_ipvip_lowmem | sm_90 | 255 | 3520 | 288/752 | 4560 |

The general kernels they shadow are in the same range (e.g. type2_cart_ip1_general sm_80 1952 B stack, 88/224 B spill, 8944 B smem). libgecp exported symbols: base + the three `_lowmem` kernels and their `__device_stub__`s, nothing removed.

**Device code of the existing kernels: NOT unchanged on CUDA (finding).** `cuobjdump -sass libgecp.so`, per function, base vs head: 108 kernel functions in base, 114 in head (the 3 new kernels x 2 arches); of the 108, 102 have identical SASS and 6 differ: `type2_cart_ip1_general`, `type2_cart_ipipv`, `type2_cart_ipvip` on both sm_80 and sm_90 (e.g. ip1_general sm_80 stack 1968 -> 1952 B, different register allocation; same instruction count within 0.03%). nvcc is deterministic here (the base ecp_type2_ip.cu compiled twice to sm_80 cubin: identical SASS), so this is a source effect. Cause, from `nvcc -ptx` of ecp_type2_ip.cu and ecp_type2_ipip.cu at sm_80 and sm_90 (recorded command, `-c` -> `-ptx`), splitting the PTX per function and normalizing the per-TU `_INTERNAL_<hash>` prefix, local-depot and callseq numbering: **every existing `.entry` and `.func` is identical except one, the non-inlined runtime-LI overload `type2_facs_omega(double* __restrict__ omega, int LI, int LC, double *r)` (ecp_type2.cuh:57)**. In base all its callers (`type2_cart_kernel`, inside the general kernels) pass shared-memory `omegai/omegaj`, so NVVM specializes the callee to shared stores: 396 `st.shared.f64` + 11 `st.shared.u64`. Head's `type2_cart_kernel_lowmem` (ecp_type2_ip.cuh:299-300) calls the same function with the global workspace pointer, so the one shared callee loses the specialization: 396 `st.f64` + 11 `st.u64` generic stores, used by the general kernels too. The floating-point opcodes of the function are identical (opcode histogram differs only in `st.*`, `cvta.to.shared`, and integer address arithmetic: `mov.u64` 4300 -> 4621, `add.s64`, `mul.wide.s32`, `shl.*`). So results do not change, but every accepted (non-fallback) g-shell ECP derivative launch on CUDA now runs generic instead of shared stores for omega in its callee. Speed effect unmeasured (no NVIDIA GPU); generic stores to shared memory cost an address-space check per store, so likely small, but it means the PR body's "Every case the device accepts keeps the existing kernel and launch, so nothing changes on GPUs with more shared memory per block" is true for the host calls and the arithmetic, not for the device code.

**Minimal fix suggestion (tested by compile only, in a scratch copy, not pushed).** Give the low-memory path its own instantiation of the callee, so each copy keeps its own address-space specialization. Two lines in ecp_type2.cuh and ecp_type2_ip.cuh:
```
-__device__
+template <int = 0> __device__
 static void type2_facs_omega(double* __restrict__ omega, const int LI, const int LC, double *r){
```
and in `type2_cart_kernel_lowmem` only:
```
-    type2_facs_omega(omegai, LI, LC, rca);
-    type2_facs_omega(omegaj, LJ, LC, rcb);
+    type2_facs_omega<1>(omegai, LI, LC, rca);
+    type2_facs_omega<1>(omegaj, LJ, LC, rcb);
```
Existing calls `type2_facs_omega(omegai, LI, LC, rca)` deduce `<0>`; the compile-time overload `template <int LI, int LC> type2_facs_omega(double*, double*)` is not ambiguous with it (different arity). With this, `nvcc -ptx` at sm_80 and sm_90 for both TUs: every pre-existing kernel's PTX equals base after normalizing the callee name (`type2_facs_omegaEPdiiS0_` -> `type2_facs_omegaILi0EEEvPdiiS1_`); `type2_facs_omega<0>` has 396 `st.shared.f64` again and `<1>` gets 396 `st.global.f64` (direct global stores, better than generic for the fallback). SASS of ip1_general is still not byte-identical to base (ptxas sees a different callee; stack 1808 B vs base 1968 B, head 1952 B), so the PTX equality is the meaningful check. An alternative of the same effect is a separate copy of the function body for the workspace, at about 60 duplicated lines. Whether to take either is jeff's call; a porter round would also need the HIP side checked (below).

**HIP side, for whoever takes the fix.** HIP compile of the same three trees for gfx90a (`GPU4PYSCF_BACKEND=hip`, TheRock SDK 10.1 from the image, `--offload-device-only -S` with the recorded commands): the device output is pre-link LLVM IR (relocatable device code), and there `type2_facs_omega` already stores through flat pointers in base (259 `store double ... ptr`), so any address-space inference would happen at device link time; not followed further here. The HIP build of head also adds `-Wunused-value` warnings (`nodiscard` `hipError_t` ignored) at ecp_type2_ip.cuh:408, 409, 412, 426, 427 (`cudaGetDevice`, `cudaGetDeviceProperties`, `cudaMalloc`, `cudaStreamSynchronize`, `cudaFree` in `type2_launch_lowmem`), ecp_type2_ip.cu:269 and ecp_type2_ipip.cu:377, 436 (the `cudaGetLastError();` that clears the refusal); base has none in these TUs. nvcc does not warn on them. Harmless, but a `(void)` cast or using the return values would keep the HIP build of these TUs warning-free.

**Verdict.** CUDA compile and link pass at 17117e33 (nvcc 12.8.93, sm_80 and sm_90), no new nvcc diagnostics, compile commands identical to d8f67019. One device-code regression on the CUDA path (the shared `type2_facs_omega` callee's stores become generic in the existing general kernels), with a two-line fix suggested above; not a compile failure, and not fixed or pushed here.
## Validation 2026-12-14 (linux-gfx1100, validator): hip-ecp-gshell 17117e33 -- COMPLETED

Requested by jeff: wave32 evidence at the follow-up branch head. Fleet job; no pin from the dispatcher, all four cards idle by `amd-smi process`, so `HIP_VISIBLE_DEVICES=0`; AMD Radeon Pro W7800 48GB, `gcnArchName` b'gfx1100', `__config__.shm_size` 64512. Every GPU run under `ulimit -c 0`, one GPU process at a time, CuPy liveness check before every file. No hang, no timeout, no wedge.

**Environment.** As the 2026-12-09 entry on this platform: TheRock ROCm 10.1.0 SDK from the image (`ROCM_PATH=HIP_PATH=<sdk>`, `LD_LIBRARY_PATH=<sdk>/lib`), `OMP_NUM_THREADS=2`, new job venv `$FLEET_VENV/g4p` (`/usr/bin/python3.11 -m venv`) installed from the 2026-12-09 job venv's `pip freeze`: numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, h5py 3.16.0, pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0, cmake 3.31.6, **MCFun 0.2.6**.

**Clone.** Fresh `git clone -b hip-ecp-gshell https://github.com/AMD-Ecosystem/gpu4pyscf projects/gpu4pyscf/src`, `protect-fork gpu4pyscf` installed, `git rev-parse HEAD` = 17117e33b7365f467d0d8f9bfd1666e7e1eccb45 = head_sha = reviewed_sha; merge-base with upstream master = d8f67019. (Upstream master has since moved to 9cb99738; not part of this head.) `classify gpu4pyscf ae9c4105 17117e33`: mixed, arch_independent False, so a full run.

**Build** (`utils/timeit.sh gpu4pyscf compile`, exit 0), master's README procedure, no prior build dir:
```
GPU4PYSCF_BACKEND=hip HIP_ARCHITECTURES=gfx1100 CMAKE_BUILD_ARGS='--parallel 32 --verbose' python setup.py build_py
```
11 libraries; 114 lines with `--offload-arch=gfx1100` and no other arch; `-mllvm -disable-machine-licm` on the same 114.

**ECP.** `python -m pytest gpu4pyscf/gto/tests/test_ecp.py -p no:xdist -p no:cacheprovider -v`: **9 passed, 0 skipped** (the six g-shell derivative tests that skip on master at shm_size 64512 all pass: cart_ip1, cart_ipipv, cart_ipvip_cart, ipip_per_atom_non_leading_ecp_atoms, sph_ipnuc, sph_iprinv). NaH end to end (Na 0 0 0, H 0 0 1.9 A; Na with test_ecp.py's `cu1_basis` and its G-projector ECP, H cc-pvdz; RHF conv_tol 1e-12; GPU vs CPU PySCF): energy 2.7e-13, gradient max diff 4.56e-11 (max |g| 0.046), Hessian max diff 7.91e-10 (max |h| 0.013); the porter's gfx90a values were 4.58e-11 / 7.90e-10.

**Tests** (`utils/timeit.sh gpu4pyscf test`), the 2026-12-09 selection: all 258 `gpu4pyscf/**/tests/test_*.py`, one pytest process per file, serially:
```
timeout -k 30 1800 python -m pytest <file> -p no:xdist -p no:cacheprovider -q -rfE -m 'not slow and not benchmark and not special' -k 'not _high_cost' --junitxml=<per-file>
```
One runner, 1 h 45 min, per-file times add to 6156 s; 227 files rc 0, 17 rc 1, 14 rc 5 (all deselected), none timed out.

**Result: 2258 passed / 33 failed / 105 skipped / 0 errors over 2396 tests**, against 2252/33/111/0 at ae9c4105 on this platform (2026-12-09 junit, with the three MCFun files from its MCFun 0.2.6 rerun). Compared per file and per test against those junit files: **the only difference in all 258 files is gto test_ecp.py 3/0/6/0 -> 9/0/0/0**; every other test has the same outcome. The 33 failures are the 2026-12-09 set by name: df test_j_energy_per_atom; pbc/df test_ft_ao_strain_deriv; multigrid_v3 test_scf_2d_against_fft; pbc gks x5; krks df_rsh_grad and sr_rsh_grad, kuks df_rsh_grad, rks df_sr_rsh_grad; slabdipole x2, slabgate x1; gdm krks_uniform_grid and kuhf; ghf scf_properties[gdf] x2 and hf_conversion x2; get_rho_*_built x4; pbc soscf nr_* x5; pbc x2c test_to_cpu; tdscf test_rtddft_ris_diffuse (the fp32 Krylov margin of the 2026-12-09 entry) and test_krylov_eigenvalue. None involves ECP, and no file failed that passed at ae9c4105, so no master rerun was needed. The upstream pbc and UKS commits in the delta (#1099, #1098, #1100) changed no outcome here.

**Gates.** CUDA compile: not run here (no CUDA toolkit on this host); owed at 17117e33 on the mi355 host, as the porter entry says. `python3 utils/jargon.py --port gpu4pyscf` (local `master` = d8f67019): clean. Documentation: the build is unchanged and master's README "Building for AMD GPUs (ROCm)" section is the procedure used. Integrity: `git -C projects/gpu4pyscf/src status --porcelain` shows only untracked `from_h5.xyz` (test output).

**Verdict:** completed at 17117e33 on linux-gfx1100. With linux-gfx90a this satisfies both Linux wavefront gates at the head.

## Porter 2026-12-15 (porter, linux-gfx90a MI250X GCD, fork hip-ecp-gshell 17117e33 -> 2c97d382, pushed) -- separate type2_facs_omega instantiation for the low-memory kernel

Requested by jeff (ruling 2026-12-15): the follow-up PR must leave upstream's existing CUDA g-shell ECP kernels compiling exactly as on master (finding of the nvcc check 2026-12-14 above), and the HIP build must have no new warnings. Fleet job on the MI200 host, AMD Instinct MI250X GCD (`gcnArchName` b'gfx90a:sramecc+:xnack-'). No pin from the dispatcher; card 0 had a process of another job (785 MB by `amd-smi process`), cards 1-3 idle, so `HIP_VISIBLE_DEVICES=1`. Every GPU run under `ulimit -c 0`, one GPU process at a time. Record: `set-state gpu4pyscf linux-gfx90a porting --agent porter` from review-passed (lock taken), worktree from `moatlib.py worktree gpu4pyscf`.

**Environment.** As the 2026-12-10 entry: TheRock ROCm 10.1.0 SDK from the image (`ROCM_PATH=HIP_PATH=<sdk>`, `LD_LIBRARY_PATH=<sdk>/lib`), `OMP_NUM_THREADS=2`, a new job venv `$FLEET_VENV/g4p` (`/usr/bin/python3.11 -m venv`) installed from the 2026-12-10 job venv's `pip freeze` (numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, h5py 3.16.0, MCFun 0.2.6, pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0, cmake 3.31.6). Fresh clone of `hip-ecp-gshell` (17117e33), `protect-fork` installed, local `master` = d8f67019 (upstream master is now 9cb99738; not part of this branch).

### Commit 2c97d382 `Keep the general ECP kernels' type2_facs_omega instantiation separate` (69 chars, no prefix)
4 files, +14/-14, all in gpu4pyscf/lib/ecp:
- ecp_type2.cuh:56: `__device__` -> `template <int = 0> __device__` on the runtime-LI `type2_facs_omega(double* __restrict__ omega, const int LI, const int LC, double *r)`. Every existing call (`type2_cart_kernel` in ecp_type2_ip.cuh:161-162 and ecp_type2.cu:212-213) is unchanged and uses `<0>`; the compile-time overload `template <int LI, int LC> type2_facs_omega(double*, double*)` differs in arity, so no ambiguity.
- ecp_type2_ip.cuh:299-300, in `type2_cart_kernel_lowmem` only: `type2_facs_omega<1>(omegai, ...)`, `type2_facs_omega<1>(omegaj, ...)`.
- `(void)` casts on the ignored returns: `cudaGetDevice`, `cudaGetDeviceProperties`, `cudaMalloc`, `cudaStreamSynchronize`, `cudaFree` in `type2_launch_lowmem` (ecp_type2_ip.cuh:408, 409, 412, 426, 427) and the `cudaGetLastError()` that clears the refusal (ecp_type2_ip.cu:269, ecp_type2_ipip.cu:377, 436). How upstream handles such returns elsewhere: bare calls (multigrid's `cudaMalloc`/`cudaMemsetAsync`/`cudaFree`, `cudaStreamSynchronize` in gint and multigrid), which is exactly what warns on HIP in master's own TUs (e.g. `cudaFuncSetAttribute(contract_int3c2e_auxvec_kernel, ...)`); the only checking macro, `checkCudaErrors`, is private to gint/cuda_alloc.cuh and aborts. So nothing better matched than the `(void)` cast jeff allowed. The return values were not put to use: the `cudaMalloc` failure is already caught by `work == NULL`, and changing the error path was not asked for.

### HIP warnings, master vs 17117e33 vs 2c97d382
To get per-file warnings out of a parallel build, each tree was rebuilt from clean with GNU make's output grouping (`MAKEFLAGS=-Otarget`, `cmake --build <bdir> --target clean` first for the two existing build dirs), with the README procedure:
```
GPU4PYSCF_BACKEND=hip HIP_ARCHITECTURES=gfx90a CMAKE_BUILD_ARGS='--parallel 32 --verbose' python setup.py build_py
```
All three exit 0, 11 libraries, 114 lines with `--offload-arch=gfx90a`. Every `warning:`/`error:` line, tree path normalized, sorted: **master d8f67019 859 lines (363 distinct), 2c97d382 859 lines, `diff` identical; 17117e33 915 lines, the extra 56 all in ecp (the 8 sites above, once per host/device compile of each including TU).** No warning in any ecp file at 2c97d382, as on master.

### Results (gfx90a), all against 17117e33 on the same card
- `python -m pytest gpu4pyscf/gto/tests/test_ecp.py -p no:xdist -p no:cacheprovider -v`: **9 passed** (same as 17117e33).
- ECP-touching gradient and Hessian files (the 7 files of grad, hessian, df/hessian that mention ECP: test_rhf_grad, test_uhf_grad, test_tdrhf_grad, test_tdrks_grad, test_tduks_grad, test_rhf_hessian, test_df_rks_hessian) plus test_ecp.py, one process per file with the upstream CI selection (`timeout -k 30 1800 python -m pytest <file> -p no:xdist -p no:cacheprovider -q -rfE -m 'not slow and not benchmark and not special' -k 'not _high_cost' --junitxml=...`, under `utils/timeit.sh gpu4pyscf test`): **50/0/0/0**, per directory df/hessian 5, grad 28, gto 9, hessian 8, identical to these files in the 2026-12-10 run at 17117e33.
- NaH end to end (the 2026-12-10 script: Na with test_ecp.py's g basis and G-projector ECP, H cc-pvdz, RHF conv_tol 1e-12, GPU vs CPU PySCF): energy 1.5e-13, gradient max diff 4.57e-11, Hessian max diff 7.91e-10 (17117e33's entry: 8.0e-14 / 4.58e-11 / 7.90e-10). Alternating the two builds twice in this job: 2c97d382 1.10e-13 / 4.57e-11 / 7.90e-10 and 6.35e-14 / 4.57e-11 / 7.90e-10; 17117e33 1.38e-13 / 4.57e-11 / 7.90e-10 and 8.24e-14 / 4.58e-11 / 7.90e-10. The last-digit spread is run-to-run (SCF), the same on both builds.
- Matrices (Na2 of the test and the 2.5 A Na8 cube, vs CPU `ECPscalar_ipnuc_sph`, `ECPscalar_ipipnuc`, `ECPscalar_ipnucip`, norm of the difference): Na2 7.52e-12 / 5.87e-11 / 3.50e-11, Na8 7.25e-10 / 5.76e-09 / 3.88e-09 for ip / ipipv / ipvip, the 17117e33 values to the digit.
- **Low-memory kernels forced** (scratch worktree outside the checkout at 2c97d382's tree with `|| getenv("ECP_FORCE_LOWMEM")` on the three refusal conditions, built the same way): `AMD_LOG_LEVEL=4` `ShaderName` counts with the switch 148 `type2_cart_ip1_lowmem`, 180 `_ipipv_lowmem`, 180 `_ipvip_lowmem` and no general kernel; without it 147+1, 177+3, 179+1 as on 17117e33 (the head build gives the same 147+1, 177+3, 179+1). Forced vs default: **max |difference| = 0** for ip, ipipv and ipvip on Na2 and Na8, so the `<1>` instantiation's results are bit-identical to the general kernels'.

### Checks
`python3 utils/jargon.py --port gpu4pyscf`: clean. `utils/prose.py` on the commit body: clean. No HIP, ROCm or AMD name in the added lines, so no `[ROCm]` prefix (the `(void)` casts are on the CUDA spellings and harmless under nvcc; the template change is for the CUDA path). Fork `git status --porcelain -uno`: clean. Pushed `hip-ecp-gshell` 17117e33..2c97d382 (plain push); `moat-port` untouched at ae9c4105. `advance-head gpu4pyscf 2c97d382...`. `classify gpu4pyscf 17117e33 2c97d382`: mixed, arch_independent False (token counts differ in all four files). No JIT extension builds.

### Owed
- nvcc check at 2c97d382 (separate job): whether every pre-existing kernel's PTX now equals master's (the 2026-12-14 scratch test of the same two-line change said yes after normalizing the callee name `type2_facs_omegaEPdiiS0_` -> `type2_facs_omegaILi0EEEvPdiiS1_`), and the final wording of the PR draft's "nothing changes" sentence.
- Review of 17117e33..2c97d382, then this platform's validation (this job), linux-gfx1100 (separate job).

## Review 2026-12-15 (reviewer, linux-gfx90a, fork hip-ecp-gshell @ 2c97d382; delta from reviewed 17117e33) -- REVIEW PASSED

Requested by jeff: review 17117e33..2c97d382 with the pr-review skill (CUDA path unchanged, template instantiation correct on both compilers, commit message). Lock taken (`ported -> reviewing`, linux-gfx90a, same job as the porter round above; the porter's lock was released by `ported` first). Delta: 4 files +14/-14 in gpu4pyscf/lib/ecp, read in full with the surrounding unchanged code (`type2_cart_kernel`, `type2_cart_kernel_lowmem`, `type2_launch_lowmem`, the three refusal branches, the compile-time overload at ecp_type2.cuh:121, and ecp_type2.cu:212-213, the other TU that calls the runtime-LI function). Done inline, no child agents (a 28-line delta). No findings.

Checks that hold (evidence):
- **Overload resolution.** Existing calls `type2_facs_omega(omega, LI, LC, r)` use the default `<0>`; `type2_facs_omega<1>(omega, LI, LC, r)` cannot bind the compile-time overload `template <int LI, int LC> type2_facs_omega(double*, double*)` (two parameters, and `LC` not deducible). The function is `static`, so each TU (ecp_type2.cu, ecp_type2_ip.cu, ecp_type2_ipip.cu) has its own internal copies, as before. `template <...> __device__ static` is already upstream's spelling (multigrid/eval_rho.cu:25, cart2xyz.cu:77).
- **HIP (clang, gfx90a), from the device ISA of libgecp.so in this job's master d8f67019, 17117e33 and 2c97d382 builds** (code objects cut out with `utils/codeobj_diff.py`'s extractor, per-function `llvm-objdump -d`, 6+ hex-digit constants normalized): master's three clones of `type2_facs_omega` (`_ZL16type2_facs_omegaPdiiS_`, `.66`, `.82`, 15272 lines each) equal head's `type2_facs_omega<0>` clones line for line; head adds `type2_facs_omega<1>` (identical ISA to `<0>`: on HIP both store through flat pointers, as base already did, which the nvcc entry noted). Every other master function in libgecp is present in head and differs only in PC-relative call/relocation constants (`s_add_u32 s4/s8/s20, ..., <offset>`), a layout-dependent `s_mov_b32 s15, <n>` in the two `*_ip1_general` kernels, and one trailing padding line in `type2_cart_ipvip`; the same holds for `type1_cart_ip1_general`, which no commit touched, so these are code-object layout, not codegen. So on HIP the existing kernels are unchanged against master, at 17117e33 and at 2c97d382 alike.
- **CUDA (nvcc).** Not compiled here (no CUDA toolkit on this host). The device-code part of 2c97d382 is exactly the two-line change the 2026-12-14 nvcc check compiled in its scratch copy (PTX of every pre-existing kernel equal to base after normalizing the callee name, `<0>` back to `st.shared.f64`); the `(void)` casts are host code and cannot change PTX. Confirmation at 2c97d382 is the owed nvcc job, which also settles the PR draft's "nothing changes" wording.
- **SYCL spelling.** The shim defines `cudaMalloc`/`cudaFree` as `void` functions and `cudaGetDevice`, `cudaGetDeviceProperties`, `cudaStreamSynchronize`, `cudaGetLastError` as value-returning; `(void)` on either is valid C++. `__device__` expands to `GPU4PYSCF_DEVICE_ATTR` (empty by default), so `template <int = 0> __device__ static` stays well-formed. icpx not run (none available), as in the 2026-12-10 entries.
- **Warnings.** The porter's per-TU comparison (clean rebuilds with `MAKEFLAGS=-Otarget`): head's 859 warning lines identical to master's; 17117e33's extra 56 are gone. The `(void)` casts silence a `nodiscard` result without changing behavior; the `cudaMalloc` failure stays caught by `work == NULL` as before.
- **Wavefront / fault classes.** Nothing in the delta depends on wavefront width, memory lifetime or launch shape.
- **Commit hygiene.** Title 69 chars; no `[ROCm]` (added lines name no HIP/ROCm/AMD target; the device change is for the CUDA path); body gives the cause and change, "Authored with Claude.", fenced Test Plan of commands run in this job; no Co-Authored-By or noreply; ASCII. `python3 utils/jargon.py --port gpu4pyscf`: clean. Test Plan shows the pytest commands without the job's own `-p no:cacheprovider`/`--junitxml`/`timeout` wrappers, the same convention as 17117e33's message.

Note for whoever prepares the PR: the branch is now two commits; the body's claim about unchanged CUDA kernels should quote the nvcc result at 2c97d382.

## CUDA compile check 2026-12-15 (nvcc 12.8): hip-ecp-gshell 2c97d382

Requested by jeff: repeat the 2026-12-14 nvcc check at the new head, against upstream master d8f67019, and confirm the goal of 2c97d382 (the three existing kernels `type2_cart_ip1_general`, `type2_cart_ipipv`, `type2_cart_ipvip` compile as on master). Fleet job on the mi355 host, no NVIDIA GPU, so compile and link only. Waited for the porter and review first (record showed head = reviewed = 2c97d382, review-passed, at 19:49Z). Nothing pushed to the fork, no gh writes.

**Toolchain and trees.** As 2026-12-14: nvcc 12.8.93 (`/usr/local/cuda-12.8`), gcc 13.3.0, cmake 3.31.6; `cuda_nvdisasm` 12.8.90 from NVIDIA's redist (sha256 checked against redistrib_12.8.1.json) unpacked into the job's agent_space for `cuobjdump -sass`. Fresh `git archive` exports of d8f67019 and 2c97d382 (fork tip checked by `git ls-remote` = 2c97d382), each built with the README "Direct CMake Builds" route in its own build dir:
```
cmake -S <tree>/gpu4pyscf/lib -B <bdir> -DCUDA_ARCHITECTURES="80-real;90-real" -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda-12.8 -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build <bdir> -j 32 -- VERBOSE=1
```
**Compile and link: pass.** Both exit 0, the same 11 libraries plus libxc.so.15. `compile_commands.json`: 119 entries each, all identical after normalizing the tree and build paths. Warnings: every `warning`/`error` line of both logs, paths normalized, `sort | uniq -c`: 162 distinct lines each, identical; none in an ECP TU. libgecp exports: 74 base, 80 head, none removed (the 3 `_lowmem` kernels and their stubs added).

**PTX** (`nvcc -ptx` with the recorded command of ecp_type2_ip.cu and ecp_type2_ipip.cu, `-arch=sm_80` and `-arch=sm_90`; per function, with the per-TU `_INTERNAL_<hash>` prefix, local-depot, callseq, label numbering and comments normalized, and `type2_facs_omegaILi0EEEvPdiiS1_` renamed to master's `type2_facs_omegaEPdiiS0_`):
- **Every `.entry` of master is identical in head**, in both TUs at both arches: 16 of 17 functions in ecp_type2_ip.cu (all 16 kernels, including `type2_cart_ip1_general`, and `__internal_accurate_pow`), 3 of 4 in ecp_type2_ipip.cu (`type2_cart_ipipv`, `type2_cart_ipvip`, `__internal_accurate_pow`).
- **The one that differs is the callee all three general kernels call: `type2_facs_omega<0>` is not identical to master's `type2_facs_omega`.** Its stores are back in shared memory (407 `st.shared` = 396 f64 + 11 u64, as master; the 17117e33 generic `st` are gone), but the body is optimized differently: 73403 vs 73498 lines, local stores 1004 vs 1023 (`st.local.f64` 931 vs 948, `st.local.u64` 73 vs 75), `mul.f64` 4406 vs 4408, `add.s32` 8543 vs 8614, `setp.eq.s32` 686 vs 690, `bra` 4801 vs 4803; one 120-byte local slot (`add.u64 %rd, %SPL, 120`) is gone and a block of about 220 FP instructions is scheduled at a different place. Same counts at sm_80 and sm_90 and in both TUs. `type2_facs_omega<1>` (low-memory only): 407 `st.global`, 1004 local.
- **Cause, by experiment.** master plus only the `template <int = 0>` line: all PTX identical to master (17/17, 4/4). That tree plus one dummy kernel in ecp_type2_ipip.cu calling `type2_facs_omega<1>(w + blockIdx.x*4096, LI, LC, r)`: `<0>` becomes byte-identical to 2c97d382's `<0>`. So any `<1>` instantiation in the same TU changes how NVVM optimizes `<0>` (both instantiate the same internal helpers, `type2_ang_nuc_l<l>` and friends); the template parameter alone does not separate them. The 2026-12-14 scratch test of this two-line change compared the kernel entries only; its own SASS note (ip1_general stack 1808 B vs master 1968 B) was this effect.

**SASS** (`cuobjdump -sass libgecp.so`, per function, encodings and addresses stripped): 108 functions in master, 114 in head (+3 `_lowmem` x 2 arches); 102 identical, **6 differ: `type2_cart_ip1_general`, `type2_cart_ipipv`, `type2_cart_ipvip` at sm_80 and sm_90** (cuobjdump lists the non-inlined callee inside each kernel). Store instructions by address space (STS shared, STG global, ST generic, STL local), master -> head:

| kernel | arch | instr | STS | STG | ST | STL | stack (B) | spill st/ld (B) |
|---|---|---|---|---|---|---|---|---|
| type2_cart_ip1_general | sm_80 | 77888 -> 77768 | 544 = | 0 = | 0 = | 2157 -> 2119 | 1968 -> 1808 | 88/224 = |
| type2_cart_ipipv | sm_80 | 83688 -> 83504 | 615 = | 0 = | 0 = | 2571 -> 2533 | 2048 -> 1904 | 132/260 = |
| type2_cart_ipvip | sm_80 | 87792 -> 87608 | 683 = | 0 = | 0 = | 2760 -> 2722 | 2064 -> 1920 | 144/296 = |
| type2_cart_ip1_general | sm_90 | 83888 -> 83992 | 544 = | 0 = | 0 = | 2234 -> 2178 | 2960 -> 2800 | 128/272 = |
| type2_cart_ipipv | sm_90 | 88640 -> 89280 | 615 = | 0 = | 0 = | 2671 -> 2613 | 3440 -> 3216 | 204/552 = |
| type2_cart_ipvip | sm_90 | 92248 -> 92952 | 683 = | 0 = | 0 = | 2855 -> 2808 | 3552 -> 3360 | 232/652 = |

ATOMS/RED counts equal. (At 17117e33 these kernels had generic `ST` for omega; that is fixed.) New kernels at 2c97d382: `type2_cart_ip1_lowmem` sm_80 STG 407 / STS 137 / STL 2072, sm_90 STG 407 / STS 137 / STL 2162; `_ipipv_lowmem` sm_80 STG 407 / STS 208 / STL 2574, sm_90 407 / 208 / 2680; `_ipvip_lowmem` sm_80 407 / 276 / 2717, sm_90 407 / 276 / 2841.

**Verdict.** CUDA compile and link pass at 2c97d382 (sm_80, sm_90), compile commands and warnings identical to master. The commit's goal holds in part: the general kernels store omega to shared memory again and their own PTX entries equal master's, but **their device code is not identical to master's**: the shared callee `type2_facs_omega<0>` is optimized differently (19 fewer local stores, 120 B smaller frame), so SASS of all three kernels differs at both arches (stack 144 to 224 B smaller, 38 to 58 fewer STL, instruction count -184 to +704). No change of address space or arithmetic class; performance effect unmeasured (no NVIDIA GPU). The 2c97d382 commit message ("the general kernels compile as before") and the PR draft's "nothing changes" sentence are not accurate for nvcc as they stand.

**Minimal fix suggestion (prototype compiled here, not pushed).** Give the low-memory kernels their own translation unit, so nothing in ecp_type2_ip.cu or ecp_type2_ipip.cu instantiates a second copy of the omega code. Prototype from 2c97d382's tree (script-generated: new file of 279 lines, mostly the moved kernels and the license header; -201/+28 lines in the existing files): new `gpu4pyscf/lib/ecp/ecp_type2_lowmem.cu` (same license header and 11 includes as ecp_type2_ip.cu) holding the three `_lowmem` `__global__` kernels moved verbatim from ecp_type2_ip.cu and ecp_type2_ipip.cu, plus three host functions `int type2_launch_ip1_lowmem(...)`, `type2_launch_ipipv_lowmem(...)`, `type2_launch_ipvip_lowmem(...)` with `type2_launch_lowmem`'s parameter list, each `return type2_launch_lowmem<type2_cart_*_lowmem>(...)`; their declarations at the end of ecp_type2_ip.cuh; the three fallback branches call `type2_launch_*_lowmem(__func__, ...)` instead of `type2_launch_lowmem<type2_cart_*_lowmem>(__func__, ...)`; `ecp_type2_lowmem.cu` added to `add_library(gecp ...)` in ecp/CMakeLists.txt. The `template <int = 0>`/`<1>` change can stay or go (the omega function is `static`, so the new TU has its own copy either way). Result with nvcc 12.8, same build procedure: exit 0, 11 libraries, warnings identical to master; **PTX of ecp_type2_ip.cu and ecp_type2_ipip.cu identical to master function for function (17/17, 4/4, sm_80 and sm_90; `<0>` has master's 1023 local / 407 shared stores), and SASS of all 108 pre-existing libgecp functions identical to master's**; the low-memory kernels keep 407 STG each (sm_80 STL 2109 / 2615 / 2759 for ip1 / ipipv / ipvip; their SASS differs slightly from 2c97d382's, a different TU). Not checked: the HIP build of the prototype (a porter round would rebuild and rerun the ECP tests, and the compile commands then gain one TU, so the "compile commands match master" check becomes "match master plus ecp_type2_lowmem.cu"). Whether to take it, or to accept the callee difference and correct the wording, is jeff's call.

## Validation 2026-12-15 (linux-gfx1100, validator): hip-ecp-gshell 2c97d382 -- COMPLETED

Requested by jeff: wave32 evidence at the new head after the porter round and review above. Fleet job. Waited for the porter and review first, polling `git fetch` plus `moatlib.py show gpu4pyscf` every 5 minutes from 18:57Z: porting from 19:07Z, fork tip 2c97d382 at 19:44Z, reviewing at 19:49Z, head = reviewed = 2c97d382 at review-passed by 19:54Z. orient then dispatched validator, linux-gfx1100 `revalidate`; `classify gpu4pyscf 17117e33 2c97d382`: mixed, arch_independent False, so a full run.

**Card.** No pin from the dispatcher. AMD Radeon Pro W7800 48GB, `gcnArchName` b'gfx1100'. HIP's device order on this host is not amd-smi's: HIP 0 = bus 0x43 (amd-smi GPU 2), HIP 1 = 0x46, HIP 2 = 0x23, HIP 3 = 0x26. The 2026-12-14 run used `HIP_VISIBLE_DEVICES=0`; this time amd-smi GPU 2 (bus 0x43) held another container's process (241 MB VRAM), found after a first ECP/NaH run there, so everything below was run (ECP and NaH again) on `HIP_VISIBLE_DEVICES=1` (bus 0x46, idle). Same card model. Every GPU run under `ulimit -c 0`, one GPU process of this job at a time, CuPy liveness check before every file. No hang, no timeout, no wedge.

**Environment.** As the 2026-12-14 entry: TheRock ROCm 10.1.0 SDK from the image (`ROCM_PATH=HIP_PATH=<sdk>`, `LD_LIBRARY_PATH=<sdk>/lib`), `OMP_NUM_THREADS=2`, new job venv `$FLEET_VENV/g4p` (`/usr/bin/python3.11 -m venv`) installed from the 2026-12-14 job venv's `pip freeze` (numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, h5py 3.16.0, MCFun 0.2.6, pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0, cmake 3.31.6).

**Clone.** Worktree from `moatlib.py worktree gpu4pyscf`; fresh `git clone -b hip-ecp-gshell https://github.com/AMD-Ecosystem/gpu4pyscf projects/gpu4pyscf/src`, `protect-fork gpu4pyscf` installed, `git rev-parse HEAD` = 2c97d38225eba032fbb0eda3d4abe93baad933c3 = head_sha = reviewed_sha.

**Build** (`utils/timeit.sh gpu4pyscf compile`, 101 s, exit 0), master's README procedure, no prior build dir:
```
GPU4PYSCF_BACKEND=hip HIP_ARCHITECTURES=gfx1100 CMAKE_BUILD_ARGS='--parallel 16 --verbose' python setup.py build_py
```
11 libraries; 114 lines with `--offload-arch=gfx1100` and no other arch; `-mllvm -disable-machine-licm` on the same 114. Warnings in the build log: 865 `warning:` lines (678 `-Wunused-value`, none in an ecp file) against 919 (732, 54 of them in ecp) in the 2026-12-14 17117e33 log on this host, so the commit's `(void)` casts remove exactly the ecp warnings on gfx1100 as well.

**ECP.** `python -m pytest gpu4pyscf/gto/tests/test_ecp.py -p no:xdist -p no:cacheprovider -v`: **9 passed, 0 skipped** (same as 17117e33). NaH end to end (the 2026-12-14 script: Na 0 0 0, H 0 0 1.9 A; Na with test_ecp.py's `cu1_basis` and G-projector ECP, H cc-pvdz; RHF conv_tol 1e-12; GPU vs CPU PySCF): energy 6.2e-15, gradient max diff 4.57e-11 (max |g| 0.046), Hessian max diff 7.91e-10 (max |h| 0.013); 17117e33 on this platform: 2.7e-13 / 4.56e-11 / 7.91e-10.

**Tests** (`utils/timeit.sh gpu4pyscf test`), the 2026-12-14 selection: all 258 `gpu4pyscf/**/tests/test_*.py`, one pytest process per file, serially, in one detached runner:
```
timeout -k 30 1800 python -m pytest <file> -p no:xdist -p no:cacheprovider -q -rfE -m 'not slow and not benchmark and not special' -k 'not _high_cost' --junitxml=<per-file>
```
1 h 40 min wall, per-file times add to 5859 s; 227 files rc 0, 17 rc 1, 14 rc 5 (all deselected), none timed out.

**Result: 2258 passed / 33 failed / 105 skipped / 0 errors over 2396 tests**, the same totals as 17117e33 on this platform (2026-12-14). Compared per file and per test against the 2026-12-14 junit files: **no difference in any of the 258 files; every test has the same outcome.** The 33 failures are the 2026-12-14 set by name (df test_j_energy_per_atom; pbc/df test_ft_ao_strain_deriv; multigrid_v3 test_scf_2d_against_fft; pbc gks x5; pbc grad rsh x4, slabdipole x2, slabgate x1; gdm x2; ghf x4; get_rho_*_built x4; pbc soscf x5; pbc x2c test_to_cpu; tdscf test_rtddft_ris_diffuse and test_krylov_eigenvalue), all classified in the 2026-12-09 entry; none involves ECP.

**Gates.** CUDA compile: run at this head on the mi355 host (the 2026-12-15 nvcc entry above; compile and link pass; its finding about the commit wording is jeff's call and not a gfx1100 question). `python3 utils/jargon.py --port gpu4pyscf` (local `master` fast-forwarded to the fork's 9cb99738): clean. Documentation: the build is unchanged and master's README "Building for AMD GPUs (ROCm)" section is the procedure used. Integrity: `git -C projects/gpu4pyscf/src status --porcelain` shows only untracked `from_h5.xyz` (test output).

**Verdict:** completed at 2c97d382 on linux-gfx1100. This satisfies the wave32 gate at the head; outcomes are per test identical to 17117e33 on this card. At the time of recording linux-gfx90a's record still reads validated 17117e33 (the porter round's gfx90a tests at 2c97d382 are not a recorded validation), so the wave64 gate at 2c97d382 waits on that platform.
## Validation 2026-12-15 (linux-gfx90a, validator): hip-ecp-gshell 2c97d382 -- COMPLETED

Requested by jeff: the notes' GPU test set on the pinned GPU at the new head, compared per test against the 17117e33 run of 2026-12-11. Same fleet job, card and environment as the porter entry above (MI250X GCD, `HIP_VISIBLE_DEVICES=1`, TheRock ROCm 10.1.0, `$FLEET_VENV/g4p`), every GPU run under `ulimit -c 0`, one GPU process at a time, no hang, no reset. Clone at 2c97d38225eba032fbb0eda3d4abe93baad933c3 = head_sha = reviewed_sha, built with the README procedure (porter entry); the tests ran on that build, tree unchanged since.

**Tests.** All 258 `gpu4pyscf/**/tests/test_*.py`, one pytest process per file, serially, `timeout -k 30 1800 python -m pytest <file> -p no:xdist -p no:cacheprovider -q -rfE -m 'not slow and not benchmark and not special' -k 'not _high_cost' --junitxml=<out>`, under `utils/timeit.sh gpu4pyscf test`. The 8 ECP files are the porter's run at this commit and build (reused); the other 250 ran after review-passed. The runner is resumable per file: the harness stopped its first invocation at its 2 h background limit after 191 files, and the remaining 67 ran in bounded foreground chunks of the same runner (the file in flight when stopped had written no junit and was rerun from the start). Per-file wall times add to 9530 s; no file timed out; 223 files rc 0, 21 rc 1, 14 rc 5 (all deselected).

**Result: 2255 passed / 36 failed / 105 skipped / 0 errors over 2396 tests, the same as 17117e33 on this platform (2255/36/105/0), and the same outcome for every one of the 2396 tests** (per-test junit comparison against the 2026-12-11 files, with its MCFun reruns), after one rerun:
- The full run had 2253/38: `df/test_df_tdrhf_grad.py::test_grad_tdhf_singlet_numerical` and `df/test_df_tdrks_nac_batch.py::test_df_nac_grad_tddft_singlet_b3lyp` failed with `assert dm_batch_size > 0` (gpu4pyscf/df/df_jk.py:563, where the batch is sized from `get_avail_mem()`), i.e. almost no free device memory at that moment; those two files also took 74 s and 201 s against 19 s and 57 s at 17117e33. `amd-smi process` during the run showed processes from outside this container on the host's cards (card 2 at that check, card 1 earlier, where this job also runs); I could not attribute them, so the cause is recorded as transient device-memory pressure, not proven. Nothing in the delta touches df or TDDFT, and neither test uses ECP. Rerun of the two whole files alone (same command, card 1 with 63.9 of 64.0 GiB free): test_df_tdrhf_grad 8 passed / 1 failed (`test_j_energy_per_atom` 2.18e-12 vs 2e-12, the known failure), test_df_tdrks_nac_batch 12 passed; per test identical to 17117e33. The rerun junit replaces the first.
- The 36 failures are the 17117e33/ae9c4105 set by name and value (d-aug-cc-pvdz missing x3, df test_j_energy_per_atom 2.18e-12, pbc/df test_ft_ao_strain_deriv 3.046e-8, gdm 2.749e-9 / 2.497e-8, the pbc gks, ghf, rsh_grad, slab, get_rho, soscf and x2c cases, tdscf x2, mp multi-GPU, multigrid_v3). None involves ECP.

**ECP at this head** (porter entry): test_ecp.py 9/0/0; the variant runs exactly the five over-limit cases; forced everywhere it is bit-identical to the general kernels; NaH RHF energy / gradient / Hessian vs CPU 1.5e-13 / 4.57e-11 / 7.91e-10; HIP warnings identical to master.

**Gates.** CUDA compile: not run here (no CUDA toolkit on this host); owed at 2c97d382 (separate nvcc job). `python3 utils/jargon.py --port gpu4pyscf`: clean. Documentation: build unchanged, master's README "Building for AMD GPUs (ROCm)" is the procedure used. Integrity: `git -C projects/gpu4pyscf/src status --porcelain` shows only untracked `from_h5.xyz` (test output).

**Other platforms.** `classify gpu4pyscf 17117e33 2c97d382`: mixed, arch_independent False, so `carry-forward ... source-class` is not accepted and nothing was carried; a `binary-equiv` carry would need `--host-checked` over a mixed delta, which is not the tool accepting it on its own. Owed at 2c97d382: **linux-gfx1100** (validated 17117e33; separate job), **linux-gfx942** and **linux-gfx1201** (validated ae9c4105 only), and the **nvcc check**. Windows gates as recorded (waiver; blocked platforms).

**Verdict:** completed at 2c97d382 on linux-gfx90a.

**Correction, same day, after reading the two entries other jobs recorded meanwhile (nvcc 2026-12-15 and linux-gfx1100 2026-12-15 above).** They were not "owed" when this entry was written: linux-gfx1100 completed at 2c97d382 (per test identical to 17117e33) and the nvcc compile ran at 2c97d382 (pass). Still owed at 2c97d382: linux-gfx942 and linux-gfx1201. The nvcc entry's finding stands against this round's work, for jeff:
- jeff's goal of 2026-12-15 (upstream's existing CUDA g-shell ECP kernels compile exactly as on master) is **not met** at 2c97d382: the three general kernels' PTX entries equal master's and their omega stores are shared again, but `type2_facs_omega<0>` itself is optimized differently whenever a `<1>` instantiation is in the same TU, so their SASS differs from master's at sm_80 and sm_90. The template parameter alone does not separate the instantiations (nvcc entry's experiment). On HIP (gfx90a, review entry above) the existing kernels are unchanged against master.
- 2c97d382's commit message says "so the general kernels compile as before"; for nvcc that is wrong. Found by the nvcc check after this job's review passed; the review entry's reliance on the 2026-12-14 scratch PTX test (which compared kernel entries only) missed it. If the separate-TU fix is taken, its commit should state the result, and the PR (squashed or not) must not carry the "compile as before" sentence.
- Next step if jeff takes it: the nvcc entry's prototype (move the three `_lowmem` kernels and thin launch wrappers into a new `ecp_type2_lowmem.cu`), as a new porter round with HIP rebuild, these tests, and another nvcc PTX/SASS check. Not started here: it is a design change beyond the round jeff specified.

## Porter 2026-12-16 (porter, linux-gfx90a MI250X GCD, fork hip-ecp-gshell 2c97d382 -> d49852bc, pushed) -- low-memory kernels in their own translation unit

Requested by jeff (ruling 2026-12-16): the follow-up PR must leave every existing CUDA kernel in the ECP library compiling to SASS identical to master d8f67019; implement the 2026-12-15 nvcc entry's separate-translation-unit prototype as one new commit on 2c97d382. Fleet job on the MI200 host, AMD Instinct MI250X GCD (`gcnArchName` b'gfx90a:sramecc+:xnack-', `shm_size` 64512). No pin from the dispatcher; all four cards idle by `amd-smi process`, so `HIP_VISIBLE_DEVICES=1` (the card of the earlier rounds). Every GPU run under `ulimit -c 0`, one GPU process at a time. Record: `set-state gpu4pyscf linux-gfx90a porting --agent porter` from review-passed (lock taken), worktree from `moatlib.py worktree gpu4pyscf`, fresh clone of `hip-ecp-gshell` (2c97d382), `protect-fork` installed, local `master` = d8f67019.

**Environment.** As the 2026-12-15 entry: TheRock ROCm 10.1.0 SDK from the image (`ROCM_PATH=HIP_PATH=<sdk>`, `LD_LIBRARY_PATH=<sdk>/lib`), `OMP_NUM_THREADS=2`, new job venv `$FLEET_VENV/g4p` (`/usr/bin/python3.11 -m venv`) installed from the 2026-12-15 job venv's `pip freeze` (numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, h5py 3.16.0, MCFun 0.2.6, pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0, cmake 3.31.6).

### Commit d49852bc `Move the low-memory ECP kernels into their own translation unit` (63 chars, no prefix)
7 files against 2c97d382, +511/-425; against master d8f67019 the branch is now 6 files, +523/-12 (ecp_type2.cuh and ecp_type2_ip.cuh back to master's bytes).
- **New gpu4pyscf/lib/ecp/ecp_type2_lowmem.cu** (481 lines): master's license header and the include list of ecp_type2_ip.cu without ecp_type2_ip.cuh (nothing from it is used); then, moved verbatim from 2c97d382 (checked by script: every line of the new file except the launchers below occurs in 2c97d382's ecp_type2_ip.cuh/.cu or ecp_type2_ipip.cu), the comment block and `type2_omega_size`, `type2_lowmem_smem_size`, `type2_lowmem_work_size`, `type2_cart_kernel_lowmem` (calling plain `type2_facs_omega`, the `<1>` removed), the kernels `type2_cart_ip1_lowmem`, `type2_cart_ipipv_lowmem`, `type2_cart_ipvip_lowmem`, and `template <auto kernel> static int type2_launch_lowmem`. New: `constexpr int NF1_MAX/NF0_MAX` (the same expressions as the locals of master's ipipv/ipvip launchers) and three host launchers `ECP_type2_ip_cart_lowmem`, `ECP_type2_ipipv_cart_lowmem`, `ECP_type2_ipvip_cart_lowmem` with the signature of every other `ECP_*_cart` launcher, each one `return type2_launch_lowmem<kernel>(__func__, ...)` with 2c97d382's size arguments.
- **Naming and placement follow upstream's convention**: ecp_launchers.h (#1084) declares the host launchers "one per kernel family ... defined in the translation unit of its kernels"; the three declarations are appended there under a two-line comment saying they are the fallbacks of the three `ECP_type2_*_cart` launchers. `ecp_type2_lowmem.cu` is added to `add_library(gecp ...)` after ecp_type2_ipip.cu (the only build list; SYCL and HIP use the same CMake target).
- **ecp_type2_ip.cu, ecp_type2_ipip.cu**: the low-memory kernels removed; the three refusal branches keep the comment and `(void)cudaGetLastError();` and now `return ECP_type2_*_cart_lowmem(gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env, li, lj, lc, stream);`. Against master these two files differ only in those branches (+4/-2 and +8/-4).
- **`template <int = 0>` reverted** (ecp_type2.cuh is master's): nothing in ecp_type2_ip.cu or ecp_type2_ipip.cu instantiates a second copy, and the new TU has its own copy of the `static` function.
- **`(void)` casts kept where needed, checked**: the five in `type2_launch_lowmem` (`cudaGetDevice`, `cudaGetDeviceProperties`, `cudaMalloc`, `cudaStreamSynchronize`, `cudaFree`): the new TU compiled with its recorded HIP command and the casts removed gives 5 distinct `-Wunused-value` (`nodiscard` `hipError_t`) warnings, 8 times each; with them, none. The three `(void)cudaGetLastError();` in the refusal branches are the 2c97d382 sites that warned at 17117e33, unchanged.

### HIP build and warnings
Both trees built clean side by side from fresh build dirs, README procedure with grouped output so warnings stay per TU:
```
MAKEFLAGS=-Otarget GPU4PYSCF_BACKEND=hip HIP_ARCHITECTURES=gfx90a CMAKE_BUILD_ARGS='--parallel 48 --verbose' python setup.py build_py
```
Both exit 0, 11 libraries; master 114 compile lines with `--offload-arch=gfx90a`, head 115 (+ ecp_type2_lowmem.cu). Every `warning:`/`error:` line, tree path normalized, sorted: **master 859 lines (363 distinct), head 859, `diff` identical**; none in any ecp file.

### HIP device code (gfx90a), master vs d49852bc, for the record
libgecp.so device ISA per function (code objects extracted with `utils/codeobj_diff.py`'s `_device_isa`, `llvm-objdump -d`, addresses and hex constants normalized): head has 119 functions, master 105, none removed; the 14 new ones are the low-memory kernels, `type2_cart_kernel_lowmem<...>` x5 and the new TU's own clones of `type2_facs_omega`, `type2_ang`, `type2_ang_nuc_l<7..10>`. **95 of master's 105 are identical; 10 differ, unlike 2c97d382** (where the 2026-12-15 review found layout-only differences): `type1_cart_kernel<1,0>` and `<0,0>` (register/stack allocation: 659 and 732 changed lines, `buffer_load/store_dword` scratch offsets, `s_waitcnt`), the five `type2_cart_kernel<...>` instantiations (24 to 26 changed lines: one `s_mul_i32`/`s_mul_hi_i32` pair becomes an `s_lshl_b64`, a `v_writelane` pair), and layout-only `s_mov_b32 s15, <n>` in `type1_cart_ip1_general`/`type2_cart_ip1_general` and a padding line in `type2_cart_ipvip`. In none of them does any fp64 opcode count change. Cause: the HIP build is relocatable device code (`-fgpu-rdc`, device link `--hip-link`; lib/CMakeLists.txt), so all of libgecp's device code is optimized together at link time and a new translation unit perturbs whole-program decisions, here for `type1_cart_kernel`, which no commit touches. This is inherent to adding a TU under `-fgpu-rdc` and not something the CUDA goal asks about; the results below show it is numerically invisible. Bitwise check of the general paths, master vs head (molecule master can run: I, Ag, H, Cu, def2-tzvp with def2 ECPs, cart): `get_ecp_ip`, `get_ecp_ipip` ipipv and ipvip max |master - head| = 0; `get_ecp` 4.4e-16 at max |value| 199, the same as head vs a second head run (2.2e-16, atomic accumulation order).

### Results (gfx90a), against 2c97d382 on the same card
- `python -m pytest gpu4pyscf/gto/tests/test_ecp.py -p no:xdist -p no:cacheprovider -v`: **9 passed** (same).
- The 8 ECP-touching files (test_rhf_grad, test_uhf_grad, test_tduks_grad, test_tdrhf_grad, test_tdrks_grad, test_rhf_hessian, df test_df_rks_hessian, test_ecp), one process per file, upstream CI selection (`timeout -k 30 1800 python -m pytest <file> -p no:xdist -p no:cacheprovider -q -rfE -m 'not slow and not benchmark and not special' -k 'not _high_cost' --junitxml=...`, under `utils/timeit.sh gpu4pyscf test`): **50/0/0/0**, per test identical to these files at 2c97d382 (2026-12-15 junit).
- NaH end to end (the 2026-12-10 script): energy 2.6e-13, gradient max diff 4.57e-11, Hessian max diff 7.90e-10 (2c97d382: 1.5e-13 / 4.57e-11 / 7.91e-10; the last digit is SCF run-to-run, see the 2026-12-15 entry).
- Which kernel runs (`AMD_LOG_LEVEL=4` `ShaderName` counts, Na2 of the test): 147 `type2_cart_ip1_general` + 1 `_lowmem`, 177 `type2_cart_ipipv` + 3, 179 `type2_cart_ipvip` + 1, as at 17117e33 and 2c97d382.
- **Forced low-memory path** (scratch copy of d49852bc's tree outside the checkout with `|| getenv("ECP_FORCE_LOWMEM")` on the three refusal conditions, built the same way): with the variable 148 / 180 / 180 launches, all `_lowmem`; unset, 147+1 / 177+3 / 179+1. Forced vs default, Na2 and the 2.5 A Na8 cube: **max |difference| = 0** for ip, ipipv and ipvip; vs CPU PySCF Na2 7.52e-12 / 5.87e-11 / 3.50e-11, Na8 7.25e-10 / 5.76e-09 / 3.88e-09, the 2c97d382 values to the digit. (Trap for whoever repeats this: `ECP_FORCE_LOWMEM=` set to the empty string also forces, since getenv returns "".)

### Checks
`python3 utils/jargon.py --port gpu4pyscf`: clean. `utils/prose.py` and `jargon.py -` on the commit message: clean. No HIP, ROCm or AMD name in the added lines, so no `[ROCm]` prefix. Fork `git status --porcelain -uno`: clean. Pushed `hip-ecp-gshell` 2c97d382..d49852bc (plain push); `moat-port` untouched at ae9c4105. `advance-head gpu4pyscf d49852bc...`. `classify gpu4pyscf 2c97d382 d49852bc`: mixed, arch_independent False. No JIT extension builds. PR draft above rewritten; squashed-commit draft added under it.

### Owed
- nvcc check at d49852bc (separate job): PTX and SASS of every pre-existing libgecp function against master d8f67019 (the 2026-12-15 prototype's result was all identical), compile commands now master plus `ecp_type2_lowmem.cu`; it decides whether the PR draft may add the one sentence about unchanged CUDA kernels.
- Review of 2c97d382..d49852bc and of the branch against d8f67019, this platform's validation (this job), linux-gfx1100 (separate job).

## Review 2026-12-16 (reviewer, linux-gfx90a, fork hip-ecp-gshell @ d49852bc; delta from reviewed 2c97d382, and the branch against master d8f67019) -- REVIEW PASSED

Requested by jeff: review 2c97d382..d49852bc and the whole branch against d8f67019 with the pr-review skill (CUDA path, build-file change on both compilers, file conventions, commit message), with no CUDA codegen claim from a source read. Lock: porter's released by `ported`, then `ported -> reviewing` (same job as the porter round above). Done inline, no child agents: the delta is a move (checked by script, porter entry) plus 3 thin launchers, 3 call sites, 3 declarations and one CMake line; each item below re-read against the code. No findings.

Checks that hold (evidence):
- **Move is verbatim.** Every line of ecp_type2_lowmem.cu except the two `constexpr` lines and the three launchers occurs in 2c97d382's ecp_type2_ip.cuh/.cu or ecp_type2_ipip.cu; the only edit inside moved code is `type2_facs_omega<1>(` -> `type2_facs_omega(` (two calls). The launchers pass exactly 2c97d382's size arguments ((li+1,lj) for ip; max(smem(li+2,lj), 3*NF1_MAX*NF0_MAX) and work(li+2,lj) for ipipv; max(smem(li+1,lj+1), 3*NF0_MAX*NF1_MAX) and work(li+1,lj+1) for ipvip), and `NF1_MAX`/`NF0_MAX` are the same expressions as the locals of master's launchers. Host control flow is unchanged from 2c97d382: refusal -> `(void)cudaGetLastError()` -> fallback, whose return value is returned.
- **Branch against master.** `git diff d8f67019 HEAD`: ecp_type2.cuh and ecp_type2_ip.cuh have no diff; ecp_type2_ip.cu and ecp_type2_ipip.cu differ only inside the three `if (err != cudaSuccess)` branches; nothing else in libgecp references the moved symbols (grep). So no translation unit of master compiles different device source; whether nvcc's output is byte-identical is the nvcc job's to establish, not claimed here.
- **Build file, both compilers.** `ecp_type2_lowmem.cu` is in `add_library(gecp ...)`, the only source list for the target. HIP: `gpu4pyscf_configure_gpu_target` marks every `.cu` of the target LANGUAGE HIP with `-fgpu-rdc`; the build log has the new TU with `--offload-arch=gfx90a` (115 lines vs master 114) and the HIP warnings equal master's. CUDA: gecp sets no `CUDA_SEPARABLE_COMPILATION` (only gint, gvhf-rys, gvhf_md, pbc, multigrid do), so each TU is compiled whole and a new TU cannot change another's device code under nvcc; the new TU's external symbols (the three kernels, three launchers, `type2_cart_kernel_lowmem<...>` instantiations) are defined once, and the size helpers are `inline`, so no duplicate definitions at link. SYCL: the same target loop sets the new `.cu` to CXX; host `max`/`min` come from the same shim templates master's ipip launchers already use. Not compiled here with nvcc or icpx.
- **File conventions.** Header and include list match ecp_type2_ip.cu (minus ecp_type2_ip.cuh, unused); launcher names follow the `ECP_<family>_cart` pattern with the standard launcher signature, declared in ecp_launchers.h, which #1084 made the home of host launchers; the license header year range matches the files #1084 added (2021-2025).
- **`(void)` casts.** Only where `nodiscard` `hipError_t` would warn: shown by compiling the new TU with them removed (5 warnings), and the three refusal-branch sites are unchanged from 2c97d382. No other cast added.
- **HIP device code.** The porter's per-function ISA comparison shows 10 of master's 105 libgecp functions differ at d49852bc (2c97d382: layout only), including `type1_cart_kernel`, from whole-program device linking under `-fgpu-rdc`; no fp64 opcode count changes, and master vs head ECP matrices (ip, ipipv, ipvip) are bitwise equal on a def2 test molecule. Not a defect: inherent to adding a translation unit to an RDC library, and outside jeff's CUDA goal; recorded so nobody claims byte-identical HIP code.
- **Wavefront / fault classes.** Nothing new in the delta; the moved kernels were reviewed on 2026-12-10.
- **Commit hygiene (d49852bc).** Title 63 chars, no `[ROCm]` (added lines name no HIP/ROCm/AMD target); body gives the cause (nvcc optimizing `<0>` differently beside a `<1>`, from the 2026-12-15 nvcc entry), the change, and only claims that are source facts or HIP results ("differ from before only in their host-side fallback branches"; HIP warnings equal); "Authored with Claude."; fenced Test Plan of commands run in this job; no Co-Authored-By. `python3 utils/jargon.py --port gpu4pyscf`: clean. 2c97d382's message ("so the general kernels compile as before") stays in history; the squash draft under the PR draft replaces all three messages and does not repeat it.

## CUDA compile check 2026-12-16 (nvcc 12.8): hip-ecp-gshell d49852bc

Requested by jeff: repeat the 2026-12-15 nvcc check at the head after the low-memory kernels moved into `ecp/ecp_type2_lowmem.cu`, against upstream master d8f67019, and confirm that every pre-existing kernel of the touched library (all 108 libgecp kernels, including `type2_cart_ip1_general`, `type2_cart_ipipv`, `type2_cart_ipvip`) and every device function they call has SASS identical to master's. Fleet job on the mi355 host, no NVIDIA GPU, so compile and link only. Waited first, polling `git fetch origin port/gpu4pyscf` and `moatlib.py show gpu4pyscf` every 5 minutes from 14:38Z: the porter took the lock at 14:43Z, pushed d49852bc, and the record showed head = reviewed = d49852bc, review-passed, at 15:08Z (review 15:05Z). Fork tip by `git ls-remote` = d49852bc. Nothing pushed to the fork, no gh writes.

**Toolchain and trees.** nvcc 12.8.93 (`/usr/local/cuda-12.8`), gcc 13.3.0, cmake 3.31.6; `cuda_nvdisasm` 12.8.90 from NVIDIA's redist (sha256 checked against redistrib_12.8.1.json) unpacked into the job's agent_space for `cuobjdump -sass`. Fresh `git archive` exports of d8f67019 and d49852bc, each built in its own build dir with the README "Direct CMake Builds" route:
```
cmake -S <tree>/gpu4pyscf/lib -B <bdir> -DCUDA_ARCHITECTURES="80-real;90-real" -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda-12.8 -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build <bdir> -j 64 -- VERBOSE=1
```
**Compile and link: pass.** Both exit 0, the same 11 libraries plus libxc.so.15. The branch touches one library: against master it changes only gpu4pyscf/lib/ecp (plus test_ecp.py), and `ecp_launchers.h` is included only by ecp TUs.

**Compile commands.** `compile_commands.json`: master 119 entries (105 nvcc), head 120 (106). After normalizing tree and build paths all 119 of master's are identical in head; the one new entry is `ecp/ecp_type2_lowmem.cu`, whose command equals ecp_type2_ip.cu's apart from the file names (`nvcc -forward-unknown-to-host-compiler -Dgecp_EXPORTS --options-file CMakeFiles/gecp.dir/includes_CUDA.rsp --ptxas-options=-v -Xfatbin=-compress-all -O2 -g -DNDEBUG -std=c++17 "--generate-code=arch=compute_80,code=[sm_80]" "--generate-code=arch=compute_90,code=[sm_90]" -Xcompiler=-fPIC -x cu -c .../ecp/ecp_type2_lowmem.cu -o CMakeFiles/gecp.dir/ecp_type2_lowmem.cu.o`).

**Warnings: identical.** Every `<file>(<line>): warning|error` and `<file>:<line>: warning|error:` occurrence in both logs, paths normalized, extracted by pattern (the parallel build interleaves lines, so a per-line `sort | uniq -c` gave a spurious 3-line diff), counted: 848 occurrences, 160 distinct, identical sets; none in any ecp file, including the new TU. The plain substring count of `warning` is 1062 in both logs, of `error` 0 in both.

**SASS of libgecp, per function** (`cuobjdump -sass libgecp.so`; per arch and function, encodings and addresses stripped, the per-TU `_INTERNAL_<hash>` prefix normalized; a second pass masking branch/call targets was not needed): master 108 functions, head 114; **all 108 of master's identical in head**, the 6 new ones being the 3 `_lowmem` kernels x sm_80/sm_90. Non-inlined device functions are listed inside each kernel's function in cuobjdump output, so this covers them; per the cubins' symbol tables they are `type2_facs_omega` (the plain master function again, `_ZN..16type2_facs_omegaEPdiiS0_`, one copy each in ecp_type2.cu, ecp_type2_ip.cu, ecp_type2_ipip.cu), `type1_rad_ang` (ecp_type1_ip.cu, ecp_type1_ipip.cu), `__internal_accurate_pow`, `__cuda_sm70_shflsync_down_p`, `__cuda_sm20_div_rn_f64_full`, `__cuda_sm20_dblrcp_rn_slowpath_v3`.

**Cubins, byte level, per file** (`cuobjdump -xelf all libgecp.so`; head cubin paired with master's by its set of `.text.*` sections; every ELF section hashed, section names normalized as above). Head has 16 cubins: master's 14 plus ecp_type2_lowmem.cu x 2 arches.

| source file | kernels/arch | sm_80 | sm_90 |
|---|---|---|---|
| nr_ecp_driver.cu | 0 | file identical | file identical |
| ecp_type1.cu | 10 | file identical | file identical |
| ecp_type1_ip.cu | 10 | all sections identical except `.strtab` | same |
| ecp_type1_ipip.cu | 2 | all sections identical except `.strtab` | same |
| ecp_type2.cu | 15 | all sections identical except `.strtab` | same |
| ecp_type2_ip.cu | 15 (incl. `type2_cart_ip1_general`) | all sections identical except `.strtab` | same |
| ecp_type2_ipip.cu | 2 (`type2_cart_ipipv`, `type2_cart_ipvip`) | all sections identical except `.strtab` | same |
| ecp_type2_lowmem.cu (new) | 3 | new | new |

All `.text.*` (the code with encodings), `.nv.info.*`, `.nv.constant*`, `.nv.shared.*`, relocation and `.nv.callgraph` sections are byte-identical. Every `.strtab` difference is the per-TU `_INTERNAL_<hash>` prefix of the internal device-function names only (`readelf -p .strtab` equal after normalizing it); that hash differs for ecp_type2.cu too, whose source is byte-identical in both trees, so it comes from the build path, not the code.

**ptxas resources.** The 108 master `ptxas info` resource lines of ECP kernels (stack, spill, registers, smem, cmem) are identical in head.

**PTX** (`nvcc -ptx` with the recorded command of ecp_type2_ip.cu and ecp_type2_ipip.cu at `-arch=sm_80` and `sm_90`, per function, `_INTERNAL_` prefix, depot, callseq and label numbering normalized, no renaming needed now): ecp_type2_ip.cu 17/17 functions identical at both arches, ecp_type2_ipip.cu 4/4, including `type2_facs_omega` (the 2c97d382 difference is gone).

**libgecp exports** (`nm -D --defined-only`): master 74, head 83, none removed; added the 3 `_lowmem` kernels, their 3 `__device_stub__`s, and the 3 host launchers `ECP_type2_ip_cart_lowmem`, `ECP_type2_ipipv_cart_lowmem`, `ECP_type2_ipvip_cart_lowmem` (C++ linkage, like master's `ECP_type2_*_cart`).

**New low-memory kernels (SASS store instructions by address space, ptxas).** No generic `ST` anywhere; omega goes to global memory (STG 407 in each).

| kernel | arch | instr | STG | STS | ST | STL | ATOMS | RED/REDG | stack (B) | spill st/ld (B) | smem (B) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| type2_cart_ip1_lowmem | sm_80 | 80456 | 407 | 137 | 0 | 2109 | 6 | 3 | 2144 | 44/76 | 8944 |
| type2_cart_ipipv_lowmem | sm_80 | 86552 | 407 | 208 | 0 | 2615 | 12 | 36 | 2208 | 204/372 | 4384 |
| type2_cart_ipvip_lowmem | sm_80 | 88816 | 407 | 276 | 0 | 2759 | 12 | 36 | 2176 | 124/272 | 4560 |
| type2_cart_ip1_lowmem | sm_90 | 83344 | 407 | 137 | 0 | 2201 | 6 | 3 | 3680 | 164/244 | 8944 |
| type2_cart_ipipv_lowmem | sm_90 | 90392 | 407 | 208 | 0 | 2731 | 12 | 36 | 4048 | 292/540 | 4384 |
| type2_cart_ipvip_lowmem | sm_90 | 92728 | 407 | 276 | 0 | 2888 | 12 | 36 | 3520 | 352/752 | 4560 |

Their SASS is identical to the 2026-12-15 separate-TU prototype's (114/114 functions of libgecp equal between the prototype build and d49852bc).

**Other libraries (not touched by the branch, extra check).** Same cubin comparison for the other 10: every `.text.*` section identical in all of them. Whole files differ only in string tables (`.strtab`, `.shstrtab`, from the build-path hash in `__nv_static_` names), except libgint sm_80, where `.symtab`, `.debug_frame` and the `.nv.info`/`.rela.text` of one static kernel name differ; that name occurs in 6 sections, so the name normalization merges several distinct kernels into one key (a limit of the comparison script, not traced further; the branch changes nothing that libgint compiles).

**Verdict. Goal met at d49852bc.** CUDA compile and link pass (nvcc 12.8.93, sm_80 and sm_90). Compile commands equal master's plus the one new file, warnings identical. Every pre-existing libgecp kernel (108, including `type2_cart_ip1_general`, `type2_cart_ipipv`, `type2_cart_ipvip`) and every device function they call has SASS identical to master's, and their cubin code sections are byte-identical. The only differences are the per-TU internal-name hash in string tables and the new TU's kernels. The commit message's claim that ecp_type2_ip.cu and ecp_type2_ipip.cu "differ from before only in their host-side fallback branches" holds for nvcc device code too. The PR draft may state that the existing CUDA kernels compile to the same device code as on master (nvcc 12.8, sm_80/sm_90), as the 2026-12-16 porter entry's Owed item asked. No fix suggestion needed.
## Validation 2026-12-16 (linux-gfx1100, validator): hip-ecp-gshell d49852bc -- COMPLETED

Requested by jeff: wave32 evidence at the head after the porter round that moved the low-memory kernels into `ecp/ecp_type2_lowmem.cu` and its review. Fleet job. Waited first, polling `git fetch` plus `moatlib.py show gpu4pyscf` every 5 minutes from 14:37Z: porting from 14:47Z, head = reviewed = d49852bc at review-passed by 15:07Z. orient then dispatched validator, linux-gfx1100 `revalidate`; `classify gpu4pyscf 2c97d382 d49852bc`: mixed, arch_independent False, so a full run.

**Card.** No pin from the dispatcher; all four cards idle by `amd-smi process`, so `HIP_VISIBLE_DEVICES=1` (bus 0x46, CuPy `pciBusID` 70; the card of the 2c97d382 run). AMD Radeon Pro W7800 48GB, `gcnArchName` b'gfx1100'. Every GPU run under `ulimit -c 0`, one GPU process of this job at a time, CuPy liveness check before every file. No hang, no timeout, no wedge.

**Environment.** As the 2026-12-15 entry on this platform: TheRock ROCm 10.1.0 SDK from the image (`ROCM_PATH=HIP_PATH=<sdk>`, `LD_LIBRARY_PATH=<sdk>/lib`), `OMP_NUM_THREADS=2`, new job venv `$FLEET_VENV/g4p` (`/usr/bin/python3.11 -m venv`) installed from the 2026-12-15 job venv's `pip freeze` (numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, h5py 3.16.0, MCFun 0.2.6, pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0, cmake 3.31.6).

**Clone.** Worktree from `moatlib.py worktree gpu4pyscf`; fresh `git clone -b hip-ecp-gshell https://github.com/AMD-Ecosystem/gpu4pyscf projects/gpu4pyscf/src`, `protect-fork gpu4pyscf` installed, `git rev-parse HEAD` = d49852bcb669a59456c22f48eae57b9866df8930 = head_sha = reviewed_sha; merge-base with master = d8f67019.

**Build** (`utils/timeit.sh gpu4pyscf compile`, exit 0), master's README procedure, no prior build dir:
```
GPU4PYSCF_BACKEND=hip HIP_ARCHITECTURES=gfx1100 CMAKE_BUILD_ARGS='--parallel 16 --verbose' python setup.py build_py
```
11 libraries; 115 lines with `--offload-arch=gfx1100` and no other arch (2c97d382: 114; the new TU ecp_type2_lowmem.cu); `-mllvm -disable-machine-licm` on the same 115. Warnings: 866 `warning:` lines (678 `-Wunused-value`), none in an ecp file, against 865 at 2c97d382; the sorted, path-normalized diff of the two logs is only lines split differently by the interleaved parallel output (the same `libxc.cu`/`cuda_alloc.cuh` warnings), so no new warning, and none from the new TU.

**ECP.** `python -m pytest gpu4pyscf/gto/tests/test_ecp.py -p no:xdist -p no:cacheprovider -v`: **9 passed, 0 skipped** (same as 2c97d382). NaH end to end (the 2026-12-14 script: Na 0 0 0, H 0 0 1.9 A; Na with test_ecp.py's `cu1_basis` and G-projector ECP, H cc-pvdz; RHF conv_tol 1e-12; GPU vs CPU PySCF): energy 1.4e-14, gradient max diff 4.57e-11 (max |g| 0.046), Hessian max diff 7.90e-10 (max |h| 0.013); 2c97d382 on this platform: 6.2e-15 / 4.57e-11 / 7.91e-10 (last digits are SCF run-to-run).

**Tests** (`utils/timeit.sh gpu4pyscf test`), the 2026-12-14 selection: all 258 `gpu4pyscf/**/tests/test_*.py`, one pytest process per file, serially, in one detached runner:
```
timeout -k 30 1800 python -m pytest <file> -p no:xdist -p no:cacheprovider -q -rfE -m 'not slow and not benchmark and not special' -k 'not _high_cost' --junitxml=<per-file>
```
15:11Z to 16:52Z, per-file times add to 5957 s; 227 files rc 0, 17 rc 1, 14 rc 5 (all deselected), none timed out.

**Result: 2258 passed / 33 failed / 105 skipped / 0 errors over 2396 tests**, the same totals as 2c97d382 on this platform (2026-12-15). Compared per file and per test against the 2026-12-15 junit files: **no difference in any of the 258 files; every test has the same outcome.** The 33 failures are the 2026-12-14/15 set by name (classified in the 2026-12-09 entry); none involves ECP.

**Gates.** CUDA compile: run at this head on the mi355 host (the 2026-12-16 nvcc entry: compile and link pass, every pre-existing libgecp kernel's SASS identical to master). `python3 utils/jargon.py --port gpu4pyscf`: clean. Documentation: the build is unchanged and master's README "Building for AMD GPUs (ROCm)" section is the procedure used. Integrity: `git -C projects/gpu4pyscf/src status --porcelain` shows only untracked `from_h5.xyz` (test output).

**Verdict:** completed at d49852bc on linux-gfx1100. This satisfies the wave32 gate at the head; outcomes are per test identical to 2c97d382 on this card.
## Validation 2026-12-16 (linux-gfx90a, validator): hip-ecp-gshell d49852bc -- COMPLETED

Requested by jeff: the full upstream selection one file at a time at the new head, compared per test against 2c97d382. Same fleet job, card and environment as the porter entry above (MI250X GCD, `HIP_VISIBLE_DEVICES=1`, TheRock ROCm 10.1.0, `$FLEET_VENV/g4p`), every GPU run under `ulimit -c 0`, one GPU process at a time, no hang, no reset. Clone at d49852bcb669a59456c22f48eae57b9866df8930 = head_sha = reviewed_sha, built with the README procedure (porter entry); the tests ran on that build (the working tree was byte-identical to the commit when built; nothing changed since).

**Tests.** All 258 `gpu4pyscf/**/tests/test_*.py`, one pytest process per file, serially, `timeout -k 30 1800 python -m pytest <file> -p no:xdist -p no:cacheprovider -q -rfE -m 'not slow and not benchmark and not special' -k 'not _high_cost' --junitxml=<out>`, under `utils/timeit.sh gpu4pyscf test`. The 8 ECP files are the porter's run at this commit and build (reused); the other 250 ran after review-passed. Run from the start in bounded foreground chunks of a resumable per-file runner (each chunk stops starting files after 330 s; the 2c97d382 round's 2 h background limit was not hit); the one file longer than a chunk, pbc/scf test_pbc_soscf.py (567 s), ran alone as a single short background command. Per-file wall times add to 7722 s; no file timed out; 216 files rc 0, 20 rc 1, 14 rc 5 (all deselected), 258 junit files.

**Result: 2255 passed / 36 failed / 105 skipped / 0 errors over 2396 tests, and every one of the 2396 tests has the same outcome as at 2c97d382 on this platform** (per-test junit comparison against the 2026-12-15 files, with that run's two memory-pressure reruns). No file needed a rerun this time (no `dm_batch_size` failure; `amd-smi process` showed only this job on card 1 when checked). Per directory identical to the 2026-12-15 table (gto 81/0/0/0, grad 107/0/0/0, hessian 93/0/1/0, df/hessian 24/0/0/0, scf 232/1/14/0, ..., pbc/scf 167/15/2/0, tdscf 130/2/0/0). The 36 failures are the known set by name and value (d-aug-cc-pvdz missing x3; df test_j_energy_per_atom 2.30e-12 vs 2e-12; mp test_dfmp2_kernel_multi_gpu; pbc/df test_ft_ao_strain_deriv 3.046e-8; multigrid_v3 test_scf_2d_against_fft; pbc gks x5 and ghf hf_conversion x2 IndexError; pbc grad rsh x4, slabdipole/slabgate x3; gdm 2.749e-9 / 2.497e-8; ghf scf_properties[gdf] x2; get_rho_*_built x4; pbc soscf nr_* x5; pbc x2c test_to_cpu; tdscf test_krylov_eigenvalue). None involves ECP.

**ECP at this head** (porter entry): test_ecp.py 9/0/0; the variant runs exactly the five over-limit cases; forced everywhere it is bit-identical to the general kernels; NaH RHF energy / gradient / Hessian vs CPU 2.6e-13 / 4.57e-11 / 7.90e-10; HIP warnings identical to master; master vs head derivative matrices bitwise equal on a def2 molecule.

**Gates.** CUDA compile: not run here (no CUDA toolkit on this host); owed at d49852bc (separate nvcc job, which also settles the PR draft's CUDA sentence). `python3 utils/jargon.py --port gpu4pyscf`: clean. Documentation: build unchanged, master's README "Building for AMD GPUs (ROCm)" is the procedure used. Integrity: `git -C projects/gpu4pyscf/src status --porcelain` shows only untracked `from_h5.xyz` (test output).

**Other platforms.** `classify gpu4pyscf 2c97d382 d49852bc`: mixed, arch_independent False, so `carry-forward ... source-class` is not accepted, and `binary-equiv` would need gfx1100 builds of both commits (not possible here) and `--host-checked` over a host-code change; nothing carried. Owed at d49852bc: **linux-gfx1100** (validated 2c97d382; separate job), **linux-gfx942** and **linux-gfx1201** (validated ae9c4105 only), and the **nvcc check**. Windows gates as recorded (waiver; blocked platforms).

**Verdict:** completed at d49852bc on linux-gfx90a.

## Porter 2026-12-16 (porter, linux-gfx90a MI250 GCD, fork hip-ecp-gshell d49852bc -> b8f81042 -> b6181e19, pushed) -- sync with upstream master c878f637 and read the SM count as #1110 does

Requested by jeff (ruling 2026-12-16): bring the follow-up branch up to upstream master c878f637 before its review; upstream #1110 (a7543fcb) moved every kernel launcher from `cudaGetDeviceProperties` to `cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)` and added both names to the HIP and SYCL shims, while our `ecp_type2_lowmem.cu` still filled a `cudaDeviceProp`. Fleet job on the MI200 host. The card is an **AMD Instinct MI250** GCD (jeff, 2026-12-16: not MI250X; HIP's device name `AMD Instinct MI250X / MI250` and amd-smi's `MARKET_NAME` do not tell the two apart), `gcnArchName` b'gfx90a:sramecc+:xnack-', CuPy `pciBusID` 44. No pin from the dispatcher; all four cards idle by `amd-smi process`, so `HIP_VISIBLE_DEVICES=1` (the card of the earlier rounds). Every GPU run under `ulimit -c 0`, one GPU process at a time. Record: `set-state gpu4pyscf linux-gfx90a porting --agent porter` from review-passed (lock taken), worktree from `moatlib.py worktree gpu4pyscf`, fresh clone of `hip-ecp-gshell` (d49852bc), `protect-fork` installed, remote `upstream` = pyscf/gpu4pyscf, local `master` = upstream/master c878f637.

**Environment.** TheRock ROCm 10.1.0 SDK from the image (`ROCM_PATH=HIP_PATH=<sdk>`, `LD_LIBRARY_PATH=<sdk>/lib`), `OMP_NUM_THREADS=2`, new job venv `$FLEET_VENV/g4p` (`/usr/bin/python3.11 -m venv`) with the versions of the earlier rounds: numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, h5py 3.16.0, MCFun 0.2.6, pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0, cmake 3.31.6. (`utils/timeit.sh` with the job venv first on PATH says "no Python that can run MOAT's tools"; `MOAT_PYTHON=/opt/python-3.11-venv/bin/python` fixes it.)

**Fork master mirror: fast-forwarded.** The fork's `master` was at 9cb99738 (someone had moved it past d8f67019 since the 2026-12-10 entry); `git push origin c878f637...:refs/heads/master` (plain, a fast-forward checked with `merge-base --is-ancestor`): 9cb99738..c878f637. A fork review PR `master...hip-ecp-gshell` now shows only our commits.

**Merge b8f81042** `Merge upstream master c878f637 into hip-ecp-gshell` (parents d49852bc, c878f637; `git merge --no-ff`, no conflicts). Upstream's five commits since d8f67019: #1101 92314ccf (CUDA syevd handle sharing), #1104 9cb99738 (Rys table layout), #1102 24d1f0b8 (k-point conjugation vs time reversal), #1110 a7543fcb, #1109 c878f637 (mixed-precision vv10). None touches gpu4pyscf/lib/ecp or gto. `git diff --stat c878f637 b8f81042`: the same 6 files, +523/-12, as against d8f67019 at d49852bc.

### Commit b6181e19 `Read the SM count with cudaDeviceGetAttribute in the low-memory launcher` (72 chars, no prefix)
1 file, ecp_type2_lowmem.cu +3/-3 in `type2_launch_lowmem`: `cudaDeviceProp prop; ... (void)cudaGetDeviceProperties(&prop, device); ... 2*prop.multiProcessorCount` becomes `int workers; (void)cudaDeviceGetAttribute(&workers, cudaDevAttrMultiProcessorCount, device); ... 2*workers`, the variable name and the `cudaGetDevice` + `device` form of #1110's `build_ft_ao` (pbc/ft_ao.cu). **The `(void)` cast is kept because HIP still warns without it:** a full build with the line uncast gave `ecp_type2_lowmem.cu:409:5: warning: ignoring return value of type 'hipError_t' declared with 'nodiscard' attribute [-Wunused-value]` 8 times (hipDeviceGetAttribute returns nodiscard hipError_t like the other runtime calls in this function); with the cast, none. Upstream's own #1110 call sites are uncast and do warn on HIP; those warnings are part of master's set below. Branch against c878f637 after this commit: 6 files, +523/-12 (ecp_type2_lowmem.cu +481, ecp_launchers.h +22, ecp_type2_ipip.cu +8/-4, ecp_type2_ip.cu +4/-2, CMakeLists.txt +1, gto/tests/test_ecp.py +7/-6). `classify gpu4pyscf d49852bc b6181e19`: mixed, arch_independent False (mostly upstream's files).

### HIP build and warnings
Head and a `git archive` export of c878f637 built from fresh build dirs (`utils/timeit.sh gpu4pyscf compile`), README procedure with grouped output:
```
MAKEFLAGS=-Otarget GPU4PYSCF_BACKEND=hip HIP_ARCHITECTURES=gfx90a CMAKE_BUILD_ARGS='--parallel 48 --verbose' python setup.py build_py
```
Both exit 0, 11 libraries; c878f637 115 compile lines with `--offload-arch=gfx90a` and `-mllvm -disable-machine-licm`, head 116 (+ ecp_type2_lowmem.cu). Every `warning:`/`error:` line, tree path stripped, sorted: **c878f637 877 lines (372 distinct), head 877, `diff` identical**; none in any ecp file. (d8f67019 had 859; the 18 more are upstream's.)

### Results (gfx90a), against d49852bc on the same card
- `python -m pytest gpu4pyscf/gto/tests/test_ecp.py -p no:xdist -p no:cacheprovider -v`: **9 passed** (same).
- The 8 ECP-touching files (test_rhf_grad, test_uhf_grad, test_tdrhf_grad, test_tdrks_grad, test_tduks_grad, test_rhf_hessian, df test_df_rks_hessian, test_ecp), one process per file, upstream CI selection (`timeout -k 30 1800 python -m pytest <file> -p no:xdist -p no:cacheprovider -q -rfE -m 'not slow and not benchmark and not special' -k 'not _high_cost' --junitxml=...`, under `utils/timeit.sh gpu4pyscf test`): **50/0/0/0, per test identical to d49852bc's junit** (2026-12-16 lowmem job's files).
- NaH end to end (the 2026-12-10 script, e2e.py: Na with test_ecp.py's g basis and G-projector ECP, H cc-pvdz, RHF conv_tol 1e-12, GPU vs CPU PySCF): energy 1.2e-14, gradient max diff 4.58e-11 (max |g| 0.046), Hessian max diff 7.91e-10 (max |h| 0.013) (d49852bc: 2.6e-13 / 4.57e-11 / 7.90e-10; last digit is SCF run-to-run, 2026-12-15 entry).
- Which kernel runs (`AMD_LOG_LEVEL=4` `ShaderName` counts, Na2 of the test): 147 `type2_cart_ip1_general` + 1 `_lowmem`, 177 `type2_cart_ipipv` + 3, 179 `type2_cart_ipvip` + 1, as at d49852bc. So the grid-size change selects nothing differently.
- **Forced low-memory path** (copy of b6181e19's tree outside the checkout with `|| getenv("ECP_FORCE_LOWMEM")` on the three refusal conditions, built the same way with `--parallel 24`): with the variable 148 / 180 / 180 launches, all `_lowmem`; unset, 147+1 / 177+3 / 179+1. Forced vs default, Na2 and the 2.5 A Na8 cube: **max |difference| = 0** for ip, ipipv and ipvip (default vs second default also 0); vs CPU PySCF Na2 7.52e-12 / 5.87e-11 / 3.50e-11, Na8 7.25e-10 / 5.76e-09 / 3.88e-09, the d49852bc values to the digit.

### Checks
`python3 utils/jargon.py --port gpu4pyscf` (master c878f637 .. hip-ecp-gshell): clean. `utils/prose.py` and `jargon.py -` on the commit message: clean. No HIP, ROCm or AMD name in the added lines, so no `[ROCm]` prefix. Fork `git status --porcelain -uno`: clean. Pushed `hip-ecp-gshell` d49852bc..b6181e19 (plain push); `moat-port` untouched at ae9c4105. `advance-head gpu4pyscf b6181e19...`. No JIT extension builds, no gh writes.

**Drafts updated.** PR draft and squash draft (section "Follow-up PR draft: g-shell ECP kernels"): base c878f637, head b6181e19, GPU named AMD Instinct MI250, the gfx1100 result added (AMD Radeon PRO W7800: test_ecp.py 9 passed, full selection identical apart from the six ECP tests), the CUDA sentence still conditional, now on the nvcc check at b6181e19. The PR body's full-selection line is updated by this job's validation below. `utils/prose.py` and `jargon.py -` clean on the body and the squash message (prose run on the squash with its Test Plan fenced, as in the real commit).

### Owed
- nvcc check at b6181e19 against c878f637 (separate job); it decides the CUDA sentence.
- Review of d49852bc..b6181e19 and of the branch against c878f637, this platform's validation (this job), linux-gfx1100 (separate job).

## Review 2026-12-16 (reviewer, linux-gfx90a, fork hip-ecp-gshell @ b6181e19; delta from reviewed d49852bc = merge of upstream c878f637 + b6181e19, and the branch against master c878f637) -- REVIEW PASSED

Requested by jeff: review d49852bc..b6181e19 and the whole branch against c878f637 with the pr-review skill. Lock: porter's released by `ported`, then `ported -> reviewing` (same job as the porter round above). Done inline, no child agents: the delta is a clean merge of five upstream commits that touch no ECP file, plus a 3-line change; each item below checked against the code here. No findings.

Checks that hold (evidence):
- **Merge b8f81042 changes nothing of ours.** Parents d49852bc and c878f637. `git diff d8f67019 d49852bc` and `git diff c878f637 b8f81042` are byte-identical (diff of the two diffs empty), so the merge carried our 6-file +523/-12 change over unchanged and everything else is c878f637's tree. `git log d8f67019..c878f637 -- gpu4pyscf/lib/ecp gpu4pyscf/gto`: empty, so no upstream change lands beside our hunks. Not behind: `rev-list --count hip-ecp-gshell..origin/master` 0 after fetch (fork master = c878f637), and 0 against upstream/master.
- **b6181e19 matches #1110.** `int workers; cudaDeviceGetAttribute(&workers, cudaDevAttrMultiProcessorCount, device);` with `device` from `cudaGetDevice`, as in #1110's `build_ft_ao` (pbc/ft_ao.cu); `nblocks = min(ntasks, 2*workers)` is the same value as `2*prop.multiProcessorCount`. Both names are in the HIP shim (gpu_runtime.h:121-122, `hipDeviceGetAttribute`, `hipDeviceAttributeMultiprocessorCount`) and the SYCL shim (sycl_device.hpp:254-256, returns `cudaSuccess`, so the `(void)` cast is valid there); CUDA has them natively. ecp_type2_lowmem.cu reaches the shims through `gpu_compat.h` as before. No `cudaDeviceProp` left in the branch's diff; the remaining `cudaGetDeviceProperties` users on master (cupy_helper grouped_dot.cu/grouped_gemm.cu) are upstream's.
- **`(void)` cast justified by a build, not by assumption**: the uncast line gave 8 `-Wunused-value` nodiscard warnings at ecp_type2_lowmem.cu:409 (porter entry); with it the head's warning set equals c878f637's (877 lines). Consistent with the other casts in `type2_launch_lowmem`.
- **Behavior.** Only the over-limit path reads the SM count; kernel selection counts and forced-path matrices are unchanged from d49852bc (porter entry), as expected from an identical grid size.
- **Whole branch against c878f637**: the same content the 2026-12-10, 12-15 and 12-16 reviews passed against d8f67019, plus this 3-line change. The fault-class, CUDA-path and build-file analysis of the 2026-12-16 review applies unchanged (no gecp build or shim change upstream that it relied on: the gecp CMake list and ecp_launchers.h are untouched by the five upstream commits).
- **Commit hygiene (b6181e19).** Title 72 chars, no `[ROCm]` (added lines name no HIP/ROCm/AMD target); rationale, "Authored with Claude.", fenced Test Plan of commands run in this job; no Co-Authored-By; ASCII. `python3 utils/jargon.py --port gpu4pyscf`: clean.

Candidate dropped: the merge commit b8f81042 has a subject only (no body or AI disclosure). Merge commits on these branches have been subject-only before (bbb0e63b), and the PR-preparation squash replaces it (squash draft in the PR draft section), so it goes on the squash list and does not block.

## CUDA compile check 2026-12-16 (nvcc 12.8): hip-ecp-gshell b6181e19

Requested by jeff: repeat the d49852bc nvcc check at the new head (merge of upstream master c878f637 plus b6181e19, which reads the SM count with `cudaDeviceGetAttribute` in `type2_launch_lowmem`), now against upstream master c878f637. Fleet job on the mi355 host, no NVIDIA GPU, so compile and link only. Waited first, polling `git fetch origin port/gpu4pyscf` and `moatlib.py show gpu4pyscf` every 5 minutes from 22:38Z: the porter took the lock at 22:43:48Z, and the record showed head = reviewed = b6181e19, review-passed, at 23:08Z (review 23:06:18Z). Fork tip by `git ls-remote` = b6181e19. Nothing pushed to the fork, no gh writes.

**Toolchain and trees.** nvcc 12.8.93 (`/usr/local/cuda-12.8`), gcc 13.3.0, cmake 3.31.6; `cuda_nvdisasm` 12.8.90 (the redist archive checked in the earlier entries) in the job's agent_space for `cuobjdump -sass`. Fresh `git archive` exports of c878f637 and b6181e19, each built in its own build dir with the README "Direct CMake Builds" route (head under `utils/timeit.sh gpu4pyscf compile`):
```
cmake -S <tree>/gpu4pyscf/lib -B <bdir> -DCUDA_ARCHITECTURES="80-real;90-real" -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda-12.8 -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build <bdir> -j 128 -- VERBOSE=1
```
**Compile and link: pass.** Both exit 0, the same 11 libraries plus libxc.so.15. Branch against c878f637: 6 files, +523/-12, only gpu4pyscf/lib/ecp plus test_ecp.py.

**Compile commands.** `compile_commands.json`: master 120 entries (106 nvcc), head 121 (107). After normalizing tree and build paths all 120 of master's are identical in head; the one new entry is `ecp/ecp_type2_lowmem.cu`, whose command equals ecp_type2_ip.cu's apart from the file names.

**Warnings: identical.** Every `<file>(<line>): warning|error` and `<file>:<line>: warning|error:` occurrence, paths normalized, counted as a multiset: 175 occurrences, 87 distinct, identical in both; none in any ecp file. Substring count of `warning` 1043 in both logs, of `error` 0 in both. (Fewer than at d8f67019 because upstream's master changed; the comparison is head against its own base.)

**SASS, every library, per function** (`cuobjdump -sass`; per arch and function, encodings and addresses stripped; per-build hashes normalized in `_INTERNAL_<hash>`, `__nv_static_<n>__<hash>_` and `_cu_<hash>[_<n>]` names, with a check that normalization merges no two functions):

| library | master functions | head | identical | new |
|---|---|---|---|---|
| libgecp | 108 | 114 | 108 | 6 (3 `_lowmem` x sm_80/sm_90) |
| libgint | 414 | 414 | 414 | 0 |
| libgvhf_rys | 408 | 408 | 408 | 0 |
| libgdft | 284 | 284 | 284 | 0 |
| libmgrid_v3 | 269 | 269 | 269 | 0 |
| libpbc | 251 | 251 | 251 | 0 |
| libgvhf_md | 95 | 95 | 95 | 0 |
| libcupy_helper | 56 | 56 | 56 | 0 |
| libsem, libsolvent | 26, 26 | 26, 26 | 26, 26 | 0 |
| libgvhf | 0 | 0 | 0 | 0 |

**All 1937 of master's functions are identical in head**, no branch-target masking needed. Non-inlined device functions are listed inside each kernel's function by cuobjdump, so the device functions the 108 libgecp kernels call (`type2_facs_omega`, `type1_rad_ang`, the libdevice helpers, per the 2026-12-16 d49852bc entry) are covered. This includes `type2_cart_ip1_general`, `type2_cart_ipipv` and `type2_cart_ipvip`.

**Cubins, byte level** (`cuobjdump -xelf all` per library; cubins paired by their set of `.text.*` sections, every ELF section hashed, names normalized): in every library every `.text.*`, `.nv.info*`, `.nv.constant*`, `.nv.shared*`, relocation and callgraph section is byte-identical; differing sections are only `.strtab` (libgecp ecp_type1_ip/ipip, ecp_type2/_ip/_ipip cubins; libcupy_helper and libgdft one pair each) and `.strtab` + `.shstrtab` (the single-cubin libraries libgint, libgvhf_md, libgvhf_rys, libmgrid_v3, libpbc), i.e. the build-path hash in internal names. The libgint `.symtab` / `.debug_frame` note of the d49852bc entry does not recur with this normalization. libgecp head adds two cubins (ecp_type2_lowmem.cu x 2 arches).

**ptxas resources.** Every master `ptxas info : Used` line (1286) is in head (1292 = + 6 `_lowmem`); the one apparent mismatch is a single `ft_aopair_kernel` line whose name the parallel build log interleaved with other output (8 occurrences of the kernel in both logs, same resources).

**Exports** (`nm -D --defined-only`, build hashes normalized): unchanged in every library except libgecp, 74 -> 83, none removed; added the 3 `_lowmem` kernels, their 3 `__device_stub__`s and the 3 launchers `ECP_type2_ip_cart_lowmem`, `ECP_type2_ipipv_cart_lowmem`, `ECP_type2_ipvip_cart_lowmem`.

**`cudaDeviceGetAttribute` in the new launcher: compiles and links.** `nm -u ecp/CMakeFiles/gecp.dir/ecp_type2_lowmem.cu.o` lists `cudaDeviceGetAttribute`, `cudaGetDevice`, `cudaFuncSetAttribute`, `cudaMalloc`, `cudaFree`, `cudaLaunchKernel`, `cudaGetLastError`, `cudaGetErrorString`, `cudaStreamSynchronize` and no `cudaGetDeviceProperties`; in libgecp.so it resolves to the statically linked cudart (`t cudaDeviceGetAttribute`, as on master). No warning from the line (warning sets equal; nvcc does not warn on the `(void)` cast).

**New low-memory kernels (SASS store instructions by address space, ptxas).** No generic `ST`; omega goes to global memory (STG 407 in each). Reductions are `RED` on sm_80 and `REDG` on sm_90.

| kernel | arch | instr | STG | STS | ST | STL | ATOMS | RED/REDG | stack (B) | spill st/ld (B) | smem (B) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| type2_cart_ip1_lowmem | sm_80 | 80456 | 407 | 137 | 0 | 2109 | 6 | 3 | 2144 | 44/76 | 8944 |
| type2_cart_ipipv_lowmem | sm_80 | 86552 | 407 | 208 | 0 | 2615 | 12 | 36 | 2208 | 204/372 | 4384 |
| type2_cart_ipvip_lowmem | sm_80 | 88816 | 407 | 276 | 0 | 2759 | 12 | 36 | 2176 | 124/272 | 4560 |
| type2_cart_ip1_lowmem | sm_90 | 83344 | 407 | 137 | 0 | 2201 | 6 | 3 | 3680 | 164/244 | 8944 |
| type2_cart_ipipv_lowmem | sm_90 | 90392 | 407 | 208 | 0 | 2731 | 12 | 36 | 4048 | 292/540 | 4384 |
| type2_cart_ipvip_lowmem | sm_90 | 92728 | 407 | 276 | 0 | 2888 | 12 | 36 | 3520 | 352/752 | 4560 |

The same numbers as at d49852bc; all 114 libgecp functions of head are SASS-identical to the d49852bc build of the earlier job, as expected for a host-only change.

**Verdict. Goal met at b6181e19.** CUDA compile and link pass (nvcc 12.8.93, sm_80 and sm_90) against upstream master c878f637. Compile commands equal master's plus the one new file, warnings identical. Every existing kernel in every library (1937 functions, including all 108 libgecp ones) and every device function they call has SASS identical to master's, with byte-identical code sections. `cudaDeviceGetAttribute` compiles and links in the new launcher. The PR draft's CUDA sentence may now be stated unconditionally for b6181e19 against c878f637 (nvcc 12.8, sm_80/sm_90). No fix suggestion needed.

## Validation 2026-12-17 (linux-gfx1100, validator): hip-ecp-gshell b6181e19 -- COMPLETED

Requested by jeff: wave32 evidence at the head after the sync with upstream master c878f637 and the `cudaDeviceGetAttribute` commit. Fleet job. Waited first, polling `git fetch origin port/gpu4pyscf` plus `moatlib.py show gpu4pyscf` every 5 minutes from 22:36Z (2026-12-16): review-passed at d49852bc until 22:41Z, porting from 22:46Z, head = reviewed = b6181e19 at review-passed by 23:06Z. orient then dispatched validator, linux-gfx1100 `revalidate`; `classify gpu4pyscf d49852bc b6181e19`: mixed, arch_independent False (mostly upstream's files), so a full run.

**Card.** No pin from the dispatcher. `amd-smi process` showed another container's process on amd-smi GPU 3 (BDF 46:00.0 = HIP device 1, the card of the d49852bc run), so `HIP_VISIBLE_DEVICES=0` (BDF 43:00.0, CuPy `pciBusID` 0x43, idle). AMD Radeon Pro W7800 48GB, `gcnArchName` b'gfx1100'. Every GPU run under `ulimit -c 0`, one GPU process of this job at a time, CuPy liveness check before every file. No hang, no timeout, no wedge.

**Environment.** As the d49852bc entry on this platform: TheRock ROCm 10.1.0 SDK from the image (`ROCM_PATH=HIP_PATH=<sdk>`, `LD_LIBRARY_PATH=<sdk>/lib`), `OMP_NUM_THREADS=2`, new job venv `$FLEET_VENV/g4p` (`/usr/bin/python3.11 -m venv`) installed from that job's `pip freeze` (`pip freeze` of the new venv identical): numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, h5py 3.16.0, MCFun 0.2.6, pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0, cmake 3.31.6. `utils/timeit.sh` run with `MOAT_PYTHON=/opt/python-3.11-venv/bin/python` (the porter entry's note).

**Clone.** Worktree from `moatlib.py worktree gpu4pyscf`; fresh `git clone -b hip-ecp-gshell https://github.com/AMD-Ecosystem/gpu4pyscf projects/gpu4pyscf/src`, `protect-fork gpu4pyscf` installed, `git rev-parse HEAD` = b6181e19fc5a96f7ccec8db2b6217935c7de7bb5 = head_sha = reviewed_sha; merge-base with upstream master = c878f637; `git diff --stat c878f637 HEAD`: the 6 files, +523/-12. Upstream c878f637 cloned separately (job directory) and built the same way for the comparison runs below.

**Build** (`utils/timeit.sh gpu4pyscf compile`, exit 0), master's README procedure, no prior build dir:
```
GPU4PYSCF_BACKEND=hip HIP_ARCHITECTURES=gfx1100 CMAKE_BUILD_ARGS='--parallel 16 --verbose' python setup.py build_py
```
11 libraries; 116 lines with `--offload-arch=gfx1100` and no other arch, `-mllvm -disable-machine-licm` on the same 116 (c878f637: 115; the extra one is ecp_type2_lowmem.cu). Warnings: 883 `warning:` lines (c878f637: 884), none in an ecp file. Distinct `file:line:col: warning: ... [flag]` sets, paths normalized: 358 each, equal except one `-Wpass-failed=transform-warning` "loop not unrolled" at line 32 that the head's log attributes to pbc/fill_int2c2e_ip1.cu and c878f637's to pbc/fill_int2c2e.cu (twice each). The branch changes no pbc file (both sources identical in the two trees), and this is a device-link (`-fgpu-rdc`) warning printed at the pbc link step, so it is the RDC link's attribution, not a source change; not traced further.

**ECP.** `python -m pytest gpu4pyscf/gto/tests/test_ecp.py -p no:xdist -p no:cacheprovider -v`: **9 passed** (same as d49852bc). NaH end to end (the 2026-12-14 script: Na 0 0 0, H 0 0 1.9 A; Na with test_ecp.py's `cu1_basis` and G-projector ECP, H cc-pvdz; RHF conv_tol 1e-12; GPU vs CPU PySCF): energy 1.5e-13, gradient max diff 4.57e-11 (max |g| 0.046), Hessian max diff 7.90e-10 (max |h| 0.013); d49852bc on this platform 1.4e-14 / 4.57e-11 / 7.90e-10 (energy last digits are SCF run-to-run).

**Tests** (`utils/timeit.sh gpu4pyscf test`), the 2026-12-14 selection: every `gpu4pyscf/**/tests/test_*.py` (259 now; upstream #1109 added dft/tests/test_vv10.py), one pytest process per file, serially, in resumable foreground chunks (each stops starting files after 280 s; longest file 245 s):
```
timeout -k 30 1800 python -m pytest <file> -p no:xdist -p no:cacheprovider -q -rfE -m 'not slow and not benchmark and not special' -k 'not _high_cost' --junitxml=<per-file>
```
23:10Z to 00:54Z, per-file times add to 5986 s; 228 files rc 0, 17 rc 1, 14 rc 5 (all deselected), none timed out.

**Result: 2269 passed / 33 failed / 105 skipped / 0 errors over 2407 tests** (d49852bc: 2258/33/105/0 over 2396). Compared per file and per test against the d49852bc junit files of this host (2026-12-16 lowmem job): **every test present in both runs has the same outcome; no outcome changed.** The test-set differences are upstream's own test changes, all passing: dft/tests/test_vv10.py new (#1109, 4 passed); from #1102 (24d1f0b8, k-point conjugation vs time reversal) pbc/lib test_kpts_helper `test_conj_kpts` replaced by `test_conjugate_kmesh_indices` and `test_conjugate_kpt_indices`, pbc/scf test_pbc_scf_ghf `test_spinor_time_reversal` x4 new, test_pbc_scf_hf `test_uneven_unoccupied_orbitals` replaced by `test_frontier_pair_occupations`, test_pbc_scf_jk `test_k_sr_gamma_without_mesh_symmetry` new, test_pbc_scf_uhf `test_collinear_spin_time_reversal` new (each traced with `git log -S"def <name>" d8f67019..c878f637`). Those 6 files also run on plain upstream c878f637 (same build recipe and selection, same card): **per test identical to the head** (vv10 4/0/0/0, kpts_helper 11/0/0/0, ghf 22/4/0/0, hf 19/2/1/0, jk 35/0/0/0, uhf 11/2/1/0). The 33 failures are the d49852bc set by name (classified in the 2026-12-09 entry; pbc gks x5, pbc soscf x5, ghf x4, gdm x2, slabdipole x2, krks grad x2, and one each in df tdrhf_grad, pbc ft_ao, multigrid_v3, kuks grad, pbc rks grad, slabgate, pbc scf hf x2, pbc scf uhf x2, pbc x2c, tdscf diffuse_orbital, krylov); none involves ECP, and none of upstream's five new commits changed any of them.

**Gates.** CUDA compile: run at this head on the mi355 host (the 2026-12-16 nvcc entry at b6181e19: compile and link pass, every existing kernel SASS-identical to c878f637). `python3 utils/jargon.py --port gpu4pyscf` (local `master` fetched from the fork = c878f637): clean. Documentation: the build is unchanged and master's README "Building for AMD GPUs (ROCm)" section is the procedure used. Integrity: `git -C projects/gpu4pyscf/src status --porcelain` shows only untracked `from_h5.xyz` (test output). Nothing pushed to the fork, no gh writes.

**Verdict:** completed at b6181e19 on linux-gfx1100. This satisfies the wave32 gate at the head; every test common to both runs has the same outcome as at d49852bc on this platform, and the tests upstream added or replaced give the same outcomes on plain c878f637.
## Validation 2026-12-17 (linux-gfx90a, validator): hip-ecp-gshell b6181e19 (upstream c878f637 + ours) -- COMPLETED

Requested by jeff: the full upstream selection one file at a time at the new head, compared per test against d49852bc; outcome changes checked on plain upstream c878f637. Same fleet job, card and environment as the porter entry above (AMD Instinct MI250 GCD, `HIP_VISIBLE_DEVICES=1`, TheRock ROCm 10.1.0, `$FLEET_VENV/g4p`), every GPU run under `ulimit -c 0`, one GPU process at a time, `amd-smi process -g 1` showed nothing else on the card when checked; no hang, no reset, no memory-pressure rerun needed. Clone at b6181e19fc5a96f7ccec8db2b6217935c7de7bb5 = head_sha = reviewed_sha, built with the README procedure from a fresh build dir (porter entry; the working tree was byte-identical to the commit when built, nothing changed since).

**Tests.** All 259 `gpu4pyscf/**/tests/test_*.py` (d49852bc had 258; new upstream file dft/tests/test_vv10.py from #1109), one pytest process per file, serially, `timeout -k 30 1800 python -m pytest <file> -p no:xdist -p no:cacheprovider -q -rfE -m 'not slow and not benchmark and not special' -k 'not _high_cost' --junitxml=<out>`, under `utils/timeit.sh gpu4pyscf test`. The 8 ECP files are the porter's run at this commit and build (reused); the other 251 ran after review-passed, in bounded foreground chunks of the resumable per-file runner (each chunk stops starting files after 330-420 s), and pbc/scf test_pbc_soscf.py (577 s) alone as a single background command. Per-file wall times add to 7992 s; no file timed out; 224 files rc 0, 21 rc 1, 14 rc 5 (all deselected).

**Result: 2262 passed / 40 failed / 105 skipped / 0 errors over 2407 tests** (d49852bc: 2255 / 36 / 105 / 0 over 2396). Per-test junit comparison against the d49852bc files (2026-12-16 lowmem job): **every test present in both runs has the same outcome.** The differences are all upstream's:
- 11 new tests from #1102 (24d1f0b8), all pass: pbc/lib test_kpts_helper `test_conjugate_kmesh_indices`, `test_conjugate_kpt_indices`; pbc/scf ghf `test_spinor_time_reversal[*]` x4, hf `test_frontier_pair_occupations`, jk `test_k_sr_gamma_without_mesh_symmetry`, uhf `test_collinear_spin_time_reversal`; and 2 tests #1102 removed (`test_conj_kpts`, `test_uneven_unoccupied_orbitals`; `git log -S` finds 24d1f0b8 for both).
- **4 failures in the new dft/tests/test_vv10.py** (#1109 c878f637): `test_vv10_emulation_rks`, `_rks_df`, `_uks`, `_uks_df`, `assertLess(abs(e_emul - e_ref), 1e-10)` with 1.4816e-04, 1.4816e-04, 6.794e-05, 6.794e-05. **Run on plain upstream c878f637** (the `git archive` export built in the porter round, same card and command): the same 4 tests fail with the same numbers (1.48156735e-04, 1.48156578e-04, 6.79396933e-05, 6.79383739e-05; ours differ from master's in the 9th digit or later), 4 failed in 19.5 s. **Ours matches upstream.** This is upstream's new mixed-precision vv10 emulation (lib/gdft/vv10_emulated.cu, ffloat.cuh) missing its 1e-10 bound by about 1e-4 on gfx90a; nothing of ours is involved (no ECP, and the branch touches no gdft file). Not investigated further here; for jeff: a possible upstream report on #1109's emulated vv10 on AMD (not checked on gfx1100 or on NVIDIA).
- The other 36 failures are the known set by name (2026-12-16 gfx90a validation entry). None involves ECP. The files upstream's other commits touch (pbc, gvhf-rys, k-point, syevd) show no outcome change.

**ECP at this head** (porter entry): test_ecp.py 9/0/0; the variant runs exactly the five over-limit cases; forced everywhere it is bit-identical to the general kernels; NaH RHF energy / gradient / Hessian vs CPU 1.2e-14 / 4.58e-11 / 7.91e-10; HIP warnings identical to c878f637.

**Gates.** CUDA compile: not run here (no CUDA toolkit on this host); owed at b6181e19 (separate nvcc job, which also settles the PR draft's CUDA sentence). `python3 utils/jargon.py --port gpu4pyscf`: clean. Documentation: build unchanged, master's README "Building for AMD GPUs (ROCm)" is the procedure used. Integrity: `git -C projects/gpu4pyscf/src status --porcelain` shows only untracked `from_h5.xyz` (test output).

**PR draft.** The body's full-selection line now reads 259 files, 2262 / 40 / 105, and names the four test_vv10 failures as failing on master too. The gfx1100 line states the d49852bc result (test_ecp.py 9 passed, full selection identical apart from the six ECP tests); the linux-gfx1100 job at b6181e19 should confirm it, and see whether test_vv10 fails there as well.

**Other platforms.** Owed at b6181e19: linux-gfx1100 (separate job, waits for this review-passed), linux-gfx942 and linux-gfx1201 (validated ae9c4105 only), and the nvcc check. Windows gates as recorded (waiver; blocked platforms).

**Verdict:** completed at b6181e19 on linux-gfx90a.

**Addendum (after merging the linux-gfx1100 b6181e19 entry).** That run has dft/tests/test_vv10.py 4 passed on the W7800 (gfx1100), so the four vv10 emulation failures above are specific to gfx90a (MI250), on plain c878f637 as on ours. It also confirms the PR body's gfx1100 line at b6181e19 (test_ecp.py 9 passed; every common test has the same outcome as at d49852bc). The nvcc entry at b6181e19 found all pre-existing functions SASS-identical to c878f637; the PR draft's CUDA sentence is left for whoever acts on that entry, as jeff asked.

## Validation 2026-12-17 (linux-gfx942, validator): hip-ecp-gshell-pr 39e46f95 (upstream c878f637 + ours, open as pyscf/gpu4pyscf#1121) -- COMPLETED

Requested by jeff: revalidate this platform (last validated at ae9c4105) at the PR head. Fleet job. Head 39e46f953bc2 is the squash of hip-ecp-gshell b6181e19 onto upstream master c878f637; `git diff b6181e19 39e46f95` is empty. Full run, no carry-forward. orient dispatched validator, linux-gfx942 `revalidate`.

**Card.** AMD Instinct MI300X in CPX mode, `gcnArchName` gfx942:sramecc+:xnack-, 25.8 GB per partition from `memGetInfo`, CuPy `pciBusID` 0x46. No pin from the dispatcher; `amd-smi process` showed no process on any of the 63 partitions, and the only other running job on the host had `HIP_VISIBLE_DEVICES=4` in its environment, so `HIP_VISIBLE_DEVICES=21` (the partition of the ae9c4105 run). Every GPU run under `ulimit -c 0`, one GPU process at a time, CuPy liveness check before every file. No hang, timeout or sticky HIP error.

**Environment.** TheRock ROCm 10.1.0 SDK from the image (`ROCM_PATH=HIP_PATH=<sdk>`, `LD_LIBRARY_PATH=<sdk>/lib`), `OMP_NUM_THREADS=2`, new job venv `$FLEET_VENV/g4p` (`/usr/bin/python3.11 -m venv`, installed from the earlier gfx942 job's `pip freeze`, the new venv's freeze identical): numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, h5py 3.16.0, MCFun 0.2.6, pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0, cmake 3.31.6 (the versions of the ae9c4105 run). `utils/timeit.sh` with `MOAT_PYTHON=/opt/python-3.11-venv/bin/python`.

**Clone.** Worktree from `moatlib.py worktree gpu4pyscf`; fresh `git clone -b hip-ecp-gshell-pr https://github.com/AMD-Ecosystem/gpu4pyscf projects/gpu4pyscf/src`, `upstream` remote added and fetched, `protect-fork gpu4pyscf` installed. `git rev-parse HEAD` = 39e46f953bc2583d32aa41a85982eccd0a498819 = head_sha = reviewed_sha = published_sha; `git ls-remote origin refs/heads/hip-ecp-gshell-pr` the same. `git diff --stat c878f637 HEAD`: 6 files, +523/-12 (gpu4pyscf/lib/ecp and gto/tests/test_ecp.py). A `git archive` export of c878f637 in the job directory, built the same way, for the comparison runs.

**Build** (`utils/timeit.sh gpu4pyscf compile`, exit 0), master's README procedure, fresh build dirs:
```
MAKEFLAGS=-Otarget GPU4PYSCF_BACKEND=hip HIP_ARCHITECTURES=gfx942 CMAKE_BUILD_ARGS='--parallel 64 --verbose' python setup.py build_py
```
Both trees 11 libraries. Head 116 compile lines with `--offload-arch=gfx942` and no other arch, `-mllvm -disable-machine-licm` on the same 116; c878f637 115 (the extra one is ecp_type2_lowmem.cu). Warnings: 877 `warning:` lines in each; the sorted `warning:`/`error:` lines with the tree path stripped are identical, none in an ecp file.

**ECP.** `python -m pytest gpu4pyscf/gto/tests/test_ecp.py -p no:xdist -p no:cacheprovider -v`: **9 passed**. On c878f637: 3 passed, 6 skipped "Not enough shared memory" (cart_ip1, cart_ipipv, cart_ipvip_cart, ipip_per_atom_non_leading_ecp_atoms, sph_ipnuc, sph_iprinv). NaH end to end (Na 0 0 0, H 0 0 1.9 A; Na with test_ecp.py's `cu1_basis` and G-projector ECP, H cc-pvdz; RHF conv_tol 1e-12; GPU vs CPU PySCF): energy 2.6e-13, gradient max diff 4.57e-11 (max |g| 0.046), Hessian max diff 7.91e-10 (max |h| 0.013), the values of the other platforms at b6181e19.

**Tests** (`utils/timeit.sh gpu4pyscf test`): every `gpu4pyscf/**/tests/test_*.py` (259 files), one pytest process per file, serially, in resumable foreground chunks (each stops starting files after 360-380 s; longest file 127 s):
```
OMP_NUM_THREADS=2 timeout -k 30 1800 python -m pytest <file> -p no:xdist -p no:cacheprovider -q -rfE -m 'not slow and not benchmark and not special' -k 'not _high_cost' --junitxml=<per-file>
```
06:29Z to 07:48Z, per-file times add to 4522 s; 226 files rc 0, 19 rc 1, 14 rc 5 (all deselected), none timed out.

**Result: 2263 passed / 39 failed / 105 skipped / 0 errors over 2407 tests** (ae9c4105 on this platform: 2250 / 35 / 111 / 0 over 2396). Per-test junit comparison against the ae9c4105 files of this host (2026-12-09 job, still on disk):
- **Outcome changed: 6, all the intended change.** The six g-shell ECP derivative tests in gto/tests/test_ecp.py, skipped at ae9c4105 ("Not enough shared memory", 64 KB LDS), pass at the head. **On plain c878f637 they skip** as at ae9c4105, so this is the branch's effect, not a difference in upstream.
- No other test present in both runs changed outcome; the 35 ae9c4105 failures fail by name again (classified in the 2026-12-09 entry: pbc gks x5, pbc soscf x5, pbc ghf x4, df tdrhf_grad x2, krks grad x2, gdm x2, slabdipole x2, pbc scf hf x2, pbc scf uhf x2, and one each in gks, pbc ft_ao, multigrid_v3, kuks grad, pbc rks grad, slabgate, pbc x2c, krylov, x2c). None involves ECP.
- Test-set differences are upstream's own, between fd7d7331 and c878f637: 13 new and 2 removed tests. #1102 (24d1f0b8): pbc/lib test_kpts_helper `test_conjugate_kmesh_indices`, `test_conjugate_kpt_indices` (replace `test_conj_kpts`), pbc/scf ghf `test_spinor_time_reversal[*]` x4, hf `test_frontier_pair_occupations` (replaces `test_uneven_unoccupied_orbitals`), jk `test_k_sr_gamma_without_mesh_symmetry`, uhf `test_collinear_spin_time_reversal`: all 9 pass. #1109 (c878f637): dft/tests/test_vv10.py, 4 tests, **all 4 fail** (`test_vv10_emulation_rks`, `_rks_df`, `_uks`, `_uks_df`: `abs(e_emul - e_ref)` 1.4816e-04, 1.4816e-04, 6.794e-05, 6.794e-05 against 1e-10).
- **Those 6 files also ran on plain c878f637** (same build recipe, selection and partition): per test identical to the head apart from test_ecp's six skips (vv10 0/4/0/0, kpts_helper 11/0/0/0, ghf 22/4/0/0, hf 19/2/1/0, jk 35/0/0/0, uhf 11/2/1/0). The vv10 values on c878f637 are 1.48156735e-04, 1.48156578e-04, 6.79396927e-05, 6.79383733e-05, equal to the head's to about 1e-14. **test_vv10 is upstream's**: the wave64 failure of #1109's emulated vv10 seen on gfx90a, here on gfx942 too, fixed by the separate upstream PR #1122, which is not on this branch. Nothing of ours is involved (the branch touches no gdft file).

**Gates.** CUDA compile: the tree is b6181e19's, whose nvcc 12.8 check (2026-12-16 entry: compile and link pass, every existing kernel SASS-identical to c878f637) applies unchanged. `python3 utils/jargon.py --port gpu4pyscf`: clean. Documentation: build unchanged, master's README "Building for AMD GPUs (ROCm)" is the procedure used. Integrity: `git -C projects/gpu4pyscf/src status --porcelain` empty after removing the test-generated `from_h5.xyz`. Nothing pushed to the fork, no gh writes.

**Verdict:** completed at 39e46f95 on linux-gfx942. The only outcome changes against ae9c4105 are the six ECP tests the branch enables (skipped on c878f637); the new upstream tests give the same outcomes on c878f637, including the four test_vv10 failures, which are upstream's.
## Validation 2026-12-17 (linux-gfx1201, validator): hip-ecp-gshell-pr 39e46f95 (upstream c878f637 + the squashed ECP commit; upstream PR #1121) -- COMPLETED

Requested by jeff: revalidate this platform (last validated at ae9c4105) at the PR head, the full upstream selection one file at a time, compared per test against the ae9c4105 run of this platform; outcome changes checked on plain upstream c878f637. Fleet job; `orient.sh` dispatched validator, linux-gfx1201 `revalidate`.

**Card.** No pin from the dispatcher. `amd-smi process` showed no process on either card and both sat at 0-3% activity with 519 MB used, so `HIP_VISIBLE_DEVICES=1` (the card of the ae9c4105 run; HIP 1 = bus 0xc3, amd-smi GPU 0). CuPy reports `AMD Radeon RX 9070 XT`, `gcnArchName` b'gfx1201', 16 GB, 64 KB shared memory per block (earlier gfx1201 entries call this host's card an R9700; CuPy names it RX 9070 XT, and the 16 GB matches the OOM note at ae9c4105). Every GPU run under `ulimit -c 0`, one GPU process at a time, CuPy liveness check before every file. No hang, no timeout, no reset.

**Environment.** TheRock ROCm 10.1.0 SDK from the image (`ROCM_PATH=HIP_PATH=<sdk>`, `<sdk>/bin` first on PATH, `LD_LIBRARY_PATH=<sdk>/lib`), `OMP_NUM_THREADS=2`, new job venv `$FLEET_VENV/g4p` (`/usr/bin/python3.11 -m venv`) installed from the ae9c4105 job's `pip freeze`; the new venv's `pip freeze` is identical: numpy 2.2.6, scipy 1.17.1, cupy-rocm-7-0 14.2.0, pyscf 2.14.0, pyscf-dispersion 1.7.0, geometric 1.1.1, basis-set-exchange 0.12, h5py 3.16.0, mcfun 0.2.6, pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0, cmake 3.31.6.

**Clone.** Worktree from `moatlib.py worktree gpu4pyscf`; fresh `git clone -b hip-ecp-gshell-pr https://github.com/AMD-Ecosystem/gpu4pyscf projects/gpu4pyscf/src`, `protect-fork gpu4pyscf` installed; HEAD = 39e46f953bc2583d32aa41a85982eccd0a498819 = head_sha; merge-base with c878f637 = c878f637, one commit, `git diff --stat c878f637 HEAD` 6 files +523/-12 (all ECP). Its tree equals b6181e19's (2c511de2), so the nvcc entry at b6181e19 covers it. (Upstream master has since moved to ee54b94f; not used here.) Plain upstream c878f637 exported with `git archive` into the job directory and built the same way.

**Build** (`utils/timeit.sh gpu4pyscf compile`, exit 0, 69 s), master's README procedure, no prior build dir:
```
GPU4PYSCF_BACKEND=hip HIP_ARCHITECTURES=gfx1201 CMAKE_BUILD_ARGS='--parallel 24 --verbose' python setup.py build_py
```
11 libraries; 116 compile lines with `--offload-arch=gfx1201` and no other arch, `-mllvm -disable-machine-licm` on all 116, 11 `--hip-link` lines (c878f637: 115; the extra one is ecp_type2_lowmem.cu). 884 `warning:` lines on both trees, none in an ecp file; the normalized `file:line:col` warning sets (358 and 359) differ only by a "loop not unrolled" attribution among pbc files at the `-fgpu-rdc` device link and an interleaved line from the parallel build log (the gfx1100 entry at b6181e19 saw the same); the branch touches no pbc or gdft file.

**ECP.** `python -m pytest gpu4pyscf/gto/tests/test_ecp.py -p no:xdist -p no:cacheprovider -v`: **9 passed** (the six g-shell derivative tests skip at ae9c4105 on this card's 64 KB limit; all pass now). NaH end to end (Na 0 0 0, H 0 0 1.9 A; Na with test_ecp.py's `cu1_basis` and its G-projector ECP from `mol2`, H cc-pvdz; RHF conv_tol 1e-12; GPU vs CPU PySCF; both converged): energy 5.15e-13, gradient max diff 4.56e-11 (max |g| 0.046), Hessian max diff 7.91e-10 (max |h| 0.013); gfx1100 at b6181e19 1.5e-13 / 4.57e-11 / 7.90e-10.

**Tests** (`utils/timeit.sh gpu4pyscf test`): all 259 `gpu4pyscf/**/tests/test_*.py`, one pytest process per file, serially, in resumable foreground chunks that start a file only when its ae9c4105 time fits the chunk; qmmm test_mbis.py (464 s) and scf test_smearing_soscf.py (524 s) each ran alone as one background command:
```
timeout -k 30 1800 python -m pytest <file> -p no:xdist -p no:cacheprovider -q -rfE -m 'not slow and not benchmark and not special' -k 'not _high_cost' --junitxml=<per-file>
```
No file timed out; 221 files rc 0, 24 rc 1, 14 rc 5 (all deselected).

**Result: 2259 passed / 43 failed / 105 skipped / 0 errors over 2407 tests** (ae9c4105: 2242 / 43 / 111 / 0 over 2396 in 258 files). Per-test junit comparison against the ae9c4105 files of this host (2026-12-08 sync job, `work/res-val`, still on disk):
- 6 skipped -> passed: test_ecp `cart_ip1`, `cart_ipipv`, `cart_ipvip_cart`, `ipip_per_atom_non_leading_ecp_atoms`, `sph_ipnuc`, `sph_iprinv`: the branch's purpose.
- Upstream's own test changes between fd7d7331 and c878f637, all passing: dft/tests/test_vv10.py new (#1109, 4 passed; the vv10 emulation failure is wave64-only, it passes on this wave32 card as on gfx1100); from #1102 kpts_helper `test_conjugate_kmesh_indices`, `test_conjugate_kpt_indices` (replacing `test_conj_kpts`), ghf `test_spinor_time_reversal` x4, hf `test_frontier_pair_occupations` (replacing `test_uneven_unoccupied_orbitals`), jk `test_k_sr_gamma_without_mesh_symmetry`, uhf `test_collinear_spin_time_reversal`.
- failed -> passed: df test_range_separation_in_kernel `mr_rks_numerical_gradient`, the intermittent convergence case of the ae9c4105 entry.
- **passed -> failed: tdscf test_tdrks_vv10 `test_wb97xv_tddft_triplet`**, `assert mf.converged` (H2O2, def2-svp, wB97X-V, conv_tol 1e-15; no ECP in the molecule, so no kernel of the branch runs). The other two tests of the file pass.

**Outcome changes on plain upstream c878f637** (same card, venv and command): the 8 files above (tdrks_vv10, range_separation_in_kernel, vv10, kpts_helper, pbc_scf_ghf/hf/jk/uhf) give per test the head's outcomes, except that tdrks_vv10 passed 3/3 in that one file run. So the single test was repeated alternately on three trees: the head, master, and master's Python with the head's 11 libraries copied in (to separate the build from the source). The two builds differ in codeobj_diff only by the path-derived `.intern.<hash>` symbol suffixes (built at different paths), plus libgecp's three new lowmem kernels. Results: head failed 4 of 11 single-test runs (5 of 12 with the full-file run), **master failed 3 of 11** (3 of 12), mixed tree 1 of 8; each failure is the same non-convergence at 19-20 s versus 15 s for a pass. **Ours matches upstream:** the wB97X-V SCF at conv_tol 1e-15 does not converge intermittently on this card on plain c878f637 as well. It passed at ae9c4105, which predates #1109 (c878f637, mixed-precision vv10 energy and Fock), the likely source; not narrowed further. For jeff: worth checking whether upstream's #1122 (the vv10 wave64 fix) also changes this.

The other 42 failures are the ae9c4105 set by name (classified in the 2026-12-09 gfx1201 entry: XC CPU fallback for GKS 7, missing d-aug-cc-pvdz 3, upstream HIP design choices 5, pbc margins 11, pbc soscf 5 and the rest of the "newly reached" set, gfx1201 noise, multigrid_v3 and x2c margins, pbc_numint 3 x hipErrorOutOfMemory on this 16 GB card, df_tdrhf_grad `test_j_energy_per_atom` 1.12e-12 vs 1e-12). None involves ECP.

**Gates.** CUDA compile: the tree is identical to b6181e19, covered by the 2026-12-16 nvcc entry at b6181e19 (compile and link pass, existing kernels SASS-identical to c878f637); not rerun here (no CUDA toolkit needed for that claim). `python3 utils/jargon.py --port gpu4pyscf` (local `master` fetched from the fork = 026310ac, which contains c878f637; range = the one commit): clean. Documentation: build unchanged, master's README "Building for AMD GPUs (ROCm)" is the procedure used. Integrity: `git -C projects/gpu4pyscf/src status --porcelain` shows only untracked `from_h5.xyz` (test output). Nothing pushed to the fork, no gh writes.

**Verdict:** completed at 39e46f95 on linux-gfx1201. Every test common to both runs has the ae9c4105 outcome except the six ECP tests the branch enables and two convergence-sensitive SCF tests; the one that turned to failure fails intermittently on plain upstream c878f637 on this card too.

## Correction 2026-12-21: gfx1201 tdrks_vv10 flake predates #1109

The 2026-12-17 gfx1201 entry above names upstream #1109 (c878f637, mixed-precision vv10) as the likely source of the intermittent tdrks_vv10 non-convergence. That is wrong: sibling tests of the same file failed the same way on this host at 7cbd3d2 and 0647712, both before c878f637. The likelier cause is the test's `conv_tol=1e-15` on an energy of about -151 Hartree, which leaves no headroom over double-precision rounding on this card; plain upstream fails 3 of 12 runs. jeff ruled on 2026-12-17 not to report it upstream. Upstream #1122 (the wave64 vv10 emulation fix) merged 2026-12-17.
