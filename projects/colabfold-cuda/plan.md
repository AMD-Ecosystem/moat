# colabfold-cuda port plan

## Project

- Upstream: https://github.com/sokrypton/colabfold-cuda, default branch `main`.
- Submodule `cpp`: https://github.com/sokrypton/colabfold-cpp (`main`).
- Forks: AMD-Ecosystem/colabfold-cuda and AMD-Ecosystem/colabfold-cpp. Both mirror upstream exactly today.
- **Pinned base:** colabfold-cuda `1ca029dba6dbe4502531eeda8c0c8f866e385113` (2026-12-16 22:03 UTC), whose `cpp` gitlink is
  colabfold-cpp `15a2135e1acd986be6d86d1578038982a372b234`. Both `moat-port` branches are cut from these commits.
- Round one (jeff, 2026-12-16): cf-af2 and cf-af3 inference. The rulings in notes.md are not reopened here.

## Existing AMD support

None. Intake found no AMD, ROCm or HIP work upstream, in its 27 forks, or in AMD-Ecosystem or ROCm. Internal AMD
work exists, but jeff ruled this a fresh port that neither waits on that work nor builds from it. Decision: port.

Delivery vehicle. Upstream's Apple port is a separate repository, colabfold-metal. It shares `cpp` and copies the
gates byte for byte, which suggests upstream may prefer sibling platform repositories. HIP is different from Metal
because the same `.cu` sources compile for both NVIDIA and AMD. With about 200 upstream commits a week, a sibling
`colabfold-hip` would have to be ported again after every change. This plan therefore builds an in-tree,
single-source port: a compat header plus shim headers, with the CUDA path unchanged. Whether it goes upstream as a PR
or ships from the AMD org is a delivery ruling for a person, made after the scope is proven. The in-tree port works
for either.

Port or rewrite. The tensor-core kernels are hand-written PTX (`mma.sync` m16n8k16/k8/k32, `ldmatrix`, `cp.async`),
tuned for NVIDIA fragment layouts. Upstream already carries a Volta (sm_70) path that emulates each `mma.sync` and
`ldmatrix` with warp shuffles and produces the same fragments, plus Turing paths without `cp.async`. **Decision:
correctness first, by mechanical port.** On HIP the device code takes upstream's own sm_70 emulation path. That path is
correct on both wavefront widths once its shuffles are pinned to 32 lanes. The AMD-native matrix-core pass follows
after the gates pass: a fragment layer on MFMA (wave64) and WMMA (wave32) builtins, or rocWMMA, replaces the emulated
primitives in the hot kernels, and each change is measured against hipBLASLt, as upstream's CLAUDE.md requires of
every hand kernel. The FP8 hand kernels need the same fragment layer (see Port order).

## Build classification

**Neither CMake nor a torch extension**: `build.sh` (bash) calls `nvcc` directly. `ext_type` = `shell-nvcc`.

Evidence, all in `build.sh` at the base:
- `nvidia-smi --query-gpu=compute_cap` picks `-arch=sm_<cc>`; `--archs=` takes digits only (`*[!0-9a]*` is refused).
- Each port: `nvcc -O1 -std=c++17 $archflags --split-compile 0 --default-stream per-thread $fast <cupti -I>
  -c src/<port>.cu`. Every other `src/*.cu` becomes its own unit (af2: `src/fp8pair.cu` and
  `omm/relax/relax_lib.cu`; af3: `src/fp8pair.cu`). Link: `nvcc ... -lcublas -lcublasLt -ldl`.
- `$fast` = `--use_fast_math` for af2 and af3 only.
- The CUPTI include dir comes from `--cuda-home` or the `nvcc` on PATH (`af3/src/profile.cuh`).
- The featurisers (`cpp/featurise/featurise.cpp`, `standalone.cpp`, rfd4p's featuriser) are built with `g++`
  (host only) and need no change.
- Upstream rule: "No environment variable is read: every setting is one of these flags."
- No Windows build exists upstream. The code is POSIX throughout: `unistd.h`, `dirent.h`, `fork` ranks in
  `multigpu.cuh`, `system("mkdir -p")`, `$HOME`, `/tmp` paths, and `dlopen`.

## Port strategy

The project is shaped like Strategy A (compat header) but carries no CMake, so `build.sh` gets by hand what
`enable_language(HIP)` would otherwise provide.

1. **Toolchain selection in `build.sh`.** On a host with no `nvcc` and a `hipcc` (or an explicit `--rocm-path=<dir>`
   flag, the counterpart of `--cuda-home`), compile with `hipcc -x hip`. AMD arch detection uses `offload-arch` (or
   `amdgpu-arch`, then `rocminfo`). `--archs=` also accepts `gfx*` names. Flag mapping:
   - `-arch`/`-gencode` -> `--offload-arch=<gfx>` (repeated)
   - `--default-stream per-thread` -> `-fgpu-default-stream=per-thread`
   - drop `--split-compile`/`--threads`
   - link `-lhipblas -lhipblaslt -ldl`, keep `--rpath`
   - the arch stamp records the gfx list
   - on HIP, the default port list (`af3 af2 ef2`) becomes the ports that build on ROCm. A port named before it is
     ported is refused by name ("not yet available on ROCm").
   The nvcc command lines stay byte for byte as they are.
2. **`--use_fast_math` mapping.** Use `-fgpu-flush-denormals-to-zero` with HIP's default `-ffp-contract=fast`. **Not
   `-ffast-math`**: finite-math-only folds away the `-INFINITY` and `-1e9` masks the attention kernels depend on. The
   `--exact` oracle comparison decides whether anything more is needed.
3. **Shim headers, on the HIP include path only** (for example `hip/shim/`), so the CUDA sources keep their includes:
   `cuda_runtime.h`, `cuda_fp16.h`, `cuda_bf16.h`, `cuda_fp8.h`, `cublas_v2.h`, `cublasLt.h`, `cuda.h`, `cupti.h`.
   They include one compat header that maps the runtime, hipBLAS and hipBLASLt names actually used (inventory below),
   defines `__CUDACC_VER_MAJOR__`/`MINOR` and `CUDART_VERSION` only where the code's arithmetic needs them, and gives
   `CUtensorMap` an opaque declaration so the TMA host paths still compile and are never taken.
4. **Device-arch macro.** A project-owned macro in `af3/src/common.cuh` replaces the raw `__CUDA_ARCH__` tests in the
   ~40 guards of the af2/af3 closure. On CUDA it is `__CUDA_ARCH__` in the device pass and "newest" in the host pass,
   so the CUDA preprocessing is unchanged. On HIP it is 700 in **both** passes: clang checks inline-asm constraints in
   the host pass too, so a PTX branch must not be selected there. This puts HIP on upstream's Volta path:
   `mma1688Emu`, `ldsm*Emu`, `cpAsync16` as load+store, no `tanh.approx`/`ex2.approx.f16x2`. Two Volta emulation
   helpers still use `ld.shared.b32`/`.b16` PTX. They get a plain C++ shared-memory load on HIP, which is also valid
   CUDA.
5. **Hopper/Blackwell kernels stay CUDA-only** (ruling 2). This covers `flash_tc5.cuh` and `pair_tc5.cuh`
   (`__CUDA_ARCH_FEAT_SM100_ALL`, tcgen05, TMA), `glu90.cuh` (`__CUDA_ARCH_FEAT_SM90_ALL`, wgmma), the cluster launch
   in `pair_tc5.cuh:830`, and `cudaGetDriverEntryPoint`/`cuTensorMapEncodeTiled`. Their device bodies are already
   empty off-target. The host launchers are fenced with `#if !defined(__HIP_PLATFORM_AMD__)` and their dispatch
   conditions return false on HIP. Every one of them has a generic path (flashGridHalf, the fused triangle and the
   transitions), which is what an A100 runs.
6. **Capability dispatch.** `ccOf()`/`ccMajor()` (27 call sites in the closure) read the compute capability. **On HIP
   these attributes return the gfx version**: gfx90a -> 9.0 (would select the sm_90a wgmma paths), gfx942 -> 9.4,
   gfx950 -> 9.5, gfx1100 -> 11.0, gfx1151 -> 11.5, gfx1201 -> **12.0** (would select the sm_12x Blackwell-consumer
   paths at `evoformer.cuh:866,1288,1952,1964,1986`). On HIP `ccOf()` returns 70 (Volta class, matching the device
   path), and the porter audits every site against the device paths actually compiled. Shared-memory limits are read
   from the attributes (`MaxSharedMemoryPerBlockOptin`: 64 KB on gfx90a/gfx942/RDNA and 160 KB on gfx950), never
   inferred from `cc`. `fp8Tensor()` gets its own HIP branch (see FP8).
7. **No hipify run and no source renaming.** The CUDA spelling stays and the compat header does the mapping. Commits
   touch the af2/af3/omm-relax/plm-esm2 closure, `common.cuh`, `build.sh`, the new HIP header directory, and the
   colabfold-cpp `rigid.cuh`.

## CUDA surface inventory (round one closure)

The closure was computed by following `#include` from `af2/src/af2.cu`, `af2/src/fp8pair.cu`, `omm/relax/relax_lib.cu`,
`af3/src/af3.cu` and `af3/src/fp8pair.cu`. **cf-af2 includes most of af3's kernels** through `af3/src/flash.cuh`
(fused256, fusedtriangle, fusedtransition, triingemm, tricontract, triblocked, flash_tc5, pair_tc5, fp8kern,
elementwise, common), plus all of `omm/relax` (`--relax`). cf-af3 also includes `plm/esm2.cuh` and colabfold-cpp
`af3/src/rigid.cuh` and `scores.cuh` (host). The two ports share one closure of about 37k lines. The full surface floor
(219 CUDA files, every port) is in `surface.json`.

| item | where (closure) | HIP mapping / action |
|---|---|---|
| `__global__` kernels | ~420 across the closure (trunk 54, diffusion 38, atom 33, evoformer 31) | compile as is |
| inline PTX `mma.sync` f16 m16n8k16/k8 | flash.cuh (12), fused256, fusedtriangle, triingemm, outln (af2), glu80, atom | Volta emulation (macro, step 4); MFMA/WMMA later |
| `ldmatrix` (x2, x4, x4.trans) | flash.cuh, fp8kern, fp8pair.cuh, fp8msa, fused256, fusedtriangle, triingemm, atom | `ldsm*Emu`, with PTX loads made C++ |
| `cp.async` commit/wait | flash.cuh, fp8kern, fused256, fusedtriangle, triingemm, glu80, pair_tc5, atom, af2 fast/flash2/outln | sm_75 form: load+store, wait is a no-op |
| `mma.sync ... e4m3` m16n8k32 | fp8kern.cuh:49, flash.cuh:1617 (`LF_FP8_ATTN`), fp8msa.cuh:222 | off on HIP until FP8 phase; then MFMA/WMMA fp8 builtins |
| `ex2.approx.f16x2`, `tanh.approx`, `ld.shared` | flash.cuh:248, common.cuh:2680, relax_gpu.cuh (1 asm) | existing Volta fallbacks / C++ |
| wgmma | glu90.cuh, common.cuh (2), pairtrack (1 mention) | CUDA-only (ruling 2) |
| tcgen05, TMA (`CUtensorMap`, 64 refs) | flash_tc5.cuh, pair_tc5.cuh, fusedtransition (1), fusedtriangle (2), af3.cu (2) | CUDA-only; host launch fenced |
| thread-block clusters | pair_tc5.cuh:830 (`cudaLaunchKernelEx`) | CUDA-only |
| `__shfl_xor_sync` | 230 sites | 64-bit group mask; xor offsets < 32 stay inside a 32-lane half on wave64 |
| `__shfl_sync` (absolute source lane) | 8 sites (flash.cuh Volta emulation, ldsm emulation) | **explicit width 32**, or wave64 upper halves read the lower half |
| `__ballot_sync` stored as `uint32_t` | af2/src/templates.cuh:56,59,198,201 | shifted ballot `(uint32_t)(__ballot(p) >> (__lane_id() & ~31u))` |
| `__any_sync` | flash.cuh:1361,1784 (tc5 ones CUDA-only) | 32-lane-group any via the shifted ballot |
| `__syncwarp` | 83 | HIP `__syncwarp` (mask, if given, as the group mask) |
| full mask literal `~0u`/`0xffffffff` | 260 | one macro: `0xffffffffu` on CUDA; on HIP `0xffffffffull << (__lane_id() & 32)` (the group mask: a debug build on wave64 traps on a whole-wave mask in 32-lane code) |
| 32-lane geometry (`tx >> 5`, `tx & 31`, `lane == 31`) | ~250 | kept: the code's logical warp is 32 lanes; correct once every warp op above is pinned to 32 |
| `warpSize` | 0 | none |
| cooperative launch | omm/relax/lbfgs_gpu.cuh:206 | `hipLaunchCooperativeKernel` (check co-residency on the 20-CU APU) |
| CUDA graphs (stream capture, ThreadLocal mode) | af2.cu:676, af3.cu:686, diffusion.cuh:2022, lbfgs_gpu.cuh:189, relax_gpu.cuh:265 | hipStreamBeginCapture / hipGraph*; capture-legal calls only (see Risks) |
| stream-ordered pool | common.cuh: `cudaMemPoolCreate`, release threshold, `cudaMallocFromPoolAsync`, `TrimTo` | hipMemPool*; see Risks on the release threshold |
| pinned / mapped host memory | `cudaMallocHost`, `cudaHostAlloc(Mapped)`, `cudaHostRegister(Mapped|Portable)`, `cudaHostGetDevicePointer` | hipHost* equivalents |
| IPC, peer | multigpu.cuh: `cudaIpc*Handle`, `cudaDeviceCanAccessPeer` (`--gpus=N`) | hipIpc*; Linux multi-GPU host only |
| `cudaDevAttrIntegrated` | common.cuh:320 (memory accounting on shared-memory GPUs) | `hipDeviceAttributeIntegrated`; true on gfx1151 |
| cuBLAS | `cublasGemmEx` (9), `cublasGemmStridedBatchedEx` (36), `cublasSgemm`(6)/`SgemmStridedBatched`(8), `Sscal`, `SetStream`, `SetWorkspace`, `SetMathMode(TF32 / PEDANTIC)` | hipBLAS (`hipblasGemmEx_v2` with `hipblasComputeType_t`); verify `hipblasSetMathMode` and the PEDANTIC/TF32 modes on the target ROCm |
| `CUBLAS_COMPUTE_32F_FAST_TF32` | af3.cu:285, common.cuh:2706, confidence.cuh x4, structural.cuh | `HIPBLAS_COMPUTE_32F_FAST_TF32`: xf32 on gfx942 only, plain fp32 elsewhere (more accurate, slower) |
| `CUBLAS_GEMM_DEFAULT_TENSOR_OP` | 39 | `HIPBLAS_GEMM_DEFAULT` |
| cuBLASLt | `MatmulDesc/Layout/Preference` create/set/destroy, `AlgoGetHeuristic`, `Matmul`, epilogues DEFAULT/BIAS/RELU/RELU_BIAS, `BIAS_POINTER`, `BIAS_DATA_TYPE`, `STRIDED_BATCH_OFFSET`, `BATCH_COUNT`, `MAX_WORKSPACE_BYTES` | hipBLASLt one for one |
| cuBLASLt without a direct hipBLASLt counterpart | `PREF_REDUCTION_SCHEME_MASK` (af2/src/fast.cuh:74), `AlgoConfigGetAttribute(TILE_ID, SPLITK_NUM)` and `AlgoCheck` (af3/src/tricontract.cuh:56,152), `DESC_FAST_ACCUM` (fp8msa.cuh:156), `MATMUL_TILE_128` | HIP branch: drop the reduction-scheme filter (determinism checked by the served arm), choose tricontract's algorithm by heuristic rank plus measured time, FAST_ACCUM a no-op |
| FP8 types | `__nv_fp8_e4m3`, `__nv_fp8x2_e4m3`, `__nv_cvt_float2_to_fp8x2`, `__nv_cvt_halfraw2_to_fp8x2`, `__nv_cvt_float_to_fp8`; `CUDA_R_8F_E4M3` (9) | `hip_fp8.h` types per arch format; `HIP_R_8F_E4M3_FNUZ` (gfx942) / `HIP_R_8F_E4M3` (gfx950, gfx12) |
| CUPTI activity API | af3/src/profile.cuh (`--profile`, dlopen) | HIP branch on rocprofiler-sdk kernel-dispatch tracing; a clear "not available" message until then |
| driver API | `cudaGetDriverEntryPoint(ByVersion)` for `cuTensorMapEncodeTiled` | CUDA-only (TMA) |
| NCCL, cuFFT, cuRAND, CUB | none in the closure (grad: NCCL/cuRAND; omm/src: cuFFT/CUB) | deferred models only |

## colabfold-cpp

Only `cpp/af3/src/rigid.cuh` is device code in round one. `rigidAlignK` makes 256-thread blocks of 8 logical warps
and folds them with `__shfl_xor_sync(~0u, ..., 16..1)`. The xor offsets keep it correct on wave64. The only change is
the mask literal, which does not compile under HIP (the `*_sync` 64-bit mask `static_assert`). It uses the same
group-mask macro, with an `#ifndef` fallback to `0xffffffffu` so the header stays self-contained for its other
includers (bioemu2, ef2 and rfd4p samplers, and grad). `cpp/af3/src/scores.cuh` is host code. `cpp/rfd4p/src/generate.cuh`
belongs to the deferred rfd4p round.

Porter steps (ruling 3):
1. Clone AMD-Ecosystem/colabfold-cpp and create `moat-port` at `15a2135`. Commit the `rigid.cuh` change there and push.
2. In colabfold-cuda `moat-port`, make **one commit that touches only `.gitmodules`**: `url =
   https://github.com/AMD-Ecosystem/colabfold-cpp.git` (`branch = moat-port` may be added). Gitlink moves go in their
   own commits ("cpp: bump to <sha>"). Before pushing a gitlink, confirm the commit exists on the fork:
   `git ls-remote https://github.com/AMD-Ecosystem/colabfold-cpp moat-port`.
3. CUDA neutrality: the cpp change is identity on CUDA, so the URL commit changes only where the source comes from.
   At upstream delivery, the cpp PR goes first. The colabfold-cuda PR then reverts the `.gitmodules` commit and points
   the gitlink at upstream's merged cpp commit. Keeping it a single-file commit makes that revert trivial.
4. Recording: the gitlink is part of colabfold-cuda's tree, so `head_sha` pins the cpp commit, and any cpp change
   moves `head_sha` through a bump commit, which triggers revalidation. Every review and validation still records
   `colabfold-cpp moat-port @ <sha> (gitlink of colabfold-cuda <head_sha>)` in notes.md, after checking
   `git -C cpp rev-parse HEAD` against `git ls-tree HEAD cpp`.
5. Traps:
   - Never run `dev/check_cpp.sh push`: it pushes `cpp` HEAD to the submodule origin's `main`, which on our clone is
     the fork's mirror branch.
   - `dev/check_cpp.sh` (check) fails by design on our branch, because cpp is not at colabfold-cpp `main`.
   - `jargon.py --port` scans only colabfold-cuda's range. The cpp commits need a manual scan of
     `main..moat-port` in the cpp clone.
   - The fork pre-push freeze (`protect-fork`) covers only the colabfold-cuda clone.

## Risk list

1. **Capability values on HIP** (step 6). A gfx1201 card would take the sm_12x code paths and gfx90a the Hopper
   ones. This produces silent wrong dispatch, not a compile error. Every `ccOf()`/`ccMajor()` site is audited.
2. **Wavefront width.** The code's warp is 32 lanes everywhere and wave64 runs two warps per wavefront. Hazards:
   - absolute-lane `__shfl_sync` without width 32
   - `uint32_t` ballots
   - `__any_sync` deciding over 64 lanes
   - the full-wave mask trapping in debug builds
   - per-warp early `return` before a `__syncthreads()`, which on wave64 leaves half a wavefront at the barrier
   The emulated `mma`/`ldmatrix` fragments are 32-lane by construction and stay right with width-32 shuffles.
   Validate on both widths (gfx942 and gfx1100/gfx1201).
3. **Inline PTX** compiles in the HIP host pass (constraint checks), hence the device-arch macro covers both passes.
   New upstream PTX that is not under a guard is a compile error on HIP, which is loud and therefore good.
4. **Shared memory.** Kernels sized for 96-227 KB (`lim >= 96 * 1024`, `MaxDynamicSharedMemorySize` x10) must take
   their smaller-tile path on 64 KB LDS. T4 (64 KB) is upstream's model for that path. 160 KB on gfx950 may select
   paths no NVIDIA card with that limit ever ran.
5. **`__launch_bounds__(N, minBlocks)` (91 sites).** HIP reads the second argument differently (occupancy, not
   blocks per SM), so these can raise register spills on wave64. This affects performance, not correctness.
6. **FP8 formats.**
   - gfx942 is e4m3 **FNUZ**: max 240, a different bias, no negative zero, one NaN.
   - The code's power-of-two scales target 448 (`fp8msa.cuh:89`, `fp8pair.cuh:57`, `fp8host.cuh:32`, flash's P bound
     2^8.5 = 362, which exceeds 240). They need a per-format maximum, or values saturate.
   - gfx950 and gfx12 are OCP e4m3, matching NVIDIA.
   - gfx90a, gfx11 and gfx1151 have no FP8 matrix instructions, so `fp8Tensor()` must be false and the default
     path must equal `--no-fp8`.
7. **cuBLASLt features with no hipBLASLt counterpart** (table above). Dropping the reduction-scheme filter may
   introduce split-K nondeterminism. The `served` arm (a warm server must reproduce a cold fold) catches it.
8. **Numerics.** The gate holds AMD to the **A100 baseline**: `gate_baseline.gpu()` asks `nvidia-smi`, gets
   "unknown", and falls back to `gate-baseline.json`. Upstream itself notes that chaotic cases (AF3 "kitchen sink":
   69.52 on A100 vs 68.20 on GH200 from identical input) miss another card's baseline. On a miss, AMD's `--exact` agreement
   with the oracle (af2) or with an NVIDIA `--exact` fold decides whether it is arithmetic noise or a fault. Recording
   AMD per-card baselines needs jeff (open question 3). `--use_fast_math` -> FTZ only (step 2). The `--exact` path
   uses `CUBLAS_PEDANTIC_MATH`, which needs a working hipBLAS counterpart.
9. **Graph capture.** Every call inside the five capture regions must be capture-legal on HIP: no synchronous
   memset/memcpy, no `hipMalloc`, no pool trim. Capture mode is ThreadLocal.
10. **Memory pool.** The release threshold "never" plus `TrimTo` has had HIP defects: a threshold that was lost or
    over-trimmed, and a mempool-handle issue fixed in rocm-systems#18023. If memory behaves oddly, check the ROCm
    version first.
11. **APU (gfx1151).** `cudaDevAttrIntegrated` is true, so the GB10 memory accounting path applies. Cooperative launch
    co-residency on 20 CUs. On the laptop, only small validations run (6MRR-sized folds), and never stress loops.
12. **Volta-path speed.** The emulated `mma` is a `__noinline__` call with 16 shuffles. Gates will be slow until the
    matrix-core pass. Budget the fleet time.
13. **Sync cadence.** Upstream lands about 200 commits a week, colabfold-cpp moves too, and every merge touches
    kernels. See "Upstream sync".
14. **No Windows build upstream** (POSIX throughout). See open question 2.

## File-by-file change list (round one)

colabfold-cuda `moat-port`:
- `build.sh`: HIP toolchain branch, AMD arch detection, `gfx*` in `--archs`, HIP link line, per-backend default port
  list. The nvcc path is unchanged.
- `hip/` (new): shim headers (`cuda_runtime.h`, `cuda_fp16.h`, `cuda_bf16.h`, `cuda_fp8.h`, `cublas_v2.h`,
  `cublasLt.h`, `cuda.h`, `cupti.h`) plus one compat header (runtime, hipBLAS, hipBLASLt names, FP8 type mapping, warp
  group-mask macro and 32-lane ballot/any helpers).
- `af3/src/common.cuh`: device-arch macro, `ccOf()` HIP branch, `fp8Tensor()` HIP branch, the TMA entry-point fence,
  the TF32/pedantic library calls.
- `af3/src/flash.cuh`: guards -> macro; C++ shared loads in `ldsm*Emu`; width-32 `__shfl_sync`; `__any_sync`.
- `af3/src/{fp8kern,fused256,fusedtriangle,fusedtransition,triingemm,glu80,atom,elementwise,diffusion,trunk,
  pairtrack,sampler,sharded,confidence,structural,triblocked,tricontract,multigpu,af3.cu}`: mask literals, guards,
  tc5/glu90/cluster host fences, and tricontract's algorithm choice.
- `af3/src/profile.cuh`: HIP branch (rocprofiler-sdk).
- `af2/src/{af2.cu,evoformer,fast,flash2,fp8msa,fp8pair.cuh,globalattn,ops,outln,structure,templates,smallmsa}`:
  masks, guards, ballots, ccMajor sites, cuBLASLt preference.
- `omm/relax/{relax_gpu,lbfgs_gpu}.cuh`: masks, 1 asm, cooperative launch.
- `plm/esm2.cuh`: masks.
- `.gitmodules` (one commit) and the `cpp` gitlink.
- Docs: a ROCm build section in `README.md` (TheRock wheels; the documented command must work as written).

colabfold-cpp `moat-port`: `af3/src/rigid.cuh` (mask macro with fallback).

Untouched: featurisers, gates, `gate_baseline.py`, Python tools, every deferred port's sources. Shared headers that
deferred ports include, such as `af3/src/*.cuh`, are fixed once for everyone.

## Port order

- **P0** Fork clones. In `projects/colabfold-cuda/src`, set `origin` to the fork, add `upstream`, run
  `moatlib.py protect-fork`, and use `--recursive` with the cpp remote set to the cpp fork. Create both `moat-port`
  branches and the `.gitmodules` commit.
- **P1** Build. `build.sh` HIP branch, shims, compat header, device-arch macro, CUDA-only fences; cf-af2 and cf-af3
  compile and link for gfx942 and gfx1100. The CUDA compile check comes in the same round.
- **P2** `--exact` and then `--no-fp8` correct on wave64 and wave32: masks, ballots, ccOf, the library mapping,
  relax. Exit criteria:
  - the af2 oracle arm within `ORACLE_BOUND`
  - `--exact` agreement with an NVIDIA `--exact` fold of the same inputs
  - af2 and af3 gates (folds, served, multi, refusals) on the default path with `fp8Tensor()` false
  - `dev/test_trunk.py af2|af3`
- **P3** FP8 fast paths (ruling 2), per arch: FNUZ on gfx942; OCP on gfx950 and gfx1201; off on gfx90a, gfx11 and
  gfx1151, where `--no-fp8` is identical to the default (assert it). Steps:
  1. The hipBLASLt FP8 GEMM forms (the `CUDA_R_8F_E4M3` sites), with per-format scale maxima.
  2. The hand e4m3 `mma` kernels (`fp8kern.cuh`, flash8 `LF_FP8_ATTN`, `fp8msa.cuh`) on MFMA fp8 (gfx942/gfx950) and
     gfx12 WMMA fp8 builtins, through a small fragment layer. Each is A/B'd against its `--no-fp8` form and kept only
     where it wins, as upstream did for Hopper.
  3. Gates on the default path (FP8 on).
- **P4** (performance, after the gates pass) The matrix-core pass replaces the emulated f16 primitives in the hot
  kernels, reusing P3's fragment layer and measured per card. `--profile` via rocprofiler-sdk. Open question 4
  decides whether P4 blocks round one.

After round one validates, round two starts immediately (jeff: keep going), with **ef2**
(deferral `colabfold-cuda-ef2`). It starts from:
- round one's compat header, shims, build branch and mask macros; ef2 includes `af3/src/*.cuh`, which are already
  ported
- `cpp/af3/src/rigid.cuh`, already fixed
- the remaining ef2 work: `ef2/src/triin90.cuh` (wgmma, CUDA-only by ruling), TMA in ef2, 61 asm and 83 mma hits in
  ef2's own kernels, and `ef2/src/fp8tri.cu` (e4m3 triangle, P3's fragment layer)
- ef2 gate: `python3 ef2/gate.py`
ef2 unlocks msap, mfold, plm and bioemu2, which are built on ef2's kernels. Then rfd4p (colabfold-cpp `generate.cuh`)
and omm. grad comes last. Each stays under its registered deferral (ef2, bioemu2, rfd4p, msap, mfold, plm, omm, grad,
all ruled `defer`).

## Build commands

Linux (fleet hosts; TheRock `rocm[libraries,devel]` wheels in the job venv, or `/opt/rocm`):
```
git clone --recursive -b moat-port https://github.com/AMD-Ecosystem/colabfold-cuda
cd colabfold-cuda
bash build.sh af2 af3                        # HIP when hipcc is found and nvcc is not; arch from offload-arch
bash build.sh af2 af3 --archs="gfx942"       # explicit target(s)
bash build.sh featurise                      # host only, unchanged
```
`omm-relax` (by hand, as its README does): `hipcc -x hip -O3 -std=c++17 --offload-arch=<gfx> -Iomm/relax -o
omm/omm-relax omm/relax/relax_main.cu omm/relax/lbfgs/lbfgs.cpp` (the README gains the line).

CUDA no-regression compile (mi355 host nvcc 12.8), as upstream's own T4 rule asks:
```
bash build.sh af2 af3 --archs="70 75 80 89 90 100"
```

Windows: none upstream (open question 2).

## Test plan

Weights: `cpp/featurise/fetch-weights <model>` into `~/.cache/localfold`. The AF3 blob needs
`--accept-model-terms=alphafold3` (open question 1). The other AF3-lineage families (boltz2, helico, intellifold2,
mol1, openbind0, opendde, opendde_v2, protenix2, rosettafold3) have their own release terms and run through the same
cf-af3 binary.

GPU gates, per platform, at `head_sha`:
```
python3 af2/gate.py --tmp=<job dir>/af2-gate                    # folds, oracles, served, multi, refusals vs the A100 baseline
python3 af3/gate.py --tmp=<job dir>/af3-gate                    # 20 cases; --only=<families> until the AF3 terms ruling
python3 dev/test_trunk.py af2 --model=model_1_ptm               # --exact, --no-fp8, default: trunk exports agree
python3 dev/test_trunk.py af3 --model=<family>
./cf-af2 --exact ... / ./cf-af3 --exact ...                     # compared with an NVIDIA --exact fold of the same input
omm/relax test_gpu <clean.pdb>; test_relax <pred.pdb> <out.pdb>  # GPU energy/forces vs host double; one relax pass
./cf-af2 --relax ...                                             # end to end
./cf-af3 --gpus=2 ...                                            # mi300 only (8 GPUs): IPC path
```
The af2 oracle arm needs `af2/data-*/oracle` built by hand: `af2/export_input.mjs` plus `af2/oracle.py`, a JAX run in
float32 that works on CPU. Build them once, keep them in a job-independent directory, and record how in notes.md.

- **wave64:** linux-gfx942 (mi300) is the gate. linux-gfx90a (mi200) is the no-FP8 wave64 check. linux-gfx950
  (mi355) is the OCP FP8 check. All three run the full suite above.
- **wave32:** linux-gfx1100 (no FP8) and linux-gfx1201 (OCP FP8 via WMMA). Full suite.
- **windows-gfx1151 (laptop):** nothing in round one unless open question 2 rules a Windows build. Even then it gets
  only light af2 6MRR folds. Heavy work stays on the Linux fleet.
- **NVIDIA:** the nvcc compile above, required. Optionally, a V100 (Slurm, sm_70) af2 gate run as the reference for
  the same emulated path.

Non-GPU regression set:
- `bash build.sh featurise` (g++)
- the 16 `cpp/featurise/*_test.cpp`
- `omm/relax/test_ff.cpp`
- the gates' refusal arms
- the unchanged nvcc build

## Upstream sync

Base pinned at `1ca029d` / cpp `15a2135`. The porter does not chase upstream inside a phase. A sync **merge** (never
a rebase) of upstream `main` into `moat-port`, with cpp `main` merged into the cpp `moat-port` and the gitlink bumped,
happens at three points:
- the end of P1/P2
- the end of P3
- immediately before review
Rule: our cpp gitlink must always have upstream's pinned cpp commit as an ancestor.

After each merge:
- Rebuild. New unguarded PTX and new 32-bit `*_sync` masks fail the HIP compile, which is loud.
- Run a recorded census for the silent classes: new `ccOf()`/`ccMajor()` sites, `uint32_t` ballots,
  absolute-lane `__shfl_sync`, raw `__CUDA_ARCH__` guards, and new cuBLASLt attributes.
- Then re-run the gates.

Once a PR is open, sync rounds follow the normal fix/sync tooling. At this cadence, an early conversation with the
maintainer about carrying HIP in-tree is worth more than usual. That contact is a person's decision.

## ef2 round (2026-12-19)

Deferral `colabfold-cuda-ef2` ruled `now` and the ESMFold2 / ESM-C weights ruled usable by GMNGeoffrey on
2026-12-19. Scope of the round: cf-ef2 inference on HIP, correctness first; no native-MFMA ef2 kernels (the speed
ruling named af2 and af3; any ef2 speed work is GMNGeoffrey's call).

Done in the round (notes.md, "Porter round 2026-12-19: ... ef2 (ESMFold2) on HIP"):
- the HIP build (Hopper wgmma/TMA kernels stubbed on HIP as af3's `glu90.cuh`; `LF_CUDA_ARCH` guards so the
  emulated mma.sync paths are taken; the hand-written e4m3 MMA units kept off AMD; compatibility-header mappings);
- the FP8 e4m3 scale: 448 hard-coded at `ef2/src/trunk.cuh` (both transition-weight scales), `ef2/src/fp8tri.cuh`
  (the triangle tiles' scale search) and `plm/esmc.cuh` (the ESM-C tower's e4m3 scales) now `fp8Max()` (240 on
  gfx942's FNUZ, 448 elsewhere). No changed scale site is reached on gfx942 (or any AMD target) today, so this
  change is defensive;
- the short-of-room blocked triangle gated on `fp8Mma()` rather than `fp8Tensor()` (fix round, `adb904be`): its
  FP8 form launches the e4m3 `triIn256K`, whose body is compiled out on AMD, and its operands are unscaled.

FP8 is off on HIP by construction, not by a switch: ef2's e4m3 triangle and transition forms sit under its bf16
pair (`ef2Pair16`) and `bf16Mma()` branches, and `bf16Mma()` reads `ccMajor()`, 7 on HIP; the pair transition's
FP8 form under a bf16-stored pair (`PAIR16`) also needs a device whose multiprocessor holds the 8-warp up kernel
once but not twice, which no supported AMD target is (gfx942 and gfx12 take the 16-warp forms; gfx950 holds two);
the short-of-room blocked triangle's FP8 form is gated on `fp8Mma()`, false on HIP; the ESM-C e4m3 tower copy is
off on HIP (`towerFp8Possible`). So `--no-fp8` equals the default on AMD. On HIP the unsharded fused triangle
contractions take f16 operands; bf16 matrix products still run in the language model's pair MLP (`shim.cuh`), the
gfx950 pair transition on a bf16-held pair (`transition256`), and the sharded triangles (`mgtrunk.cuh`, which the
one-rank split of a released model takes on one GPU too). Default FP8 on HIP is cf-af2's (hipBLASLt). A bf16/FP8
fused-triangle fast path for ef2 is speed work.

Not runnable: the gate's oracle arm. It needs `ef2/data-*/oracle-f32att/` and a float32 weights bundle, made by
LocalFold's private tools (`tools/oracle/dump_esmfold2_confidence`, `export_weights.mjs` /
`tools/export_esmfold2_trunk.py`, from unpublished float32 bundles); none are in colabfold-cuda. `--exact` against
the A100 baseline stands in.

Speed, for later: on MI355X 89% of cf-ef2's kernel time is the C = 256 pair stack (`triIn256K`, `transitionUpK<256>`,
`triangleOutK<256>`), all on the emulated mma.sync path; af3's native C = 128 kernels do not apply as they are. The
diffusion token attention (D = 48) matches af3's `tokenRun` contract.

## Open questions (need jeff)

1. **AF3 weights terms.** May validation runs pass `--accept-model-terms=alphafold3` (DeepMind academic,
   non-commercial terms) for AMD's port validation? Without it, the six `af3-*` gate cases cannot run. The other 14
   cases and AF2 can.
2. **Windows gate.** Upstream has no Windows build at all (POSIX throughout, bash `build.sh`). Building one is new
   functionality, not a port. Suggest a waiver of the `windows` gate for this project; only a maintainer can approve it.
3. **Per-card baselines.** If a chaotic case misses the A100 baseline on AMD while `--exact` agrees with the oracle,
   may we record AMD per-card baselines (`gate.py --write`, `gate-baseline.<gpu>.json`, the way upstream does for
   GH200)? This would also need `gate_baseline.gpu()` to name AMD cards.
4. **Round-one exit.** Is performance (P4: matrix-core f16 path, `--profile`) part of round one, or does round one end
   at correct `--exact`, `--no-fp8` and FP8 with the emulated f16 path?
5. **Deferred models in surface accounting.** They are recorded `scoped_out` with their deferral ids, which lets round
   one alone reach `pr_ready`. If every model must land before any PR, they should be `owed` instead.
