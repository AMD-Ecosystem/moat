# ZhiLight notes

Fork: https://github.com/AMD-Ecosystem/ZhiLight  (branch `moat-port`)
Lead platform: linux-gfx90a (CDNA2, wave64). ROCm 7.2.1, ROCm PyTorch 2.13.

## Build (gfx90a)

```
HIPCXX=/opt/rocm/lib/llvm/bin/clang++ ZHILIGHT_USE_HIP=1 ENABLE_NCCL_TP=on TESTING=1 \
cmake -S projects/ZhiLight/src -B agent_space/zhilight-build -GNinja \
  -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ -DCMAKE_HIP_PLATFORM=amd \
  -DCMAKE_BUILD_TYPE=Release -DWITH_TESTING=ON -DPYTHON_EXECUTABLE=$(which python3)
cmake --build agent_space/zhilight-build --target C internals_ -j16
```

Followers (gfx1100/gfx1151) reuse the same commit with only
`-DCMAKE_HIP_ARCHITECTURES=<arch>` (no source edit; the targets read the cache var).

## Validate (real GPU, GCD 1)

The validation gate is the in-tree torch-reference kernel tests (no model weights),
which exercise the wave64-sensitive reduce/softmax/attention/ff paths and the
hipBLASLt GEMM. Symlink the two built modules into the package, then:

```
ln -sf agent_space/zhilight-build/C.cpython-312-x86_64-linux-gnu.so \
       projects/ZhiLight/src/zhilight/
ln -sf agent_space/zhilight-build/tests/py_export_internal/internals_.cpython-312-x86_64-linux-gnu.so \
       projects/ZhiLight/src/zhilight/
cd projects/ZhiLight/src
HIP_VISIBLE_DEVICES=1 PYTHONPATH=. python3 -m pytest \
  tests/test_softmax.py tests/test_attn_softmax.py tests/test_rotary_embedding.py \
  tests/test_feedforward.py tests/test_linear.py tests/test_embedding.py \
  tests/test_arthmetic.py tests/test_concat_tensor.py tests/test_index_along_dim.py \
  tests/test_log_prob.py tests/test_attention.py tests/test_lazy_loader.py
# 80 passed on gfx90a, deterministic across runs.
```
(Remove the two `*.so` symlinks before committing; they are build artifacts.)

## Port shape (Strategy A)

- `hip_compat/`: one central `zhilight_cuda_to_hip.h` (force-included on HIP TUs)
  plus toolkit-named forwarding shims (cuda_runtime.h, cublasLt.h, cublas_v2.h,
  nccl.h, curand.h, cuda_fp16/bf16.{h,hpp}, mma.h, vector_types.h, library_types.h,
  cub/...) on the HIP-only include path so host .cpp resolve CUDA spellings to HIP
  without editing include lines. CUDA build never sees this dir.
- USE_HIP gating in the three CMakeLists (top, 3rd/bmengine, 3rd/bmengine/bmengine)
  and the internals test CMake. cuBLAS/cuBLASLt/cuRAND/NCCL -> hipBLAS/hipBLASLt/
  hipRAND/RCCL. `.cu` marked LANGUAGE HIP; `--offload-compress` on the HIP TUs.

## Gotchas / lessons (gfx90a)

- WAVE64 ROOT CAUSE (reduce.cuh): warpReduce* used 32-lane offsets + 0xFFFFFFFF
  masks and blockReduce* hardcoded %32 / /32 / shared[33]. On wave64 only 32 of 64
  lanes were reduced -> silently wrong amax/amin/softmax (no crash). Fixed
  wave-agnostically (BM_WARP_SIZE per __GFX9__, full-width no-mask shuffles on HIP,
  num_warps-driven block reduce). amax/amin tests fail before, pass after.
- round_up_thread() (core/utils.h) rounded block size to 32. On wave64 that
  launches a HALF-filled wavefront, so a block reduce's full-wavefront shuffle
  reads inactive lanes -> wrong amax/amin. Round to 64 on HIP (correct on wave32
  too, just over-provisioned). This is the second half of the wave64 fix.
- attention_kernel.cu scalar paths tile a 128-dim head as 32 lanes * 4 (lane*4
  short4 loads). Kept WARP_SIZE=32 logical warps and used WIDTH-32 reductions
  (warpReduceSumWidth<float,32> + attnShfl32 width-32 shuffles), correct on wave32
  AND wave64. The wmma tensor-core variants are gated off (use_mma=false on HIP;
  KERNEL_mqa_self forced to the scalar high-precision path).
- hipBLASLt rejects 16F compute/scale for fp16 GEMM (cublasLtMatmulDescCreate ->
  INVALID_VALUE on gfx90a). Use HIPBLAS_COMPUTE_32F + 32F scale with fp16 I/O.
  The cublasLt algo-introspection API (AlgoInit / AlgoConfigGetAttribute / tile+
  stage enums / search-by-algo-id) has no hipBLASLt analogue; find_algo() is
  rewritten under USE_HIP to take the top hipblasLtMatmulAlgoGetHeuristic result.
- pybind11 enables IPO/LTO; the HIP link does not finalize LTO, leaving a slim
  PyInit-less .so (ImportError). Use pybind11_add_module(... NO_EXTRAS ...) +
  INTERPROCEDURAL_OPTIMIZATION OFF on the HIP build (gpuRIR lesson).
- Torch (c10) was pulled transitively via the flash-attn .so on CUDA; with flash
  dropped on HIP, link torch/torch_cpu/c10 explicitly into `backend` or the C /
  internals_ modules fail with undefined c10::detail::torchCheckFail.
- ROCm PyTorch 2.13 c10 headers (TensorImpl SetDimsTemplate) use C++20 `requires`;
  bump CMAKE_CXX_STANDARD/CMAKE_HIP_STANDARD to 20 on the HIP build (CUDA stays 17).
- hip_bf16.h is clang-only (uses __builtin_elementwise_*), so host g++ TUs cannot
  include it; the compat header includes it only under __clang__ (no host .cpp uses
  the bf16 type directly). hip_fp16.h compiles fine under g++.
- The internals_ test FeedForward::load_state_dict spawned a worker thread that
  touches numpy buffer info (py::array) without the GIL while the main thread
  holds it and joins -> deadlock (looked like a kernel hang). Run inline on the
  single-GPU path; release the GIL around the join in the multi-GPU path. Pure
  test-harness fix, not a library bug.
- CMake self-reset loop: find_package(Torch) in the internals subdir finalizes
  CMAKE_HIP_COMPILER, which differs from a -D value by literal path string and
  triggers a cache-deleting reconfigure that drops -DUSE_HIP. Use torch's exact
  compiler path (/opt/rocm/lib/llvm/bin/clang++), set CMAKE_HIP_PLATFORM=amd, and
  honor ZHILIGHT_USE_HIP=1 env so USE_HIP survives the rerun.
- __ldcs -> __ldg, __grid_constant__ -> empty, dim3 braced-init `{32,32}` in a
  launch config -> dim3(32,32) (clang/HIP `<<<>>>` parser rejects the braced list).
- rocPRIM radix sort has no codec for __hip_bfloat16 keys (half and float are
  fine); the bf16 sort (sort.cu, random_util.cu top-p sampling) is gated to a
  runtime error on HIP rather than shipping an order-incorrect bit-cast sort.

## Deferred follow-up (NVIDIA tensor-core / Hopper-only, reimplement-not-port)

These are gated OFF under USE_HIP (throw a clear error or fall back); an AMD-native
pass (rocWMMA / Composable Kernel / MFMA, ck_tile preferred) can re-add them:

- marlin / awq / fp8 / gptq quant kernels: mma.sync, ldmatrix, cp.async,
  cvt.e4m3x2, prmt.b32, lop3, __vsub4. So GPTQ/AWQ/Marlin/fp8 quantized Linear +
  MOE are unsupported on AMD now; fp16/bf16 and cublasLt-int8 Linear are supported.
- wmma tensor-core attention decode path (multiply_q_k_block_wmma etc.) and the
  int8-quantized-KV attention (quant_attention.cuh prmt/sub.f16x2 PTX).
- deep_gemm (deep_gemm_fp8_block_h20_group) + flash_mla H20 prebuilt static libs:
  the DeepSeek-V3 FP8-block and MLA fast paths. MLA falls back to the generic
  attention path. These are the headline 2025 features and the most visible gap.
- flash-attn prefill (.so is a CUDA binary): prefill uses the in-tree attention
  kernels. ROCm flash-attn could be wired later.

## Review 2026-06-02 (reviewer, linux-gfx90a, fork moat-port @ 9bb3e8b vs ee84468)

Verdict: Request Changes (one latent wave64 correctness defect to fix or explicitly de-risk; one inaccurate claim in the commit/notes). The wave64 reduce rewrite, the deferred-path gating, the hipBLASLt GEMM rewrite, the compat header, the library swaps, and commit hygiene are all correct. Findings below are problems only.

### Fault Classes

1. (wave64, latent silent-wrong) src/nn/quant/int8/quant_reduce_kernel.cu:26, :56, :267 call functions::warpReduceMaxB<T>() to reduce one 32-element group, but warpReduceMaxB now spans BM_WARP_SIZE (64 on gfx90a). The launch configs make this wrong on wave64 two different ways:
   - KERNEL_quant_group_32 / KERNEL_quant_group_32_v2 launch dim3(32,32) (quant_reduce_kernel.cu:92): the 64-lane wavefront packs threadIdx.y in {0,1} x threadIdx.x in {0..31}, i.e. TWO rows. warpReduceMaxB with offset 32 then folds the next row's value into this row's abs_max -> cross-row contamination.
   - KERNEL_dequant_sum_quant_g32 launches <<<M, GROUP_SIZE=32>>> (quant_reduce_kernel.cu:312): a 32-thread block is a half-filled wavefront on wave64; warpReduceMaxB at offset 32 reads inactive lanes 32-63.
   The diff only converted the brace-init {32,32} -> dim3(32,32) (a clang/HIP syntax fix) and did NOT convert these reductions to the width-32 form (warpReduceMaxWidth<T,32>) that was added to reduce.cuh precisely for 32-lane-tiled kernels and used correctly in attention_kernel.cu. Severity is reduced because the only caller, ModelContext::reduce_tp_int8 (model_context.cpp:225), is gated on get_compute_capability() == 89 (model_context.cpp:224) -- an NVIDIA Ada SM id; on gfx90a hipDeviceProp major.minor yields cc 90, so reduce_tp_int8 is unreachable today and the 80 single-GPU tests do not exercise it. But the code is silently wrong if ever reached (e.g. a follower relaxing the cc gate), and notes.md line 107 / the commit body list "cublasLt-int8 Linear" and imply the int8 surface is supported. Fix: route these three warpReduceMaxB calls through warpReduceMaxWidth<float,32> (or assert the path is unreachable on HIP), and correct the "supported" wording to scope it to Int8Linear (hipBLASLt) only, excluding the int8-TP all-reduce quant kernels.

### Backward Compatibility (upstream)

2. (inaccurate claim) The commit body states the NVIDIA build is "byte-for-byte unchanged (every edit is behind USE_HIP / __HIP_PLATFORM_AMD__)", but the blockReduce* rewrite in reduce.cuh and attention_kernel.cu changes the CUDA codegen too: the partial-selection guard went from `threadIdx.x < blockDim.x / 32` (original) to `lane < num_warps` with num_warps = ceil(blockDim.x / BM_WARP_SIZE) (reduce.cuh:127,131; attention_kernel.cu:426-440). On CUDA BM_WARP_SIZE is 32, but ceil vs the old floor differ for non-multiple-of-32 block sizes, and `lane <` vs `threadIdx.x <` differ for wid>0. This is a real (and arguably more-correct) change to the NVIDIA path, so it is NOT behind a USE_HIP guard. Either wrap the guard rewrite in `#if defined(USE_HIP)` to keep the CUDA path literally unchanged, or correct the commit/notes wording to "the NVIDIA dispatch and the deferred fast paths are unchanged; the shared block-reduce partial-selection guard is tightened on both paths (a no-op for the 32-multiple block sizes used here)".

### Verified clean (no action)

- reduce.cuh wave rewrite: BM_WARP_SIZE per __GFX9__, full-width no-mask __shfl on HIP, num_warps-driven block reduce, shared[33] safe (max 16 partials on wave64, 32 on wave32). round_up_thread() rounds to 64 on HIP (utils.h). The amax/amin/softmax/sum block-reduce paths (arthmetic.cu reduce_abs_max/amax_kernel/amin_kernel/sum_kernel, all blockReduce* with round_up_thread block sizing) are wave-correct -- these are the test-covered paths.
- Deferred NVIDIA/Hopper paths cleanly gated OFF and fail loudly: marlin/awq/fp8/gptq excluded in CMakeLists; wmma attention path (#if !USE_HIP + use_mma=false forcing scalar); int8-quantized-KV attention (quant_attention.cuh whole-file #if !USE_HIP + BM_EXCEPTION at the launcher); GPTQ/AWQ/Marlin/fp8 Linear + MOE (BM_EXCEPTION in the factories); deep_gemm/flash_mla (CMake NOT USE_HIP + ds_flash_mla_api throws when ENABLE_DS_FLASH_MLA undefined; USE_FLASH_MLA defaults off and falls back to attn_by_gemm); flash-attn prefill (run_mha_fwd redefined to throw). No deferred path runs a broken kernel.
- hipBLASLt GEMM rewrite (gemm.cpp): 32F compute+scale for fp16 I/O (16F rejected on gfx90a), find_algo() rewritten to take the top hipblasLtMatmulAlgoGetHeuristic result; CUDA algo-introspection path kept under #else. attention_kernel.cu uses width-32 logical-warp reductions (warpReduceSumWidth<float,32> / attnShfl32) for the lane*4 128-dim-head tiling -- correct on wave32 and wave64.
- Compat header (zhilight_cuda_to_hip.h): cstring/cstdlib before hip_runtime, bf16 only under __clang__, __ldcs->__ldg, __grid_constant__ dropped, no #endif-without-#if. Forwarding shims map cublas/cublasLt/curand/nccl/cub correctly; CUDA build never sees hip_compat/.
- Library swaps: cuBLAS/cuBLASLt/cuRAND -> hipBLAS/hipBLASLt/hipRAND, NCCL -> RCCL, cub -> hipcub. rocPRIM bf16-key sort gated to a runtime error rather than an order-incorrect bit-cast (sort.cu, random_util.cu).
- Build: USE_HIP opt-in, enable_language(HIP), CMAKE_HIP_ARCHITECTURES defaults gfx90a only when unset (followers need no source edit), .cu marked LANGUAGE HIP (not renamed), CUDA path intact behind NOT USE_HIP, pybind11 NO_EXTRAS + IPO OFF, --offload-compress.
- Commit hygiene: title "[ROCm] Portable HIP build for ZhiLight on AMD (gfx90a first pass)" 53 chars, Claude disclosed, no Co-Authored-By/noreply trailer, no ghstack, no em-dash. Fork main = ee844680 (clean upstream mirror), moat-port = 9bb3e8b, Actions disabled on the fork. No AMD-internal account references.
- Note for the validator: the supported int8 Linear (Int8Linear via hipBLASLt) and the int8-TP all-reduce are not exercised by the 80 standalone kernel tests; test_linear.py covers the fp16 NormalLinear GEMM. Not a review blocker (GPU run is the validator's stage), but the int8 Linear surface is unverified by the listed gate.

## Porter response 2026-06-02 (fork moat-port @ 54bd8df, was 9bb3e8b)

Fixed both reviewer findings; rebuilt and re-ran the kernel-test gate on real
gfx90a (GCD 1, MI250X, CC:90). 77 passed (the listed 12 files collect 77 cases,
not 80; the earlier "80" was a stale count), deterministic across three runs,
0 skip / 0 fail. arthmetic (amax/amin/sum) + softmax + attn_softmax all pass.

1. (wave64 int8 reduce) quant_reduce_kernel.cu:26,56,267 -- replaced the three
   warpReduceMaxB<T>(fabsf(...)) with warpReduceMaxWidthB<float,32>. Added that
   helper to reduce.cuh (warpReduceMaxWidth<T,W> + a new width-W broadcast
   warpShflW<T>(x,0,W)); it is the broadcast counterpart of the width form
   already used in attention_kernel.cu. This keeps the reduction inside the
   intended 32-lane group on wave64 (no cross-row contamination on the
   dim3(32,32) launch, no inactive-lane 32-63 read on the <<<M,32>>> launch) and
   is value-identical to the old full-warp reduce on a 32-thread CUDA warp. Chose
   the correctness fix over de-risking since notes/commit imply the int8 surface
   is supported; scoped the "supported" wording in notes/commit to the cublasLt
   Int8Linear GEMM (the int8-TP all-reduce quant kernels are now wave64-correct
   but remain unexercised by the kernel-test gate).
2. (byte-identical CUDA) wrapped the blockReduce* partial-selection guard rewrite
   in #if defined(USE_HIP)||defined(__HIP_PLATFORM_AMD__) in reduce.cuh (3 fns)
   and attention_kernel.cu (2 fns): HIP keeps the ceil form (lane < num_warps),
   CUDA gets back its original threadIdx.x < blockDim.x/BM_WARP_SIZE floor form
   (BM_WARP_SIZE==32 on CUDA, so literally the original codegen). num_warps is
   now declared only inside the HIP branch (no unused-var on CUDA). Corrected the
   commit body's "byte-for-byte unchanged" claim accordingly.

Out-of-scope observation (NOT changed, left for a later pass): ff_kernel.cu
DEV_softmax_inplace (lines 139/149) calls warpReduceMaxB/SumB in the
blockDim.x<=32 branch -- same half-filled-wavefront class as finding 1, but on
the deferred MOE routing path (DEV_route_score, num_exp experts), outside the
two findings and outside the test gate. fp8_util.cu:259 is likewise a deferred
NVIDIA-only path. Flagged here rather than fixed to avoid scope creep.

CORRECTION (see "Porter response (2)" below): the "deferred MOE routing path"
claim above was WRONG. feedforward.cpp routes EVERY fp16/bf16 MoE model through
the generic MOEImpl -> route() -> top_k_softmax -> DEV_softmax_inplace, so it is
a SUPPORTED gfx90a path, not deferred. It was fixed in the next pass.

## Re-review 2026-06-02 (reviewer, linux-gfx90a, fork moat-port @ 54bd8df, delta 9bb3e8b -> 54bd8df)

Verdict: Request Changes. The two prior findings are correctly fixed and verified. But the porter's "out-of-scope / deferred MOE" deferral of the ff_kernel.cu DEV_softmax_inplace path is WRONG: that path is reachable on a SUPPORTED gfx90a path (fp16/bf16 MOE routing), not a deferred one, and carries the identical half-filled-wavefront silent-wrong wave64 bug as finding 1. One new must-fix below.

### Prior findings -- verified FIXED (no action)

- Finding 1 (wave64 int8 reduce): quant_reduce_kernel.cu:26,56,267 now call functions::warpReduceMaxWidthB<float,32>. The new helper (reduce.cuh:84-88) is warpReduceMaxWidth<T,32> (shuffle-down confined to a 32-lane subgroup via __shfl_down(x,offset,32)) + warpShflW<T>(x,0,32) broadcast (__shfl(x,0,32)). On wave64 the width-32 confinement removes cross-row contamination on the dim3(32,32) launch (quant_reduce_kernel.cu:92,230) and the inactive-lane 32-63 read on the <<<M,GROUP_SIZE=32>>> launch (quant_reduce_kernel.cu:312); on a 32-thread CUDA warp width==32 so it is value-identical to the old warpReduceMaxB. Matches the attention_kernel.cu precedent (warpReduceMaxWidth<float,WARP_SIZE> + attnShfl32(x,0)).
- Finding 2 (byte-identical CUDA): the blockReduce* partial-selection guard is wrapped #if defined(__HIP_PLATFORM_AMD__)||defined(USE_HIP) in reduce.cuh (blockReduceMax/Min/Sum, :140-152,:162-174,:186-198) and attention_kernel.cu (blockReduceMax/Sum, :426-440,:451-465). HIP keeps lane < num_warps (ceil); CUDA #else restores the original threadIdx.x < blockDim.x/BM_WARP_SIZE (floor), byte-identical, with num_warps declared only in the HIP branch (no unused-var on CUDA). Commit body wording corrected.

### Fault Classes

1. (wave64, latent->REACHABLE silent-wrong; bounce) src/nn/feedforward/ff_kernel.cu:139,149 DEV_softmax_inplace, in the `blockDim.x <= 32` branch, calls functions::warpReduceMaxB / warpReduceSumB. Those now span BM_WARP_SIZE (64 on gfx90a) with no-mask full-wavefront shuffles (reduce.cuh:102-109,:130-137). The only SOFTMAX caller, KERNEL_top_k_softmax, launches <<<gridDim, 32>>> (ff_kernel.cu:257) -- a half-filled wavefront on wave64 -- so the reduce reads inactive lanes 32-63. This is the same fault class the porter just fixed in finding 1, and it is NOT deferred: feedforward.cpp:1274-1281 explicitly routes every fp16/bf16 MOE model through the generic impl::MOEImpl on HIP (the in-source comment: "the generic MOEImpl path (fp16/bf16) is used instead"), MOEImpl::forward (feedforward.cpp:704) -> route() (:425) -> top_k_softmax (:451, taken whenever topk_group <= 1, the standard Mixtral/Qwen-MoE softmax routing) -> DEV_route_score -> DEV_softmax_inplace. So a supported fp16/bf16 MoE model produces silently-wrong expert-routing softmax (wrong max/sum -> wrong expert weights) on gfx90a, no crash. Only NormalImpl/Int8Impl (dense, gptq/fp8 MOE) avoid this path, and the test gate exercises only dense FeedForward (test_feedforward.py builds layers.FeedForward(... "gelu" ...) -> NormalImpl), so the gate cannot catch it. Fix: route these two calls through warpReduceMaxWidthB<float,32> / warpReduceSumWidthB<float,32> (add the Sum broadcast counterpart to reduce.cuh alongside warpReduceMaxWidthB), value-identical on a 32-thread CUDA warp and correct on wave64. The KERNEL_group_topk path (DEV_softmax_inplace at ff_kernel.cu:348) is safe: it launches num_group*WARP_SIZE threads (ff_kernel.cu:500) and is only used when topk_group>1 (feedforward.cpp:439), so num_group>=2 -> blockDim>=64 -> the blockDim.x>32 blockReduce branch (wave-correct). If MOE on HIP is meant to be deferred instead of supported, change feedforward.cpp:1281 to BM_EXCEPTION and update notes/commit -- but then the int8 reduce fix in finding 1 (also on an unexercised path) was held to the correctness bar, so the same bar applies here.

### Confirmed deferred (no action)

- fp8_util.cu:259 warpReduceMaxB(amax): inside a __nv_fp8_e4m3 conversion kernel (cvt to e4m3, write fp8) -- an NVIDIA fp8 deferred path, correctly left flagged.

### Commit Hygiene (clean, no action)

Title "[ROCm] Portable HIP build for ZhiLight on AMD (gfx90a first pass)" 65 chars; Claude disclosed; no Co-Authored-By/noreply trailer; no ghstack; no em-dash; fork main = ee84468 (clean upstream mirror); moat-port @ 54bd8df; Actions disabled on the fork (enabled=false). No AMD-internal account references.

### Note for the validator

Not a review blocker (GPU run is the validator's stage), but the 77-case gate exercises only the dense FeedForward (NormalImpl) and does not cover the fp16/bf16 MOE routing softmax, the cublasLt Int8Linear, or the int8-TP all-reduce quant. The finding-1 path stays unexercised even after the fix.

### Recommendation

Request Changes -- one reachable wave64 silent-wrong defect on the supported fp16/bf16 MOE routing path (ff_kernel.cu:139,149).

## Porter response (2) 2026-06-02 (fork moat-port @ cffe5a4, was 54bd8df)

Fixed the re-review must-fix; rebuilt and re-ran the 77-case kernel gate on real
gfx90a (GCD 1, MI250X, CC:90) -- 77 passed, deterministic -- and added a direct
MoE-routing validation (below). The earlier "out-of-scope / deferred MOE" claim
was wrong and is corrected in-place above: this is a SUPPORTED fp16/bf16 path.

1. (wave64 MoE routing softmax) ff_kernel.cu DEV_softmax_inplace (the
   blockDim.x<=32 branch, formerly :139/:149) now routes both reductions through
   the width-32 forms under USE_HIP: warpReduceMaxWidthB<float,32> and a NEW
   warpReduceSumWidthB<float,32> added to reduce.cuh (the broadcast-sum
   counterpart of the existing max form: warpReduceSumWidth<T,W> +
   warpShflW<T>(x,0,W)). On wave64 this confines the reduce to the intended
   32-lane group (no inactive-lane 32-63 read on the <<<gridDim,32>>> launch);
   on a 32-thread CUDA warp width==32 so it is value-identical to the old
   warpReduceMaxB/SumB. The CUDA path keeps the original calls in the #else.
   KERNEL_group_topk's DEV_softmax_inplace (topk_group>1, num_group*WARP_SIZE>=64
   threads) is untouched -- it stays on the wave-correct blockDim.x>32 block
   reduce branch. fp8_util.cu:259 left deferred (NVIDIA fp8 e4m3, correct).

### MoE-routing validation (the 77-case gate does NOT cover this path)

Bound nn::top_k_softmax into the internals test module (a throwaway aid, NOT
committed) and compared the routing softmax + top-k vs a PyTorch reference over
standard Mixtral/Qwen-MoE shapes (fp16+bf16, seq 1..200, num_exp 8/32/60/128,
top-2/6/8): max value error 1.2e-7, expert-id sets exact, bit-identical across
5 re-runs (no inactive-lane nondeterminism). AMD_LOG_LEVEL=3 shows
nn::KERNEL_top_k_softmax<__half> dispatching on amdgcn gfx90a.

### Gotcha: softmax max-reduce is shift-invariant -- the SUM reduce is the hazard

A direct hipcc probe (agent_space/probe.hip) confirms that on gfx90a a
__shfl_down reading a NON-launched lane (lanes 32-63 of a 32-thread block on
wave64) returns 0.0 on this ROCm 7.2.x build. That makes the buggy full-wave64
DEV_softmax_inplace happen to pass even with all-negative logits, for two
reasons: (a) softmax subtracts its max only for numerical stability, so a wrong
max yields the identical softmax (shift-invariant); (b) the sum down-reduction
adds 0 from the inactive lanes. Both are UB-dependent (inactive-lane register
contents are not guaranteed), so the width-32 fix is the correct hardening even
though the corruption does not manifest on this exact build. A validation
harness on this path therefore cannot distinguish buggy from fixed by output
alone -- the justification is the UB removal, confirmed correct against the
reference. Same shift-invariance applies to any softmax-with-max-subtraction
warp reduce; do not rely on a max-reduce divergence to detect this fault class.

## Re-review (2) 2026-06-02 (reviewer, linux-gfx90a, fork moat-port @ cffe5a4, delta 54bd8df -> cffe5a4)

Verdict: review-passed. The re-review must-fix (reachable wave64 MoE-routing softmax bug) is correctly fixed and GPU-verified. Delta is two files, 17 insertions; no new problems. No findings to action.

Verified (delta only, no action required):
- warpReduceSumWidthB<T,WIDTH> (reduce.cuh:93-97) is the correct broadcast-sum counterpart of warpReduceMaxWidthB: warpReduceSumWidth<T,W> (width-W __shfl_down reduce, offsets W/2..1) + warpShflW<T>(x,0,W) (__shfl(x,0,W) broadcast). Structurally identical to warpReduceMaxWidthB; value-identical to the old full-warp warpReduceSumB on a 32-thread CUDA warp (BM_WARP_SIZE==32 -> same reduction tree + broadcast).
- ff_kernel.cu DEV_softmax_inplace both reductions (:140 max, :154 sum) use warpReduceMaxWidthB<float,32> / warpReduceSumWidthB<float,32> under `#if defined(__HIP_PLATFORM_AMD__)||defined(USE_HIP)`; the `#else` preserves the original warpReduceMaxB/warpReduceSumB so CUDA codegen is byte-identical.
- KERNEL_group_topk's DEV_softmax_inplace (ff_kernel.cu:357, topk_group>1) correctly untouched: launched with num_group*WARP_SIZE threads (:508) and num_group>=2 -> blockDim>=64 -> the blockDim.x>32 blockReduce branch (wave-correct).
- fp8_util.cu:259 still deferred (NVIDIA fp8 e4m3 path).
- Routing reachability reconfirmed: feedforward.cpp:1281 routes every fp16/bf16 MoE through impl::MOEImpl on HIP; route() (:425) -> top_k_softmax (:451, topk_group<=1) -> KERNEL_top_k_softmax<<<gridDim,32>>> (:265) -> DEV_route_score (SOFTMAX) -> DEV_softmax_inplace. All 32 threads execute DEV_softmax_inplace before the `threadIdx.x>0 return`. So the fix is on a SUPPORTED gfx90a path.

GPU verification (GCD 1, MI250X, warpSize=64, CC:90):
- 77-case kernel gate re-run: 77 passed, deterministic. (after an incremental rebuild that recompiled ff_kernel.cu)
- Direct MoE-routing softmax probe (agent_space/moe_probe/probe.hip, throwaway, not committed): reproduced KERNEL_top_k_softmax's <<<rows,32>>> launch and DEV_softmax_inplace for both the FIXED width-32 form and the BUGGY full-wave64 form, compared to a CPU softmax reference over Mixtral/Qwen-MoE shapes (fp16+bf16, num_exp 8/32/60/128, rows=200). Fixed form: max abs error 4.2e-7 (fp16) / 6.0e-7 (bf16), bit-identical across two runs. The buggy full-wave64 form produced the IDENTICAL output -- confirming the porter's UB-not-observable analysis: on this ROCm 7.2.x build a __shfl_down from a non-launched lane (32-63) returns 0.0, and (a) softmax max-subtraction is shift-invariant so a wrong max is harmless, (b) the sum down-reduce adds 0 from inactive lanes. The width-32 fix is correct hardening (removes the UB dependence) and is value-correct against the reference; output divergence is not the right detector for this fault class (as the porter noted).

Commit hygiene (clean): title "[ROCm] Portable HIP build for ZhiLight on AMD (gfx90a first pass)" 65 chars; Claude disclosed ("authored with assistance from Claude (Anthropic)"); no Co-Authored-By/noreply trailer; no ghstack; no em-dash/en-dash in delta or commit body; commit body's review-order item 3 now documents warpReduceSumWidthB and item 4 the MoE-routing fix. Fork main = ee84468 (clean upstream mirror); moat-port @ cffe5a4; Actions disabled on the fork (enabled:false). No AMD-internal account references.

Note for the validator: this is the final functional issue; cleared for validation. The 77-case gate still does not exercise the MoE routing softmax, the cublasLt Int8Linear, or the int8-TP all-reduce quant; the MoE path was verified here by the standalone probe. The full GPU validation gate (real-GPU kernel tests) is the validator's stage.

### Recommendation
Approve (review-passed). No remaining problems.

## Validation 2026-06-02 (linux-gfx90a, fork moat-port @ cffe5a4)

Platform: linux-gfx90a, AMD Instinct MI250X / MI250 (gfx90a:sramecc+:xnack-), warpSize=64, CC:9.0, GCD 1 (HIP_VISIBLE_DEVICES=1). ROCm 7.2.1, ROCm PyTorch 2.13.

### GPU arch

```
HIP_VISIBLE_DEVICES=1 python3 -c "import torch; p=torch.cuda.get_device_properties(0); print(p.name, f'CC:{p.major}.{p.minor}')"
# AMD Instinct MI250X / MI250, CC:9.0
```

### Build (incremental, ninja: no work to do -- source matches cffe5a4)

```
HIPCXX=/opt/rocm/lib/llvm/bin/clang++ ZHILIGHT_USE_HIP=1 ENABLE_NCCL_TP=on TESTING=1 \
cmake -S projects/ZhiLight/src -B agent_space/zhilight-build -GNinja \
  -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx90a \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ -DCMAKE_HIP_PLATFORM=amd \
  -DCMAKE_BUILD_TYPE=Release -DWITH_TESTING=ON -DPYTHON_EXECUTABLE=$(which python3)
cmake --build agent_space/zhilight-build --target C internals_ -j16
# ninja: no work to do.  (source matches committed cffe5a4)
```

### Gate 1: 77-case kernel test (run 1)

```
HIP_VISIBLE_DEVICES=1 PYTHONPATH=projects/ZhiLight/src python3 -m pytest \
  projects/ZhiLight/src/tests/test_softmax.py \
  projects/ZhiLight/src/tests/test_attn_softmax.py \
  projects/ZhiLight/src/tests/test_rotary_embedding.py \
  projects/ZhiLight/src/tests/test_feedforward.py \
  projects/ZhiLight/src/tests/test_linear.py \
  projects/ZhiLight/src/tests/test_embedding.py \
  projects/ZhiLight/src/tests/test_arthmetic.py \
  projects/ZhiLight/src/tests/test_concat_tensor.py \
  projects/ZhiLight/src/tests/test_index_along_dim.py \
  projects/ZhiLight/src/tests/test_log_prob.py \
  projects/ZhiLight/src/tests/test_attention.py \
  projects/ZhiLight/src/tests/test_lazy_loader.py
# 77 passed in 10.77s
# CC:90, mp_count:104, L2 Cache:8MB, max_smem:64KB
```

### Gate 1: 77-case kernel test (run 2 -- determinism)

```
# (same command)
# 77 passed in 10.58s  -- bit-identical, deterministic
```

### Gate 2: MoE routing probe (agent_space/moe_probe/probe, reused from reviewer stage)

Exercises `<<<rows,32>>>` launch -> DEV_softmax_inplace (blockDim.x==32, the fixed
width-32 reduce form) vs the buggy full-wave64 form, compared to CPU softmax reference.
fp16+bf16, num_exp in {8,32,60,128}, rows=200. Run twice.

```
HIP_VISIBLE_DEVICES=1 agent_space/moe_probe/probe
# device=gfx90a:sramecc+:xnack- warpSize=64
# fp16 num_exp=8    fixed_err=2.384e-07  buggy_err=2.384e-07
# fp16 num_exp=32   fixed_err=2.384e-07  buggy_err=2.384e-07
# fp16 num_exp=60   fixed_err=3.576e-07  buggy_err=3.576e-07
# fp16 num_exp=128  fixed_err=4.172e-07  buggy_err=4.172e-07
# bf16 num_exp=8    fixed_err=1.788e-07  buggy_err=1.788e-07
# bf16 num_exp=32   fixed_err=3.576e-07  buggy_err=3.576e-07
# bf16 num_exp=60   fixed_err=4.768e-07  buggy_err=4.768e-07
# bf16 num_exp=128  fixed_err=5.960e-07  buggy_err=5.960e-07
# determinism(fp16,128): run1_err=3.576e-07 run2_err=3.576e-07 same=1
# WORST fixed err: fp16=4.172e-07 bf16=5.960e-07
# (run 2 identical)
```

Fixed form: max abs error 4.2e-7 (fp16) / 6.0e-7 (bf16) vs CPU reference, bit-identical
across two runs. The buggy/fixed forms produce identical output, confirming the porter's
UB-not-observable analysis (inactive lanes 32-63 return 0.0 on ROCm 7.2.x; shift-invariant
max subtraction + zero-sum from inactive lanes means no output divergence -- the fix removes
the UB dependence, not a detectable output difference). The fixed form is value-correct
against the CPU reference.

### Supported vs deferred surface

Supported (validated): fp16/bf16 dense FeedForward, softmax, attn_softmax, rotary embedding,
hipBLASLt fp16/bf16 Linear (fp16+bf16 GEMM with 32F compute), embedding, amax/amin/sum,
concat, index_along_dim, log_prob, attention (scalar path), lazy_loader, fp16/bf16 MoE
routing softmax (top_k_softmax/KERNEL_top_k_softmax, the wave64-fixed path).

Deferred/gated OFF (not a failure -- BM_EXCEPTION or compile-time gate):
- marlin/awq/fp8/gptq quant kernels (mma.sync/ldmatrix/cp.async PTX, NVIDIA only)
- wmma tensor-core attention decode (use_mma=false on HIP, scalar path used)
- int8-quantized-KV attention (quant_attention.cuh whole-file #if !USE_HIP)
- deep_gemm/flash_mla (not compiled under USE_HIP)
- flash-attn prefill (run_mha_fwd throws on HIP)
- int8-TP all-reduce quant kernels (wave64-correct code present but unreachable: cc==89 gate)

### Result

PASS. 77/77 kernel tests, deterministic across 2 runs. MoE routing probe: correct + deterministic.
No regressions on non-GPU tests (no non-GPU test suite in this project).
validated_sha: cffe5a42f5161d4c210681b8909b6a294929463e

## Validation 2026-06-02 (linux-gfx1100, fork moat-port @ cffe5a4)

Platform: linux-gfx1100, AMD Radeon Pro W7800 48GB (gfx1100), warpSize=32, CC:11.0, GCD 0 (HIP_VISIBLE_DEVICES=0). ROCm 7.2.1, ROCm PyTorch 2.13. 4x W7800 present; validated on GPU[0].

### GPU arch

```
HIP_VISIBLE_DEVICES=0 python3 -c "import torch; p=torch.cuda.get_device_properties(0); print(p.name, f'CC:{p.major}.{p.minor}', f'warpSize:{p.warp_size}')"
# AMD Radeon Pro W7800 48GB CC:11.0 warpSize:32
```

### Build (fresh -- no prior gfx1100 artifacts on this host)

```
git clone https://github.com/AMD-Ecosystem/ZhiLight.git projects/ZhiLight/src --branch moat-port --depth 1
# HEAD: cffe5a42f5161d4c210681b8909b6a294929463e

mkdir -p agent_space/zhilight-build-gfx1100
HIPCXX=/opt/rocm/lib/llvm/bin/clang++ ZHILIGHT_USE_HIP=1 ENABLE_NCCL_TP=on TESTING=1 \
cmake -S projects/ZhiLight/src -B agent_space/zhilight-build-gfx1100 -GNinja \
  -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ -DCMAKE_HIP_PLATFORM=amd \
  -DCMAKE_BUILD_TYPE=Release -DWITH_TESTING=ON -DPYTHON_EXECUTABLE=$(which python3)
# -- Configuring done (7.5s) -- Generating done (0.1s)

bash utils/timeit.sh ZhiLight compile -- \
  cmake --build agent_space/zhilight-build-gfx1100 --target C internals_ -j16
# [84/84] Linking HIP shared module tests/py_export_internal/internals_.cpython-312-x86_64-linux-gnu.so
# (exit 0, 34.5s)
```

### gfx1100 code-object evidence

```
llvm-objdump --offloading agent_space/zhilight-build-gfx1100/C.cpython-312-x86_64-linux-gnu.so 2>&1 | grep gfx
# hipv4-amdgcn-amd-amdhsa--gfx1100  (all entries; no gfx90a present)
llvm-objdump --offloading agent_space/zhilight-build-gfx1100/tests/py_export_internal/internals_.cpython-312-x86_64-linux-gnu.so 2>&1 | grep gfx
# hipv4-amdgcn-amd-amdhsa--gfx1100  (all entries; no gfx90a present)
```

### reduce.cuh wave32 analysis

On gfx1100 the device compiler does NOT define `__GFX9__`, so `BM_WARP_SIZE = 32` (the `#else` branch,
identical to the CUDA path). All warpReduce* and blockReduce* functions degenerate correctly at warpSize=32:

- `warpReduceMax/Min/Sum`: shuffle offsets are `BM_WARP_SIZE/2 = 16` down to 1 -- exactly the 32-lane
  reduction tree, correct for gfx1100 wavefronts.
- `blockReduceMax/Min/Sum`: `num_warps = (blockDim.x + 31) / 32` (ceil, HIP path); at warpSize=32 this
  is exact (no fractional warps). `lane = threadIdx.x % 32`, `wid = threadIdx.x / 32`. `lane < num_warps`
  guard selects the right partial results. `BM_BLOCK_REDUCE_MAX_WARPS = 33`: a 1024-thread block has at
  most 32 warps, so 33 slots is sufficient (32 partials + 1 final result slot).
- `warpReduceMaxWidthB<T,32>` / `warpReduceSumWidthB<T,32>`: at WIDTH=32 = warpSize on gfx1100, the
  width-32 subgroup equals the whole wavefront, so they are value-identical to the full-wave forms.
  No inactive-lane hazard; no cross-group contamination. Same result as on CUDA (warpSize=32 = WIDTH=32).
- No hardcoded 64-lane assumption survives to gfx1100. The shared[33] array size is safe (max 32 partials).

hipBLASLt GEMM: 32F compute + scale with fp16 I/O (the gfx90a fix) applies equally on gfx1100 (16F
compute/scale is rejected on AMD in general). find_algo() takes the top hipblasLtMatmulAlgoGetHeuristic
result, no algo-introspection API that lacks a hipBLASLt analogue.

### Gate: 77-case kernel test (run 1)

```
ln -sf agent_space/zhilight-build-gfx1100/C.cpython-312-x86_64-linux-gnu.so \
       projects/ZhiLight/src/zhilight/
ln -sf agent_space/zhilight-build-gfx1100/tests/py_export_internal/internals_.cpython-312-x86_64-linux-gnu.so \
       projects/ZhiLight/src/zhilight/

HIP_VISIBLE_DEVICES=0 PYTHONPATH=projects/ZhiLight/src \
  bash utils/timeit.sh ZhiLight test -- \
  python3 -m pytest \
    projects/ZhiLight/src/tests/test_softmax.py \
    projects/ZhiLight/src/tests/test_attn_softmax.py \
    projects/ZhiLight/src/tests/test_rotary_embedding.py \
    projects/ZhiLight/src/tests/test_feedforward.py \
    projects/ZhiLight/src/tests/test_linear.py \
    projects/ZhiLight/src/tests/test_embedding.py \
    projects/ZhiLight/src/tests/test_arthmetic.py \
    projects/ZhiLight/src/tests/test_concat_tensor.py \
    projects/ZhiLight/src/tests/test_index_along_dim.py \
    projects/ZhiLight/src/tests/test_log_prob.py \
    projects/ZhiLight/src/tests/test_attention.py \
    projects/ZhiLight/src/tests/test_lazy_loader.py -v
# 77 passed in 7.84s
# CC:110, mp_count:35, L2 Cache:6MB, max_smem:64KB
```

### Gate: 77-case kernel test (run 2 -- determinism)

```
# (same command)
# 77 passed in 7.36s  -- bit-identical, deterministic
```

### Symlink cleanup

```
rm projects/ZhiLight/src/zhilight/C.cpython-312-x86_64-linux-gnu.so \
   projects/ZhiLight/src/zhilight/internals_.cpython-312-x86_64-linux-gnu.so
cd projects/ZhiLight/src && git status --short
# (no output -- clean)
```

No fork commits made (follower validate-first: no source changes needed; commit untouched at cffe5a4).

### Result

PASS. 77/77 kernel tests on gfx1100, deterministic across 2 runs. Adaptive reductions correct at
warpSize=32: BM_WARP_SIZE=32 on gfx1100 (not __GFX9__), warpReduce offsets 16..1, blockReduce
num_warps=(blockDim+31)/32 exact at warpSize=32, WIDTH-32 forms degenerate to full-wavefront at warpSize=32.
hipBLASLt GEMM correct (32F compute/scale; find_algo top-heuristic). No HSA 0x1016, no NaN, no hang.
Matches gfx90a@cffe5a4 (77 passed, deterministic). Symlinks removed; fork clean (git status empty).
validated_sha: cffe5a42f5161d4c210681b8909b6a294929463e

## Validation 2026-06-05 (windows-gfx1101, fork moat-port @ cffe5a4)

Platform: windows-gfx1101, AMD Radeon PRO V710 (gfx1101), warpSize=32, CC:11.0. ROCm 7.14.0a20260604, TheRock PyTorch 2.9.1+rocm7.14.0a20260604.

### GPU arch

```
HIP_VISIBLE_DEVICES=0 B:/develop/TheRock/external-builds/pytorch/.venv/Scripts/python.exe -c "import torch; p=torch.cuda.get_device_properties(0); print(p.name, f'CC:{p.major}.{p.minor}', f'warpSize:{p.warp_size}')"
# AMD Radeon PRO V710 CC:11.0 warpSize:32
```

### Build attempt

CMake configure: succeeded after two Windows-specific fixes:

1. Added `find_package(hip/hiprtc/hipfft/hiprand/hipblas/hipblaslt/hipsolver/hipsparse/rocblas/rocsolver)` after `enable_language(HIP)` in the top-level CMakeLists. On Windows, `enable_language(HIP)` alone does not populate the `hip::amdhip64`, `hiprtc::hiprtc`, `roc::hipblas`, `roc::hipblaslt` etc. imported targets that `find_package(Torch)` (Caffe2Targets.cmake) references at generate time. The explicit find_package calls are required to make these globally available.

2. Updated `hip_compat/nccl.h` to stub out all NCCL/RCCL types and functions when `ENABLE_NCCL_TP` is not defined. On Windows RCCL is not available (no `rccl.h` in the TheRock SDK). `context.h` includes `<nccl.h>` unconditionally, so stub typedefs + no-op functions are needed for compilation. The stubs include: `ncclResult_t`, `ncclComm_t`, `ncclDataType_t`, `ncclRedOp_t`, `ncclUniqueId`, `NCCL_UNIQUE_ID_BYTES`, and no-op implementations of all NCCL functions used in `engine.cpp` (safe at runtime because all NCCL calls are gated on `tp_size > 1`, which is not exercised in the single-GPU test path).

Build command (configure):
```
ZHILIGHT_USE_HIP=1 ENABLE_NCCL_TP=off TESTING=1 \
cmake -S projects/ZhiLight/src -B agent_space/zhilight-build-gfx1101 -GNinja \
  -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1101 \
  -DCMAKE_HIP_COMPILER="$ROCM/lib/llvm/bin/clang++.exe" \
  -DCMAKE_C_COMPILER="$ROCM/lib/llvm/bin/clang.exe" \
  -DCMAKE_CXX_COMPILER="$ROCM/lib/llvm/bin/clang++.exe" \
  -DCMAKE_HIP_PLATFORM=amd \
  -DCMAKE_BUILD_TYPE=Release -DWITH_TESTING=ON \
  -DPYTHON_EXECUTABLE="$PYVENV" -DPython_EXECUTABLE="$PYVENV" \
  -DPython_ROOT_DIR="B:/develop/TheRock/external-builds/pytorch/.venv" \
  -DROCM_PATH="$ROCM_WIN" \
  -DCMAKE_PREFIX_PATH="$ROCM_WIN;$TORCH_CMAKE"
# -- Configuring done (7.8s) / -- Generating done (0.0s)
```

HIP kernel compilation: all GPU kernel .cu files that attempted to compile did so successfully for gfx1101 -- confirmed by inspecting .obj files:
- `src/nn/layernorm/layernorm.cu.obj` -- compiled gfx1101
- `src/nn/attention/attention_softmax_kernel.cu.obj` -- compiled gfx1101
- `src/nn/functions/softmax.cu.obj`, `element.cu.obj`, `cross_entropy.cu.obj` -- compiled gfx1101

### Blocking errors: bmengine host runtime uses Linux POSIX APIs

Build stopped with fatal errors in the bmengine host C++ runtime (not GPU kernels):

```
3rd/bmengine/bmengine/core/allocator.cpp:9:10: fatal error: 'sys/time.h' file not found
3rd/bmengine/bmengine/core/exception.cpp:3:10: fatal error: 'execinfo.h' file not found
3rd/bmengine/bmengine/core/thread_pool.cpp:2:10: fatal error: 'sched.h' file not found
3rd/bmengine/bmengine/core/context.cpp:21:10: fatal error: 'execinfo.h' file not found
```

The bmengine runtime library uses Linux POSIX headers throughout its core:
- `sys/time.h` / `gettimeofday` (kernel_time_trace.hpp, time.h) -- performance timing
- `execinfo.h` / `backtrace()` / `backtrace_symbols()` (exception.cpp, context.cpp) -- stack traces
- `sched.h` + `pthread.h` / `pthread_setname_np` (thread_pool.cpp) -- CPU affinity, thread naming
- `unistd.h` + `sys/syscall.h` / `syscall(SYS_gettid)` (allocator.cpp) -- thread IDs

These are not guarded by any `#ifdef _WIN32` or OS detection. Providing Windows shims would require:
- `gettimeofday` -> `GetSystemTimeAsFileTime`
- `backtrace` / `backtrace_symbols_fd` -> `CaptureStackBackTrace` + `SymFromAddr`
- `pthread_setname_np` -> `SetThreadDescription` or no-op
- `syscall(SYS_gettid)` -> `GetCurrentThreadId`

This is host infrastructure portability work unrelated to GPU kernel porting; it affects every bmengine user, not just the HIP build. The GPU kernels themselves compile correctly for gfx1101.

### Result

BLOCKED. The bmengine host C++ runtime uses Linux POSIX APIs (`execinfo.h`, `sys/time.h`, `sched.h`, `pthread.h`, `sys/syscall.h`) that do not exist on Windows. The GPU kernel TUs compiled successfully for gfx1101; the blocking errors are entirely in the bmengine C++ runtime. Resolving this requires a Windows-compat layer for bmengine's host code, which is infrastructure work beyond the scope of the HIP kernel port.

blocked_reason: bmengine host runtime uses Linux POSIX APIs (execinfo.h, sys/time.h, sched.h, pthread.h, sys/syscall.h) throughout core; these have no Windows equivalents in the TheRock SDK clang toolchain. GPU kernels compile correctly for gfx1101 -- the blocker is the host infrastructure, not the GPU port.

## Fix round moat-fix-81 (porter, linux-gfx950, 2026-12-08)

Trigger: upstream PR zhihu/ZhiLight#81 at 1b7a1c9; maintainer unix1986's comment of 2026-12-07 (validated on an RTX 4090, CUDA 12.8.93):
1) `src/generator/random_util.cu` `radixSortPairsDescending` used `hipError_t`/`hipStream_t`/`hipSuccess` and `(hipStream_t)0` unguarded -> full CUDA build (USE_HIP=OFF) fails.
2) `src/nn/quant/int8/quant_reduce_kernel.cu`: `warpReduceMaxB<T>(fabsf(x))` -> `warpReduceMaxWidthB<float, 32>(...)` changed the CUDA reduction dtype (T -> float) and the INT8 TP re-quant result (their fixture: 0.5 lane 64 -> 63).

Staging: `set-state ZhiLight linux-gfx950 porting`, `fix-branch ZhiLight` -> `moat-fix-81` from 1b7a1c9 (PR head and record agreed). Fork clone's git-lfs pre-push hook was moved aside (`.git/hooks/pre-push.lfs-orig`) so `protect-fork` could install the freeze hook; this round adds no LFS objects.

Commits (pushed to moat-fix-81 only, plain push; head_sha -> 6173bd4):
- d16c3db `Use CUDA runtime names in the radix-sort wrapper` -- `cudaError_t`/`cudaStream_t`/`cudaSuccess`/`(cudaStream_t)0` in the wrapper and its call site (compat header maps them on HIP).
- 6173bd4 `[ROCm] Keep the CUDA int8 group-quant max reduction unchanged` -- the three `abs_max` reductions are `#if defined(__HIP_PLATFORM_AMD__) || defined(USE_HIP)` -> `warpReduceMaxWidthB<T, 32>`, `#else` -> `warpReduceMaxB<T>` (base). Differs from the maintainer's suggestion on the HIP side only: T, not float.

### Does HIP need the FP32 width-32 form?

Width-32: yes. `KERNEL_quant_group_32` launches `dim3(32, 32)` (a 64-lane wavefront holds two 32-element groups) and `KERNEL_dequant_sum_quant_g32` launches 32-thread blocks (half a wavefront active), so the full-width `warpReduceMaxB` (BM_WARP_SIZE = 64 on gfx9) would mix groups or read inactive lanes. FP32: no. `warpReduceMaxWidthB<T, 32>` compiles for `__half` and `__hip_bfloat16` and reproduces the CUDA base numerics on wave64 exactly (probe below), so HIP and CUDA now quantize identically.

### CUDA build (nvcc 12.8, USE_HIP=OFF, arch 89) -- the maintainer's configuration

Deps in the job venv (`$FLEET_VENV`): torch 2.4.1+cu121 (download.pytorch.org cu121 index), flash-attn 2.7.0.post2 wheel (cu12torch2.4cxx11abiFALSE-cp311), NCCL from the torch wheel's nvidia-nccl-cu12 (symlinked to a `libnccl.so` prefix in the job dir), pybind11 3.0.1; LFS libs via `git lfs pull`. Needs `Python_EXECUTABLE` + `Python_FIND_VIRTUALENV=ONLY` or FindPython picks the base interpreter and the flash_attn glob fails.

```
export PATH=/usr/local/cuda-12.8/bin:$FLEET_VENV/bin:$PATH VIRTUAL_ENV=$FLEET_VENV
CMAKE_CUDA_ARCHITECTURES=89 NCCL_INCLUDE_DIR=<job>/cudadeps/nccl/include NCCL_LIB_DIR=<job>/cudadeps/nccl/lib TESTING=1 \
utils/timeit.sh ZhiLight cuda-compile -- cmake -S projects/ZhiLight/src -B <job>/build-cuda-tip -GNinja -DUSE_HIP=OFF \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release -DWITH_TESTING=ON \
  -DPYTHON_EXECUTABLE=$FLEET_VENV/bin/python -DPython_EXECUTABLE=$FLEET_VENV/bin/python -DPython_FIND_VIRTUALENV=ONLY \
  -Dpybind11_DIR=$($FLEET_VENV/bin/python -c "import pybind11;print(pybind11.get_cmake_dir())")
utils/timeit.sh ZhiLight cuda-compile -- cmake --build <job>/build-cuda-tip --target C internals_ -j 64
```

- 6173bd4: rc=0, 0 errors, 93/93, C and internals_ link. d16c3db (commit 1 alone): rc=0, 0 errors.
- 1b7a1c9 `random_util.cu` with the identical nvcc command: 9 errors -- `hipError_t` (27), `hipStream_t` (31), `hipSuccess` (35), `hipStream_t` (168) undefined. Reproduces the maintainer's report exactly.
- Base ee844680 built with the same toolchain (separate worktree): rc=0.

### CUDA path vs base ee844680 (GPU-free)

- SASS: `cuobjdump -sass` (nvdisasm 12.4 from the venv's triton) of all 43 `.cu.o` objects in C/internals_, base build vs 6173bd4 build, addresses stripped: 42 identical, including `quant_reduce_kernel.cu.o`, `attention_kernel.cu.o`, `reduce.cuh` users. `topk.cu.o` differs: same 56 functions and same 4053 `SHFL.BFLY`, different predication/scheduling. Cause: the original port's `warpXorShfl` wrapper, which on CUDA is `__shfl_xor_sync(0xFFFFFFFF, v, laneMask)` exactly as base; semantics identical, codegen not. Not in the maintainer's report and not touched this round. A macro instead of the template would make it SASS-identical; jeff's call.
- Tokens: `nvcc -E` with the real compile command for base and 6173bd4 `quant_reduce_kernel.cu`; `KERNEL_quant_group_32`, `KERNEL_quant_group_32_v2`, `KERNEL_dequant_sum_quant_g32` token streams identical (156/241/199 tokens). Same check on 1b7a1c9: not identical (158/243/201). Script: notes-fix81-scripts.md.
- Whole-diff hip scan (ee844680..6173bd4, every added line in C/C++/CUDA files outside hip_compat/, tracking #if nesting): no hip* identifier outside a HIP guard except `HipBf16Key` (CUDA: primary template, false) and `RadixSortable`/its BM_EXCEPTION overload (CUDA: always true, unreachable), which are CUDA-inert. Unguarded shared-path changes reviewed: `dim3(32, 32)` launch configs, `warpShfl*`/`attnShfl*32`/`warpXorShfl` wrappers (CUDA branch = base `_sync` call), `warpReduceSumWidth<float, 32>`/`warpReduceMaxWidth<float, 32>` in attention (float as in base, width = warp size; SASS identical), `BM_WARP_SIZE` (32 on CUDA), the internals_ GIL test-harness fix. Nothing else found to fix.

### HIP build (linux-gfx950, TheRock ROCm 10.1.0 SDK in the base env, ROCm torch 2.16.0a0)

```
R=$(/opt/python-3.11-venv/bin/rocm-sdk path --root)
export ROCM_PATH=$R HIP_PATH=$R PATH=$R/bin:/opt/python-3.11-venv/bin:$PATH CPLUS_INCLUDE_PATH=$R/include/rccl:$R/include
HIPCXX=$R/lib/llvm/bin/clang++ ZHILIGHT_USE_HIP=1 ENABLE_NCCL_TP=on TESTING=1 cmake -S projects/ZhiLight/src -B <job>/build-hip-tip -GNinja \
  -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx950 -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DCMAKE_HIP_PLATFORM=amd \
  -DCMAKE_PREFIX_PATH=$R -DCMAKE_BUILD_TYPE=Release -DWITH_TESTING=ON \
  -DPYTHON_EXECUTABLE=/opt/python-3.11-venv/bin/python3 -DPython_EXECUTABLE=/opt/python-3.11-venv/bin/python3
utils/timeit.sh ZhiLight compile -- cmake --build <job>/build-hip-tip --target C internals_ -j 64
```

rc=0 at 6173bd4 and d16c3db. FINDING (TheRock layout, pre-existing, not fixed this round): without `CPLUS_INCLUDE_PATH` every host .cpp TU fails `hip_compat/zhilight_cuda_to_hip.h:26: fatal error: hip/hip_runtime.h: No such file or directory`. The port's CMake assumes `/opt/rocm` (`3rd/bmengine/bmengine/CMakeLists.txt`: `find_library(... HINTS /opt/rocm/lib)`, `NCCL_INCLUDE_DIRS /opt/rocm/include/rccl /opt/rocm/include`), and host g++ TUs never get the ROCm include dir. With TheRock's Python SDK (the approved configuration) the documented build does not work as written. Fix (separate round, jeff to rule): derive the ROCm root from `ROCM_PATH`/`CMAKE_HIP_COMPILER` and add `${ROCM_ROOT}/include` (+ `/include/rccl`) to the HIP-build targets. Registered as a deferral (below).

### HIP GPU checks (MI355X gfx950, wave64, GPU 6 via ROCR_VISIBLE_DEVICES=6, ulimit -c 0)

- `tests/__init__.py` sets `CUDA_VISIBLE_DEVICES=0`; with `HIP_VISIBLE_DEVICES` also set, this ROCm runtime aborts (`F agent.cpp:251 Conflicting visibility of agent-2 between HIP_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES`) at `import torch`. Pin with `ROCR_VISIBLE_DEVICES=<n>` instead.
- `zhilight/__init__` imports transformers: installed transformers 4.46.3 + tokenizers/hf-hub/safetensors/regex/fsspec with `--target $FLEET_VENV/rocm-extra` (packages the base env already has removed from the target), on PYTHONPATH.
- Quant probe (notes-fix81-scripts.md): the three kernels extracted verbatim from the fork file, compiled with hipcc for gfx950 with the build's flags, compared with a host reference that reduces the max in T (CUDA base semantics). 6173bd4: quant_group_32 FP16/BF16 at M=32/256/8224 and dequant_sum_quant_g32 FP16/BF16 at WS=2/4/8, 257 groups: 0 q mismatches, 0 scale-bit mismatches; fixture (sum 1+2^-12, other lane 0.5): q=64, scale 0.00787353515625, reconstructed 0.50390625 (= maintainer's CUDA base). 1b7a1c9: fixture q=63; dequant_sum_quant_g32 63-499 q / 56-78 scale mismatches per config. quant_group_32_v2: q matches, scales mismatch identically at both commits; it has no caller and its scale writeback (all 32 lanes store their private `s[]`, only lane 0 fills it) is base upstream code. Not ours.
- 12-file kernel test set: 62 passed, 15 failed at 6173bd4 AND at 1b7a1c9 (identical list): test_feedforward[8-4-SIZE0], test_linear[*-8-4-SIZE0] x6, test_attention[False-{17,257}-shapes{0,1}-{1,2}] x8. Garbage/NaN outputs only at BATCH=4/SEQLEN=8 (M=32, K=4, N=2) and the attention cases; torch's own hipBLASLt GEMM at that shape is correct (max err 1.8e-3 fp16), so the suspect is the port's HIP `find_algo` (top heuristic result at zero workspace) on gfx950/ROCm 10.1. First-ever gfx950 run of this port (gfx90a/gfx1100 were 77/77 at 1b7a1c9 under ROCm 7.2.1). Pre-existing, not caused by this round; not root-caused (budget).

## Review 2026-12-08 (reviewer, linux-gfx950, fork moat-fix-81 @ 6173bd4, delta 1b7a1c9...6173bd4)

pr-review, local-branch mode, inline fact-check (child dispatch not used; the delta is 2 files, 19+/7-). Checked: wave width (the width-32 reduction covers exactly one 32-element group per 32 lanes; on wave32 width = wave size, on wave64 it confines the shuffle to the half-wavefront; the CUDA branch is the base call), numerics (CUDA: SASS of quant_reduce_kernel.cu.o identical to ee844680 and kernel token streams identical; HIP: T-typed max now matches the CUDA base semantics, wave64 probe 0 mismatches), guard spelling matches reduce.cuh, CUDA build zero errors at both commits, commit titles 48/61 chars, `[ROCm]` only on the commit whose added lines name HIP, AI disclosure present, no trailer, ASCII, jargon clean, branch 0 commits behind origin/main and upstream/main.

No findings.

### Note for the validators
- The 12-file kernel suite never calls the int8 group-quant kernels, so for the code this round changed the only GPU evidence is the quant probe (notes-fix81-scripts.md). It has run on wave64 (gfx950). A wave32 platform (gfx1100) revalidating this head should run the probe as well as the suite: build with `--offload-arch=gfx1100`, expect 0 mismatches and fixture q=64.

### Recommendation
Approve.

## Validation 2026-12-08 (linux-gfx950, fork moat-fix-81 @ 6173bd4)

Platform: linux-gfx950, AMD Instinct MI355X (gfx950:sramecc+:xnack-), warpSize 64, CC 9.5, GPU 6 pinned via `ROCR_VISIBLE_DEVICES=6` (see the CUDA_VISIBLE_DEVICES abort in the fix-round section), `ulimit -c 0`, one GPU process at a time. TheRock ROCm 10.1.0 SDK (base env), ROCm torch 2.16.0a0+git6c3af02. Build: the fix-round HIP build command at 6173bd4 (rc=0).

```
export ROCR_VISIBLE_DEVICES=6
utils/timeit.sh ZhiLight test -- bash -c "cd projects/ZhiLight/src && PYTHONPATH=.:$FLEET_VENV/rocm-extra /opt/python-3.11-venv/bin/python3 -m pytest -q -p no:cacheprovider tests/test_softmax.py tests/test_attn_softmax.py tests/test_rotary_embedding.py tests/test_feedforward.py tests/test_linear.py tests/test_embedding.py tests/test_arthmetic.py tests/test_concat_tensor.py tests/test_index_along_dim.py tests/test_log_prob.py tests/test_attention.py tests/test_lazy_loader.py"
# run 1: 15 failed, 62 passed in 7.13s
# run 2: 15 failed, 62 passed in 6.25s  (identical failure list)
# published 1b7a1c9, same toolchain/GPU: 15 failed, 62 passed  (identical failure list)
```

Failures (pre-existing on gfx950, not from this round): test_feedforward[8-4-SIZE0]; test_linear[DTYPE{0,1}-{,silu,gelu}-8-4-SIZE0]; test_attention[False-{17,257}-shapes{0,1}-{1,2}]. Wrong values/NaN, not tolerance misses. Deferral `zhilight-gfx950-hipblaslt-gemm`.

Quant probe at 6173bd4: PASS for quant_group_32 and dequant_sum_quant_g32 (0 mismatches, fixture q=64); see the fix-round section.

CUDA gate at 6173bd4: done (nvcc 12.8, arch 89, 0 errors; SASS/token comparison vs ee84468), fix-round section.

Jargon: `python3 utils/jargon.py --port ZhiLight` clean. Docs: unchanged this round. Fork tree clean (`git status --porcelain` empty after removing the `.so` symlinks).

Verdict: `set-state ZhiLight linux-gfx950 validation-failed` (plain: the GPU run failed). The failure describes 1b7a1c9 as well. A person rules whether gfx950 is blocked with the reason the port ships with it, or goes to a porter round.

Other platforms: `moatlib.py classify ZhiLight 1b7a1c9 6173bd4` -> `class=mixed arch_independent=False` (random_util.cu rename-only; quant_reduce_kernel.cu mixed). source-class is refused, and binary-equiv cannot hold because the HIP device code of the quant kernels changed on purpose (float -> T). No carry-forward was attempted. OWED at 6173bd4: linux-gfx90a (wave64 gate) and linux-gfx1100 (wave32 gate, and run the quant probe with `--offload-arch=gfx1100`). Windows is waived.

## Validation 2026-12-08 (linux-gfx1100, validator): fix-round head 6173bd4c

Platform: linux-gfx1100, AMD Radeon Pro W7800 48GB (gfx1100), warpSize 32, GPU 0 pinned with `ROCR_VISIBLE_DEVICES=0` (HIP_VISIBLE_DEVICES unset; GPU 3 was busy), `ulimit -c 0`, one GPU process at a time. Full revalidation: the delta 1b7a1c9..6173bd4 classifies `mixed` (quant_reduce_kernel.cu changes HIP device code on purpose), so no carry-forward.

Toolchain differs from this platform's 2026-06-02 run (/opt/rocm 7.2.1, ROCm torch 2.13, Python 3.12): the host image now has no /opt/rocm, so this run used the same recipe as the gfx950 fix-round validation: TheRock ROCm 10.1.0 SDK from the base env (`rocm-sdk version` 10.1.0), ROCm torch 2.16.0a0+git6c3af02 (HIP 7.16.26385), Python 3.11. transformers 4.46.3 + tokenizers 0.20.3, huggingface_hub 0.36.2, safetensors, regex, fsspec installed `--no-deps --target $FLEET_VENV/rocm-extra`.

### Build (fresh clone, fresh build dir)

```
GIT_LFS_SKIP_SMUDGE=1 git clone --branch moat-fix-81 https://github.com/AMD-Ecosystem/ZhiLight.git projects/ZhiLight/src
# HEAD 6173bd4c742901616fe171eaffeff02424e4016f; lfs pre-push moved to .git/hooks/pre-push.lfs-orig; moatlib.py protect-fork ZhiLight -> installed; git lfs pull
R=$(/opt/python-3.11-venv/bin/rocm-sdk path --root)
export ROCM_PATH=$R HIP_PATH=$R PATH=$R/bin:/opt/python-3.11-venv/bin:$PATH CPLUS_INCLUDE_PATH=$R/include/rccl:$R/include
HIPCXX=$R/lib/llvm/bin/clang++ ZHILIGHT_USE_HIP=1 ENABLE_NCCL_TP=on TESTING=1 cmake -S projects/ZhiLight/src -B agent_space/zhilight-build-gfx1100-6173 -GNinja \
  -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DCMAKE_HIP_PLATFORM=amd \
  -DCMAKE_PREFIX_PATH=$R -DCMAKE_BUILD_TYPE=Release -DWITH_TESTING=ON \
  -DPYTHON_EXECUTABLE=/opt/python-3.11-venv/bin/python3 -DPython_EXECUTABLE=/opt/python-3.11-venv/bin/python3
utils/timeit.sh ZhiLight compile -- cmake --build agent_space/zhilight-build-gfx1100-6173 --target C internals_ -j 32
# [84/84], rc=0, 36.5s
llvm-objdump --offloading <C.so / internals_.so> | grep -o 'amdhsa--gfx[0-9a-z]*' | sort | uniq -c
# 32 / 26 entries, all amdhsa--gfx1100
```

### 12-file kernel test set

```
ln -sf <build>/C.cpython-311-x86_64-linux-gnu.so <build>/tests/py_export_internal/internals_.cpython-311-x86_64-linux-gnu.so projects/ZhiLight/src/zhilight/
export ROCR_VISIBLE_DEVICES=0
utils/timeit.sh ZhiLight test -- bash -c "cd projects/ZhiLight/src && PYTHONPATH=.:$FLEET_VENV/rocm-extra /opt/python-3.11-venv/bin/python3 -m pytest -q -p no:cacheprovider tests/test_softmax.py tests/test_attn_softmax.py tests/test_rotary_embedding.py tests/test_feedforward.py tests/test_linear.py tests/test_embedding.py tests/test_arthmetic.py tests/test_concat_tensor.py tests/test_index_along_dim.py tests/test_log_prob.py tests/test_attention.py tests/test_lazy_loader.py"
# run 1: 77 passed in 4.48s
# run 2: 77 passed in 3.89s
```

Matches this platform's 2026-06-02 count (77 passed, deterministic). The 15 cases that fail on linux-gfx950 (test_linear/test_feedforward at 8-4-SIZE0, 8 test_attention cases) all pass here under the same ROCm 10.1.0 SDK, so the `zhilight-gfx950-hipblaslt-gemm` failure is specific to gfx950, not to ROCm 10.1 or the port's HIP GEMM path in general.

### Quant probe (notes-fix81-scripts.md, `--offload-arch=gfx1100`)

```
python3 extract.py projects/ZhiLight/src/src/nn/quant/int8/quant_reduce_kernel.cu <dir>/kernels.inc
hipcc -O3 --offload-arch=gfx1100 -ffp-contract=on -DUSE_HIP=1 -DUSE_ROCM=1 -I<src>/hip_compat -include <src>/hip_compat/zhilight_cuda_to_hip.h \
  -I<src>/3rd/bmengine/bmengine/include -I<dir> <dir>/probe.hip -o probe
ROCR_VISIBLE_DEVICES=0 ./probe
```

- 6173bd4: quant_group_32 FP16/BF16 at M=32/256/8224: 0 q mismatches, 0 scale-bit mismatches. dequant_sum_quant_g32 FP16/BF16 at WS=2/4/8, M=257: 0/0 in every config. Fixture q=64, scale 0.00787353515625, reconstructed 0.50390625 (the CUDA base result). quant_group_32_v2: q 0 mismatches, scales mismatch 32/32, 256/256, 8224/8224 (the uncalled upstream kernel's scale writeback, same as on gfx950). The probe prints its overall FAIL only because of `_v2`.
- 1b7a1c9 kernels, same probe and GPU: quant_group_32 0/0 (on wave32 the float max of a T-rounded input matches the T max for these inputs); dequant_sum_quant_g32 q mismatches 66/482/77/457/63/499 and scale-bit mismatches 75/56/65/78/72/64 (half/bf16 at WS=2/4/8); fixture q=63, reconstructed 0.4960327148. So on wave32 too this round is what makes HIP match the CUDA base.
- Probe pitfall: `probe.hip` includes `"kernels.inc"` with quotes, so the copy next to `probe.hip` wins over `-I<dir>`. To probe another commit's kernels, put a copy of `probe.hip` in that commit's directory (a first contrast run here silently tested the 6173bd4 kernels).

### Gates and integrity

- CUDA gate: already recorded at 6173bd4 (fix-round section); not rerun.
- Jargon: `python3 utils/jargon.py --port ZhiLight` clean (after `git -C projects/ZhiLight/src fetch origin main:main`; a single-branch clone otherwise reports "cannot resolve main..moat-fix-81"). Docs unchanged this round.
- Fork tree: `.so` symlinks removed, `git -C projects/ZhiLight/src status --porcelain` empty, HEAD 6173bd4c742901616fe171eaffeff02424e4016f. No fork commits or pushes.

Verdict: `set-state ZhiLight linux-gfx1100 completed` (wave32 gate at 6173bd4). Still owed for the round: linux-gfx90a (wave64), and the person's ruling on linux-gfx950. The "Still owed" list in the fix review PR draft below predates this entry.
## Validation 2026-12-08 (linux-gfx90a, validator): fix-round head 6173bd4c

Platform: linux-gfx90a, AMD Instinct MI250X / MI250 (gfx90a:sramecc+:xnack-), warpSize 64, CC 9.0, GPU 1 pinned via `ROCR_VISIBLE_DEVICES=1` (tests/__init__.py sets `CUDA_VISIBLE_DEVICES=0`; see the fix-round section), `ulimit -c 0`, one GPU process at a time, all 4 GPUs idle at start (amd-smi: 0% activity, 10 MB VRAM).

Toolchain: TheRock ROCm 10.1.0 SDK (`rocm-sdk path --root` in `/opt/python-3.11-venv`), ROCm torch 2.16.0a0+git6c3af02 (HIP 7.16.26385), Python 3.11. Explained difference from this platform's previous run (cffe5a4, ROCm 7.2.1 under /opt/rocm, torch 2.13, Python 3.12): the host image no longer has /opt/rocm, so this run uses the same TheRock recipe as the gfx950 fix-round build, with `CPLUS_INCLUDE_PATH` per deferral `zhilight-therock-rocm-root`.

Fresh clone of AMD-Ecosystem/ZhiLight (`GIT_LFS_SKIP_SMUDGE=1`, then `git lfs pull`), detached at 6173bd4c742901616fe171eaffeff02424e4016f; git-lfs's pre-push moved to `.git/hooks/pre-push.lfs-orig` and `moatlib.py protect-fork ZhiLight` installed the freeze hook (moat-fork-hook v6). Fresh build directory `<job>/build-hip-tip`.

```
R=$(/opt/python-3.11-venv/bin/rocm-sdk path --root)
export ROCM_PATH=$R HIP_PATH=$R PATH=$R/bin:/opt/python-3.11-venv/bin:$PATH CPLUS_INCLUDE_PATH=$R/include/rccl:$R/include
HIPCXX=$R/lib/llvm/bin/clang++ ZHILIGHT_USE_HIP=1 ENABLE_NCCL_TP=on TESTING=1 utils/timeit.sh ZhiLight compile -- cmake -S projects/ZhiLight/src -B <job>/build-hip-tip -GNinja \
  -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx90a -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DCMAKE_HIP_PLATFORM=amd \
  -DCMAKE_PREFIX_PATH=$R -DCMAKE_BUILD_TYPE=Release -DWITH_TESTING=ON \
  -DPYTHON_EXECUTABLE=/opt/python-3.11-venv/bin/python3 -DPython_EXECUTABLE=/opt/python-3.11-venv/bin/python3
utils/timeit.sh ZhiLight compile -- cmake --build <job>/build-hip-tip --target C internals_ -j 32
# rc=0, [84/84], 0 errors
```

transformers 4.46.3 + tokenizers/hf-hub/safetensors/regex installed with `pip install --target $FLEET_VENV/rocm-extra transformers==4.46.3`, then every package the base env already has removed from the target (numpy, packaging, filelock, fsspec, requests, urllib3, idna, certifi, charset_normalizer, typing_extensions, yaml, tqdm).

### Kernel test set (12 files)

```
ln -sf <job>/build-hip-tip/C.cpython-311-x86_64-linux-gnu.so projects/ZhiLight/src/zhilight/
ln -sf <job>/build-hip-tip/tests/py_export_internal/internals_.cpython-311-x86_64-linux-gnu.so projects/ZhiLight/src/zhilight/
export ROCR_VISIBLE_DEVICES=1
utils/timeit.sh ZhiLight test -- bash -c "cd projects/ZhiLight/src && PYTHONPATH=.:$FLEET_VENV/rocm-extra /opt/python-3.11-venv/bin/python3 -m pytest -q -p no:cacheprovider tests/test_softmax.py tests/test_attn_softmax.py tests/test_rotary_embedding.py tests/test_feedforward.py tests/test_linear.py tests/test_embedding.py tests/test_arthmetic.py tests/test_concat_tensor.py tests/test_index_along_dim.py tests/test_log_prob.py tests/test_attention.py tests/test_lazy_loader.py"
# run 1: 77 passed in 7.23s
# run 2: 77 passed in 6.63s
# CC:90, mp_count:104, L2 Cache:8MB, max_smem:64KB
```

77/77, the same count as this platform's cffe5a4 run (77/77 under ROCm 7.2.1). None of gfx950's 15 failures (`zhilight-gfx950-hipblaslt-gemm`) reproduce on gfx90a with ROCm 10.1, so that deferral is gfx950-specific, not a ROCm 10.1 effect. The MoE routing probe of the cffe5a4 run (a reviewer-stage `agent_space` binary, never recorded as a script) was not re-run; this round does not touch `DEV_softmax_inplace`/top_k_softmax.

### Quant kernel probe (notes-fix81-scripts.md)

Kernels extracted with the extractor script from the fork file, probe compiled with hipcc for gfx90a with the recorded flags:

```
python3 extract.py projects/ZhiLight/src/src/nn/quant/int8/quant_reduce_kernel.cu agent_space/qprobe/kernels.inc
$R/bin/hipcc -O3 --offload-arch=gfx90a -ffp-contract=on -DUSE_HIP=1 -DUSE_ROCM=1 -I$S/hip_compat -include $S/hip_compat/zhilight_cuda_to_hip.h \
  -I$S/3rd/bmengine/bmengine/include -Iagent_space/qprobe agent_space/qprobe/probe.hip -o agent_space/qprobe/probe
ROCR_VISIBLE_DEVICES=1 utils/timeit.sh ZhiLight test -- agent_space/qprobe/probe
```

6173bd4 (device `AMD Instinct MI250X / MI250 gfx90a:sramecc+:xnack- warpSize=64`):
- quant_group_32 half/bf16 at M=32/256/8224: 0 q mismatches, 0 scale-bit mismatches (all six).
- dequant_sum_quant_g32 half/bf16 at WS=2/4/8, M=257: 0 q, 0 scale-bit mismatches (all six). Fixture: q[0.5 lane]=64, scale=0.00787353515625, reconstructed=0.50390625 (the maintainer's CUDA base value).
- quant_group_32_v2: q 0 mismatches, scale-bit 32/32, 256/256, 8224/8224 (every scale). Same as gfx950 and identical at 1b7a1c9: the uncalled upstream kernel whose scale writeback is base code (fix-round section). It is what makes the probe print `FAIL`/rc=1; the two kernels this round changed pass.

Published 1b7a1c9 kernels, same probe, compiler and GPU: quant_group_32 0/0 everywhere; dequant_sum_quant_g32 q/scale mismatches 66/75 (2,half), 482/56 (2,bf16), 77/65 (4,half), 457/78 (4,bf16), 63/72 (8,half), 499/64 (8,bf16); fixture q=63, reconstructed 0.4960327148. Same ranges as gfx950 (63-499 q, 56-78 scale): the round's HIP change is observable on wave64 gfx90a and fixes it.

Probe trap: `probe.hip` includes `"kernels.inc"` with quotes, which resolves in probe.hip's own directory before any `-I`. A second build against other kernels must copy probe.hip next to that `kernels.inc`; my first 1b7a1c9 build reused the tip's file and silently tested the tip kernels twice (all zeros, fixture 64).

### Gates

- Integrity: `git -C projects/ZhiLight/src status --porcelain` empty after unlinking the two `.so` symlinks; `git rev-parse HEAD` = 6173bd4c742901616fe171eaffeff02424e4016f.
- Jargon: `python3 utils/jargon.py --port ZhiLight` clean (needs local `main` and `moat-fix-81` branches in the fork clone: `git fetch origin main:main moat-fix-81:moat-fix-81`).
- Docs: unchanged this round.
- CUDA gate at 6173bd4: already recorded by the fix-round porter (nvcc 12.8, arch 89, 0 errors); not repeated.

Verdict: PASS. `set-state ZhiLight linux-gfx90a completed` (wave64 gate at 6173bd4).

## Fix round moat-fix-81, porter round 2 (linux-gfx950, 2026-12-08): gfx950 GEMM failures root-caused and fixed

Ruling (jeff): `zhilight-gfx950-hipblaslt-gemm` goes to a porter round, not a block. `set-state ZhiLight linux-gfx950 porting` (lock taken), continued on the existing `moat-fix-81` at 6173bd4.

Setup: fresh fork clone in `projects/ZhiLight/src` (`GIT_LFS_SKIP_SMUDGE=1`, lfs pre-push moved to `.git/hooks/pre-push.lfs-orig`, `protect-fork` installed, `git lfs pull`). HIP build = the fix-round recipe above (TheRock ROCm 10.1.0 SDK, `CPLUS_INCLUDE_PATH` per `zhilight-therock-rocm-root`), build dir `<job>/build-hip`, rc=0. GPU: MI355X, `ROCR_VISIBLE_DEVICES=6` (dispatcher set no HIP_VISIBLE_DEVICES; all 8 idle), `ulimit -c 0`. At 6173bd4 the 15 failures reproduce exactly (test_linear/test_feedforward/test_attention subset: 15 failed, 23 passed).

### Root cause: the hipBLAS handle cast to a hipBLASLt handle (port bug, not hipBLASLt)

- The recorded suspect was wrong. `find_algo` never runs: it is gated on `algo_id != -1` and nothing calls `set_algo_id` on these paths, so every Lt GEMM is `hipblasLtMatmul(..., algo=nullptr, workspace=nullptr, 0, stream)`. `HIPBLASLT_LOG_MASK=32 HIPBLASLT_LOG_LEVEL=5` shows the port's call (rows/cols/ld, R_16F, COMPUTE_32F, TRANSA=T) picking solution 64400, the same solution torch picks for its reference GEMM (with an 80 MiB workspace), and rocprofv3 `--kernel-trace` shows the identical kernel `Cijk_Alik_Bljk_HHS_BH_Bias_HA_S_SAV_UserArgs_MT16x16x32_MI16x16x1_...` with the identical grid (128x1x1, WG 64) in both.
- A standalone hipBLASLt program (`agent_space/gemmrepro/repro.cpp`) with the port's exact descriptors at M=32/16/8/64, K=4/8, N=2/4: `algo=nullptr` at workspace 0 and 64 MiB, and each of the 16 heuristic candidates at workspace 0 and at the preference: max_abs_err 0 in every case. So neither the algo, the workspace size nor the layouts/ld are the fault.
- The wrong output is the right answer stored as FP32: reinterpreting the port's FP16 `[4,8,2]` output as float32 gives exactly the reference products (`-2.482077, -0.036054, -2.124467, ...`), e.g. FP16 pair (-203.25, -2.0586) is the two halves of -2.482f. M=16 is correct; M>=32 is wrong; K and N do not matter.
- `Context::current_cublas_handle()` (`3rd/bmengine/bmengine/core/context.cpp`) returns `(cublasLtHandle_t) cur_dev_handle()->cublas_handle`. cuBLAS documents that cast. Under HIP the compat header maps it to a `hipblasHandle_t` (a rocBLAS handle) cast to `hipblasLtHandle_t`, so hipBLASLt reads a rocBLAS object as its own handle. Standalone confirmation (`cast.cpp`, notes-fix81-scripts.md): same GEMM through `hipblasLtCreate` handle exact at M=16/32/64; through a `hipblasCreate` handle cast: exact at M=16, max_abs_err 3.375 at M=32 and 64, the port's signature. Why gfx90a and gfx1100 got away with it is not established (plausibly what the rocBLAS handle holds differs per arch; not verified).
- The 8 test_attention failures are the same defect (attention's GEMMs go through the same `Gemm`/handle); all pass after the fix with no attention-code change.
- No ROCm issue: casting a hipBLAS handle to a hipBLASLt handle is not supported API, so there is nothing to report to rocm-libraries.

### Fix (fork commit 2d3ab53, pushed to moat-fix-81 only, plain push 6173bd4..2d3ab53)

`2d3ab53 [ROCm] Give the Lt GEMMs a real hipBLASLt handle` -- `DeviceHandles` gains `cublasLtHandle_t cublaslt_handle` under `#if defined(USE_HIP)` (`include/private/engine.h`), created with `hipblasLtCreate` after the hipBLAS handle and destroyed before it (`core/engine.cpp`), and `current_cublas_handle()` returns it under USE_HIP (`core/context.cpp`); the CUDA branch keeps the cast. 3 files, +15/-0. `unifdef -UUSE_HIP` on each file at 6173bd4 and 2d3ab53: identical (the CUDA build sees the same source text, and the DeviceHandles layout is unchanged on CUDA). `USE_HIP` reaches every TU through the top-level `add_definitions(-DUSE_HIP=1 -DUSE_ROCM=1)`, so the struct layout agrees across TUs. (A first local commit b944449 had a wrong word in its message, "non-causal"; it was amended before any push, so 2d3ab53 is the only published commit.)

`advance-head ZhiLight 2d3ab53...` done. `classify 6173bd4 2d3ab53` -> `class=mixed arch_independent=False inert=False` (all three files "mixed").

### Evidence at 2d3ab53

- HIP (gfx950): incremental rebuild rc=0, 0 errors. 12-file kernel test set: **77 passed in 5.80s** (was 62/15).
- CUDA (nvcc 12.8, `USE_HIP=OFF`, arch 89, the recipe in the fix-round section with deps reinstalled in this job's `$FLEET_VENV`: torch 2.4.1+cu121, pybind11 3.0.1, flash-attn 2.7.0.post2 cu12torch2.4cxx11abiFALSE cp311, NCCL from nvidia-nccl-cu12 linked under `<job>/cudadeps/nccl`): fresh build dir, `cmake --build ... --target C internals_ -j 64` rc=0, 0 errors, [93/93], both modules link.
- Jargon: `python3 utils/jargon.py --port ZhiLight` clean before the push.

## Review 2026-12-08 (reviewer, linux-gfx950, fork moat-fix-81 @ 2d3ab53, delta 1b7a1c9...2d3ab53)

pr-review, local-branch mode, inline fact-check (no child dispatch; the delta is 5 files, +34/-7, of which 2d3ab53 is the new part: 3 files, +15). d16c3db and 6173bd4 were reviewed clean at 6173bd4 and are unchanged. Checked for 2d3ab53: CUDA path (`unifdef -UUSE_HIP` identical to 6173bd4 for all three files; the only `(cublasLtHandle_t)` cast left in the tree is the CUDA branch of `current_cublas_handle`; `DeviceHandles` layout unchanged on CUDA; CUDA nvcc 12.8 build 0 errors at 2d3ab53), ODR (`USE_HIP` comes from the top-level `add_definitions`, so every TU sees the same `DeviceHandles` layout), handle lifetime (created after the hipBLAS handle under the ctor's `DeviceGuard`, destroyed first in the dtor; `DeviceHandles` is only ever held by pointer (`new` in `EngineImpl`, `std::vector<DeviceHandles*>`), so the defaulted move ctor never runs and nothing double-destroys the handle), graph capture (the handle is created at engine construction, never during a capture), streams (`hipblasLtMatmul` takes the stream per call, so the Lt handle needs no `SetStream`), all six `current_cublas_handle()` callers (gemm.cpp x5, linear.cpp int8) are hipBLASLt calls, wave width (no device code changed), commit hygiene (title 48 chars, `[ROCm]` earned (hipBLASLt-only change), AI disclosure, Test Plan with commands, no trailer, ASCII), jargon clean, branch 0 behind upstream/main and fork main. The cuda-to-rocm lesson on the handle cast matches the evidence (port log, rocprofv3 trace, standalone `cast.cpp`).

No findings.

### Recommendation
Approve.

## Validation 2026-12-08 (linux-gfx950, validator): fix-round head 2d3ab53

Platform: linux-gfx950, AMD Instinct MI355X (gfx950:sramecc+:xnack-), warpSize 64, CC 9.5, GPU 6 pinned via `ROCR_VISIBLE_DEVICES=6` (no HIP_VISIBLE_DEVICES from the dispatcher; all 8 GPUs idle at start), `ulimit -c 0`, one GPU process at a time. TheRock ROCm 10.1.0 SDK (`/opt/python-3.11-venv`), ROCm torch 2.16.0a0+git6c3af02, Python 3.11; transformers 4.46.3, tokenizers 0.20.3, huggingface_hub 0.36.2, safetensors, regex in `$FLEET_VENV/rocm-extra` (`--no-deps --target`).

Fresh build directory at 2d3ab5316fda557c1cd5e053e46b93d8751ef581 (fork clone HEAD, tree clean), the fix-round HIP recipe with `-B <job>/build-hip-val`: configure rc=0, build rc=0 [84/84]; `llvm-objdump --offloading`: 32 / 26 entries, all `amdhsa--gfx950`.

```
ln -sf <job>/build-hip-val/C.cpython-311-x86_64-linux-gnu.so <job>/build-hip-val/tests/py_export_internal/internals_.cpython-311-x86_64-linux-gnu.so projects/ZhiLight/src/zhilight/
export ROCR_VISIBLE_DEVICES=6
utils/timeit.sh ZhiLight test -- bash -c "cd projects/ZhiLight/src && PYTHONPATH=.:$FLEET_VENV/rocm-extra /opt/python-3.11-venv/bin/python3 -m pytest -q -p no:cacheprovider tests/test_softmax.py tests/test_attn_softmax.py tests/test_rotary_embedding.py tests/test_feedforward.py tests/test_linear.py tests/test_embedding.py tests/test_arthmetic.py tests/test_concat_tensor.py tests/test_index_along_dim.py tests/test_log_prob.py tests/test_attention.py tests/test_lazy_loader.py"
# run 1: 77 passed in 5.81s
# run 2: 77 passed in 5.81s
```

77/77 on gfx950 for the first time (6173bd4 and 1b7a1c9: 62 passed, 15 failed).

Quant probe (notes-fix81-scripts.md, extractor + probe.hip copied out of the md into `agent_space/qprobe/`, `hipcc -O3 --offload-arch=gfx950 ...` as recorded): quant_group_32 half/bf16 at M=32/256/8224 0 q / 0 scale-bit mismatches; dequant_sum_quant_g32 half/bf16 at WS=2/4/8, M=257 0/0; fixture q=64, scale 0.00787353515625, reconstructed 0.50390625. quant_group_32_v2 scale mismatches every scale as at every earlier commit (the uncalled upstream kernel), which is the only reason the probe prints FAIL.

Gates: CUDA gate at 2d3ab53 done by the porter round (nvcc 12.8, arch 89, 0 errors, 93/93). Jargon clean. Docs: no change needed (no build-procedure change). Integrity: `.so` symlinks removed, `git -C projects/ZhiLight/src status --porcelain` empty, HEAD 2d3ab53.

Verdict: `set-state ZhiLight linux-gfx950 completed` at 2d3ab53.

Other platforms: `carry-forward ZhiLight linux-gfx90a|linux-gfx1100 2d3ab53 source-class ...` refused by the tool (6173bd4..2d3ab53 classifies `mixed`). `binary-equiv --host-checked` is not claimable: the delta deliberately changes host behavior (which handle hipBLASLt receives), which codeobj_diff cannot see. OWED at 2d3ab53: linux-gfx1100 (wave32 gate; `fix-ready ZhiLight` blocks only on it) full revalidation. linux-gfx90a reads revalidate but its wave64 gate is satisfied by this linux-gfx950 pass, so its re-test is additive evidence, not a gate. Both (12-file test set, 77 expected; the quant probe is optional because the quant kernels did not change after 6173bd4). Windows is waived. The laptop (windows-gfx1151, if dispatched) is under the waived windows gate.

## Validation 2026-12-08 (linux-gfx1100, validator): fix-round head 2d3ab53

Platform: linux-gfx1100, AMD Radeon Pro W7800 48GB (gfx1100), warpSize 32, CC 11.0, GPU 0 pinned with `ROCR_VISIBLE_DEVICES=0` (no HIP_VISIBLE_DEVICES from the dispatcher; all 4 GPUs idle at start per `amd-smi monitor`/`amd-smi process`), `ulimit -c 0`, one GPU process at a time. Full revalidation: 6173bd4..2d3ab53 changes which handle hipBLASLt receives (host behavior), so no carry-forward (`classify` in this job printed `class=unknown ... -> revalidate` because the fork clone was not yet present; the gfx950 validator recorded `mixed`).

Toolchain: identical to this platform's 6173bd4 run. TheRock ROCm 10.1.0 SDK (`/opt/python-3.11-venv/bin/rocm-sdk version` 10.1.0), ROCm torch 2.16.0a0+git6c3af02 (HIP 7.16.26385), Python 3.11; transformers 4.46.3, tokenizers 0.20.3, huggingface_hub 0.36.2, safetensors, regex, fsspec in `$FLEET_VENV/rocm-extra` (`pip install --no-deps --target`).

### Build (fresh clone, fresh build dir)

```
GIT_LFS_SKIP_SMUDGE=1 git clone --branch moat-fix-81 https://github.com/AMD-Ecosystem/ZhiLight.git projects/ZhiLight/src
# HEAD 2d3ab5316fda557c1cd5e053e46b93d8751ef581; lfs pre-push moved to .git/hooks/pre-push.lfs-orig; moatlib.py protect-fork ZhiLight -> installed; git lfs pull
R=$(/opt/python-3.11-venv/bin/rocm-sdk path --root)
export ROCM_PATH=$R HIP_PATH=$R PATH=$R/bin:/opt/python-3.11-venv/bin:$PATH CPLUS_INCLUDE_PATH=$R/include/rccl:$R/include
HIPCXX=$R/lib/llvm/bin/clang++ ZHILIGHT_USE_HIP=1 ENABLE_NCCL_TP=on TESTING=1 cmake -S projects/ZhiLight/src -B agent_space/zhilight-build-gfx1100-2d3a -GNinja \
  -DUSE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DCMAKE_HIP_PLATFORM=amd \
  -DCMAKE_PREFIX_PATH=$R -DCMAKE_BUILD_TYPE=Release -DWITH_TESTING=ON \
  -DPYTHON_EXECUTABLE=/opt/python-3.11-venv/bin/python3 -DPython_EXECUTABLE=/opt/python-3.11-venv/bin/python3
utils/timeit.sh ZhiLight compile -- cmake --build agent_space/zhilight-build-gfx1100-2d3a --target C internals_ -j 32
# configure rc=0; build rc=0, [84/84], 0 errors
llvm-objdump --offloading <C.so / internals_.so> | grep -o 'amdhsa--gfx[0-9a-z]*' | sort | uniq -c
# 32 / 26 entries, all amdhsa--gfx1100
```

### 12-file kernel test set

```
ln -sf <build>/C.cpython-311-x86_64-linux-gnu.so <build>/tests/py_export_internal/internals_.cpython-311-x86_64-linux-gnu.so projects/ZhiLight/src/zhilight/
export ROCR_VISIBLE_DEVICES=0
utils/timeit.sh ZhiLight test -- bash -c "cd projects/ZhiLight/src && PYTHONPATH=.:$FLEET_VENV/rocm-extra /opt/python-3.11-venv/bin/python3 -m pytest -q -p no:cacheprovider tests/test_softmax.py tests/test_attn_softmax.py tests/test_rotary_embedding.py tests/test_feedforward.py tests/test_linear.py tests/test_embedding.py tests/test_arthmetic.py tests/test_concat_tensor.py tests/test_index_along_dim.py tests/test_log_prob.py tests/test_attention.py tests/test_lazy_loader.py"
# run 1: 77 passed in 6.62s
# run 2: 77 passed in 4.14s
# CC:110, mp_count:35, L2 Cache:6MB, max_smem:64KB
```

77/77, the same count as this platform's 6173bd4 and cffe5a4 runs. The real hipBLASLt handle changes nothing observable here.

### Quant probe (notes-fix81-scripts.md, `--offload-arch=gfx1100`)

```
python3 -I agent_space/qprobe/extract.py projects/ZhiLight/src/src/nn/quant/int8/quant_reduce_kernel.cu agent_space/qprobe/kernels.inc
$R/bin/hipcc -O3 --offload-arch=gfx1100 -ffp-contract=on -DUSE_HIP=1 -DUSE_ROCM=1 -I$S/hip_compat -include $S/hip_compat/zhilight_cuda_to_hip.h \
  -I$S/3rd/bmengine/bmengine/include -Iagent_space/qprobe agent_space/qprobe/probe.hip -o agent_space/qprobe/probe
ROCR_VISIBLE_DEVICES=0 utils/timeit.sh ZhiLight test -- agent_space/qprobe/probe
```

- quant_group_32 half/bf16 at M=32/256/8224: 0 q mismatches, 0 scale-bit mismatches (all six).
- dequant_sum_quant_g32 half/bf16 at WS=2/4/8, M=257: 0 q / 0 scale-bit mismatches (all six). Fixture q[0.5 lane]=64, scale 0.00787353515625, reconstructed 0.50390625 (the CUDA base result).
- quant_group_32_v2 (uncalled upstream kernel): q 0 mismatches; scale-bit 32/32, 256/256 at M=32/256, and 8223/8224 (half) / 8224/8224 (bf16) at M=8224. The 6173bd4 run recorded 8224/8224 for half; one scale matching the reference by chance in a kernel whose scale writeback is wrong is not a difference in the code under test. The probe prints FAIL (rc=1) only because of `_v2`, as on every platform and commit.
- Identical to this platform's 6173bd4 result for the two kernels the round changed (expected: the quant kernels did not change after 6173bd4).

### hipBLASLt handle-cast reproducer on gfx1100 (cast.cpp, notes-fix81-scripts.md)

```
$R/bin/hipcc -O2 --offload-arch=gfx1100 cast.cpp -o cast -L$R/lib -lhipblaslt -lhipblas -Wl,-rpath,$R/lib
ROCR_VISIBLE_DEVICES=0 ./cast
```

Real `hipblasLtCreate` handle and the cast `hipblasHandle_t`: max_abs_err 0 at M=16/32/64 (K=4, N=2), nonzero_past_end 0 for both. On gfx1100 with ROCm 10.1 the invalid cast happens to give right answers, which is why this platform passed 77/77 before 2d3ab53; gfx950 gives 3.375 at M>=32 with the same program. The fix is still required (the cast is unsupported API), it just has no observable effect here.

### Gates and integrity

- CUDA gate at 2d3ab53: done by the porter round 2 (nvcc 12.8, arch 89, 0 errors, 93/93); not repeated.
- Jargon: `python3 utils/jargon.py --port ZhiLight` clean (after `git -C projects/ZhiLight/src fetch origin main:main`).
- Docs: no build-procedure change this round.
- Fork tree: `.so` symlinks removed, `git -C projects/ZhiLight/src status --porcelain` empty, HEAD 2d3ab5316fda557c1cd5e053e46b93d8751ef581. No fork commits or pushes.

Verdict: `set-state ZhiLight linux-gfx1100 completed` (wave32 gate at 2d3ab53). With linux-gfx950 completed at 2d3ab53 (wave64) and windows waived, the "Still owed" item in the fix review PR draft below is satisfied; linux-gfx90a at 2d3ab53 is additive evidence only.

## Fix review PR draft (moat-fix-81 -> moat-port), for jeff; NOT opened

Title: `Fix round for zhihu/ZhiLight#81: CUDA build, int8 quant reduction, gfx950 GEMM`

Body (the `## Upstream reply` section is the only part posted upstream, after the merge):

On https://github.com/zhihu/ZhiLight/pull/81 (head 1b7a1c9) the maintainer validated on an RTX 4090 with CUDA 12.8.93 and reported two CUDA-path regressions. First, `radixSortPairsDescending` in `src/generator/random_util.cu` used `hipError_t`, `hipStream_t` and `hipSuccess` unguarded, so the full CUDA build (`USE_HIP=OFF`) fails. Second, the three int8 group-quant kernels in `src/nn/quant/int8/quant_reduce_kernel.cu` switched from `warpReduceMaxB<T>` to `warpReduceMaxWidthB<float, 32>`, which also changed the CUDA reduction dtype and the INT8 TP re-quantization result (their fixture: 64 became 63). Validating this round on an MI355X also exposed a pre-existing HIP bug that made 15 of 77 kernel tests fail on gfx950, fixed in the third commit.

Commits on the staging branch, on top of the published 1b7a1c9:

- d16c3db Use CUDA runtime names in the radix-sort wrapper
- 6173bd4 [ROCm] Keep the CUDA int8 group-quant max reduction unchanged
- 2d3ab53 [ROCm] Give the Lt GEMMs a real hipBLASLt handle

Compare: https://github.com/AMD-Ecosystem/ZhiLight/compare/1b7a1c9...2d3ab53

The HIP side of 6173bd4 differs from the maintainer's suggestion. It uses `warpReduceMaxWidthB<T, 32>`, not `<float, 32>`: width 32 is required on wave64, FP32 is not, and reducing in T makes HIP quantize exactly like CUDA.

2d3ab53: `Context::current_cublas_handle()` returned the hipBLAS handle cast to `cublasLtHandle_t`. cuBLAS documents that cast; under hipBLAS the handle is a rocBLAS object, so hipBLASLt read a handle it does not own. On gfx950 an FP16 GEMM then stored FP32 results into the FP16 output from M = 32 (test_linear and test_feedforward at batch 4, sequence 8, and all 8 test_attention cases), while gfx90a and gfx1100 happened to pass. The HIP build now creates a hipBLASLt handle per device; the CUDA branch keeps the cast, and the three files are identical to before under `unifdef -UUSE_HIP`. A standalone hipBLASLt program reproduces the failure with the cast handle and is exact with a real one, so this was a port bug and there is no ROCm issue to file.

Evidence at 2d3ab53:

- CUDA (nvcc 12.8, `USE_HIP=OFF`, arch 89, the maintainer's configuration): full `C` + `internals_` build with zero errors (also at d16c3db and 6173bd4). The 1b7a1c9 `random_util.cu` reproduces the maintainer's four errors with the same command.
- CUDA vs base ee84468 (at 6173bd4; 2d3ab53 adds only `USE_HIP`-guarded lines): device SASS identical for 42 of 43 `.cu` objects, including `quant_reduce_kernel.cu.o` and `attention_kernel.cu.o`. `topk.cu.o` differs only in scheduling (same functions, same shuffle count), from the original port's `warpXorShfl` wrapper, which is semantically identical on CUDA and not touched here. The three quant kernels' token streams after `nvcc -E` are identical to base.
- A scan of every added line in the PR diff found no other hip identifier reachable from the CUDA build.
- MI355X (gfx950, wave64): kernel test set 77 passed, twice (62/15 before 2d3ab53). The quant kernels compiled from the fork file match a T-typed (CUDA-base) reference with 0 value and 0 scale-bit mismatches for FP16/BF16 at world sizes 2, 4 and 8, and the maintainer's fixture gives 64.
- MI250X (gfx90a) and W7800 (gfx1100): 77 passed and the quant probe clean at 6173bd4.

Still owed before the round can merge:

- wave32: a W7800 (gfx1100) re-test at 2d3ab53 (the delta changes the handle every GEMM uses, so the 6173bd4 result does not carry forward). wave64 is satisfied by the MI355X run at 2d3ab53; an MI250X (gfx90a) re-test is extra evidence.

## Upstream reply

My agent came up with this analysis, but I've read and approved it.

> - CUDA build: the radix-sort wrapper and its call site now use `cudaError_t`, `cudaStream_t`, `cudaSuccess` and `(cudaStream_t)0` (d16c3db). The full `C` and `internals_` build with `USE_HIP=OFF`, arch 89 and nvcc 12.8 now finishes with zero errors; the old file reproduces your four errors with the same command.
> - INT8 re-quantization: the CUDA path is back to `warpReduceMaxB<T>` in all three kernels (6173bd4). After `nvcc -E` the three kernels are token-identical to ee84468, and the SASS of `quant_reduce_kernel.cu.o` matches the base build.
> - HIP still needs a width-32 reduction, because on a 64-lane wavefront the full-width one would mix two groups, but it does not need FP32. It now uses `warpReduceMaxWidthB<T, 32>`, so it reduces in the same type as CUDA. On an MI355X your fixture gives 64, and the kernels match a reference that reduces in T with no value or scale mismatches.
> - One more ROCm-only commit (2d3ab53): the HIP build now gives the cuBLASLt-style GEMMs their own hipBLASLt handle. The cast from the cuBLAS handle that cuBLAS allows is not valid for hipBLAS and gave wrong GEMM results on MI355X. The CUDA code keeps the cast, so nothing changes there.

## For our review

- Pre-existing findings registered as deferrals: `zhilight-therock-rocm-root` (the HIP build assumes `/opt/rocm`, so with TheRock's Python SDK it needs `CPLUS_INCLUDE_PATH`; still open, jeff to rule) and `zhilight-gfx950-hipblaslt-gemm` (root-caused and fixed in 2d3ab53; summary amended, status set to done; the ruling field stays jeff's).
- Making `topk.cu` SASS-identical to base (a macro instead of the `warpXorShfl` template) is optional and not done.

## Lesson for cuda-to-rocm: HIP_VISIBLE_DEVICES plus a test-set CUDA_VISIBLE_DEVICES aborts the process

Belongs in references/diagnosis.md (environment failures). With the ROCm 10.1 runtime, a process that has `HIP_VISIBLE_DEVICES` set and also sets `CUDA_VISIBLE_DEVICES` (ZhiLight's `tests/__init__.py` does `os.environ["CUDA_VISIBLE_DEVICES"] = "0"`) aborts on the first HIP initialization, here at `import torch` under pytest, with `F ... agent.cpp:251] Conflicting visibility of agent-N between HIP_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES` and `Fatal Python error: Aborted`. It looks like a crash in the port's module load. Older runtimes only warned. Pin the GPU with `ROCR_VISIBLE_DEVICES=<n>` instead: the test's `CUDA_VISIBLE_DEVICES=0` then indexes inside that pin, and nothing conflicts. (ZhiLight, MI355X)

## Lesson for moat-porting: protect-fork refuses a clone that has git-lfs's pre-push hook

`moatlib.py protect-fork` will not replace a pre-push hook it did not write, and `git clone` of an LFS repository installs git-lfs's `pre-push`, so the fork clone is left UNPROTECTED. When the round adds no LFS objects, move the lfs hook aside (`.git/hooks/pre-push.lfs-orig`) and rerun protect-fork. A chained hook in protect-fork would be the durable fix. Clone with `GIT_LFS_SKIP_SMUDGE=1` and `git lfs pull` when the build needs the LFS files. (ZhiLight)

## Lesson for cuda-to-rocm: a cuBLAS handle cast to cublasLtHandle_t is not a hipBLASLt handle

Belongs in references/libraries.md ("BLAS, hipBLASLt and Composable Kernel"). cuBLAS documents that any `cublasHandle_t` may be cast to `cublasLtHandle_t`, and CUDA code does it to share one handle (`(cublasLtHandle_t) cublas_handle`). A compat header that maps both names turns it into a `hipblasHandle_t` (a rocBLAS handle) cast to `hipblasLtHandle_t`; it compiles, and hipBLASLt then reads the rocBLAS object as its own handle. No error status comes back. On an MI355X (gfx950, ROCm 10.1) an FP16-in/FP16-out GEMM with FP32 compute came out right at M = 16 and wrong from M = 32 (the FP32 results stored into the FP16 output, read back as garbage and NaN), while the same build passed on gfx90a and gfx1100, so it looked like a gfx950 hipBLASLt or heuristic bug: the chosen solution, its launch grid and every heuristic candidate were correct in a standalone program with a real handle. Grep the port for casts to `cublasLtHandle_t` and give hipBLASLt its own `hipblasLtCreate` handle under the HIP build. (ZhiLight)

Promoted to references/libraries.md in 519895d6.
