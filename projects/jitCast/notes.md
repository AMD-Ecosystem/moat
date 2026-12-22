# jitCast notes

## Intake screen (2026-12-21, linux-gfx1100)

Requested by a community member in port request https://github.com/AMD-Ecosystem/moat/issues/76 (opened 2026-12-11 by kotselidis, Christos Kotselidis, who is also one of jitCast's two contributors and a TornadoVM maintainer at beehive-lab). Intake run at jeff's request as a fleet job. Upstream https://github.com/beestream-ai/jitCast, default branch `main`, screened at `1ea676e688a0dc4e673ebeaa61400a75e6c17d90` (2026-12-11, "Add the contributor license agreements and contributing guide"); 8 stars, not archived, not a fork, active. Shallow screening clone: `agent_space/jitCast-screen`.

### What it is

Zero-shot time-series foundation models (TiRex-2, Timestral, Chronos-2, TimesFM 2.5, t0, Toto 2.0) in pure Java, with the forward pass JIT-compiled by TornadoVM. 147 Java files (about 27.6k lines under `src/main`), 9 Python scripts (checkpoint conversion and golden recording), Maven build (`./mvnw package`), JDK 22+, built against TornadoVM 8.3.0 (`tornadovm.version` in `pom.xml`, SDK modules `tornado-api` and `tornado-cublas`). No `.cu`/`.cuh`/C/C++ sources, no submodules, no JNI or FFM downcalls of its own. Same shape as MOAT's `jitllm`: not a hipify port, but Java backend enablement on top of TornadoVM's HIP backend.

The issue form ticked "Calls CUDA libraries (cuBLAS, cuFFT, cuDNN, Thrust, etc.)". In fact the only library used is cuBLAS, and only through TornadoVM library tasks.

### Licence

`python3 utils/licenses.py check beestream-ai/jitCast`: Apache-2.0, tier 1, cleared to contribute. LICENSE file read: Apache License 2.0; NOTICE: "Copyright (c) 2026 Beestream Ltd". One derived file, `src/main/java/ai/beestream/jitcast/util/Json.java`, comes from beehive-lab/jitllm under MIT (text reproduced in NOTICE), tier 1. `python3 utils/licenses.py scan-nvidia agent_space/jitCast-screen`: no NVIDIA proprietary licence text. No submodules, no vendored native code. Recorded with `set-license-spdx jitCast Apache-2.0 --evidence https://github.com/beestream-ai/jitCast/blob/1ea676e688a0dc4e673ebeaa61400a75e6c17d90/LICENSE`.

Contribution needs a CLA: the screened commit adds `CLA.md` (Beestream individual CLA, based on the Apache ICLA v2.2) and `CCLA.md` (corporate), and CONTRIBUTING.md asks every contributor to sign before a PR is merged. Signing for AMD (individual or corporate) is a person's decision and must happen before any upstream PR; flag it at PR prep.

Model weights (use, not contribution; relevant to validation). jitcast distributes no weights; tests and benchmarks download them from Hugging Face. Per the standing rule that AMD is treated as commercial, the validator records each weight licence before downloading:

- Chronos-2 (`amazon/chronos-2`), TimesFM 2.5 (`google/timesfm-2.5-200m-pytorch`), t0 (`theforecastingcompany/t0-gamma`): Apache-2.0 per the Hugging Face card metadata (API, 2026-12-21).
- TiRex-2 (`NX-AI/TiRex-2`): card metadata says Apache-2.0, while jitCast's docs say only "NX-AI's own licence terms" and the older `NX-AI/TiRex` is under the `nx-ai-community-license`. Read the TiRex-2 repository's licence file before using it.
- Timestral (`mistralai/Timestral-5M` and larger): Modified MIT that "withholds every right from companies whose monthly revenue exceeds $20 million" (jitCast docs/models/TIMESTRAL.md). AMD is over that threshold, so Timestral weights must NOT be downloaded or run for validation. Timestral's device kernels can only be exercised by the kernel-vs-CPU-operator tests that need no checkpoint (`KernelsAccelTest`-style), unless a person rules otherwise.
- Toto 2.0 (Datadog): Apache-2.0 according to jitCast's README and NOTICE; not checked on the card (the model id was not resolved in this screen).

### Duplicate effort

- AMD-Ecosystem/jitCast and ROCm/jitCast: 404. `gh search repos jitcast`: only beestream-ai/jitCast.
- Forks of beestream-ai/jitCast: none.
- Upstream PRs (all states) matching `hip OR rocm OR amd`: none; the repository has no PRs and no issues at all.
- Branches: `develop` (identical to `main`), `perf/plan-memory-footprint`, `results/a100-m4-develop`, `shared-weights`, `timesfm`, `timestral-blas-attention`, `timestral-gaps`. None is HIP, ROCm or AMD work.
- Docs grep: README "Where it runs" lists "Intel, AMD GPUs | OpenCL | expected to work" for every model (not tested); docs/INSTALL.md lists the TornadoVM SDK `8.3.0-jdk22plus-hip` for "Linux x86-64, AMD GPU" with "(TornadoVM's HIP backend, new in 8.2.0; not yet tested with jitcast)". So AMD reach today is the untested OpenCL path with no vendor libraries; the HIP path is documented as an install option and never run. Not `already-supported`.
- Inside MOAT: `jitllm` (beehive-lab/jitllm, review-passed) is the sibling project, the same Java-on-TornadoVM shape and the same maintainers' ecosystem; `Json.java` here is derived from it. Its notes are the reference for this port's recipe (TornadoVM HIP SDK build, surefire GPU suites one class per invocation, HIP capability gating). No overlap of code.
- Maintainer demand: the port request itself is from a jitCast contributor, and the issue says "jitCast builds on top of TornadoVM that has HIP support but jitCast has not been tested or optimized".

### Dependency: TornadoVM (hard)

`depends_on: [TornadoVM]` (MOAT project `TornadoVM`, the HIP backend that merged upstream as beehive-lab/TornadoVM#1327). `moatlib.py dep-blocked` reports READY. TornadoVM 8.3.0 (released 2026-12-10) ships `tornadovm-8.3.0-jdk22plus-hip-linux-amd64` SDKs, the version jitCast pins, so the port can build against the released HIP SDK; a `develop` build with `BACKEND=hip` is the fallback. There is no Windows HIP SDK asset in 8.3.0 (Windows assets are cuda and opencl only), so the windows gate needs a source build of TornadoVM with the HIP backend on Windows (MOAT's TornadoVM was validated on windows-gfx1151).

What TornadoVM's HIP backend provides for the features jitCast uses (checked in TornadoVM `develop` at `fcac1de`, 2026-12-20):

- cuBLAS library tasks: `HipBlasLibraryProvider` maps `cublasSgemm`, `cublasSgemmStridedBatched`, `cublasGemmExFP16`, `cublasGemmExFP16FP32`; `CuBlas.cublasSgemmTF32` is a convenience factory over SGEMM with the TF32 math mode, which the HIP provider turns into `HIPBLAS_XF32_XDL_MATH` (or pedantic). All five `CuBlas::` methods jitCast calls are covered.
- Graph capture: `withCUDAGraph()` is backed by HIP graph capture in `HIPCommandQueue`.
- KernelContext warp MMA (`ctx.mma`, `MMAShape.M16N8K16`, `mmaFragmentA/B`): lowered by the HIP backend to MFMA (CDNA) and WMMA (RDNA3/4) with emulated m16n8 fragment layouts; gfx1250 refused (jitllm notes).
- `TileContext` (CUDA Tile, `nvcc -tilecubin`): CUDA backend only, by TornadoVM's own docs. Not portable; stays CUDA-gated.

### CUDA surface (the port's actual scope)

All CUDA-specific behaviour is backend gating in Java:

- `tornado/GemmMode.java` (`resolve`, line ~44): `AUTO` resolves to `CUBLAS` only for `TornadoVMBackendType.CUDA`; any `cublas()` mode on a non-CUDA backend throws. A HIP device therefore gets `BLOCKED` FP32 KernelContext GEMMs and cannot select hipBLAS. Used by Timestral, Chronos-2, TimesFM, t0 and Toto.
- `tirex2/tornado/TornadoForward.java` (own `GemmMode`, line ~83): same CUDA check for `CUBLAS*` and `CUTILE`; `AUTO` is `TILED` off CUDA.
- cuBLAS library tasks in 5 files: `chronos2/tornado/Chronos2Forward.java`, `t0/tornado/TornadoT0Forward.java`, `timesfm/tornado/TimesFmForward.java`, `timestral/tornado/TimestralForward.java`, `toto/tornado/TornadoTotoForward.java` (`CuBlas::cublasGemmExFP16FP32` x6, `cublasSgemm` x6, `cublasSgemmTF32` x6, `cublasGemmExFP16` x3, `cublasSgemmStridedBatched` x2). These need no change once the gate admits HIP, since TornadoVM routes them to hipBLAS by library name.
- CUDA graph defaults: `<model>.tornado.cudaGraph` defaults to `gemmMode.cublas()` (Chronos2Forward, TornadoT0Forward, TimestralForward, and the others), so HIP gets it once cuBLAS mode is admitted; measure on HIP rather than assume.
- Warp MMA attention kernels, enabled only with `CUBLAS_FP16` (`mmaAttention`): `chronos2/tornado/Chronos2Kernels.java`, `t0/tornado/T0Kernels.java` (`MMA_THREADS = 32 * MMA_WARPS`), `timestral/tornado/TimestralKernels.java`, with `ctx.simdShuffle` quad-lane reductions (`lane ^ 1`, `lane ^ 2`) inside the fragment layout. These rely on TornadoVM's 32-lane warp-op semantics on wave64; CPU-parity tests must cover them on both wave widths.
- CUDA Tile GEMM and attention (`Kernels.gemmHalfTile`, `tirex.tornado.gemm=cutile`, `chronos2.tornado.tileAttention`, off by default): no HIP target in TornadoVM. Keep CUDA-only and say so in the docs.
- Metal `simdgroupMatrix*` kernels: Metal-only, untouched.
- `pom.xml` `accel-tests` profile sets `-Dtornado.cuda.priority=100 -Dtornado.opencl.priority=0`; a HIP run needs `-Dtornado.hip.priority` (or a device id) so the HIP device is `0:0`.
- Docs: README "Where it runs" and "Performance flags", docs/INSTALL.md (HIP SDK row), docs/CONFIGURATION.md and KERNELS.md describe GEMM modes per platform.

### Tests

40 test classes, 11 `*AccelTest` (profile `accel-tests`, device kernels against CPU operators and device engines against recorded goldens). Goldens are recorded with PyTorch reference engines via `scripts/*/dump_golden.py`; tests without goldens are skipped, so a validator must record goldens for each licence-cleared model (see the weight licences above). Upstream CI runs only the non-device tests.

### Viability and recommendation

Viable: yes. Recommendation: fork. The port is Java backend enablement (admit `TornadoVMBackendType.HIP` to the cuBLAS GEMM modes, graph capture and the MMA attention paths, with HIP-appropriate defaults; HIP priority in the test profile; docs), on top of the released TornadoVM 8.3.0 HIP SDK. No CUDA source translation and no new native code; the CUDA Tile path stays CUDA-only. The risks are numerical (FP16/XF32 GEMM tolerances against FP32 goldens, MMA fragment emulation on wave64 and wave32) and validation logistics (Timestral weights cannot be used under AMD's revenue; the TiRex-2 licence needs a read; no Windows HIP SDK in 8.3.0). Before any upstream PR, a person must decide on signing Beestream's CLA.

## Take-up ruling (2026-12-22, Jeff Daily)

Intake queue row answered: fork (take it up). jeff creates the AMD-Ecosystem fork. Conditions: Beestream's CLA must be signed (by jeff) before any upstream PR is offered. Validation must not use the Timestral weights (their licence excludes large companies); the planner picks a model with clear commercial terms and records its licence first.
