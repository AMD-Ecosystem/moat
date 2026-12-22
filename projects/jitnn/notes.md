# jitnn notes

## Intake screen (2026-12-21, linux-gfx1100)

Requested in port request https://github.com/AMD-Ecosystem/moat/issues/75 (filed 2026-12-11 by kotselidis, who authors most of upstream's merged PRs, so the request comes from the upstream maintainer side). The request says: "It builds on TornadoVM that now has HIP support but more optimization is needed", and lists cuBLAS and cuDNN as the CUDA libraries used. Screen run headless by jeff's request, so nothing was decided here.

Upstream https://github.com/beestream-ai/jitNN, default branch `main` (screened at `25c4439697e5a686ab8b4bd00e51fca7a0f382d2`, 2026-12-19), with active work on `develop` (`56de139010aa96e2523937fcba5f53179f8fbfae`, 2026-12-19). Created 2026-09-30, pushed 2026-12-21, not archived, 29 stars, 2 forks. Shallow screening clone: `agent_space/jitnn-screen`.

### What it is

A deep-learning library for the JVM (tensors, autograd, layers, optimizers, ONNX/TensorFlow/GGUF loaders, a DJL engine) in pure Java on TornadoVM. 459 Java files, about 96k lines under `src/main`; no `.cu`/`.cuh`/`.c`/`.cpp`, no CMake, no submodules. Every GPU operator is a Java kernel that TornadoVM JIT-compiles for CUDA (PTX), OpenCL, Metal or HIP. Build: Maven wrapper, `maven.compiler.release` 22, TornadoVM `8.3.0-jdk22plus` from Maven Central (develop accepts `-Dtornadovm.version=8.3.1-jdk22plus-dev`). Device tests: `./mvnw test -Paccel-tests -pl jitnn-core -Djitnn.test.tornadovm.backend=hip` (and `scripts/ci/accel-tests.sh <cuda|opencl|metal|hip>`). Like jitllm, this is not a hipify port: it is backend enablement over the TornadoVM HIP backend.

### Licence

`python3 utils/licenses.py check beestream-ai/jitNN`: Apache-2.0, tier 1, cleared to contribute. LICENSE read: Apache License 2.0; NOTICE "Copyright (c) 2026 Beestream Ltd." with three third-party entries: jitllm kernels under MIT (Beehive lab; `kernels/jitllm/`, parts of `Q8Kernels.java` and `MmaGemmKernels.java`, each file repeating the notice), the Iris data set under CC BY 4.0, and the Maven Wrapper under Apache-2.0. No other LICENSE/COPYING files, no vendored native code or binaries. `python3 utils/licenses.py scan-nvidia agent_space/jitnn-screen`: no NVIDIA proprietary licence text.

Contribution needs a CLA: `CONTRIBUTING.md` requires signing the Beestream Contributor License Agreement (`CLA.md`, based on the Apache ICLA v2.2; a `CCLA.md` corporate form also exists) before a first PR merges, checked by cla-assistant.io on the PR. Who signs for AMD (individual or corporate CCLA) is a person's decision before any upstream PR.

### Duplicate effort

- AMD-Ecosystem/jitNN, AMD-Ecosystem/jitnn, ROCm/jitNN: 404. `gh search repos jitnn`: only beestream-ai/jitNN, beestream-ai/jitNN-benchmarking and a user demo (paulk-asert/groovy-butterflies).
- Forks: stratika/jitNN and orionpapadakis/jitNN, both upstream contributors' personal forks; no AMD effort.
- Upstream PRs (all states, 67 numbers): no open HIP/ROCm/AMD PR. Merged HIP work by the upstream team itself: #47 "Run FP16 products on AMD WMMA matrix cores under HIP" (kotselidis), #52 "Find the NVIDIA and AMD drivers when TornadoVM's check of them is not exported", #54 "Add TornadoVM HIP option to pull request template", #49/#50 (one jar with every backend including HIP), issue #60 "Add hip into the bom" (closed).
- Branches: none matching hip/rocm/amd (`develop`, `feat/*`, `fix/*`, `deps/*`, `release/*`).
- Open HIP issue: #51 "LU on HIP (Radeon 890M, gfx1150): six GoldenAccelTest failures from a stale pivot read" (stratika): `LinalgKernels.lu` row swaps wrong on HIP gfx1150 only (lu_factor, inv, det, slogdet); passes on CUDA and OpenCL on the same machine and reportedly on the R9700.
- Docs grep: README states AMD GPUs run on "HIP (TornadoVM) | validated (Radeon AI PRO R9700, RDNA4) for the core operators and the `jitnn-nn` device tests that need no staged data; FP16 products on WMMA matrix cores (validated on RDNA4, expected to work on RDNA3)". `docs/OPERATORS.md`: on HIP the device tests of `jitnn-core` pass.

Assessment: upstream support for HIP is authoritative (the maintainers' own) and incomplete, so this is "validate and improve", not a port from scratch and not `already-supported` in the mature sense: on HIP jitNN runs only its own JIT kernels; every vendor library, graph capture, multi-GPU collectives and the non-FP16 matrix-core paths are CUDA-only (below). No other AMD team effort found.

### Dependency: TornadoVM (hard)

`depends_on: [TornadoVM]`. The HIP backend merged upstream as beehive-lab/TornadoVM#1327 (2026-11-17), and upstream `develop` now has HIP providers under the same library names jitNN calls: `HipBlasLibraryProvider`/`HipBlasLtLibraryProvider` (tornado-cublas), `MIOpenLibraryProvider` plus CK attention and conv-epilogue (tornado-cudnn, `ck-hip`), `HipFftLibraryProvider` (tornado-cufft), `HipsparseLibraryProvider` (tornado-cusparse), `ComposableKernelLibraryProvider` (tornado-cutlass), and RCCL in `NcclNativeLib` (tornado-nccl). These came from the MOAT TornadoVM port (projects/TornadoVM notes, commits 3-10). TornadoVM releases since: 8.2.0 (2026-11-24), 8.3.0 (2026-12-10), 8.3.1 (2026-12-20). jitllm (MOAT project, also TornadoVM-based) is related but not a dependency; NOTICE shows jitNN copied some jitllm kernels.

### CUDA surface and HIP gaps (what a port would do)

- `engine/Native.java`: the `Lib` enum binds CUBLAS, CUDNN, CUFFT, CUSPARSE, CUTLASS and NCCL to `TornadoVMBackendType.CUDA` (MLX to METAL), so `-Djitnn.native` never engages on HIP although TornadoVM would dispatch to hipBLAS(Lt)/MIOpen/CK/hipFFT/hipSPARSE/RCCL. Also sets `tornado.cuda.payloadAlignment=128` for cuBLAS; a HIP equivalent may matter for hipBLASLt.
- `natives/Cuda.java` (488 lines): library tasks via `CuBlas::`, `CuBlasLt::`, `CuDnn::` (conv fwd/bwd data/filter, NHWC, FP16, softmax, SDPA), `CuFft::`, `Cusparse::cusparseSpMM`, `Cutlass::cutlassHgemm[Batched]`, and by-name calls such as `call("nvidia/cublaslt", "ltMatmul...")`; `natives/Libs.java` (839 lines) does availability probes. Whether the HIP providers answer every function used (TF32 GEMMs, cuBLASLt bias/ReLU/GELU epilogues in FP32, cuDNN backward convolutions, packed-QKV SDPA) has to be checked per call; CK attention is skipped under the Visual Studio generator on Windows, so SDPA reports unsupported there.
- Graph capture: `PlanCompiler.java` (two sites on develop) and `CUDA_GRAPH` gate on CUDA only; TornadoVM HIP supports hipGraph capture.
- Multi-GPU: `dist/NcclCollective.java` refuses non-CUDA devices; RCCL is available through TornadoVM.
- Backend checks: `onCuda()` 7 sites in 6 files, `isCuda()` 9 sites in 5 files, `isHip()` 2 sites, `onMetal()` 3 sites.
- Matrix cores: `Devices.matrixFragments()` requires TornadoVM fragment caps with `groupSize() == 32`, so `FragmentGemmKernels` (FP16 WMMA) runs on RDNA3/RDNA4 only; CDNA (wave64 MFMA) gets no matrix-core path in jitNN. The CUDA `mma`/`asyncCopy` kernels (`MmaGemmKernels`, `MmaInt8Kernels`, `FlashMma`, `GemmKernels`) cover BF16, INT8 and flash attention on NVIDIA; HIP has FP16 GEMM only. TornadoVM's HIP backend already lowers `mma` intrinsics (MFMA on CDNA, WMMA on RDNA3/4), so those families may work on HIP if ungated, after CPU-parity evidence.
- Correctness: issue #51 (gfx1150 LU) is open upstream; worth reproducing on wave32 and wave64 hosts (it may be a TornadoVM HIP backend fault rather than a jitNN one).

### Viability

Yes. Pure Java over a TornadoVM HIP backend that MOAT already ported and upstream merged; the build is Maven against Maven Central artifacts; the device test profile already takes `hip`. The wave64 gate (CDNA) is the most informative: upstream has validated only RDNA4. Windows: TornadoVM HIP has a Windows build, jitNN's docs cover Windows, so the windows gate is plausible (CK attention absent there). Upstream is very active (dozens of PRs in December 2026) and the maintainer asked for the work, so a PR destination exists, subject to the CLA.

### Recommendation

Fork (validate and improve). Enable the TornadoVM HIP library providers, hipGraph capture and RCCL behind jitNN's CUDA-only gates, extend the matrix-core paths to CDNA and the non-FP16 types where TornadoVM lowers them, and validate on wave64, wave32 and Windows. Coordinate with the upstream team, who are doing HIP work themselves (#47, #51), so our changes extend theirs rather than compete. The alternative a person may prefer is a decline as `already-supported`, since jitNN already runs and is validated on RDNA4 upstream; the screen does not recommend it because the vendor-library, graph, multi-GPU and CDNA paths do not exist on HIP today.

## Take-up ruling (2026-12-22, Jeff Daily)

Intake queue row answered: fork (take it up). jeff creates the AMD-Ecosystem fork. Conditions: Beestream's CLA must be signed (by jeff) before any upstream PR is offered.
