# jitllm notes

## Intake screen (2026-11-17, windows-gfx1151)

Requested by jeff. Upstream https://github.com/beehive-lab/jitllm, default branch `main`, screened at `8ccbd7ecae3e49d0d361ed19a8dae4f91fd41c1c` (2026-11-13; repo pushed 2026-11-17, not archived, 296 stars). Shallow screening clone: `agent_space/jitllm-screen`.

### What it is

A pure-Java LLM inference and serving engine (GGUF models: Llama, Qwen2/3/3.5, Gemma3/4, Mistral, Phi3, DeepSeek, Granite, ...) whose GPU work is JIT-compiled by TornadoVM. The repository has no `.cu`/`.cuh`/`.c`/`.cpp` sources and no submodules: everything GPU-specific is Java kernels written against TornadoVM's `KernelContext` intrinsics, plus calls into TornadoVM's own vendor-library modules. So this is not a hipify port. It is backend enablement on top of the TornadoVM HIP backend.

### Licence

`python3 utils/licenses.py check beehive-lab/jitllm`: MIT, tier 1, cleared to contribute. LICENSE file read: MIT, "Copyright (c) 2025 Beehive lab". `python3 utils/licenses.py scan-nvidia agent_space/jitllm-screen`: no NVIDIA proprietary licence text. No submodules or vendored native code.

### Duplicate effort

- AMD-Ecosystem/jitllm and ROCm/jitllm: 404. `gh search repos jitllm`: only beehive-lab and unrelated/demo repos (mikepapadim demos, an unrelated `jitllm/jitllm` org).
- Forks (`repos/beehive-lab/jitllm/forks`): personal forks and GPULlama3.java-era forks (the project's former name); none AMD/ROCm.
- Upstream PRs and issues matching `hip OR rocm OR amd` (all states): none.
- Branches matching hip/rocm/amd: none. `fix/non-nvidia-hardware` exists but is a stale 2025-11 GPULlama3-era scheduler/model-loader branch for the OpenCL path, not a HIP effort.
- Docs grep: README says "NVIDIA (CUDA), Intel & AMD (OpenCL), Apple Silicon (Metal)". AMD GPUs therefore run today through TornadoVM's OpenCL backend, but only on the generic scalar kernel families (see capability gating below): no tensor-core MMA prefill, no shuffle-reduced GEMVs, no dp4a packed path, no vendor libraries, no graph capture, and OpenCL withholds PACKED_HALF2_MATH for an FP16 parity failure. That is functional reach, not mature AMD support, so not `already-supported`.
- Maintainer demand: mikepapadim on beehive-lab/TornadoVM#1327: "We are looking forward to test it with jitLLM." jeff committed publicly to trying jitllm on HIP and posting numbers: https://github.com/beehive-lab/TornadoVM/pull/1327#issuecomment-6928038516

### Dependency: TornadoVM (hard)

`depends_on: [TornadoVM]` (MOAT project `TornadoVM`). The HIP backend merged upstream as beehive-lab/TornadoVM#1327, merged 2026-11-17T13:24:28Z, merge commit `808e42633df104a92e37088dde116063691b7b79`; upstream `develop` now contains `tornado-native-libs/ck-hip` and `cudf-hip`. That PR carried the full HIP port: `TornadoVMBackendType.HIP`, `hip-backend` in `etc/tornado.backend`, MMA intrinsic lowering (4x4 MFMA on CDNA, WMMA on RDNA3/4; gfx1250 refused), 32-lane warp-op semantics on wave64, `cp.async` as a synchronous copy, and `Hip*LibraryProvider` siblings with the same `libraryName()` as the CUDA providers (hipBLAS/hipBLASLt for tornado.cublas, MIOpen + CK attention for tornado.cudnn incl. SDPA, etc.). Per projects/TornadoVM/notes.md: TestCuBlas 27/27, TestCuBlasLt 10/10, TestCuDnn 18/18 (SDPA included) on gfx950. Windows HIP: ck-hip is skipped under the Visual Studio generator, so cuDNN SDPA reports unsupported there (jitllm already falls back to JIT attention when the SDPA probe says no).

jitllm pins `tornadovm.release.version` 8.1.0 in `pom.xml` and builds against `$TORNADOVM_HOME` (SDK modules `tornado.api,tornado.runtime,tornado.cublas,tornado.cudnn,tornado.mlx`). A TornadoVM SDK built from develop with `BACKEND=hip` (or a later release) is what the port builds and runs against.

### How the NVIDIA native libraries are bound

Through TornadoVM, not directly. `src/main/java/org/beehive/jitllm/backend/tornado/ops/nativelib/nvidia/` holds thin `Implementation` classes (`CublasMatMul`, `CublasFp16MatMul`, `CublasDequantizingMatMul`, `CublasLayerProjections`, `CudnnLayerAttention`, 27-35 lines each) that only answer `accepts(step, target)` via `Target.cublas()`; the real work is TornadoVM `LibraryTaskDescriptor`s (e.g. `CuDnn.sdpaForward`) run by TornadoVM's library providers. No JNI, no `System.loadLibrary`, no FFM downcalls in jitllm (its `java.lang.foreign` uses are `MemorySegment` buffer handling). `NativePrefillSupport.java` is the single decision point and is CUDA-specific in exactly these places:

- `Probe.CUBLAS = LibraryProbe.loads(CuBlasLibraryProvider::isAvailable)` and `Probe.CUDNN = ...CuDnnLibraryProvider::isAvailable`: static probes of the CUDA providers. On a HIP-only host these report false, so the native path never engages even though `LibraryRegistry.findProvider` would pick the HIP provider. Needs a provider-agnostic probe (e.g. via `LibraryRegistry.findProvider(name, device)` or the HIP providers' `isAvailable`).
- `cublasLtResolvable()` / `resolvedCublasLt()` look for `libcublasLt.so.12` on `LD_LIBRARY_PATH` and `/etc/ld.so.cache` (guards a cuDNN abort()); `cublasTooOld()` checks Blackwell compute capability vs cuBLAS soname. Must not gate a HIP device.
- `probeSdpaThroughTornado` already goes through `LibraryRegistry.findProvider(CuDnn.LIBRARY_NAME, device)` + `provider.prepare(...)`, so it is backend-neutral and should pick the MIOpen/CK provider on HIP.
- `describe()` strings name cuBLAS/cuDNN.

### Capability and backend gating (the actual port surface)

- `backend/tornado/device/TornadoDevices.java` `capabilitiesOf(type, platformName, deviceInfo)` (~line 182): `TENSOR_CORE_MMA` and `INT8_TENSOR_CORE_MMA` (CUDA, sm >= 80), `SHUFFLE_REDUCED_FP16_GEMV` (CUDA), `PACKED_INTEGER_DOT` (CUDA, sm >= 61), `SINGLE_PASS_RMS` (platform name contains nvidia/cuda) are granted only to `TornadoVMBackendType.CUDA`. `backendId()` maps an unknown type to `BackendId.of(type.name())`, so a HIP device becomes `BackendId("hip")` with only SPLIT_KV_ATTENTION + PACKED_HALF2_MATH: it would run the scalar families. HIP grants need per-arch rules (matrix cores on gfx9 CDNA / gfx11 / gfx12; not gfx1250 until TornadoVM supports it) and CPU-parity evidence for each grant, including the shuffle reductions on wave64.
- `TensorCoreSupport.java`: reads TENSOR_CORE_MMA; javadoc says MMA lowers only on CUDA.
- `CudaGraphDefault.java`: graph capture defaults on only for `BackendId.CUDA`. TornadoVM HIP supports graph capture (hipGraph), so this is a choice to make and measure.
- `ops/Target.java` `cublas()`: native libraries policy && TENSOR_CORE_MMA && `NativePrefillSupport.cublasAvailable()`.
- About 20 files compare against `BackendId.CUDA`/compute capability: `NativeLibrarySupport.java` (5), `TornadoDevices.java` (3), `ModelLoader.java` (3), `DeepSeek2PlanProvider.java` (2), and one each in `CudaGraphDefault`, `Fp16KeyValueSupport`, `Qwen35FFNLayers`, `NativePrefillSupport`, `WeightPrepacking`, and the Llama/Qwen2/Qwen3/Qwen35/Gemma4/Granite/Mistral/Phi3/Devstral/DeepSeekR1DistillQwen plan providers.
- Kernel intrinsics in use (counts across src/main): Metal `simdgroupMatrix*` (thousands; Metal-only families, stay Metal-gated), `simdShuffleDown` 470, CUDA-style `mma`/`mmaLoadA/B`/`mmaStore`/`mmaFragment` and `asyncCopy*` in 12 files (the `*MMA*` prefill layers and `Qwen35MMAKernels`). All are TornadoVM intrinsics that the HIP backend lowers; no kernel source needs translation, but the MMA families have only ever been validated on NVIDIA. `kernels/CuDnnPrefillAttentionKernels.java` is portable layout-adapter JIT kernels around the TornadoVM SDPA call.

### Launcher

Both launchers refuse a HIP-only SDK with "Unsupported backend(s)":

- `jitllm` (Python, repo root): `class Backend(Enum)` OPENCL/CUDA/METAL (lines 26-29), `BACKEND_NAME_MAP` {opencl-backend, cuda-backend, metal-backend} (lines 33-37), `BACKEND_PRIORITY_PROPERTY` (line ~44, `tornado.<b>.priority`), `BACKEND_PRIORITY` (line 53), `detect_installed_backends()` (lines 89-110), `--opencl/--cuda/--metal` flags (line ~744).
- `jitllm4j` (Java single-file launcher): `enum Backend { OPENCL, CUDA, METAL }` (line 8), `BACKEND_PRIORITY` (line 13), name map in `detectInstalledBackends` (lines ~292-296).

Needed: `hip-backend` -> HIP, `tornado.hip.priority`, a `--hip` flag, and the argfile/module wiring. Also `.github/actions/run-inference/action.yml` and the docs (`docs/architecture/models-and-backends.md`, `development.md`) list opencl/cuda/metal. Windows has `set_paths.cmd`, so the windows gate is plausible on the TornadoVM HIP Windows build.

### Scripts

`scripts/manual_cuda_half2_*.sh` and `scripts/profile_cuda_baseline_matrix.sh` are NVIDIA benchmarking helpers; out of scope for the port beyond an optional HIP equivalent for the numbers jeff promised on #1327.

### Viability and recommendation

Viable: yes. Recommendation: fork. The port is Java backend enablement in jitllm (launcher mapping, HIP capability grants, provider-agnostic native-library probes, graph-capture default), resting entirely on the merged TornadoVM HIP backend; no CUDA source translation. Risk is correctness and performance of the MMA and shuffle families on MFMA/WMMA via TornadoVM's emulated m16n8 fragment layouts, which jitllm's CPU-parity gates (419 test classes in `src/test`) are positioned to catch. The maintainers asked for it, and jeff promised #1327 HIP numbers.

## Planning (2026-11-20, linux-gfx942, planner; no GPU used)

### Rulings needed from jeff before a porter starts

The plan ports the whole project. No app, GUI or library layer is deferred. Two questions still need jeff's answer. Nobody could be asked during this job, so neither is assumed.

**Q1. How should a HIP device that reports version 9.0 be treated for the matrix-core (MMA) grants?**

jitllm can see the GPU architecture only through TornadoVM's device description, `Device version : HIP <major>.<minor>` (`HIPDevice.java:211-215` in TornadoVM develop). That string is the HIP compute capability. It tells gfx942 (9.4), gfx950 (9.5), gfx11 (11.x) and gfx1200/1201 (12.0) apart. It cannot tell gfx906, which has no matrix cores, from gfx908 or gfx90a, which have MFMA: all three report 9.0. `HIPTargetDevice.getArchitecture()` returns the real `gfx90a`, but it lives in the HIP driver module, not in the API jitllm compiles against. A wrong grant fails the kernel compile (TC-E4017), and under TornadoVM's default bailout that becomes a silent fall-back to sequential Java. So the rule has to be exact.

- (a) Grant MMA on 9.4, 9.5, 11.x and 12.0 only. A 9.0 device (gfx90a/MI200, gfx908) runs the scalar families, as it does on OpenCL today. This changes jitllm only. MI200 gets no tensor-core prefill.
- (b) First add an `Architecture : gfxNNN` line to TornadoVM's `HIPDevice.getDeviceInfo()` (a one-line TornadoVM change and a follow-up upstream PR, since #1327 has merged), then key jitllm on the gfx name. This is exact on every arch, including gfx90a. It adds a TornadoVM round and makes this port depend on it landing upstream.
- (c) Probe at start-up: compile a one-tile MMA kernel and treat TC-E4017 as "no matrix cores". This is exact and needs no TornadoVM change. It costs a compile on first use, and it is new mechanism that jitllm's maintainers may not want.

Planner's recommendation: (a) now, and (b) as a later TornadoVM follow-up if MI200 matters. The plan is written so that (a) is one line of the rule table and (b) or (c) replaces only the parser.

**Q2. DeepSeek2 on HIP: enable it, or keep it CUDA-only?**

`DeepSeek2PlanProvider` refuses every non-CUDA backend: "every deepseek2 kernel is CUDA's: they reduce with warp shuffles". Warp shuffles are correct on HIP (TornadoVM half-wave lowering), so nothing technical forces the refusal. However, DeepSeek2 has no test fixture in jitllm. `verification.md` says DeepSeek-R1-Distill-Qwen and Devstral are not gated, and no `*AccelTest` loads a deepseek2 model. So the upstream suite cannot judge a HIP enablement.

- (a) Enable it on HIP. The validator does a one-off CPU-reference check: the same DeepSeek-V2-Lite GGUF (about 10 to 16 GB), the same prompt, greedy decoding, CPU against HIP, token and top-5 agreement recorded in notes. This evidence lives outside the suite, like upstream's own CUDA enablement.
- (b) Keep DeepSeek2 CUDA-only. Record it in `surface.json` as scoped out, with "no fixture to verify a HIP enablement" as the reason, and say so in the PR body.

Planner's recommendation: (a), because the refusal's stated reason does not hold on HIP and the check is cheap on an MI300X. `surface.json` lists `family:deepseek2` under `owed` until jeff rules.

### Non-blocking items (no ruling needed to start)

- **N1. Native image / Leyden AOT on HIP.** `docs/native-image.md` builds against a jdk22plus SDK, and TornadoVM compiles kernels at run time in both modes. Whether TornadoVM's HIP driver (FFM) works under SubstrateVM is untested. The porter or validator tries it once on Linux. If it fails for a TornadoVM reason, record the error and bring jeff the scope question. Do not scope it out unasked. (Owed in `surface.json`.)
- **N2. Release coordinates.** `-P release` pins TornadoVM 8.1.0, which predates HIP. A HIP user needs a development SDK until a TornadoVM release carries HIP. The PR body says so; the profile is unchanged (scoped out).
- **N3. Benchmark numbers for TornadoVM#1327.** jeff committed publicly to posting jitllm-on-HIP numbers. The validator records them in this file (plan Test plan 6). Posting them is jeff's action.
- **N4. Planner scope calls jeff may overturn.** These are scoped out with reasons in `surface.json`: upstream CI workflows (no AMD runners; fork Actions disabled), the NVIDIA nsys/ncu profiling scripts, the Class C CI benchmark gate (the HIP tuple is record-only by design), and the Metal-only kernels. These are developer tooling, not product layers.

### What the planning found (beyond intake)

- Build type recorded as `java-tornadovm` (`moatlib.py set-ext-type`). It is a Maven build against `$TORNADOVM_HOME`, with no native compile in jitllm. The TornadoVM Java modules `tornado.cublas`, `tornado.cudnn` and `tornado.mlx` are built for every backend (`tornado-native-libs/pom.xml:28-38`). Only the `ck-hip`/`cudf-hip` shims are behind `-Phip-backend`. So a `BACKEND=hip` SDK satisfies jitllm's `--add-modules` with no pom change.
- TornadoVM develop at `3e260b2c` (2026-11-20) has the following.
  - `TornadoVMBackendType.HIP`.
  - `tornado.hip.priority` (`TornadoOptions.java:156`).
  - `hip-backend` written to `etc/tornado.backend` by `bin/compile`.
  - Platform name `AMD HIP`.
  - TC legality:
    - TC-E4015 (warp ops) is accepted on HIP wave64 (`TargetCaps.warps32()`).
    - TC-E4017 refuses MMA without matrix cores.
    - TC-E4019 refuses a local-memory spin-wait on wave64.
  - `TargetCaps.matrixCores()`: MFMA for gfx908/90a/940/941/942/950, WMMA for gfx11, gfx1200/1201 and gfx1250.
  - Int8 MMA via `__builtin_amdgcn_mfma_i32_4x4x4i8` and WMMA iu8.
  - `tc_dp4a`.
  - hipGraph capture behind the same `withCUDAGraph()`.
  - `HipBlasLibraryProvider`, `HipBlasLtLibraryProvider` and `MIOpenLibraryProvider`, each with a static `isAvailable()`.
  - `LibraryRegistry.findProvider(String, TornadoXPUDevice)`.
- jitllm gates on the CUDA backend in exactly these places: `TornadoDevices.capabilitiesOf`; `NativeLibrarySupport` (5 sites); `NativePrefillSupport` (static CUDA-provider probes, the `libcublasLt.so.12` loader check, the Blackwell check); `nativeLibraryWeights` in 10 plan providers; `Fp16KeyValueSupport`; `WeightPrepacking`; `Qwen35FFNLayers`; `DeepSeek2PlanProvider`; `CudaGraphDefault`. `ModelLoader.java:125` labels a CPU-resolved load as CUDA. That is a pre-existing, documented choice; it is read-only for this port.
- The test surface: 476 test files, 261 `*AccelTest` classes (Class B, `-Paccel-tests`). The Class A tests that pin backend behaviour and need HIP cases are listed in plan.md. Class B classes that `assumeTrue(BackendId.CUDA...)`: `Qwen35F16BatchedPrefillParityAccelTest`, `Qwen35PackedDecodeParityAccelTest`, and `Qwen35DecodeAttentionWarpNumericsAccelTest` (via `TensorCoreSupport`).
- Fixtures (`GoldenFixture.java`): Llama-3.2-1B (F16/Q8_0/Q4_0), Qwen2.5-0.5B, Qwen3-0.6B (many quants), Qwen3-1.7B, granite-3.2-2b, Phi-3-mini, Mistral-7B Q8_0, gemma-4-E2B (BF16/Q8_0/Q4_0), Qwen3.8-27B Q4_0 (16 GB). They are resolved from `$JITLLM_TEST_MODELS` or `~/.jitllm/test-models/`, with SHA-256 pinned.
- Scratch clones (container-local, not records): `projects/jitllm/src` (upstream, depth 1) and `agent_space/tvm-develop` (TornadoVM develop, depth 1).

## Jeff Daily's rulings of 2026-11-30 on the planner questions

- Q2 (DeepSeek2 on HIP): (a). Enable it; the validator does the one-off CPU-vs-HIP check on the same DeepSeek-V2-Lite GGUF (greedy, token and top-5 agreement recorded here).
- Q1 (MMA grant for HIP 9.0 devices): open. Jeff wants the jitllm maintainers asked whether they would take the one-line TornadoVM change (option b, an `Architecture : gfxNNN` line in `HIPDevice.getDeviceInfo()`) first, with the start-up probe (option c) offered as the alternative. Facts checked 2026-11-30 for that question: TornadoVM's HIP compiler already routes MMA by gfx name (`TargetCaps.matrixCores()`: MFMA on gfx908/gfx90a/gfx940-942/gfx950, WMMA on gfx11, gfx1200/1201, gfx1250; TC-E4017 elsewhere), and `HIPDevice.getArchitecture()` is public in the driver module but not in the API jitllm compiles against. TornadoVM develop turned `tornado.recover.bailout` off by default on 2026-09-18 (9eee1c584), so a wrong grant now fails with TC-E4017 instead of silently running sequential Java; jitllm's docs (`docs/architecture/verification.md`, `memory-and-concurrency.md`) still describe the old default.
- Q1, ruled later on 2026-11-30: option (d), and do not ask the maintainers about a TornadoVM API change. On a HIP device, `capabilitiesOf()` reads the gfx name by reflection from `getPhysicalDevice()` (a `HIPTargetDevice`, public interface in the exported `uk.ac.manchester.tornado.drivers.hip` package, public `getArchitecture()`; reflection because CUDA/OpenCL SDKs do not ship the HIP driver module, the same pattern `TaskGraphChainPrinter` uses) and grants MMA exactly where TornadoVM's `TargetCaps.matrixCores()` lowers it (MFMA: gfx908, gfx90a, gfx940, gfx941, gfx942, gfx950; WMMA: gfx11*, gfx1200, gfx1201, gfx1250). If the call is missing or fails, grant nothing (scalar kernels). No issue is filed upstream. Validators benchmark MI200 (gfx90a) with and without the MMA grant, because TornadoVM lowers m16n8k16 there as 4x4x4 MFMA blocks and gfx90a MFMA flushes f16 subnormal inputs; a loss is brought to Jeff.

## Porter round 1 (2026-11-30, linux-gfx942, MI300X)

Requested by Jeff Daily: porter on linux-gfx942, applying his rulings of 2026-11-30 (Q1 option (d), Q2 (a)); N1-N4 as planned, with the N2 update (verify TornadoVM 8.2.0 ships HIP; move the `-P release` pin if so).

### Starting point

- Fork mirror `main` fast-forwarded 8ccbd7ec -> `a7bccaf42d6c` (upstream tip, 108 commits past the planned snapshot) and `moat-port` created from it, both with `moatlib.py mirror-branch jitllm`.
- What upstream did between planning and this round, which changes the plan:
  - beehive-lab/jitllm#284 (merged 2026-11-25) added `--hip`, `hip-backend` and `tornado.hip.priority` to both launchers: plan item 7's launcher half was already done upstream. This round only fixed three help texts and `scripts/tornadovm-dev.sh`.
  - 12e76ecb "Depend on TornadoVM release 8.2.0 for releases" already moved `-P release` from 8.1.0 to 8.2.0 (N2, see below): no pin commit was needed.
  - d1388209 relicensed jitllm from MIT to **Apache-2.0** (plus a Llama3.java MIT appendix, f2958a73). `status.json` still records `license_spdx: MIT`. Apache-2.0 is permissive; the licence record update is a person's call (bring to Jeff).
  - New families after planning: **gpt-oss** (CUDA-only, no fixture; left CUDA-only, ruling owed, see below) and **LFM2 MoE** (fixtures exist; its warp kernels opened for HIP).

### Toolchain (job directory, nothing in shared paths)

- ROCm: TheRock 10.2.0 wheels in `$FLEET_VENV` (`rocm[libraries,devel]==10.2.0`, `rocm-sdk-device-gfx942==10.2.0`); `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`; `ROCM_PATH=HIP_PATH=` that root. Compiler the builds invoke: AMD clang 24.0.0git (ROCm/llvm-project bdc35841c97f) from that root (`hipconfig --version` 7.17.26434), used by TornadoVM's CK HIP build; jitllm itself compiles no native code, and its kernels are compiled at run time by hipRTC from the same SDK.
- JDK: Temurin 21.0.13.1+2 (job dir). Maven: the project's `./mvnw` (3.9.6), private repo `-Dmaven.repo.local=<job>/m2`.
- **TornadoVM: v8.2.0 release source, commit `da4cd10adcedac6ce6af0f69a4db6adfa0176196`** (tag object 6aa8b82c), `TORNADO_CK_GPU_TARGETS=gfx942 make jdk21 BACKEND=opencl,hip` -> `dist/tornadovm-8.2.0-hip-opencl-linux-amd64/tornadovm-8.2.0-hip-opencl`. The release contains the HIP merge (808e42633 is an ancestor), `TargetCaps.matrixCores()` with the ruling's gfx list, and public `HIPTargetDevice.getArchitecture()` in the exported `uk.ac.manchester.tornado.drivers.hip` package.
- AMD OpenCL in this container: `libOpenCL.so(.1) -> $ROCM_PATH/lib/opencl/libamdocl64.so.2` in a job directory on `LD_LIBRARY_PATH`, plus `$ROCM_PATH/lib` (libamd_comgr.so.3), `ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0`. `tornado --devices`: 0:0 OpenCL gfx942:sramecc+:xnack-, 1:0 HIP AMD Instinct MI300X.
- `ulimit -c 0`, `HIP_VISIBLE_DEVICES=0` (dispatcher pin), `timeout` around every GPU run.

### N2: TornadoVM 8.2.0 and `-P release`

- GitHub release v8.2.0 (2026-11-24) ships `tornadovm-8.2.0-jdk21-hip-linux-amd64` and `-jdk22plus-hip-linux-amd64` SDKs.
- Maven Central 8.2.0: `tornado-api` has `TornadoVMBackendType.HIP` (javap), `tornado-cublas` has the `HipBlas*LibraryProvider` classes, `tornado-cudnn` is published. There is **no `tornado-drivers-hip` artifact** on Maven Central (cuda, metal, opencl drivers are). That does not matter for jitllm: the release profile depends only on `provided` api/runtime/cublas/cudnn/mlx, and the driver comes from the user's SDK at run time.
- Upstream already pinned 8.2.0 (12e76ecb), so the pin stays and no commit changes it. Checked: `./mvnw -P release -Dtornadovm.release.version=8.2.0 -Dgpg.skip=true -Dmaven.javadoc.skip=true -DskipTests clean test-compile` BUILD SUCCESS on the port. With 8.1.0 the port fails, **and so does unmodified upstream `a7bccaf4`** (`Lfm2Kernels.java:308`, `GroupedExpertMmaKernels.java:279`: 8.2 APIs). So 8.2 is already the real minimum; development.md said "8.1 or newer", corrected to 8.2.

### What the port changes (fork `moat-port`, 6 commits on `a7bccaf4`)

| commit | what |
|---|---|
| `fadbe716` | `BackendId.HIP`; HIP grants in `TornadoDevices.capabilitiesOf`: SHUFFLE_REDUCED_FP16_GEMV, PACKED_INTEGER_DOT, SINGLE_PASS_RMS on every HIP device; TENSOR_CORE_MMA + INT8_TENSOR_CORE_MMA exactly on gfx908, gfx90a, gfx940, gfx941, gfx942, gfx950, gfx11xx, gfx1200, gfx1201, gfx1250 (ruling Q1 (d)); gfx name read by reflection through `HIPTargetDevice.getArchitecture()` (any failure = unknown = no MMA); `warpShuffleBackend`/`vendorLibraryBackend` predicates; unit tests incl. CUDA grants pinned for cc 5.2/6.1/8.0/9.0/10.0 |
| `1bb3e75a` | warp-shuffle gates admit HIP: FP16 KV (`Fp16KeyValueSupport`), int8 prepacking, Qwen3.5 split-KV, DeepSeek2 (ruling Q2 (a)), LFM2 warp router/expert/vocabulary kernels. gpt-oss stays CUDA-only |
| `f4f9d02f` | native libraries on HIP: hipBLAS / MIOpen probes, CUDA-only cuBLAS soname and Blackwell checks skipped on HIP, 11 providers' `nativeLibraryWeights` via one predicate, install notice and banner name hipBLAS/MIOpen |
| `4061dab3` | `--cuda-graphs` opt-in on HIP (default off until measured); `-Paccel-tests` ranks HIP after CUDA, before OpenCL (`-Dtornado.hip.priority=50`); `tornadovm-dev.sh --backend hip` + rocminfo/amd-smi detection (changes its recipe hash, so CI rebuilds TornadoVM once); README, models-and-backends.md, development.md; launcher help texts |
| `ac8de299` | startup summary reports HIP graph capture (it printed "off" while graphs ran) |
| `8171305b` | withheld on evidence: native libraries opt-in on HIP (not default); Q4_0 prepacking CUDA-only (Q8_0 kept on HIP) |

Kept as the plan said: `ops/nativelib/nvidia/` package and class names, `--cuda-graphs` flag names, `WARP_SHUFFLE` ungranted, `SUBGROUP_SHUFFLE_32` Metal-only. The banner row "Native libraries : cuBLAS" is the implementation's library-task name (`CublasMatMul.library()`), used as a key elsewhere (`plan.runs(..., "cuBLAS")`), so it was left; reviewer may judge it cosmetic.

### Evidence on gfx942

- **Class A** (`./mvnw -Pjdk21 clean install`, `python3 -m unittest discover -s scripts/tests`): upstream `a7bccaf4` 980 run / 0 fail / 4 skipped (3 of the skips only because fixtures were still downloading: Qwen35WeightFootprintTest 2, ModelDescriptionTest 1; ModelLoaderProviderBackendTest 1 skips in both); scripts 103 OK. Port at `8171305b`: 987 / 0 / 1 (ModelLoaderProviderBackendTest), scripts 103 OK (the scripts suite needs `java` on PATH; without it 4 errors + 1 failure in test_tornadovm_dev, environment only).
- **Smoke**: `./jitllm run --gpu --hip -m Llama-3.2-1B-Instruct-Q8_0.gguf --prompt "What is the capital of France? Answer in one sentence." --temperature 0 -v` -> "Device: HIP / AMD Instinct MI300X", "MMA / tensor cores: FP16 tensor-core MMA (Q8_0 weights dequantized) (prefill)", "KV cache: FP16", "The capital of France is Paris." With `--cuda-graphs`: "CUDA graphs : on", decode 90.8 -> 315-329 tok/s on that 8-token answer (not a benchmark).
- **MMA ran on MFMA, not the scalar path**: `./jitllm run --gpu --hip --no-native-libraries --print-kernel -m Llama-3.2-1B-Instruct-F16.gguf` (6x repeated 20-word prompt, batched prefill): the kernels whose bodies call the MMA helper are `TransformerBatchPrefillKernels_gemmMMAQKV`, `TransformerBatchPrefillKernels_gemmMMAGateUp`, `Gemma4BatchPrefillKernels_gemmMMASplitK` and `TensorCoreAttentionKernels_flashAttentionHead64`; they call `tc_mma_m16n8k16` -> `tc_mma_k16<false>`, which under `#if defined(__gfx942__) ... #define TC_MFMA` is `__builtin_amdgcn_mfma_f32_4x4x4f16` (320 occurrences in the dump; bf16 `mfma_f32_4x4x4bf16_1k` too). Banner: "FP16 tensor-core MMA (prefill)"; prefill 692-695 tok/s on 131 tokens.
- **Negative control (R2)**: the same F16 batched parity case with `-Dtornado.hip.compiler.flags=-U__gfx942__` (MFMA route compiled out) fails: TornadoVM 8.2.0's helper now ends in `#error "KernelContext MMA: no matrix-core lowering for this GPU architecture"` instead of the old silent `return c`, so an unrouted architecture is a compile error and, with `-Dtornado.recover.bailout=False`, a test ERROR. Normal run: relL2 7.27e-4 (bound 2e-3), min cosine 0.99999979. TornadoVM review item 9's silent-D=C hazard is closed in 8.2.0.
- **Forced unknown gfx grants nothing** (`scripts`-side probe calling `TornadoDevices.capabilitiesOf` on the live HIP device; log in the job dir): reflected architecture `gfx942` -> int8-tensor-core-mma, packed-half2-math, packed-integer-dot, shuffle-reduced-fp16-gemv, single-pass-rms, split-kv-attention, tensor-core-mma; forced `gfx000`, `gfx906`, `gfx1030` and `''` -> the same set without either tensor-core grant. Unit test `hipMatrixCoreGrantsFollowTheArchitecture` pins the list.

### Withheld on evidence (commit `8171305b`)

1. **Native libraries default on HIP.** `LlamaBatchedPrefillParityAccelTest` (9 cases, one JVM) with native libraries on by default: the last one or two cases error with `[GPUL-MEM-001] ... hipMalloc status=719` in 3 of 3 runs, always after six to eight native-library sessions (every case that ran passed tightly, e.g. Q5_K_M relL2 3.96e-4). With `-Djitllm.nativeLibraries=false`: 9/9, no 719. Upstream on HIP/OpenCL never reaches that path. Native libraries stay admitted on HIP with `--with-native-libraries`. Probable cause on the TornadoVM side (per-plan HIP stream/handle resources in the hipBLAS/MIOpen providers); not root-caused this round. Candidate deferral for TornadoVM (needs Jeff).
2. **Q4_0 prepacking on HIP.** Prepacked Q4_0 batched prefill (unsloth Q4_0, width 128): relL2 0.0478 (bound 0.055), **min cosine 0.99885897 < 0.9991**, identical on every run (CUDA measured 0.0289 / 0.99958). `-Djitllm.q4_0.prepack=false`: 0.0334 / 0.99944 pass; single-token prepacked Q4_0 (`LlamaCpuGpuParityAccelTest#llama3_2_1b_unsloth_q4_0_cpuGpuParity`): 0.0396 / 0.99924 pass. Q8_0 prepacked batched passes, so only Q4_0 is withheld.

### GPU hang seen once

One `./jitllm run --gpu --hip --no-native-libraries --print-kernel` F16 run died with `HW Exception by GPU node-6 ... reason :GPU Hang` (exit -6); the identical command passed twice afterwards, as did the same run without `--print-kernel`. A Class B process on the same GPU (BatchedMatVecF32WarpParityAccelTest) got `hipMalloc status=719` at the same moment and passes on its own. A shortly-after probe saw "No HIPDriver platforms found" once (GPU resetting). Not reproduced; validators should note any recurrence (which kernel was in flight).

### Class B harness note

`./mvnw verify -Paccel-tests` (surefire 3.2.2, one fork per class) dies before any test with `NoClassDefFoundError: uk/ac/manchester/tornado/api/TaskGraph` (and `WorkerGrid`): `runSuitesForkPerTestSet` loads every test class in the Maven JVM, whose class path has no TornadoVM (it comes only through the fork's argfile). Upstream's run as documented hits the same. Workaround used (harness only, nothing committed): one Maven invocation per class, `./mvnw -o -B -Paccel-tests surefire:test -Dtest=<Class> -Dsurefire.failIfNoSpecifiedTests=false -Dmaven.test.additionalClasspath=<the SDK's share/java/tornado tornado-*.jar,tc-*.jar>`.

### Fixtures

`$JITLLM_TEST_MODELS` = job dir, 42 files from Hugging Face, 38 matching the pinned SHA-256. Four have no published file with the pinned hash and are same-named substitutes (valid for CPU-parity gates, which compare both paths on one file, not for golden logits): `Llama-3.2-1B-Instruct-F16.gguf` (unsloth, 7e2a46fe...), `Llama-3.2-1B-Instruct-Q4_0.gguf` (bartowski; the pinned one was quantized locally upstream), `Qwen3-0.6B-Q8_0.gguf` (Qwen/Qwen3-0.6B-GGUF), `qwen2moe/Qwen1.5-MoE-A2.7B-Chat.Q8_0.gguf` (RichardErkhov). Repo for each pinned file: Llama unsloth/Llama-3.2-1B-Instruct-GGUF; Qwen2.5 bartowski; Mistral MaziyarPanahi/Mistral-7B-Instruct-v0.3-GGUF; granite f16 ibm-research/granite-3.2-2b-instruct-GGUF, Q8_0/Q4_K_M bartowski/ibm-granite_granite-3.2-2b-instruct-GGUF; Qwen3-0.6B f16 ggml-org, other quants unsloth; Qwen3-1.7B ggml-org; Phi-3 fp16 microsoft/Phi-3-mini-4k-instruct-gguf, Q8_0/Q4_K_M bartowski; gemma-4 unsloth; Qwen1.5-MoE RichardErkhov/Qwen_-_Qwen1.5-MoE-A2.7B-Chat-gguf; Qwen3.8-27B unsloth; LFM2/LFM2.5 unsloth.

### Hand-off: what each next stage must run

**Reviewer** (`pr-review` on `main..moat-port`, 9 commits):
- Check the grant rule against TornadoVM 8.2.0 `TargetCaps.matrixCores()` (gfx list must match exactly, incl. gfx1250 per the ruling) and the reflection path (`HIPTargetDevice.getArchitecture()`, any failure -> no MMA).
- Judge the per-family HIP withholdings (`8171305b`, `a5be95ed`, `5b83eb1a`): Q4_0 prepacking, native-library default, Gemma 4 packed Q4_0, FP16 KV for Llama Q4_0 / Gemma 4 Q8_0 / Qwen3.5, native for Gemma 4 Q8_0 / Granite F16. Each carries its evidence in the commit body and a one-line code comment. Whether this many special cases is acceptable upstream, versus fixing the cause (FMA contraction, below) first, is the main review question; bring it to Jeff.
- Confirm CUDA selection is unchanged: every edited gate is `CUDA || HIP` where it was `CUDA`, and every withholding is `HIP`-only (`cudaGrantsAreUnchanged` pins the capability sets).
- Class A at head: `./mvnw -Pjdk21 clean install` 988 / 0 / 1 skipped, scripts 103 OK.
- The test-assumption failures listed under Class B (batched-prefill-by-default and stale native refusal) are upstream test issues on any tensor-core device by code reading; a CUDA run is what settles them.

**Validator, wave64 (linux-gfx942 or linux-gfx950)**: TornadoVM 8.2.0 (`da4cd10a`) `make jdk21 BACKEND=opencl,hip`; the full Class B suite with the per-class harness described above (one Maven run per class, SDK jars on `maven.test.additionalClasspath`; never several surefire runs in one directory at once without separate trees, they race on the booter jar); compare against this round's list. Plus: the GLM-4.7-Flash (`deepseek2`) top-5 agreement check (token agreement done here, below); native image (N1) once; benchmarks per plan Test plan 6 including OpenCL on the same card as "before", graphs on/off (`--cuda-graphs`), native on/off; watch for any recurrence of the one-off GPU hang.

**Validator, gfx90a (MI200)**: the same suite, and the MMA on/off benchmark the Q1 ruling asks for. There is no runtime switch for MMA (only `-Djitllm.qwen35.tensorCores=false` for Qwen3.5), so build a scratch copy of the head with `"gfx90a"` removed from `TornadoDevices.hipMatrixCores` (not committed) and compare prefill tok/s and the batched-prefill parity metrics (gfx90a MFMA flushes f16 subnormal inputs) for Llama-3.2-1B F16/Q8_0 and Qwen3-1.7B. A loss goes to Jeff.

**Validator, wave32 (gfx1100 / gfx1151 / gfx1201)**: the same suite on WMMA (R3: long-k drift; record per-element magnitudes for any MMA-family parity miss and withhold `TENSOR_CORE_MMA` on that arch family rather than widen), the RDNA memory subset (R8), CK FMHA on gfx11/gfx12, and Windows last (windows-gfx1151, after both Linux gates).

**CUDA no-regression (instead of an nvcc compile; jitllm has no CUDA source)**: on the mi355 host build jitllm at the head against a `BACKEND=cuda` TornadoVM 8.2.0 SDK and run Class A (`./mvnw -Pjdk21 clean install`, `python3 -m unittest discover -s scripts/tests`); `cudaGrantsAreUnchanged` and the Class A CUDA cases pin the CUDA selections. If an NVIDIA GPU is available, run the Class B classes listed as "test assumption" failures on CUDA to confirm they fail there too (upstream test debt, not this port), and the parity classes as a regression check. `git diff main..moat-port` shows only additive HIP branches in every gate.

### FMA contraction on hipRTC (finding for TornadoVM; question for Jeff)

TornadoVM 8.2.0's default HIP compiler flags let hipRTC contract `a*b+c` into fused multiply-adds; only its strict-FP mode adds `-ffp-contract=off`. Kernels that jitllm checks bit-for-bit against a Java expression then differ by an ulp: `Qwen35Q5_KDequantGemmAccelTest` (decoded halves 0xd449 vs 0xd44a) and `Qwen35MMAQ5_KPairedParityAccelTest` fail on unmodified upstream with HIP as well, and **both pass with `-Dtornado.hip.compiler.flags=-ffp-contract=off`**. The same flag also brings `FacadeParityAccelTest` (GPU) and the prepacked Llama Q4_0 batched parity (min cosine 0.99950) back inside their bounds; it does not fix Gemma 4 packed Q4_0 (8.7%), the two FP16-KV precision cases or lowered Q8_0. Whether TornadoVM's HIP default should stop contracting (as its CUDA path evidently does for these tests), or jitllm's launcher and `accel-tests` argLine should pass the flag, is a decision for Jeff; nothing in this port sets it. If the default changes, the Q4_0 prepacking withholding can likely be dropped (re-measure first).

## Lesson for cuda-to-rocm: hipRTC contracts multiply-adds by default

Reference file: `faults-numerics.md`. A runtime-compiled HIP kernel (hipRTC) is built with floating-point contraction on unless the caller passes `-ffp-contract=off`, so `a*b+c` becomes one fused multiply-add with a single rounding. Code whose tests compare device results bit-for-bit (or at one-ulp tolerances on halves) against a host expression then fails on AMD while the same kernel passes elsewhere, and model-level parity drifts. Symptom: one-ulp differences in FP16 conversions of computed values, "N outputs differ" in paired-kernel tests. Check by recompiling with `-ffp-contract=off`; decide per project whether the reference or the compile flags should change. (jitllm on TornadoVM 8.2.0, ROCm 10.2, MI300X, 2026-12.)

## Lesson for moat-porting: running a Maven/surefire GPU suite one class per invocation

Reference: the fleet section. jitllm's `-Paccel-tests` (surefire 3.2.2, `reuseForks=false`) cannot start at all when the TornadoVM jars reach the forks only through an argfile: fork-per-test-set mode loads every test class in the Maven JVM first (`NoClassDefFoundError` on a TornadoVM type). One Maven invocation per class (`surefire:test -Dtest=<Class>`, the SDK jars on `-Dmaven.test.additionalClasspath`) works and isolates failures. Parallel drivers multiply throughput on a big GPU (JIT compilation is CPU-bound), but several surefire runs in one project directory race on `target/surefire/surefirebooter-<ms>.jar` ("Unable to access jarfile", 0 tests): give each driver its own tree or re-run the raced classes serially, and never count them as results.

### Class B on gfx942 at the handed-off head `5b83eb1a`

Run: every `*AccelTest` class (268) one Maven invocation each, 6 parallel drivers in a private copy of the tree, `-Dtornado.recover.bailout=False` and the rest of the profile's argLine, TornadoVM 8.2.0 `opencl,hip` SDK with HIP ranked first, `HIP_VISIBLE_DEVICES=0`, 2700 s per class. 7 classes that hit the surefire booter-jar race were re-run serially (all 7 then ran; recorded below as re-run).

**Totals: 268 classes: 186 pass, 46 fail, 35 all-skipped, 1 timeout. 852 tests: 28 failures, 58 errors, 158 skipped.** (First full pass at `8171305b`, before the later withholdings: 182 pass, 32 fail, 46 all-skipped, 1 no report, 7 not run.)

Every failing class, by cause:

1. **Intended refusals: the test forces a combination this port withholds on HIP** (the refusal names `--fp32-kv-cache` or says native libraries are not implemented; these tests would need a HIP skip or an FP32 variant, a reviewer call): Fp16KeyValueDefaultAccelTest, Gemma4Q8_0LongPrefixNllScreenAccelTest, Gemma4Q8_0NativePrefillParityAccelTest, Gemma4ToolCallingAccelTest (Q8_0 case), GpuFp16KvGemma4Q8AccelTest, GpuFp16KvLlamaQ4AccelTest, GpuFp16KvQwen35Q4AccelTest, GpuFp16KvQwen35Q8AccelTest, NarrowChunkGemma4Q8AccelTest, NarrowChunkLlamaQ4_0AccelTest, NarrowChunkQwen35Q4_0AccelTest, NarrowChunkQwen35Q8AccelTest, PipelineAdmissionAccelTest, PipelineNarrowPrefillAccelTest, PipelineSharedKvAccelTest, Qwen35BatchedFp16KvLifecycleAccelTest, Qwen35BatchedLifecycleAccelTest, Qwen35Fp16KvSequenceResetBatchedAccelTest, Qwen35Fp16KvSequenceResetPrefillDecodeAccelTest, Qwen35Fp16KvSequenceResetStandardAccelTest, Qwen35KvPairDispatchAccelTest, Qwen35LifecycleAccelTest, Qwen35MmaBatchedFp16KvLifecycleAccelTest, Qwen35MmaBatchedPrefillWidth256Fp16KvParityAccelTest (24). Note the UX: with FP16 the default, a withheld combination is refused, not silently run in FP32, exactly as every HIP run was before this port (upstream #284 documented `--fp32-kv-cache` for HIP).
2. **Pre-existing on unmodified upstream with HIP (no grants)**: CompiledProgramIdentityAccelTest (`graphIndex out of bounds: 4`, also on OpenCL), Qwen35Q5_KDequantGemmAccelTest (one-ulp halves), Qwen35LongPrefixNllAccelTest (also: upstream's README is 14,156 bytes, the test reads 16,000).
3. **FMA contraction (bit-exact comparisons)**: Qwen35MMAQ5_KPairedParityAccelTest (passes with `-ffp-contract=off`), Qwen35Q41Q5KTiledPairsDecoderAccelTest and Qwen35SwiGLUFP16AccelTest (same signature, not re-checked).
4. **Tests that assume a single-token default plan**; batched prefill is the default on every tensor-core device, CUDA included, and lowering has no batched implementation: DecodeAllocationAccelTest, LoweredLlamaFp16AccelTest, LoweredSharedWorkspaceAccelTest, LoweringCutoverAccelTest (all pass with `-Djitllm.withPrefillDecode=false`), FacadeParityAccelTest GPU case (passes with batched off, and with `-ffp-contract=off`).
5. **Stale test**: NativeLibrariesAccelTest `everyOtherConfigurationIsRefusedAtLoad`/`aSessionOverrideIsCheckedToo` expect Llama F16 native to be refused off Metal, but upstream's LlamaPlanProvider admits F16 on CUDA as well.
6. **Plan-topology expectations not met on HIP (not root-caused)**: Qwen35GraphTopologyAccelTest (3 cases, e.g. "this fixture must span more than one graph"), Qwen35Int8TopologyAccelTest (3 cases, `gemmInt8[Q4_0]` where `gemmInt8[BlockScaledResidual]` expected; not caused by the Q4_0 prepacking withholding, still fails with `-Djitllm.q4_0.prepack=true`), Qwen35MmaBatchedPrefillWidth128/256ParityAccelTest (numerics inside bounds, e.g. width 256 relL2 0.037 vs 0.12, min cosine 0.99945; fail on "layer 11 has no attn_output_proj_dequant task"), ResolvedPolicyReachesThePlanAccelTest ("without split-KV there is no combine task"), TaskGraphChainLlamaAccelTest (printed chain differs; fails with batched off too), Qwen35DequantGemmLifecycleAccelTest (child JVM capture failed).
7. **Open numerics (not withheld; need a decision or a fix)**: **Qwen35SyntheticBatchPrefillParityAccelTest: width 16 decode row 0 logit 0 is NaN** (a real defect on the Qwen3.5 batched path, FP32 cache); Gemma4Q8_0BatchedPrefillParityAccelTest (0.037% elementwise vs 0.01% budget); LoweredGoldenParityAccelTest q8_0 (one element 0.118 vs 0.083; the lowered Q8_0 path is opt-in; passes with packed activation off).
8. **Timeout**: NarrowChunkDevstralQ4_KAccelTest (Devstral-Small-2-24B, added fixture; its CPU reference exceeded 2700 s with the host at load ~680).

Skips (158 tests), all explained: Metal-only kernels/MLX/selection (47 + 15 + 14 + 7 + 4 + 4 + 3 + 2), kernel screens that opt in with `JITLLM_KERNEL_SCREEN=true` (23), unified-memory-only (11), `qwen35/Qwen3.5-0.8B-F16.gguf` not published (9), opt-in eval/held-out/cross-width runs needing their own properties (6), the 256-wide lane-cooperative kernels not admitted here (2), CUDA-only measured claims (Qwen3DecodeDispatch, the warp-scan grid, "not a CUDA device"; 3), native libraries not implemented for the combination (3), no Q4_K fixture / embedding model property (2), one Hamcrest assumption (1).

Extra fixtures fetched for this pass (not SHA-pinned upstream, named only in tests): DeepSeek-R1-Distill-Qwen-1.5B F16/Q8_0, Devstral-Small-2-24B-Instruct-2512 Q4_K_M/Q8_0, Qwen3-8B Q8_0, Qwen3.5-0.8B Q4_0/Q4_K_M/Q8_0 (also under `qwen35/`), granite-4.0-1b F16/Q8_0, Meta-Llama-3.1-8B-Instruct Q8_0, qwen2.5-1.5b-instruct fp16/q8_0.

### DeepSeek2 (ruling Q2) one-off check: done for token agreement

jitllm's `deepseek2` family is **GLM-4.7-Flash** (deepseek2 architecture, GLM-4 tokenizer); a DeepSeek-V2-Lite GGUF fails at tokenizer construction on the CPU too (`Qwen3Tokenizer.<init>` OptionalInt), so the ruling's "DeepSeek-V2-Lite" check is run on `unsloth/GLM-4.7-Flash-GGUF` `GLM-4.7-Flash-Q8_0.gguf` (31.8 GB). `./jitllm run [--gpu --hip] -m GLM-4.7-Flash-Q8_0.gguf --prompt "Explain why the sky is blue in three sentences." --temperature 0 --max-new-tokens 48 --stream false`: CPU (1.10 tok/s) and HIP (decode 45.3 tok/s; banner "int8 tensor-core GEMMs on Q8_0 weights; FP16 tensor-core latent attention (prefill)", FP16 KV) produce **byte-identical text** over the 48 generated tokens. Top-5 agreement is not measured: owed to the validator.

### State at hand-off

Fork `moat-port` = `5b83eb1aed0e731287b54516ecaca90901d23d5d`, pushed; `git status --porcelain` clean. Class B is not clean (above); the reviewer will judge whether categories 1, 4, 5 are test work in this port and whether categories 6-7 send it back. Questions for Jeff: (a) the FMA-contraction route (TornadoVM default vs a jitllm flag) before more per-family withholdings; (b) record the MIT -> Apache-2.0 relicence; (c) gpt-oss on HIP (same shape as Q2); (d) a TornadoVM deferral for the native-library 719 after 6-8 sessions.

## Jeff Daily's rulings of 2026-12-02 on porter round 1 (head 5b83eb1a)

1. **FMA contraction (Q1): (a) measure first.** One porter step before review: read what TornadoVM 8.2.0's CUDA (PTX) code generator emits for `a*b+c` (fused `fma.rn` or separate `mul`/`add`, and which flags or modifiers decide it), and rerun every affected test and every HIP withholding with `-Dtornado.hip.compiler.flags=-ffp-contract=off` to show which HIP special cases go away. Jeff then chooses where the flag lives (a TornadoVM default change, as a follow-up upstream PR, or a jitllm setting) with those numbers.
2. **Licence (Q2): (a) Apache-2.0.** Upstream relicensed in d1388209 ("Relicense under the Apache License 2.0"), with an MIT appendix for code taken from Llama3.java. The GitHub licence API reports Apache-2.0. Recorded with `set-license-spdx`.
3. **gpt-oss (Q3): (a) enable on HIP with a one-off check**, as ruled for DeepSeek2: fetch a gpt-oss GGUF and compare CPU and HIP output.
4. **Native-library hipMalloc 719 (Q4): (b) root-cause it now, before review.** The native libraries stay opt-in on HIP until the cause is known; whether a fix belongs in TornadoVM or jitllm is decided once it is.

Maintainer interest (https://github.com/AMD-Ecosystem/moat/issues/64#issuecomment-7350765803, 2026-12-02, mikepapadim): beehive-lab is particularly interested in jitllm on wave64 data-center cards (Instinct MI200/MI300, CDNA) to improve inference performance there. The port already targets gfx942 (porter platform) and gfx90a (validation and the MMA on/off benchmark), which matches the request.
