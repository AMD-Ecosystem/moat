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

## Lesson for cuda-to-rocm: hipRTC contracts by default, as NVRTC does

Corrected in place by the review of 2026-12-03 (the first version said hipRTC's default contraction is why a kernel fails on AMD and passes elsewhere; NVRTC also defaults to `--fmad=true`, and the jitllm failures came from contraction across the float-to-half conversion, the next lesson). Reference file: `faults-numerics.md`, append to the first entry of "Contraction and rounding" (which already says clang and nvcc/NVRTC both contract by default). Text to add: "hipRTC uses the same default as offline clang (contraction on, `#pragma clang fp contract` honored), so a JIT that passes no options contracts as NVRTC's `--fmad=true` does; pass `-ffp-contract=off` to hipRTC wherever the CUDA side passes `--fmad=false`." (jitllm on TornadoVM 8.2.0, ROCm 10.2, hipRTC driven directly with and without the option, gfx942 ISA compared, 2026-12.)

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

## Porter round 2 (2026-12-02, linux-gfx942, MI300X): Jeff Daily's rulings of 2026-12-02

Requested by Jeff Daily: one bounded porter pass carrying out rulings 1 (FMA: measure only), 3 (gpt-oss on HIP) and 4 (root-cause the native-library hipMalloc 719). Stage moved back with moatlib through the only legal route (`ported -> reviewing -> changes-requested -> porting`, all by this porter, no review verdict implied), and left at `ported` for review. Fork `moat-port` 5b83eb1a -> **88b4c09a** (one commit, gpt-oss). Nothing about where the FMA flag lives was changed.

### Toolchain (reused from the 2026-11-30 job, re-verified)

- Copied (not moved) from the earlier job directory: JDK Temurin 21.0.13.1+2, Maven repository, TornadoVM 8.2.0 source + `opencl,hip` SDK (`da4cd10a`), the 42 fixtures plus extras, GLM-4.7-Flash. The SDK had three references to the old directory: `tornado-argfile`, `setvars.sh` (rewritten) and the RUNPATH of `lib/libtornado-ck.so` (reset with patchelf to this job's `_rocm_sdk_devel/lib*`); grep of the SDK for the old path is now empty. Its on-disk HIP code cache (`var/hip-codecache`, 51 MB) was emptied before any run; the cache key includes the hipRTC options (`HIPCodeCache.installSource` -> `moduleCacheKey(source, compilerFlags)`, in-memory `HIPCompiler.java:79`), so runs with and without the flag never share a binary.
- ROCm: TheRock 10.2.0 into `$FLEET_VENV` from `https://stable.repo.amd.com/rocm/whl-next/` (`rocm[libraries,devel]==10.2.0`, `rocm-sdk-device-gfx942==10.2.0`); `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`. Compiler actually invoked: hipRTC from that root (AMD clang 24.0.0git, ROCm/llvm-project bdc35841c97f; `hipconfig --version` 7.17.26434); jitllm compiles no native code, nothing in TornadoVM was rebuilt.
- `tornado --devices`: 0:0 OpenCL gfx942:sramecc+:xnack-, 1:0 HIP AMD Instinct MI300X (192 GB). `HIP_VISIBLE_DEVICES=0` (dispatcher pin), `ulimit -c 0`, `timeout` on every GPU run. Host load average 480-560 from other jobs throughout, so CPU references were slow.
- Harness: the per-class one (one Maven invocation per class, SDK jars on `maven.test.additionalClasspath`), one tree per concurrent driver. Extra JVM properties reach the surefire fork through `JDK_JAVA_OPTIONS` (the fork prints `NOTE: Picked up JDK_JAVA_OPTIONS`), because the profile's `argLine` is fixed. Killing a driver's process group left its surefire fork JVM running (orphan, reparented); kill those by pid.

### 1a. What TornadoVM 8.2.0 emits for `a*b+c` on CUDA and on HIP (code reading plus emitted code; no NVIDIA GPU)

- There is no PTX code generator in 8.2.0. `tornado-drivers/ptx` holds a single empty file and no pom; `tornado-drivers/pom.xml:20-64` builds only common, metal, opencl, cuda, hip; `TornadoVMBackendType` has no PTX. jitllm's CUDA backend is the `tc` compiler (`tornado-compiler/tc-codegen`, `CudaDialect`) emitting CUDA C that NVRTC compiles; HIP is the same compiler emitting HIP C for hipRTC.
- Flags: `TornadoOptions.java:51` `tornado.enable.fma` default true. CUDA adds `--fmad=false` (`:75`) and HIP `-ffp-contract=off` (`:105`) only when it is false. Default profiles add nothing (`CudaCompileProfile.java:39`, `HipCompileProfile.java:32`); `repro` = `--fmad=false` / `-ffp-contract=off`. NVRTC default is `--fmad=true`; hipRTC default is clang's fast-honor-pragmas. `tornado.hip.compiler.flags` merges with the profile (an option of the same name replaces), it does not replace the whole set (`TornadoOptions.java:99-106`, `CompilerFlags`).
- Float, normal plan, identical on both dialects: `fma-remat` (`TcCompiler.java:536-545`, `cudaLike` = CUDA or HIP at `:558-560`) turns an FADD of a single-use F32/F64 FMUL into an explicit `fmaf(a,b,c)` (`FmaRematerialization.java:80-93`, printed by `Intrinsics.java:154`, HIP falls back to the CUDA spelling `:174-175`). Everything else (`a*b-c`, `c-a*b`, shared products) is printed as plain operators and left to the device compiler (class doc `FmaRematerialization.java:35-36`).
- Strict plan (`withStrictFloatingPoint`): `CEmitter.java:303-304,1216-1221`; CUDA prints `__fmul_rn`/`__dmul_rn` (`CudaDialect.java:250-251`, never contracted); HIP prints the operators under `#pragma clang fp contract(off)` (`HipDialect.java:170-172`).
- Half: `+ - *` print as `__hadd_rn/__hsub_rn/__hmul_rn` on both (`CEmitter.java:1207-1213`, `CudaDialect.java:255-261`, `HipDialect.java:226-227` delegates); ROCm's `amd_hip_fp16.h` implements the `_rn` forms under `fp contract(off)`. Half arithmetic is never fused on either.
- Emitted code for the kernel behind `Qwen35Q5_KDequantGemmAccelTest` (`tc emit --target cuda|hip --cc 90 --cp target/test-classes:target/classes org.beehive.jitllm.backend.tornado.kernels.Qwen35ReferenceKernels dequantizeQ5_KToFP16`; the SDK's `bin/tc` emits without a GPU): both dialects print `out[lane] = __float2half_rn(scale * q - minimum)`, no `fmaf`. CUDA (NVRTC 12.9 from pip, on the CPU, `compute_90`): default PTX is plain `mul.f32`, `sub.f32`, `cvt.rn.f16.f32`; ptxas sm_90 SASS is `FMUL; FMUL; FFMA R4,R4,R9,-R5; F2FP.F16.F32` (an f32 FFMA, rounded to f32, then a separate f16 conversion); `--fmad=false` gives `mul.rn.f32`/`sub.rn.f32`, SASS `FMUL; FADD; F2FP`. HIP gfx942 (hipRTC on the CPU, llvm-objdump): default ISA ends in `v_fma_mixlo_f16 v2, v5, v2, -v3`, which rounds the exact `scale*q - minimum` once, straight to f16; `-ffp-contract=off` gives `v_mul_f32`, `v_sub_f32`, `v_cvt_f16_f32` (two roundings, Java's). A CPU simulation of the test's own data (its `weights()`/`expectedHalf()` by reflection) finds 5 elements where a single rounding to f16 differs from Java's two; the first is row 168 element 352, exact value -68.593746185302734375, f32 -68.59375 sits exactly between two halves, so Java gives 0xd44a and one rounding gives 0xd449: exactly the reported failure. `scale`, `minimum` and `scale*q` are exact in f32 here, so CUDA's FFMA form equals Java's and CUDA passes this test by construction.
- **What `-ffp-contract=off` does not stop**: on gfx942 LLVM folds an f32 multiply followed by a conversion to half into `v_fma_mixlo_f16 a, b, -0` (single rounding) even with `-ffp-contract=off`. The fused SwiGLU kernel (`Qwen35MMAKernels.swiGLUBatchFP16`, emitted `__float2half_rn(g / (1.0f + expf(-g)) * up)`) compiles to exactly that with and without the flag, which is why `Qwen35SwiGLUFP16AccelTest` still fails (below). The same holds for any emitted `__float2half_rn(fmaf(...))`. CUDA rounds those twice. Files: the job's `agent_space/fma/` (sources, PTX, SASS, gfx942 ISA, `tools/rtc.py`, `tools/Sim.java`); not records.
- Conclusion: CUDA and HIP receive the same source; the difference is the device compiler. NVRTC/ptxas contracts in f32 and converts separately; clang on gfx942 contracts across the f32->f16 conversion into the mixed-precision FMA, a rounding Java never performs. The flag removes the contraction cases, not the multiply-then-convert fold.

### 1b. Rerun with `-Dtornado.hip.compiler.flags=-ffp-contract=off` (A = without, B = with; head 5b83eb1a unless marked)

Withholdings that have no switch were disabled in a scratch tree (`git show a5be95ed 5b83eb1a -- src/main | git apply -R`, not committed); the Q4_0 prepacking one through `-Djitllm.q4_0.prepack=true`, Granite native through `-Djitllm.nativeLibraries=true`.

| case | metric (bound) | A | B | verdict |
|---|---|---|---|---|
| Qwen35Q5_KDequantGemmAccelTest | halves / outputs bit-equal | 2 fail: 5 halves (0xd449 vs 0xd44a), ssm_out 5998 outputs | 3 run, 0 fail, 1 skip | flag fixes |
| Qwen35MMAQ5_KPairedParityAccelTest | bit-equal | 2 fail: 16 and 3582 outputs | 0 fail | flag fixes |
| Qwen35Q41Q5KTiledPairsDecoderAccelTest | bit-equal | 3 fail: 15587 outputs, 158 and 14 halves | 0 fail | flag fixes |
| Qwen35SwiGLUFP16AccelTest | bit-equal | 1765 halves (0x368c vs 0x368b) | 1765 halves, same | not fixed (mixlo fold, 1a) |
| FacadeParityAccelTest (GPU) | facade text = legacy text | fail | 4/4 | flag fixes |
| W2 Q4_0 prepacking (8171305b), LlamaBatchedPrefill Q4_0 case | relL2 (0.055) / min cos (0.9991) | 0.0478 / 0.99886 fail | 0.0327 / 0.99950 pass (two runs) | flag fixes |
| W3 Gemma 4 packed Q4_0 (a5be95ed), Gemma4Q4_0ParityAccelTest | elementwise (5%) / relL2 (0.015) | 7.06% / 0.0132 | 8.75% / 0.0159 | not fixed |
| W4 Llama Q4_0 FP16 KV, GpuFp16KvLlamaQ4 single token | relL2 (0.01) / cos (0.9999) | 0.0688 / 0.99779 | 0.0516 / 0.99873 | not fixed |
| W5 Gemma 4 Q8_0 FP16 KV, GpuFp16KvGemma4Q8 | relL2 (0.01) single / batched | 0.0116 / 0.0156 | 0.0145 / 0.0151 | not fixed |
| W6 Gemma 4 Q8_0 native, Gemma4Q8_0NativePrefillParity | elementwise (0.01%) / relL2 (0.00025) | 4.22% / 0.0110 | 5.56% / 0.0163 | not fixed |
| W7 Granite F16 native, NarrowChunkGraniteF16 with native | FP16-vs-FP32 relL2 (0.01) | fail: narrow 560 0.0125 | pass by the test's rule (full width 640 0.0173, narrow within) | borderline both ways; not a fix |
| W8 Qwen3.5 FP16 KV (5b83eb1a), Qwen35BatchedLifecycle | answer mentions the prompt | '!!!!...' | pass | see next rows |
| W8, Qwen35BatchedFp16KvLifecycle | prompt reaches decode, then reset | '!!!!...' | coherent answer, then fails "a second identical request answers the same way" (line 122) | not fixed |
| W8, Qwen35MmaBatchedFp16KvLifecycle | answer | '!!!!...' | '!!!!...' | not fixed |
| W8, GpuFp16KvQwen35Q8 batched / Q4 batched | cos (0.9999) | NaN / 0.99805 | NaN / NaN | not fixed: NaN in both |
| W8, NarrowChunkQwen35Q8 native, PipelineNarrowPrefill Q8_0, MmaBatchedPrefillWidth256Fp16Kv | logits | pass, NaN row 0, 0.0313/0.99951 | NaN row 0, pass, NaN row 0 | NaN appears intermittently in both modes |
| W1 native default (8171305b) | see 3. below | - | - | not numerics |
| Plan-shape (7 classes): Qwen35GraphTopology, Qwen35Int8Topology, Qwen35MmaBatchedPrefillWidth128/256, ResolvedPolicyReachesThePlan, TaskGraphChainLlama, Qwen35DequantGemmLifecycle | topology assertions | same 3,3,1,1,1,2,1 failures | identical messages | unchanged (structural); Width256 parity 0.0370/0.99945 vs 0.0510/0.99904, inside 0.12/0.9955 |
| CompiledProgramIdentityAccelTest | - | graphIndex out of bounds: 4 | same | unchanged |
| Qwen35SyntheticBatchPrefillParity (open numerics) | NaN | width 16 decode row 0 logit 0 NaN | same | unchanged by the flag |
| Gemma4Q8_0BatchedPrefillParity (open numerics) | elementwise (0.01%) | 0.0369% (relL2 0.0033) | 0.0464% (0.0039) | not fixed |
| LoweredGoldenParity q8_0 (open numerics) | max abs | 0.118 > 0.083 | 0.128 > 0.041 | not fixed |

The plan-shape list in the earlier notes has seven classes, not eight; CompiledProgramIdentityAccelTest is listed as the eighth row here.

The 19 "intended refusal" classes, run with every withholding disabled (A / B): pass both: Gemma4Q8_0LongPrefixNllScreen, NarrowChunkQwen35Q4_0, Gemma4ToolCalling, NarrowChunkGemma4Q8, NarrowChunkLlamaQ4_0, PipelineAdmission, Fp16KeyValueDefault. Flip between modes (each a Qwen3.5 FP16-cache NaN, see W8 rows): PipelineNarrowPrefill (A fail, B pass), NarrowChunkQwen35Q8 (A pass, B fail). Pass both counts 8 with PipelineSharedKv. Fail both, Qwen3.5 FP16 cache: GpuFp16KvQwen35Q8, GpuFp16KvQwen35Q4, Qwen35MmaBatchedFp16KvLifecycle, Qwen35MmaBatchedPrefillWidth256Fp16KvParity (A topology, B NaN). Fail both, plan topology or test assumption, not numerics: Qwen35Fp16KvSequenceResetPrefillDecode/Standard/Batched ("this plan has no attention ..." in `verifyAttentionDispatch`), Qwen35KvPairDispatch ("batchLayer_11.attn_k_proj has no decoder task"), Qwen35Lifecycle (expects STANDARD, the plan is BATCH_PREFILL_DECODE). PipelineSharedKv: B 3/3; A's fork JVM died before any test ("forked VM terminated without properly saying goodbye") and its rerun alone was 3/3, so pass both. Qwen35LongPrefixNllAccelTest without the W8 refusal: "README.md is shorter than the recorded range" in both (upstream fixture issue, as before).

One W2 run under B errored on its F16 case with `hipEventSynchronize failed: hipErrorUnknown (999)` while six other GPU processes ran; no other process logged an error, and the rerun was 9/9 (F16 relL2 0.000735). Recorded as a transient device error, like the 719 below.

Cost of the flag (`./jitllm run --gpu --hip -v --temperature 0`, 3 alternating runs each, GPU otherwise idle of this job's work, default HIP plan: batched MMA prefill, no native, no graphs):

| model | prefill tok/s, 415-token prompt, A | B | decode tok/s, 256 tokens, A | B |
|---|---|---|---|---|
| Llama-3.2-1B F16 | 2106 / 2094 / 2099 | 2104 / 2103 / 2101 | 195.1 / 192.5 / 193.1 | 193.2 / 187.9 / 192.1 |
| Llama-3.2-1B Q8_0 | 667 / 588 / 690 | 600 / 688 / 682 | 237.4 / 243.7 / 250.8 | 257.8 / 234.8 / 252.9 |

No measurable cost: F16 prefill +0.1%, decode -1.3% (inside the run-to-run spread); Q8_0 within its own noise.

Qwen3.5 NaN (not touched): the flag does not change it. The same NaN / one-token answer also appears on the FP16 cache, intermittently, in both modes, so the W8 FP16-cache withholding is not a contraction problem.

### 1c. HIP special cases the flag would make unnecessary, and those it would not

- Made unnecessary (each passes under the flag): W2 Q4_0 prepacking on HIP (8171305b), and the test-side failures of Qwen35Q5_KDequantGemm, Qwen35MMAQ5_KPairedParity, Qwen35Q41Q5KTiledPairsDecoder and FacadeParity (GPU), none of which the port special-cases in code.
- Not made unnecessary: W3 Gemma 4 packed Q4_0, W4 Llama Q4_0 FP16 KV, W5 Gemma 4 Q8_0 FP16 KV, W6 Gemma 4 Q8_0 native, W8 Qwen3.5 FP16 KV (intermittent NaN, both modes). W7 Granite F16 native is within noise of its bound either way (its JIT FP16 cache also reads 0.016 at 640 tokens in A); not decided by the flag. W1 native default is not numerics. Still failing under the flag and not special-cased: Qwen35SwiGLUFP16 (multiply-then-convert fold), Gemma4Q8_0BatchedPrefill, LoweredGolden q8_0, the Qwen3.5 synthetic NaN, the plan-shape classes.
- Code left as it was: no withholding removed, no flag set anywhere.

### 2. gpt-oss on HIP (ruling 3): enabled, commit 88b4c09a

- `GptOssPlanProvider.batchPrefillUnsupported` and `deviceUnsupported` use `TornadoDevices.warpShuffleBackend` (CUDA or HIP), the gate DeepSeek2 got in 1bb3e75a; CUDA selection unchanged. Two unit tests in `PlanSupportTest` (`gptOssRunsOnCudaAndHipInEveryMode`, `gptOssIsRefusedOffCudaAndHipInEveryMode`). Docs needed no change (no backend list names gpt-oss as CUDA-only).
- Fixture: `ggml-org/gpt-oss-20b-GGUF` at revision `41e8a94d15d62070b36cf4553a0250717ecf46b8`, `gpt-oss-20b-MXFP4.gguf`, 12,109,566,624 bytes, SHA-256 `27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901` (matches the LFS oid).
- Check: a scratch Class B class (not committed) using `GoldenCapture` (the parity prompt, 63 greedy steps, context 512): CPU capture; HIP free-running; HIP teacher-forced on the CPU tokens, single-token and batched (width 128). Default HIP plan: int8 tensor-core GEMMs on Q8_0 attention and MXFP4 experts, FP16 KV.
  - Teacher-forced top-1: 62/63 single-token, 62/63 batched; the one miss is step 13, a near tie on the CPU (token 623 at 16.9584 vs 18057 at 16.9408, gap 0.018; HIP prefers 18057 by 0.059 single-token, 0.010 batched). Top-5 set agreement 56/63 and 58/63, top-5 order 47/63 and 48/63. Worst relative L2 per row 0.110 / 0.113, min cosine 0.99398 / 0.99367, worst |dlogit| on the CPU's top 5 1.95 / 1.73. Step 0 top 5 identical in order (200005 40.44/40.33, 200008, 316, 220, 200003). The spread is the device path quantizing activations to int8 (by design; the CPU path does not), same order as jitllm's own packed Q8_0 decode bounds (relL2 0.12, cos 0.9955).
  - Free-running greedy: **13 of 63 tokens agree**, diverging at that near tie (single-token and batched alike). This is below the 48 tokens the DeepSeek2 check reached; the divergence is a 0.018-logit tie, not a defect, but Jeff asked for at least 48, so it is reported, not hidden.
  - With `-ffp-contract=off`: 63/63 free-running, single-token and batched (top-1 63/63 forced; relL2 and cosine unchanged, 0.112 / 0.9939). With `-Djitllm.kvcache.fp32=true`: 13/63 again (same tie), batched relL2 0.086, cos 0.9964. So the tie flips with the contraction setting, the magnitude does not.
  - CLI: HIP decode 71.2 tok/s, prefill 284 tok/s (77 tokens), JIT precompilation 31.5 s; CPU 0.53 tok/s. With `--max-new-tokens 64` both CPU and HIP print no text: gpt-oss spends those tokens in its Harmony `analysis` channel, which the CLI does not show (there is no option to show it), so text comparison is not possible at that length; the token comparison above is the evidence.
- Upstream harness limit found on the way: `GGUF.readKeyValuePair` asserts metadata keys are `[a-z0-9_.]`, and llama.cpp's gpt-oss files use the `gpt-oss.` prefix, so under surefire's `-ea` the loader throws `AssertionError` (`GGUF.java:364`) for gpt-oss on any backend, CPU included. The scratch check ran with `-da:org.beehive.jitllm.format.GGUF`. Not changed (upstream test infrastructure; it is why upstream has no gpt-oss Class B test). A reviewer may judge whether to mention it to the maintainers.
- No gpt-oss path failed on HIP; nothing withheld.

### 3. Native-library hipMalloc 719 (ruling 4): root cause

**The 719 was not caused by the native libraries, and does not reproduce.**

- jitllm's test harness never applies the native-library default: `NativeLibrarySupport.defaultFor` is reached only through `DeviceDefaultPolicy.resolve`, whose callers are `LocalModels` (API/CLI), `JitllmBench` and `DeviceDefaultPolicyFitAccelTest`. `GoldenCapture` builds the policy from system properties. So in `LlamaBatchedPrefillParityAccelTest`, native libraries run only with `-Djitllm.nativeLibraries=true`, before and after 8171305b alike.
- The three failing runs of 2026-11-30 (`llama-rep1..3`, 23:04-23:11, 719 on case 8 or 9) and the native-off run that passed (`llama-nonative`, 23:20) report **identical per-case metrics to nine digits** (e.g. 0.000630845 / 0.000756115 / 0.0333519 ...): the same kernels ran, without native libraries. Runs with native libraries engaged give different values (0.000463621 / 0.000783209 / 0.0386483 ...).
- Confirmed directly: with the property, the test JVM maps `libhipblas.so.3`, `librocblas.so.5`, `libhipblaslt.so.1` and hipBLASLt Tensile code objects (`/proc/<pid>/maps`, 24 entries); in a scratch build of the head with the HIP opt-in removed (native default on, the 8171305b state reversed), and in a tree at ac8de299 (the commit the failing runs used) with the exact old command, it maps none.
- Reproduction attempts at this job, all `LlamaBatchedPrefillParityAccelTest` 9 cases in one JVM: native engaged 4 runs (property; property again; under rocprofv3; with a hipMemGetInfo probe): 36 native sessions, **9/9 each, no 719**, every case inside its bound (e.g. F16 0.000464, Q4_0 unpacked 0.0386 / 0.99927). Native not engaged: default-on scratch build 9/9, ac8de299 tree 9/9.
- Per-session resources with native engaged (sampler every 2 s on the fork JVM, plus a scratch FFM probe calling `hipMemGetInfo` and `hipPeekAtLastError` before each load and after each plan free): open fds 72-80 (flat; the probe's own fd growth was an unclosed `Files.list` stream in the probe, not the process), `/proc/<pid>/maps` 2,600-4,100 oscillating with no trend, threads 515-558 flat, `/dev/kfd` 1 and `/dev/dri` 11 fds throughout, `hipPeekAtLastError` 0 after every session, device memory in use (device-wide, the GPU was shared with this job's other runs) between 24 and 37 GiB with no trend. `amd-smi process` cannot resolve container pids, so per-process VRAM was not available.
- HIP API balance over the whole 9-session native run (`rocprofv3 --hip-runtime-trace --memory-allocation-trace --stats`): `hipStreamCreateWithFlags` 10 / `hipStreamDestroy` 10; `hipMalloc` 2488 / `hipFree` 2486; `hipEventCreateWithFlags` 244,913 / `hipEventDestroy` 244,909; `hipModuleLoadDataEx` 4403 + `hipModuleLoad` 2 / `hipModuleUnload` 4405; no graph calls (graph capture is off by default on HIP).
- TornadoVM 8.2.0 provider reading (`tornado-native-libs`, `tornado-drivers/hip`): `LibraryRegistry` keys contexts by (library, device, plan) and `destroyContexts(planId)` runs in `TornadoTaskGraph.freeResources()` before the buffers are freed and `HIPDeviceContext.reset`. `HipBlasLibraryProvider` creates one hipBLAS handle per (device, plan) on the plan's stream and destroys it with its workspace (`:118-127`, `:221-228`); hipBLASLt and MIOpen likewise (`HipBlasLtLibraryProvider.java:101-114,192-201`, `MIOpenLibraryProvider.java:102-111,264-280`); CK attention keeps no state. Each mirrors its CUDA sibling one for one. jitllm closes every plan (`GoldenCapture` finally -> `freeTornadoExecutionPlan` -> `TornadoExecutionPlan.close` -> `freeDeviceMemory` -> `destroyContexts`). This test uses only hipBLAS gemmEx (its FP32-cache class rule keeps attention on the JIT kernels). Two TornadoVM defects seen in reading, neither the cause here: `HIPCommandQueueTable.cleanup` frees only the calling thread's stream for a plan (a plan used from several threads leaks streams; single-threaded here, streams balance); `HIPContext.createBuffer` (`HIPContext.java:590-597`) reports every nonzero `hipMalloc` status as "exceeds available device memory", so a sticky 719 (`hipErrorLaunchFailure`, an earlier asynchronous device fault surfacing at the next call) reads as an out-of-memory error and jitllm wraps it as `GPUL-MEM-001`.
- Where it came from: the failing runs fell in a 20-minute window (22:52 negctl-pos at case 3, 23:04-23:11 rep1-3 at cases 8-9) that began 14 minutes after a `HW Exception by GPU node-6 ... GPU Hang` on the same GPU (22:38, recorded under "GPU hang seen once"); the 3,750 entries of that job's HIP code cache hold no truncated object and served about 3,500 later compiles without a 719. A second transient device error (`hipErrorUnknown (999)` in `hipEventSynchronize`) hit one run here under six concurrent GPU processes and did not recur. The evidence places the 719 in the device/runtime state of that window (HIP runtime or driver after the hang), not in TornadoVM's providers, not in jitllm's session handling, not in hipBLAS/MIOpen; the run that hit it did not use those libraries at all.
- No fix is needed in jitllm or TornadoVM for this; nothing was patched. The 8171305b withholding (native libraries opt-in on HIP) rests on a misattribution. It is left in place: dropping it is Jeff's decision (question 2 below). The TornadoVM error-message mislabel is a small, separate upstream candidate.

### Checks against earlier claims in these notes

- "Withheld on evidence 1" (719 after six to eight native-library sessions; probable TornadoVM cause; 9/9 with native off): the 719 is real but native libraries were not running in those runs; the 9/9 with native off was the same configuration passing outside the window. Superseded by section 3.
- "FMA contraction on hipRTC": confirmed for Q5_K dequant, MMA Q5_K paired, FacadeParity and prepacked Q4_0 (0.99950 again); "does not fix Gemma 4 packed Q4_0 (8.7%)" confirmed (8.75%). Correction: Qwen35Q41Q5KTiledPairsDecoder passes under the flag, but **Qwen35SwiGLUFP16 does not** (same 1765 halves; the multiply-then-convert fold of 1a). The earlier "same signature, not re-checked" grouped them wrongly.
- 5b83eb1a "over the FP32 cache it is right": the FP16-cache NaN / one-token answer is intermittent and also seen with the flag; the withholding stands, but its commit body describes one symptom of a non-deterministic defect (and the FP32-cache synthetic NaN at width 16 remains).
- Category 2 (CompiledProgramIdentity, `graphIndex out of bounds: 4`), category 6 (plan shapes) and the open numerics reproduce unchanged. Qwen35LongPrefixNll at head is now refused by the 5b83eb1a FP16-cache withholding before it reaches the README-length failure, which it still hits with the withholding off.
- Class A at 88b4c09a: `./mvnw -Pjdk21 clean install` 990 run / 0 fail / 1 skipped (ModelLoaderProviderBackendTest; 988 + the two new tests); `python3 -m unittest discover -s scripts/tests` 103 OK. `utils/jargon.py --port jitllm` clean; `moatlib.py audit-commits jitllm` OK. `git status --porcelain` clean.

### Questions for Jeff (with the numbers above)

1. Where the FMA flag lives. `-ffp-contract=off` removes the Q4_0-prepacking withholding and four bit-exact test failures at no measurable speed cost (F16 prefill 2100 vs 2102 tok/s, decode 193.6 vs 191.1), but it does not remove the other five withholdings, and it does not cover the multiply-then-convert fold (`v_fma_mixlo_f16` with `-0`), which needs a different remedy (TornadoVM emitting the f16 conversion so it is not folded, or an LLVM AMDGPU change: folding `fptrunc(fmul)` into a single-rounding mix instruction under `-ffp-contract=off` looks like a backend bug worth a reduced reproducer). Options: TornadoVM default (follow-up upstream PR) for HIP to match CUDA's effective rounding; a jitllm setting (launcher plus `accel-tests` argLine); or neither.
2. The 719's delivery: no fix is needed anywhere; the cause was a device state after a GPU hang, and native libraries were never running when it struck. Drop the 8171305b HIP opt-in (native libraries on by default on HIP as on CUDA, prefill 3767 vs about 690 tok/s on the CLI for Llama F16), or keep it opt-in? Separately, file the `HIPContext.createBuffer` "exceeds available device memory" mislabel for 719 upstream with TornadoVM?
3. gpt-oss: enabled (88b4c09a). Free-running agreement is 13 of 63 tokens at a 0.018-logit tie (63/63 under the flag); accept as the one-off check, or ask for another prompt?

## Lesson for cuda-to-rocm: the half-conversion fold also fires on a plain product, under -ffp-contract=off

Corrected in place by the review of 2026-12-03 (the first version said "gfx9", attributed the "5 of 393,216" figure, which belongs to the contracted `a*b - c` Q5_K case that `-ffp-contract=off` fixes, to the plain-multiply case, and wrote "one half ulp" for one f16 ulp). Reference file: `faults-numerics.md`, merge into the existing entry "AMDGPU can fold a float-to-half conversion into the preceding fma" (CV-CUDA), which already has the asm workaround. Text to add: "The fold also fires on a plain product: `__float2half_rn(a * b)` becomes `v_fma_mixlo_f16 a, b, neg(0)` on every target with FMA_MIX (gfx906 through gfx950, gfx10.3, gfx11, gfx12; not gfx900, which has only mad_mix), under `-ffp-contract=off`, `#pragma clang fp contract(off)` and `__fmul_rn` alike, through hipcc and hipRTC; the LLVM IR carries no `contract` flag, so it is the backend. About 5e-5 of random products round differently (1765 of 35,651,584 halves in jitllm's SwiGLU FP16 test). `-ffp-contract=off` removes only the contracted `a * b - c` form; the empty asm above keeps both roundings for both." Evidence: review fact-check of 2026-12-03, AMD clang 24.0.0git (ROCm/llvm-project bdc35841c97f, ROCm 10.2.0 TheRock wheels), `hipcc --offload-arch=<gfx> --cuda-device-only -O3 -S` and hipRTC via `libhiprtc.so.7`, IR from `-emit-llvm`; CPU-only compiles, no GPU. A reduced LLVM AMDGPU issue (fptrunc(fmul) selected into a single-rounding mix instruction with no fast-math flags) is a candidate for Jeff.

## Review 2026-12-03 (linux-gfx942, reviewer; fork `moat-port` 88b4c09a vs `main` a7bccaf4)

Requested by Jeff Daily. `pr-review` in local-branch mode over the whole delta (10 commits, 41 files, +579/-108). The same host ran both porter rounds, so every finding below was checked by one of four independent child agents (CUDA/CPU selection; withholdings against the recorded evidence; FMA citations, compiles and lessons; MMA grant, reflection and upstream drift), and I spot-checked their key claims myself. TornadoVM read at v8.2.0 `da4cd10a` (fresh clone, `agent_space/tvm-8.2.0`). No GPU was used and nothing was validated; nothing was pushed to the fork. Gates: `utils/jargon.py --port jitllm` clean, `moatlib.py audit-commits jitllm` OK, `git status --porcelain` clean, no trailer, `moat-port..origin/main` = 0.

### Summary

The port gives a TornadoVM HIP device a `BackendId.HIP`, architecture-exact matrix-core grants and the warp-shuffle, packed-int8 and vendor-library paths, with eight HIP-only withholdings. **Verdict: Request Changes.** The CUDA/CPU selection is unchanged and the grant rule is exact, but three withholding comments state reasons the recorded evidence contradicts, recorded open numerics sit on paths the port turns on by default, and the commit Test Plans and docs claim more than was measured.

### Port correctness

1. **`NativeLibrarySupport.java:76-81`: the comment gives a cause that round 2 disproved.** It says six to eight native-library sessions make the next `hipMalloc` fail with 719. Round 2 section 3 showed that native libraries were not running in those runs. The child agent confirmed this in code: `NativeLibrarySupport.defaultFor` is reached only through `DeviceDefaultPolicy.resolve`, which is called from `LocalModels.java:128`, `JitllmBench.java:298` and `DeviceDefaultPolicyFitAccelTest`, never from `GoldenCapture`. Whatever Jeff rules (question 2 below), this comment has to go. If the opt-in stays, it needs a reason that is actually recorded, and none is.
2. **`Qwen35PlanProvider.java:123-127`: "over the FP32 cache it is right" is not backed by the records.** The FP16-cache failure is intermittent and shows up in both FMA modes (round 2 W8 rows). No FP32-cache run of `Qwen35BatchedLifecycleAccelTest` is recorded. The FP32 cache has its own NaN (finding 4). Reword the comment to describe the intermittent NaN or single-token answer that was observed. As a consequence, the HIP branch added at `Qwen35FFNLayers.java:1089` (split-KV, which needs `fp16Kv()`) is unreachable through normal admission. Its javadoc ("Restricted to CUDA and HIP ... where this was measured") and the launcher's `--split-kv-attention` help text ("CUDA or HIP with an FP16 KV cache", `jitllm:801`) overstate what it does for qwen35.
3. **`GranitePlanProvider.java:110-116`: the evidence does not single out the native path.** The 0.0125 is one narrow cell (560 tokens) measured without the flag. Round 2 1c records that the JIT FP16 cache reads 0.016 at 640 tokens, which is worse than the native path being withheld. The JIT path "passes" only because `NarrowChunkPrefillParity.java:376-397` enforces the narrow-cell bound only when the full width passes. Upstream already accepts 0.0108 for this cell on MLX (`NarrowChunkPrefillParity.java:111-120`). The comment also says "with an FP16 cache", but the code removes F16 native under every cache. Either measure native and JIT on the same cells and withhold only the path that actually misses, or drop this withholding. The matching a5be95ed sentence ("its FP16 cache on the JIT kernels passes") is true only by that rule.
4. **Open numerics on paths that are on by default on HIP, with no root cause and no withholding.** The port's own rule (plan item 2, risk R7) is to withhold a failing path rather than ship it. Upstream gave HIP no tensor-core or shuffle grants, so each of these paths is new on HIP:
   - `Qwen35SyntheticBatchPrefillParityAccelTest`: NaN at width 16, decode row 0, logit 0, in both FMA modes. The test forces `jitllm.qwen35.tensorCores=false` (`:66`), so this is the scalar batched path. The decode after it probably runs the warp kernels 1bb3e75a opened (not traced). A NaN is a defect. Root-cause it, or withhold the path that produces it.
   - `Gemma4Q8_0BatchedPrefillParityAccelTest`: 0.037% of elements out of tolerance against a 0.01% budget (0.046% with the flag), on the batched MMA prefill.
   - `LoweredGoldenParityAccelTest` q8_0: max abs error 0.118 against 0.083. The lowered path is opt-in, but it passes with packed activations off, and those depend on the newly granted `PACKED_INTEGER_DOT`.
   - The seven plan-topology classes (`Qwen35GraphTopology`, `Qwen35Int8Topology` with `gemmInt8[Q4_0]` where `BlockScaledResidual` is expected, `Qwen35MmaBatchedPrefillWidth128/256`, `ResolvedPolicyReachesThePlan`, `TaskGraphChainLlama`, `Qwen35DequantGemmLifecycle`). The notes say "not root-caused". The porter has to establish whether HIP selects a different plan from what CUDA selects on the same model (a port defect) or whether these tests make a CUDA-only assumption (test debt), and record which. That distinction is exactly what the review cannot see without the analysis.
5. **Llama Q4_0 FP16 KV (`LlamaPlanProvider.java:220-223`) is 70x worse than CUDA, and nothing records why.** HIP measures relL2 0.069. `docs/architecture/kv-cache-support.md` records 9.4e-4 for CUDA on the same `GpuFp16KvLlamaQ4AccelTest`. a5be95ed calls the four withheld paths "accumulated differences at model level, not a wrong kernel". Nothing recorded backs that, and a 70x gap on a cache precision comparison points to a wrong path rather than to accumulation. Root-cause it, or stop calling it accumulation (commit bodies stay as they are; see Commit hygiene).

### Fault classes

6. **`TornadoDevices.java:216-218`: the doc comment describes the dp4a mechanism wrongly.** It says TornadoVM lowers "dp4a to the packed dot-product instruction". TornadoVM 8.2.0 actually emits a plain-C helper, `tc_dp4a` (`Helpers.java:593-598`, `Intrinsics.java:187-189`). LLVM at -O3 pattern-matches that helper into `v_dot4c_i32_i8` (gfx908/90a/942/950) or `v_dot4_i32_iu8` (gfx11, gfx12), and on targets without a dot instruction it stays correct scalar code. Say that.

   The rest checked clean: warp ops (`simdShuffleDown`, `simdShuffle`, `simdBroadcastFirst` and `simdSum` are the only ones `src/main` uses; all lower with width 32), no ballot or lane mask, no hardcoded 64, and the MMA list matches `TargetCaps.matrixCores()` exactly, with int8 lowering on every listed architecture.

### Backward compatibility (upstream)

None found. Every edited gate is exactly `CUDA || HIP`, every withholding is `BackendId.HIP`-guarded ahead of unchanged code, and the `Probe` static initializer cannot newly throw on CUDA or CPU (`TornadoDevices.current()` catches `RuntimeException | LinkageError`, `TornadoDevices.java:136-149`). Non-HIP users see only reworded refusal messages, the dev script picking `hip` on a host with `rocminfo` or `amd-smi` and no `nvidia-smi`, and HIP ranked above OpenCL in `-Paccel-tests`. All three are intended.

**What a CUDA build or run on an NVIDIA host must show (this host has none).** TornadoVM 8.2.0 has no PTX generator: `tornado-drivers/ptx` holds one empty file and has no pom. Its CUDA backend is the `tc` compiler emitting CUDA C for NVRTC (`CUDACompiler.java`, `ffm/NVRTCAPI.java`), and HIP is the same compiler emitting HIP C for hipRTC. The port changes neither TornadoVM nor any compiler flag, so NVRTC selection and options are unchanged by construction. On an NVIDIA host, against a `BACKEND=cuda` 8.2.0 SDK, the following must hold:
- Class A passes as at upstream plus the new cases (`cudaGrantsAreUnchanged` pins the cc 5.2/6.1/8.0/9.0/10.0 sets; `CudaGraphDefaultTest` pins the CUDA truth table).
- `./jitllm run --gpu --cuda -v` prints the same banner as upstream: CUDA graphs on by default, native libraries on by default and named cuBLAS/cuDNN, the same tensor-core and FP16-KV lines.
- `NativePrefillSupport.Probe` takes the `CuBlasLibraryProvider` and `CuDnnLibraryProvider` branches (`hip()` is false).
- The CUDA parity classes give upstream's numbers.
- The "test assumption" classes (category 4) and the stale `NativeLibrariesAccelTest` (category 5) fail there too, which settles them as upstream test debt.

### Testing

7. **Test-side CUDA-only assumptions the port left alone.** `PlanDispatchEvidence.java:636` expects split-KV only on CUDA, and it feeds the three `Qwen35Fp16KvSequenceReset*AccelTest` classes. `Qwen3DecodeDispatchAccelTest.java:114` and `Qwen35GraphTopologyAccelTest.java:1131` keep CUDA-only `assume`s. For each, either open it for HIP where the mirrored main-code gate opened, or record why it stays CUDA-only. The port did this for the two Qwen3.5 accel tests in 5b83eb1a but not for these.
8. **Unit coverage gaps in the HIP branches the port added.** `NativeLibrarySupport.defaultFor`'s HIP early return and the HIP branch of `require()` have no unit test. `Fp16KeyValueSupportTest`'s HIP refusals assert only `isPresent()`, so a refusal for some other reason would also pass. Assert the reason names HIP.

### Minimal footprint / docs

9. **The docs at head say less than, or more than, the code.**
   - `README.md:183-186` removed "the KV cache is FP32 on HIP" and put nothing in its place. Default Qwen3.5, Llama Q4_0 and Gemma 4 Q8_0 runs on HIP are now refused (`GPUL-CFG-002`) until the user passes `--fp32-kv-cache`, and the README does not say so.
   - `docs/architecture/models-and-backends.md:164-166` ("The warp-shuffle families (... FP16 key/value ...) run on HIP as on CUDA") overstates this.
   - The per-backend table (`models-and-backends.md:315-322`) still has no HIP column, which 4061dab3's body implies it gained.
   - `docs/architecture/kv-cache-support.md` has no HIP rows, although its own rule (line 8) is that FP16 is supported only where a comparison against FP32 backs it, and FP16 is now the HIP default for every family not withheld.
   - `README.md:44` ("batched prefill on tensor cores (CUDA)") is stale.

### Build system / branch currency

10. **Upstream `main` is 11 commits past the fork mirror** (fedc4872 through ece6b624). There is no file overlap with the port, and `git merge-tree --write-tree moat-port upstream/main` is clean. One of them still changes HIP behavior: fedc4872 adds a Granite FP16-cache lane split-KV path gated on `SHUFFLE_REDUCED_FP16_GEMV`, which this port grants on HIP. So after the port fixes, fast-forward the mirror (`moatlib.py mirror-branch jitllm`) and merge it into `moat-port` before validation (a merge, not a rebase). Then rerun the Granite FP16-KV parity classes on HIP.

### Commit hygiene

11. **Commit messages claim more than was measured at 88b4c09a.**
   - Seven of ten Test Plans list `./mvnw verify -Paccel-tests` (fadbe716, 1bb3e75a, f4f9d02f, 4061dab3, 8171305b, a5be95ed, 5b83eb1a). The notes ("Class B harness note") record that this command dies before any test with `NoClassDefFoundError`. The suite was actually run one class per Maven invocation, and 46 of 268 classes fail. No commit says so.
   - 5b83eb1a's Test Plan `-Dtest=Qwen35BatchedLifecycleAccelTest` fails at its own head, because the class is an intended refusal there.
   - a5be95ed's "while every other family passes the same tests" is contradicted by the Class B failure list.
   - 8171305b's native-library paragraph is disproved (finding 1).
   - 5b83eb1a's "-Djitllm.kvcache.fp32=true answers correctly" is unbacked (finding 2).
   - The rules forbid amending or force-pushing these commits. Two remedies: the next porter commit's body states each correction, and the upstream PR body, when drafted, claims only what is measured and gives the real test procedure and its counts. Whether to rewrite the branch history before publication instead (`moat-port` has no upstream PR yet) is Jeff's call, not an agent's.

There is no PR draft in the records yet, so there was none to check. The first draft must not carry any of the claims above.

### Records corrected in place by this review (no stop)

- Both `## Lesson for cuda-to-rocm` sections were rewritten above. Lesson 1 had the cause wrong: NVRTC also defaults to `--fmad=true` (NVRTC 12.9.86 PTX checked), and `faults-numerics.md` already says both compilers contract. Lesson 2's mechanism is right, but it attributed the "5 of 393,216" figure to the wrong case (that figure is the Q5_K `a*b - c` case the flag fixes; the plain-multiply case is 1765 of 35,651,584), said "gfx9" where the fold fires on every FMA_MIX target from gfx906 through gfx12 but not gfx900, and wrote "one half ulp" for one f16 ulp. Both are now written as merges into existing `faults-numerics.md` entries.
- `surface.json`: `native:vendor-blas` no longer gives the disproved 719 reason, and `tests:class-a` reads 990/0/1 at 88b4c09a (it said 987).
- Round 2's question 1 said the flag fixes "four bit-exact test failures". `FacadeParityAccelTest` compares text, so it is three bit-exact failures plus one text comparison.
- Round 1's "as its CUDA path evidently does" (FMA paragraph) is superseded by round 2 section 1a: CUDA contracts too, but in f32, and `Qwen35Q5_KDequantGemmAccelTest` accepts the f32-FMA result (`got != wantSeparate && got != wantFma`, `:233`).

### Fact-check results that confirm the records (for the next reader)

- Every TornadoVM file:line in round 2 section 1a is valid at `da4cd10a`. Two small additions: a shared product is first duplicated per use, then each add-fed copy becomes `fmaf`; and the strict plan also adds `-ffp-contract=off` / `--fmad=false` (`CompilerFlags.forPlan:119-121`).
- Recompiled CPU-only with ROCm 10.2.0 (AMD clang 24.0.0git bdc35841c97f, the porter's compiler) through hipcc and hipRTC:
  - `__float2half_rn(s*q - m)` gives `v_fma_mixlo_f16` by default and `v_mul_f32`/`v_sub_f32`/`v_cvt_f16_f32` under `-ffp-contract=off`.
  - `__float2half_rn(a*b)` gives `v_fma_mixlo_f16 ..., neg(0)` under every mode, including the pragma and `__fmul_rn`. The IR has no fast-math flags, so it is a backend selection.
  - `asm("" : "+v"(x))` restores both roundings.
  - The -68.593746185302734375 example (0xd449 vs 0xd44a) is arithmetically right.
- `hipArchitecture` reflection: `HIPTargetDevice` is a public interface in an exported package (`module-info.java:27`), `HIPTornadoDevice.getPhysicalDevice()` returns it, and `getArchitecture()` returns the name with suffixes already stripped (`HIPDriverAPI.java:739-740`). Every failure yields "", which grants no MMA.
- The `HIPContext.createBuffer` mislabel is real: `HIPContext.java:594-596` reports any nonzero `hipMalloc` status as "exceeds available device memory".

### Recommendation

**Request Changes.** Findings 1-11 go to the porter. Findings 1 and 2 depend partly on Jeff's question 2, and findings 4 and 5 need analysis, not new withholdings, wherever a root cause can be found.

### Jeff's three open questions, restated with what this review learned

1. **Where the FMA contraction flag lives (TornadoVM HIP default, a jitllm setting, or neither).**
   - NVRTC contracts by default as well. CUDA passes these tests because it contracts in f32 and converts to half separately, and the jitllm Q5_K test explicitly accepts the f32-FMA result. So `-ffp-contract=off` is stricter than CUDA's behavior, not a match for it. It still measured no cost (F16 prefill 2099.7 vs 2102.7 tok/s, decode 193.6 vs 191.1).
   - It also does not reach the plain-multiply fold, which this review confirmed is an AMDGPU backend selection that ignores fast-math flags, on gfx906 through gfx12. No compiler flag removes it. The remedies are TornadoVM emitting an opaque float before `__float2half_rn` on HIP (the empty asm), or an LLVM fix. A reduced reproducer exists (`agent_space/fmacheck/k.hip`, container-local), which supports drafting an LLVM AMDGPU issue for Jeff.
   - Three withheld or open cases got worse under the flag: W3 Gemma 4 packed Q4_0 7.06% -> 8.75%, W6 Gemma 4 Q8_0 native 4.22% -> 5.56%, LoweredGolden q8_0 0.118 -> 0.128. The flag is therefore not a uniform improvement. It removes exactly one withholding (W2, Q4_0 prepacking) and four test failures.
   - Because the difference comes from the HIP device compiler and TornadoVM already owns the matching CUDA option (`tornado.enable.fma`), a TornadoVM-side change fits better than a jitllm launcher flag. That is a judgment for Jeff, not a measured fact.
2. **Dropping the 8171305b native-library HIP opt-in, and reporting TornadoVM's out-of-memory mislabel.**
   - The review confirmed in code that the test harness never applies `defaultFor`. So the opt-in's only recorded reason is void, and the code comment, the 8171305b body and `surface.json` all carried it (`surface.json` is corrected).
   - No other evidence against native-on-by-default on HIP is recorded. The family-level native withholdings (Gemma 4 Q8_0, Granite F16) stay either way, and the Granite one is itself weak (finding 3).
   - If Jeff drops the opt-in, the porter removes `NativeLibrarySupport.java:76-81` and the README sentence. If he keeps it, the comment needs a real reason.
   - The mislabel is confirmed at `HIPContext.java:594-596` in 8.2.0 (any nonzero status reads as out of memory, so a sticky 719 surfaces as `GPUL-MEM-001`). It is a small, self-contained TornadoVM candidate. Filing it is an upstream write and needs Jeff's approval of a draft.
3. **gpt-oss: 13 of 63 free-running greedy tokens without the flag.**
   - Nothing in the review contradicts the porter's reading. Teacher-forced top-1 is 62/63, the single miss is a 0.018-logit CPU near-tie, relL2 is 0.11 / cos 0.994 (the same order as jitllm's own packed Q8_0 decode bounds), and the run gives 63/63 under `-ffp-contract=off`. 88b4c09a's commit body states exactly those numbers.
   - The gpt-oss gate change is a plain `CUDA || HIP` (`GptOssPlanProvider.java:46-62`), and CUDA selection is unchanged.
   - Two things bear on the decision. First, the tie flips with contraction, so whether 13/63 is "accepted" is really the same question as question 1. Second, the commit's Test Plan CLI command does not show agreement: the notes record that the CLI prints no text within 64 tokens for gpt-oss, and the evidence came from an uncommitted scratch class. A second prompt would test whether 13/63 is typical. The 48-token bar Jeff set was met by DeepSeek2, not here.

## Jeff Daily's rulings of 2026-12-03 on Review 2026-12-03

1. **FMA contraction (question 1): (a) neither.** The port uses TornadoVM's default contraction on HIP, as on CUDA (NVRTC also contracts by default); jitllm passes no `-ffp-contract=off` and no TornadoVM default change is proposed. Q4_0 prepacking (W2) stays withheld on HIP. The four bit-exact failures that the flag removed are recorded as HIP rounding differences with their cause (contraction across the float-to-half conversion; see section 1a and the lessons), not fixed by loosening a test. No LLVM AMDGPU issue is drafted for the plain-multiply-to-half fold (Jeff's explicit instruction).
2. **Native-library opt-in (question 2): (a) drop it.** Native libraries are on by default on HIP, as on CUDA. Remove the `NativeLibrarySupport.java:76-81` comment and the README sentence (finding 1). Run the native suites with the libraries on before validation; if a 719 recurs, root-cause it then. The family-level withholdings (Gemma 4 Q8_0 native, Granite F16 native) are handled by findings 3 and 4. TornadoVM's `HIPContext.createBuffer` reports every nonzero `hipMalloc` status as out of memory (`HIPContext.java:594-596`): Jeff asked for a TornadoVM PR fixing that, prepared in his session (not part of this port).
3. **gpt-oss (question 3): (a) accept with one more check.** Run a second prompt and commit the CPU-vs-HIP comparison as a test or script so the evidence is reproducible; gpt-oss stays enabled on HIP if teacher-forced top-1 holds and any free-running divergence is again at a near-tie. 88b4c09a's Test Plan CLI command does not show agreement: the next commit's Test Plan gives a command that does.
4. Findings 1-11 of Review 2026-12-03 go to the next porter round, with findings 4 and 5 analyzed for a root cause rather than withheld wherever one can be found, and finding 10's mirror fast-forward and merge (not rebase) before validation. Finding 11 (commit bodies that claim more than was measured): corrections go in the next commit's body and in the PR draft; whether to rewrite history at PR prep is not ruled yet.
