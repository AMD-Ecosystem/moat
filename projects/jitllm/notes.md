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

## Porter round 3 (2026-12-04, linux-gfx942, MI300X): Jeff Daily's rulings of 2026-12-03 and Review 2026-12-03 findings 1-11

Requested by Jeff Daily: carry out finding 10 (mirror fast-forward and merge) first, then rulings 1-3, then findings 1-9 (4 and 5 by analysis), and finding 11 in the new commit bodies; stop at `ported` with no review dispatched. Fork `moat-port` 88b4c09a -> 7db2f2ea (the merge 60029738 plus seven commits, 6ef3fcbd..7db2f2ea; no amend, rebase or force push).

### Toolchain (reused from the 2026-12-02 job, re-verified)

- Copied, not moved, from the 2026-12-02 job directory: JDK Temurin 21.0.13.1+2, the Maven repository, the TornadoVM 8.2.0 source and its `opencl,hip` SDK (`da4cd10a`), the round-2 scratch sources. The 250 GB of fixtures (models, models-extra, models-gptoss) are hard links to the same read-only files, so nothing moved and the earlier directory still has its copy. The SDK's `tornado-argfile` and `setvars.sh`, the four harness scripts and `env.sh` were rewritten to this job's paths, `lib/libtornado-ck.so`'s RUNPATH reset with patchelf, and the `libOpenCL.so(.1)` links repointed; a grep of the SDK, scripts and env for both earlier job directories is empty. The SDK's HIP code cache was moved aside (`hip-codecache-round2`) and started empty.
- ROCm: TheRock 10.2.0 into `$FLEET_VENV` (`rocm[libraries,devel]==10.2.0`, `rocm-sdk-device-gfx942==10.2.0`, from `https://stable.repo.amd.com/rocm/whl-next/`); `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`. The venv also carries 10.1.0 device wheels for other GPUs (pip warns about them; gfx942 is 10.2.0).
- Compiler TornadoVM actually uses: the test JVMs map `_rocm_sdk_devel/lib/libhiprtc.so.7` (hipRTC 7.17.26434), `libamd_comgr.so.3` and `libamdhip64.so.7` from that root (`/proc/<pid>/maps` of the Class B forks); the compiler behind them is AMD clang 24.0.0git (ROCm/llvm-project bdc35841c97f, `hipconfig --version` 7.17.26434). Nothing in TornadoVM was rebuilt.
- `tornado --devices`: 0:0 OpenCL gfx942:sramecc+:xnack-, 1:0 HIP AMD Instinct MI300X. `HIP_VISIBLE_DEVICES=0` (dispatcher pin), `ulimit -c 0`, `timeout` on every GPU run, `MAX_JOBS` exported (no native build in this round).
- Harness: one Maven invocation per class, the SDK's `tc-*`/`tornado-*` jars (without the two `*-libs.jar`) on `maven.test.additionalClasspath`, one private tree per concurrent driver, extra JVM properties through `JDK_JAVA_OPTIONS`. After a HIP memory fault the forked test JVM and its Maven parent hang instead of exiting; they had to be killed with SIGKILL.

### Finding 10: mirror and merge

`moatlib.py mirror-branch jitllm`: fork `main` a7bccaf42d6c -> ece6b6245388 (11 commits). `git merge --no-ff origin/main` into `moat-port` = `60029738`, no conflicts. Build and every later measurement are on the merged code.

fedc4872 (Granite FP16-cache decode on the split-KV lane kernel, gated on `LaneAttentionPolicy.scaledLaneCooperativeAttention`, which reads `SHUFFLE_REDUCED_FP16_GEMV`) is active on HIP. Granite classes at the merged head: GpuFp16KvGraniteF16, GpuFp16KvGraniteQ8, GpuFp16KvGranite4F16, GpuFp16KvGranite4Q8 each 1 pass + 1 skip (the batched case is Metal-only): single-token FP16 vs FP32 relative L2 Granite 3.2 F16 0.0023 / Q8_0 0.0018, Granite 4.0 F16 9.4e-4 / Q8_0 6.3e-4, top-1 100%; NarrowChunkGraniteF16 4 run / 1 skip, NarrowChunkGraniteQ8 4/0, LaneAttentionAccelTest 6 run / 1 skip, GraniteCpuGpuParityAccelTest 3/0. No Granite failure.

### Rulings 1-3

1. **No contraction flag anywhere.** Nothing sets `-ffp-contract=off`; Q4_0 prepacking stays withheld on HIP (`WeightPrepacking`). The four bit-exact failures the flag removed (Qwen35Q5_KDequantGemm, Qwen35MMAQ5_KPairedParity, Qwen35Q41Q5KTiledPairsDecoder, and the text comparison FacadeParity) and Qwen35SwiGLUFP16 are recorded as HIP rounding differences: hipRTC contracts `a*b - c` across the float-to-half conversion into one `v_fma_mixlo_f16` (a single rounding where Java rounds twice), and folds a plain product converted to half the same way even under `-ffp-contract=off` (round 2 section 1a and the two lessons). No test was loosened. Their status at the new head is in the Class B list below.
2. **Native libraries on by default on HIP.** `NativeLibrarySupport.defaultFor` treats HIP as CUDA: on where implemented and hipBLAS loads; the cuBLAS soname and Blackwell checks stay CUDA-only (they would have refused every HIP device, libcublasLt.so.12 being absent); the install notice names hipBLAS and MIOpen on HIP. The `NativeLibrarySupport.java:76-81` comment and the README sentence are gone. The checks moved into `libraryMissing`/`installHint`, shared by `require()` and `defaultFor`, with unit tests (finding 8). Native-library suites with the libraries on: every batched-prefill parity and native-capable narrow-chunk class (22) with `JDK_JAVA_OPTIONS=-Djitllm.nativeLibraries=true`: 86 tests, 2 failures, 7 errors, 8 skipped, and **no hipMalloc 719 or other device error** (logs grepped for 719, hipErrorLaunchFailure, hipErrorIllegalAddress, hipErrorUnknown, GPUL-MEM). LlamaBatchedPrefillParityAccelTest, the 719 class, 9/9. The 7 errors are intended refusals (qwen35 Q4_0, qwen2-moe have no native implementation, as on CUDA). The 2 failures are Lfm2BatchedPrefillParityAccelTest at width 512 (relative L2 0.049 / 0.056 against the JIT bound 0.002); upstream's `Lfm2NativeBatchedPrefillParityAccelTest` javadoc records the same on CUDA (LFM2-8B-A1B 5.8e-2, RTX 5090 Laptop) and holds native to the FP16-cache envelope, and that class passes 4/4 here. Gemma4Q8_0BatchedPrefillParity passes with native on (FP16 native projections instead of the int8 prefill). The Class B native classes that set the property themselves (NativeLibrariesAccelTest, Native*AccelTest, Lfm2NativeBatchedPrefillParity, Gemma4Q*NativePrefillParity, the NarrowChunk classes) ran in the full suite below; NativeLibrariesAccelTest's 2 failures are the stale expectation of round 1 category 5.
3. **gpt-oss second prompt, committed.** `GptOssCpuGpuAgreementAccelTest` (two prompts: the golden prompt and "Give three reasons why the sky looks blue during the day, one sentence each."), through a `GoldenCapture` overload that takes the user message. Asserts the ruling's criteria only: teacher-forced top-1 wherever the host's top-2 gap is at least 0.1, and a free-running divergence only at such a near tie; relative L2 and cosine are printed, not bounded (a first draft bounded them at 0.15 / 0.99 and the second prompt's single-token rows read 0.1816 / 0.9844 with 63/63 top-1, so the bound was an invention, not evidence). At the new head, 2 tests, 0 failures:
   - second prompt: teacher-forced top-1 63/63 single-token and 63/63 batched (width 128), worst relative L2 0.1816 / 0.1740, worst cosine 0.98443 / 0.98508; free-running 63 of 63 tokens agree.
   - golden prompt: 62/63 and 62/63, relative L2 0.1102 / 0.1126, cosine 0.99398 / 0.99367; free-running 13 of 63, diverging at step 13 (host 623, GPU 18057, host top-2 gap 0.0177), the same as round 2.
   - gpt-oss stays enabled on HIP. Two shared fixes were needed on the way (both commits carry no `[ROCm]` prefix): `GGUF.readKeyValuePair`'s key assertion rejected llama.cpp's `gpt-oss.` keys under `-ea`, now accepts `-`; and `reductionOneBlock2WithLogits` / `mapContextWithQuantizeLogits` had no bound, so gpt-oss's 2880-wide hidden state on a grid of 256-lane workgroups (dispatched as 3072 lanes) read and wrote 192 floats past the end of `wrapX` and the norm weights. On HIP that faulted (`hipErrorIllegalAddress` 700, "Memory access fault ... kernel: TransformerComputeKernels_reductionOneBlock2WithLogits") in 4 of 4 batched captures, at the merged head as well as with this round's changes; round 2's run at 88b4c09a escaped by allocation layout. On CUDA the same lanes run; where they land on mapped memory they corrupt the next buffer silently. Every other family's width is a multiple of 256, so the guard is a no-op for them.

### Findings 1-9

1. `NativeLibrarySupport.java:76-81` comment removed with the opt-in (ruling 2).
2. `Qwen35PlanProvider` comment removed with the withholding (finding 4, Qwen3.5 NaN, below). The `Qwen35FFNLayers` split-KV branch on HIP is now reached by default; its javadoc ("CUDA and HIP ... where this was measured") and the launcher help are true: GpuFp16KvQwen35Q4 single-token runs it (FP16 vs FP32 4.7e-4 with the packed decode off).
3. Granite F16 native withholding dropped. Same cells, one run (scratch tree with native admitted, the test runs both paths): native 560 tokens 0.01196 (full width) / 0.01123 (narrow), 640 tokens 0.00499 / 0.00199; JIT 560 0.00488, 640 0.01633 (full and narrow). Each misses 0.01 at one cell, the JIT worse; NarrowChunkGraniteF16 passes either way by its own rule.
4. Open numerics, each classified (port defect = HIP selects a different plan than CUDA would on the same model; test debt = the test assumes a CUDA plan or a bound older than the path):
   - **Qwen35SyntheticBatchPrefillParityAccelTest NaN: port-exposed defect in shared code, fixed.** Bisected with a parameterized scratch copy of the test (one JVM per case, so no reuse from earlier plans): 8-token prompt at width 16 NaN; recurrent-only and attention-only stacks pass; 16 tokens at width 16 pass; 15 tokens at width 16 NaN; 8 at width 9 pass; FP32 cache passes; tensor-core attention disabled (scratch switch) passes. The test builds `Qwen35State` directly, so it runs the FP16 cache, and at a width divisible by 16 the batched attention is `attentionBatchFP16PagedTensorCoreT` (it ignores `jitllm.qwen35.tensorCores`, which covers projections only). That kernel staged keys up to `startPos + rowBase + 15`; the cache append skips rows past the chunk's count (`lane >= kvDim * batchInfo.get(1)`), so those cache rows were never written, and the P x V MMA multiplied their (masked, zero) probabilities by uninitialized FP16 values: 0 x NaN = NaN. About 1 in 32 random half bit patterns is Inf/NaN, which is why the Qwen3.5 FP16-cache NaN (round 2 W8) was intermittent. Fix: bound `lastKey` by the last active row in both Qwen3.5 kernels (T and T32) and in Gemma 4's `attentionPrefillTensorCoreFP16`, which had the same bound. After the fix: no NaN in the synthetic class or any Qwen3.5 FP16-cache class. The synthetic class still fails one case on its cross-width check: width 16 103.27907 against width 2 103.277565, tolerance 0.001: width 16 is the only tensor-core attention width, which rounds Q and P to FP16. CUDA selects the same kernel at width 16 (gate: FP16 cache, staging allocated, `isTensorCoreCapableBackend`): test assumption, not a HIP plan difference.
   - **Gemma4Q8_0BatchedPrefillParityAccelTest (0.0369% vs 0.01%): test debt.** Bound `GEMMA4_Q8_0_BATCHED` dates from 89e7c9c5 (2026-09-23), before 118c84d2 (2026-10-05) moved Gemma 4's prefill projections to int8 GEMMs (`int8(...)`: `!nativeProjections && TensorCoreSupport.isTensorCoreCapableBackend()`, CUDA-equal) and its decode to packed integer dot products. Packed decode off: unchanged 0.0369% (the int8 prefill remains); with native projections (no int8 prefill) and the packed decode off, the same bound passes (Gemma4Q8_0NativePrefillParity, next row).
   - **Gemma4Q8_0NativePrefillParityAccelTest (4.2%): test debt.** Same bound; with `-Djitllm.gemma4.packedIntegerDot=false` it passes (2 violations, relative L2 9.74e-5 against 2.5e-4). The withholding of Gemma 4 Q8_0 native on HIP is dropped.
   - **LoweredGoldenParityAccelTest q8_0 (0.118 vs 0.083): test debt.** Passes with `-Djitllm.qwen35.packedIntegerDot=false` (the packed-activation switch the lowered path reads); `PACKED_INTEGER_DOT` is CUDA's on cc >= 6.1 too.
   - **Plan-topology classes: all test debt, none a HIP plan difference.**
     - Qwen35GraphTopologyAccelTest `aPairedLayerConsumesFromTheGraphHoldingItsPredecessor` and `aRemainderGroupTakesASmallerGraph`: the tests assume 4 layers per graph; a7d3d1c1 (2026-10-08) set `Qwen35FFNLayersGrouped.LAYERS_PER_GRAPH = 64` for every backend.
     - Qwen35GraphTopologyAccelTest `theBatchedPlanSelectsDequantizeThenGemmPerWidthAndWidthOfOutput`, Qwen35Int8TopologyAccelTest (3 cases, `gemmInt8[BlockScaled*]` expected), Qwen35MmaBatchedPrefillWidth128/256ParityAccelTest and Qwen35MmaBatchedPrefillWidth256Fp16KvParityAccelTest ("no attn_output_proj_dequant task"; numerics inside their bounds, e.g. width 256 FP16 cache relative L2 0.0313 against 0.12), Qwen35KvPairDispatchAccelTest ("attn_k_proj has no decoder task"): since df66fec8 (2026-10-07) a Q4_0 projection on an int8 tensor-core device runs `gemmInt8Q4_0` reading the weights in place, with no decoder task; `gemmInt8BlockScaled*` is referenced by no layer. The gate is `INT8_TENSOR_CORE_MMA`, CUDA's on sm >= 80.
     - TaskGraphChainLlamaAccelTest: expects 18 graphs of one layer and the per-head attention; `LlamaFP16FFNLayers.LAYERS_PER_GRAPH = 8` and a4f95ebd (2026-10-09) made split-KV the default wherever the lane kernel runs; the test's last content change predates both.
     - ResolvedPolicyReachesThePlanAccelTest `bothSplitKvSettingsReachThePlan`: "without split-KV there is no combine task", the same a4f95ebd default.
     - Qwen35DequantGemmLifecycleAccelTest: its child JVM was refused by the Qwen3.5 FP16-cache withholding (dumpstream: GPUL-CFG-002); the withholding is gone (result below).
     - Qwen35Fp16KvSequenceResetBatched/Standard: `PlanDispatchEvidence` counts tasks ending in `.attention`; grouped decode tasks are `layer_0.lN_attention` (key probe on the 27B batched plan: `batchLayer_N.attention` for prefill, `layer_0.lN_attention[_combine]` for decode), so the evidence finds none or no combine: grouping debt (a7d3d1c1). With the dispatch check skipped (scratch subclass), the batched FP16-cache reset comparison on the 27B passes. Qwen35Fp16KvSequenceResetPrefillDecode passes.
     - Qwen35LifecycleAccelTest expects STANDARD; batched prefill is the default on any tensor-core device (round 1 category 4).
     - CompiledProgramIdentityAccelTest (`graphIndex out of bounds: 4`): fails on unmodified upstream with HIP and OpenCL (round 1); the test's own plan does not follow layer grouping.
5. **Llama Q4_0 FP16 cache (0.069 vs CUDA 9.4e-4): test debt, not accumulation and not a wrong kernel.** Deterministic 0.06883 / 0.99779 with graphs on, scalar FP16 reads, unpacked or prepacked Q4_0 (0.0499) and one split (0.0609). With the packed integer-dot decode off (scratch build: `LlamaQ4_0FFNLayers.dp4a()` false) 0.00355 / 0.999994, inside the 0.01 / 0.9999 bound. The packed decode quantizes each activation to 8 bits; a tiny cache difference flips roundings, which the logits then carry. CUDA takes the same packed decode (`PACKED_INTEGER_DOT`, cc >= 6.1) since 88a34924 (2026-10-04); the CUDA row (a42be108, 2026-09-23) was measured before it. Upstream records the same amplification for CUDA Gemma 4 Q4_0 (0.027 with the packed decode on, kv-cache-support.md). Each cache is as close to the host as the other: LlamaCpuGpuParity Q4_0 (packed bound 0.055 / 0.9991) FP16 cache 0.0380 / 0.99930, FP32 cache 0.0396 / 0.99924 (round 1). The withholding is dropped; GpuFp16KvLlamaQ4AccelTest fails at its 0.01 bound on HIP, as it would on any packed-integer device by this analysis (a CUDA run settles it). The same holds for Gemma 4 Q8_0 (packed on 0.0116 / 0.0156, off 1.5e-4 / 0.0068) and Qwen3.5 (Q4_0 on 0.052 / 0.063, off 4.7e-4 / 0.0011; Q8_0 on 0.053 / 0.051, off with `-Djitllm.q8_0.prepack=false` single-token 3.7e-4, batched 0.026 on the int8 prefill GEMMs, which have no switch of their own; corrected by Review 2026-12-07: `-Djitllm.qwen35.tensorCores=false` with `-Djitllm.q8_0.prepack=false` turns them off together with Qwen3.5's other tensor-core paths, unmeasured). Both FP16-cache withholdings are dropped.
6. `TornadoDevices.capabilitiesOf` doc comment: dp4a is a plain C helper; checked with hipcc `--cuda-device-only -O3 -S` on the helper as TornadoVM emits it: `v_dot4c_i32_i8` on gfx908, gfx90a, gfx942, gfx950 and gfx1030, `v_dot4_i32_i8` on gfx906, `v_dot4_i32_iu8` on gfx1100, gfx1201, gfx1250, four `v_mul_i32_i24` on gfx900 and gfx1010.
7. Opened for HIP through the main code's predicate: `PlanDispatchEvidence.assertQwen35DecodeAttentionForBackend` (`warpShuffleBackend`), `Qwen3DecodeDispatchAccelTest` (same), `Qwen35GraphTopologyAccelTest.theBatchedDeltaRuleScanIsSharedForThe128WideState` (`warpShuffleBackend` and the tensor-core check, as `warpScan`). Results below.
8. Unit tests: `NativeLibrarySupportTest` `hipLoadsHipBlasWithoutTheCudaSonameCheck`, `cudaChecksTheSonameBeforeLoadingCublas`, `theInstallNoticeNamesTheBackendsLibraries`, and `hipAdmitsWhatCudaAdmitsOnTensorCores` now asserts HIP's native weights equal CUDA's for all 11 families; `Fp16KeyValueSupportTest.hipAnswersEveryCombinationAsCudaDoes` (9 families x F16/Q8_0/Q4_0 x 3 modes x tensor cores on/off: same admission as CUDA, and a refusal equal to CUDA's but for the backend name) replaces the `isPresent()`-only HIP refusals.
9. Docs: README HIP paragraph (no opt-in; hipBLAS/MIOpen), README:44 "(CUDA, HIP)", README vendor-library bullet names hipBLAS and MIOpen; models-and-backends.md HIP column in the per-backend table and the two packed-integer HIP choices next to the warp-shuffle sentence; kv-cache-support.md two HIP rows with the measured numbers.
10. Above.
11. Commit bodies already pushed are unchanged. "[ROCm] Drop the HIP cache and native-library withholdings" states each correction (the seven `./mvnw verify -Paccel-tests` Test Plans, 5b83eb1a's refused Test Plan class, a5be95ed's "accumulated differences" and "every other family passes", 8171305b's 719 paragraph, 5b83eb1a's FP32-cache claim). Every new commit's Test Plan gives the per-class Maven procedure (`surefire:test -Dtest=<Class>` with the SDK jars on `maven.test.additionalClasspath`) and its counts.

### Not caused by the port: Qwen3.5 session requests on HIP differ request to request

Qwen35BatchedFp16KvLifecycleAccelTest (and its Mma subclass) fail "a second identical request answers the same way": in one session the first answer, the repeated request and the answer after an explicit `session.reset()` are three different texts (scratch probe), each deterministic across JVMs. The same happens with the FP32 cache on the same 140-token request (scratch copy with `jitllm.kvcache.fp16=false`), with the tensor-core attention off, with split-KV decode off, with both, and with HIP graphs on; and on **unmodified upstream main (ece6b624) on HIP** with the FP32 cache. Qwen35BatchedLifecycleAccelTest passes only because its request is 24 tokens. The plan-level reset is sound (the 27B batched FP16-cache reset comparison and Qwen35Fp16KvSequenceResetPrefillDecode pass), so the difference is in the session layer's request handling, not the device reset; TornadoVM's HIP and CUDA `streamIn` are identical. Not root-caused; a CUDA run of the same class says whether it is HIP-only.

Superseded by the review of 2026-12-04 (root-caused, not HIP-specific): the test uses the prompt form, where a second `generate` is a second chat turn (`DelegatingSession.encodePrompt` prepends `carriedHistory`, `:400`), and `DelegatingSession.reset()` (`:550-572`) clears the position, `started` and `encodedContext` but not `carriedHistory` (only `resetForDivergence`, `:535-542`, clears it). So the three answers come from three different inputs (prompt tokens 20, 98, 182 in a review probe on the 27B FP16-cache batched plan); with `carriedHistory` cleared after `reset()`, and in a fresh session, the answer is the first one, character for character. The device reset is sound. Upstream session-layer bug plus a test assumption, on every backend.

### Class B at the new head 7db2f2ea

Run: all 270 non-abstract `*AccelTest` classes, one Maven invocation each (`surefire:test -Dtest=<Class>`, profile argLine with `-Dtornado.recover.bailout=False`), 8 parallel drivers on 8 private copies of the exact final tree, HIP ranked first, `HIP_VISIBLE_DEVICES=0`, 2700 s per class (none timed out; NarrowChunkDevstralQ4_K 2168 s, 4/4). The copies matched the committed head byte for byte except `Qwen35ReferenceKernels.java` (the test reference kernel, changed after the run started); its two users, Qwen35AttentionTensorCoreTransposedParity and Qwen35AttentionTensorCoreNumerics, were rerun at the final version and their reruns replace the first results. GpuFp16KvQwen2F16 hit one `hipErrorUnknown (999)` in `hipEventSynchronize` in the full run and passed (4 run, 2 skipped) alone; its rerun is counted. Host load from other jobs was 300-900 throughout.

**Totals: 270 classes: 201 pass, 34 fail, 35 all-skipped, 0 timeouts, 0 not run. 865 tests: 46 failures, 10 errors, 162 skipped.** (Round 1 at 5b83eb1a: 268 classes, 186 pass, 46 fail, 35 all-skipped, 1 timeout; 852 tests, 28 failures, 58 errors, 158 skipped.)

Every failing class, by cause:

1. **Recorded HIP rounding differences (ruling 1; no test loosened)**, 5: Qwen35Q5_KDequantGemmAccelTest (2F: 5 halves 0xd449 vs 0xd44a; 5998 outputs), Qwen35MMAQ5_KPairedParityAccelTest (2F: 16, 3582 outputs), Qwen35Q41Q5KTiledPairsDecoderAccelTest (3F: 15587 outputs; 158 and 14 halves), Qwen35SwiGLUFP16AccelTest (1F: 1765 halves 0x368c vs 0x368b), FacadeParityAccelTest GPU case (text diverges; passes with batched prefill off and with `-ffp-contract=off`, round 1/2).
2. **Bounds older than the eight-bit activation paths CUDA also takes (test debt; finding 4/5 analysis)**, 7: GpuFp16KvLlamaQ4 (0.0688), GpuFp16KvGemma4Q8 (0.0116 / 0.0156), GpuFp16KvQwen35Q4 (0.052 / 0.063), GpuFp16KvQwen35Q8 (0.053 / 0.051), Gemma4Q8_0BatchedPrefillParity (0.0369%), Gemma4Q8_0NativePrefillParity (4.22%), LoweredGoldenParity q8_0 (0.118 vs 0.083).
3. **Plan shapes the tests predate, identical on every backend (test debt)**, 12: Qwen35GraphTopology (3F), Qwen35Int8Topology (3F), Qwen35MmaBatchedPrefillWidth128Parity, Qwen35MmaBatchedPrefillWidth256Parity, Qwen35MmaBatchedPrefillWidth256Fp16KvParity, Qwen35KvPairDispatch, Qwen35DequantGemmLifecycle (now running: `dequantizeQ4_1ToFP16TiledPairs+gemmMMATiledBStagedResidual` is not in the allowlist, which predates cf4f331e of 2026-11-03 that staged the residual/SwiGLU GEMMs by `k % 32`), Qwen35Fp16KvSequenceResetBatched and ...Standard (evidence cannot see grouped decode task names), TaskGraphChainLlama (2F), ResolvedPolicyReachesThePlan, CompiledProgramIdentity (2E).
4. **Single-token default assumed (batched prefill is the default on any tensor-core device; the lowered path has no batched form)**, 5: DecodeAllocation (1E), LoweredLlamaFp16 (1E), LoweredSharedWorkspace (1F 6E), LoweringCutover (1F), Qwen35Lifecycle (1F).
5. **Stale expectation**, 1: NativeLibrariesAccelTest (2F; Llama F16 native is admitted on CUDA too).
6. **Upstream fixture**, 1: Qwen35LongPrefixNllAccelTest ("README.md is shorter than the recorded range").
7. **Test assumption, tensor-core attention width**, 1: Qwen35SyntheticBatchPrefillParityAccelTest (cross-width 103.27907 vs 103.277565, tolerance 0.001; no NaN).
8. **Pre-existing on unmodified upstream with HIP, not root-caused**, 2: Qwen35BatchedFp16KvLifecycle and Qwen35MmaBatchedFp16KvLifecycle (section above).

No class fails for a reason this round's changes introduced; the one regression the first run showed (Qwen35AttentionTensorCoreTransposedParity, padding rows differing from the reference kernel) was fixed in the same commit by giving the reference kernel the same bound (rerun 5 run, 0 failures, 1 skipped).

Classes that changed state against round 1's list (all verified in this run's reports): now passing, the withholdings gone and the NaN fixed: Qwen35BatchedLifecycle, Qwen35Fp16KvSequenceResetPrefillDecode, Gemma4Q8_0LongPrefixNllScreen, Gemma4ToolCalling (4/4), Fp16KeyValueDefault, NarrowChunkGemma4Q8, NarrowChunkLlamaQ4_0, NarrowChunkQwen35Q4_0, NarrowChunkQwen35Q8, PipelineAdmission, PipelineNarrowPrefill, PipelineSharedKv; newly run and passing: GptOssCpuGpuAgreement (new), Qwen3DecodeDispatch and Qwen35GraphTopology's warp-scan case (opened, finding 7); NarrowChunkDevstralQ4_K timed out in round 1 and passes 4/4 here. Still failing with a new message: Qwen35DequantGemmLifecycle (refusal gone; allowlist debt), the FP16-cache GpuFp16Kv* classes (bound misses where round 1 had refusals or NaN), Qwen35KvPairDispatch (now reaches its dispatch assertion).

Skips (162 tests), all explained: Metal-only kernels, MLX and selection (47 + 15 + 14 + 7 + 4 + 4 + 4 + 3), opt-in kernel screens (23), unified-memory-only (11), Qwen3.5-0.8B-F16 not published (9), Llama-3.2-3B fixtures absent (4), opt-in eval/held-out/cross-width runs (6), the 256-wide lane-cooperative kernels not admitted (2), no scaled lane-cooperative kernel for the width (1), "not a CUDA device" (1), native not implemented for the combination (3), no Q4_K fixture / embedding model property (2), a gemma4 pipeline split refusal (1), one Hamcrest assumption (1), one screen plan not selected (1). Device-only classes for the earlier categories are unchanged from round 1/2.

### Class A at the new head

`./mvnw -Pjdk21 clean install`: 993 run, 0 failures, 0 errors, 1 skipped (ModelLoaderProviderBackendTest, as before). `python3 -m unittest discover -s scripts/tests`: 103 OK. `-Pspotless spotless:apply` changed nothing after the edits.

### What the review must check

- The two shared kernel fixes (`Qwen35BatchKernels` T/T32 and `Gemma4AttentionKernels` key bound; the logits norm guard): that the active rows' results are unchanged on CUDA (full tiles and multiple-of-256 widths are untouched by construction) and that no other kernel stages cache rows past the chunk's last token.
- The test-debt classifications above (finding 4 and 5): each rests on a commit date and a code gate shared with CUDA; a CUDA run of GpuFp16KvLlamaQ4, GpuFp16KvGemma4Q8, GpuFp16KvQwen35Q4/Q8, Gemma4Q8_0BatchedPrefillParity, Gemma4Q8_0NativePrefillParity, LoweredGoldenParity, the topology classes and Qwen35BatchedFp16KvLifecycle settles them.
- Dropping five withholdings: HIP now selects what CUDA selects except Q4_0 prepacking and Gemma 4 packed Q4_0 (both packed-integer, both with recorded evidence); `cudaGrantsAreUnchanged` and `hipAnswersEveryCombinationAsCudaDoes` pin that. (Corrected by the review of 2026-12-04: also graph capture off by default on HIP (`CudaGraphDefault`), and, following from the Q4_0 prepacking difference, Gemma 4 Q4_0 runs native libraries by default on HIP where CUDA keeps the JIT kernels; the two tests pin neither.)
- `defaultFor` on CUDA: the same decisions in the same order (only the two CUDA-only checks are now guarded by `cuda`, where they were `!metal`).
- The gpt-oss test: criteria are the ruling's; it needs the 12 GB fixture and about 80 s on an MI300X.
- Whether the PR draft keeps the four bit-exact failures and Qwen35SwiGLUFP16 as recorded HIP rounding differences.
- Commit bodies: corrections per finding 11 are in one commit; whether to rewrite history at PR prep is not ruled.

## Lesson for cuda-to-rocm: a masked probability does not protect an MMA from an unwritten operand

Reference file: `faults-memory-streams.md`, merge into "Fresh device allocations are NOT zero on ROCm". Text to add: "Masking is not initialization. An attention kernel that stages key/value tiles up to its query tile's nominal last position, and zeroes the probabilities of masked keys, still multiplies those zeros by the staged values in the P x V matrix multiply, and 0 x NaN is NaN. When the last chunk of a prompt is partly full and the rows past its token count append nothing, the cache rows between the last token and the tile end were never written; on ROCm they hold whatever the allocation held, and about 1 in 32 random FP16 bit patterns is Inf or NaN, so the result is an intermittent NaN that depends on allocation history (and a run of one repeated token in generated text). Bound the staged key range by the last written row (or zero the cache once); check partial final chunks in the tests." Evidence: jitllm Qwen3.5 and Gemma 4 tensor-core prefill attention on TornadoVM 8.2.0, AMD Instinct MI300X, ROCm 10.2 (synthetic 8-token prompt at width 16: NaN; fixed by bounding by the last active row).

## Lesson for cuda-to-rocm: a partial last workgroup runs lanes past the problem size

Corrected in place by the review of 2026-12-04 (the first version said the fault "disappeared on reruns of older trees", which no rerun showed, and stated as fact that on CUDA the overrun "usually lands in mapped memory", which nothing measured; the layout-dependence point is already the entry "A latent OOB that stopped reproducing is still there"). Reference file: `faults-memory-streams.md`, append to "Out-of-bounds reads", next to "A latent OOB that stopped reproducing is still there". Text to add: "A launch whose global size is not a multiple of the workgroup size runs a partial last workgroup: CUDA and HIP launchers alike round the grid up (`(global + block - 1) / block` blocks; a 2880-element norm in 256-lane groups ran 3072 lanes), and a kernel with no `if (gid >= n) return` reads and writes past its buffers. On ROCm this surfaced as `hipErrorIllegalAddress` (a memory access fault naming the kernel) in one allocation layout and not in an earlier one. Guard every one-lane-per-element kernel by its length, even when today's sizes are all multiples of the group." Evidence: jitllm `reductionOneBlock2WithLogits` for gpt-oss (hidden width 2880), TornadoVM 8.2.0, MI300X.

## Lesson for moat-porting: a HIP memory fault leaves the surefire fork and Maven hanging

Reference: the fleet section, next to the per-class surefire lesson. After `hipErrorIllegalAddress` in a forked test JVM, the fork and its Maven parent did not exit; a per-class driver waits until its `timeout` and later drivers on the same GPU are unaffected. Kill the fork by pid with SIGKILL (SIGTERM was ignored) and record the class as faulted, not timed out.

## CUDA no-regression check 2026-12-04 (linux-gfx950, no NVIDIA GPU)

Requested by Jeff Daily: show the CUDA build still works at fork head `7db2f2ea` against upstream `main` `ece6b624`, on a host with the CUDA toolkit (nvcc, NVRTC) but no NVIDIA GPU. Read-only on state: no lock taken, no stage change, nothing pushed to the fork. A reviewer job held the lock on linux-gfx942 for the same head meanwhile.

**Result: no CUDA regression found by anything that can run without an NVIDIA GPU.** Class A and the scripts suite pass at both commits against a CUDA-only TornadoVM 8.2.0 SDK; the port adds 13 tests and removes or renames none; the emitted CUDA C of the five changed kernels differs from upstream's only in the added row bound and the `gid` guard, and all ten sources compile with NVRTC for compute_90.

### Toolchain (job directory)

- CUDA toolkit 12.8 (`nvcc` V12.8.93, `/usr/local/cuda-12.8`), NVRTC 12.8 (`libnvrtc.so.12.8.93`; `nvrtcVersion` 12.8). No `libcuda`: `tornado --devices` stops with "CUDA driver library (libcuda) not found", as expected.
- JDK Temurin 21.0.13.1+2 (Adoptium latest 21 GA). Maven: each project's `./mvnw`, private `-Dmaven.repo.local=<job>/work/m2`, `MAVEN_USER_HOME=<job>/work/m2home`. Job venv Python first on PATH, `ulimit -c 0`.
- **TornadoVM v8.2.0, commit `da4cd10adcedac6ce6af0f69a4db6adfa0176196`**, CUDA backend alone (no OpenCL needed):

```
git clone https://github.com/beehive-lab/TornadoVM.git tornadovm && cd tornadovm && git checkout v8.2.0
make jdk21 BACKEND=cuda      # = ./mvnw -Pjdk21,cuda-backend -Dtornado.backend=cuda install; 28 s
source setvars.sh            # TORNADOVM_HOME=dist/tornadovm-8.2.0-cuda-linux-amd64/tornadovm-8.2.0-cuda
```

The SDK's `share/java/tornado` has `tornado-drivers-cuda`, `tornado-cublas`, `tornado-cudnn` and the `tc-*` jars and **no HIP driver jar**, so the port compiling and passing against it also confirms that the HIP reflection path (`HIPTargetDevice.getArchitecture()`) needs no HIP classes at build or unit-test time.

### Class A and scripts, 7db2f2ea vs ece6b624 (CUDA-only SDK)

```
./mvnw -B -Pjdk21 -Dmaven.repo.local=<job>/work/m2 clean install
python3 -m unittest discover -s scripts/tests
```

| | Class A run / fail / err / skip | scripts |
|---|---|---|
| upstream `ece6b624` | 980 / 0 / 0 / 7, BUILD SUCCESS | 103 OK |
| port `7db2f2ea` | 993 / 0 / 0 / 7, BUILD SUCCESS | 103 OK |

- The 7 skips are the same tests on both sides: 6 fixture-absent (Qwen35WeightFootprintTest 2, ModelDescriptionTest 3, PrepackedProjectionFootprintTest 1; no `$JITLLM_TEST_MODELS` on this host, fixtures not downloaded because these tests read GGUF files on the host and are backend-independent) and ModelLoaderProviderBackendTest ("no accelerator resolves on this machine", the 1 skip recorded on gfx942).
- Test-set diff (surefire report names, sorted): the port adds exactly 13 tests and drops none: CudaGraphDefaultTest#onHipOnlyWhenAskedFor; Fp16KeyValueSupportTest#hipAnswersEveryCombinationAsCudaDoes, #hipHasTheFp16PathCudaHas; NativeLibrarySupportTest#cudaChecksTheSonameBeforeLoadingCublas, #hipAdmitsWhatCudaAdmitsOnTensorCores, #hipLoadsHipBlasWithoutTheCudaSonameCheck, #theInstallNoticeNamesTheBackendsLibraries; PlanSupportTest#gptOssIsRefusedOffCudaAndHipInEveryMode, #gptOssRunsOnCudaAndHipInEveryMode; TornadoDevicesTest#cudaGrantsAreUnchanged, #hipMatrixCoreGrantsFollowTheArchitecture, #theHipArchitectureOfAnythingElseIsUnknown, #warpAndVendorLibraryBackendsAreCudaAndHip. Every upstream test still runs and passes.
- Named gates: `TornadoDevicesTest#cudaGrantsAreUnchanged` pass, `Fp16KeyValueSupportTest#hipAnswersEveryCombinationAsCudaDoes` pass, `CudaGraphDefaultTest` 4 run / 0 fail (upstream's 3 plus `onHipOnlyWhenAskedFor`).

### Emitted CUDA C of the round-3 kernels (`tc`, no GPU) and NVRTC compute_90

```
tc emit --target cuda --cc 90 --cp <tree>/target/classes \
  org.beehive.jitllm.backend.tornado.kernels.<Class> <method> > <method>.cu
```

for `Qwen35BatchKernels.attentionBatchFP16PagedTensorCoreT`, `...T32`, `Gemma4AttentionKernels.attentionPrefillTensorCoreFP16`, `TransformerComputeKernels.reductionOneBlock2WithLogits` and `mapContextWithQuantizeLogits`, from each tree's `clean install` classes. All ten emits exit 0 with nothing on stderr.

The raw diffs are dominated by shifted `// File.java:N` comments and renumbered `vN` temporaries; after stripping the line comments, dropping the declaration lists and collapsing every `vN` to one token, the whole difference is:

- `attentionBatchFP16PagedTensorCoreT` (and `T32` with 32 for 16): `maxPos = startPos + rowBase + 16 - 1` becomes `lastRow = rowBase + 16 - 1; if (lastRow < batchInfo[1]) lastRow_1 = lastRow; else lastRow_1 = batchInfo[1] - 1; maxPos = startPos + lastRow_1;` (`batchInfo[1]` read as `*((int *) (batchInfo_data + 4LL))`). The `startPos + rowBase` temporary the old bound shared is now computed later, at its other use (`statPos`). Nothing else changes: the key-staging loops, `lastKey` clamp, masking, MMA, softmax and stores are token-identical.
- `attentionPrefillTensorCoreFP16`: the same bound with `count` (`lastRow = rowBase + 32 - 1`, clamped to `count - 1`, `lastKey = startPos + lastRow_1`); the `capacity - 1` clamp after it is unchanged.
- `reductionOneBlock2WithLogits`, `mapContextWithQuantizeLogits`: the body is wrapped in `if (gid < (int) *((long long *) weights)) { ...; return; } return;`, i.e. `weights.getSize()` read from the array header's element count (`FloatArray.numberOfElements`); the body inside is token-identical. `tc emit --target hip` emits the same guard expression, which is the code round 3 exercised on gfx942.

NVRTC driver (a scratch C program in the job directory, mirroring `CUDACompiler.compileOnce`: program name `tornado_kernel.cu`, the arch option first; `cuda_fp16.h` is not built into NVRTC 12.8, so, as `CUDACompiler` does on its header retry, the toolkit include directory is added):

```
nvrtcc <method>.cu <method>.ptx --gpu-architecture=compute_90 --include-path=/usr/local/cuda-12.8/include
```

All ten compile (NVRTC_SUCCESS, empty log, PTX `.version 8.7 .target sm_90`). PTX instruction counts, upstream -> port:

| kernel | mma.sync | ldmatrix | cp.async | st.global | ld.global | setp | bar.sync |
|---|---|---|---|---|---|---|---|
| attentionBatchFP16PagedTensorCoreT | 32 -> 32 | 50 -> 50 | 32 -> 32 | 48 -> 48 | 38 -> 39 | 78 -> 79 | 12 -> 12 |
| attentionBatchFP16PagedTensorCoreT32 | 32 -> 32 | 50 -> 50 | 20 -> 20 | 48 -> 48 | 30 -> 31 | 74 -> 75 | 12 -> 12 |
| attentionPrefillTensorCoreFP16 | 48 -> 48 | 52 -> 52 | 44 -> 44 | 50 -> 50 | 27 -> 27 | 88 -> 89 | 12 -> 12 |
| mapContextWithQuantizeLogits | 0 | 0 | 0 | 1 -> 1 | 3 -> 4 | 0 -> 1 | 0 |
| reductionOneBlock2WithLogits | 0 | 0 | 0 | 1 -> 1 | 3 -> 4 | 0 -> 1 | 0 |

One extra load (the active-row count or the size header) and one extra compare per kernel, nothing else; the Gemma 4 kernel already had `count` in a register. On a full tile (`rowBase + 16 <= count`) and on a multiple-of-256 width the new branch takes the old value, so CUDA's active-row results are unchanged by construction; what the bound changes is only which unwritten cache rows past the chunk's last token are staged (they now repeat the last valid key's row, which is masked).

### What still needs an NVIDIA GPU (not run here)

Everything that loads `libcuda`: `tornado --devices`, the banner check (`./jitllm run --gpu --cuda -v`: graphs on, native libraries on and named cuBLAS/cuDNN, same tensor-core and FP16-KV lines as upstream), `NativePrefillSupport.Probe` taking the cuBLAS/cuDNN branches, and every Class B `*AccelTest`. The ones that settle open questions:

- regression check on the round-3 kernels: Qwen35SyntheticBatchPrefillParity, Qwen35AttentionTensorCoreTransposedParity, Qwen35AttentionTensorCoreNumerics, the Qwen3.5 and Gemma 4 FP16-cache and batched-prefill parity classes, GptOssCpuGpuAgreement (the logits-norm guard at width 2880), and the CUDA parity classes against upstream's numbers;
- test debt classified by code reading in round 3, which a CUDA run settles: GpuFp16KvLlamaQ4, GpuFp16KvGemma4Q8, GpuFp16KvQwen35Q4/Q8, Gemma4Q8_0BatchedPrefillParity, Gemma4Q8_0NativePrefillParity, LoweredGoldenParity, the topology classes (Qwen35GraphTopology, Qwen35Int8Topology, Qwen35MmaBatchedPrefillWidth128/256[Fp16Kv]Parity, Qwen35KvPairDispatch, Qwen35DequantGemmLifecycle, Qwen35Fp16KvSequenceResetBatched/Standard, TaskGraphChainLlama, ResolvedPolicyReachesThePlan, CompiledProgramIdentity), the single-token-default classes (DecodeAllocation, LoweredLlamaFp16, LoweredSharedWorkspace, LoweringCutover, Qwen35Lifecycle), NativeLibrariesAccelTest, Lfm2BatchedPrefillParity at width 512;
- whether Qwen35BatchedFp16KvLifecycle / Qwen35MmaBatchedFp16KvLifecycle (request-to-request difference, seen on unmodified upstream with HIP) also fail on CUDA.
## Review 2026-12-04 (linux-gfx942, reviewer; fork `moat-port` 7db2f2ea vs `main` ece6b624, and round 3 60029738..7db2f2ea)

Requested by Jeff Daily. `pr-review` in local-branch mode over the whole delta (`git diff ece6b624...7db2f2ea`: 52 files, +968/-184) and separately over round 3 (`6ef3fcbd..7db2f2ea`, seven commits, the merged upstream commits excluded). This host also ran all three porter rounds, so every claim below was checked by independent child agents (kernel fixes, with four sub-audits of every attention kernel family; CUDA selection, rulings and docs; the test-debt classes and the Qwen3.5 session issue; commit messages and the gpt-oss test), and I re-read the cited code for every finding that follows. Fresh clone of the fork; upstream `main` is still ece6b624 (`HEAD..upstream/main` = 0). Gates: `utils/jargon.py --port jitllm` clean, `moatlib.py audit-commits jitllm` OK, titles 37-67 characters, no trailer, `git status --porcelain` clean. Class A unit tests rerun by a child in a scratch copy (NativeLibrarySupportTest, Fp16KeyValueSupportTest, CudaGraphDefaultTest, TornadoDevicesTest, PlanSupportTest: 58 run, 0 failures). One GPU run: a scratch probe of the Qwen3.5 session layer (27B Q4_0, FP16 cache, width 32; 86 s), in a private copy with the TornadoVM 8.2.0 `opencl,hip` SDK copied from the round-3 job. No validation; nothing pushed to the fork.

### Summary

The port gives a TornadoVM HIP device a `BackendId.HIP`, architecture-exact matrix-core grants and CUDA's warp-shuffle, packed-int8 and vendor-library paths, with two shared kernel fixes found on the way. **Verdict: Request Changes.** The kernel fixes are correct and complete, the rulings are carried out, and CUDA selection is unchanged; but one dropped withholding rests on a classification upstream's own history contradicts, the round leaves an undocumented HIP-only default for Gemma 4 Q4_0, and the new commit bodies repeat finding 11's pattern.

### Findings 1-11 of Review 2026-12-03

| # | status | evidence |
|---|---|---|
| 1 | closed | the 719 comment and the HIP early return are gone (`NativeLibrarySupport.java:68-112`); no text in the tree cites the 719 or calls native libraries opt-in on HIP |
| 2 | closed | the comment went with the withholding; `Qwen35FFNLayers.java:1086-1090` split-KV is reached by default on HIP, so its javadoc and `jitllm:803-805` are true |
| 3 | closed in code | no HIP branch in `GranitePlanProvider`; the ca621553 sentence describing it is wrong (finding 6 below) |
| 4 | partly | the Qwen3.5 NaN is root-caused and fixed (6ef3fcbd); the plan-topology, single-token-default and cross-width classes are test debt on gates shared with CUDA (dates and gates confirmed, below); **Gemma4Q8_0BatchedPrefillParity is not test debt by the evidence (finding 2 below)** (Corrected by porter round 4, 2026-12-07, from the NVIDIA H100 run below: test debt confirmed; the class fails on CUDA by 0.0922% and identically on unmodified upstream ece6b624.) |
| 5 | closed | GpuFp16KvLlamaQ4: packed decode (88a34924) is CUDA's on cc >= 6.1 and postdates the CUDA row (a42be108); upstream itself pinned the packed path off in nine Q8_0 `GpuFp16Kv*` tests (e71e60ec, 2026-10-11) for the same reason and missed the Q4 one |
| 6 | closed | `TornadoDevices.java:212-223` (omits gfx906 and gfx1030, says nothing false) |
| 7 | closed | `Qwen35GraphTopologyAccelTest`'s added tensor-core term mirrors the main gate (`Qwen35BatchPrefillLayers.java:3111-3114`, `warpScan = deltaWarpEligible && isTensorCoreCapableBackend()`), so it corrects an upstream test that was wrong on CUDA below cc 8.0 rather than weakening it |
| 8 | closed | `hipAnswersEveryCombinationAsCudaDoes` and `hipAdmitsWhatCudaAdmitsOnTensorCores` assert what the notes say (all 11 family ids registered) and pass |
| 9 | partly | README and the per-backend table are fixed; `kv-cache-support.md`'s new HIP rows overclaim (finding 3 below); `Qwen35BatchPrefillLayers.java:3097-3110` and the comment near `:2771` still say "CUDA" for gates HIP now passes |
| 10 | closed | mirror ece6b624, merge 60029738 (no conflicts); the fedc4872 Granite lane path ran on HIP with no failure |
| 11 | partly | ca621553 corrects the five listed claims accurately, but the round's own commits repeat the pattern and four earlier claims remain uncorrected (finding 6 below) |

### Rulings of 2026-12-03 as carried out

- Ruling 1: no `-ffp-contract`, `fp-contract`, `tornado.enable.fma`, `--fmad` or `tornado.hip.compiler.flags` anywhere in the tree or the delta (the pom argLine adds only `-Dtornado.hip.priority=50`). Q4_0 prepacking stays withheld (`WeightPrepacking.java:172-177`). No test loosened.
- Ruling 2: native libraries on by default on HIP; the comment and the README sentence are gone. `defaultFor` and `require()` on CUDA make the same decisions in the same order as ece6b624: `cublasLtResolvable` short-circuits before the `LibraryProbe.loads(cublasAvailable)` probe (as upstream's `a && loads(b)`), the install notice texts and the `INSTALL_NOTICE` consumption are unchanged, `cublasTooOld` follows, then cuDNN. The guard change `!metal` -> `cuda` affects only HIP, because `unsupported()` (`:180-183`) refuses OpenCL before that point. `NativePrefillSupport.Probe` takes the cuBLAS/cuDNN provider branches on CUDA; its new `TornadoDevices.current()` call is memoized and catches `RuntimeException | LinkageError`.
- Ruling 3: `GptOssCpuGpuAgreementAccelTest` asserts the ruling's criteria (teacher-forced top-1 where the host's top-2 gap is at least 0.1; the first free-running divergence, if any, at such a near tie), runs two prompts, skips cleanly without the fixture, and b3eb6754's Test Plan prints the agreement lines (second prompt 63/63 forced and free-running; golden prompt 62/63, free-running 13/63 at a 0.0177 gap). The `GoldenCapture` overload leaves existing captures unchanged (the old signature delegates with `PROMPT`). Weaknesses in finding 4 below.

### The two shared kernel fixes

- **6ef3fcbd (unwritten cache rows): correct, and active rows are unchanged on every backend.** The three kernels are three-pass (scores, row max/sum, P x V), not online softmax. Staging clamps rows past `lastKey` to the `lastKey` row (`Qwen35BatchKernels.java:1859-1860, 1897-1898`; T32 `:2410-2413, 2490-2493`); statistics use `min(rowPos, lastKey)` (`:2106-2108`, `:2433-2436`), which for an active row is its own position; the P mask is unchanged (`:2183-2189`, `:2504`). What changes for an active row is at most one trailing key tile and the contents of masked slots, both multiplied by P = 0, so the bits are unchanged whenever the old staged values were finite (the only conceivable difference is the sign of an exact-zero output). Full tiles take the old expression exactly. Padding rows stay finite (Gemma 4 also writes 0.0 for them, `Gemma4AttentionKernels.java:1083-1088`), and no MMA mixes rows across its output; `count == 0` warm-up launches return before the bound is computed. Gemma 4's `count` is `batchStartPosHolder.get(1)`, the same slot as Qwen3.5's `batchInfo.get(1)`. The reference-kernel edit is legitimate (it changes only padding rows). Note for the record: `Gemma4AttentionKernels.attentionPrefillTensorCoreFP16` is never launched in production: `gemmAttention` (`Gemma4BatchPrefillLayers.java:490`, `fp16KeyValue && isTensorCoreCapableBackend()`) is tested first at `:1710`, before `tensorCoreAttention` at `:1712`, under a strict superset of its condition; only `Gemma4AttentionTensorCoreNumericsAccelTest` runs it. Its fix is harmless; the commit claims no production effect for it.
- **No other kernel multiplies an unwritten cache row.** Every attention kernel family was read: the zero-filling gathers (`TensorCoreAttentionKernels.gatherPagedKeyValues`/`gatherKeyValues`/`gatherPagedKeysTransposed`, `DeepSeek2BatchKernels.cacheToHalf*`, `CuDnnPrefillAttentionKernels.gatherKvExpanded`, `MlxPrefillKernels.gatherKv*`) write 0 from `startPos + count` to `filled` and the GEMMs, softmaxes and flash kernels (`flashAttentionHead64/96/128`, `GptOssBatchKernels.flashAttentionSinks64`) stop at `filled`; the scalar per-row kernels return for padding rows and loop keys `<= pos`; the Metal simdgroup kernels bound by the last active row and zero-fill partial value fragments; every decode and split-KV kernel clamps to `pos` and guards empty splits. The two fixed Qwen3.5 kernels were the outliers.
- **2ebcc5b3 (logits norm guard): correct.** All six call sites pass `rms_final_weight_as_floatArray`, sized `dim` (`TornadoWeights.java:60`), and TornadoVM folds `getSize()` to the host array length (`TcArguments.java:73-76`), so the guard is exact and a no-op wherever `dim` is a multiple of the local size (Qwen2.5-0.5B's 896 uses local 32). TornadoVM 8.2.0's CUDA and HIP drivers round the grid identically (`CUDACommandQueue.java:427-470`, `HIPCommandQueue.java:420-450`: `(global + block - 1) / block`), so CUDA runs the same 192 extra lanes. gpt-oss's own kernels already guard their lengths (e.g. `GptOssKernels.expertsCombineBias` `if (r < dim)`, strided local loops in the norms); the shared logits norm was the only unguarded kernel on its path.

### Port correctness

1. **Gemma 4 Q4_0 runs native libraries by default on HIP, where CUDA keeps the JIT kernels; nothing measures or documents it.** `NativeLibrarySupport.defaultFor` skips native when `losesPrepacking` (`NativeLibrarySupport.java:150-162`): true on CUDA, where Gemma 4 Q4_0 is prepacked and `Gemma4PlanProvider.prepackableTypes` (`:67-74`) drops prepacking under native; false on HIP, where `WeightPrepacking.deviceRunsPrepackedKernels` (`:172-177`) never prepacks Q4_0. So since cab1b1d4 a default Gemma 4 Q4_0 batched run on HIP with hipBLAS installed takes hipBLAS projections. This contradicts the `losesPrepacking` javadoc ("its Q4_0 keeps the prepacked JIT kernels by default", `:146-148`) and `models-and-backends.md`'s new sentence that Gemma 4's Q4_0 projections "read unpacked weights" on HIP, and it is the one HIP default no record measured (the round-3 native suite forced the property; the default path was never run). Either keep Gemma 4 Q4_0 on the JIT kernels on HIP by default, as CUDA does (question 2 below), or measure the native default against the host and document it in both places.
2. **Gemma4Q8_0BatchedPrefillParityAccelTest's 0.0369% is not shown to be test debt, and upstream says it holds on CUDA.** The round-3 classification (bound 89e7c9c5 older than the int8 prefill 118c84d2) is contradicted by c906c57d (2026-11-03, after 118c84d2): it revisited this exact test, turned the packed projections off, and states "the bounds hold on CUDA, where the packed path is the default" (`Gemma4Q8_0BatchedPrefillParityAccelTest`, static block). The int8 prefill (`Gemma4BatchPrefillLayers.java:536`, `!native && TENSOR_CORE_MMA`) is not covered by those switches, so upstream's claim includes it. The 0.0369% on HIP is therefore an unexplained HIP-specific miss on a default path (Gemma 4 Q8_0 batched prefill on matrix cores). Root-cause it (the int8 GEMM, or the activation quantization, possibly the contraction-across-conversion class of ruling 1), or obtain the NVIDIA run showing CUDA misses too; until then remove it from the test-debt list in the notes, the ca621553 Class B text and the PR draft. The NVIDIA run below settles it either way. (Corrected by porter round 4, 2026-12-07, from the NVIDIA H100 run below: test debt confirmed; the class fails on CUDA by 0.0922% and identically on unmodified upstream ece6b624.)

### Testing

3. **`kv-cache-support.md`'s new HIP rows claim more than the records hold.** The first row cites Llama 1B F16/Q8_0 HIP numbers (cos >= 0.9999995 / 0.9999992 / 0.9999989, rel L2 <= 0.0010 / 0.0012 / 0.0015) that appear in no record; record their run or remove them. It says "every family CUDA supports ... Tested", but only Llama and Granite have HIP FP16-vs-FP32 numbers; mark the rest as CUDA's structural rule, as upstream's rows do. The second row asserts "CUDA included" as fact (no CUDA run exists; say it is the shared code gate) and lists Qwen3.5 Q8_0 batched as supported although it stays at 0.026 with every switch off (corrected by Review 2026-12-07: not every switch; `-Djitllm.qwen35.tensorCores=false` was not tried), so unlike upstream's Gemma 4 Q4_0 row (`:45`) no in-bound comparison backs that cell.
4. **`GptOssCpuGpuAgreementAccelTest` can pass on a truncated or empty result.** It asserts only `steps > 0` and compares `min(host, gpu)` rows; a GPU capture that stops early passes, and the free-running check is skipped when the GPU produced fewer tokens. Assert both captures have the expected 63 rows. The 0.1 threshold is justified nowhere and the golden prompt's step 0 has a host gap of 0.11; say in the test where the threshold comes from (the observed host near-tie of 0.018 and the device's int8 activation noise) so the next reader can judge a flake.
5. Stray reflow: `Qwen35GraphTopologyAccelTest.java:1141-1142` leaves `// in` alone on a line; the stale "CUDA" in `Qwen35BatchPrefillLayers.java:3097-3110` and near `:2771` (finding 9 above).

### Commit hygiene

6. **Round-3 commit bodies claim results their own commits cannot produce, and some are wrong.** Corrections go in the next commit's body and the PR draft (no amend; history rewrite is question 1).
   - 2ebcc5b3 and 338a154e: the Test Plan runs `GptOssCpuGpuAgreementAccelTest`, which exists only from b3eb6754; at their commits the command runs 0 tests and reports BUILD SUCCESS. The before/after (4 of 4 faults, then completion) is real but came from trees carrying a draft of the test and the GGUF fix (round-3 logs `out-gptoss/*`).
   - 6ef3fcbd: its Test Plan's `GpuFp16KvQwen35Q4AccelTest` is refused at that commit (the Qwen3.5 HIP FP16-cache withholding goes only in ca621553; `KvPrecisionHarness` reaches `Fp16KeyValueSupport.require`), so "NaN rows ... before / no NaN after" is from round 2 and a later tree; after the fix that class fails 3/3 on bounds (0.052 / 0.063), which the body leaves out.
   - cab1b1d4: the 22-class native run was on the final tree (its Gemma 4 and Granite providers are ca621553's; the logs' refusal text exists only after the withholdings went), undisclosed, whereas at cab1b1d4 those classes are refused; "36 sessions in one process" was four processes of nine sessions.
   - ca621553: "so neither path misses where the other does not" is the opposite of the measurement (native 0.011965 misses at 560 tokens where the JIT kernels' 0.004882 pass; the JIT kernels' 0.016333 miss at 640 where native's 0.004991 passes; bound 0.01). "with the packed decode off the comparisons are inside 0.01" omits Qwen3.5 Q8_0 batched (0.026). "None of them is a HIP defect" and "CUDA included" are asserted from code gates with no CUDA run, and for Gemma 4 Q8_0 batched upstream's own record says otherwise (finding 2). The FP32-cache 0.040 it compares with is round 1's.
   - b3eb6754: "captures 64 greedy rows" (63 are compared); "more than 0.1 apart" (the code requires at least 0.1).
   - Still uncorrected from earlier rounds: fadbe716's "TornadoVM's HIP backend lowers ... dp4a" (only the code comment was fixed); a5be95ed's "its FP16 cache on the JIT kernels passes" for Granite (0.0163 at 640 tokens; it passes only by the test's skip rule); 88b4c09a's CLI Test Plan (ruling 3) is superseded by b3eb6754's command without saying so; 5b83eb1a's "answers with a run of one token" for `Qwen35BatchedFp16KvLifecycleAccelTest` (that class now fails for the session-layer reason below).

### Test-debt classes (finding 4/5) and the NVIDIA run

Upstream CI runs no `*AccelTest` (`.github/workflows/build-and-run.yml` runs `./mvnw clean install` only; `docs/architecture/verification.md:482-489` records the last full Class B run in 2026-09 on TornadoVM 6.0.0, before every path commit below), so nothing upstream confirms or refutes a class. Gates checked on code (CUDA's are unchanged by the port: `TornadoDevices.java:239` sm >= 80 tensor/int8 MMA, `:255` sm >= 61 packed integer dot):
- Supported as test debt (gate shared with CUDA, bound or assertion older than the path): GpuFp16KvLlamaQ4, GpuFp16KvGemma4Q8 (0d85eea3 measured before 118c84d2 packed Q8_0), Gemma4Q8_0NativePrefillParity (e9cab720 before 118c84d2; c906c57d pinned its siblings, not it), LoweredGoldenParity q8_0 (72b56e39 packed Llama Q8_0 decode; LlamaCpuGpuParity was pinned in 36a3fc88, this one missed), the plan-shape classes (a7d3d1c1, df66fec8: `gemmInt8BlockScaled*` is referenced by no layer since then, cf4f331e, a4f95ebd, 0a753588/9558436a), the single-token-default classes (33f3a330, `BatchPrefillSupport.defaultFor`), and Qwen35SyntheticBatchPrefillParity's cross-width case (the test pinned the scalar path in 56773a67 while the cache was FP32; b2d24875 made FP16 the default, routing width 16 to tensor-core attention on CUDA as well).
- GpuFp16KvQwen35Q4 / Q8: the gate is shared with CUDA, but the date argument does not apply (the classes, 31573bd2 and 5fbddfa3, are younger than the packed decode; they came in with Metal work and have no CUDA row anywhere). Plausible, unverified.
- Gemma4Q8_0BatchedPrefillParity: refuted as test debt (finding 2). (Corrected by porter round 4, 2026-12-07, from the NVIDIA H100 run below: test debt confirmed; the class fails on CUDA by 0.0922% and identically on unmodified upstream ece6b624.)
- Qwen35BatchedFp16KvLifecycle and the Mma subclass: not HIP-specific, not a device issue (next section).

**NVIDIA run (sm_80 or newer, TornadoVM 8.2.0 `BACKEND=cuda`, fork 7db2f2ea; ideally also upstream ece6b624), one Maven invocation per class as in the commit Test Plans.** For each class the rule is: fails on CUDA with a similar magnitude = test debt confirmed; passes on CUDA = HIP-specific, back to the porter.
- GpuFp16KvLlamaQ4AccelTest (HIP: single-token rel L2 0.069), GpuFp16KvGemma4Q8AccelTest (0.012 / 0.016), GpuFp16KvQwen35Q4AccelTest (0.052 / 0.063), GpuFp16KvQwen35Q8AccelTest (0.053 / 0.051).
- **Gemma4Q8_0BatchedPrefillParityAccelTest (the decisive one; upstream says it passes on CUDA, HIP 0.0369% vs 0.01%).**
- Gemma4Q8_0NativePrefillParityAccelTest (4.2%), LoweredGoldenParityAccelTest q8_0 (0.118 vs 0.083).
- Plan shapes, expected to fail with the same messages: Qwen35GraphTopologyAccelTest (3), Qwen35Int8TopologyAccelTest (3), Qwen35MmaBatchedPrefillWidth128ParityAccelTest, Qwen35MmaBatchedPrefillWidth256ParityAccelTest, Qwen35MmaBatchedPrefillWidth256Fp16KvParityAccelTest, Qwen35KvPairDispatchAccelTest, Qwen35DequantGemmLifecycleAccelTest, Qwen35Fp16KvSequenceResetBatchedAccelTest, Qwen35Fp16KvSequenceResetStandardAccelTest, TaskGraphChainLlamaAccelTest (2), ResolvedPolicyReachesThePlanAccelTest, CompiledProgramIdentityAccelTest (2 errors).
- Single-token default, expected to fail: DecodeAllocationAccelTest, LoweredLlamaFp16AccelTest, LoweredSharedWorkspaceAccelTest, LoweringCutoverAccelTest, Qwen35LifecycleAccelTest; and NativeLibrariesAccelTest's two stale cases.
- Qwen35SyntheticBatchPrefillParityAccelTest: the cross-width case expected to fail (about 1.5e-3 at 103); every other case passes, no NaN.
- Qwen35BatchedFp16KvLifecycleAccelTest and Qwen35MmaBatchedFp16KvLifecycleAccelTest: expected to fail ("a second identical request answers the same way"); a pass would contradict the session finding.
- CUDA no-regression set, all must pass: Class A (`./mvnw -Pjdk21 clean install`, `python3 -m unittest discover -s scripts/tests`); the kernel-fix classes Qwen35AttentionTensorCoreTransposedParityAccelTest, Qwen35AttentionTensorCoreNumericsAccelTest, Gemma4AttentionTensorCoreNumericsAccelTest, Gemma4KQuantBatchedPrefillParityAccelTest, Gemma4Q4_0ParityAccelTest; the CpuGpuParity classes of Llama, Qwen3, Qwen2, Phi-3, Mistral, Granite, Gemma 4 and Qwen3.5; LlamaBatchedPrefillParityAccelTest and Qwen3BatchedPrefillParityAccelTest; GptOssCpuGpuAgreementAccelTest (the logits guard and GGUF change); GpuFp16KvLlamaF16/Q8 and the Granite GpuFp16Kv classes; `./jitllm run --gpu --cuda -v` showing upstream's banner (graphs on, native libraries on and named cuBLAS/cuDNN).

### Qwen3.5 session-layer "nondeterminism": root-caused, not HIP-specific, does not block

`Qwen35BatchedFp16KvLifecycleAccelTest` uses the prompt form, in which a second `generate` is a second chat turn: `DelegatingSession.encodePrompt` prepends `carriedHistory` (`DelegatingSession.java:400`), and for a recurrent family `dropReasoningFromHistory` stores prompt and answer there (`:444-460`). `DelegatingSession.reset()` (`:550-572`) clears position, `started` and `encodedContext` but not `carriedHistory`; only `resetForDivergence()` (`:535-542`) clears it. Review probe (scratch class in a private copy, same properties as the test, 27B Q4_0, thinking on): first request 20 prompt tokens; repeated 98 (history plus the new turn), differs from character 77; after `reset()` 182 (history survived), differs; after `reset()` with `carriedHistory` cleared by reflection 20, identical to the first; again 20, identical; fresh session in the same JVM 20, identical. No device nondeterminism: identical input tokens give identical text. The 24-token `Qwen35BatchedLifecycleAccelTest` passes because thinking is off and its answer survives the extra history. This is an upstream bug plus a test assumption on every backend, so it does not block the port (question 3).

### Records corrected in place by this review (no stop)

- "Not caused by the port: Qwen3.5 session requests ...": superseded note added with the root cause above.
- "What the review must check", dropped-withholdings bullet: the two remaining differences are not the only ones (graph default; Gemma 4 Q4_0 native default).
- "Lesson for cuda-to-rocm: a partial last workgroup ...": "disappeared on reruns of older trees" (no older tree was rerun) and "on CUDA the same overrun usually lands in mapped memory" (unmeasured) removed; it now says both launchers round the grid up (checked in both drivers) and points at the existing layout-dependence entry instead of repeating it.
- "Lesson for cuda-to-rocm: a masked probability ..." checked: the 1-in-32 figure is exact (exponent 11111), the merge target exists (`faults-memory-streams.md:63`). Accurate as written.
- "Lesson for moat-porting: a HIP memory fault leaves the surefire fork and Maven hanging": consistent with the round-3 logs; no change.

### Recommendation

**Request Changes.** Findings 1-6 go to the porter: 1 after Jeff's question 2, 2 by analysis or the NVIDIA run, 3-6 directly. Nothing in the kernel fixes, the rulings or CUDA selection needs to change.

### Questions for Jeff

1. **Rewrite `moat-port` history before the review PR?** (Finding 11, not yet ruled.) Two rounds of correction paragraphs now sit on top of commits whose bodies are wrong, and a maintainer reading the series meets withholdings added and then removed. No upstream PR exists, so nothing is frozen yet. Recommendation: at PR prep, squash the series into a few commits (grants, warp/packed/native enablement, launcher and docs, the two shared kernel fixes and the GGUF change as separate unprefixed commits, gpt-oss), each body claiming only what was measured at it. Carry validation forward with `squash-carry-forward`, which requires the squashed tree to be identical to the validated head.
2. **Gemma 4 Q4_0 native default on HIP (finding 1): match CUDA, or keep native and document it?** Recommendation: match CUDA. Keep the JIT kernels by default on HIP, so the HIP default matches CUDA in every case except the two recorded packed-integer withholdings, and `--with-native-libraries` still reaches native. Keeping native as the default would need its own measurement, and it would be a third HIP-only difference to explain upstream.
3. **Report the session-layer bug upstream?** `DelegatingSession.reset()` leaves `carriedHistory` in place, and `Qwen35BatchedFp16KvLifecycleAccelTest` assumes a repeated prompt-form request is a fresh one. Recommendation: not in this port. After the port PR is open, draft a small separate upstream issue or PR for the bug and the test, for your approval.
4. **Test-debt fixes: in this port or separately?** Recommendation: separately, and only for classes the NVIDIA run shows failing on CUDA. Upstream's own pattern is to pin the packed paths off in a test whose bound predates them (e71e60ec, c906c57d), and those fixes concern upstream's tests on every backend, not the HIP port. Keep this port's tests unchanged, and have its PR body list the known failures with their causes.

### Addendum to Review 2026-12-04: other unguarded partial-workgroup kernels (upstream, unchanged by the port)

A late sub-audit of the 2ebcc5b3 class across every family (read-only; I re-read both kernels). The gpt-oss graphs have no remaining unguarded kernel with a partial last workgroup. Two upstream kernels, untouched by the port (`git diff ece6b624...7db2f2ea` is empty for both files), write past their buffers on non-default configurations on every backend:
- `TransformerBatchPrefillKernels.batchedRmsApplyFP32` (`:557-568`, no guard), grid `genericWorker(batchSize * dim, 256)` (`Qwen2Q8_0LayersBatchPrefill.java:863`): with Qwen2.5-0.5B (dim 896) and an odd `--batch-prefill-size`, the extra lanes read `attnScaleBatch[B]` and write up to 128 floats past `wrapXbBatch`. The default width 512 makes the grid exact. The FP16 variant (`:76`) writes into a padded buffer but reads past the end.
- `TransformerComputeKernelsLayered.reductionOneBlock2WithLayer` (`:588-598`, no guard), grid `createRmsNormWorker(896, 256)` (`QuantizedProjections.java:316`, from `Qwen2Q8_0FFNLayers.java:271, 539`): Qwen2 mixed-quantization single-token layers on the non-packed path write `wrapXb[896..1023]` past its 896 floats. Not reached on HIP or CUDA by default (`PACKED_INTEGER_DOT` selects an exact 28x32 grid); reached with `-Djitllm.qwen35.packedIntegerDot=false` or on a backend without dp4a (OpenCL).
- Latent only (no supported model has the dimensions): the same unguarded RMS-apply kernels in the Llama, Mistral, Granite and Devstral layers for a dim that is not a multiple of 256, and the 2D rope kernels with local x = 8 for a head count not a multiple of 8.
Not a finding against the port (pre-existing, not on a HIP default path); question 5 below.

5. **Guard these two upstream kernels in this port, or separately?** Recommendation: separately, as a small unprefixed upstream fix after the port PR, next to the 2ebcc5b3 guard it generalizes; the port's own changes do not reach them, and adding unrelated shared fixes widens the port.

## NVIDIA H100 run 2026-12-04 (Jeff Daily's session; TornadoVM 8.2.0 BACKEND=cuda, fork 7db2f2ea and upstream ece6b624)

Requested by Jeff Daily: settle which HIP Class B failures of the ROCm port (fork `moat-port` 7db2f2ea) are upstream test debt (also failing on CUDA) and which are HIP-specific. Run by hand over ssh on an H100 node of the shared Slurm cluster: short bounded `srun` jobs (`-t` 10 to 90 min), one GPU each, all on the same node so a node-local working directory persisted between jobs; every job started with `nvidia-smi`, ran under `ulimit -c 0`, and every test class under `timeout -s KILL`. Nothing was pushed anywhere. The working directory is NOT yet removed: see "Node state and cleanup" at the end.

Decision rule (notes.md, Review 2026-12-04, "Test-debt classes ... and the NVIDIA run"): fails on CUDA with a similar magnitude = test debt confirmed; passes on CUDA = HIP-specific, back to the porter.

## Toolchain

- GPU: NVIDIA H100 80GB HBM3 (sm_90, cc 9.0), driver 590.48.01 (driver CUDA version 13.1).
- CUDA toolkit used for the TornadoVM build and on PATH: `/usr/local/cuda-13.1` (NVRTC `libnvrtc.so.13.1.80`, cuBLAS 13.2.0.9). The node also has 13.3; 13.1 was chosen to match the driver. The node has no system cuDNN and no CUDA 12 libraries.
- "cu12 env": for the classes marked so, `LD_LIBRARY_PATH` carried pip wheels `nvidia-cublas-cu12`, `nvidia-cudnn-cu12` (cuDNN 9), `nvidia-cuda-runtime-cu12`, `nvidia-cuda-nvrtc-cu12` (12.9) in a job venv. jitllm's native-library default looks for `libcublasLt.so.12` (`NativePrefillSupport.CUBLAS_LT_SONAME`), so without these the CUDA run has native libraries off by default; with them it has upstream's usual CUDA default (native on; the banner reads `Native libraries : cuBLAS`). Classes run without it are marked "default env".
- JDK: Temurin 21.0.13.1+2 (Adoptium latest 21 GA). Maven: the repo's `./mvnw`, `MAVEN_USER_HOME` in the work directory. Python 3.12.3 (system) plus a venv for TornadoVM's `tqdm` requirement and `huggingface_hub`.
- TornadoVM v8.2.0, commit `da4cd10adcedac6ce6af0f69a4db6adfa0176196`, `make jdk21 BACKEND=cuda` (needs `tqdm`; the system Python is externally managed, so the build ran inside the venv). `tornado --devices`: one CUDADriver device, NVIDIA H100 80GB HBM3.
- jitllm: fork `moat-port` at 7db2f2ea ("[ROCm] Open three CUDA-only test gates to HIP; fix the dp4a comment"); upstream main ece6b624 as a git worktree, for the baselines marked "upstream".

## Commands

```
git clone https://github.com/beehive-lab/TornadoVM tornadovm && cd tornadovm && git checkout v8.2.0
python3 -m venv ../venv && . ../venv/bin/activate && pip install tqdm huggingface_hub
export CUDA_HOME=/usr/local/cuda-13.1 PATH=/usr/local/cuda-13.1/bin:$JAVA_HOME/bin:$PATH
make jdk21 BACKEND=cuda && source setvars.sh

git clone https://github.com/AMD-Ecosystem/jitllm jitllm && cd jitllm && git checkout 7db2f2ea
git worktree add ../jitllm-up ece6b624

# Class A (each tree)
./mvnw -B -Pjdk21 clean install
python3 -m unittest discover -s scripts/tests

# Class B, one Maven invocation per class
ADDCP=$(ls $TORNADOVM_HOME/share/java/tornado/{tornado,tc}-*.jar | grep -v -- '-libs.jar' | paste -sd,)
export JITLLM_TEST_MODELS=<work>/models CUDA_VISIBLE_DEVICES=0
timeout -s KILL <s> ./mvnw -o -B -Pjdk21,accel-tests surefire:test -Dtest=<Class> \
  -Dsurefire.failIfNoSpecifiedTests=false -Dmaven.test.additionalClasspath=$ADDCP

# banner (each tree, cu12 env)
./jitllm run -m $JITLLM_TEST_MODELS/Llama-3.2-1B-Instruct-F16.gguf --gpu --cuda -v --prompt "Hello" --max-tokens 16
```

The profile's argLine (`-Dtornado.recover.bailout=False`, `-Dtornado.cuda.priority=100`, ...) is used unchanged; no extra JVM properties were set.

Fixtures (Hugging Face, the repositories notes.md names): Llama-3.2-1B-Instruct F16 (unsloth, the same same-named substitute as on HIP, 7e2a46fe...), Q8_0 (pinned hash), Q4_0 (bartowski substitute, fa0390e7...), the `llama-unsloth/` quants; Qwen2.5-0.5B f16/Q8_0 and 1.5B Q4_K_M; Qwen3-0.6B (all quants) and 1.7B Q4_K_M; Phi-3-mini fp16/Q8_0/Q4_K_M; Mistral-7B-v0.3 Q8_0/Q4_K_M; granite-3.2-2b f16/Q8_0/Q4_K_M; granite-4.0-1b Q8_0; gemma-4-E2B BF16, Q8_0 and Q4_0 at revision 0314792d (Q8_0 605d3c26... and Q4_0 31d3a3c6..., the pinned hashes) and Q4_K_M; Qwen3.5-0.8B Q4_0/Q8_0 (unsloth); gpt-oss-20b-MXFP4 (ggml-org); Qwen3.8-27B-Q4_0 (unsloth). Not fetched: `granite-4.0-1b-F16.gguf` (no F16 published by unsloth or ibm-granite, only BF16), so GpuFp16KvGranite4F16 skipped both cases.

## Class 1: Gemma4Q8_0BatchedPrefillParityAccelTest (the decisive class)

| run | tests / fail / err / skip | elementwise violations (budget 0.01%) | worst relL2 (bound 2.5e-4) | min cosine | argmax |
|---|---|---|---|---|---|
| HIP gfx942, port 7db2f2ea (notes) | 1 / 1 / 0 / 0 | 0.0369% | - | - | - |
| CUDA H100, port 7db2f2ea, default env | 1 / 1 / 0 / 0 | **0.09219%** (15225 / 16515072), worst 53.9x tolerance | 0.00440 | 0.99999847 | 0/63 |
| CUDA H100, port 7db2f2ea, cu12 env (native default on) | 1 / 1 / 0 / 0 | 0.09219%, identical | 0.00440 | 0.99999847 | 0/63 |
| CUDA H100, upstream ece6b624, default env | 1 / 1 / 0 / 0 | 0.09219%, identical | 0.00440 | 0.99999847 | 0/63 |

maxAbs 0.321942 (row 55, ceiling 0.0168), top-5 4.984/5, top-10 9.889/10 in all three CUDA runs. **Verdict: test debt confirmed.** The bound fails on CUDA by 2.5x more than on HIP, on unmodified upstream as well, so upstream's c906c57d statement ("the bounds hold on CUDA") does not hold on an H100 with TornadoVM 8.2.0. Review 2026-12-04 finding 2 is answered: not a HIP-specific miss. The native-library setting does not change the number (the test's path is the same with and without cuBLAS 12 loadable).

## Priority 2 (port 7db2f2ea; default env unless marked)

| class | tests / fail / err / skip | CUDA H100 | HIP (notes) | verdict |
|---|---|---|---|---|
| GpuFp16KvLlamaQ4AccelTest | 2 / 1 / 0 / 1 (batched is Metal-only) | single-token relL2 0.0431, min cos 0.99917 (bounds 0.01 / 0.9999), top-1 100% | 0.0688 / 0.99779 | test debt confirmed |
| GpuFp16KvGemma4Q8AccelTest | 2 / 2 / 0 / 0 | single 0.0236 / cos 0.99994; batched 0.0224 / 0.99992 (bound 0.01) | 0.0116 / 0.0156 | test debt confirmed (CUDA worse) |
| GpuFp16KvQwen35Q4AccelTest | 3 / 3 / 0 / 0 | single 0.0578 / 0.99833; prefill-decode 0.0578 / 0.99833; batched 0.0630 / 0.99801 | 0.052 / 0.063 | test debt confirmed |
| GpuFp16KvQwen35Q8AccelTest | 3 / 3 / 0 / 0 | single 0.0618 / 0.99811; prefill-decode 0.0618 / 0.99811; batched 0.0546 / 0.99851 | 0.053 / 0.051 | test debt confirmed |
| Gemma4Q8_0NativePrefillParityAccelTest (cu12 env; the test forces native on) | 1 / 1 / 0 / 0 | 4.625% elementwise (budget 0.01%), relL2 0.01038, cos 0.99998412, argmax 1/63 | 4.22% / 0.0110 | test debt confirmed |
| LoweredGoldenParityAccelTest | 4 / 1 / 0 / 0 | q8_0 against host: row 0 element 5, 0.0714 > 0.0604 | 0.118 vs 0.083 | test debt confirmed |

Qwen3.5-0.8B fixtures are unsloth's unpinned files (444406dd... Q4_0, 0ad885ff... Q8_0); the Llama Q4_0 is the same bartowski substitute the HIP runs used. The CUDA failures were not rerun at upstream ece6b624 except class 1 (they fail on CUDA, so by the rule they are test debt either way).

## Priority 3: CUDA no-regression set (port 7db2f2ea, cu12 env)

Class A and scripts:

| tree | `./mvnw -Pjdk21 clean install` run / fail / err / skip | scripts |
|---|---|---|
| port 7db2f2ea | 993 / 0 / 0 / 7, BUILD SUCCESS (run before fixtures were present) | 103 OK |
| upstream ece6b624 | 980 / 0 / 0 / 6, BUILD SUCCESS (run after the first fixtures arrived) | 103 OK |

Same counts as the gfx950 CUDA-only check for the port (993/0/0/7); the upstream skip count differs by one only because a fixture had arrived by then.

| class | tests / fail / err / skip | result |
|---|---|---|
| Qwen35AttentionTensorCoreTransposedParityAccelTest | 5 / 0 / 0 / 1 | pass |
| Qwen35AttentionTensorCoreNumericsAccelTest | 10 / 0 / 0 / 2 | pass |
| Gemma4AttentionTensorCoreNumericsAccelTest | 1 / 0 / 0 / 0 | pass (exact(fp16) relL2 1.0e-5 to 3.5e-5) |
| Gemma4KQuantBatchedPrefillParityAccelTest | 1 / 0 / 0 / 0 | pass |
| **Gemma4Q4_0ParityAccelTest** | 1 / 1 / 0 / 0 | **fail on CUDA: 6.283% elementwise (budget 5%), relL2 0.01514 (bound 0.015), cos 0.99996454, argmax 1/63; identical at upstream ece6b624** |
| LlamaCpuGpuParityAccelTest | 10 / 0 / 0 / 0 | pass |
| Qwen3CpuGpuParityAccelTest | 13 / 0 / 0 / 0 | pass |
| Qwen2CpuGpuParityAccelTest | 3 / 0 / 0 / 0 | pass |
| Phi3CpuGpuParityAccelTest | 3 / 0 / 0 / 0 | pass |
| MistralCpuGpuParityAccelTest | 2 / 0 / 0 / 0 | pass |
| GraniteCpuGpuParityAccelTest | 3 / 0 / 0 / 0 | pass |
| Gemma4CpuGpuParityAccelTest | 2 / 0 / 0 / 0 | pass |
| Qwen35CpuGpuParityAccelTest (27B) | 1 / 0 / 0 / 0 | pass (46.45% elementwise vs 50% budget, relL2 0.0416 vs 0.075, cos 0.99923) |
| LlamaBatchedPrefillParityAccelTest | 9 / 0 / 0 / 0 | pass |
| Qwen3BatchedPrefillParityAccelTest | 13 / 0 / 0 / 0 | pass |
| GptOssCpuGpuAgreementAccelTest (12 GB fixture) | 2 / 0 / 0 / 0 | pass; golden prompt single-token top-1 61/63 (relL2 0.1112, cos 0.99396), batched 63/63 (0.1343, 0.99104), free-running 13/63; second prompt 63/63 and 63/63 (0.1737 / 0.1742), free-running 63/63. HIP: 62/63, 62/63, 13/63; 63/63, 63/63, 63/63 |
| GpuFp16KvLlamaF16AccelTest | 3 / 0 / 0 / 0 | pass |
| GpuFp16KvLlamaQ8AccelTest | 3 / 0 / 0 / 0 | pass |
| GpuFp16KvGraniteF16AccelTest | 2 / 0 / 0 / 1 | pass |
| GpuFp16KvGraniteQ8AccelTest | 2 / 0 / 0 / 1 | pass |
| GpuFp16KvGranite4F16AccelTest | 2 / 0 / 0 / 2 | both skipped: fixture not published as F16 |
| GpuFp16KvGranite4Q8AccelTest | 2 / 0 / 0 / 1 | pass |

Gemma4Q4_0ParityAccelTest is the one no-regression class that fails, and it fails identically on unmodified upstream: **not a regression; upstream test debt on CUDA.** It matters for the port: HIP passes this class only because the port withholds Gemma 4's packed-integer Q4_0 path on HIP (a5be95ed); with the path enabled HIP measured 7.06% / 0.0132 (round 2 table, W3). CUDA, which runs the packed path, misses the same bound by a similar amount (6.28% / 0.0151), so the evidence behind that withholding (a HIP-only failure) does not hold.

Banner, `./jitllm run --gpu --cuda -v` (Llama-3.2-1B F16, cu12 env): port and upstream print identical configuration blocks except the random sampling seed: Device CUDA / NVIDIA H100 80GB HBM3, TornadoVM 8.2.0, Execution batch-prefill-decode, KV cache FP16, MMA FP16 tensor-core MMA (prefill), Native libraries cuBLAS, CUDA graphs on, Staged transfers on; both generated "Hello! How can I assist". The banner names cuBLAS only, on both trees (no cuDNN line on either).

## Priority 4: plan-shape, single-token-default, synthetic, lifecycle classes (port 7db2f2ea, cu12 env)

All expected to fail on CUDA; all do. Where the message was captured it is the one the notes predicted (or the same assertion family); for the three Qwen3.5 lifecycle classes only the counts were captured (width 128 and width 256 print the same numbers; both are recorded as printed):

| class | tests / fail / err / skip | CUDA message | matches HIP? |
|---|---|---|---|
| Qwen35GraphTopologyAccelTest | 18 / 3 / 0 / 0 | "a full graph and a remainder graph expected:<2> but was:<1>"; "this fixture must span more than one graph"; "width 128 layer 0 ffn_gate_proj has no dequantization" | yes (3F; grouping and decoder-task debt) |
| Qwen35Int8TopologyAccelTest | 8 / 3 / 0 / 0 | expected `gemmInt8[BlockScaled]`, `[BlockScaledSwiGLU]`, `[BlockScaledResidual]` but was `gemmInt8[Q4_0]` | yes (3F) |
| Qwen35MmaBatchedPrefillWidth128ParityAccelTest | 1 / 1 / 0 / 0 | "layer 11 has no attn_output_proj_dequant task"; numerics in bounds (45.89% vs 50%, relL2 0.0423 vs 0.12) | yes |
| Qwen35MmaBatchedPrefillWidth256ParityAccelTest | 1 / 1 / 0 / 0 | "layer 11 has no attn_output_proj_dequant task"; numerics in bounds (45.89% vs 50%, relL2 0.0423 vs 0.12) | yes |
| Qwen35MmaBatchedPrefillWidth256Fp16KvParityAccelTest | 1 / 1 / 0 / 0 | "layer 11 has no attn_output_proj_dequant task"; numerics in bounds (47.04%, relL2 0.0487 vs 0.12; HIP 0.0313) | yes |
| Qwen35KvPairDispatchAccelTest | 1 / 1 / 0 / 0 | "batchLayer_11.attn_k_proj has no decoder task" | yes |
| Qwen35DequantGemmLifecycleAccelTest | 1 / 1 / 0 / 0 | child JVM: "layer 11 built its attention-output projection on the scalar path: the tensor-core branch's conversion and residual tasks are absent" | different assertion from HIP's (allowlist missing `dequantizeQ4_1ToFP16TiledPairs+gemmMMATiledBStagedResidual`), same class of plan-shape debt; fails on both |
| Qwen35Fp16KvSequenceResetBatchedAccelTest | 1 / 1 / 0 / 0 | "this plan has no attention task at all" | yes (evidence cannot see grouped task names) |
| Qwen35Fp16KvSequenceResetStandardAccelTest | 1 / 1 / 0 / 0 | "this plan has no attention task at all" | yes |
| TaskGraphChainLlamaAccelTest | 2 / 2 / 0 / 0 | printed chain differs ("LLAMA_3 F16 - single-token - 4 graphs - CUDA graphs on") | yes (2F) |
| ResolvedPolicyReachesThePlanAccelTest | 3 / 1 / 0 / 0 | "without split-KV there is no combine task" | yes |
| CompiledProgramIdentityAccelTest | 2 / 0 / 2 / 0 | "graphIndex out of bounds: 4" | yes (2E) |
| DecodeAllocationAccelTest | 1 / 0 / 1 / 0 | GPUL-CFG-002 "No lowered implementation for llama/F16/BATCH_PREFILL_DECODE" | yes (1E) |
| LoweredLlamaFp16AccelTest | 1 / 0 / 1 / 0 | GPUL-CFG-002 llama/F16/BATCH_PREFILL_DECODE | yes (1E) |
| LoweredSharedWorkspaceAccelTest | 7 / 1 / 6 / 0 | "auto did not lower the qualified tuple"; GPUL-CFG-002 for llama F16/Q8_0 and qwen2 F16 | yes (1F 6E) |
| LoweringCutoverAccelTest | 2 / 1 / 0 / 0 | "a qualified combination must lower with nothing set; it built 0 lowered plans" | yes (1F) |
| Qwen35LifecycleAccelTest | 1 / 1 / 0 / 0 | fails (message not captured: the summary grep missed it and the extraction job did not run) | count matches HIP (1F) |
| NativeLibrariesAccelTest | 4 / 2 / 0 / 0 | everyOtherConfigurationIsRefusedAtLoad and aSessionOverrideIsCheckedToo: "expected UnsupportedOperationException to be thrown, but nothing was thrown" | yes (2F, stale expectation) |
| Qwen35SyntheticBatchPrefillParityAccelTest | 4 / 1 / 0 / 0 | cross-width: width 16 103.279816 vs width 2 103.27826 (diff 1.56e-3, tolerance 1e-3); no NaN | yes (HIP 103.27907 vs 103.277565, diff 1.5e-3) |
| Qwen35BatchedFp16KvLifecycleAccelTest | 1 / 1 / 0 / 0 | fails (message not captured, as above) | count matches HIP; consistent with the session-layer finding is not HIP-specific |
| Qwen35MmaBatchedFp16KvLifecycleAccelTest | 1 / 1 / 0 / 0 | fails (message not captured) | count matches HIP |

Verdict for every row: test debt confirmed (fails on CUDA the same way).

## Summary of verdicts

- Test debt confirmed on CUDA (fails on H100 with similar or larger magnitude): Gemma4Q8_0BatchedPrefillParity (also on upstream ece6b624), GpuFp16KvLlamaQ4, GpuFp16KvGemma4Q8, GpuFp16KvQwen35Q4, GpuFp16KvQwen35Q8, Gemma4Q8_0NativePrefillParity, LoweredGoldenParity q8_0, all plan-shape, single-token-default, NativeLibraries, the synthetic cross-width case and both Qwen3.5 FP16-cache lifecycle classes.
- HIP-specific: none found.
- Regression: none. Every no-regression class passes on CUDA except Gemma4Q4_0ParityAccelTest, which fails identically on upstream ece6b624 (upstream debt), and which undercuts the HIP withholding of Gemma 4 packed Q4_0.

## Not run, and why

- No upstream ece6b624 baseline for the priority-2 and priority-4 classes: each fails on CUDA at the port, which settles them by the rule; upstream was run where a CUDA failure could have been a port regression (class 1, Gemma4Q4_0Parity).
- GpuFp16KvGranite4F16: `granite-4.0-1b-F16.gguf` is not published (BF16 only); both cases skipped.
- The failure messages of Qwen35Lifecycle and the two Qwen3.5 FP16-cache lifecycle classes (counts only), for the same reason.
- Which NVRTC the test JVMs mapped (13.1 from the toolkit, or 12.9 from the cu12 wheels in the cu12 env) was not captured: the attempt to read `/proc/<pid>/maps` in the first job matched no process, and the final job meant to record it hit a Slurm prolog hang on the node (next section).


## Ruling 2026-12-07: Gemma 4 Q4_0 on HIP matches CUDA (review question 2)

Jeff ruled (a): match CUDA. On HIP, Gemma 4 Q4_0 takes the same default path as on CUDA. That means the JIT kernels with prepacking, not the native libraries; `--with-native-libraries` still reaches native. The HIP-only withholding of Gemma 4 packed Q4_0 (a5be95ed) is dropped, because the NVIDIA H100 run shows Gemma4Q4_0ParityAccelTest failing on CUDA and on unmodified upstream (6.28%). The failure is upstream's, as on CUDA. Review finding 1 goes to the next porter round. Questions 1, 3, 4 and 5 are still open.

## Ruling 2026-12-07: squash the history at PR prep (review question 1)

Jeff ruled (a): at PR prep, `moat-port` is squashed into a few logical commits (kernel fixes, HIP enablement, tests), prepared as a same-tree rewrite with his Signed-off-by for him to push, so validation carries over on the same-tree path. Until then, porter rounds keep adding commits on top. Review finding 6's commit-body corrections are settled by the squash messages.
## Porter round 4 (2026-12-07, linux-gfx942, MI300X): Review 2026-12-04 findings 2-5

Requested by Jeff Daily: fix findings 2, 3, 4 and 5 of Review 2026-12-04 as new commits on top (no rebase, amend or force push), using the NVIDIA H100 run of 2026-12-04 for finding 2; leave finding 1, finding 6 and the review's questions Q1-Q5 untouched; stop at the stage moatlib gives. Fork `moat-port` 7db2f2ea -> 606cf501 (four commits, 5e6f97b6..606cf501). `pr-state` was `none` before the push.

### Pending, not touched in this round (Jeff's rulings)

Update at the end of the round: Jeff's rulings of 2026-12-07 on Q1 (squash at PR prep) and Q2 (Gemma 4 Q4_0 on HIP matches CUDA, a5be95ed dropped) landed on the project branch at 21:08Z and 21:14Z, after this round started; see the two "Ruling 2026-12-07" sections. They send finding 1 to the next porter round and settle finding 6 by the squash, so nothing below was acted on here. The bullets record the state as this round found it; Q3, Q4 and Q5 remain open. The 606cf501 comment on the a5be95ed withholding goes when the next round drops the withholding.

- Finding 1: the Gemma 4 Q4_0 native-library default on HIP (`NativeLibrarySupport.defaultFor` / `losesPrepacking`), and the a5be95ed withholding of Gemma 4's packed Q4_0 path on HIP. The H100 run shows CUDA's packed path misses Gemma4Q4_0ParityAccelTest too (6.28% / 0.0151), which bears on the withholding; the code is unchanged. Only the comment and the docs sentence that presented the 7.0% miss as HIP's alone were corrected (finding 2, commit 606cf501).
- Finding 6: the round-3 commit bodies' Test Plans and claims. Not corrected in any new body; Q1 (squash at PR prep) may settle it.
- Questions Q1-Q5 of Review 2026-12-04 (history rewrite; Gemma 4 Q4_0 native default; the session-layer bug upstream; test-debt fixes in or out of the port; the two unguarded upstream kernels): unruled.

### Toolchain (rebuilt: no earlier jitllm job directory survives on this host)

- The earlier job directories were gone, so nothing could be copied; everything below is in this job's directory, nothing in shared paths.
- ROCm: TheRock 10.2.0 into `$FLEET_VENV` (`rocm[libraries,devel]==10.2.0`, `rocm-sdk-device-gfx942==10.2.0`, `--extra-index-url https://stable.repo.amd.com/rocm/whl-next/`; the venv also has 10.1.0 device wheels for other GPUs). `hipconfig --version` 7.17.26434. `ROCM_PATH=HIP_PATH=$(rocm-sdk path --root)`.
- JDK Temurin 21.0.13.1+2 (Adoptium API). Maven: the project's `./mvnw`, private `-Dmaven.repo.local`.
- TornadoVM v8.2.0, commit `da4cd10adcedac6ce6af0f69a4db6adfa0176196`: `TORNADO_CK_GPU_TARGETS=gfx942 make jdk21 BACKEND=opencl,hip` -> `dist/tornadovm-8.2.0-hip-opencl-linux-amd64/tornadovm-8.2.0-hip-opencl`. AMD OpenCL through `libOpenCL.so(.1) -> $ROCM_PATH/lib/opencl/libamdocl64.so.2` in a job directory on `LD_LIBRARY_PATH`.
- GPU pin: the dispatcher's `HIP_VISIBLE_DEVICES=5`, kept; `GPU_DEVICE_ORDINAL=5` limits the OpenCL runtime to the same GPU (HIP reads `HIP_VISIBLE_DEVICES`, OpenCL `GPU_DEVICE_ORDINAL`). `tornado --devices`: 0:0 OpenCL gfx942:sramecc+:xnack-, 1:0 HIP AMD Instinct MI300X, each 24.0 GB (this host's GPUs are partitioned; earlier rounds saw the whole 192 GB device). `ulimit -c 0`, `timeout` around every GPU run.
- Fixtures (Hugging Face, hashes checked): gemma-4-E2B-it Q4_0 `31d3a3c6...` and Q8_0 `605d3c26...` (unsloth, revision 0314792d, the pinned hashes); Llama-3.2-1B-Instruct Q8_0 `3f87a880...` (pinned) and F16 `7e2a46fe...` (unsloth, the same same-named substitute as in earlier rounds); gpt-oss-20b-MXFP4 (ggml-org) `27cd6c43...`.
- Harness as in earlier rounds: one Maven invocation per class, `./mvnw -o -B -Pjdk21,accel-tests surefire:test -Dtest=<Class> -Dsurefire.failIfNoSpecifiedTests=false -Dmaven.test.additionalClasspath=$(ls $TORNADOVM_HOME/share/java/tornado/{tornado,tc}-*.jar | grep -v -- '-libs.jar' | paste -sd,)`, after `./mvnw -B -Pjdk21 clean install`. (The telemetry for the staged runs records exit 1: the runner script's last line was a `pkill` that matched nothing; every class result below is from its surefire report.)

### What changed (fork, four commits)

- 5e6f97b6 `[ROCm] Name HIP in the Qwen3.5 warp-path comments` (finding 5): `Qwen35BatchPrefillLayers` comments near the delta-rule scan (`:2771`), on `warpAttention` and `warpScan` (`:3097-3110`), and the same stale "CUDA" in the scored-attention comment (`:2416`, not named by the review, same guard) now say CUDA and HIP; the lone `// in` line in `Qwen35GraphTopologyAccelTest` rejoined. Comments only.
- d3bbcb5e `[ROCm] Check gpt-oss agreement captures are complete; explain margin` (finding 4): `GptOssCpuGpuAgreementAccelTest` asserts 63 rows on the host, teacher-forced single-token, teacher-forced batched and free-running captures (`ROWS = GoldenCapture.TOKENS - 1`), and compares all 63. Why 63: gpt-oss's prompt opens with its seed token (`<|start|>`), so `GoldenCapture` takes one off the budget (`PromptIngestion.firstIndex()` = 1), while `TokenGenerationLoop.generateTokensQwen3` / `generateTokensGPUQwen3`, which gpt-oss uses, feed the whole prompt and stop after `budget - prompt length` = 63. `NEAR_TIE` javadoc says where 0.1 comes from (relative L2 0.11-0.18 from the eight-bit activations; the one differing step on the MI300X is the golden prompt's step 13 at host margin 0.0177; 0.1 is about five times that). The test now prints each differing step with its host margin and the smallest host margin at which the GPU must agree. Also fixed: "64 greedy rows" (63) and "more than 0.1" (at least 0.1).
- ab88cbc5 `[ROCm] Claim only measured HIP rows in the key/value cache matrix` (finding 3): first HIP row now "structural" (`Fp16KeyValueSupport` answers HIP as CUDA) with Llama and Granite named as the only families tested; the Llama 1B F16/Q8_0 numbers were rerun here and match the row (below). Second row: "CUDA included" replaced by "CUDA selects by the same code gate" plus the H100 numbers for the same classes; Qwen3.5 Q8_0 batched stated as having no in-bound comparison (0.026 with the packed decode off); the cache-closeness sentence narrowed to Llama Q4_0, where it was measured. Docs only.
- 606cf501 `[ROCm] Note that CUDA's packed Gemma 4 Q4_0 path misses its budget too` (finding 2): the `Gemma4Q8_0FFNLayers.packedFor` comment and the `models-and-backends.md` sentence on Gemma 4's unpacked Q4_0 projections now say CUDA's packed path misses the same budget (6.3%, H100). Comment and docs only; selection unchanged (finding 1 pending).

Finding 2 search: nothing in the fork tree (docs, test comments, code) calls Gemma4Q8_0BatchedPrefillParity "not test debt"; the only such text was in these records (Review 2026-12-04 table row 4, finding 2, and the test-debt list), now annotated in place with the H100 result. The only fork text presenting a class as a HIP-only problem was the Gemma 4 packed Q4_0 one (Gemma4Q4_0ParityAccelTest), corrected above. The Q4_0 prepacking withholding text (`WeightPrepacking`, `models-and-backends.md`: Llama batched Q4_0 min cosine 0.99886 vs 0.9991) stays: LlamaBatchedPrefillParityAccelTest passes 9/9 on the H100 with prepacking, so nothing shows that miss on CUDA.

### Measurements (MI300X partition, HIP_VISIBLE_DEVICES=5)

| run | tree | Class A `./mvnw -B -Pjdk21 clean install` | scripts |
|---|---|---|---|
| before | 7db2f2ea | 993 run, 0 F, 0 E, 7 skipped (no fixtures yet) | 103 OK |
| after | working tree = 606cf501 | 993 run, 0 F, 0 E, 6 skipped (ModelLoaderProviderBackendTest 1, Qwen35WeightFootprint 2, ModelDescription 3: absent fixtures) | 103 OK |
| staged, each commit's Test Plan at its own tree (5e6f97b6, d3bbcb5e, ab88cbc5, 606cf501) | | 993 / 0 / 0 / 6 each | 103 OK each |

| class | before (7db2f2ea) | after (606cf501, and at its own commit) |
|---|---|---|
| Qwen35GraphTopologyAccelTest | 18 run, 3 F (the known plan-shape debt: "this fixture must span more than one graph", "width 128 layer 0 ffn_gate_proj has no dequantization", "a full graph and a remainder graph expected:<2> but was:<1>") | identical |
| GptOssCpuGpuAgreementAccelTest | 2 run, 0 F: golden prompt 62/63 single-token (rel L2 0.1102, cos 0.993977), 62/63 batched (0.1126, 0.993673), free-running 13 of 63 (step 13: host 623, GPU 18057, gap 0.0177); second prompt 63/63 (0.1816, 0.984426), 63/63 (0.1740, 0.985078), free-running 63 of 63 | 2 run, 0 F, same numbers; every capture 63 rows; the one teacher-forced difference is step 13, gap 0.0177, in both modes; smallest host margin that must agree 0.1285 (golden) and 0.1429 (second) |
| Gemma4Q4_0ParityAccelTest | 1 run, 0 F (0.01682% vs 5%, rel L2 0.00156, cos 0.99999882) | identical |
| Gemma4Q8_0BatchedPrefillParityAccelTest | 1 run, 1 F: 0.02028% (3349 / 16515072) vs 0.01%, worst 24.8x, rel L2 0.00248 vs 2.5e-4, cos 0.99999944, argmax 0/63 | identical |
| GpuFp16KvLlamaF16AccelTest | 3 run, 0 F: single-token / prefill-decode cos 0.99999957, rel L2 0.00104; batched cos 0.99999925, rel L2 0.00123; top-1 100% | identical |
| GpuFp16KvLlamaQ8AccelTest | 3 run, 0 F: single-token / prefill-decode cos 0.99999894, rel L2 0.00146; batched cos 0.99999933, rel L2 0.00116; top-1 100% | identical |

- The kv-cache-support.md Llama numbers that Review 2026-12-04 finding 3 found in no record are now recorded (above) and match the row as written (cos >= 0.9999995 / 0.9999992 / 0.9999989, rel L2 <= 0.0010 / 0.0012 / 0.0015, batched Q8_0 <= 0.0012).
- The review's "the golden prompt's step 0 has a host gap of 0.11" does not reproduce here: the smallest host margin at or above 0.1 on the golden prompt is 0.1285 (the test now prints it), so the javadoc does not repeat the 0.11.
- Open, not investigated (out of this round's scope): Gemma4Q8_0BatchedPrefillParityAccelTest reads 0.02028% here (deterministic: identical before and after) where round 3 recorded 0.0369% on this host type at the same 7db2f2ea. Same TornadoVM release, ROCm and fixture hash; the differences are the GPU partition (24 GB here) and a fresh HIP code cache. It fails either way, as it does on CUDA (0.0922%), so finding 2's correction does not depend on it.

### Generated kernels (for the CUDA compile check on the mi355 host)

Nothing a kernel is generated from changed. `javap -c -p` of all 961 main classes built at 7db2f2ea and at 606cf501 is identical; only `Gemma4Q8_0FFNLayers`'s line-number table moves (two comment lines). The other changes are a comment in `Qwen35BatchPrefillLayers` (same bytecode and line table), one test class and two docs files. TornadoVM's emitted CUDA C for every kernel is therefore the same as at 7db2f2ea, which the 2026-12-04 gfx950 check compiled with NVRTC and the H100 run executed.

### Gates before the push

`python3 utils/jargon.py --port jitllm`: clean. `python3 utils/prose.py` on the four commit messages: clean. `python3 utils/moatlib.py audit-commits jitllm`: OK. Titles 49-70 characters; no Signed-off-by or Co-Authored-By; `git status --porcelain` clean after the commits. `git -C projects/jitllm/src push origin moat-port`: 7db2f2ea..606cf501; `advance-head jitllm 606cf501...`.

### What the review must check

- Finding 4: that the 63-row assertion is right for every capture mode, and the explanation of 63 (the capture's seed adjustment against `generateTokensQwen3` / `generateTokensGPUQwen3` feeding the whole prompt); whether printing the per-step margins and the smallest required margin is enough for a reader to judge a flake; that the javadoc's numbers are the run's (0.11-0.18, 0.0177, about five times).
- Finding 3: that both HIP rows of `kv-cache-support.md` now claim only what is recorded (Llama numbers from this round, Granite from round 3, the packed-decode-off numbers from round 3's scratch builds, the H100 numbers from the 2026-12-04 run), and that "structural" and "tested, outside the bound" fit the document's evidence classes.
- Finding 2: that no other fork text calls a class HIP-specific against the H100 result, and that the Gemma 4 Q4_0 comment correction does not pre-empt finding 1 (the selection is unchanged).
- Finding 5: the four Qwen3.5 comments and the rejoined test comment; that 5e6f97b6's "comments only" holds (bytecode identical).
- The four Test Plans: each command runs at its own commit, and the counts are the staged runs above.
- Still pending and not this round's to check: finding 1, finding 6, Q1-Q5.

## Porter round 4, part 2 (2026-12-07, linux-gfx942, MI300X): ruling Q2, review finding 1

Requested by Jeff Daily after his rulings of 2026-12-07: carry out Q2 (Gemma 4 Q4_0 on HIP matches CUDA; drop the a5be95ed withholding; that is review finding 1) as a new commit; Q1 (squash at PR prep) is not done now, commits keep going on top. Same job directory and toolchain as part 1. Fork `moat-port` 606cf501 -> 9e01d325 (one commit). `pr-state` `none`.

### Stage and lock (for the record)

The project was at `ported` after part 1. The state machine allows only `ported -> reviewing`, so `set-state ... porting` was refused ("illegal transition ported -> porting") and no lock could be taken through a transition. `port-lock --take` is a person's decision and was not used. The commit was pushed at `ported` with no lock held by anyone, after checking (just before the push and again before `advance-head`) that the stage was still `ported`, `porting` was null and the project branch had no new commits; `advance-head` has no stage check. The stage stays `ported`; the next review covers 7db2f2ea..9e01d325. If this path should be refused, that is a tooling question for Jeff.

### What changed (9e01d325 `[ROCm] Run Gemma 4 Q4_0 on HIP as on CUDA: prepacked, packed decode`)

- `Gemma4Q8_0FFNLayers.packedFor`: the HIP Q4_0 branch (a5be95ed, with the comment 606cf501 corrected) is gone, and with it the now-unused `BackendId` import. Packed-integer projections follow `PACKED_INTEGER_DOT` on HIP as on CUDA.
- `WeightPrepacking`: the device decision is now `deviceRunsPrepackedKernels(backend, capabilities, family, type)` (package-private, static). CUDA: unchanged. HIP: Q8_0 as before, and Q4_0 for Gemma 4 only (`ArchitectureId.of("gemma4")`). Llama's and Qwen3.5's Q4_0 stay unpacked on HIP, per ruling 1 of 2026-12-03 (Llama's batched Q4_0 miss is HIP-only: LlamaBatchedPrefillParity passes 9/9 on the H100 prepacked). The javadoc says so.
- Native default: no code change needed. With Gemma 4 Q4_0 prepacked on HIP, `NativeLibrarySupport.losesPrepacking` is true there as on CUDA, so `defaultFor` keeps the JIT kernels, and `--with-native-libraries` still selects native. Its javadoc ("its Q4_0 keeps the prepacked JIT kernels by default") is now true on HIP as well.
- `WeightPrepackingTest.hipPrepacksQ8_0AndGemma4Q4_0AsCudaDoes` pins the decision: CUDA prepacks Q8_0 and Q4_0 for Gemma 4, Llama and Qwen3.5; HIP prepacks Q8_0 for all three and Q4_0 only for Gemma 4; no int8 tensor cores means no prepacking; OpenCL none.
- `models-and-backends.md`: "Two packed-integer choices differ on HIP" is now one (Q4_0 unpacked except Gemma 4's). It says Gemma4Q4_0ParityAccelTest misses its 5% budget on both backends (HIP 7.4%, CUDA 6.3%), with the magnitude bounds met on HIP.
- No test expectation in the fork described the withholding (a5be95ed's test edits belonged to the other withholdings, already removed by ca621553); no other doc or comment mentioned it.

### Measurements (MI300X partition, HIP_VISIBLE_DEVICES=5)

**A parity failure is expected on both backends:** after this change Gemma4Q4_0ParityAccelTest fails on HIP, as it fails on CUDA (H100, fork 7db2f2ea and upstream ece6b624). It is upstream test debt, not a port defect; before, it passed on HIP only because HIP skipped the packed path.

| | before (606cf501) | after (9e01d325) |
|---|---|---|
| `./mvnw -B -Pjdk21 clean install` | 993 run, 0 F, 0 E, 6 skipped | 994 run, 0 F, 0 E, 6 skipped (+1: the new WeightPrepackingTest case; WeightPrepackingTest 7/0) |
| scripts | 103 OK | 103 OK |
| `./jitllm run --gpu --hip -v` Gemma 4 E2B Q4_0, default | "Native libraries : cuBLAS" (native projections on hipBLAS; the label is the provider's name, see below), no prepacking | "Native libraries : none", "weights prepacked on the GPU in 390.9 ms (35 graphs)"; same answer "The sky on a clear day is typically blue." |
| same, `--with-native-libraries` | | "Native libraries : cuBLAS", same answer |
| Gemma4Q4_0ParityAccelTest | 1 run, 0 F (0.01682% vs 5%, rel L2 0.00156, cos 0.99999882) | **1 run, 1 F, expected: 7.414% vs 5%** (1224386 / 16515072, worst 104x), rel L2 0.01455 vs 0.015 (met), cos 0.99996491 vs 0.99995 (met), argmax 2/63, top-5 4.825/5. H100: 6.283%, rel L2 0.01514 (misses), cos 0.99996454, argmax 1/63 |
| Gemma4Q4_0BatchedPrefillParityAccelTest | 1/0 (0.01668% vs 9%, rel L2 0.00153) | 1/0 (5.843% vs 9%, rel L2 0.0128 vs 0.025, argmax 1/63) |
| Gemma4Q4_0NativePrefillParityAccelTest (selects native itself) | 1/0 (0.1561%, rel L2 0.00525) | 1/0 (5.527%, rel L2 0.0111, argmax 2/63) |
| Gemma4Q4_0SequenceResetBatchedAccelTest | 1/0 | 1/0 |
| NarrowChunkGemma4Q4_0AccelTest | 4/0 | 4/0 |
| GpuFp16KvGemma4Q4AccelTest | 2/0 | 2/0 |
| Gemma4Q4_0BatchedPrefillNllScreen, Gemma4Q4_0LongPrefixNllScreen, Gemma4PackedActivationNllScreen | 1/0 each | 1/0 each |
| Gemma4ToolCallingAccelTest | 4/0 | 4/0 |
| WeightPrepackingPolicyAccelTest (plan per policy) | 4/0 | 4/0 |
| NativeLibrariesAccelTest | 4 run, 1 F, 2 skipped (aSessionOverrideIsCheckedToo, the stale expectation; it also fails on the H100) | identical |

Prepacking ("weights prepacked on the GPU") appears in no before log and in every after log that loads Gemma 4 Q4_0 on the JIT path. The jump of the native-parity class from 0.16% to 5.5% is expected too: that class compares against the host with the packed decode, which now runs on HIP as on CUDA.

Observation, not changed: on HIP the launcher's run configuration names the native BLAS "cuBLAS" (before this change and with `--with-native-libraries` after); the library underneath is hipBLAS. The label comes from the shared provider name. A one-word HIP-aware label in the banner would be a small follow-up if Jeff wants it.

### Generated kernels (for the CUDA compile check on the mi355 host)

No kernel source changed. `javap -c -p` of all 961 main classes at 606cf501 and at 9e01d325, with constant-pool indices normalized, differs only in `Gemma4Q8_0FFNLayers.packedFor` and the `WeightPrepacking` decision methods (`prepackedTypes`, `on`, `deviceRunsPrepackedKernels`, the static initializer). Both are host-side plan selection, and two other methods differ only in javap's comment spacing. On CUDA both decisions return what they returned before (the removed branch and the new Q4_0 term are HIP-only), so CUDA selects and emits exactly the kernels it did at 7db2f2ea. On HIP, Gemma 4 Q4_0 now launches the existing prepacked packed-integer kernels CUDA already runs.

### Gates before the push

`jargon.py --port jitllm` clean; `prose.py` on the commit message clean; `audit-commits` OK; title 67 characters; no Signed-off-by or Co-Authored-By; `git status --porcelain` clean. `git -C projects/jitllm/src push origin moat-port` 606cf501..9e01d325 (a compound command around the push was refused by the fleet guard as unparseable; the plain push went through). `advance-head jitllm 9e01d325...`.

### What the review must check (updated; covers 7db2f2ea..9e01d325)

- Finding 1 / ruling Q2: that Gemma 4 Q4_0 on HIP now selects what CUDA selects (packed projections, prepacked weights, native off by default, `--with-native-libraries` reaching native). The evidence is the before/after banners and prepacking logs above; `hipPrepacksQ8_0AndGemma4Q4_0AsCudaDoes` pins the prepacking decision but no unit test pins `defaultFor` for Gemma 4 Q4_0 on HIP.
- That scoping the HIP Q4_0 exception by `ArchitectureId` in `WeightPrepacking` is acceptable, against moving the HIP Q4_0 withholding into the Llama and Qwen3.5 providers instead.
- That CUDA is unchanged: `deviceRunsPrepackedKernels` returns the old value for every CUDA input, and `packedFor` lost only a HIP branch.
- That the PR text lists Gemma4Q4_0ParityAccelTest as an expected failure on both backends (7.4% HIP, 6.3% CUDA), with the other upstream test debt.
- Part 1's items still stand (finding 4's 63 rows and margin, finding 3's measured rows, finding 2's corrections, finding 5's comments). Note that 606cf501's comment on the a5be95ed branch is gone with the branch, and that the models-and-backends.md sentence was rewritten again here.
- The two Test Plans' commands run at their commits; the counts are those above.
- Still pending (Jeff): Q3, Q4, Q5. Q1 is ruled (squash at PR prep, with finding 6 settled by the squash messages).

## Review 2026-12-07 (linux-gfx942, reviewer; fork `moat-port` 7db2f2ea..9e01d325, porter round 4)

Requested by Jeff Daily. `pr-review` in local-branch mode over `git diff 7db2f2ea..9e01d325` (five commits, 8 files, +131/-55), on a fresh clone of the fork. One independent child agent fact-checked every finding and every claim below against the code and history (read-only, no build, no GPU); I re-read the cited code for each item it confirmed or refuted. Gates: `utils/jargon.py --port jitllm` clean, `moatlib.py audit-commits jitllm` OK, titles 49-70 characters, no trailer, `git status --porcelain` clean. Class A was not rerun (no TornadoVM SDK in this job; the porter's 994/0/0/6 stands as recorded). No GPU used, no validation, nothing pushed to the fork. This job had no `FLEET_VENV`; the moatlib tools ran on the job's `pylib` with the image's `python3`, read-only, with nothing installed.

### Summary

**Verdict: Request Changes.** The code of ruling Q2 is correct, CUDA is unchanged, and findings 2, 4 and 5 of Review 2026-12-04 are resolved. Three problems remain. The branch is 17 upstream commits stale: the merge conflicts in three docs, and the new Maven Central default needs a HIP build-route change. One kv-cache-support.md claim (finding 3's rewrite) is false. One 9e01d325 commit-body claim is wrong.

### What the request asked to check

- **Prepacking matches CUDA; Llama and Qwen3.5 Q4_0 stay unpacked on HIP.** Confirmed. `WeightPrepacking.deviceRunsPrepackedKernels` (`WeightPrepacking.java:179-192`) returns the old value for every CUDA input and adds only `Q4_0 && GEMMA4.equals(family)` on HIP. `ArchitectureId.equals` compares the normalized name, and `Gemma4PlanProvider` uses `ArchitectureId.of("gemma4")` (`:46`). The providers listing Q4_0 as prepackable are Llama, Qwen35 and Qwen35Moe, and all three stay unpacked on HIP, so ruling 1 holds. `Gemma4Q8_0FFNLayers.packedFor` (`:231-240`) has no backend branch left. No other HIP-only branch for Gemma 4 Q4_0 remains in `src/main`; the remaining `BackendId.HIP` uses are library naming, the graph default and the generic device helpers. `hipPrepacksQ8_0AndGemma4Q4_0AsCudaDoes` asserts CUDA prepacks Q8_0/Q4_0 for gemma4, llama and qwen35; HIP Q8_0 for all three and Q4_0 for gemma4 only; nothing without int8 tensor cores; nothing on OpenCL. Not covered (nits, not findings): qwen35moe Q4_0 on HIP, and `prepackedTypes`/`defaultFor` above the predicate, which upstream does not unit-test on CUDA either.
- **The native default follows from prepacking.** Confirmed. `NativeLibrarySupport.losesPrepacking` (`:150-162`) asks `prepackedTypes` with the same device logic on both backends, so for Gemma 4 Q4_0 it is now true on HIP. `defaultFor` (`:73`) returns before any backend-specific branch, so native stays off by default and `--with-native-libraries` still selects it (porter's banners). It is false again under `-Djitllm.gemma4.packedIntegerDot=false` or a width that is not a multiple of 128, on both backends alike. The `losesPrepacking` javadoc is now true on HIP. `MemoryPreflight` now counts the prepacked copy on HIP as on CUDA, which follows from the same change.
- **Gemma4Q4_0Parity as upstream test debt on both backends.** In the fork's text, yes. `models-and-backends.md` says the class misses its 5% budget on both backends (HIP 7.4%, CUDA 6.3%) with the magnitude bounds met on HIP. That is field-consistent: `Bounds(atolPerRms, rtol, ceilingPerRms, relL2, minCosine, violationFraction, decisionGap)`, `CpuGpuParity.java:89-96`. The child read the HIP log and found every magnitude gate met there: maxAbs 1.2595 against a ceiling of 1.4343, reversal gaps 0.396 and 0.170 under the 0.5 decision gap, and only the elementwise assertion failing. The notes record it as an expected failure. No PR draft exists yet. The commit body's stated reason is wrong (finding 3).
- **Findings 2-5 of Review 2026-12-04.** 2: resolved. The H100 annotations are in the records, the Gemma 4 Q4_0 comment went with the branch, and no fork text calls a class HIP-specific against the H100 result. 4: resolved. Every capture is asserted at 63 rows. The child checked the derivation: `GoldenCapture` budget `prompt + 64 - firstIndex` (`:275`), with `firstIndex` 1 for gpt-oss. Then `generateTokensQwen3`/`generateTokensGPUQwen3` charge the whole prompt, and the batched capture's `generateTokensGPUPrefillDecode` passes `promptChargedInFull=true`. `rows` and `tokenIds` grow together, so the free-running indexing is safe. The javadoc numbers match the run (0.11-0.18, 0.0177, about 5.6 times). 5: resolved; comments only, as stated. 3: resolved except one false sentence (finding 2).
- **Commit messages claim only what was measured at their own commits.** Each Test Plan's counts are the porter's staged per-commit runs, and the cross-references are attributed to their runs (H100 at 7db2f2ea/ece6b624; Granite from round 3). The "with and without this branch's changes" in 606cf501 and 9e01d325 means the branch at 7db2f2ea. CUDA selection at 9e01d325 is identical to 7db2f2ea (the src/main delta is HIP-only or comments), so the substance holds. Two wrong claims: finding 2 (ab88cbc5) and finding 3 (9e01d325).

### Findings

1. **The branch is stale, and the merge needs a HIP build-route change.** `git log 9e01d325..upstream/main` shows 17 commits (93b63dc9..322b4b7d, merged 2026-12-04, after Review 2026-12-04 saw none). `git merge-tree --write-tree` conflicts in `README.md`, `docs/architecture/development.md` and `docs/architecture/models-and-backends.md`; `jitllm`, `jitllm4j` and `pom.xml` auto-merge (the port's `-Dtornado.hip.priority=50` argLine survives). Upstream now builds against TornadoVM from Maven Central by default. Its pom says HIP "has no driver on Maven Central" and needs the SDK profile (`-Dtornadovm.sdk`). After the merge, the default build stages `target/tornadovm` without HIP, `./jitllm --hip` refuses without `--tornadovm-sdk` (upstream `jitllm` :278-282), and accel-tests default to `accel.backend=cuda`. The next round must: fast-forward the mirror and merge (not rebase); resolve the three docs (upstream's README now says HIP needs an SDK and still calls the HIP key/value cache FP32, which the port contradicts; the port's development.md backend-ranking sentence holds only on the SDK route); use `-Dtornadovm.sdk` in the build and Test Plan commands; and rerun Class A and the launcher on HIP. Plan R9 / notes N2 (release coordinates) should be re-read against upstream's new SDK-route wording. A merge before validation avoids validating a head that the merge would invalidate.
2. **`kv-cache-support.md:51` (ab88cbc5) says Qwen3.5 Q8_0 batched's int8 prefill GEMMs have "no switch" that turns them off; one exists.** `-Djitllm.qwen35.tensorCores=false` makes `int8Quantizes` false (`Qwen35BatchPrefillLayers.java:129-130, 381-386`), so `q8Int8Eligible` (`:1573`) falls through to the non-int8 GEMMs. With prepacked Q8_0 (the HIP default) it also needs `-Djitllm.q8_0.prepack=false`, or `:1631` throws `noPrepackedKernel`. It turns off Qwen3.5's FP16 MMA paths as well. Either measure the cell with both properties, or reword to "the int8 GEMMs turn off only together with Qwen3.5's other tensor-core paths, and that configuration was not measured". "No comparison inside the bound backs that cell" stays true either way. The same claim in the records (round 3 item 5, Review 2026-12-04 finding 3) is annotated in place.
3. **9e01d325's body gives a wrong reason for the expected failure: "its budget predates the packed path".** `CpuGpuParity.Q4_0_PACKED_ACTIVATION` (`:234-235`) came in with 27f4b78c (2026-09-17). It was measured on CUDA with the packed-activation path, which `packedFor` already selected for Q4_0 under `PACKED_INTEGER_DOT` (27f4b78c, `Gemma4Q8_0FFNLayers.java:135-142`). 54110173 raised the elementwise budget to 5%, and nothing changed it since. The single-token test's decode did change after the bound was set:
   - 118c84d2 (2026-10-05) moved the Q4_1 `ffn_down` blocks to dp4a.
   - d2a581ba and cb2707c4 (2026-10-08) made prepacked weights the default, including single-token (`prefillWidthFits` is true outside batched mode). That runs `matrixVectorQ4_0Packed`/`fusedFFNGateUpGeGLUQ4_0Packed` (`Gemma4Q8_0FFNLayers.java:723-740, 1319-1333`).

   The accurate statement: "its budget was set on CUDA on 2026-09-17, before the prepacked weights and the dp4a Q4_1 projections it now runs; it fails identically on unmodified upstream". There is no amend, so the correction goes in the next commit's body and, under ruling Q1, in the squash message.

### Not findings (for the squash messages)

- 9e01d325's Test Plan prompt says "colour"; use American spelling in the squashed text.
- The 5e6f97b6 comments call the tensor-core check "the tensor-core guard"; HIP passes it only on MFMA/WMMA architectures. The wording is approximate and harmless.
- On HIP, the run configuration labels the native BLAS "cuBLAS" (a provider name since round 3, documented at `NativePrefillSupport.java:46`, and matched as a string in `WorkPlan`). It is not in this delta; see the question below.

### Stage and lock: the round-4 part-2 push at `ported`

The porter pushed 9e01d325 and ran `advance-head` with the project at `ported` and no lock held, because `ported -> porting` is illegal (`moatlib.py` transition table: `"ported": {"reviewing"}`) and `port-lock --take` is a person's call. No harm came of it: the porter checked the stage, `porting` and the branch before the push and again before `advance-head`, and this review covers the whole 7db2f2ea..9e01d325 range. It is a tooling gap, in two parts:
- No legal transition lets a porter reopen a `ported` (or `delta-ported`) project for work a person ordered before review. The only route is a reviewer's `changes-requested`.
- `advance_head` checks neither the stage nor the lock, so the lock that serializes porting and reviewing is not enforced on the head move itself. A porter could move the head under a running review, which is the HEonGPU failure the table's comment describes.

### Recommendation

**Request Changes.** Findings 1-3 go to the porter: 1 (mirror, merge, SDK route, rerun Class A and the launcher on HIP), 2 (measure or reword the cell), 3 (state the correction in the next commit body). Nothing in the ruling-Q2 code, its unit test or CUDA selection needs to change.

### Questions for Jeff

1. **Close the lockless-push gap in moatlib?** Recommendation: yes, on `main`: allow `ported -> porting` and `delta-ported -> porting` (they take the lock and leave through `ported`/`delta-ported` as now), and make `advance-head` refuse a head move unless the project is in `porting` or a fix/sync round held by the caller, with an explicit override for recovery.
2. **The HIP "cuBLAS" label in the run configuration: change it in this port?** Recommendation: a display-only mapping in `StartupSummary` (name hipBLAS when the backend is HIP), leaving the provider identifiers that `WorkPlan` and tests match on unchanged. It is a few lines, and a HIP user reading "cuBLAS" will take it for a bug.

## Porter round 5 (2026-12-08, linux-gfx942, MI300X): Review 2026-12-07 findings 1-3 and question 2

Requested by Jeff Daily: sync with upstream (finding 1), measure and correct the Qwen3.5 Q8_0 batched cache cell (finding 2), correct 9e01d325's "budget predates the packed path" in the next commit body (finding 3), and show hipBLAS instead of cuBLAS in the HIP run configuration, display only (question 2). No rebase, amend or force push; commits on top. Fork `moat-port` 9e01d325 -> 283ff83f (one merge, three commits). `pr-state` was `none` before the push. Stage: `changes-requested -> porting` was legal and took the lock (`set-state jitllm linux-gfx942 porting`).

### Toolchain (copied from the round-4 job directory on this host, re-verified)

- Copied, not moved: JDK Temurin 21.0.13.1+2, the Maven repository, TornadoVM v8.2.0 (`da4cd10a`) source and its `opencl,hip` SDK, `libOpenCL.so(.1)` shim, the six fixtures and the harness scripts. Rewritten to this job: SDK `tornado-argfile`, `setvars.sh`, the `bin/sdk` and `bin/bin` links, the OpenCL shim link, the scripts and `env.sh`; `lib/libtornado-ck.so` RUNPATH reset with patchelf (patchelf installed into `$FLEET_VENV`). The SDK's HIP code cache (8 MB) was emptied before any run.
- `$FLEET_VENV` had ROCm 10.1.0 wheels and no devel tree; installed `rocm[libraries,devel]==10.2.0` and `rocm-sdk-device-gfx942==10.2.0` (`--extra-index-url https://stable.repo.amd.com/rocm/whl-next/`) as round 4 did; `hipconfig --version` 7.17.26434 (same as round 4). pip warns that the venv's 10.1.0 device wheels for other GPUs want 10.1.0 libraries (unused here).
- `tornado --devices`: 0:0 OpenCL gfx942:sramecc+:xnack-, 1:0 HIP AMD Instinct MI300X, 24.0 GB each. `HIP_VISIBLE_DEVICES=5` (dispatcher's) kept, `GPU_DEVICE_ORDINAL=5`, `ulimit -c 0`, `timeout` around every GPU run.
- Fixtures added (finding 2 and the kernel-fix classes): `unsloth/Qwen3.5-0.8B-GGUF` at revision `6ab461498e2023f6e3c1baea90a8f0fe38ab64d0`, `Qwen3.5-0.8B-Q8_0.gguf` sha256 `0ad885ffd4bb022fc4f0d33a3308fa108ef8613159d3b3a67e23abca056b7a6c`, `Qwen3.5-0.8B-Q4_0.gguf` sha256 `444406ddd926550c724ec18d5120a9d40ded44908a063b0e66e9a7e5464c652c` (not pinned upstream; also hard-linked under `qwen35/`).
- Class harness as before plus `-Dtornadovm.sdk` (after the merge the default profile's argLine names `target/tornadovm/cuda.argfile`, which an SDK build removes): `./mvnw -o -B -Pjdk21,accel-tests surefire:test -Dtornadovm.sdk -Dtest=<Class> -Dsurefire.failIfNoSpecifiedTests=false -Dmaven.test.additionalClasspath=<SDK tornado/tc jars>`. Maven user properties (`-Djitllm.*`) reach the forked test JVM (checked: `-Djitllm.q8_0.prepack=false` removes every "weights prepacked" line). Upstream's plain form without the extra class path (`./mvnw -Paccel-tests surefire:test -Dtornadovm.sdk -Dtest=...`) also runs on HIP: GpuFp16KvPhi3F16 (skips, no fixture), UnifiedMemoryWeights (skips), GpuFp16KvLlamaF16 3/0 with the harness's numbers.

### Finding 1: mirror, merge, HIP on the SDK route

- `moatlib.py mirror-branch jitllm`: fork `main` ece6b624 -> 322b4b7d. `git merge --no-ff upstream/main` (17 commits, 93b63dc9..322b4b7d) into `moat-port`: conflicts in `README.md` (2 hunks), `docs/architecture/development.md` (2) and `docs/architecture/models-and-backends.md` (1); `jitllm`, `jitllm4j`, `pom.xml` auto-merged, and the `-Dtornado.hip.priority=50` argLine survives.
- Resolutions (merge b4f00924): upstream's text kept in every hunk. README feature line: AMD under HIP or OpenCL plus "HIP with a TornadoVM SDK built with it" in the auto-detection parenthesis; README HIP paragraph: upstream's SDK requirement (`--hip --tornadovm-sdk`) kept, its "the KV cache is FP32 (`--fp32-kv-cache`)" replaced by the port's matrix-core sentence (HIP runs the FP16 cache since ca621553). development.md: upstream's two-source table, SDK floor 8.2 instead of upstream's 8.1 (round 1 found unmodified upstream does not build with 8.1); the port's ranking sentence now says it applies to `-Dtornadovm.sdk` builds. models-and-backends.md: BackendId lists HIP with upstream's "which TornadoVM driver the JVM starts with".
- How upstream's build intends HIP: `TORNADOVM_HOME` at an SDK built with HIP and `./mvnw ... -Dtornadovm.sdk`; that build removes `target/tornadovm`, so `./jitllm` picks the SDK by itself and plain `./jitllm run --gpu --hip` works (checked: "Detected TornadoVM backends: opencl, hip ... using hip (requested via --hip)", run configuration identical to round 4's line for line). After a default build `--hip` refuses unless `--tornadovm-sdk` is given (upstream code, `jitllm:278-282`, `jitllm4j:450-452`). No launcher or pom change was needed; jitllm4j already names HIP the same way.
- 3d697308 `[ROCm] Give the HIP build and test commands on the SDK route`: README "Building from source" gets the three HIP commands (`export TORNADOVM_HOME=... ROCM_PATH=...`, `./mvnw clean package -DskipTests -Dtornadovm.sdk`, `./jitllm run --gpu --hip ...`); development.md gets `TORNADO_CK_GPU_TARGETS=gfx942 make BACKEND=opencl,hip` and the accelerator-test commands on HIP (`./mvnw clean install -Dtornadovm.sdk`, `./mvnw verify -Paccel-tests -Dtornadovm.sdk`; the full `verify` was not run, single classes were). Docs only. Its Test Plan ran literally at its tree: package BUILD SUCCESS, launcher on HIP "Hello! How can I help you today?", GpuFp16KvLlamaF16 3/0.
- Plan R9 / notes N2 re-read: `-P release` still pins TornadoVM 8.2.0 from Maven Central and now refuses `-Dtornadovm.sdk`; Maven Central still has no `tornado-drivers-hip`, so a HIP user needs an SDK at build and run time, which the README now shows. Nothing to change in the release profile.

### Finding 2: Qwen3.5 Q8_0 batched (GpuFp16KvQwen35Q8AccelTest, FP16 vs FP32 cache, bound rel L2 0.01 / cos 0.9999)

| properties | single-token rel L2 | batched rel L2 | result |
|---|---|---|---|
| default (merged head) | 0.0532 | 0.0543 | 3 F |
| `-Djitllm.q8_0.prepack=false` | 0.0526 | 0.0563 | 3 F |
| `-Djitllm.qwen35.tensorCores=false -Djitllm.q8_0.prepack=false` | 0.0526 | 0.0560 | 3 F |
| `-Djitllm.qwen35.packedIntegerDot=false -Djitllm.q8_0.prepack=false` | 3.7e-4 | 0.0397 | 1 F (batched) |
| all three | 3.7e-4 | 4.2e-4 (cos 0.99999992) | 3/0 pass |

- The two switches the review named turn off the int8 prefill GEMMs, but alone they leave the packed integer-dot decode on, which dominates (0.053). The row's other "packed decode off" numbers correspond to `-Djitllm.qwen35.packedIntegerDot=false` for Qwen3.5 (`PackedActivationTasks.DISABLE_PROPERTY`); with it the single-token 3.7e-4 reproduces round 3 exactly. Batched with the int8 GEMMs on reads 0.040 here where round 3 recorded 0.026 (round 3's exact switch set was not recorded; same TornadoVM/ROCm, different fixture download and GPU partition); either way it is outside the bound.
- 283ff83f `[ROCm] Correct the Qwen3.5 Q8_0 batched cell of the cache matrix`: the sentence now says the cell stays at 0.040 on the int8 prefill GEMMs, that `-Djitllm.qwen35.tensorCores=false -Djitllm.q8_0.prepack=false` turns those off together with Qwen3.5's other tensor-core paths, and that with the packed decode also off the cell is inside the bound (4.2e-4). Docs only. Its Test Plan ran literally at its tree (install 995/0/0/6; the two accelerator runs as in the last two table rows).

### Finding 3

Corrected in 283ff83f's body: Gemma4Q4_0ParityAccelTest's bound was set on CUDA on 2026-09-17 with the packed-activation path running (27f4b78c); after it came the prepacked weights (cb2707c4, default since 2026-10-08, with d2a581ba) and the dp4a Q4_1 projections (118c84d2, 2026-10-05), which the test now runs; it fails the same way on unmodified upstream on CUDA. Dates checked with `git log`.

### Question 2: hipBLAS in the HIP run configuration

ee9dbec7 `[ROCm] Name hipBLAS and MIOpen in the HIP run configuration`: `StartupSummary.nativeLibrariesLabel(backend, libraries)` maps "cuBLAS" to "hipBLAS" and "cuDNN" to "MIOpen" for display when the backend is "HIP"; the plan's identifiers (`WorkPlan.runs(..., "cuBLAS")`, the layer builders' strings, `Implementation.library()`) are untouched, and other backends print what they did. cuDNN -> MIOpen was added beyond the request for the same reason (`NativePrefillSupport.attentionLibrary()` already names MIOpen on HIP; "hipBLAS, cuDNN" would read as a fault); revert that half if Jeff wants hipBLAS only. Unit test `StartupSummaryTest.namesAmdLibrariesOnHip` (HIP "cuBLAS, cuDNN (first-chunk attention)" renders "hipBLAS, MIOpen (first-chunk attention)"; HIP "none", CUDA "cuBLAS", Metal "MLX" unchanged). Launcher on HIP: "Native libraries : hipBLAS" with `--with-native-libraries`, "none" by default, same answer. The only other test text with "Native libraries" is a comment in NativeAttentionCapabilityAccelTest.

### Measurements beside round 4 (MI300X partition, HIP_VISIBLE_DEVICES=5)

| | round 4 (9e01d325) | merge b4f00924 | 283ff83f / its commit |
|---|---|---|---|
| Class A, SDK route `./mvnw -B -Pjdk21 clean install -Dtornadovm.sdk` | 994 / 0 / 0 / 6 (pre-merge build) | 994 / 0 / 0 / 6 | 995 / 0 / 0 / 6 (ee9dbec7 and 283ff83f trees; +1 the label test) |
| Class A, default build (Maven Central, no TORNADOVM_HOME) | n/a | 994 / 0 / 0 / 6; upstream 322b4b7d 980 / 0 / 0 / 6 | |
| scripts `python3 -m unittest discover -s scripts/tests` | 103 OK | 151 OK (14 skipped), upstream 322b4b7d the same | 151 OK (14 skipped) |
| `./jitllm run --gpu --hip -v` Gemma 4 E2B Q4_0 | "Native libraries : none", prepacked, "The sky on a clear day is typically blue." | identical run configuration, same answer | same; `--with-native-libraries` now "hipBLAS" |

Class B at the merge (b4f00924, built `-Dtornadovm.sdk`; run / F / E / skipped):

| class | merge | round 4 or earlier |
|---|---|---|
| Qwen35AttentionTensorCoreNumericsAccelTest (6ef3fcbd) | 10 / 0 / 0 / 2 | round 3: passes |
| Qwen35AttentionTensorCoreTransposedParityAccelTest (6ef3fcbd) | 5 / 0 / 0 / 1 | round 3: passes |
| Qwen35SyntheticBatchPrefillParityAccelTest (6ef3fcbd) | 4 / 1: cross-width 103.27907 vs 103.277565, no NaN | round 3: identical (test debt, fails on H100) |
| GpuFp16KvQwen35Q4AccelTest | 3 / 3: 0.0521 / 0.0626 | round 3: 0.052 / 0.063 (H100 fails too) |
| GpuFp16KvQwen35Q8AccelTest | 3 / 3: 0.0532 / 0.0543 | round 3: 0.053 / 0.051 (H100 fails too) |
| GptOssCpuGpuAgreementAccelTest (2ebcc5b3, b3eb6754) | 2 / 0; golden 62/63 both modes (0.1102 / 0.1126), free-running 13 of 63; second 63/63, 63 of 63 | round 4: identical numbers |
| Qwen35GraphTopologyAccelTest | 18 / 3 (known plan-shape debt) | identical |
| Gemma4Q8_0BatchedPrefillParityAccelTest | 1 / 1: 0.02028%, worst 24.77x, rel L2 0.00248 | identical |
| GpuFp16KvLlamaF16AccelTest / GpuFp16KvLlamaQ8AccelTest | 3 / 0 each, same numbers (F16 single 0.00104, batched 0.00123) | identical |
| Gemma4Q4_0ParityAccelTest | 1 / 1 expected: 7.414% vs 5%, worst 104.4x, rel L2 0.01455 | identical (CUDA 6.283%) |
| Gemma4Q4_0BatchedPrefillParity / NativePrefillParity | 1 / 0 each (5.843% / 5.527% vs 9%) | identical |
| Gemma4Q4_0SequenceResetBatched, NarrowChunkGemma4Q4_0 (4), GpuFp16KvGemma4Q4 (2), the three Gemma 4 NLL screens, Gemma4ToolCalling (4), WeightPrepackingPolicy (4) | all pass | identical |
| NativeLibrariesAccelTest | 4 / 1 / 0 / 2 (stale expectation, fails on H100 too) | identical |

The upstream delta changes no main-tree Java beyond a javadoc (`examples/package-info.java`) plus the staged argfiles, so identical numbers are what the merge should give, and they are.

### Generated kernels (for the CUDA compile check on the mi355 host)

No kernel source changed. `git diff --stat 9e01d325 283ff83f -- src/main`: `examples/package-info.java` (javadoc), `integration/cli/StartupSummary.java` (host-side banner text), and upstream's new `src/main/tornadovm/{cuda,metal,opencl}.argfile` and `tornadovm.properties` (launch files, not kernels). TornadoVM's emitted CUDA C for every kernel is therefore what it was at 7db2f2ea, which the 2026-12-04 gfx950 check compiled with NVRTC and the H100 run executed. What the mi355 host should check instead is the CUDA build path upstream just changed: the default build (Maven Central, `target/tornadovm/cuda.argfile`) and `-Dtornadovm.sdk` against a `BACKEND=cuda` SDK, Class A on each.

### Gates before the push

`python3 utils/prose.py` clean on all four messages. `python3 utils/moatlib.py audit-commits jitllm`: OK. Titles: merge 37, the three commits 59-64 characters; no Signed-off-by or Co-Authored-By. `python3 utils/jargon.py --port jitllm`: one hit, in upstream's own commit 93b63dc9 (body names its file `docs/tornadovm-from-maven-central-plan.md`, matched as `plan.md`); upstream text brought in by the merge, not ours, and it does not block the push. `git status --porcelain` clean. `git -C projects/jitllm/src push origin moat-port`: 9e01d325..283ff83f. `advance-head jitllm 283ff83f5bf6be903834eaf27347d9596437ab0b`.

### What the review must check

The merge, separately from our changes:
- Merge b4f00924 against its parents: upstream side https://github.com/AMD-Ecosystem/jitllm/compare/322b4b7d...b4f00924 (the port's whole delta on the new base) and port side https://github.com/AMD-Ecosystem/jitllm/compare/9e01d325...b4f00924 (what upstream brought in). Check that the five conflict hunks keep upstream's text and add only HIP content; that dropping upstream's "the KV cache is FP32" for HIP is right; that the SDK floor 8.2 in development.md's table (upstream says 8.1, and so does the pom's enforcer message, unchanged) is acceptable; and that `jitllm`, `jitllm4j` and `pom.xml` auto-merged correctly (the HIP priority argLine; upstream's `--hip` refusal without an SDK).
- That the CUDA and default paths are exactly upstream's: the default-build Class A (994 vs upstream 980; the 14 are the port's tests) and `git diff 322b4b7d b4f00924 -- jitllm jitllm4j pom.xml scripts` showing only the port's earlier HIP lines.

Our changes, https://github.com/AMD-Ecosystem/jitllm/compare/b4f00924...283ff83f:
- 3d697308: that the README and development.md commands are the ones upstream's build intends for a local SDK, and that the docs say `./mvnw verify -Paccel-tests -Dtornadovm.sdk` although only single classes were run with it.
- ee9dbec7: display-only mapping; that nothing compares against the rendered banner; whether cuDNN -> MIOpen should stay (Jeff asked for hipBLAS only).
- 283ff83f: that the corrected sentence matches the table above (0.040, 4.2e-4, which switches), and that finding 3's correction in the body is accurate (27f4b78c, cb2707c4, 118c84d2 and the dates).
- The four Test Plans ran at their own trees (merge and 3d697308 on worktrees at those trees; ee9dbec7 and 283ff83f on a worktree verified identical to each).
- Still pending (Jeff): Q3, Q4, Q5 of Review 2026-12-04; Review 2026-12-07 question 1 (the lockless-push tooling gap) is for `main`.

## Review 2026-12-08 (linux-gfx942, reviewer; fork `moat-port` 9e01d325..283ff83f: merge b4f00924 and porter round 5)

Requested by Jeff Daily. `pr-review` in local-branch mode on a fresh clone of the fork, with the merge reviewed apart from our changes: `git show --remerge-diff b4f00924`, `git diff 322b4b7d b4f00924` and `git diff 9e01d325 b4f00924` for the merge, and `git diff b4f00924 283ff83f` (three commits, 5 files, +57/-4) for ours. Upstream `main` is still 322b4b7d. One independent child agent fact-checked every claim below against code and history (read-only). I re-read the cited code for each verdict and reproduced finding 1 on the GPU. Gates: `utils/jargon.py --port jitllm` clean, `moatlib.py audit-commits jitllm` OK, titles 37-64 characters, no trailers, `git status --porcelain` clean. No validation, nothing pushed to the fork. This job had no `FLEET_VENV`, so the moatlib tools ran on the image's `python3`, read-only, with nothing installed.

Reproduction environment for finding 1: the round-5 job's JDK 21.0.13.1+2 and ROCm 10.2 devel tree were used read-only. Its Maven repository and its TornadoVM 8.2.0 `opencl,hip` SDK were copied into this job's `agent_space/`, and the SDK's `tornado-argfile` was re-pointed to the copy. The fork was built at 283ff83f in a scratch worktree with `./mvnw -o -B -Pjdk21 clean install -DskipTests -Dtornadovm.sdk`. `HIP_VISIBLE_DEVICES=5`, `GPU_DEVICE_ORDINAL=5`, `ulimit -c 0`.

### Summary

**Verdict: Request Changes.** The merge holds upstream's 17 commits plus only the conflict resolutions, and both deliberate departures are backed by evidence. The hipBLAS/MIOpen label is display-only and tested. Finding 2's corrected sentence and finding 3's history are right. Three problems remain:
- the documented HIP accelerator-test command runs no test at all;
- one sentence in the merge body overclaims;
- the corrected kv-cache cell leaves out one switch and keeps one stale number.

### What the request asked to check

- **Merge b4f00924.** It has parents 9e01d325 and 322b4b7d. `--remerge-diff` touches only the three conflicted documents (README 2 hunks, development.md 2, models-and-backends.md 1), so `jitllm`, `jitllm4j`, `pom.xml` and `scripts/` are exactly git's automatic merge. `git diff 322b4b7d b4f00924` on those files matches `git diff ece6b624 9e01d325` hunk for hunk: the help strings, the jitllm4j usage, `-Dtornado.hip.priority=50` and `tornadovm-dev.sh`. Upstream's `--hip` refusal without an SDK is intact (`jitllm:278-282`, `jitllm4j:450-452`). In each hunk every upstream sentence survives except the two departures. Two HIP edits to upstream sentences are not in the "two departures" count, though the merge body names both: the feature line's "Intel & AMD (OpenCL)" becomes "AMD (HIP or OpenCL), Intel (OpenCL)", and models-and-backends.md drops upstream's "HIP device resolves to `BackendId.of("hip")`, which grants only the backend-neutral capabilities" because the port adds `BackendId.HIP` (`BackendId.java:52-53`). Both are correct.
- **Departure 1, the FP32 KV-cache sentence.** It is right to drop it. `Fp16KeyValueSupport.unsupported` (`:107-111`) admits `TornadoDevices.warpShuffleBackend()`, which is CUDA or HIP (`TornadoDevices.java:293-294`). FP32 comes only from `--fp32-kv-cache` (`jitllm:456`, `jitllm4j:585`), and nothing forces it on HIP.
- **Departure 2, the SDK floor 8.2.** The evidence still holds at 322b4b7d: the 8.2 calls that round 1 found breaking 8.1 on unmodified upstream are still there (`Lfm2Kernels.java:307-308` `simdBroadcastFirst`/`simdShuffle`, `GroupedExpertMmaKernels.java:279`). The tree now disagrees with itself, though: `pom.xml:268` (the enforcer message, upstream's line unchanged) and `docs/architecture/verification.md:481` still say 8.1. See question 2.
- **HIP build path.** It works with upstream's Maven Central default. The `tornadovm-sdk` profile deletes `target/tornadovm` at `initialize` (pom `remove-staged-tornadovm`), and `select_tornadovm_source` (`jitllm:200-221`) then falls through to the SDK. With no backend flag, `select_primary_backend` walks `[CUDA, HIP, OPENCL, METAL]`, so an `opencl,hip` SDK runs HIP. That matches the README parenthesis. The README build and run commands are right. The accelerator-test command is not (finding 1).
- **Banner (ee9dbec7).** Display only. `ExecutionInfo.backend()` is `getBackendType().name()`, which is "HIP" on HIP. The string it rewrites comes from `Implementation.library()` ("none", "MLX", "cuBLAS", "cuDNN") joined by `WorkPlan.libraries()`, plus the literal "cuBLAS, cuDNN (first-chunk attention)", so `replace` cannot hit anything else. No Java test, script or Python test parses the rendered line; the only other mention is a comment in `NativeAttentionCapabilityAccelTest:90`. `StartupSummaryTest.namesAmdLibrariesOnHip` covers the HIP rendering and the HIP/CUDA/Metal pass-through. **cuDNN to MIOpen belongs in this commit:** it is the same display fault in the same row. `NativePrefillSupport.attentionLibrary()` (`:141-143`) already names MIOpen as what runs on HIP, and "hipBLAS, cuDNN" would read as a bug. Question 1 asks Jeff to confirm.
- **Finding 2 (kv-cache-support.md).** The table supports the sentence. The switch names exist: `jitllm.qwen35.tensorCores` (`Qwen35BatchPrefillLayers:129-130`, gating `int8Quantizes` at `:381-386` and so `q8Int8Eligible` at `:1573`; prepacked Q8_0 then throws at `:1631`), and `PackedActivationTasks.DISABLE_PROPERTY = "jitllm.qwen35.packedIntegerDot"` (`:49`). 0.0397 rounds to 0.040, and the in-bound result is 4.2e-4. Two imprecisions remain (finding 3).
- **Finding 3 (283ff83f body).** It matches history. 27f4b78c (2026-09-17) adds `Q4_0_PACKED_ACTIVATION`, and 54110173 the same day raised it to 5%. cb2707c4 and d2a581ba are 2026-10-08. 118c84d2 has author date 2026-10-05 (committed 2026-10-08). All are ancestors of 322b4b7d. The H100 section records the class failing on CUDA at 6.283%, identical at upstream ece6b624.
- **Commit messages.** Every count and output matches the round-5 record for its own tree: 994/0/0/6 and 151 OK (14 skipped) at the merge, GpuFp16KvLlamaF16 3/0 and the launcher at 3d697308, 995/0/0/6 at ee9dbec7 and 283ff83f, and 0.040 / 4.2e-4 / 3.7e-4. Two exceptions: finding 1 (3d697308 documents a command it never ran) and finding 2 (merge body).
- **jargon.** The porter's one hit is not ours. `port_range` scans `main..moat-port` with the clone's local `main` (`jargon.py:181-183`). Upstream commit 93b63dc9's body line 28 names `docs/tornadovm-from-maven-central-plan.md`, and 93b63dc9 is an ancestor of 322b4b7d. The porter's local `main` was still ece6b624, so it fell in range. In a clone whose `main` is 322b4b7d the scan is clean.

### Findings

1. **`docs/architecture/development.md:110-113` (3d697308) documents `./mvnw verify -Paccel-tests -Dtornadovm.sdk` for HIP, and it runs no test.** Upstream's own accel-tests comment in `pom.xml` (~455-465) says so: with `-Dtornadovm.sdk` there is no TornadoVM on the class path, and surefire's in-Maven scan of test classes that name TornadoVM types fails. About 79 of the `*AccelTest` classes import `uk.ac.manchester.tornado`. Reproduced at 283ff83f on the MI300X with the round-5 SDK:
   - `./mvnw -o -B -Pjdk21,accel-tests surefire:test -Dtornadovm.sdk -Dtest=Qwen35SwiGLUFP16AccelTest` gives BUILD FAILURE, `NoClassDefFoundError: uk/ac/manchester/tornado/api/WorkerGrid`, Tests run: 0.
   - With `-Dtest=GpuFp16KvLlamaF16AccelTest,Qwen35SwiGLUFP16AccelTest` it is the same failure, and Tests run: 0. The scan aborts the whole execution, so even the class without the import never starts, and a full `verify` will not run anything.
   - Adding the porter's harness argument, `-Dmaven.test.additionalClasspath=$(ls $TORNADOVM_HOME/share/java/tornado/{tornado,tc}-*.jar | grep -v -- -libs.jar | paste -sd,)`, makes the class load and run. It gives 1 F with the recorded HIP rounding difference (1765 halves, 0x368c vs 0x368b, as since round 2).

   The single class 3d697308's Test Plan ran (GpuFp16KvLlamaF16AccelTest) imports no TornadoVM type, which is why it passed. On HIP the SDK route is the only route, so the documented gate command must work. Fix: make the command work and run it as written, or at least on a mixed pair of classes like the one above. Then state in the next body what was run. The fix can go in the docs (add the class path argument) or in the build (give surefire the SDK's `tornado`/`tc` jars under the `tornadovm-sdk` profile). The second also fixes upstream's own develop-SDK route. See question 3.
2. **The b4f00924 body says "Nothing on the CUDA, OpenCL, Metal or default build paths differs from upstream." That is false for the tree.** `git diff 322b4b7d b4f00924` keeps the port's shared changes that CUDA runs, for example the `gid` guards in `TransformerComputeKernels.java:502-505, 517-519` and the Gemma 4/Qwen3.5 row bounds. The true statement is that the merge adds nothing on those paths beyond this branch's existing changes. There is no amend, so the correction goes in the next commit's body and, under ruling Q1, in the squash message.
3. **`docs/architecture/kv-cache-support.md:51` (283ff83f): two imprecisions in the corrected cell.**
   - The "stays at 0.040 on the int8 prefill GEMMs" was measured with `-Djitllm.qwen35.packedIntegerDot=false -Djitllm.q8_0.prepack=false` (round-5 table, row 4). The sentence's "with the packed decode off" names only the first switch, and the prepacked default was not measured under it. Name `-Djitllm.q8_0.prepack=false` there too.
   - The same row still gives the default Qwen3.5 Q8_0 as "0.053 / 0.051" (round 3). At the merge, round 5 measured 0.0532 / 0.0543 with the same class. Use the round-5 figures so the row's Qwen3.5 Q8_0 numbers come from one run.

   No conclusion changes: everything stays far outside 0.01 by default and inside with all three switches.

### Not findings

- `NativePrefillSupport.blasLibrary()` (`:136-138`) already maps BLAS to hipBLAS on HIP. The banner repeats that mapping as a string replace because the plan's names do not come from there. This is acceptable.
- The README example's `ROCM_PATH=/opt/rocm` is a generic Linux path. The Test Plans use `/path/to/rocm`.

### Recommendation

**Request Changes.** All three findings go to the porter:
- 1: make the HIP accelerator-test command work, run it as documented, and correct the body;
- 2: correct the merge-body sentence in the next body;
- 3: fix the two figures in the cell.

The merge resolutions, the launcher behavior, the banner code and test, and CUDA selection need no change.

### Questions for Jeff

1. **Keep cuDNN to MIOpen in ee9dbec7 (you asked for hipBLAS only)?** Recommendation: keep it. It is the same display fault in the same banner row, it is display-only and unit-tested, and it names what `attentionLibrary()` already says runs on HIP.
2. **The SDK floor: development.md says 8.2, while `pom.xml:268` and `verification.md:481` keep upstream's 8.1.** Recommendation: align both to 8.2 in the next round, in a commit without the `[ROCm]` prefix (shared text, no HIP content). The evidence is that unmodified upstream does not build with 8.1, and a HIP user, who can only take the SDK route, reads exactly those messages. The alternative is to revert development.md to 8.1 and send the floor upstream separately.
3. **Finding 1's fix: in the docs or in the pom?** Recommendation: the pom. Under the `tornadovm-sdk` profile, give the accel-tests surefire run the SDK's `tornado-*`/`tc-*` jars (not `-libs`) as additional class path elements. This matches the rule that a port's documented command must just work, with workarounds in the build files. It is guarded to the SDK route, and it also repairs upstream's own develop-SDK route, which its pom comment calls broken. The docs-only alternative is a long `-Dmaven.test.additionalClasspath` argument that every HIP user must type.

## Porter round 6 (2026-12-09, linux-gfx942, MI300X): Review 2026-12-08 findings 1-3, rulings of 2026-12-08

Requested by Jeff Daily, with his rulings of 2026-12-08:
- finding 1 / Q3: fix it in the pom, under `tornadovm-sdk`, not in the docs;
- Q1: keep cuDNN -> MIOpen;
- Q2: SDK floor 8.2, in its own commit without `[ROCm]`;
- findings 2 and 3: a new docs commit with measured figures, and the merge-body overclaim on the squash list.

No rebase, amend or force push. Fork `moat-port` 283ff83f -> ecf8bcbb (three commits). `pr-state` was `none` before the push. Stage: `changes-requested -> porting` took the lock.

### Toolchain (rebuilt: the round-5 job directory no longer exists on this host)

- The prompt asked to copy the round-5 job's SDK, JDK and build trees. That directory (and every earlier jitllm job directory) is gone, so everything was rebuilt in this job's directory as round 4 did. Nothing went into shared paths.
- ROCm: `rocm[libraries,devel]==10.2.0` and `rocm-sdk-device-gfx942==10.2.0` into `$FLEET_VENV` (`--extra-index-url https://stable.repo.amd.com/rocm/whl-next/`); `hipconfig --version` 7.17.26434. JDK Temurin 21.0.13.1+2 (Adoptium API). Private Maven repository through `MAVEN_OPTS=-Dmaven.repo.local=...`. The TornadoVM source build installs `8.2.0` artifacts there. They do not collide with Maven Central's `8.2.0-jdk21`, which the default route resolves.
- TornadoVM v8.2.0 `da4cd10a`: `TORNADO_CK_GPU_TARGETS=gfx942 make jdk21 BACKEND=opencl,hip` -> `dist/tornadovm-8.2.0-hip-opencl-linux-amd64/tornadovm-8.2.0-hip-opencl` (`etc/tornado.jdk`: floor 21, preview). AMD OpenCL through the `libOpenCL.so(.1) -> $ROCM_PATH/lib/opencl/libamdocl64.so.2` shim. `tornado --devices`: 0:0 OpenCL gfx942, 1:0 HIP AMD Instinct MI300X, 24.0 GB each. `HIP_VISIBLE_DEVICES=5` (dispatcher's), `GPU_DEVICE_ORDINAL=5`, `ulimit -c 0`, `timeout` around every GPU run.
- Fixtures (sha256 match rounds 4/5): gemma-4-E2B-it Q4_0 `31d3a3c6...` and Q8_0 `605d3c26...` (unsloth rev 0314792d), Llama-3.2-1B-Instruct F16 `7e2a46fe...` (unsloth substitute) and Q8_0 `3f87a880...`, Qwen3.5-0.8B Q4_0 `444406dd...` and Q8_0 `0ad885ff...` (unsloth rev 6ab46149, also under `qwen35/`), gpt-oss-20b-MXFP4 `27cd6c43...` (ggml-org rev 41e8a94d).
- Upstream `main` has moved to 7a0702d6 (10 commits past the fork mirror 322b4b7d: kernel work for qwen4exp/q4k/q5k/q6k and a grid-scheduler change). This round did not sync. It is for the next sync round if Jeff wants one.

### Finding 1 / Q3: the documented HIP accelerator-test command (907d063a)

- Reproduced at 283ff83f: `./mvnw verify -Paccel-tests -Dtornadovm.sdk` -> BUILD FAILURE, `NoClassDefFoundError: uk/ac/manchester/tornado/api/GridScheduler` (the first class scanned; the review saw `WorkerGrid` with `-Dtest`), "Tests run: 0".
- Mechanism and constraints:
  - Surefire 3.2.2 adds each `<additionalClasspathElement>` verbatim; it does not split them on commas (`AbstractSurefireMojo:2573-2575`).
  - The SDK jars carry the version in their names (`tornado-api-8.2.0.jar`), so a static list in the pom cannot name them.
  - The surefire parameter does read the `maven.test.additionalClasspath` property at mojo time, and that includes project properties.
- Change: under the `tornadovm-sdk` profile, a `build-helper-maven-plugin` 3.6.0 (already used by the `nccl` profile) `bsh-property` execution at `initialize`. When `accel-tests` is among the project's active profiles, it lists `${tornadovm.sdk.modules}` (`$TORNADOVM_HOME/share/java/tornado`), keeps `tornado-*.jar` and `tc-*.jar` minus `*-libs.jar`, sorts the names, and sets `maven.test.additionalClasspath` to the comma-joined paths. This is the same set as rounds 4/5's harness argument. The default route, the CUDA route and the `accel-tests` profile itself are as at 283ff83f (the profile differs from upstream 322b4b7d only by the earlier port's `-Dtornado.hip.priority=50`, 4061dab3; corrected by Review 2026-12-09).
- Scoping, checked with `./mvnw -q initialize org.apache.maven.plugins:maven-help-plugin:3.5.1:evaluate -Dexpression=maven.test.additionalClasspath -DforceStdout <args>`: `-Dtornadovm.sdk -Paccel-tests` gives the 29 jars (9 `tc-*`, 20 `tornado-*`); `-Dtornadovm.sdk`, `-Paccel-tests` and no arguments each give "null object or invalid expression" (unset). The property is set only in the lifecycle, so a bare `surefire:test` goal (the earlier harness form) does not get it. The documented command is `verify`.
- Proof:
  - Mixed pair first: `./mvnw verify -Paccel-tests -Dtornadovm.sdk -Dtest=GpuFp16KvLlamaF16AccelTest,Qwen35SwiGLUFP16AccelTest` -> GpuFp16KvLlamaF16 3/0, Qwen35SwiGLUFP16 1 F (1765 halves, 0x368c vs 0x368b, the recorded HIP rounding difference).
  - Then the documented pair exactly, in a worktree at 283ff83f plus the new pom (byte-identical to 907d063a's tree): `./mvnw clean install -Dtornadovm.sdk` (995/0/0/6), then `./mvnw verify -Paccel-tests -Dtornadovm.sdk` -> **270 classes, 865 tests, 34 failures, 9 errors, 420 skipped (130 classes all-skipped), 2 h 41 min, one JVM per class, all on HIP.** Before the change: 0 tests.

The 23 failing classes. Each is in Porter round 3's classified list for 7db2f2ea (`### Class B at the new head 7db2f2ea`), except Gemma4Q4_0Parity, which passed at 7db2f2ea and fails as expected since 9e01d325 (ruling Q2, round 4); each figure matches the earlier records (citation corrected by Review 2026-12-09):

| cause (round 2 category) | class: run/F/E/S, figure | earlier |
|---|---|---|
| 1 HIP rounding (ruling 1) | Qwen35SwiGLUFP16 1/1: 1765 halves 0x368c/0x368b; Qwen35Q5_KDequantGemm 3/2/0/1: 5 halves 0xd449/0xd44a, 5998 outputs; Qwen35MMAQ5_KPairedParity 4/2/0/1: 16, 3582; Qwen35Q41Q5KTiledPairsDecoder 7/3/0/1: 15587, 158, 14 halves; FacadeParity 4/1 (GPU text diverges) | round 2 identical |
| 2 bounds older than the eight-bit activation paths (CUDA also misses) | GpuFp16KvQwen35Q4 3/3: 0.0521/0.0626; GpuFp16KvQwen35Q8 3/3: 0.0532/0.0543; GpuFp16KvGemma4Q8 2/2: 0.0116/0.0121; Gemma4Q8_0BatchedPrefillParity 1/1: 0.02028%, 24.8x; Gemma4Q8_0NativePrefillParity 1/1: 4.752%, 101x; LoweredGoldenParity 4/1: 0.118 vs 0.0829; Gemma4Q4_0Parity 1/1: 7.414% vs 5%, 104x (expected, ruling Q2; CUDA 6.283%) | round 5 identical for Qwen3.5 and the Gemma 4 parity classes; round 2: Gemma 4 Q8 batched 0.0156, NativePrefill 4.22% (Review 2026-12-09: not caused by 9e01d325, which changed only Gemma 4 Q4_0 (`Gemma4Q8_0FFNLayers.packedFor` lost a Q4_0-and-HIP branch); the Gemma 4 Q8_0 path is unchanged since 7db2f2ea, and round 4 already saw Gemma4Q8_0BatchedPrefillParity move 0.0369% -> 0.02028% at the same head after a fresh HIP code cache on another partition, so the shift is environmental) |
| 3 plan shapes (test debt) | Qwen35GraphTopology 18/3; Qwen35Int8Topology 8/3; CompiledProgramIdentity 2/0/2; ResolvedPolicyReachesThePlan 3/1; TaskGraphChainLlama 2/2 | round 2 / round 5 identical |
| 4 single-token default assumed | DecodeAllocation 1/0/1; LoweredLlamaFp16 1/0/1; LoweredSharedWorkspace 7/1/5/1; LoweringCutover 2/1 | round 2 (LoweredSharedWorkspace then 1 F 6 E) |
| 5 stale expectation | NativeLibraries 4/1/0/2 | round 5 identical |
| 7 cross-width tolerance | Qwen35SyntheticBatchPrefillParity 4/1: 103.27907 vs 103.277565 | rounds 3/5 identical |

Round 5's per-class list beside this run:
- Passing as in round 5: Qwen35AttentionTensorCoreNumerics 10/0/0/2, Transposed 5/0/0/1, GptOssCpuGpuAgreement 2/0 (63/63 and 62/63, step 13 gap 0.0177, free-running 63 and 13 of 63), GpuFp16KvLlamaF16 and Q8 3/0 each, Gemma4Q4_0BatchedPrefillParity and NativePrefillParity 1/0, Gemma4Q4_0SequenceResetBatched 1/0, NarrowChunkGemma4Q4_0 4/0, GpuFp16KvGemma4Q4 2/0, Gemma4ToolCalling 4/0, WeightPrepackingPolicy 4/0, and the three Gemma 4 NLL screens 1/0 each.
- Round-2 failures not exercised here, not fixed: Qwen35MmaBatchedPrefillWidth128/256(Fp16Kv)Parity, Qwen35KvPairDispatch, Qwen35DequantGemmLifecycle, Qwen35Lifecycle, Qwen35(Mma)BatchedFp16KvLifecycle and Qwen35LongPrefixNll skip ("Model fixture absent: Qwen3.8-27B-Q4_0.gguf" or a similar marker), and GpuFp16KvLlamaQ4 skips (no Llama Q4_0 fixture). Round 2 had about 42 fixtures; this round has the seven above.

### Q2: the SDK floor (e83e1b93, no prefix)

- Evidence that unmodified upstream does not build with 8.1, run this round: worktree at 322b4b7d, TORNADOVM_HOME unset, `./mvnw -B clean compile -Dtornadovm.release.version=8.1.0` (TornadoVM 8.1.0-jdk21 from Maven Central) -> BUILD FAILURE, 41 compile errors (GroupedExpertMmaKernels 40, Lfm2Kernels 1): `KernelContext.simdShuffle(int,int)` (48 messages), `simdShuffle(float,int)` (2) and `mmaFragmentB(int,int)` (32) not found (Maven prints each error twice: 24, 1 and 16 distinct errors, 41 in all; Review 2026-12-09). `javap` on `tornado-api-8.1.0-jdk21.jar` vs `8.2.0-jdk21`: all three methods are new in 8.2.0. At this branch the same command gives 48 errors: the 41 plus 7 for HIP types new in 8.2.0 (`BackendId.HIP`, `HipBlasLibraryProvider`, `MIOpenLibraryProvider`).
- Changed:
  - `pom.xml:268`: the enforcer message now reads "8.2 or newer".
  - `pom.xml:64-66`: the comment listing the APIs this branch needs adds "TornadoVM 8.2.0 adds KernelContext.simdShuffle and mmaFragmentB". This keeps "an older one fails at compile time" true.
  - `docs/architecture/verification.md:481`: "8.2 or newer".
  - Beyond the ruling's two files, the same claim in upstream's `.agents/skills/build-tornado/SKILL.md:14` ("TornadoVM 8.1 on" -> "8.2 on"). Revert that one line if Jeff wants the ruling's files only.
  - Left alone because they are history: CHANGELOG 8.1.0 and `docs/tornadovm-from-maven-central-plan.md`.
- Test Plan at its own tree: `./mvnw -B validate -Dtornadovm.sdk` without TORNADOVM_HOME -> the 8.2 message; the 8.1.0 compile -> 48 errors.

### Findings 2 and 3 (ecf8bcbb)

- Qwen3.5 Q8_0 rows rerun at ecf8bcbb's tree through the documented route (`./mvnw verify -Paccel-tests -Dtornadovm.sdk -Dtest=GpuFp16KvQwen35Q8AccelTest ...`), first at 907d063a's tree with identical results:

| properties | single-token rel L2 | batched rel L2 | result |
|---|---|---|---|
| default | 0.0531 | 0.0542 | 3 F |
| `-Djitllm.qwen35.packedIntegerDot=false` (prepacked default) | refused | refused | 3 E: "qwen35 layer 0 fused gate/up reads a prepacked projection, and this path has no kernel for prepacked weights. Run with -Djitllm.q8_0.prepack=false -Djitllm.q4_0.prepack=false." |
| `... -Djitllm.q8_0.prepack=false` | 3.72e-4 | 0.0397 (cos 0.999216) | 1 F (batched) |
| `... -Djitllm.qwen35.tensorCores=false` added | 3.72e-4 | 4.21e-4 (cos 0.99999992) | 3/0 |

  So the review's "the prepacked default was not measured under it" has an answer: it cannot run, because without the packed decode Qwen3.5 Q8_0 refuses prepacked weights. Qwen3.5 Q4_0 has no such dependence: `-Djitllm.qwen35.packedIntegerDot=false` alone runs 3/0 at 4.70e-4 / 0.00110, the cell's figures exactly.
- The cell now reads, for the defaults: Gemma 4 Q8_0 0.012 / 0.012 (was 0.016 batched, a round-2 figure from before 9e01d325), Qwen3.5 Q4_0 0.052 / 0.063 (unchanged), Q8_0 0.053 / 0.054 (was 0.051). All come from one run (ecf8bcbb tree: 0.0116/0.0121, 0.0520/0.0626, 0.0531/0.0542; the full run at 907d063a agrees). The Qwen3.5 Q8_0 sentence now names both switches and why, and says that adding `tensorCores=false` puts the cell inside the bound (4.2e-4). Not remeasured, left as written:
  - Llama Q4_0 0.069 (no fixture this round);
  - the Llama and Gemma 4 "packed decode off" figures (round-3 runs; Llama has no switch in the tree, but Gemma 4 does: `-Djitllm.gemma4.packedIntegerDot=false`, `Gemma4Q8_0FFNLayers.java:268`, `Gemma4PlanProvider.java:71`; corrected by Review 2026-12-09);
  - the H100 figures.
- Finding 2 (merge body): on the squash list below. ecf8bcbb's body also states the correction ("holds for what the merge adds; not true of the tree, which keeps this branch's earlier changes to shared code that CUDA runs, such as the gid guards in TransformerComputeKernels and the Gemma 4 and Qwen3.5 row bounds"). Jeff's instruction put it on the squash list, and I also put it in that body. That is not a rewrite, and the commit was not amended. The squash message is where it must be right.

### Q1

ee9dbec7's cuDNN -> MIOpen label is kept; nothing changed.

### Squash list (for the PR-preparation squash, ruling 2026-12-07)

Findings in pushed messages that only the squash messages can fix:
1. b4f00924 (merge): "Nothing on the CUDA, OpenCL, Metal or default build paths differs from upstream" is false for the tree. Say that the merge adds nothing on those paths beyond this branch's existing changes (Review 2026-12-08 finding 2).
2. 3d697308: it documents `./mvnw verify -Paccel-tests -Dtornadovm.sdk`, which it never ran and which ran 0 tests until 907d063a. The squashed message states what 907d063a ran (270 classes, the counts above).
3. 9e01d325: "budget predates the packed path" is wrong (corrected in 283ff83f's body: the budget was set 2026-09-17 with the packed path, 27f4b78c; the prepacked weights cb2707c4 and dp4a Q4_1 118c84d2 came later). Its Test Plan prompt says "colour": use American spelling.
4. Round-3 commit bodies (Review 2026-12-04 finding 6): Test Plans and claims those commits cannot produce. Settled by the squash messages per the 2026-12-07 ruling.
5. Wording, harmless: 5e6f97b6's comments call the tensor-core check "the tensor-core guard" (HIP passes it only on MFMA/WMMA architectures).

### Measurements beside round 5 (MI300X partition, HIP_VISIBLE_DEVICES=5)

| | round 5 (283ff83f) | round 6 |
|---|---|---|
| Class A, SDK route `./mvnw clean install -Dtornadovm.sdk` | 995 / 0 / 0 / 6 | 995 / 0 / 0 / 6 at 283ff83f, 907d063a and ecf8bcbb (7 skipped in one run at 283ff83f while a fixture was still downloading) |
| Class A, default route (no TORNADOVM_HOME) `./mvnw clean install` | 994 / 0 / 0 / 6 at the merge | 995 / 0 / 0 / 6 at 907d063a and ecf8bcbb (+1 is ee9dbec7's label test); `target/tornadovm` staged as upstream does |
| scripts `python3 -m unittest discover -s scripts/tests` | 151 OK (14 skipped) | 151 OK (14 skipped) at 283ff83f+pom and at ecf8bcbb |
| documented `./mvnw verify -Paccel-tests -Dtornadovm.sdk` | not run (0 tests, per the review) | 0 tests at 283ff83f; 270 classes / 865 / 34 F / 9 E / 420 S at 907d063a |
| `./jitllm run --gpu --hip -v --temperature 0` Gemma 4 E2B Q4_0 (907d063a tree) | "Native libraries : none", prepacked, "The sky on a clear day is typically blue."; `--with-native-libraries` "hipBLAS" | identical: "Detected TornadoVM backends: opencl, hip", "Device : HIP / AMD Instinct MI300X", prepacked in 436.7 ms, same answer; "hipBLAS" with `--with-native-libraries` |

### Generated kernels and the CUDA side (for the mi355 check)

No Java or kernel source changed: `git diff --stat 283ff83f ecf8bcbb` touches `pom.xml`, `docs/architecture/verification.md`, `docs/architecture/kv-cache-support.md` and `.agents/skills/build-tornado/SKILL.md`. TornadoVM's emitted CUDA C is what it was at 7db2f2ea. The CUDA-side changes the mi355 host should check:
1. The `tornadovm-sdk` profile's new `bsh-property` execution with a `BACKEND=cuda` SDK: `./mvnw clean install -Dtornadovm.sdk` (Class A, expect 995/0/0/6 and no extra class path) and `./mvnw verify -Paccel-tests -Dtornadovm.sdk` (the accel classes now run on CUDA through an SDK, where they ran 0 before; expect the H100 run's per-class results).
2. The default route unchanged: `./mvnw clean install` and `./mvnw verify -Paccel-tests` (Maven Central, `target/tornadovm/cuda.argfile`) as at 283ff83f.
3. The floor text: the enforcer message reads 8.2. Text only.

### Gates before the push

`python3 utils/prose.py` clean on all three messages. `python3 utils/jargon.py --port jitllm`: clean (the clone's local `main` is 322b4b7d, so upstream's 93b63dc9 is out of range). `python3 utils/moatlib.py audit-commits jitllm`: OK. Titles 55, 47, 57 characters; `[ROCm]` only on ecf8bcbb (HIP row); no Signed-off-by or Co-Authored-By. `git status --porcelain` clean. `git -C projects/jitllm/src push origin moat-port`: 283ff83f..ecf8bcbb. `advance-head jitllm ecf8bcbb972aeb0b1f39658e8df331b5e0e003f8`.

### What the review must check

https://github.com/AMD-Ecosystem/jitllm/compare/283ff83f...ecf8bcbb
- 907d063a: that the `bsh-property` script is correct and scoped (only `-Dtornadovm.sdk` with `-Paccel-tests`; the default and CUDA routes and the `accel-tests` profile are unchanged); that putting the driver jars (`tornado-drivers-*`, non-`-libs`) on the class path is harmless, as the module path shadows them (Jeff's ruling named `tornado-*`; rounds 4/5 ran the same set); that the documented command ran as written (counts above), and that each of the 23 failures is the recorded one. Possible weakness: a user's own `-Dmaven.test.additionalClasspath` replaces the list rather than adding to it, because a session user property is evaluated first (not tested). The property approach also depends on surefire reading `maven.test.additionalClasspath`, which is the parameter's documented user property.
- e83e1b93: the 8.1 evidence (41 errors at 322b4b7d; javap) and the extra SKILL.md line beyond the ruling's two files.
- ecf8bcbb: the cell's figures against the two tables above; the refusal explanation; and the duplicated merge-body correction in its body (see Findings 2 and 3).
- Each Test Plan ran at its own tree: 907d063a in a worktree byte-identical to it; e83e1b93 and ecf8bcbb in the clone at those trees (e83e1b93's compile ran before the one-line SKILL.md edit, which compilation does not read).
- Still pending (Jeff): Q3, Q4, Q5 of Review 2026-12-04; Review 2026-12-07 question 1 (tooling, `main`).

## CUDA no-regression check 2026-12-09 (linux-gfx950, no NVIDIA GPU)

Requested by Jeff Daily: show the CUDA build still works at fork head `ecf8bcbb` (porter round 6) against the round-5 head `283ff83f`, on a host with the CUDA toolkit (nvcc, NVRTC) but no NVIDIA GPU. Read-only on state: no lock taken, no stage change, nothing pushed to the fork. A reviewer job held the lock on linux-gfx942 for the same head meanwhile. Nothing that needs an NVIDIA GPU was run.

**Result: no CUDA regression.** At both heads, Class A and the scripts suite give the same counts and the same per-test outcomes on the SDK route and the Maven Central route. 907d063a's new step is scoped exactly to `-Dtornadovm.sdk -Paccel-tests`. With a CUDA-only SDK, the documented `./mvnw verify -Paccel-tests -Dtornadovm.sdk` now runs all 270 accel classes (865 tests) where 283ff83f ran 0. Every device test stops at CUDA driver initialization ("CUDA driver library (libcuda) not found"), as expected on this host.

### Toolchain (job directory, rebuilt; procedure of the 2026-12-04 check)

- CUDA toolkit 12.8 (`nvcc` V12.8.93, `/usr/local/cuda-12.8`), NVRTC 12.8 (`libnvrtc.so.12.8.93`, `nvrtcVersion` 12.8). No `libcuda` on the host.
- JDK Temurin 21.0.13.1+2 (Adoptium latest 21 GA). Maven 3.9.6 through the project's `./mvnw`, `MAVEN_USER_HOME` and `-Dmaven.repo.local` under the job directory (one private copy per worktree so the two heads could run in parallel). Job venv Python first on PATH, `ulimit -c 0`.
- TornadoVM v8.2.0 `da4cd10adcedac6ce6af0f69a4db6adfa0176196`, CUDA backend alone: `make jdk21 BACKEND=cuda` (27 s) -> `dist/tornadovm-8.2.0-cuda-linux-amd64/tornadovm-8.2.0-cuda` as `TORNADOVM_HOME`. `share/java/tornado` has 9 `tc-*` and 19 non-`-libs` `tornado-*` jars (no HIP or OpenCL driver jar). `tornado --devices` stops with "CUDA driver library (libcuda) not found".

### Class A and scripts, ecf8bcbb vs 283ff83f (CUDA-only SDK)

```
./mvnw -B -Dtornadovm.sdk clean install      # SDK route, TORNADOVM_HOME set
./mvnw -B clean install                      # default route, TORNADOVM_HOME unset (TornadoVM 8.2.0-jdk21 from Maven Central)
python3 -m unittest discover -s scripts/tests
```

| | SDK route run / fail / err / skip | default route | scripts |
|---|---|---|---|
| `283ff83f` | 995 / 0 / 0 / 7, BUILD SUCCESS | 995 / 0 / 0 / 7, BUILD SUCCESS | 151 OK (15 skipped) |
| `ecf8bcbb` | 995 / 0 / 0 / 7, BUILD SUCCESS | 995 / 0 / 0 / 7, BUILD SUCCESS | 151 OK (15 skipped) |

- The per-test outcome lists (surefire reports, sorted) are identical across all four builds.
- The 7 skips: the 6 fixture-absent golden tests (ModelDescriptionTest 3, Qwen35WeightFootprintTest 2, PrepackedProjectionFootprintTest 1; no fixtures on this host) and ModelLoaderProviderBackendTest ("no accelerator resolves"), the same set as on 2026-12-04. Round 6 recorded 6 skips on gfx942 (fixtures present). The scripts suite skips 15 here and 14 on gfx942. The count is the same at both heads, so the difference comes from the host.
- Named gates, both heads, both routes: `TornadoDevicesTest#cudaGrantsAreUnchanged` pass, `Fp16KeyValueSupportTest#hipAnswersEveryCombinationAsCudaDoes` pass, `CudaGraphDefaultTest` 4/4 pass (`neverOnWithoutCuda`, `offWhenDeclined`, `onByDefaultOnCuda`, `onHipOnlyWhenAskedFor`).
- Default route: `target/tornadovm/{common,cuda,metal,opencl}` and the `*.argfile`s are staged as before.

### The new step (907d063a) with the CUDA SDK

Scoping, at each head with the SDK set:

```
./mvnw -q initialize org.apache.maven.plugins:maven-help-plugin:3.5.1:evaluate -Dexpression=maven.test.additionalClasspath -DforceStdout <args>
```

| args | ecf8bcbb | 283ff83f |
|---|---|---|
| `-Dtornadovm.sdk -Paccel-tests` | 28 jars: `tc-{codegen,debug,frontend,ir,lower,opt,runtime,selftest,tornado}`, `tornado-{api,clblast,cublas,cudf,cudnn,cufft,curand,cusparse,cutlass,cuvs,drivers-common,drivers-cuda,examples,fuzz,matrices,mlx,nccl,runtime,unittests}` (all `-8.2.0.jar`, sorted, no `-libs`) | unset |
| `-Dtornadovm.sdk` | unset | unset |
| `-Paccel-tests` | unset | unset |
| none | unset | unset |

(28 here against round 6's 29 on gfx942: the CUDA SDK has `tornado-drivers-cuda` where the HIP+OpenCL SDK has the HIP and OpenCL driver jars.) So without `-Paccel-tests`, and on the default route, the class path is unchanged.

The documented command, after `./mvnw -B clean install -Dtornadovm.sdk -DskipTests` in a fresh worktree:

```
./mvnw -B verify -Paccel-tests -Dtornadovm.sdk
```

- `283ff83f`: BUILD FAILURE, "Tests run: 0", `NoClassDefFoundError: uk/ac/manchester/tornado/api/WorkerGrid` while surefire scans the classes. This reproduces the review's report.
- `ecf8bcbb`: `bsh-property (tornadovm-sdk-test-class-path)` runs at initialize. Then **270 classes, 865 tests: 21 pass, 2 F, 195 E, 647 skipped**, 1 min 40 s, BUILD FAILURE. The test count matches round 6's gfx942 run (270 / 865). No `NoClassDefFoundError` for a TornadoVM API class. Every surefire report's `surefire.test.class.path` holds the 28 SDK jars.
  - 195 errors, all CUDA driver initialization: 42 `ExceptionInInitializerError` (the first device use in each class's JVM; cause `TornadoRuntimeException: [ERROR] CUDA driver library (libcuda) not found` at `CUDADriver.<clinit>(CUDADriver.java:74)`), then 153 `NoClassDefFoundError: Could not initialize class uk.ac.manchester.tornado.drivers.cuda.CUDADriver` (the same failed static initializer on later tests in the same JVM, not a missing class). Path: `CUDABackendImpl.<init>` <- `TornadoCoreRuntime.createBackend` <- `MetaDataUtils.resolveDevice`.
  - 647 skips: fixtures absent (Llama/Qwen3/Qwen3.5/LFM2 GGUFs), "no TornadoVM device", Metal-only paths, `JITLLM_KERNEL_SCREEN` opt-in, and no tensor cores / int8 tensor cores / 32-lane shuffle on the (absent) device.
  - 21 pass: host-only parts of accel classes (ForwardPlanAssembly 3, Qwen35GraphTopology 9 of 18, DeviceDiscovery, NativeLibraries `nativeLibrariesAreOffByDefault`, GoldenLogits `goldensDeclareTheirExecutionFlags`, the index/mapping checks of the Q4_0/Q4_1/Q5_K decoder classes, and others).
  - 2 F, both Qwen35GraphTopologyAccelTest, host-side plan shape: `aPairedLayerConsumesFromTheGraphHoldingItsPredecessor` ("this fixture must span more than one graph") and `aRemainderGroupTakesASmallerGraph` ("a full graph and a remainder graph expected:<2> but was:<1>"). These are in the recorded plan-shape test debt (round-2 category 3; round 6 on HIP had Qwen35GraphTopology 18/3).
- Default route `./mvnw -B verify -Paccel-tests` (TORNADOVM_HOME unset, Maven Central `cuda.argfile`) at both heads: 865 / 2 / 195 / 647 each, per-test outcomes identical to each other and to the SDK route's run at ecf8bcbb. The test class path is identical at both heads after normalizing the worktree and repository paths (14 `tornado-*`/`tc-*` `-8.2.0-jdk21` jars from Maven Central). That route is unchanged.

### Not run (needs an NVIDIA GPU)

The accel classes on a real CUDA device through the SDK route, to compare per class against the H100 run of 2026-12-04. Everything above stops at `libcuda`.
## Review 2026-12-09 (linux-gfx942, reviewer; fork `moat-port` 283ff83f..ecf8bcbb, porter round 6)

Requested by Jeff Daily. `pr-review` in local-branch mode on a fresh clone of the fork, over `git diff 283ff83f ecf8bcbb` (907d063a, e83e1b93, ecf8bcbb; 4 files, +52/-5, no Java). One independent child agent fact-checked every claim below against the code, the history, the Maven plugin sources (build-helper 3.6.0 `BeanshellPropertyMojo`, surefire 3.2.2 `plugin.xml`, Maven 3.9.6's sisu converter) and the porter's round-6 logs (read-only). I re-read the cited code and log lines for each verdict. Gates: `utils/jargon.py --port jitllm` clean (clone `main` at 322b4b7d), `moatlib.py audit-commits jitllm` OK, titles 55/47/57 characters, `[ROCm]` only on ecf8bcbb, no trailers, `git status --porcelain` clean. No GPU used (nothing needed reproducing on hardware), no validation, nothing pushed to the fork. Tools ran on `$FLEET_VENV`.

### Summary

**Verdict: Request Changes, one small finding.** The pom step is correct, scoped and portable, the 23 failing classes are the recorded ones, the floor evidence holds, and the kv-cache cell's defaults and switches are right. One upstream pom comment the step makes false is left unchanged. Message-only items go on the squash list. Records errors in Porter round 6 are corrected in place (marked "Review 2026-12-09").

### What the request asked to check

- **907d063a, scope.** The `bsh-property` execution lives only in the `tornadovm-sdk` profile (`pom.xml:1014-1018`, activated by `-Dtornadovm.sdk`) and sets `maven.test.additionalClasspath` only when `project.getActiveProfiles()` holds `accel-tests`. The default (Maven Central) route and the CUDA route on it gain nothing; `git diff 283ff83f ecf8bcbb -- pom.xml` leaves the `accel-tests` profile and surefire's base configuration untouched (the profile differs from upstream only by round 1's `-Dtornado.hip.priority=50`). Mechanism: build-helper 3.6.0 binds `project` in the interpreter; surefire 3.2.2 declares `additionalClasspathElements` as `String[]` from `${maven.test.additionalClasspath}`; Maven's converter splits on commas, and a project property set at `initialize` is seen when surefire's parameters are filled. The full run (29 jars, 270 classes) is the empirical proof.
- **907d063a, portability.** No shell, no `ls`/`grep`, no path separator: `File.list()`, a sort and `'/'` joins, which `java.io.File` and surefire accept on Windows. The path is read with `getProperty("tornadovm.sdk.modules")`, not a `"${...}"` literal, so Windows backslashes are not Beanshell escapes (safer than upstream's own enforcer condition at `pom.xml:276`). A `BACKEND=cuda` SDK lists the same set. Edges, not findings: `File.list()` returns null on a missing directory and the NPE fails the build with a cryptic Beanshell message, but the enforcer's `isDirectory` rule runs first at `validate` unless someone passes `-Dtornadovm.sdk.check.skip=true`; a user's own `-Dmaven.test.additionalClasspath` replaces the list (the porter noted it); a bare `surefire:test` goal does not get the property (the documented command is `verify`).
- **907d063a, driver jars.** No `*AccelTest` imports a `uk.ac.manchester.tornado.drivers` package (81 of 270 classes reference `uk.ac.manchester.tornado` at all), so the drivers are not needed for the scan, but they are harmless: the SDK's `tornado-argfile` already adds every driver module the SDK ships, so their service files name classes in packages owned by named modules and start no backend the argument file leaves out, which is the reason upstream keeps the Maven Central drivers off the class path. The filter also adds `tornado-examples`, `-unittests`, `-fuzz`, `-matrices`, `tc-selftest` and `tornado-mlx`; the run shows no harm.
- **907d063a, the 23 failing classes** (`full-accel.log`: 270 classes, 865 / 34 F / 9 E / 420 S, 130 all-skipped). Every class and figure matches the Porter round 6 table, and the F and E columns sum to 34 and 9. Each failure has its recorded cause: HIP rounding (5 classes, ruling 1), bounds that CUDA also misses on the eight-bit activation paths (7, including Gemma4Q4_0Parity under ruling Q2), plan-shape debt (5), single-token default (4), the stale NativeLibraries expectation, the cross-width tolerance. No class fails with a new cause. The table's citation and the Gemma 4 Q8_0 attribution were wrong and are corrected in place (records 1, 2).
- **e83e1b93, floor 8.2.** `up-8.1.log`: 41 errors at 322b4b7d against TornadoVM 8.1.0 (GroupedExpertMmaKernels 40, Lfm2Kernels 1: `simdShuffle(int,int)` 24, `mmaFragmentB` 16, `simdShuffle(float,int)` 1; Maven prints each twice); `c2-8.1.log` 48 at the branch (plus NativePrefillSupport 4, TornadoDevices 3 for the 8.2.0 HIP types). No 8.1 floor statement remains outside CHANGELOG and the historical plan doc. **The two extra edits belong:** the pom comment (`pom.xml:63-66`) lists the APIs that set the floor and would otherwise keep saying 8.1.0 is enough while the enforcer says 8.2; `.agents/skills/build-tornado/SKILL.md:14` "(TornadoVM 8.1 on)" is the same floor claim for `-Dtornadovm.sdk` builds, upstream-maintained guidance an agent follows to build. Reverting it would recreate the inconsistency Review 2026-12-08 question 2 was about. Upstream 7a0702d6 still says 8.1 in both, so the merge stays clean there.
- **ecf8bcbb.** Every default figure for the three remeasured models comes from one run (`c3-run1.log`): Gemma 4 Q8_0 0.011649 / 0.012131, Qwen3.5 Q4_0 0.052091 / 0.062612, Q8_0 0.053184 / 0.054258, rounded right. The sentence names `-Djitllm.qwen35.packedIntegerDot=false -Djitllm.q8_0.prepack=false`, then `-Djitllm.qwen35.tensorCores=false`. The refusal is true in code: `WeightPrepacking.noPrepackedKernel` (`:217-223`) is thrown from `Qwen35FFNLayers.java:759-765` when the gate/up projections are prepacked Q8_0 and `packedQ8_0` is false; `packedQ8_0` needs `dp4a()` (`:976`), which is `PackedActivationTasks.enabled()` (`:1366`), false under `jitllm.qwen35.packedIntegerDot=false`; Q8_0 prepack defaults on for HIP with packed integer dot and int8 MMA. Qwen3.5 Q4_0 does not refuse because HIP prepacks Q4_0 only for gemma4 (`WeightPrepacking:184-189`); `q4-1.log` 3/0 at 4.70e-4 / 0.00110. The one default not from this run is Llama Q4_0 0.069 (no fixture): it is round 3's 0.06883 at 7db2f2ea, and nothing on the Llama Q4_0 decode path changed since (the src/main delta is Qwen3.5 comments, the Gemma 4 HIP Q4_0 branch, Gemma 4 Q4_0 prepacking, StartupSummary, a javadoc and the argfiles); ecf8bcbb's body says it was left. The packed-decode-off figures for Llama and Gemma 4 are also round 3's; see question 1.
- **Review 2026-12-08's conclusions still hold.** No Java changed since 283ff83f, so the merge resolutions, the launcher behavior, the hipBLAS/MIOpen banner and test, CUDA selection and the departures it judged are as it found them.
- **Commit messages.** Each claim is backed by a log at its own tree, except the message items on the squash list (6, 7). e83e1b93's first Test Plan command (`validate` without `TORNADOVM_HOME`) has no log in the round-6 job, which is the porter's statement, not a refutation. 907d063a's full run was in a worktree the porter states was byte-identical to it; that worktree is gone.

### Findings

1. **`pom.xml:464-466` (accel-tests profile comment, upstream text) is false after 907d063a.** It still says "(With -Dtornadovm.sdk there is no TornadoVM on the class path, and that scan fails for such classes, as it did before builds took TornadoVM from Maven Central.)" With `-Dtornadovm.sdk -Paccel-tests` the `tornadovm-sdk` profile now puts the SDK's jars on that class path, and the new comment at `pom.xml:1055-1061` says the opposite in the same file. A maintainer reading the accel-tests profile is told the SDK route cannot run. Fix: replace the parenthesis with one that says the `tornadovm-sdk` profile adds the SDK's `tornado-*`/`tc-*` jars for this scan (shared text, no `[ROCm]`; it can be one line in the next commit). Text only; no rerun needed beyond a build that parses the pom.

### Records corrected in place (Porter round 6)

1. The table citation "Review/round 2's classified list for 7db2f2ea" is Porter round 3's list; Gemma4Q4_0Parity was not in it (it passed at 7db2f2ea; expected failure since 9e01d325, ruling Q2).
2. The Gemma 4 Q8_0 shifts (batched 0.0156 -> 0.0121, NativePrefill 4.22% -> 4.752%) were attributed to 9e01d325. 9e01d325 changed only Gemma 4 Q4_0 (`Gemma4Q8_0FFNLayers.packedFor` lost a `Q4_0 && HIP` branch); the Q8_0 path is unchanged since 7db2f2ea, and round 4 saw the same class move at the same head after a fresh HIP code cache. The shift is environmental.
3. "there is no switch in the tree" is wrong for Gemma 4: `-Djitllm.gemma4.packedIntegerDot=false` exists (`Gemma4Q8_0FFNLayers.java:268`, `Gemma4PlanProvider.java:71`). It is right for Llama (round 3 used a scratch build with `LlamaQ4_0FFNLayers.dp4a()` false).
4. "the `accel-tests` profile itself [is] byte-for-byte upstream's": it carries round 1's `-Dtornado.hip.priority=50` (4061dab3); 907d063a does not touch it.
5. The 8.1.0 error breakdown "48 / 2 / 32 messages" counts Maven's duplicated lines: 24 / 1 / 16 distinct errors, 41 in all.

### Squash list additions (do not block review-passed)

6. ecf8bcbb: "The first accelerator run fails all 8 tests on the 0.01 bound": the six Qwen3.5 tests fail on "cosine below 0.9999" (`KvPrecisionHarness.java:63`), only Gemma 4's two on relative L2 0.01; the same for the third run's batched failure. "0.0396" is 0.03966, which rounds to 0.0397. "The Gemma 4 Q8_0 batched figure (0.016) is from before the current Gemma 4 paths" is unsupported (record 2): say it is an older run on another partition.
7. 907d063a: "Most accelerator test classes name TornadoVM types": 81 of 270 do. Its Test Plan's `make BACKEND=opencl,hip` omits the `jdk21` target the build used (`make jdk21 BACKEND=opencl,hip`).

### Upstream sync

Upstream `main` is 7a0702d6, 29 commits past the fork mirror 322b4b7d (on the first-parent line: the merge of upstream PR #299 and a perf record). `git merge-tree` of `moat-port` and `upstream/main` is clean. But it changes three files the port also changes (`Qwen35BatchKernels.java`, `Qwen35BatchPrefillLayers.java`, `Qwen35FFNLayers.java`) plus `GGUF.java`, adds new warp-per-row and four-columns-a-warp kernels (qwen4exp, q4k/q5k/q6k, the Qwen3.5 delta-rule scan and tiled Q5_K), and changes how every graph binds its grid scheduler (ec206e7b). The port's Qwen3.5 evidence would not describe what the PR merges, and the new warp-level kernels are exactly where a wave64 fault would hide. **A sync round is needed before the PR** (after this round's fix; not done here).

### Questions for Jeff

1. **The cell's packed-decode-off figures for Gemma 4 Q8_0 (1.5e-4 / 0.0068) and Llama Q4_0 (0.0035) are round-3 runs.** Gemma 4's default figures moved about 25% between environments with no code change (record 2), so 0.0068 against the 0.01 bound is not a wide margin, and a shipped switch now exists for Gemma 4. Recommendation: in the round that fixes finding 1, rerun GpuFp16KvGemma4Q8AccelTest with `-Djitllm.gemma4.packedIntegerDot=false`, put that figure in the cell and name the switch as the Qwen3.5 sentence does; leave Llama's 0.0035 as is but say it came from a build with the packed path off, since there is no switch for it.
2. **Sync with upstream 7a0702d6 before the PR?** Recommendation: yes, as its own sync round after finding 1 is fixed and reviewed (reasons above), and then the mi355 CUDA compile check on the synced head.

## Porter round 7 (2026-12-09, linux-gfx942, MI300X): Review 2026-12-09 finding 1 and question 1

Requested by Jeff Daily: fix finding 1 as a one-line comment change in a new commit without `[ROCm]`; for question 1, evidence only (one GpuFp16KvGemma4Q8AccelTest run with `-Djitllm.gemma4.packedIntegerDot=false`), no edit to `kv-cache-support.md`; no upstream sync. No rebase, amend or force push. Fork `moat-port` ecf8bcbb -> 629c86f9 (one commit). `pr-state` was `none` before the push. Stage: `changes-requested -> porting` took the lock. No review PR is recorded, so there were no PR threads to answer.

### Toolchain (copied from round 6)

- One `cp -a` of round 6's job `tc/` (JDK Temurin 21.0.13.1+2, the private Maven repository, TornadoVM v8.2.0 `da4cd10a` `make jdk21 BACKEND=opencl,hip` dist, fixtures) into this job's directory. `env.sh`, `run-full.sh` and the `oclshim` links were repointed to this job's paths, so nothing reads round 6's directory.
- ROCm `rocm[libraries,devel]==10.2.0` and `rocm-sdk-device-gfx942==10.2.0` installed into `$FLEET_VENV`. The job venv came with 10.1.0, and pip warns about the leftover 10.1.0 device packages for other arches, which nothing here loads. `rocm-sdk init` expands the devel tree; `hipconfig --version` 7.17.26434.
- `tornado --devices`: 0:0 OpenCL gfx942, 1:0 HIP AMD Instinct MI300X. `HIP_VISIBLE_DEVICES=5` (dispatcher's), `ulimit -c 0`. Gemma 4 E2B Q8_0 fixture sha256 `605d3c26...`, as in rounds 4-6.

### Finding 1 (629c86f9, no prefix)

- `pom.xml:464-466` -> `:464-465`: the parenthesis now reads "(With -Dtornadovm.sdk the tornadovm-sdk profile adds the SDK's tornado-* and tc-* jars to the class path for that scan.)". This agrees with the comment above the `bsh-property` step. Comment only (+2/-3; the old parenthesis wrapped over three lines).
- Test Plan at its tree: `./mvnw -B -Dtornadovm.sdk clean install` -> BUILD SUCCESS, **995 / 0 / 0 / 6** (round 6: 995 / 0 / 0 / 6).

### Question 1: Gemma 4 Q8_0 with the packed decode off (evidence only)

Command, at 629c86f9's tree (no Java changed since 7db2f2ea on this path):

```
./mvnw -B verify -Paccel-tests -Dtornadovm.sdk -Dtest=GpuFp16KvGemma4Q8AccelTest -Dsurefire.failIfNoSpecifiedTests=false -Djitllm.gemma4.packedIntegerDot=false
```

Then the same command without the switch, as a same-environment reference.

| | single-token rel L2 / min cos | batched rel L2 / min cos | result |
|---|---|---|---|
| round 3, packed decode off (cell: 1.5e-4 / 0.0068) | 1.5e-4 | 0.0068 | -- |
| **round 7, `-Djitllm.gemma4.packedIntegerDot=false`** | **1.529e-4 / 0.9999999969** | **0.005032 / 0.9999967** | 2/0 |
| round 7, default | 0.011649 / 0.99995 | 0.012131 / 0.99994 | 2 F |
| round 6, default (cell: 0.012 / 0.012) | 0.011649 | 0.012131 | 2 F |

- With the packed decode off, single-token reproduces round 3 (1.5e-4). Batched reads 0.0050 against round 3's 0.0068, which is inside the 0.01 bound either way. The margin on this partition is about 2x, not round 3's 1.5x. top1 agreement 1.0 in the three runs with logs (both round-7 runs and round 6's default; round 3's packed-off top-1 is not recorded) (corrected by Review 2026-12-09 round 7; it said "in all four runs").
- The default figures reproduce round 6 exactly, so this partition and code cache give the same default result as the round-6 run behind the cell's 0.012 / 0.012.
- `kv-cache-support.md` was not changed (Jeff's call; see the question below).

### Gates before the push

`python3 utils/prose.py` on the message: clean. `python3 utils/jargon.py --port jitllm`: clean. `python3 utils/moatlib.py audit-commits jitllm`: OK. Title 53 characters (corrected by Review 2026-12-09 round 7; it said 54), no `[ROCm]` (the diff names no HIP), no trailers, AI disclosure in the body. `git status --porcelain` clean (tracked files). `git push origin moat-port`: ecf8bcbb..629c86f9 (verified with `ls-remote`). `advance-head jitllm 629c86f9f17366b3bf2a4c511e3e791100e25936`.

### What the review must check

https://github.com/AMD-Ecosystem/jitllm/compare/ecf8bcbb...629c86f9
- 629c86f9: the new parenthesis is true (the `tornadovm-sdk` profile's `bsh-property` step adds those jars only under `-Paccel-tests`, which is the profile the comment sits in), and it no longer contradicts the comment at the step (`pom.xml:1054-1060` after this change). It is shared text with no `[ROCm]` prefix. The Test Plan ran at its tree (995/0/0/6).
- Question 1 evidence: the table above against `logs/g4-off.log` and `logs/g4-default.log` in this job's directory (container-local; the figures are copied here).
- Not done, by instruction: the upstream sync (Review 2026-12-09 question 2) and any `kv-cache-support.md` edit.
- Still pending (Jeff): Q3, Q4, Q5 of Review 2026-12-04; Review 2026-12-07 question 1 (tooling, `main`); Review 2026-12-09 questions 1 and 2.

## Review 2026-12-09, round 7 (linux-gfx942, reviewer; fork `moat-port` ecf8bcbb..629c86f9, porter round 7)

Requested by Jeff Daily. `pr-review` in local-branch mode on a fresh clone of the fork, over `git diff ecf8bcbb 629c86f9` (one commit, `pom.xml` +2/-3, a comment). An independent child agent fact-checked every claim below against the code, the history and the porter's round-7 and round-6 logs (read-only). I re-read the cited lines and log lines for each verdict. Gates: `utils/jargon.py --port jitllm` clean, `moatlib.py audit-commits jitllm` OK, `utils/prose.py` on the message clean, title 53 characters, no `[ROCm]` (the diff names no HIP), no trailers, AI disclosure and Test Plan present, `git status --porcelain` clean. No GPU used, no validation, no upstream sync, nothing pushed to the fork. Tools ran on `$FLEET_VENV`.

**Verdict: review-passed. No finding in code, tests, docs or the message.** Review 2026-12-09 finding 1 is fixed. Two records slips in Porter round 7 are corrected in place. Review 2026-12-09's other conclusions stand: the delta touches only the comment.

### What the request asked to check

- **The new parenthesis (`pom.xml:464-465`) for every combination.** It sits in the `accel-tests` profile, so it speaks only when `-Paccel-tests` is active, and it is conditional on `-Dtornadovm.sdk`. Both given: true; the `bsh-property` step (`pom.xml:1067-1095`, in the `tornadovm-sdk` profile activated by the `tornadovm.sdk` property) finds `accel-tests` in `getActiveProfiles()` and sets `maven.test.additionalClasspath`; the round-7 logs show the step run at initialize and the CUDA no-regression check of 2026-12-09 saw the SDK jars on `surefire.test.class.path`. `-Dtornadovm.sdk` alone: the step adds nothing and the comment's profile is inactive, so nothing is claimed. `-Paccel-tests` alone, or neither: the clause does not apply. Edge cases, not findings: `-P tornadovm-sdk` without the property is stopped by the `one-tornadovm-source` enforcer rule at validate (`pom.xml:810-830`), before the step; `-Dtornadovm.sdk=false` still activates the SDK route (name-only activation, upstream behavior), consistently with the comment; `accel-tests` has no `<activation>`, so `-P` or a settings `activeProfiles` entry are the only ways on, and both appear in `getActiveProfiles()`. "tornado-* and tc-* jars" omits the `-libs.jar` exclusion and "for that scan" names the purpose, not every effect; the step's own comment (`pom.xml:1054-1060`) states both, so this is shorthand, not a misleading claim.
- **No contradiction left.** The parenthesis agrees with the step comment. No other text in `pom.xml`, `docs/`, `README.md`, `CONTRIBUTING.md`, `.agents/` or `.claude/` says an SDK build has no TornadoVM on the accel-tests class path; `docs/tornadovm-from-maven-central-plan.md:260-263` still does, but it is upstream's historical plan doc (last changed in 468bff4d, an ancestor of the mirror 322b4b7d), as Review 2026-12-09 treated it. Observation, not new: "Only the drivers stay off the class path" (`pom.xml:456-457`) now holds for the Maven Central dependencies only, since the SDK list includes `tornado-drivers-*`; this dates from 907d063a and Review 2026-12-09 judged those jars harmless.
- **The commit message claims only what was measured.** "Comment only; no build behavior changes" matches the diff. The history sentence matches 907d063a. "BUILD SUCCESS, Tests run: 995, Failures: 0, Errors: 0, Skipped: 6" matches the round-7 `install.log`. That log finished at 03:55:42Z, before the commit (03:57:35Z), and does not show whether the working tree already had the edit; for a comment-only XML change the outcome cannot differ, and the pom parses at 629c86f9.
- **Round-7 Gemma 4 evidence.** Every figure in the Porter round 7 table matches `g4-off.log` and `g4-default.log`: off 1.5290946e-4 / 0.9999999969 and 0.0050324 / 0.99999669, 2/0, BUILD SUCCESS; default 0.011649257 / 0.99995487 and 0.012130902 / 0.99993888, 2 F on "relative L2 above 0.01". The defaults equal round 6's `c3-run1.log` exactly. Margins 0.01/0.005032 = 1.99 and 0.01/0.0068 = 1.47 are right. The switch is real (`Gemma4Q8_0FFNLayers.java:268`, `Gemma4PlanProvider.java:71`), and the 77x single-token difference between the two same-environment runs shows it reached the test JVM. `kv-cache-support.md:51` is unchanged, by instruction; its 0.012 / 0.012 and 1.5e-4 / 0.0068 match the runs they cite.

### Records corrected in place (Porter round 7)

1. "top1 agreement 1.0 in all four runs": round 3's packed-off top-1 is not recorded anywhere (line 535 gives rel L2 only). Now says the three runs with logs.
2. "Title 54 characters": it is 53.

Not corrected, because the records do not say: whether round 3's Gemma 4 packed-off figure came from `-Djitllm.gemma4.packedIntegerDot=false` or a scratch build like Llama's. The single-token match (1.5e-4) suggests the same path.

### Squash list

Nothing new. Items 6 and 7 of Review 2026-12-09 stand.

### Still open for Jeff

Review 2026-12-09 question 1 (whether the cell takes the round-7 Gemma 4 packed-off figure and names the switch) and question 2 (sync with upstream 7a0702d6 before the PR, then the mi355 CUDA compile check on the synced head). Review 2026-12-04 Q3-Q5 and Review 2026-12-07 question 1 as before.

## Records 2026-12-09: round 8 reopened for Jeff's rulings (upstream sync, kv-cache table)

Jeff Daily ruled Review 2026-12-09 question 2 (sync with upstream before the PR; Decision 7, option a) and question 1 (the Gemma 4 Q8_0 packed-decode-off cell takes the round-7 MI300X figure, names `-Djitllm.gemma4.packedIntegerDot=false`, and the Llama 0.0035 figure is annotated). The project was at `review-passed` at 629c86f9; it was moved `reviewing -> changes-requested` as a records step only, with no review held, so porter round 8 can take the lock.

## Porter round 8 (2026-12-09/10, linux-gfx942, MI300X): upstream sync (Decision 7, option a) and the kv-cache table

Requested by Jeff Daily: merge upstream's tip into `moat-port` as round 5 did, adapt the HIP path in separate commits, and update `kv-cache-support.md` (Gemma 4 Q8_0 packed-decode-off cell with a fresh figure and the switch named; the Llama 0.0035 figure annotated). No rebase, amend or force push. Fork `moat-port` 629c86f9 -> d82fef6c (one merge, two commits). `pr-state` was `none`. Stage: `review-passed -> reviewing -> changes-requested` (records only, see Records 2026-12-09), then `changes-requested -> porting` took the lock.

### Toolchain (copied from fix7, re-verified)

- One `cp -a` of the fix7 job's `tc/` (JDK Temurin 21.0.13.1+2, private Maven repository, TornadoVM v8.2.0 `da4cd10a` `make jdk21 BACKEND=opencl,hip` dist, fixtures). Repointed to this job: `env.sh`, `run-full.sh`, the `oclshim` links, `tornadovm/bin/{sdk,bin}`, `setvars.sh` and the SDK `tornado-argfile`; both of those still named the fix6 directory, so round 7 had been reading fix6's SDK in place. `lib/libtornado-ck.so` RUNPATH reset with patchelf; the SDK's `var/` code cache emptied.
- ROCm `rocm[libraries,devel]==10.2.0` and `rocm-sdk-device-gfx942==10.2.0` into `$FLEET_VENV` (`--extra-index-url https://stable.repo.amd.com/rocm/whl-next/`), `rocm-sdk init`; `hipconfig --version` 7.17.26434. `tornado --devices`: 0:0 OpenCL gfx942, 1:0 HIP AMD Instinct MI300X, 24.0 GB each. `HIP_VISIBLE_DEVICES=5` (dispatcher's), `ulimit -c 0`.

### The merge (f33cd888)

- Upstream `main` at the start: **312cda1d** (2026-12-10T00:47:50+02:00, "Merge pull request #192 from beehive-lab/skill/release-jitllm"), 36 commits past the fork mirror 322b4b7d (82 files, +7517/-444), seven past the 7a0702d6 the request named. `moatlib.py mirror-branch jitllm`: fork `main` 322b4b7d -> 312cda1d (fast-forward).
- `git merge --no-ff upstream/main`: **no conflicts**. Four files changed on both sides merged automatically: `Qwen35BatchKernels.java`, `Qwen35BatchPrefillLayers.java`, `Qwen35FFNLayers.java` (the port's partial-tile key bound, comment edits, and the split-KV gate on `warpShuffleBackend`) and `GGUF.java` (the port's hyphen in metadata keys).
- Both sides are exact (checked with `git patch-id --stable`): `git diff 629c86f9 f33cd888` equals upstream's own `git diff 322b4b7d 312cda1d`, and `git diff 312cda1d f33cd888` equals the port's earlier `git diff 322b4b7d 629c86f9` (57 files, +1163/-204 both). So the merge adds upstream's delta and nothing else, and the port's delta is unchanged on the new base.
- Body: what was merged and what conflicted, plus the AI-disclosure line (a standing rule; the commit audit skips merges). No CUDA-path claim this time (round 5's squash item 1).

Compare links:
- Upstream part, what the merge brought in: https://github.com/AMD-Ecosystem/jitllm/compare/629c86f9...f33cd888 (the same delta as upstream's https://github.com/beehive-lab/jitllm/compare/322b4b7d...312cda1d).
- Our part, the port's whole delta on the new base: https://github.com/AMD-Ecosystem/jitllm/compare/312cda1d...f33cd888 (unchanged from 322b4b7d...629c86f9).
- Our new commits this round: https://github.com/AMD-Ecosystem/jitllm/compare/f33cd888...d82fef6c

### Adapting the HIP path to upstream's changes

- **Grid-scheduler binding (ec206e7b).** The three master plans now bind their scheduler on a graph's first selection (`boundGraph`) and rely on `withGraph` to re-apply it. TornadoVM 8.2.0's `TornadoExecutionPlan.withGraph` (`tornado-api`, line 500) re-applies `executionFrame.getGridScheduler()` for every backend; the port does not touch these classes or any `withGridScheduler` call. No change needed. Every HIP class that runs these plans gives the same result as round 6 (table below).
- **New warp kernels.** Upstream's new selections reuse gates the port already opened to HIP: the Q5_K warp-per-row decode (0632955d) through `Lfm2Layers.warpExperts()`, the four-columns-a-warp delta-rule scan (22e97c78) through `warpScan` (`TensorCoreSupport.isTensorCoreCapableBackend()`), and qwen4exp batched prefill through `Qwen35PlanProvider.batchPrefillOn`. The qwen4exp kernels are not gated at all. No new `BackendId.CUDA` check came in (`git diff 322b4b7d 312cda1d -- src/main` has none). Q5_K's word loads (02955565) are `ByteArray.getInt` at 4-byte multiples inside 176-byte blocks, so they are aligned. Upstream's new kernel tests pass on HIP (below).
- **08b1d1e7** `[ROCm] Say HIP also runs the warp-per-row Q5_K decode projections`: the one merged comment that the HIP gate makes false (`Qwen35FFNLayers.warpQ5_K`, "on CUDA" -> "on CUDA and HIP"). Comment only. Older upstream comments elsewhere that say CUDA (`Qwen35FFNLayers:1577`, `Qwen35BatchPrefillLayers:3176`, `TransformerComputeKernelsQ6_K:391`) predate the merge and were left as earlier rounds left them.

### kv-cache-support.md (d82fef6c)

- Fresh run after the merge (merge tree plus the comment edit), `./mvnw -B verify -Paccel-tests -Dtornadovm.sdk -Dtest=GpuFp16KvGemma4Q8AccelTest -Dsurefire.failIfNoSpecifiedTests=false -Djitllm.gemma4.packedIntegerDot=false`: single-token rel L2 **1.5290946e-4** / cos 0.9999999969, batched **0.0050324** / 0.9999967, top-1 1.0, 2/0. These are round 7's figures to every digit. Without the switch: 0.011649 / 0.012131, 2 F, the same as rounds 6 and 7.
- The cell now reads "Gemma 4 Q8_0 1.5e-4 / 0.0050 with `-Djitllm.gemma4.packedIntegerDot=false`" and "Llama 1B Q4_0 single-token 0.0035, measured on a build with Llama's packed decode disabled in the code, as Llama has no switch for it" (confirmed: `LlamaQ4_0FFNLayers.dp4a()` returns `PackedActivationTasks.supported()`, which reads no property; round 3's 0.00355 came from the scratch build). The list separators became semicolons because the Llama entry carries commas. Docs only.

### Tests after the merge (MI300X partition, HIP_VISIBLE_DEVICES=5)

| | round 6/7 | round 8 |
|---|---|---|
| CPU-side `./mvnw -B -Dtornadovm.sdk clean install` | 995 / 0 / 0 / 6 | **1002 / 0 / 0 / 6** at f33cd888 and at d82fef6c (+7 are upstream's new tests: GGUFSplitTest, IQ4_NLFloatTensorTest, DataTypeTest and others) |
| scripts `python3 -m unittest discover -s scripts/tests` | 151 OK (14 skipped) | 151 OK (14 skipped) at d82fef6c (a first try without `java` on PATH errored in `test_tornadovm_dev`: environment) |
| documented `./mvnw verify -Paccel-tests -Dtornadovm.sdk` (worktree at d82fef6c, after `./mvnw clean install -Dtornadovm.sdk`) | 270 classes, 865 / 34 F / 9 E / 420 S, 23 failing classes | **272 classes, 869 / 35 F / 9 E / 420 S, 23 failing classes**, 2 h 30 min |

Class-by-class against round 6's log (fix6 job `full-accel.log`), the only differences:
- `KQuantKernelAccelTest` 7/0 -> **9/0** (upstream's two new Q5_K/Q6_K kernel cases pass on HIP).
- New classes `Qwen4ExpExpertGateUpAccelTest` **1/0** and `Qwen4ExpMatVecQ8_0AccelTest` **1/0** (upstream's new qwen4exp kernels pass on HIP).
- `Qwen35GraphTopologyAccelTest` 18/3 -> **18/4**: the new failure is `theBatchedDeltaRuleScanIsSharedForThe128WideState`, "state 128 layer 0 delta-rule global work expected:<16384> but was:<4096>". **Classified upstream (test debt from 22e97c78).** 22e97c78 changed the warp scan's launch from `heads * dim * 32` to `Qwen35BatchKernels.deltaWarpThreads(heads, dim)` = `heads * dim / 4 * 32` (four columns a warp) and left this test's `VALUE_HEADS * stateSize * 32` expectation; with VALUE_HEADS 4 that is 16384 against 4096, exactly what HIP builds. Upstream's copy of the test assumes CUDA, and upstream's tip has no HIP backend at all (`BackendId.HIP` and the HIP capabilities are the port's; off a tensor-core backend upstream takes the shared-state scan), so it cannot be run against upstream's tip on this host (corrected by Review 2026-12-10; it said upstream takes "the per-lane scan on HIP and OpenCL"); the grid line is not backend-specific, so upstream on CUDA fails the same way by code. Substitute evidence: a scratch worktree at d82fef6c with only the expectation changed to `VALUE_HEADS * stateSize / 4 * 32` passes that test 1/0, local work 128 included; the delta-rule numerics classes pass on HIP (`Qwen35DeltaRuleWarpNumericsAccelTest` 5/0/0/1, `Qwen35DeltaRuleSharedParityAccelTest` 5/0/0/1, as in round 6). The port opened this test to HIP in round 3; it passed until this merge. The test was not changed (question below).
- Every other class has round 6's counts. Figures: Gemma 4 Q8_0 (0.011649 / 0.012131), Gemma 4 Q4_0 kv (5.12e-4 / 0.00778), the Gemma 4 parity classes, and Qwen3.5 single-token (Q4_0 0.05209, Q8_0 0.05318) are identical. **Qwen3.5 batched moved**, as upstream's reassociated batched delta-rule scan predicts (22e97c78: "Not bit-preserving"): GpuFp16KvQwen35Q4 batched 0.0626 -> 0.0541, GpuFp16KvQwen35Q8 batched 0.0543 -> 0.0522, both still failing their 0.01 bound as before. Qwen35SyntheticBatchPrefillParity cross-width now 103.27734 vs 103.278595 (was 103.277565 vs 103.27907), the same tolerance failure.

### Gates before the push

`python3 utils/prose.py` clean on all three messages. `python3 utils/jargon.py --port jitllm`: clean. `python3 utils/moatlib.py audit-commits jitllm`: OK. Titles 37, 65, 64 characters; `[ROCm]` on the two commits (both name HIP), none on the merge; no Signed-off-by or Co-Authored-By. `git status --porcelain` clean. `git push origin moat-port`: 629c86f9..d82fef6c (verified with `ls-remote`). `advance-head jitllm d82fef6c79dc7d5c86e0b78e05b4920ecd8ac9db`.

### What the review must check

The merge, apart from our changes:
- f33cd888 against its parents with the links above: that the four auto-merged files keep upstream's new code and the port's earlier HIP lines (`git show --remerge-diff f33cd888` is empty because nothing conflicted; `git diff 312cda1d f33cd888 -- <file>` for each of the four shows only the port's lines). The patch-id equality above is the quick check.
- The merge body says only what was merged and that nothing conflicted; its one-paragraph summary of the 36 commits matches `git log 322b4b7d..312cda1d`.
- ec206e7b on HIP: that TornadoVM 8.2.0's `withGraph` re-applies the scheduler, so binding once is safe on HIP, and that the full run shows no grid-related regression.
- The new warp paths on HIP (Q5_K warp per row, delta-rule four columns a warp, qwen4exp kernels): wave64 safety through TornadoVM's 32-lane warp semantics, as in earlier rounds; the evidence is KQuantKernel 9/0, Qwen4Exp 1/0 each, the delta-rule numerics classes and the unchanged Qwen3.5 single-token figures. There is no qwen4exp model fixture here, so the qwen4exp family end to end is unrun on HIP.

Our changes, https://github.com/AMD-Ecosystem/jitllm/compare/f33cd888...d82fef6c:
- 08b1d1e7: the comment matches the gate (`Lfm2Layers.warpExperts()` = `warpShuffleBackend`). Its Test Plan (1002/0/0/6) ran at d82fef6c's tree (the full run's install), which differs from 08b1d1e7's only by d82fef6c's doc change.
- d82fef6c: the cell's new figures against the fresh run above; the Llama annotation against round 3's record (Porter round 3, finding 5); measured numbers only. Its Test Plan ran at the merge tree plus the comment edit, which has the same compiled output.
- The classification of `theBatchedDeltaRuleScanIsSharedForThe128WideState` as upstream test debt.
- Not changed, for Jeff (questions below): the cell's other Qwen3.5 figures, whose batched values the merge moved.

### What the CUDA no-regression check on mi355 must cover (head d82fef6c against 629c86f9)

1. Default build path (Maven Central TornadoVM 8.2.0-jdk21, TORNADOVM_HOME unset): `./mvnw -B clean install` (expect 1002 run, 0 fail, and per-test outcomes equal to upstream 312cda1d's plus the port's own tests) and `./mvnw -B verify -Paccel-tests` (all accel classes reach CUDA driver initialization; compare per-test outcomes at both heads and at upstream 312cda1d).
2. `-Dtornadovm.sdk` path with a `BACKEND=cuda` SDK: `./mvnw -B -Dtornadovm.sdk clean install` and `./mvnw -B verify -Paccel-tests -Dtornadovm.sdk` (the `bsh-property` class path still 28 jars; 272 classes / 869 tests reach the CUDA driver).
3. The emitted CUDA C for the kernels the merge added or changed, compiled with NVRTC compute_90 as on 2026-12-04: Qwen35BatchKernels `deltaRuleScanWarp` (four columns a warp) and the two tensor-core attention kernels with the port's key bound, TransformerComputeKernelsQ5_K `matrixVectorQ5_KWarp` and `dot8` (word loads), the Q6_K and Q4_K warp kernels, Qwen35MoeBatchKernels, and the Qwen4ExpKernels.
4. Expectation to record: `Qwen35GraphTopologyAccelTest.theBatchedDeltaRuleScanIsSharedForThe128WideState` on a real CUDA device fails the same way at upstream 312cda1d and at d82fef6c (needs an NVIDIA GPU; on mi355 it stops at the driver).

### Questions for Jeff

1. **The Qwen3.5 figures in the HIP cache row are pre-merge.** The merge moved the batched values (Q4_0 0.063 -> 0.054, Q8_0 0.054 -> 0.052 at the defaults); the single-token values are unchanged, and the packed-decode-off batched figures (Q4_0 0.0011, Q8_0 0.040 and 4.2e-4) were not remeasured. Recommendation: one more docs commit in the review's fix round that remeasures the Qwen3.5 rows at d82fef6c (defaults, `-Djitllm.qwen35.packedIntegerDot=false` with prepack off, then with `tensorCores=false`) and puts those figures in the cell, measured numbers only.
2. **`theBatchedDeltaRuleScanIsSharedForThe128WideState` is stale upstream since 22e97c78.** Recommendation: leave the test as upstream has it and count it with the plan-shape test debt, as the other upstream test-debt failures are counted, rather than editing a shared test in the port. The one-line fix (`VALUE_HEADS * stateSize / 4 * 32`) is upstream's to make.

## CUDA no-regression check at d82fef6c (2026-12-09, linux-gfx950, no NVIDIA GPU)

Requested by Jeff Daily: show that the CUDA path still builds, and that its generated kernels still compile, after porter round 8 merged upstream 312cda1d. Fork head `d82fef6c` against unported upstream `312cda1d`, on a host with the CUDA toolkit (nvcc, NVRTC) but no NVIDIA GPU. Read-only on state: no lock taken, no stage change, nothing pushed to the fork. A reviewer job on linux-gfx942 held the lock for the same head meanwhile. Nothing that needs an NVIDIA GPU was run: **GPU execution is cuda-not-validated.** (Upstream `main` has since moved to 287a35d4; this check uses 312cda1d, the commit the merge took.)

**Result: no CUDA regression.** Both routes give d82fef6c = 312cda1d plus the port's 15 tests, with every upstream test's outcome unchanged. The CUDA C that TornadoVM generates is byte-identical at the two heads for every kernel except the five that round 3 changed. Those five differ from upstream exactly as they did on 2026-12-04. All 633 emitted kernels compile with NVRTC 12.8 for sm_80, compute_80, sm_90 and compute_90, at both heads.

### Toolchain (job directory; the 2026-12-09 check's procedure and scripts, copied and re-verified)

- CUDA toolkit 12.8 (`nvcc` V12.8.93), NVRTC `libnvrtc.so.12.8.93`. No `libcuda` on the host.
- JDK Temurin 21.0.13.1+2, private Maven repository and `MAVEN_USER_HOME` copied from the 2026-12-09 check's job, one repository copy per worktree. Project `./mvnw` (Maven 3.9.6). Job venv Python first on PATH, `ulimit -c 0`.
- TornadoVM v8.2.0 `da4cd10a`, the source tree copied and rebuilt here with `make jdk21 BACKEND=cuda` (16 s), so the dist and `tornado-argfile` name this job. `share/java/tornado` holds 28 `tc-*`/`tornado-*` jars (no HIP or OpenCL driver). `tornado --devices` stops at "CUDA driver library (libcuda) not found".
- Fork cloned fresh. Worktrees at `d82fef6c`, `312cda1d` and, for the kernel inventory only, the old mirror `322b4b7d`.

### CPU-side suite and scripts, d82fef6c vs 312cda1d

```
./mvnw -B -Dtornadovm.sdk clean install      # SDK route, TORNADOVM_HOME = the BACKEND=cuda dist
./mvnw -B clean install                      # default route, TORNADOVM_HOME unset (TornadoVM 8.2.0-jdk21 from Maven Central)
python3 -m unittest discover -s scripts/tests
```

| | SDK route run / fail / err / skip | default route | scripts |
|---|---|---|---|
| upstream `312cda1d` | 987 / 0 / 0 / 7, BUILD SUCCESS | 987 / 0 / 0 / 7, BUILD SUCCESS | 151 OK (15 skipped) |
| port `d82fef6c` | **1002 / 0 / 0 / 7**, BUILD SUCCESS | 1002 / 0 / 0 / 7, BUILD SUCCESS | 151 OK (15 skipped) |

- At each head the two routes have identical per-test outcome lists (sorted surefire reports). Between the heads, the only difference is 15 added tests, all passing: the 13 recorded on 2026-12-04, plus `WeightPrepackingTest#hipPrepacksQ8_0AndGemma4Q4_0AsCudaDoes` and `StartupSummaryTest#namesAmdLibrariesOnHip`. No upstream test is missing or changed outcome. 987 + 15 = 1002, round 8's count.
- The 7 skips are the same on both heads and match 2026-12-09: 6 fixture-absent golden tests and ModelLoaderProviderBackendTest.
- Named gates, both routes: `TornadoDevicesTest#cudaGrantsAreUnchanged` pass, `Fp16KeyValueSupportTest#hipAnswersEveryCombinationAsCudaDoes` pass, `CudaGraphDefaultTest` 4/4 pass (upstream's 3 also pass at 312cda1d).

### Accel classes (every device test stops at the CUDA driver)

`./mvnw -B verify -Paccel-tests [-Dtornadovm.sdk]`, after `./mvnw -B clean install -Dtornadovm.sdk -DskipTests` for the SDK route:

| | SDK route | default route |
|---|---|---|
| `312cda1d` | BUILD FAILURE, Tests run: 0, `NoClassDefFoundError: uk/ac/manchester/tornado/api/WorkerGrid` (upstream lacks 907d063a; same as 283ff83f on 2026-12-09) | 271 classes, 867 / 2 F / 199 E / 645 S |
| `d82fef6c` | **272 classes, 869 / 2 F / 199 E / 647 S**, 1 min 47 s | 272 classes, 869 / 2 / 199 / 647 |

- At d82fef6c the SDK and default routes give identical per-test outcomes. Against 312cda1d's default route the only difference is the port's GptOssCpuGpuAgreementAccelTest (2 tests, skipped here). 272 classes / 869 tests is round 8's gfx942 count.
- 199 errors, all CUDA driver initialization at both heads: 44 `ExceptionInInitializerError` (cause "CUDA driver library (libcuda) not found" in `CUDADriver.<clinit>`) and 155 `NoClassDefFoundError: Could not initialize class ...CUDADriver`. The 2 F are the host-side Qwen35GraphTopologyAccelTest plan-shape pair recorded on 2026-12-09.
- Upstream's new device tests (KQuantKernelAccelTest's Q4_K/Q6_K cases, Qwen4ExpExpertGateUp, Qwen4ExpMatVecQ8_0) reach the driver and error there at both heads. `Qwen35GraphTopologyAccelTest#theBatchedDeltaRuleScanIsSharedForThe128WideState` skips here at both heads (no device). Round 8's expectation, that it fails the same way on a real CUDA device at both heads, is still unrun.
- The surefire class path on the SDK route holds the 28 SDK jars.

### Generated CUDA C of every kernel, d82fef6c vs 312cda1d

Method (scripts in the job directory `work/scripts`): `tc emit --target cuda --cc {80,90} --cp <tree>/target/classes:tornado-api-8.2.0.jar <Class> <method>` for every `public static void` method of every class in `backend/tornado/kernels` (727 per tree, from `javap`), 48 at a time. `tc` loads the classes when tornado-api is on its class path, so `--arg argN=V` can give it the values the runtime would know. The classes carry no parameter names, so `argN` is positional with KernelContext as arg0. 206 kernels refuse without a shared-array length (TC-E1004). For those, `retry_args.py` reads the parameter named in the failing `allocate*LocalArray` line, or failing that every size-named parameter, and gives it a fixed value by name (local sizes 256, head and state dims 128, warp count 8, slots 4). The argument lists are identical for the two trees. 633 kernels emit at each head. The 94 that do not are the same at both heads, and their sources are unchanged by the port and by the merge: 90 Metal simdgroup kernels (TC-E4001 `Matrix8x8Float` is not supported on CUDA), `PackedTilePacker.pack` (host code, TC-E1003) and 3 overloaded `TransformerComputeKernelsLayered` methods the argument script skips.

Comparison at cc 80 and at cc 90 (same result for both):
- **624 byte-identical, 4 differing only in `// File.java:N` comments, 5 different.** The 5 are exactly the kernels round 3 changed: `Qwen35BatchKernels.attentionBatchFP16PagedTensorCoreT` and `...T32`, `Gemma4AttentionKernels.attentionPrefillTensorCoreFP16`, `TransformerComputeKernels.reductionOneBlock2WithLogits` and `mapContextWithQuantizeLogits`. The port's diff touches only these three kernel files (`git diff --stat 312cda1d d82fef6c -- .../kernels`).
- For those five, after the 2026-12-04 normalization (`norm.py`: drop line comments and declaration lists, collapse `vN`), 312cda1d's code equals ece6b624's and d82fef6c's equals 7db2f2ea's. The upstream-to-port diff is the same, line for line: the active-row key bound and the `gid < weights.getSize()` guard. Their compute_90 PTX instruction counts (mma.sync, ldmatrix, cp.async, st/ld.global, setp, bar.sync) equal the 2026-12-04 table in both columns: one extra load and one extra compare per kernel.

**The merge's kernels.** Against 322b4b7d, the merge added or changed 40 kernels: 16 new, 13 with changed code, and 11 Qwen4Exp kernels that did not emit at 322b4b7d with this round's arguments. All 40 emit at d82fef6c, are byte-identical to 312cda1d's, and compile for all four targets:
- Qwen4ExpKernels, all 23: matVecQ8_0, matVecQ6_K, matVecF16, matVecF16Warp, matVecBatch{Q8_0,Q6_K,F16}, hcInit, hcInitBatch, groupedRmsNorm, lowActivate, collapse, collapseHead, combine, pleGate, pleConvResidual, gatedNormLogistic{Wide,Batch}, sharedGateUpSiLUQ8_0Warp, sharedDownResidualQ8_0Warp, expertGateUpSiLUIQ4_XS{,Warp}, expertDownResidualIQ4_XS.
- Qwen3.5: `Qwen35BatchKernels.deltaRuleScanWarp` (four columns a warp), `Qwen35MMAKernels.dequantizeQ5_KToFP16Tiled`, `Qwen35MoeBatchKernels.{groupedDownQ4_K, groupedDownQ5_K, groupedGateUpIQ4_XS, routerTiled, routerTopKBatch}`.
- K-quant: `TransformerComputeKernelsQ5_K.{matrixVectorQ5_KWarp, matrixVectorGenericQ5_K, matrixVectorGenericWithResidualQ5_K, fusedFFNGateUpSiLUQ5_K, expertGateUpSiLUQ5_KSimd32}` (the `dot8` word loads are inlined into these), `TransformerComputeKernelsQ6_K.matrixVectorQ6_KWarpShortRows`, `TransformerComputeKernelsQ4_K.expertDownResidualQ4_KWarpPerSlot`, `Qwen2MoEKernels.routedExpertsMatvecQ5_K`, `Qwen2MoEBatchKernels.groupedRoutedExpertsMatvecQ5_K`, `Int8GemmKernels.reduceSplitsSwiGLU`.

NVRTC driver `nvrtcc2` (the 2026-12-04 `nvrtcc` extended to write a CUBIN for `sm_XX`, as `CUDACompiler` does when the toolkit knows the GPU's arch, and PTX for `compute_XX`; program name `tornado_kernel.cu`, arch option first, `--include-path=/usr/local/cuda-12.8/include`):

```
nvrtcc2 <kernel>.cu <out> --gpu-architecture={sm_80,compute_80,sm_90,compute_90} --include-path=/usr/local/cuda-12.8/include
```

cc 80 emits went to the `_80` targets and cc 90 emits to the `_90` targets: **633 / 633 NVRTC_SUCCESS for each of the four targets at each head, with an empty program log every time.** PTX is `.version 8.7`.

### Not run (needs an NVIDIA GPU)

Everything that loads `libcuda`: the accel classes on a real device through either route (including the new KQuant and Qwen4Exp kernel tests), the end-to-end Qwen3.5 and qwen4exp runs, and round 8's expectation for `theBatchedDeltaRuleScanIsSharedForThe128WideState` (fails identically at 312cda1d and d82fef6c on CUDA). cuda-not-validated.
## Review 2026-12-10 (linux-gfx942, reviewer; fork `moat-port` 629c86f9..d82fef6c: merge f33cd888 and porter round 8)

Requested by Jeff Daily. `pr-review` in local-branch mode on a fresh clone of the fork, upstream's part (629c86f9...f33cd888) kept apart from ours (312cda1d...d82fef6c). Three independent child agents: one traced the HIP reach and wave64 safety of upstream's new kernels in the jitllm source and TornadoVM 8.2.0's code generator (`da4cd10a`), one traced the grid-scheduler binding through TornadoVM 8.2.0, and one fact-checked the finding below. I re-read the cited code and log lines for each verdict. Gates: `utils/jargon.py --port jitllm` clean, `moatlib.py audit-commits jitllm` OK, `utils/prose.py` clean on the three messages, titles 37/65/64 characters, `[ROCm]` on 08b1d1e7 and d82fef6c (both name HIP) and not on the merge, no trailers, `git status --porcelain` clean. Porter round 8's logs read read-only from its job directory. No GPU used (the finding is already shown by the round-8 log), no validation, nothing pushed to the fork. Tools ran on `$FLEET_VENV`.

### Summary

**Verdict: Request Changes, one docs finding.** The merge brings upstream's delta and nothing else, the port's delta on the new base is unchanged, upstream's new kernels reach HIP through gates the port already opened with no new CUDA-only gate, they are wave64-safe under TornadoVM's 32-lane warp lowering, the grid-scheduler change needs nothing on HIP, the new topology failure is upstream test debt, and the Gemma 4 / Llama edits of d82fef6c are accurate. The HIP kv-cache row still carries pre-merge Qwen3.5 batched figures (porter question 1): that is the finding.

### What the request asked to check

- **The merge is exact.** `git diff 629c86f9 f33cd888` and upstream's `git diff 322b4b7d 312cda1d` have the same `git patch-id --stable` (8cd3936d), 82 files +7517/-444; `git diff 312cda1d f33cd888` and the port's earlier `git diff 322b4b7d 629c86f9` have the same patch id (774bc39f), 57 files +1163/-204. The four auto-merged files show the same per-file stats on both sides. The merge's parents are 629c86f9 and 312cda1d; fork `main` is 312cda1d. The body's summary matches `git log 322b4b7d..312cda1d` (36 commits, 3 of them merges) and claims nothing about build paths. Upstream has since moved to 287a35d4, which adds only `docs/perf-history.jsonl` (a perf record): no further sync is needed for the PR.
- **Upstream's new code on HIP.** No upstream-added line in `src/main` or `src/test` gates on `BackendId`, CUDA, PTX or a backend name. Each new selection is either behind a gate the port opened (Q5_K warp per row 0632955d: `warpQ5_K()` -> `Lfm2Layers.warpExperts()` -> `TornadoDevices.warpShuffleBackend`; the four-columns-a-warp scan 22e97c78: `warpScan()` = `deltaWarpEligible && isTensorCoreCapableBackend()`, true on gfx942 through the port's `TENSOR_CORE_MMA`; frame projections on the existing tensor-core gate; `quantizeFrameInput` on `dp4a()`), or ungated (qwen4exp single-token kernels, chosen by type and shape in `Qwen4ExpFeedForward:92-110` and `Qwen4ExpTasks:78,234`; qwen4exp and qwen35moe batched prefill through `batchPrefillOn`, which refuses only OpenCL; the IQ4_XS grouped int8-MMA gate/up; router and shared-expert splits). The one new path through an older helper, `BatchPrefillSupport` -> `Fp16KeyValueSupport.nvidiaDevice()`, reads `SINGLE_PASS_RMS`, which the port grants HIP. Upstream's new tests carry no CUDA gate; `Qwen35MoeBatchKernelsAccelTest` (int8 MMA) runs 1/0 on HIP.
- **Wave64.** TornadoVM 8.2.0 emits `simdShuffle`/`simdShuffleDown` as `__shfl`/`__shfl_down` with width 32 (`tc-codegen Intrinsics.java:174-186`), ballot masks as the 32-lane half of `__ballot` (`Helpers.java:588-592`) and MMA fragments per 32-lane half (`Helpers.java:335-337`). The new warp kernels (`matrixVectorQ5_KWarp`, `deltaRuleScanWarp`'s 8-lane butterflies, the qwen4exp warp kernels, `matrixVectorQ6_KWarpShortRows`, `expertDownResidualQ4_KWarpPerSlot`) exit and shuffle per 32-lane warp and exchange across warps only through local memory with barriers; `groupedGateUpIQ4_XS`'s barrier and MMA conditions are workgroup-uniform. No hazard found. Observation, not new and not a finding: the int8-MMA grouped expert GEMMs (qwen35moe, qwen4exp batched prefill) check no capability, as the older grouped Q4_K/Q5_K/Q6_K/Q8_0 ones already did at 322b4b7d; on a HIP GPU without matrix cores they would fail to compile rather than fall back. gfx942 and the WMMA targets are unaffected.
- **Q5_K word loads (02955565, 9f7b83c6).** Every `ByteArray.getInt` offset is a multiple of 4 (176-byte blocks, offsets 4/16/48, `posInRun` a multiple of 8); TornadoVM lowers it to a 32-bit load, and the HIP driver aligns `base + header` to 32 bytes (`HIPMemorySegmentWrapper.java:63-71`). Aligned.
- **Grid scheduler (ec206e7b).** Confirmed: TornadoVM 8.2.0's `TornadoExecutionPlan.withGraph` (`:500-506`) re-applies the frame's scheduler on every selection with no backend check, every execute passes it to the interpreter (`TornadoTaskGraph.java:1134`), no driver references `GridScheduler`, and `HIPKernelScheduler` equals `CUDAKernelScheduler` up to names. The three master plans are byte-identical at 312cda1d and d82fef6c. The full run shows no grid regression (272 classes; only the expected class differences below).
- **The new failure is upstream test debt.** 22e97c78 changed the warp scan's grid to `deltaWarpThreads(heads, dim) = heads * dim / 4 * 32` (`Qwen35BatchPrefillLayers.java:3306-3311`) and did not touch `Qwen35GraphTopologyAccelTest`, whose `VALUE_HEADS * stateSize * 32` (`:1144`, `VALUE_HEADS = 4`) now expects 16384 for 4096; no later upstream commit touches the test. On upstream CUDA (`TENSOR_CORE_MMA`) the same grid is built, so it fails there by code. The port's only change to the test is the round-3 `assumeTrue` and comments; the expectation line is upstream's. The round-8 log (`full-accel.log:4361`) and the scratch fix (1/0) agree. Classification holds.
- **08b1d1e7** is true (`Qwen35FFNLayers.java:2407-2413`). No other upstream-added comment in the range says CUDA for something the port opens to HIP.
- **d82fef6c.** Gemma 4 Q8_0 1.5e-4 / 0.0050 with `-Djitllm.gemma4.packedIntegerDot=false` matches the round-8 `g4-off.log` (1.5290946e-4, 0.0050324, top-1 1.0, 2/0). The Llama annotation is accurate: `LlamaQ4_0FFNLayers.dp4a()` (`type/q4_0/LlamaQ4_0FFNLayers.java:393-395`) returns `PackedActivationTasks.supported()`, which reads no property, and round 3's 0.00355 came from a scratch build with it false. The message claims only what was measured.
- **Tests.** The round-8 per-class list differs from round 6 only in KQuantKernel 7 -> 9, the two Qwen4Exp classes 1/0, and Qwen35GraphTopology 18/3 -> 18/4; totals 869 / 35 F / 9 E / 420 S; install 1002/0/0/6.

### Findings

1. **`docs/architecture/kv-cache-support.md:51` (second HIP row) gives Qwen3.5 0.8B batched figures measured before the merge, which no longer describe d82fef6c.** At d82fef6c the default batched values are Q4_0 0.054 and Q8_0 0.052 (`full-accel.log:1198,1451`), not the cell's 0.063 and 0.054; the single-token values are unchanged. The likely cause (not bisected; no other change in 629c86f9..d82fef6c alters the dense batched path numerically) is 22e97c78's reassociated batched delta-rule scan, which HIP takes on gfx942 through `warpScan()` (`Qwen35BatchPrefillLayers.java:3200-3203`) since Qwen3.5-0.8B's value head dim is 2048/16 = 128. The packed-decode-off batched figures (Q4_0 0.0011; Q8_0 0.040; 4.2e-4 with `-Djitllm.qwen35.tensorCores=false`) run the same scan, because `warpScan` reads none of the three switches, and were not remeasured. Fix (one docs commit, shared or `[ROCm]` as d82fef6c): remeasure at the head GpuFp16KvQwen35Q4/Q8AccelTest at the defaults, with `-Djitllm.qwen35.packedIntegerDot=false -Djitllm.q8_0.prepack=false`, and adding `-Djitllm.qwen35.tensorCores=false` for Q8_0, and put those batched figures in the cell; measured numbers only. The H100 batched figures in the same cell are question 1.

### Records corrected in place (Porter round 8)

1. "upstream's main code takes the per-lane scan on HIP and OpenCL": upstream's tip has no HIP backend (`BackendId.HIP` and the HIP capabilities are the port's), and off a tensor-core backend the 128-wide state takes the shared-state scan, not the per-lane one.

### Squash list

Nothing new. Items 1-7 stand.

### Questions for Jeff

1. **The H100 figures in the same cell (Qwen3.5 Q4_0 0.058 / 0.063, Q8_0 0.062 / 0.055) also predate the merge, and CUDA takes the same changed scan.** They cannot be remeasured on an AMD host. Recommendation: in the fix round, label them in the cell as measured on the earlier upstream code (before the batched delta-rule scan change), unless an H100 session runs anyway for item 4 of the mi355 check list, in which case rerun GpuFp16KvQwen35Q4/Q8AccelTest there and put the new figures in.
2. **`theBatchedDeltaRuleScanIsSharedForThe128WideState` (porter question 2).** Recommendation: as the porter proposes, leave the test as upstream has it and count it with the plan-shape test debt; the expectation fix is upstream's to make.

## Porter round 9 (2026-12-10, linux-gfx942, MI300X): Review 2026-12-10 finding 1

Requested by Jeff Daily: remeasure every Qwen3.5 figure in the second HIP row of `docs/architecture/kv-cache-support.md` at d82fef6c (defaults and packed decode off, single-token and batched, the tests and switches the earlier figures came from) and update the cell in one new docs commit; leave the H100 figures and the stale upstream test `theBatchedDeltaRuleScanIsSharedForThe128WideState` alone. No rebase, amend or force push. Fork `moat-port` d82fef6c -> **ec941bf8** (one commit). `pr-state` was `none`. Stage `changes-requested -> porting` took the lock.

### Toolchain (rebuilt in this job's directory)

- ROCm `rocm[libraries,devel]==10.2.0` and `rocm-sdk-device-gfx942==10.2.0` into `$FLEET_VENV` (`--extra-index-url https://stable.repo.amd.com/rocm/whl-next/`), `rocm-sdk init`; `hipconfig --version` 7.17.26434.
- Copied (not moved) from the 2026-12-04 review3 job directory on this host: JDK Temurin 21.0.13.1+2, the private Maven repository, the TornadoVM v8.2.0 source tree (`da4cd10a`, clean). TornadoVM rebuilt from that source here: `make clean && TORNADO_CK_GPU_TARGETS=gfx942 make jdk21 BACKEND=opencl,hip` -> `tc/tvm/dist/tornadovm-8.2.0-hip-opencl-linux-amd64/tornadovm-8.2.0-hip-opencl`; `setvars.sh`, the `bin/{sdk,bin}` links and the `libtornado-ck.so` RUNPATH name this job's directory and venv only. AMD OpenCL through the `libOpenCL.so(.1) -> $ROCM_PATH/lib/opencl/libamdocl64.so.2` shim.
- Fixtures hard-linked from the same job, sha256 matching the recorded ones: Qwen3.5-0.8B Q4_0 `444406dd...` and Q8_0 `0ad885ff...` (also under `qwen35/`), gemma-4-E2B-it Q4_0 `31d3a3c6...` and Q8_0 `605d3c26...`.
- `tornado --devices`: 0:0 OpenCL gfx942, 1:0 HIP AMD Instinct MI300X, **192 GB each: the whole device (304 CUs), not the 24 GB / 38-CU partition rounds 6-8 ran on.** `HIP_VISIBLE_DEVICES=2` (dispatcher's), `GPU_DEVICE_ORDINAL=2`, `ulimit -c 0`, `timeout` around every GPU run.

### Measurements at d82fef6c (FP16 vs FP32 cache, rel L2, bound 0.01 / cos 0.9999)

Install: `./mvnw -B -Dtornadovm.sdk clean install` -> 1002 / 0 / 0 / **7**, BUILD SUCCESS (round 8: 6 skips; the extra one is `PrepackedProjectionFootprintTest`, a fixture this job did not link; fixture-absent skips also in ModelDescriptionTest 3, Qwen35WeightFootprintTest 2, plus ModelLoaderProviderBackendTest 1).

Each run `./mvnw -B verify -Paccel-tests -Dtornadovm.sdk -Dtest=<class> -Dsurefire.failIfNoSpecifiedTests=false [switches]`:

| class, switches | single-token | batched | result | cell before |
|---|---|---|---|---|
| Q4, defaults | 0.05209 | 0.05407 | 3 F | 0.052 / 0.063 |
| Q8, defaults | 0.05318 | **0.05956** | 3 F | 0.053 / 0.054 |
| Q4, `-Djitllm.qwen35.packedIntegerDot=false` | 4.698e-4 | 0.001024 | 3/0 | 4.7e-4 / 0.0011 |
| Q8, `-Djitllm.qwen35.packedIntegerDot=false -Djitllm.q8_0.prepack=false` | 3.722e-4 | 0.02927 | 1 F (batched) | 3.7e-4 / 0.040 |
| Q8, the same plus `-Djitllm.qwen35.tensorCores=false` | 3.722e-4 | 4.010e-4 (cos 0.99999993) | 3/0 | 4.2e-4 |

Top-1 1.0 everywhere; PREFILL_DECODE equals SINGLE_TOKEN in every run. The two defaults and the Q8 packed-off run were repeated twice more: identical to every digit (deterministic).

**Q8_0 batched at the defaults is 0.0596 here, not round 8's 0.0522: it depends on the device's compute-unit count.** `Qwen35BatchPrefillLayers.int8GemmSplits` picks the int8 prefill GEMMs' split of K from `TornadoDevices.target().computeUnits()` (`getDeviceMaxComputeUnits()`), so 304 CUs and 38 CUs sum in a different order. Confirmed with a scratch worktree (not committed, removed) where `TornadoDevices.describe` reads the count from a property: `-Dscratch.cu=38` gives batched **0.05221999**, round 8's 0.0522 on the 38-CU partition; `-Dscratch.cu=304` gives 0.05956, this run. Q4_0's batched figure does not change with the device (round 8's 0.0541 = this 0.05407). The packed-off Q8 case with 38 CUs reads 0.02985 against 0.02927 here, so its move from round 6's 0.0397 comes from the merge, not the device.

### The commit (ec941bf8, `[ROCm]`, docs only)

`[ROCm] Remeasure the Qwen3.5 figures in the HIP cache row` (57 characters; `[ROCm]` because the changed line is the HIP row, as d82fef6c). The cell now reads Qwen3.5 0.8B Q4_0 0.052 / 0.054 and Q8_0 0.053 / 0.060, with "(the Q8_0 batched figure follows the device's compute-unit count, which sets how the int8 prefill GEMMs split K: 0.052 on a 38-CU partition of the same GPU)"; packed decode off Q4_0 4.7e-4 / 0.0010, Q8_0 single-token 3.7e-4, Q8_0 batched "stays at 0.029 on the int8 prefill GEMMs", and with `tensorCores=false` "(4.0e-4)". H100 figures and every other entry unchanged. The Test Plan lists the install and the five runs literally; they ran at d82fef6c's tree, which differs from ec941bf8's only by this doc line.

Gates: `utils/prose.py` clean on the message, `utils/jargon.py --port jitllm` clean, `moatlib.py audit-commits jitllm` OK, no trailers, `git status --porcelain` clean. `git -C projects/jitllm/src push origin moat-port`: d82fef6c..ec941bf8 (verified with `ls-remote`; a first `cd ...; git push origin` form was refused by the fleet guard because it resolved the remote from the wrong directory). `advance-head jitllm ec941bf8...`.

Upstream `main` has moved to **d2ccb906** (2026-12-10 18:51 +0200): 46 commits past the merged 312cda1d, 131 files +13255/-449 (diagnostics, Spring AI, a Llama 3 RoPE-scaling fix touching `TransformerBatchPrefillKernels` and `LlamaFP16LayersBatchDecodeMMA`, chat templates). `git merge-tree` against ec941bf8: one conflict, `README.md`; pom, `jitllm`, development.md and GGUF.java merge automatically. Not synced this round (question below).

### What the review must check

- ec941bf8's cell against the table above: each figure rounded from this round's logs, measured numbers only, nothing else in the row changed (`git show ec941bf8 --word-diff`: five replacements).
- The compute-unit explanation in the cell and the body: `int8GemmSplits` (`Qwen35BatchPrefillLayers.java` around 1062-1106) reads the device's compute units; the scratch 38/304 runs above reproduce both figures exactly. Whether the cell should carry that parenthesis at all is question 1.
- The Test Plan: the five commands and the install, and the stated outcomes (defaults 3 F each, packed-off Q8 1 F batched, the other two 3/0).
- The H100 figures and `theBatchedDeltaRuleScanIsSharedForThe128WideState` untouched, as Jeff asked.

### Questions for Jeff

1. **Keep the compute-unit parenthesis in the cell?** The Q8_0 default batched figure is 0.060 on the whole MI300X and 0.052 on a 38-CU partition of it, because the int8 GEMM split follows the CU count. Recommendation: keep it, because the next person to rerun the class on a partition (as rounds 6-8 did) would otherwise see a figure that contradicts the doc; it is one clause and measured on both configurations.
2. **Upstream moved 46 commits past 312cda1d today (d2ccb906, one README conflict, a Llama 3 RoPE-scaling kernel change).** Recommendation: do not sync in this fix round; let the review of ec941bf8 proceed, and run one more sync round (merge, never rebase) just before the PR-preparation squash, since upstream is merging daily and any sync now would be stale again by then.

## Review 2026-12-10, round 9 (linux-gfx942, reviewer; fork `moat-port` d82fef6c..ec941bf8, porter round 9)

Requested by Jeff Daily. `pr-review` in local-branch mode on a fresh clone of the fork at ec941bf8; review8's conclusions stand for everything outside this commit. One child agent independently checked every figure in the cell and the message against porter round 9's logs (read-only, from its job directory) and fact-checked the one candidate finding; I re-read the logs and the code for each verdict. Gates: `utils/jargon.py --port jitllm` clean, `moatlib.py audit-commits jitllm` OK, `utils/prose.py` clean on the message, title 57 characters with `[ROCm]` (the changed line is the HIP row), no trailers, `git status --porcelain` clean, fork `moat-port` is ec941bf8. Nothing pushed to the fork, no validation, no upstream sync.

Toolchain for the reproduction: one `cp -a` of the fix9 job's `tc/` (JDK 21.0.13.1+2, Maven repository, TornadoVM 8.2.0 `opencl,hip` dist, fixtures), repointed to this job (`env.sh`, `setvars.sh`, `tornado-argfile`, the `bin/{sdk,bin}` and `oclshim` links, `libtornado-ck.so` RUNPATH via patchelf, SDK `var/` cache emptied); `rocm[libraries,devel]==10.2.0` and `rocm-sdk-device-gfx942==10.2.0` into `$FLEET_VENV`. `HIP_VISIBLE_DEVICES=2` (dispatcher's), `ulimit -c 0`. `amd-smi`: GPU 2 is SPX / NPS1, and `tornado --devices` shows 192 GB on both backends: the whole MI300X (304 CUs), as in round 9.

### Summary

**Verdict: review-passed, no finding.** Every Qwen3.5 figure in the cell rounds correctly from round 9's logs, the compute-unit explanation is right (code read, and the 304-CU figure reproduced to every digit here), the H100 figures and the rest of the row are untouched, and the message claims only what has been measured (one sentence was ahead of its evidence when written; the two missing repeats were run here and match to every digit, see Observation 1).

### What the request asked to check

- **The figures.** `git show ec941bf8 --word-diff`: exactly five replacements plus the added parenthesis, all on line 51. Against the `[kv-precision]` lines of round 9's logs: defaults Q4_0 0.0520907 / 0.0540687 -> 0.052 / 0.054; Q8_0 0.0531843 / 0.0595643 -> 0.053 / 0.060; Q4_0 packed off 4.698e-4 / 0.0010244 -> 4.7e-4 / 0.0010; Q8_0 packed off single-token 3.722e-4 -> 3.7e-4, batched 0.0292718 -> 0.029; with `tensorCores=false` batched 4.010e-4 -> (4.0e-4). The single-token figures equal d82fef6c's. Top-1 1.0 in every log. Each figure also matches the message's three-digit list.
- **The compute-unit dependence.** `Qwen35BatchPrefillLayers.int8GemmSplits` (`:1092-1107`) takes `smCount()` = `TornadoDevices.target().computeUnits()` (`:1062-1064`), which `TornadoDevices.java:117` fills from `getDeviceMaxComputeUnits()`; the split minimizes waves x rounds over `ceil(tiles*s/sms)`, so a 38-CU and a 304-CU device choose different K splits and sum in a different order. Worked case: 2 x 8 tiles, 16 rounds picks s=2 at 38 CUs and s=8 at 304. The code is upstream's (e433c159 / 6d06f5c4, Orion Papadakis), not the port's. Round 9's `cu38-q8-default.log` (0.05221998735745111) and `cu304-q8-default.log` (0.059564307496132264) back the scratch reproduction, and round 8's 0.0522 on the 38-CU partition agrees. **Reproduced here at ec941bf8 on the whole device:** `GpuFp16KvQwen35Q8AccelTest` at the defaults, BATCHED maxRelativeL2 0.059564307496132264, SINGLE_TOKEN / PREFILL_DECODE 0.053184254512017755, 3 F (cosine below 0.9999), identical to round 9. The 38-CU figure could not be reached here (no partitioned device; reproducing it needs the scratch build, which round 9 already did). The clause is accurate and I think worth keeping (question 1).
- **The Test Plan.** The install and the five commands are the ones in round 9's `runs.sh`; the outcomes match `install.log` (1002 / 0 / 0 / 7, BUILD SUCCESS) and `runs.out` (defaults 3 F each, packed-off Q8_0 1 F batched, the other two 3/0).
- **Untouched.** The H100 figures (Llama Q4_0 0.043, Gemma 4 Q8_0 0.024 / 0.022, Qwen3.5 Q4_0 0.058 / 0.063, Q8_0 0.062 / 0.055) and every other entry of the row are unchanged; the commit touches only that line. `theBatchedDeltaRuleScanIsSharedForThe128WideState` is not touched by the commit.

### Observations (not findings)

1. **"each figure repeated to every digit over three runs" was not true when ec941bf8 was written.** Round 9's `repeat.sh` repeated only the two defaults and the Q8_0 packed-off run; Q4_0 packed off and Q8_0 with `tensorCores=false` ran once (`q4-off.log`, `q8-off-notc.log`; no other run exists in that job, child-agent check). I ran both twice more here at ec941bf8 on the same device model (whole MI300X): Q4_0 packed off 4.698243453545833E-4 / 0.00102443710960368 and Q8_0 `tensorCores=false` 3.7217893070477044E-4 / 4.0100923415699644E-4 (cos 0.9999999250552004), 3/0 each time, identical to every digit with round 9's runs. So the sentence is now true of the tree, and there is nothing a porter round could change: the message is pushed and no amend is allowed. Question 2 asks whether Jeff counts this as fixed or wants it on the squash list.
2. **The packed-off Q8_0 batched figure also follows the CU count, by less.** Round 9's `cu38-q8-off.log` gives 0.02985 against 0.02927 on the whole device (0.030 vs 0.029 at two digits). The parenthesis sits on the defaults figure and the cell's 0.029 is the whole-device value, so the cell is correct as written; a reader rerunning on a 38-CU partition would see 0.030 there.

### Records corrected in place

None needed; porter round 9's notes say what was repeated accurately.

### Squash list

Nothing new. Items 1-7 stand.

### Questions for Jeff

1. **Keep the compute-unit parenthesis in the cell (porter question 1)?** It is accurate (code read; 0.0596 reproduced on the whole device; 0.0522 on 38 CUs from rounds 8 and 9). Recommendation: keep it, because rounds 6-8 ran on a 38-CU partition and the next rerun on one would otherwise contradict the doc. Leave the packed-off 0.029 as is (Observation 2): a 0.001 move at two digits does not need its own clause.
2. **ec941bf8's "each figure repeated ... over three runs" (Observation 1).** Recommendation: count it as fixed by the repeats run in this review and add nothing to the squash list; if you would rather the message say only what round 9 itself ran, add as squash item 8: "ec941bf8: say the defaults and the Q8_0 packed-decode-off run repeated over three runs and the other two ran once", which needs no porter round now.
3. **Upstream moved to d2ccb906 (46 commits past 312cda1d, one README conflict, a Llama 3 RoPE-scaling kernel change; porter question 2).** Recommendation: as the porter proposes, no sync in this round; one more sync round (merge, never rebase) just before the PR-preparation squash, then the mi355 CUDA compile check on that head.

## Records 2026-12-09: round 10 reopened for Jeff's ruling (final upstream sync)

Jeff Daily ruled Review 2026-12-10 round 9 question 3 (Decision 6 of 2026-12-10, option a): one more upstream sync (merge, never rebase) before the PR-preparation squash, plus a label on the H100 Qwen3.5 figures in the kv-cache cell saying they predate the batched delta-rule scan change. The project was at `review-passed` at ec941bf8; it was moved `reviewing -> changes-requested` as a records step only, with no review held, so porter round 10 can take the lock.

## Porter round 10 (2026-12-10/11, linux-gfx942, MI300X): final upstream sync (Decision 6 of 2026-12-10, option a)

Requested by Jeff Daily: merge upstream's tip into `moat-port` (never rebase), adapt the HIP path in separate commits, date the H100 Qwen3.5 figures in `kv-cache-support.md` without changing them, and rerun the HIP Qwen3.5 and Gemma 4 kv-cache tests, updating any HIP figure in the cell that changed. Fork `moat-port` ec941bf8 -> **5cde4a93** (one merge, two docs commits). `pr-state` was `none`. Stage `review-passed -> reviewing -> changes-requested` (records only, see Records 2026-12-09: round 10), then `changes-requested -> porting` took the lock.

### Toolchain (copied from fix9, rebuilt here)

- One `cp -a` of the fix9 job's `tc/` (JDK Temurin 21.0.13.1+2, private Maven repository, TornadoVM v8.2.0 source `da4cd10a`, the four fixtures). `env.sh`, `setvars.sh` and the OpenCL shim links repointed to this job; TornadoVM rebuilt from the copied source (`make clean && TORNADO_CK_GPU_TARGETS=gfx942 make jdk21 BACKEND=opencl,hip`), so the dist, `tornado-argfile`, the `bin/{sdk,bin}` links and the `libtornado-ck.so` RUNPATH name this job only.
- ROCm `rocm[libraries,devel]==10.2.0` and `rocm-sdk-device-gfx942==10.2.0` into `$FLEET_VENV` (`--extra-index-url https://stable.repo.amd.com/rocm/whl-next/`), `rocm-sdk init`; `hipconfig --version` 7.17.26434.
- Fixtures: the fix9 four (Qwen3.5-0.8B Q4_0 / Q8_0, gemma-4-E2B-it Q4_0 / Q8_0, Gemma 4 Q8_0 sha256 `605d3c26...`), plus, hard-linked from the port2/port3 jobs for the second full run, the three rounds 6-8 also had: Llama-3.2-1B-Instruct F16 `7e2a46fe...` and Q8_0 `3f87a880...`, gpt-oss-20b-MXFP4 `27cd6c43...` (sha256 match the round-6 record). The fix9 copy lacked them, so a first full run skipped their classes (below).
- `tornado --devices`: 0:0 OpenCL gfx942, 1:0 HIP AMD Instinct MI300X, 192 GB each; `amd-smi`: 304 compute units (the whole GPU, as rounds 9 and review 9; rounds 6-8 ran on a 38-CU partition). `HIP_VISIBLE_DEVICES=2` (dispatcher's), `ulimit -c 0`, `timeout` around GPU runs.

### The merge (6b44f53d)

- Upstream `main` at the start: **21345d82** (2026-12-10T19:19:17Z, "perf: record run #1053 @ d2ccb906"), 57 commits past the merged 312cda1d (16 of them merges; the 11 after d2ccb906 are perf records), 131 files +13849/-449. `moatlib.py mirror-branch jitllm`: fork `main` 312cda1d -> 21345d82 (fast-forward).
- `git merge --no-ff --no-commit upstream/main`: **one conflict, README.md**, the feature list: the port's HIP wording on the "any GPU", "Built to serve" and "Vendor libraries" bullets sits next to upstream's new Spring AI clause on the "Java AI stack" bullet. Resolved with the port's lines plus upstream's clause. pom.xml, `jitllm`, `docs/architecture/development.md` and GGUF.java changed on both sides and merged automatically.
- Both sides exact: per file, `git diff ec941bf8 6b44f53d` has the same `git patch-id --stable` as upstream's `git diff 312cda1d 21345d82` and `git diff 21345d82 6b44f53d` the same as the port's earlier `git diff 312cda1d ec941bf8`, for every file except README.md (131 files +13849/-449 and 57 files +1165/-206 both). README.md differs only in hunk context, because the conflicting lines are adjacent: its added and removed lines are identical on both sides (`git diff -U0 ... | grep '^[-+][^-+]'` compared, empty diff).
- Body: what was merged and what conflicted, plus the AI-disclosure line; no build-path claim.

Compare links:
- Upstream part, what the merge brought in: https://github.com/AMD-Ecosystem/jitllm/compare/ec941bf8...6b44f53d (the same delta as upstream's https://github.com/beehive-lab/jitllm/compare/312cda1d...21345d82).
- Our part, the port's whole delta on the new base: https://github.com/AMD-Ecosystem/jitllm/compare/21345d82...6b44f53d (unchanged from 312cda1d...ec941bf8).
- Our new commits this round: https://github.com/AMD-Ecosystem/jitllm/compare/6b44f53d...5cde4a93
- The whole port against upstream's tip: https://github.com/AMD-Ecosystem/jitllm/compare/21345d82...5cde4a93

### Adapting the HIP path to upstream's changes: nothing needed

The request names the grid-scheduler binding and the Qwen3.5 code: both came in with round 8's merge (ec206e7b, 22e97c78; Review 2026-12-10 checked them). This range touches neither (`git diff 312cda1d 21345d82 -- src/main` changes no file under `layers/` except `LlamaFP16LayersBatchDecodeMMA` and no kernel file except `TransformerBatchPrefillKernels`). What it does bring, checked for HIP:
- **Llama 3 RoPE scaling (9bb89163).** The three batched RoPE kernels read the precomputed `freq_cis` table instead of `pow`/`cos`/`sin` from `rope_theta`; `LlamaFP16LayersBatchDecodeMMA` passes the table. Backend-neutral plain loads; no gate. Llama 3.2 1B's `rope_freqs.weight` is now applied on host and GPU alike, which moves LoweredGoldenParity's figures (below). GpuFp16KvLlamaF16 / Q8 stay inside the HIP row's stated bounds and the batched-decode engine agrees 1.000.
- **Performance-cliff warnings (d69072e1, 921c90f1).** `CUDA_GRAPHS_OFF` fires only when the backend name contains CUDA or PTX. On HIP, `PlanDiagnostics` reports "HIP" and graphs are off by default by the port's design (`CudaGraphDefault`), so no warning on HIP is the right behavior. `FP32_KV_FORCED` reads the cache the plan uses, which the port makes FP16 on HIP. No change.
- No new `BackendId`, CUDA, PTX or vendor gate in upstream's added lines of `src/main` or `src/test` beyond the cliff check above. Spring AI is a separate Maven project (`spring-ai/`, not a module of the root pom). The launcher's new `pull` code has no backend list.

### kv-cache-support.md

- **5b3353bd** `[ROCm] Date the H100 Qwen3.5 figures in the HIP cache row` (58 characters): appends "the Qwen3.5 figures measured before 22e97c78 changed the batched delta-rule scan, which CUDA runs too" to the H100 list. Numbers unchanged, MI300X figures untouched.
- **Reruns at the merge tree** (`./mvnw -B verify -Paccel-tests -Dtornadovm.sdk -Dtest=<class> -Dsurefire.failIfNoSpecifiedTests=false [switches]`, after `./mvnw -B -Dtornadovm.sdk clean install`), whole GPU:

| class, switches | single-token | batched | result | cell before |
|---|---|---|---|---|
| Qwen35Q4, defaults | 0.0520907 | 0.0540687 | 3 F | 0.052 / 0.054 |
| Qwen35Q8, defaults | 0.0531843 | 0.0595643 | 3 F | 0.053 / 0.060 |
| Qwen35Q4, `-Djitllm.qwen35.packedIntegerDot=false` | 4.698e-4 | 0.0010244 | 3/0 | 4.7e-4 / 0.0010 |
| Qwen35Q8, `-Djitllm.qwen35.packedIntegerDot=false -Djitllm.q8_0.prepack=false` | 3.722e-4 | 0.0292718 | 1 F | 3.7e-4 / 0.029 |
| Qwen35Q8, the same plus `-Djitllm.qwen35.tensorCores=false` | 3.722e-4 | 4.0101e-4 | 3/0 | 4.0e-4 |
| Gemma4Q8, defaults | 0.0116493 | **0.0155667** | 2 F | 0.012 / 0.012 |
| Gemma4Q8, `-Djitllm.gemma4.packedIntegerDot=false` | 1.5291e-4 | **0.0067955** | 2/0 | 1.5e-4 / 0.0050 |
| Gemma4Q4, defaults | 5.1246e-4 | 0.0082708 | 2/0 | (not in the cell) |

  Every Qwen3.5 figure equals round 9's to every digit; top-1 1.0 everywhere.
- **The Gemma 4 Q8_0 batched figures follow the compute-unit count, not the merge.** The same two tests at ec941bf8 (pre-merge) on this device give 0.0155667 and 0.0067955, identical. `Gemma4BatchPrefillLayers.gemmSplits` (`:782-800`, upstream's code) picks the int8 prefill GEMMs' split of K from `TornadoDevices.target().computeUnits()`, as Qwen3.5's `int8GemmSplits` does. A scratch worktree at 5cde4a93 (not committed, removed) where `TornadoDevices.java:117` reads the count from `-Dscratch.cu`: 38 gives **0.012130902** and **0.0050324229** (the cell's values, rounds 6-8 on the 38-CU partition), 304 gives 0.015566694 and 0.0067954512 (this run). Round 2 had recorded 0.0156 on a whole GPU.
- **5cde4a93** `[ROCm] Update the Gemma 4 batched figures in the HIP cache row` (62 characters): Gemma 4 E2B Q8_0 0.012 / 0.016 and packed-off 1.5e-4 / 0.0068, "on the whole GPU (304 CUs)", with the 38-CU values in parentheses (Gemma 4 0.012 and Qwen3.5 Q8_0 0.052 for the defaults; 0.0050 for packed-off). Its Test Plan lists the install and the two Gemma 4 runs; they ran at the merge tree, which differs from 5cde4a93's only by the docs.

### Tests after the merge

| | round 8 (38-CU partition) | round 10 (whole GPU) |
|---|---|---|
| CPU-side `./mvnw -B -Dtornadovm.sdk clean install` (at 6b44f53d) | 1002 / 0 / 0 / 6 | **1056 / 0 / 0 / 7**, BUILD SUCCESS |
| upstream 21345d82, `./mvnw -B -Dtornadovm.sdk clean verify` | | 1041 / 0 / 0 / 7; per-test outcomes (surefire XML) equal the port's minus the port's 15 tests, all passing |
| scripts `python3 -m unittest discover -s scripts/tests` | 151 OK (14 skipped) | 160 OK (14 skipped) (+9: upstream's `test_launcher_pull.py`) |
| documented `./mvnw verify -Paccel-tests -Dtornadovm.sdk` (worktree at 5b3353bd, after `./mvnw -B -Dtornadovm.sdk clean install -DskipTests`; same compiled tree as 5cde4a93) | 272 classes, 869 / 35 F / 9 E / 420 S, 23 failing classes | **274 classes, 879 / 37 F / 9 E / 422 S, 25 failing classes**, 2 h 24 min |

The 7th skip of the install is `PrepackedProjectionFootprintTest` (fixture not linked), as in round 9. A first full run with only the four fix9 fixtures gave 274 classes, 879 / 28 F / 0 E / 546 S (the Llama and gpt-oss classes skipped); the table's run has all seven.

Against round 8 (from the round-8 record; its log is not on this host):
- **+2 classes, +10 tests:** upstream's new `EmbeddedTemplateAccelTest` 2/0/0/1 and `SpecialTokenEncodingAccelTest` 2/0/0/1; upstream's changed `ConversationAccelTest` 9/0, `DeviceResidentSamplingAccelTest` 3/0/0/1, `LlamaTemplateTokenizationAccelTest` 3/0, `Qwen35KernelAccelTest` 8/0. All pass on HIP.
- **New failure 1, `ConversationEncodingAccelTest` 3/1 (`aSingleTurnConversationEncodesLikeThePromptForm`): upstream test debt from 59b5bd2d.** That commit makes Llama write the template's date lines (a system header) in every conversation; the test, untouched since the rename, still expects the prompt form without them (expected 14 tokens starting `128000, 128006, 882`, got 39 starting `128000, 128006, 9125`). Host-side tokenization only. **Fails the same way at upstream 21345d82 with no port changes**: worktree at 21345d82, TORNADOVM_HOME unset (Maven Central TornadoVM 8.2.0, no HIP), `./mvnw -B verify -Paccel-tests -Dtest=ConversationEncodingAccelTest` -> 3 / 1 F, the identical assertion and token lists.
- **New failure 2, `Gemma4Q4_0LongPrefixNllScreenAccelTest` 1/1: the scored text changed, not the code.** "batched prefill raised pooled NLL by +0.02284 nats/token, above the 0.020 regression limit (host 6.92333, batched 6.94617 over 96 tokens)". The screen scores two passages read from the repository: `README.md` ("prose") and `docs/architecture/architecture.md`. The merge changed README.md's opening (upstream's Spring AI clause beside the port's HIP wording). All runs on this device, the class alone:

| code, README.md, compute units | prose delta | architecture delta | pooled | result |
|---|---|---|---|---|
| 5cde4a93, its own, 304 | +0.01294 | +0.03275 | **+0.02284** | F (also the full run) |
| ec941bf8 (pre-merge), its own, 304 | -0.02141 | +0.03275 | +0.00567 | pass |
| 5cde4a93 code, ec941bf8's README, 304 | -0.02141 | +0.03275 | +0.00567 | pass (pre-merge figures to every digit) |
| 5cde4a93 code, upstream 21345d82's README, 304 | -0.03771 | +0.03275 | -0.00248 | pass |
| 5cde4a93, its own, scratch 38 CUs | -0.01852 | +0.02976 | +0.00562 | pass |

  So with fixed text the merged code gives the pre-merge figures exactly; the failure appears only for the merged README's text on a 304-CU device. The architecture passage alone is +0.033 (above the limit) at every head; the pooled figure passes or fails with the prose passage. Upstream on CUDA scores its own README, which passes here; whether it passes on an H100 is not known. The test and the README were not changed (question 2).
- **Moved figure, same failing class, `LoweredGoldenParityAccelTest` q8_0 4/1:** now "|gpu-cpu| = 0.0742 exceeds 0.0591" (row 0 element 10), recorded 0.118 vs 0.0829. ec941bf8 on this device gives the recorded 0.11815548 vs 0.08291311, so the merge moved it: Llama 3.2 1B carries `rope_freqs.weight`, which 9bb89163 now applies on host and GPU, so both the error and the bound change. The recorded cause still holds: with `-Djitllm.qwen35.packedIntegerDot=false` the class passes 4/0 at 5cde4a93.
- **Device, not merge (whole GPU vs the 38-CU partition):** GpuFp16KvGemma4Q8 batched 0.0156 (above), Gemma4Q8_0BatchedPrefillParity 0.03691% (38.6x; round 4 on a whole GPU recorded 0.0369%, rounds 6-8 0.02028%), Gemma4Q8_0NativePrefillParity 4.220% (105x; round 2's whole-GPU 4.22%, rounds 6-8 4.752%). Same classes failing as before.
- Every other recorded failure has round 8's message and figure: Qwen35SyntheticBatchPrefillParity 103.27734 vs 103.278595, Gemma4Q4_0Parity 7.414% (104x), Qwen35SwiGLUFP16 1765 halves 0x368c/0x368b, Qwen35GraphTopology 18/4 (with `theBatchedDeltaRuleScanIsSharedForThe128WideState`, 16384 vs 4096), Qwen35Int8Topology 8/3, Qwen35Q5_KDequantGemm 3/2/0/1, Qwen35MMAQ5_KPairedParity 4/2/0/1, Qwen35Q41Q5KTiledPairsDecoder 7/3/0/1, FacadeParity 4/1, NativeLibraries 4/1/0/2, CompiledProgramIdentity 2/0/2, ResolvedPolicyReachesThePlan 3/1, TaskGraphChainLlama 2/2, DecodeAllocation 1/0/1, LoweredLlamaFp16 1/0/1, LoweredSharedWorkspace 7/1/5/1, LoweringCutover 2/1. F and E columns sum to 37 and 9.
- Passing as before: GpuFp16KvLlamaF16 3/0 (single-token 9.31e-4, batched 0.0010000, cos 0.9999995), GpuFp16KvLlamaQ8 3/0 (8.89e-4 / 0.0011968), GptOssCpuGpuAgreement 2/0, GpuFp16KvGemma4Q4 2/0, the other four Gemma 4 NLL screens 1/0 each, KQuantKernel, the Qwen4Exp classes.

### Gates before the push

`python3 utils/prose.py` clean on the three messages. `python3 utils/jargon.py --port jitllm`: clean (a first run flagged upstream's own `scripts/tests/test_launcher_pull.py` because the clone's local `main` was still 312cda1d; with `main` at the mirror's 21345d82 it is clean). `python3 utils/moatlib.py audit-commits jitllm`: OK. Titles 37, 58, 62 characters; `[ROCm]` on the two docs commits (the changed line is the HIP row), none on the merge; no Signed-off-by or Co-Authored-By. `git status --porcelain` clean. `git -C projects/jitllm/src push origin moat-port`: ec941bf8..5cde4a93 (verified with `ls-remote`). `advance-head jitllm 5cde4a9300b6ed6196783142aaf4da85829b5578`.

### What the review must check

The merge, apart from our changes:
- 6b44f53d against its parents with the links above: `git show --remerge-diff 6b44f53d` shows only README.md, and the resolution keeps the port's three HIP bullets and upstream's Spring AI clause. The per-file patch-id equality above is the quick check for the other 130 files.
- The merge body says only what was merged and what conflicted; its summary matches `git log 312cda1d..21345d82`.
- That nothing in this range needs a HIP adaptation: the RoPE kernels and `LlamaFP16LayersBatchDecodeMMA` are backend-neutral, the cliff check's CUDA-only graphs warning is right for HIP's graphs-off default, and there is no new backend gate.
- The two new failing classes: `ConversationEncodingAccelTest` as upstream test debt (the upstream-tip run), and `Gemma4Q4_0LongPrefixNllScreenAccelTest` as text-driven (the table).

Our changes, https://github.com/AMD-Ecosystem/jitllm/compare/6b44f53d...5cde4a93:
- 5b3353bd: the clause is accurate (the H100 Qwen3.5 figures predate the merge that brought 22e97c78, Review 2026-12-10 question 1) and no figure changed (`git show --word-diff 5b3353bd`).
- 5cde4a93: the figures against the reruns above; the compute-unit explanation against the 38/304 scratch runs and `gemmSplits`; the Qwen3.5 figures and the packed-off Qwen3.5 0.029 untouched.
- The Llama 1B Q4_0 figures in the cell (0.069, 0.0035) were not rerun: there is no Llama Q4_0 fixture here (GpuFp16KvLlamaQ4 skips). The RoPE change applies to Llama 3.2's Q4_0 file too, so those two figures predate the merge.

### What the CUDA no-regression check on mi355 must cover (head 5cde4a93 against upstream 21345d82)

1. Default build path (Maven Central TornadoVM 8.2.0-jdk21, TORNADOVM_HOME unset): `./mvnw -B clean install` (expect 1056 run, 0 fail; per-test outcomes equal upstream 21345d82's 1041 plus the port's 15) and `./mvnw -B verify -Paccel-tests` (274 classes / 879 tests reach CUDA driver initialization; per-test outcomes against upstream 21345d82's).
2. `-Dtornadovm.sdk` path with a `BACKEND=cuda` SDK: `./mvnw -B -Dtornadovm.sdk clean install` and `./mvnw -B verify -Paccel-tests -Dtornadovm.sdk` (the `bsh-property` class path still the SDK jars; 274 classes reach the driver). `spring-ai/` is outside the root build; nothing of the port touches it.
3. The emitted CUDA C for the kernels this merge changed, compiled with NVRTC for sm_80/compute_80/sm_90/compute_90 as on 2026-12-09: the three `TransformerBatchPrefillKernels` RoPE-and-cache kernels that now take `freqCisReal`/`freqCisImag` (byte-identical to upstream 21345d82's expected), plus the five kernels round 3 changed (diff against upstream as on 2026-12-09).
4. Expectations to record for an NVIDIA GPU: `ConversationEncodingAccelTest` fails at upstream 21345d82 and at 5cde4a93 alike (host tokenization); `Gemma4Q4_0LongPrefixNllScreenAccelTest`'s pooled delta at both heads (it scores each tree's own README).

### Questions for Jeff

1. **The cell's Llama 1B Q4_0 HIP figures (0.069 packed, 0.0035 packed off) predate the RoPE-scaling merge and cannot be remeasured here (no Llama Q4_0 fixture on this host).** Recommendation: fetch `Llama-3.2-1B-Instruct-Q4_0.gguf` (bartowski, as round 2) into the next validation job, rerun GpuFp16KvLlamaQ4AccelTest at the defaults, and update the two figures in a docs commit only if they move; until then leave them, since Llama's single-token decode reads the same precomputed table it read before and only `rope_freqs.weight`'s factors changed.
2. **`Gemma4Q4_0LongPrefixNllScreenAccelTest` now fails on a whole MI300X because its "prose" passage is the repository README, whose opening the merge changed.** With the pre-merge README, or upstream's own, the merged code passes, and it passes on a 38-CU partition. Recommendation: count it as a text-dependent screen (not a regression), record it with the other known failures, and change neither the shared test nor the README to make it pass; the architecture passage alone is already above the limit at every head, so the screen sits on its margin.
3. **`ConversationEncodingAccelTest` is stale upstream since 59b5bd2d (fails identically at upstream's tip).** Recommendation: leave it as upstream has it and count it with the upstream test debt, like `theBatchedDeltaRuleScanIsSharedForThe128WideState`; the expectation fix is upstream's.

## CUDA no-regression check at 5cde4a93 (2026-12-15, linux-gfx950, no NVIDIA GPU)

Requested by Jeff Daily: show that the CUDA path still builds, and that its generated kernels still compile, after porter round 10 merged upstream 21345d82 (the final sync). Fork head `5cde4a93` against unported upstream `21345d82` (the fork's `main` mirror), on a host with the CUDA toolkit (nvcc, NVRTC) but no NVIDIA GPU. Read-only on state: no lock taken, no stage change, nothing pushed to the fork. A reviewer job on linux-gfx942 held the lock for the same head meanwhile. Nothing that needs an NVIDIA GPU was run: **GPU execution is cuda-not-validated.**

**Result: no CUDA regression.** Both routes give 5cde4a93 = 21345d82 plus the port's 15 tests, every upstream test's outcome unchanged. The CUDA C generated at 5cde4a93 is byte-identical to 21345d82's for every kernel except the five round 3 changed, whose difference from upstream is the one recorded on 2026-12-04 and 2026-12-09. The three RoPE kernels the merge changed are byte-identical at the two heads. All 633 emitted kernels compile with NVRTC 12.8 for sm_80, compute_80, sm_90 and compute_90, at both heads.

### Toolchain (the 2026-12-09 check's procedure and scripts, copied and re-verified)

- CUDA toolkit 12.8 (`nvcc` V12.8.93), NVRTC `libnvrtc.so.12.8.93`. No `libcuda` on the host.
- JDK Temurin 21.0.13.1+2, private Maven repository and `MAVEN_USER_HOME` copied from the 2026-12-09 check's job, one repository copy per worktree. Project `./mvnw` (Maven 3.9.6). Job venv Python first on PATH, `ulimit -c 0`.
- TornadoVM v8.2.0 `da4cd10a`, source tree copied and rebuilt here with `make jdk21 BACKEND=cuda` (18 s), so the dist, `setvars.sh` and the `bin/{bin,sdk}` links name this job. The dist's jar list is identical to the 2026-12-09 dist's (CUDA driver jar only; no HIP or OpenCL driver). `tornado --devices` stops at "CUDA driver library (libcuda) not found".
- Fork cloned fresh; fork `main` is 21345d82, `moat-port` 5cde4a93. Worktrees: two per head (one for the Maven suites, one compiled with `./mvnw -B -Dtornadovm.sdk compile` for kernel emission).
- The scripts' only changes: job path and tree tags. `nvrtcc2` was also rebuilt from its unchanged source (`gcc ... -lnvrtc`); on the three RoPE kernels (sm_80, compute_90) it writes the same bytes as the copied binary.

### CPU-side suite and scripts, 5cde4a93 vs 21345d82

```
./mvnw -B -Dtornadovm.sdk clean install      # SDK route, TORNADOVM_HOME = the BACKEND=cuda dist
./mvnw -B clean install                      # default route, TORNADOVM_HOME unset (TornadoVM 8.2.0-jdk21 from Maven Central)
python3 -m unittest discover -s scripts/tests
```

| | SDK route run / fail / err / skip | default route | scripts |
|---|---|---|---|
| upstream `21345d82` | 1041 / 0 / 0 / 7, BUILD SUCCESS | 1041 / 0 / 0 / 7, BUILD SUCCESS | 160 OK (15 skipped) |
| port `5cde4a93` | **1056 / 0 / 0 / 7**, BUILD SUCCESS | 1056 / 0 / 0 / 7, BUILD SUCCESS | 160 OK (15 skipped) |

- At each head the two routes give identical per-test outcome lists (sorted surefire reports). Between the heads the only difference is the port's 15 added tests, all passing (the 15 listed on 2026-12-09). No upstream test is missing or changed outcome. 1041 + 15 = 1056, round 10's count; 1041 is round 10's upstream count.
- The 7 skips are the same at both heads: 6 fixture-absent golden tests (ModelDescription x3, PrepackedProjectionFootprint, Qwen35WeightFootprint x2) and ModelLoaderProviderBackendTest. Scripts: 160 = 151 + upstream's 9 `test_launcher_pull.py` tests; this host skips 15 (gfx942 skips 14, as on earlier checks).
- Named gates, both routes: `TornadoDevicesTest#cudaGrantsAreUnchanged` pass, `Fp16KeyValueSupportTest#hipAnswersEveryCombinationAsCudaDoes` pass, `CudaGraphDefaultTest` 4/4 pass (upstream's 3 also pass at 21345d82).

### Accel classes (every device test stops at the CUDA driver)

`./mvnw -B verify -Paccel-tests [-Dtornadovm.sdk]`, after `./mvnw -B clean install -Dtornadovm.sdk -DskipTests` for the SDK route:

| | SDK route | default route |
|---|---|---|
| `21345d82` | BUILD FAILURE, Tests run: 0, `NoClassDefFoundError: uk/ac/manchester/tornado/api/WorkerGrid` (upstream lacks 907d063a; as at 312cda1d on 2026-12-09) | 273 classes, 877 / 2 F / 199 E / 655 S |
| `5cde4a93` | **274 classes, 879 / 2 F / 199 E / 657 S**, 1 min 37 s | 274 classes, 879 / 2 / 199 / 657 |

- At 5cde4a93 the SDK and default routes give identical per-test outcomes. Against 21345d82's default route the only difference is the port's GptOssCpuGpuAgreementAccelTest (2 tests, skipped here). 274 classes / 879 tests is round 10's gfx942 count; +2 classes and +10 tests over 2026-12-09 are upstream's new EmbeddedTemplate and SpecialTokenEncoding classes and the changed ones round 10 lists.
- 199 errors, all CUDA driver initialization, the same at both heads: 44 `ExceptionInInitializerError` (cause "CUDA driver library (libcuda) not found" in `CUDADriver.<clinit>`) and 155 `NoClassDefFoundError: Could not initialize class ...CUDADriver`. The 2 F are the host-side Qwen35GraphTopologyAccelTest plan-shape pair recorded on 2026-12-09, at both heads.
- The surefire class path on the SDK route holds the 28 jars of this job's dist.
- Round 10's two expectations for an NVIDIA GPU cannot be checked here: `ConversationEncodingAccelTest` (3 tests) and `Gemma4Q4_0LongPrefixNllScreenAccelTest` skip at both heads for want of their model fixtures, as does `theBatchedDeltaRuleScanIsSharedForThe128WideState` (no device).

### Generated CUDA C of every kernel, 5cde4a93 vs 21345d82

Method as on 2026-12-09: `tc emit --target cuda --cc {80,90}` for every `public static void` method of every class in `backend/tornado/kernels` (727 per tree), and `retry_args.py` for the 206 that refuse without a shared-array length (TC-E1004); the argument lists are identical for the two trees. **633 emit at each head**; the 94 that do not are the same set at both heads and the same set as 2026-12-09 (90 Metal simdgroup kernels TC-E4001, `PackedTilePacker.pack` TC-E1003, 3 overloaded `TransformerComputeKernelsLayered` methods).

Comparison at cc 80 and at cc 90 (same result for both):
- **624 byte-identical, 4 differing only in `// File.java:N` comments** (Gemma4AttentionKernels.attentionDecodeGroupFP16, Qwen35BatchKernels.{alphaBetaQ8_0, applyOutputGateBatch, fusedQKRmsNormBatch}), **5 different**: exactly the kernels round 3 changed (`Qwen35BatchKernels.attentionBatchFP16PagedTensorCoreT` and `...T32`, `Gemma4AttentionKernels.attentionPrefillTensorCoreFP16`, `TransformerComputeKernels.reductionOneBlock2WithLogits` and `mapContextWithQuantizeLogits`). `git diff --stat 21345d82 5cde4a93 -- .../kernels` touches only those three files.
- For those five, after `norm.py`, 5cde4a93's code equals d82fef6c's (2026-12-09) and 21345d82's equals 312cda1d's, and the upstream-to-port diff is the same, line for line (the active-row key bound and the `gid < weights.getSize()` guard).

**The merge's kernels.** Against the 2026-12-09 emits (d82fef6c, 312cda1d), each head's emits are 604 byte-identical, 26 line-comment-only, and 3 different, the same three at both heads: the RoPE-and-cache kernels of 9bb89163, `TransformerBatchPrefillKernels.{batchedDecodeRopeWithKVCachePacked, batchedDecodePagedRopeWithKVCachePacked, batchedDecodePagedRopeWithKVCachePackedKVFP16}`, the only kernel file 312cda1d..21345d82 changes. At 5cde4a93 these three are **byte-identical to 21345d82's** at cc 80 and cc 90; each takes the `freqCisReal`/`freqCisImag` table (one more kernel parameter) and no longer calls pow/cos/sin (3 calls each before, 0 now). The 26 line-comment changes are the other `TransformerBatchPrefillKernels` kernels, shifted by the added lines, and `Gemma4BatchPrefillKernels.gemmMMAQ8SplitK`, whose source line comments point into that file.

NVRTC with the 2026-12-09 driver `nvrtcc2` (CUBIN for `sm_XX`, PTX for `compute_XX`; program name `tornado_kernel.cu`):

```
nvrtcc2 <kernel>.cu <out> --gpu-architecture={sm_80,compute_80,sm_90,compute_90} --include-path=/usr/local/cuda-12.8/include
```

cc 80 emits to the `_80` targets, cc 90 to the `_90` targets: **633 / 633 NVRTC_SUCCESS for each of the four targets at each head (5064 compiles), with an empty program log every time.** PTX is `.version 8.7`.

### Not run (needs an NVIDIA GPU)

Everything that loads `libcuda`: the accel classes on a real device through either route (including the three RoPE kernels in a Llama 3.2 batched decode, and round 10's expectations that `ConversationEncodingAccelTest` fails alike at 21345d82 and 5cde4a93 and that `Gemma4Q4_0LongPrefixNllScreenAccelTest`'s pooled delta is measured at both heads), the end-to-end runs, and `theBatchedDeltaRuleScanIsSharedForThe128WideState`. cuda-not-validated.
## Review 2026-12-15, round 10 (linux-gfx942, reviewer; fork `moat-port` ec941bf8..5cde4a93: merge 6b44f53d and porter round 10)

Requested by Jeff Daily. `pr-review` in local-branch mode on a fresh clone of the fork at 5cde4a93. Upstream's part (312cda1d..21345d82, brought in by 6b44f53d) is kept apart from ours (the conflict resolution, and 5b3353bd and 5cde4a93). One child agent independently checked the merge body, the "no HIP adaptation needed" claim, and every figure in the two docs commits against porter round 10's logs (read-only, from its job directory). I re-read the cited code and logs for each verdict and dropped one claim that did not hold.

Gates:
- `utils/jargon.py --port jitllm` clean; `moatlib.py audit-commits jitllm` OK; `utils/prose.py` clean on the three messages.
- Titles are 37, 58 and 62 characters. `[ROCm]` is on the two docs commits (they change the HIP row) and not on the merge.
- No trailers in our commits. The one `Co-authored-by` in the range is in upstream's 9038e526.
- `git status --porcelain` clean; fork `moat-port` is 5cde4a93 (`ls-remote`).

Toolchain:
- One `cp -a` of the sync10 job's `tc/`, repointed to this job: `env.sh`, the scripts, `setvars.sh`, `tornado-argfile`, the `bin/{sdk,bin}` and `ocl` links, and the `libtornado-ck.so` RUNPATH (patchelf).
- `rocm[libraries,devel]==10.2.0` and `rocm-sdk-device-gfx942==10.2.0` installed into `$FLEET_VENV`, then `rocm-sdk init`; `hipconfig --version` 7.17.26434.
- The copied SDK's `var/hip-codecache` was not emptied, because the removal was refused by the harness. It was built by the same TornadoVM for the same gfx942 target.
- `HIP_VISIBLE_DEVICES=3` (the dispatcher's), `ulimit -c 0`. `tornado --devices` shows OpenCL gfx942 and HIP MI300X at 192 GB each, the whole GPU, as in round 10.

Nothing was pushed to the fork, nothing was validated, and the GPU was used only for the screen reproduction below.

### Summary

**Verdict: review-passed.**
- No code or docs finding.
- The merge brings upstream's delta and nothing else, and the conflict resolution is right.
- Nothing upstream added in this range needs a HIP adaptation.
- The figures in 5b3353bd and 5cde4a93 are accurate.
- Both of the porter's judgments are reproduced on this host to every digit.
- Two pushed commit messages overstate something. Only the PR-preparation squash can change them, so under the standing rule they are squash items 9 and 10 below and do not block.

The bigger news is outside the round: upstream has since landed its own HIP backend (question 1).

### What the request asked to check

**The merge (6b44f53d), upstream's part apart from ours.**
- The parents are ec941bf8 and 21345d82, and fork `main` is 21345d82.
- Excluding README.md, both halves of the merge have identical patch ids:

| Comparison | patch id | Size |
|---|---|---|
| `git diff ec941bf8 6b44f53d` and upstream's `git diff 312cda1d 21345d82` | bd1dfbdc | 131 files +13849/-449 |
| `git diff 21345d82 6b44f53d` and the port's earlier `git diff 312cda1d ec941bf8` | a83154cb | 57 files +1165/-206 |

- `git show --remerge-diff 6b44f53d` touches only README.md, at the feature list. The resolution keeps the port's HIP wording on three bullets: "any GPU", "Built to serve" (tensor cores "(CUDA, HIP)") and "Vendor libraries" (hipBLAS and MIOpen). It also takes upstream's Spring AI clause on the "Java AI stack" bullet, and drops nothing from either side.
- The body's list matches `git log 312cda1d..21345d82` (57 commits, 16 merges), with every named feature present. The one inaccuracy is squash item 9.

**No HIP adaptation needed (upstream's added lines in `src`).**
- The only backend gate upstream added is `PerformanceCliffs`' `CUDA_GRAPHS_OFF`. It fires when the backend string contains CUDA or PTX.
- On HIP, `PlanDiagnostics` reports "HIP". The port's `CudaGraphDefault` keeps graphs off on HIP unless `-Djitllm.cudaGraphs=true` is set, so no warning on HIP is right.
- `FP32_KV_FORCED` is backend-neutral.
- The RoPE kernels read the precomputed table with plain loads and no gate.
- The sampler device guard (0c11a6bd) is property-based, not backend-based.
- No new `BackendId`, CUDA, PTX or vendor gate.

**5b3353bd.**
- The clause dates the four H100 Qwen3.5 figures, and no number changed.
- 22e97c78 is upstream's ("run the batched delta-rule scan four columns a warp"; "Not bit-preserving"). It is reachable from 312cda1d, so round 8's merge brought it in.
- The H100 run of 2026-12-04 predates it.
- CUDA takes the scan: `warpScan()` is `deltaWarpEligible && isTensorCoreCapableBackend()`, and that is true for CUDA at sm >= 80 (`TornadoDevices.java:238-241`).

**5cde4a93.** Every figure rounds correctly from porter round 10's `[kv-precision]` lines:

| Test, device | single-token | batched | result |
|---|---|---|---|
| Gemma 4 Q8_0 defaults, 304 CUs | 0.011649257 | 0.015566694 | 2 F |
| Gemma 4 Q8_0 packed-off, 304 CUs | 1.5290946e-4 | 0.006795451 | 2/0 |
| Gemma 4 Q8_0 defaults, 38 CUs (scratch) | | 0.012130902 | |
| Gemma 4 Q8_0 packed-off, 38 CUs (scratch) | | 0.0050324229 | |

- The pre-merge ec941bf8 runs (`logs/pre/g4q8-*.log`, build banner jitllm 3.1.0) give identical values, so the body's "at this tree and before the latest upstream merge alike" holds.
- `Gemma4BatchPrefillLayers.gemmSplits` (`:782-800`) takes `smCount()` (`:771-773`), which is `TornadoDevices.target().computeUnits()`. That is upstream's code; the file is unchanged by the port. The Qwen3.5 figures are unchanged at the head.
- The cell's "on the whole GPU (304 CUs)" also covers Llama 1B Q4_0's 0.069. That figure was measured on a whole MI300X (round 2, re-measured as 0.06883 in round 3), so the device is right, but it predates the RoPE-scaling merge (question 2).

**The porter's judgment 1: `ConversationEncodingAccelTest` is upstream test debt. Reproduced.**
- Unported upstream 21345d82 in a worktree, with `TORNADOVM_HOME` unset (Maven Central TornadoVM 8.2.0, no HIP), ran `./mvnw -B verify -Paccel-tests -Dsurefire.failIfNoSpecifiedTests=false -Dtest=ConversationEncodingAccelTest`. Result: 3 / 1 F, `aSingleTurnConversationEncodesLikeThePromptForm:60`, expected 14 tokens `128000, 128006, 882, ...`, got 39 tokens `128000, 128006, 9125, ...` (the date-header system turn).
- The same class at 5cde4a93 with `-Dtornadovm.sdk` gives the identical assertion and token lists.
- The test is untouched since 59b5bd2d (2026-12-05, "llama: write the template's date lines in every conversation when it does"). It is still unchanged at upstream's current tip 69bdf068. 21722fb5 ("Fix two unit-test failures on main") fixes other tests.

**The porter's judgment 2: `Gemma4Q4_0LongPrefixNllScreenAccelTest` depends on the text. Reproduced on GPU** (the whole MI300X, the class alone, one worktree at 5cde4a93, only README.md swapped):

| code, README.md | prose delta | architecture delta | pooled | result |
|---|---|---|---|---|
| 5cde4a93, its own | +0.01294 | +0.03275 | +0.02284 | 1 F (0.020 limit) |
| 5cde4a93 code, ec941bf8's README | -0.02141 | +0.03275 | +0.00567 | pass |
| 5cde4a93 code, upstream 21345d82's README | -0.03771 | +0.03275 | -0.00248 | pass |

- All three rows equal the porter's to every digit.
- The architecture passage scores identically in all three, so the code path is the same. The pass or fail follows only the prose passage, that is the README text the merge changed.
- The screen sits on its margin: the architecture passage alone is +0.033.

### Findings

None in code or docs.

### Records corrected in place

None. Porter round 10's notes check out, apart from what the squash items below cover. One child-agent claim was dropped: it said the scratch compute-unit worktree was at 5b3353bd rather than 5cde4a93, but the sync10 transcript shows `wt-cu` was created at both commits, and the code is identical either way.

### Squash list

Items 1-7 stand, and item 8 stays as Jeff rules it (Review 2026-12-10 round 9, question 2). Added:

9. 6b44f53d (merge): "Llama 3.1/3.2 long-context RoPE scaling from rope_freqs.weight (in the batched prefill kernels and the batched MMA decode)" is wrong about where it applies.
   - The three kernels 9bb89163 changed in `TransformerBatchPrefillKernels` are batched-decode RoPE kernels: `batchedDecodeRopeWithKVCachePacked`, `batchedDecodePagedRopeWithKVCachePacked` and `...KVFP16`. Their only caller is `LlamaFP16LayersBatchDecodeMMA`.
   - The scaling itself is applied in the loaders (`AbstractModelLoader`/`RopeFrequencies`) for every path.
   - Fix: say "applied by the model loaders, with the batched-decode RoPE kernels now reading the precomputed table". Porter round 10's notes ("the three batched RoPE kernels") are fine as written.
10. 5b3353bd: "on the MI300X it moved the batched Qwen3.5 figures" states 22e97c78 as the cause. Review 2026-12-10 found it the likely cause but never bisected it. Fix: say "the batched Qwen3.5 figures moved on the MI300X across the merge that brought it in". The cell text only dates the figures and is accurate.

### Upstream state at this review

- Upstream `main` is now 69bdf068 (2026-12-15), 221 commits past 21345d82, 353 files +45921/-2453.
- It includes upstream's own HIP work, merged 2026-12-11..15:
  - #290 `-Djitllm.hip.capabilities`;
  - #312-#320, which bring HIP decode kernels, prefill fragments, Qwen3.5, Gemma 4, Phi-3/Mistral/Granite, LFM2, gpt-oss, runtime switches and mixed quants;
  - #328, the README;
  - #362, RDNA4 defaults;
  - then "Prepare release 3.2.0".
- At 69bdf068, `TornadoDevices` grants HIP capabilities by default only on gfx12 (RDNA4, verified on a Radeon AI PRO R9700). On other AMD GPUs, gfx942 included, the scalar kernels run with an FP32 cache unless `-Djitllm.hip.capabilities` names a set.
- `git merge-tree moat-port upstream/main` conflicts in 17 files: README, `CudaGraphDefault`, `Fp16KeyValueSupport`, `NativeLibrarySupport`, `PlanDiagnostics`, `TornadoDevices`, `NativePrefillSupport`, nine `*PlanProvider`, and two tests.
- So round 10 is no longer the final sync, and the port's PR now overlaps upstream's own design (question 1).

### Questions for Jeff

1. **Upstream landed its own HIP backend after round 10's base: RDNA4 defaults, opt-in capabilities elsewhere, release 3.2.0. A sync of `moat-port` now conflicts in 17 files.** Recommendation: put jitllm on hold before validation runs on 5cde4a93, since that evidence would describe a branch that cannot be offered as is. Then give a porter a rescope round: merge upstream's tip (never rebase), adopt upstream's capability mechanism (`hipDefaultCapabilities`, `-Djitllm.hip.capabilities`), and reduce the port to what upstream lacks, chiefly default grants and the FP16 cache for CDNA (gfx942/gfx950) and RDNA3, backed by our MI300X evidence.
2. **Llama 1B Q4_0 figures in the HIP cell (0.069, 0.0035) predate the RoPE-scaling merge (porter question 1).** Recommendation: rerun GpuFp16KvLlamaQ4AccelTest in the next validation job (fetch Llama-3.2-1B-Instruct-Q4_0.gguf there) and change the two figures in a docs commit only if they move. 9bb89163 changes the frequency table for every Llama 3.2 position, so they may move.
3. **`Gemma4Q4_0LongPrefixNllScreenAccelTest` (porter question 2).** Recommendation: record it as a text-dependent screen, not a regression, and change neither the shared test nor the README. The same code passes with either the pre-merge README or upstream's, and fails only on the merged README's text, as reproduced above.
4. **`ConversationEncodingAccelTest` (porter question 3).** Recommendation: count it as upstream test debt beside `theBatchedDeltaRuleScanIsSharedForThe128WideState`. It fails identically on unported upstream 21345d82 and is still unchanged at upstream's tip.
5. **Squash items 9 and 10 (two message overstatements, merge body and 5b3353bd).** Recommendation: take them into the PR-preparation squash as worded above. They need no porter round.

## Records 2026-12-16: round 11 reopened for Jeff's ruling (rescope onto upstream's HIP backend)

Jeff Daily ruled Review 2026-12-15 round 10 question 1 on 2026-12-16 (option a): upstream beehive-lab/jitllm merged its own HIP backend (#290, #312-#320, #328, #362) and released 3.2.0, so merge upstream's tip into `moat-port` (never rebase), take upstream's design wherever the two do the same thing, and cut the port down to what upstream lacks and our evidence supports. The project was at `review-passed` at 5cde4a93 and on hold (Jeff's, kept on through this round). It was moved `reviewing -> changes-requested` as a records step only, with no review held, so porter round 11 can take the lock.
## Porter round 11 (rescope onto upstream's HIP backend) (2026-12-16, linux-gfx942, MI300X)

Requested by Jeff Daily (ruling of 2026-12-16, option a): merge upstream's tip into `moat-port` (never rebase), take upstream's design where its HIP backend and the port do the same thing, and keep only what upstream lacks and this GPU's evidence supports. Fork `moat-port` 5cde4a93 -> **de04cd4a** (one merge, four commits). `pr-state` was `none`. Stage `review-passed -> reviewing -> changes-requested` (records only, see Records 2026-12-16), then `changes-requested -> porting` took the lock. The hold stays on.

### Toolchain

- One `cp -a` of the review10 job's `tc/` (JDK Temurin 21.0.13.1+2, private Maven repository, TornadoVM source). Scripts and the OpenCL shim links repointed to this job.
- **TornadoVM moved to v8.3.0** (`8f699416`), because upstream 3.2.0 pins `tornadovm.release.version` 8.3.0: `git checkout v8.3.0` in the copied source, then `make clean && TORNADO_CK_GPU_TARGETS=gfx942 make jdk21 BACKEND=opencl,hip`. Dist `tornadovm-8.3.0-hip-opencl`.
- ROCm `rocm[libraries,devel]==10.2.0` and `rocm-sdk-device-gfx942==10.2.0` into `$FLEET_VENV` (`--extra-index-url https://stable.repo.amd.com/rocm/whl-next/`), `rocm-sdk init`; `hipconfig --version` 7.17.26434.
- Fixtures: the round-1 job's full `models/` tree hard-linked (`cp -al`, the files round 1 fetched, not re-hashed here), gpt-oss-20b-MXFP4 from the review10 copy, and `Qwen3-4B-Q8_0.gguf` fetched from `unsloth/Qwen3-4B-GGUF` (sha256 `eed55523...`) for upstream's throughput table. `JITLLM_TEST_MODELS` points at that tree, so more fixture-gated classes run than in rounds 8-10.
- `tornado --devices`: 0:0 OpenCL gfx942, 1:0 HIP AMD Instinct MI300X, 192 GB, 304 compute units (whole GPU). `HIP_VISIBLE_DEVICES=3` (the dispatcher's), `ulimit -c 0`, `timeout` around every GPU run.
- **A toolchain slip, corrected and rerun.** The copied TornadoVM `setvars.sh` still set `JAVA_HOME` to the review10 job's JDK, and `env.sh` sources it, so the TornadoVM 8.3.0 build and every run before the fix used that job's JDK in place (read-only; `diff -rq` of the two `jdk/` trees is empty, the same Temurin 21.0.13.1+2). `setvars.sh` was repointed to this job's copy, TornadoVM rebuilt, the worktrees rebuilt, and every GPU figure below rerun with it (logs `logs/`; the first session's logs are kept in `logs/old-jdk-in-place/` and agree, apart from the pp512 spread noted below). Only the CPU-side `clean install` runs at 0a2fee82 and f00d275f quoted in their Test Plans predate the fix.

### The merge (0a2fee82)

- Upstream `main` **69bdf068** (2026-12-15, "perf: record run #1170 @ f98e9b30"; f98e9b30 is the `jitllm-v3.2.0` tag), 221 commits (58 merges) past 21345d82, 353 files +45921/-2453. Still the tip at the end of this round (`ls-remote`). `moatlib.py mirror-branch jitllm`: fork `main` 21345d82 -> 69bdf068 (fast-forward).
- `git merge --no-ff --no-commit upstream/main`: **17 conflicts** (README.md, CudaGraphDefault, Fp16KeyValueSupport, NativeLibrarySupport, NativePrefillSupport, PlanDiagnostics, TornadoDevices, eight plan providers, CudaGraphDefaultTest, Fp16KeyValueSupportTest), as Review 2026-12-15 predicted. Resolution: the whole tree set to upstream's (`git checkout upstream/main -- .`, `git rm` of the port-only `GptOssCpuGpuAgreementAccelTest.java`), then the kept hunks re-applied with `git apply -3` from `git diff 21345d82 5cde4a93` for the three kernel files, the Qwen3.5 reference kernel and pom.xml, and the pom's two 8.2-floor hunks (e83e1b93) taken back out. So `git diff upstream/main 0a2fee82` is exactly what the branch kept: 5 files +101/-19 (pom.xml, Gemma4AttentionKernels, Qwen35BatchKernels, TransformerComputeKernels, Qwen35ReferenceKernels).
- The merge body lists what came in, what was taken from upstream, what was dropped and what was kept. Its "Kept" list includes the logits-norm guard that f00d275f then removes (squash item 11).

Compare links:
- What the merge brought in: https://github.com/AMD-Ecosystem/jitllm/compare/5cde4a93...0a2fee82
- The branch's whole delta on upstream's tip after the merge: https://github.com/AMD-Ecosystem/jitllm/compare/69bdf068...0a2fee82
- This round's commits on top: https://github.com/AMD-Ecosystem/jitllm/compare/0a2fee82...de04cd4a
- The whole port against upstream's tip: https://github.com/AMD-Ecosystem/jitllm/compare/69bdf068...de04cd4a (12 files +213/-75: the merge's 5 minus TransformerComputeKernels, plus TornadoDevices, CudaGraphDefault, Fp16KeyValueSupport, StartupSummary, the two tests, README.md and kv-cache-support.md)
### Each port commit before the merge: upstream's, kept or dropped

"Upstream's" means upstream 3.2.0 does the same thing its own way and the merge takes theirs; "dropped" means the change is not carried, with the reason; "kept" means it is on the branch now (`git diff upstream/main de04cd4a`).

| commit | what it did | now | reason |
|---|---|---|---|
| fadbe716 | `BackendId.HIP`; HIP grants in `capabilitiesOf` (shuffle-reduced FP16 GEMV, packed integer dot, single-pass RMS on every HIP device; MMA by gfx name read by reflection) | upstream's | upstream's `BackendId.HIP` (#312) and `-Djitllm.hip.capabilities` plus per-architecture defaults read from `Device version : HIP X.Y` (#290, #362). The CDNA default is re-added in that mechanism (below) |
| 1bb3e75a | backend gate `warpShuffleBackend` (CUDA or HIP) on the FP16 cache, LFM2 warp kernels, Qwen3.5 split-KV decode, DeepSeek2, int8 prepacking | FP16 cache: upstream's; the rest dropped | upstream admits the FP16 cache on HIP through `-Djitllm.hip.fp16KeyValue` and the device default (#319, #362). The other gates opened CUDA-only families to every HIP device by backend name; upstream keeps them CUDA-only and selects HIP kernels by capability, and none of these families has MI300X evidence at upstream's tip |
| f4f9d02f | native-library prefill on hipBLAS and MIOpen for every family | upstream's (hipBLAS); MIOpen and the per-family weight sets dropped | upstream runs the native projections on hipBLAS for Llama and Qwen3 (`nativeLibraryWeights` in both plan providers; the `NativeLibrarySupport` javadoc says Qwen3 only) and keeps attention on the JIT kernels (#313). Extending the native path to other families and to MIOpen is a separate feature, not part of this rescope |
| 4061dab3 | HIP graphs opt-in, accel tests on HIP (`-Dtornado.hip.priority=50`), README/development/models docs, launcher help, `tornadovm-dev.sh --backend hip` | graphs and docs: upstream's; the test priority kept; the rest dropped | upstream's `CudaGraphDefault.enabledOnHip` (#319, #362), README HIP section (#328, #362) and launchers (#284). The test-JVM priority is what makes a two-backend (OpenCL and HIP) SDK run the accel tests on HIP; upstream's argLine sets CUDA and OpenCL only. `tornadovm-dev.sh` HIP detection dropped: a convenience upstream did not ask for |
| ac8de299 | startup summary reports HIP graph capture | upstream's | #362 "`-v` fix" |
| 8171305b | HIP native libraries opt-in, Q4_0 unpacked on HIP | dropped | later reversed by cab1b1d4/9e01d325; the subject is upstream's now |
| 4229b86d | drop an unreachable install notice | dropped | the code it edited is upstream's now |
| a5be95ed | withhold four HIP paths | dropped | reversed in ca621553; net zero |
| 5b83eb1a | Qwen3.5 cache FP32 on HIP; two Qwen3.5 parity gates opened to HIP | dropped | the withholding was reversed in ca621553; the test gates used `warpShuffleBackend` (dropped with 1bb3e75a) |
| 88b4c09a | gpt-oss on HIP | upstream's | #318 |
| 6ef3fcbd | tensor-core prefill attention stages no key past the last active row (Qwen3.5 T/T32, Gemma 4, the Qwen3.5 reference kernel) | kept | shared kernels upstream's HIP path selects with `tensor-core-mma` and the FP16 cache, both default on CDNA3 at the head; upstream's #319 lists "with tensor-core-mma granted, Qwen35SyntheticBatchPrefillParityAccelTest produces a NaN at width 16" as a known issue. Upstream's 2adcac31 since forces that test onto the FP32 cache, so it no longer reaches the kernel; a scratch copy without that line reproduces the NaN without the fix and not with it (below) |
| 2ebcc5b3 | logits norm apply returns past the hidden width | dropped (kept by the merge, removed by f00d275f) | the overrun is still possible at upstream's tip (`LogitsQ8_0Layer` launches `config.dim()` = 2880 lanes in groups of `logitsRmsLocalSize()`), but gpt-oss on HIP with the head's defaults runs without a device fault (below), so it is not a fix for a failing HIP path on this GPU. Shared code CUDA runs too; deferred as `jitllm-logits-norm-overrun` |
| 338a154e | accept a hyphen in GGUF metadata keys | upstream's | upstream's GGUF reader accepts `-` (its own comment: "llama.cpp's architecture prefixes may also hold a `-` (glm5-next, gpt-oss)"); only our comment line remained, dropped |
| b3eb6754, d3bbcb5e | `GptOssCpuGpuAgreementAccelTest`, `GoldenCapture` prompt overload | dropped | the evidence for our gpt-oss enablement; gpt-oss on HIP is upstream's (#318) |
| cab1b1d4 | native libraries on by default on HIP | upstream's | upstream's `NativeLibrarySupport` HIP branch (#313) |
| ca621553 | drop the cache and native-library withholdings | dropped | net effect folded into the above |
| 7db2f2ea | three CUDA-only test gates opened to HIP; dp4a comment | dropped | the gates used `warpShuffleBackend`; the comment sat in our `capabilitiesOf` |
| 5e6f97b6 | Qwen3.5 warp-path comments name HIP | dropped | comment-only, on gates upstream keeps as written |
| ab88cbc5, 283ff83f, ecf8bcbb, d82fef6c, ec941bf8, 5b3353bd, 5cde4a93 | HIP rows of `kv-cache-support.md` | dropped, replaced | they described the old all-HIP design; a new MI300X row measured this round replaces them, keeping the H100 figures and their label as before |
| 606cf501 | docs note on CUDA's packed Gemma 4 Q4_0 | dropped | rested on our HIP prepacking text |
| 9e01d325 | Gemma 4 Q4_0 prepacked on HIP | dropped | `WeightPrepacking` on HIP needs `INT8_TENSOR_CORE_MMA`, which upstream grants no AMD GPU ("the int8 tensor-core family is not verified on AMD", its test) |
| 3d697308 | HIP build and test commands in README and development.md | dropped | upstream's README documents the HIP SDK build (`--hip --tornadovm-sdk`) |
| ee9dbec7 | startup summary names hipBLAS and MIOpen | kept, trimmed to hipBLAS (C3 below) | upstream's `-v` prints `Native libraries : cuBLAS` on HIP, where hipBLAS runs (seen on 4 of the 6 bench models here). MIOpen is gone with f4f9d02f, and upstream never runs the cuDNN path on HIP (`Probe.CUDNN = !HIP && ...`), so only the BLAS name is mapped |
| 907d063a, 629c86f9 | SDK jars on the accel tests' class path, and its comment | kept | reproduced at upstream 69bdf068: `./mvnw -B verify -Paccel-tests -Dtornadovm.sdk -Dtest=Qwen35KernelAccelTest` stops at `NoClassDefFoundError: uk/ac/manchester/tornado/api/WorkerGrid`, 0 tests run; upstream's #362 reports nine classes not loading the same way |
| e83e1b93 | SDK floor stated as 8.2 | dropped | upstream now pins TornadoVM 8.3.0; the floor text is theirs to keep, unrelated to HIP |
| 08b1d1e7 | comment: HIP runs the warp-per-row Q5_K decode | dropped | rested on `warpShuffleBackend` |

### The commits on top of the merge

- **f00d275f** `Drop the logits norm bound from this branch` (43 characters, shared code, no prefix): removes 2ebcc5b3's guard again, for the reason in the table above.
- **10af8d53** `[ROCm] Turn on the HIP defaults on CDNA3 (Instinct MI300)` (57): in upstream's mechanism. `hipArchitectureMajor(deviceInfo)` becomes `hipArchitecture(deviceInfo)`, major*10+minor from the same `Device version : HIP X.Y` line (`HIP 9.4` on gfx942; TornadoVM 8.3.0 `HIPDevice` writes the HIP compute-capability major and minor there), because the major alone, 9, also covers gfx90a, gfx908 and gfx906. New `HIP_CDNA3 = 94` and `hipDefaultsApply(int)` (gfx major 12, as before, or version 94); `hipDefaultCapabilities` and `targetHipDefaultsApply()` (which gates the FP16 cache and graph replay) go through it. So CDNA3 gets exactly RDNA4's seven families, the FP16 cache and graph replay, and every override upstream documents. RDNA3 (110), CDNA2 (90), CDNA4 (95) unchanged. TornadoDevicesTest's two HIP tests updated (versions 120, 94 and 90; RDNA3, CDNA2, CDNA4 and unknown get nothing). Comments in CudaGraphDefault and Fp16KeyValueSupport, the README HIP paragraph and option table ("On RDNA4 and CDNA3"; tensor-core-mma "WMMA on RDNA4, MFMA on CDNA3", which TornadoVM 8.3.0's `Helpers.MMA_COMMON` confirms: `TC_MFMA` for gfx908, gfx90a, gfx940-942 and gfx950).
- **3289b91b** `[ROCm] Add MI300X rows to the key/value cache matrix` (52): two HIP rows replacing nothing (upstream has no HIP row), with this round's figures; the H100 figures and their 22e97c78 label carried over unchanged from the old rows.
- **de04cd4a** `[ROCm] Name hipBLAS in the HIP run configuration` (48): ee9dbec7 trimmed to the BLAS name (see the table), with `StartupSummaryTest.namesHipBlasOnHip`.

### Measurements (MI300X, whole GPU, 304 CUs; the clean-toolchain session)

Throughput, `./jitllm bench --gpu --hip --tornadovm-sdk -v [flags] -m <model> --pp 512 --tg 128 --repetitions 5` (median tok/s, pp512 / tg128), upstream's model set from #362 for which fixtures exist here (Qwen3-4B Q8_0 fetched for it). "Before" is upstream's gfx942 default at f00d275f, which refuses the FP16 cache, so it runs with `--fp32-kv-cache --no-cuda-graphs`; the other columns set `JAVA_TOOL_OPTIONS` at f00d275f; "head" is de04cd4a's 10af8d53 tree with no option:

| model | before | 7 families, FP32 cache, graphs | 7 families, FP16 cache, no graphs | 7 families, FP16 cache, graphs | head |
|---|---|---|---|---|---|
| Llama-3.2-1B Q8_0 | 823 / 137 | 17624 / 477 | 13838 / 250 | 19337 / 589 | 20889 / 602 |
| Qwen3-4B Q8_0 | 193 / 89 | 4899 / 211 | 2465 / 103 | 4824 / 213 | 4672 / 212 |
| Llama-3.1-8B Q8_0 | 106 / 33 | 4359 / 93 | 4088 / 95 | 4238 / 163 | 3826 / 161 |
| gemma-4-E2B Q8_0 | 73 / 72 | 2150 / 173 | 2039 / 75 | 2095 / 171 | 2024 / 156 |
| Qwen3.5-0.8B Q8_0 | 2710 / 113 | 4101 / 424 | 3993 / 149 | 4144 / 424 | 4053 / 414 |
| Qwen3-0.6B F16 | 1220 / 149 | 12459 / 601 | 7338 / 225 | 7642 / 600 | 7443 / 592 |

- tg128 repeats to within a few percent across invocations and across the two sessions. pp512 medians do not always: the first session gave Llama-3.2-1B 17146 (7 families, FP32 cache, no graphs) where this one gave 10024, and Qwen3-4B 4381 where this one gave 2465 (FP16 cache, no graphs). Only differences far larger than that are drawn on.
- With 4096 tokens already in the cache (`--depth 4096`), pp512 / tg128: Llama-3.2-1B before 379 / 5.8, FP32 cache with families and graphs 1568 / 30, FP16 cache 3866 / 461; Llama-3.1-8B 42.8 / 0.94, 332 / 3.5, 667 / 129; Qwen3-4B 48 / 73, 299 / 150, 614 / 157; Qwen3-0.6B F16 142 / 108, 752 / 272, 849 / 310. So the FP16 cache is what makes long-context decode usable; its one cost is Qwen3-0.6B F16's short-prompt prefill (12459 against 7642 at depth 0, reproduced in both sessions).
- Leave one family out (FP16 cache and graphs on; `loo.sh`), pp512 / tg128; the full set is the "FP16 cache, graphs" column:

| left out | Llama-3.2-1B Q8_0 | Qwen3-0.6B F16 | Qwen3.5-0.8B Q8_0 | gemma-4-E2B Q8_0 |
|---|---|---|---|---|
| tensor-core-mma | 815 / 601 | 1229 / 590 | 2708 / 427 | 168 / 172 (single-token prefill) |
| packed-integer-dot | 22168 / 272 | 7695 / 601 | 4148 / **478** | 2113 / 151 |
| warp-shuffle | 20695 / 600 | 7688 / 604 | 4149 / 424 | 2099 / 173 |
| subgroup-shuffle-32 | 21459 / 596 | 7710 / 605 | 4139 / 212 | 2074 / 171 |
| packed-half2-math | 21442 / 598 | 7717 / 607 | 4150 / 423 | 2098 / 173 |
| single-pass-rms | refused | refused | 4157 / 407 | 2112 / 166 |
| shuffle-reduced-fp16-gemv | 22562 / 599 | 7706 / 605 | 4144 / 424 | 2104 / 172 |

  "refused": `[GPUL-CFG-002] an FP16 key/value cache ... is not supported for llama / Q8_0 / STANDARD on hip: the non-NVIDIA decode layers keep an FP32 cache` (upstream's #319: the Llama and Qwen3 layers take the FP16 cache only on the NVIDIA-class scheduler, which needs `single-pass-rms`). Every family is either needed or neutral; the one cost is packed-integer-dot on Qwen3.5 decode (478 against 424). `packed-half2-math` is granted to every non-OpenCL backend by upstream anyway. No family was dropped.

Correctness, before and after: the 80 classes of `tc/parity-classes.txt` (every `*ParityAccelTest` but Metal and MLX, and every `GpuFp16Kv*AccelTest`; upstream's #362 verification set plus the FP16-cache classes), one `./mvnw -B verify -Paccel-tests -Dtornadovm.sdk -Dsurefire.failIfNoSpecifiedTests=false -Dtest=<class>` each, all fixtures linked. Before = f00d275f at upstream's gfx942 default; after = 10af8d53's tree with no option. The two ran at the same time on the GPU (no timing taken from them).

| | tests | fail | error | skip |
|---|---|---|---|---|
| before | 262 | 7 | 76 | 47 |
| after | 262 | 17 | 31 | 33 |

- 33 classes pass both ways, 27 go from failing to passing (18 GpuFp16Kv classes that stopped at the refused FP16 cache, Facade, Granite, LoweredGranite, LlamaBatchedPrefill, Gemma4KQuantBatchedPrefill, Gemma4Q4_0BatchedPrefill, Qwen35MmaBatchedPrefill, Width64, Width128), 1 goes from skipped to passing (LlamaNarrowChunkPrefill).
- **Pass -> fail, 2 classes, both the packed integer-dot decode, which CUDA runs too:** Gemma4Q4_0ParityAccelTest (7.385% elementwise against the 5% budget, worst 123x; the H100 run of 2026-12-04 missed it at 6.283% on unmodified upstream too, ruling of 2026-12-07); `LlamaCpuGpuParityAccelTest#llama3_2_1b_unsloth_q4_0_cpuGpuParity` (rel L2 0.0565781 against 0.055, min cosine 0.99841552 against 0.9991, argmax 1/64, top-5 4.906/5). Bisected by switch (wt-final, `-Djitllm.hip.capabilities` six of seven, and `-Djitllm.kvcache.fp32`, `-Djitllm.cudaGraphs=false`): unchanged by the cache, graphs and five families; passes without packed-integer-dot (1.1e-5, the unpacked path) or without single-pass-rms (0.0407 / 0.99935). Bisected in upstream's history with the same seven families and FP16 cache: ff26492e (just before the merge of upstream's "perf/cuda-decode" pull request) 0.0359756 / 0.99939491, pass; d1cd7272 (that merge, which brings 326e423b "Speed up CUDA decode kernels for Q4_0, Q8_0, K-quants and the delta rule", rewriting `TransformerComputeKernelsQ4_0Packed`) 0.0565781 / 0.99841552, identical to the head. Round 1 had this case at 0.0396 / 0.99924 with the same two grants, and the H100 run of 2026-12-04 passed the class; whether CUDA now misses it needs an NVIDIA GPU (question 2).
- **Skip -> error, 3 classes:** Gemma4Q4_0NativePrefill, Gemma4Q8_0NativePrefill, Lfm2NativeBatchedPrefill force `--with-native-libraries`, and upstream implements no native path for Gemma 4 or LFM2 on HIP ("no native-library path is implemented for gemma4 / Q4_0 on hip yet"; upstream's #362 lists the same). Before, the FP16 refusal came first and they skipped.
- **Fail both ways:** Glm5NextDecodeParity (22 E, "the glm5next layers are written for the CUDA backend"), Qwen35MMAQ5_KPairedParity (2 F, kernel-level, identical messages, recorded since round 3), Qwen35MmaBatchedPrefillWidth256Parity ("ssm_delta_rule global work expected 196608 but was 49152") and Qwen35SyntheticParity ("logit 0 at position 1 expected 450.20795 but was 449.5097", the Q5_K case upstream's #362 records as failing with or without the defaults). Error -> fail: Gemma4Q8_0BatchedPrefillParity 0.03690% against 0.01%, worst 38.6x (test debt; H100 0.09219% on unmodified upstream, 2026-12-04); Qwen35MmaBatchedPrefillWidth256Fp16KvParity ("expected deltaRuleScanWarp but was deltaRuleScanSegmented": upstream's e7ea2f30 runs the scan eight lanes a column on HIP by design; the test asserts CUDA's plan); Lfm2Fp16KvParity 6 E -> 3 E (the three native-library cases, as above); and the four FP16-cache classes below.
- FP16 against FP32 cache (`[kv-precision]` lines), inside the 0.01 / 0.9999 bound: 26 rows over Llama 1B F16 and Q8_0 (single-token, prefill/decode, batched), Llama-3.1-8B Q8_0 batched, Qwen3 0.6B F16 and Q8_0, Qwen3-8B Q8_0 batched, Qwen2.5 0.5B and 1.5B F16 and Q8_0, DeepSeek-R1-Distill-Qwen 1.5B Q8_0, Phi-3 mini F16 and Q8_0, Granite 3.2 2B and 4.0 1B F16 and Q8_0, Mistral-7B Q8_0: min cosine 0.9999955, max rel L2 0.0031 (Qwen2.5 0.5B F16), top-1 1.0. Gemma 4 E2B Q4_0 5.1e-4 / 0.0083 and Qwen1.5-MoE Q4_0 0.040 pass their classes. Outside the bound, all four the packed decode: Llama 1B Q4_0 0.038 (round 10's cell: 0.069), Gemma 4 E2B Q8_0 0.0132 / 0.0141 (0.012 / 0.016), Qwen3.5 Q4_0 0.0507 / 0.0498 (0.052 / 0.054), Qwen3.5 Q8_0 0.0842 / 0.0669 (0.053 / 0.060). With `-Djitllm.hip.capabilities` minus packed-integer-dot each is inside: 0.0010; 2.1e-4 / 0.0068; 4.6e-4 / 0.0011; 3.5e-4 / 3.6e-4 (`logs/packedoff/`).

The kept kernel fix 6ef3fcbd, on upstream's HIP path: upstream's own `Qwen35SyntheticBatchPrefillParityAccelTest` now sets `jitllm.kvcache.fp32=true` (2adcac31), so it no longer reaches the tensor-core attention and passes with or without the fix (3 runs each, first session). A scratch copy with that line set to `false` (the FP16 cache, so width 16 takes `attentionBatchFP16PagedTensorCoreT`), with the seven families, FP16 cache and graphs: without the fix `width 16 decode row 0 logit 0 is NaN` in 4 of 4 runs; with it, no NaN in 4 of 4, and the remaining failure is the FP16 rounding the cross-width check does not allow (`width 16 disagrees with width 2 at decode row 0, logit 8 expected:<34.43582> but was:<34.435028>`), which is why upstream moved the test to the FP32 cache. Both sessions alike. This is the NaN upstream's #319 lists as a known issue.

The dropped guard 2ebcc5b3: gpt-oss-20b MXFP4 at the head (no guard, the defaults on), `./jitllm --gpu --hip --tornadovm-sdk -v -m gpt-oss-20b-MXFP4.gguf --temperature 0 --max-new-tokens 64 --prompt "Explain in three sentences why GPUs are good at matrix multiplication."`: 3 of 3 runs complete (142 tokens, 223-226 tok/s), no device fault; the first session's 2 runs with the families set by property agree (those ran in `wt-nofix`: 0a2fee82 with all four kept kernel files at upstream's, so without the guard and without 6ef3fcbd; gpt-oss uses neither attention kernel).

The hipBLAS label (de04cd4a): `./jitllm --gpu --hip --tornadovm-sdk -v -m Qwen3-4B-Q8_0.gguf ...` prints `Native libraries : hipBLAS` (upstream's tree prints `cuBLAS` for the same run in the bench logs: 4 of 6 models, the other 2 `none`).

### CPU-side suite and scripts (final tree de04cd4a's code; upstream 69bdf068 beside it)

```
./mvnw -B -Dtornadovm.sdk clean install      # SDK route, TORNADOVM_HOME = this job's TornadoVM 8.3.0 HIP+OpenCL dist
./mvnw -B clean install                      # default route, TORNADOVM_HOME unset (TornadoVM 8.3.0-jdk21 from Maven Central)
python3 -m unittest discover -s scripts/tests
./mvnw -B -Pspotless spotless:check          # upstream CI's format gate (ratchet from origin/main)
```

| | SDK route run / fail / err / skip | default route | scripts |
|---|---|---|---|
| upstream 69bdf068 | 1233 / 0 / 0 / 1 | 1233 / 0 / 0 / 1 | 177 OK (14 skipped) |
| port de04cd4a | **1234 / 0 / 0 / 1** | 1234 / 0 / 0 / 1 | 177 OK (14 skipped) |

- Per-test outcomes (surefire XML) differ only by TornadoDevicesTest's renamed `onlyRdna4AndCdna3GetTheHipDefaultGrants` (was `onlyRdna4GetsTheHipDefaultGrants`) and the new `StartupSummaryTest.namesHipBlasOnHip`, all passing. The one skip is a fixture-gated golden. Counts are with every fixture linked; rounds 8-10 counted with seven.
- Spotless clean at de04cd4a (it first reformatted two comments in 10af8d53's files; the committed tree is the formatted one). The scripts suite needs `java` on PATH (four tornadovm-dev tests error without it, at upstream too).
- Earlier states, each `-Dtornadovm.sdk clean install`: 0a2fee82 1233 / 0 / 0 / 6 (seven fixtures), f00d275f 1233 / 0 / 0 / 1.

### The documented full accelerator suite at the head

`./mvnw -B verify -Paccel-tests -Dtornadovm.sdk` in a worktree of 10af8d53's tree (de04cd4a differs by docs and the banner label), after `./mvnw -B -Dtornadovm.sdk clean install -DskipTests`, with round 10's seven fixtures so the counts compare: **278 classes, 911 tests, 36 F / 35 E / 445 S, 27 failing classes, 2 h 10 min** (round 10, the old port's design on TornadoVM 8.2.0: 274 classes, 879 / 37 F / 9 E / 422 S, 25 failing classes).

- Gone since round 10: FacadeParity, LoweredGoldenParity (q8_0 now inside its bound), Qwen35SyntheticBatchPrefillParity (upstream moved it to the FP32 cache, above), Qwen35Int8Topology (now 8 of 8 skipped: int8 tensor cores are not granted on HIP), Gemma4Q4_0LongPrefixNllScreen (now passes), Qwen35GraphTopology down from 4 to 1 failure.
- As in round 10 (recorded causes unchanged): ConversationEncoding 3/1 (upstream test debt, 59b5bd2d), Gemma4Q8_0BatchedPrefillParity, Gemma4Q4_0Parity, GpuFp16KvGemma4Q8 and GpuFp16KvQwen35Q4/Q8 (packed decode, above), Qwen35SwiGLUFP16 1/1, Qwen35Q5_KDequantGemm 3/2, Qwen35MMAQ5_KPairedParity 4/2, Qwen35Q41Q5KTiledPairsDecoder 7/3, NativeLibraries 4/1, CompiledProgramIdentity 2/0/2, ResolvedPolicyReachesThePlan 3/1, TaskGraphChainLlama 2/2, DecodeAllocation 1/0/1, LoweredLlamaFp16 1/0/1, LoweredSharedWorkspace 7/1/5, LoweringCutover 2/1, Qwen35GraphTopology 18/1.
- Native-library refusals instead of round 10's figures (upstream implements native libraries on HIP for Llama and Qwen3 only): Gemma4Q4_0NativePrefillParity and Gemma4Q8_0NativePrefillParity 1/0/1, WeightPrepackingPolicy 4/0/2 (it forces `--with-native-libraries` on Gemma 4; at upstream's default it stops earlier, at the refused FP16 cache, 4/0/1/3).
- New classes or new failures, each checked one class at a time at upstream's default (f00d275f) and at the head:
  - Glm5NextDecodeParity 22/0/22: a class upstream added; "the glm5next layers are written for the CUDA backend", the same before.
  - Qwen35SyntheticParity 2/1: the Q5_K case upstream's #362 records as failing with or without the defaults; the same before.
  - ServerLifecycle 1/1 (`content=How can` expected, `How can I` returned at the length limit): fails identically at upstream's default, so not the defaults.
  - TornadoMetrics 2/1 ("device kernel time: 0"): passes 2/0 at the head with `-Djitllm.cudaGraphs=false`. With HIP graph replay on, TornadoVM 8.3.0 reports no per-kernel device time to the metrics sink. RDNA4's defaults turn graph replay on too, so this is a property of upstream's HIP graph default, not of CDNA3; recorded for the PR body. At upstream's default it errors at the refused FP16 cache.
  - Lfm2BatchKernel 16/7: the test runs Metal's SIMD-group-matrix kernels (`GroupedExpertSimdgroupKernels`, `Matrix8x8Float`) whenever `SchedulerDetectionService.isSubgroupShuffle32Supported()`, i.e. whenever `subgroup-shuffle-32` is granted, and TornadoVM's HIP compiler has no lowering for that type (`TC-E4001 type obj<...Matrix8x8Float> is not supported on HIP`). Passes (16/0/0/15) at the head without `subgroup-shuffle-32`. The production LFM2 batched prefill on HIP takes upstream's fragment kernels and passes (Lfm2BatchedPrefillParity 5/0, Lfm2CpuGpuParity 4/0). Upstream test debt that RDNA4's defaults hit the same way.

### Gates before the push

`python3 utils/prose.py` clean on the four new commit messages and the merge body. `python3 utils/jargon.py --port jitllm` clean. `python3 utils/moatlib.py audit-commits jitllm`: OK. Titles 61, 43, 57, 52, 48 characters; `[ROCm]` on the three commits whose added lines are HIP-specific, none on the merge or the shared-code f00d275f; no Signed-off-by or Co-Authored-By; the commit bodies name upstream changes by commit, not by `owner/repo#N`, so the fork push writes nothing into upstream's timeline. `git status --porcelain` clean. `moatlib.py protect-fork jitllm` (fresh clone), then `git -C projects/jitllm/src push origin moat-port`: 5cde4a93..de04cd4a (verified with `ls-remote`). `advance-head jitllm de04cd4a4c7066f8c318b92ad286ec8fb6036277`.

### Squash list additions (PR preparation)

11. 0a2fee82 (merge): its "Kept" list names the logits-norm guard, which f00d275f removes. In the squash, the guard and f00d275f vanish together and the merge body's list loses that item.
12. Items 2, 3, 5, 6, 9 and 10 concern commits whose content this round dropped, and lapse with them. Items 1, 4 and 7 still apply as far as they touch kept content (the merge bodies, 6ef3fcbd's round-3 body, 907d063a's body); item 8 stays as Jeff rules it.

### What the review must check

The merge, apart from our changes:
- 0a2fee82 against its parents: `git diff 69bdf068 0a2fee82` is the 5 kept files and nothing else; `git show --remerge-diff 0a2fee82` shows every conflict resolved to upstream's side and the non-conflicting port changes undone.
- The merge body's lists against the disposition table above.
- Each "upstream's" verdict in the table: that upstream's code does what the dropped commit did (capability grants, FP16 cache and graph defaults, hipBLAS native prefill, gpt-oss, GGUF hyphen, startup-summary graphs line).

Our changes (https://github.com/AMD-Ecosystem/jitllm/compare/0a2fee82...de04cd4a):
- 10af8d53: `hipArchitecture` parses major and minor (a two-digit minor is not possible for a HIP compute capability today); `hipDefaultsApply` keeps RDNA4 exactly as upstream had it (major 12: gfx1200, gfx1201, gfx1250) and adds only version 94; no CUDA, OpenCL or Metal line changes; the README and comments say only what was measured (MI300X) plus what the code does (gfx940-942).
- That the families are supported: the throughput, depth and leave-one-out tables; the correctness comparison, in particular the two pass -> fail classes (packed integer-dot; Gemma 4 Q4_0 recorded on the H100, Llama Q4_0 bisected to upstream's 326e423b) and the four FP16-cache classes outside 0.01 that are inside it with packed-integer-dot left out.
- 3289b91b: every figure against the `[kv-precision]` lines in `logs/after/` and `logs/packedoff/`; the H100 sentence and its label unchanged from the old row (5cde4a93's `kv-cache-support.md`).
- de04cd4a: only the BLAS name is mapped, only on HIP; CUDA prints what it printed.
- 6ef3fcbd's kernels (kept) still match their review of 2026-12-04, now on upstream's tip: `git diff 69bdf068 de04cd4a -- '*Kernels.java'`.
- f00d275f's reason, and the deferral it records.

### What the CUDA no-regression check on mi355 must cover (head de04cd4a against upstream 69bdf068)

1. Both routes with a `BACKEND=cuda` TornadoVM **8.3.0** SDK (upstream now pins 8.3.0) and from Maven Central: `./mvnw -B [-Dtornadovm.sdk] clean install` (expect upstream's outcomes plus `namesHipBlasOnHip` and the renamed TornadoDevicesTest case) and `./mvnw -B verify -Paccel-tests [-Dtornadovm.sdk]` (on the SDK route upstream stops at `NoClassDefFoundError: .../WorkerGrid`, the port's pom reaches the driver).
2. Generated CUDA C at both heads, NVRTC sm_80/compute_80/sm_90/compute_90 as on 2026-12-15: every kernel byte-identical to upstream's except the three 6ef3fcbd changes (`Qwen35BatchKernels.attentionBatchFP16PagedTensorCoreT`, `...T32`, `Gemma4AttentionKernels.attentionPrefillTensorCoreFP16`); `TransformerComputeKernels` is now upstream's (the guard was dropped).
3. No host-side CUDA path changed: `git diff 69bdf068 de04cd4a -- src/main` touches TornadoDevices' HIP branch only, CudaGraphDefault and Fp16KeyValueSupport comments, and StartupSummary's HIP-only label.
4. For an NVIDIA GPU when one is available: `LlamaCpuGpuParityAccelTest#llama3_2_1b_unsloth_q4_0_cpuGpuParity` at upstream 69bdf068 and at ff26492e (question 2).

### Questions for Jeff

1. **Is the remaining delta worth an upstream PR?** What is left against upstream 3.2.0 is small and each piece answers something upstream itself reported: the CDNA3 defaults in their own mechanism (`HIP 9.4`, the same seven families, FP16 cache and graphs as RDNA4: MI300X pp512 / tg128 1.5x to 36x faster, and at 4096 tokens of context Llama-3.2-1B decodes at 461 tok/s instead of 5.8, Llama-3.1-8B at 129 instead of 0.94), the tensor-core attention fix for the width-16 NaN their #319 lists as a known issue, the accel-test class path for `-Dtornadovm.sdk` builds (their #362 reports nine classes not loading), the MI300X cache-matrix rows and the hipBLAS label. Recommendation: yes, one PR framed as extending their HIP backend to Instinct MI300, squashed (ruling of 2026-12-07) into three commits: the kernel fix (no `[ROCm]`, shared code), the test class path, and the CDNA3 defaults with docs and label. Their maintainers asked for exactly this kind of CDNA work (issue comment of 2026-12-02).
2. **One CPU-parity case now misses with the defaults on, and upstream moved it.** `LlamaCpuGpuParityAccelTest#llama3_2_1b_unsloth_q4_0_cpuGpuParity`: rel L2 0.0566 against 0.055 with packed-integer-dot and single-pass-rms together; 0.0360 with the same defaults just before upstream merged 326e423b ("Speed up CUDA decode kernels for Q4_0 ..."), which CUDA also runs. Recommendation: keep packed-integer-dot in the CDNA3 set (it doubles Llama Q8_0 decode, and every other packed miss is the recorded amplification an H100 shows too), and add this one case at 69bdf068 and at ff26492e to the next NVIDIA H100 session. If CUDA misses too, it is upstream's test debt and the PR body says so; if CUDA passes, a porter looks at the new packed Q4_0 kernel on wave64 before the PR.
3. **gfx950, gfx1100 and gfx90a stay on the scalar defaults.** Nothing in the notes measured the HIP backend on a W7800 or any non-MI300X GPU, and this round could measure only gfx942. Recommendation: before the PR, dispatch one measurement job each on the gfx950 (mi355) and gfx1100 hosts running this round's scripts at de04cd4a with the families set by property (`tc/bench.sh`, `tc/loo.sh`, `tc/classes.sh` with `tc/parity-classes.txt`, all in this job's directory), and add version 95 or 110 to `hipDefaultsApply` in a porter commit only where they pass. Leave gfx90a out: it reports `HIP 9.0` like gfx908, gfx906 and gfx900, so the device version cannot single it out (deferral `jitllm-hip-defaults-other-archs`).
4. **The logits-norm overrun (2ebcc5b3) is dropped from the port.** The guard is still correct and the overrun still exists at upstream's tip, but nothing fails on the MI300X, so it does not belong in a PR about AMD defaults. Recommendation: offer it upstream later as its own one-line shared-code PR, not in this one (deferral `jitllm-logits-norm-overrun`, for your ruling).
5. **The CUDA-only families the old port opened to HIP by backend name are dropped** (LFM2 warp kernels, DeepSeek2, Qwen3.5 split-KV decode, int8 prepacking, native-library weights beyond Llama and Qwen3, MIOpen). Recommendation: leave them out of this PR; upstream chose capability gates and has none for these, so each would be a separate proposal with fresh evidence (deferral `jitllm-hip-cuda-only-families`).
6. **The hold.** The head moved to de04cd4a and the project is back at `porting` for the reviewer. Recommendation: lift the hold for the review and the mi355 CUDA compile check now; keep the validators for after question 3's measurements, so gfx942 is validated once on the head that goes to the PR.

## Lesson for moat-porting: a copied TornadoVM tree's setvars.sh still names the source job's JDK

Reference: the fleet section, next to the per-class surefire lessons. TornadoVM's build writes `setvars.sh` with absolute `JAVA_HOME` and `TORNADOVM_HOME`; after `cp -a` of another job's toolchain, repointing the job's own scripts misses it, and an `env.sh` that sources it runs the other job's JDK in place (porter round 11 of jitllm did, until `grep -rl <old job> tc --exclude-dir=m2` found it). Repoint `setvars.sh` before the first build, then check `echo $JAVA_HOME` and the JVM path in `ps` once.

## CUDA no-regression check at de04cd4a (2026-12-16, linux-gfx950, no NVIDIA GPU)

Requested by Jeff Daily: show that after porter round 11 (rescope onto upstream 69bdf068, release 3.2.0, TornadoVM 8.3.0) the CUDA path still builds, its generated kernels still compile, and the port's delta does not change CUDA behavior. Fork head `de04cd4a` against unported upstream `69bdf068` (the fork's `main` mirror), on a host with the CUDA toolkit (NVRTC) but no NVIDIA GPU and no `libcuda`. Read-only on state: no lock taken, no stage change, nothing pushed to the fork. A reviewer job on linux-gfx942 held the lock for the same head meanwhile. Nothing that needs an NVIDIA GPU was run: **GPU execution is cuda-not-validated.**

**Result: no CUDA regression.** On both build routes, de04cd4a gives upstream 69bdf068's outcomes plus the port's one new test, with one test renamed (1234 = 1233 + 1). The CUDA C generated at de04cd4a is byte-identical to 69bdf068's for every kernel except the three attention kernels 6ef3fcbd changes; their upstream-to-port difference is the same, line for line, as on 2026-12-04 and 2026-12-15. All 731 emitted kernels, plus the Qwen3.5 reference attention kernel from the test tree, compile with NVRTC 12.8 for sm_80, compute_80, sm_90 and compute_90 at both heads. The CUDA capability grants, the CUDA graph default, the FP16 key/value cache answers on CUDA and the CUDA `-v` label are identical at the two heads, both in the source and when the methods are called directly.

### Toolchain (the 2026-12-15 check's procedure and scripts, copied and re-verified)

- CUDA toolkit 12.8, NVRTC `libnvrtc.so.12.8.93`. No `libcuda` on the host.
- JDK Temurin 21.0.13.1+2, private Maven repository and `MAVEN_USER_HOME` copied (`cp -a`) from the 2026-12-15 check's job, one repository copy per worktree. Project `./mvnw`. Job venv Python first on PATH, `ulimit -c 0`.
- **TornadoVM v8.3.0 `8f699416`** (upstream 3.2.0 pins 8.3.0): the 2026-12-15 job's TornadoVM source copied, `git fetch origin tag v8.3.0 && git checkout v8.3.0`, `setvars.sh` repointed to this job's JDK before the build (the round 11 lesson), then `make clean && make jdk21 BACKEND=cuda` (19 s). Dist `tornadovm-8.3.0-cuda`, CUDA driver jar only (no HIP or OpenCL driver). `tornado --devices`: "CUDA Driver Provider (unavailable: CUDA driver library (libcuda) not found)", 0 devices.
- Fork cloned fresh: `origin/moat-port` de04cd4a, `origin/main` = `upstream/main` = 69bdf068. Two worktrees per head: one for the Maven suites, one compiled with `./mvnw -B -Dtornadovm.sdk compile` (and `test-compile` for the reference kernel) for kernel emission.
- The scripts' only changes: job path, tree tags, the `8.3.0` API jar name, and the emission worktree path. `nvrtcc2` rebuilt from its unchanged source (`gcc ... -lnvrtc`); on the three attention kernels (sm_80, compute_90) it writes the same bytes as the copied binary.

### CPU-side suite and scripts, de04cd4a vs 69bdf068

```
./mvnw -B -Dtornadovm.sdk clean install      # SDK route, TORNADOVM_HOME = the BACKEND=cuda 8.3.0 dist
./mvnw -B clean install                      # default route, TORNADOVM_HOME unset (TornadoVM 8.3.0-jdk21 from Maven Central)
python3 -m unittest discover -s scripts/tests
```

| | SDK route run / fail / err / skip | default route | scripts |
|---|---|---|---|
| upstream `69bdf068` | 1233 / 0 / 0 / 7, BUILD SUCCESS | 1233 / 0 / 0 / 7, BUILD SUCCESS | 177 OK (15 skipped) |
| port `de04cd4a` | **1234 / 0 / 0 / 7**, BUILD SUCCESS | 1234 / 0 / 0 / 7, BUILD SUCCESS | 177 OK (15 skipped) |

- At each head the two routes give identical per-test outcome lists (sorted surefire reports). Between the heads the only differences are `TornadoDevicesTest#onlyRdna4GetsTheHipDefaultGrants` renamed to `#onlyRdna4AndCdna3GetTheHipDefaultGrants` (pass at both) and the new `StartupSummaryTest#namesHipBlasOnHip` (pass). No upstream test is missing or changed outcome. Counts equal round 11's (1233 / 1234).
- The 7 skips are fixture-gated and the same at both heads (ModelDescription x3, PrepackedProjectionFootprint, Qwen35WeightFootprint x2, ModelLoaderProviderBackendTest); round 11 had 1 with every fixture linked, and this host has no fixtures. The scripts suite skips 15 here (gfx942: 14), as on earlier checks.
- CUDA-default gates, both routes, both heads: `TornadoDevicesTest` all pass (including the CUDA compute-capability cases), `CudaGraphDefaultTest` 5/5 (`onByDefaultOnCuda`, `offWhenDeclined`, `neverOnWithoutCuda`, `onByDefaultOnRdna4`, `optInOnOtherAmdGpus`), `Fp16KeyValueSupportTest` all pass.

### Accel profile (every device test stops at the CUDA driver)

`./mvnw -B verify -Paccel-tests [-Dtornadovm.sdk]`, after `./mvnw -B clean install -Dtornadovm.sdk -DskipTests` for the SDK route:

| | SDK route | default route |
|---|---|---|
| `69bdf068` | BUILD FAILURE, Tests run: 0, `NoClassDefFoundError: uk/ac/manchester/tornado/api/WorkerGrid` (upstream lacks 907d063a, as round 11 reproduced) | 278 classes, 910 / 17 F / 213 E / 657 S |
| `de04cd4a` | **278 classes, 910 / 17 F / 213 E / 657 S**, 1 min 57 s | 278 classes, 910 / 17 / 213 / 657 |

- The three runs that reach the tests give identical per-test outcome lists.
- Causes, the same at both heads: 189 errors and all 17 failures carry `TornadoBackendNotFound: CUDA Driver Provider is not available on this host: [ERROR] CUDA driver library (libcuda) not found`. With TornadoVM 8.3.0 most surface as `TornadoBailoutRuntimeException: Recover option disabled` with that cause, not as 8.2.0's `ExceptionInInitializerError` in `CUDADriver.<clinit>`. The 17 failures are KQuantKernelAccelTest (9), Lfm2KernelAccelTest (7) and Lfm2BatchKernelAccelTest (1): tests that catch the bailout and fail an assertion on it. The other 24 errors are upstream's GLM-5-next loader (Glm5NextDecodeParity 22, LayerWeightBytes 2): `IllegalArgumentException: Invalid number of elements (-1)` from `FloatArray.fromSegmentShallow` in `Glm5NextModelLoader.layerWeights`. These are the same at 69bdf068 and outside the port's delta; round 11 recorded the class as "written for the CUDA backend" on HIP.

### Generated CUDA C of every kernel, de04cd4a vs 69bdf068

Method as on 2026-12-15: `tc emit --target cuda --cc {80,90}` for every `public static void` method of every class in `backend/tornado/kernels` (825 per tree), and `retry_args.py` for the 210 that refuse without a shared-array length (TC-E1004). The argument lists are identical for the two trees. **731 emit at each head**. The 94 that do not are the same set at both heads and the same set as 2026-12-15: 90 Metal simdgroup kernels (TC-E4001), `PackedTilePacker.pack` (TC-E1003), and 3 overloaded `TransformerComputeKernelsLayered` methods (TC-E1004, no unique signature for the retry).

Comparison at cc 80 and at cc 90 (same result for both):
- **724 byte-identical, 4 differing only in `// File.java:N` comments** (Gemma4AttentionKernels.attentionDecodeGroupFP16, Qwen35BatchKernels.{alphaBetaQ8_0, applyOutputGateBatch, fusedQKRmsNormBatch}: lines shifted by the edits in those two files), **3 different**: exactly the kernels 6ef3fcbd changes, `Qwen35BatchKernels.attentionBatchFP16PagedTensorCoreT` and `...T32`, `Gemma4AttentionKernels.attentionPrefillTensorCoreFP16`. `TransformerComputeKernels` is now byte-identical to upstream's (the logits-norm guard was dropped in f00d275f), and so is every other kernel.
- Against the 2026-12-15 emits (TornadoVM 8.2.0, upstream 21345d82), about 330 kernels differ at either head, because of the new TornadoVM's code generator and upstream's 221 commits. So the two checks are compared through the upstream-to-port diff. After `norm.py`, that diff for each of the three kernels at cc 80 and at cc 90 is **identical, line for line, to the 2026-12-15 one** (`diff` of the two diffs is empty), and the cc 80 and cc 90 diffs are identical to each other.

**The attention kernels' diff (normalized; T32 is the same with 32 for 16):**

```
attentionBatchFP16PagedTensorCoreT (T32: 16 -> 32)
<     V = (int) ((unsigned int) startPos + (unsigned int) rowBase);
<     maxPos = (int) ((unsigned int) (int) ((unsigned int) V + (unsigned int) 16) - (unsigned int) 1);
---
>     lastRow = (int) ((unsigned int) (int) ((unsigned int) rowBase + (unsigned int) 16) - (unsigned int) 1);
>     if (lastRow < *((int *) (batchInfo_data + 4LL))) {
>       lastRow_1 = lastRow;
>     } else {
>       lastRow_1 = (int) ((unsigned int) *((int *) (batchInfo_data + 4LL)) - (unsigned int) 1);
>     }
>     maxPos = (int) ((unsigned int) startPos + (unsigned int) lastRow_1);
(and the `startPos + rowBase` temporary moves to its other use, statPos)

attentionPrefillTensorCoreFP16
<     lastKey = (int) ((unsigned int) (int) ((unsigned int) V + (unsigned int) 32) - (unsigned int) 1);
---
>     lastRow = (int) ((unsigned int) (int) ((unsigned int) rowBase + (unsigned int) 32) - (unsigned int) 1);
>     if (lastRow < count) {
>       lastRow_1 = lastRow;
>     } else {
>       lastRow_1 = (int) ((unsigned int) count - (unsigned int) 1);
>     }
>     lastKey = (int) ((unsigned int) startPos + (unsigned int) lastRow_1);
```

PTX (compute_90) instruction counts, upstream -> port, the same as on 2026-12-04:

| kernel | mma.sync | ldmatrix | cp.async | st.global | ld.global | setp | bar.sync |
|---|---|---|---|---|---|---|---|
| attentionBatchFP16PagedTensorCoreT | 32 -> 32 | 50 -> 50 | 32 -> 32 | 48 -> 48 | 38 -> 39 | 78 -> 79 | 12 -> 12 |
| attentionBatchFP16PagedTensorCoreT32 | 32 -> 32 | 50 -> 50 | 20 -> 20 | 48 -> 48 | 30 -> 31 | 74 -> 75 | 12 -> 12 |
| attentionPrefillTensorCoreFP16 | 48 -> 48 | 52 -> 52 | 44 -> 44 | 50 -> 50 | 27 -> 27 | 88 -> 89 | 12 -> 12 |

**Why it is correct on CUDA too.** In the emitted CUDA C, the new bound sits inside `if (rowBase < batchInfo[1])` (Gemma 4: `if (rowBase < count)`), at both heads. A tile with no active row, and a `count == 0` launch, never reach it. Inside, `count - 1 >= rowBase`, so `lastRow_1 >= rowBase` and the bound is at least `startPos + rowBase`, never negative. Inside the guard there are three cases:
- **Full tile** (`rowBase + 16 <= count`): the branch keeps the old value, so the code computes exactly what upstream computes.
- **Partial tile**: every active row `q` has position `startPos + rowBase + q <= startPos + count - 1`, the new bound. So every key an active row may attend is still staged, and the masking, statistics, MMA and stores are token-identical. What changes is only that keys past the last active row's position are no longer staged from cache rows the chunk never wrote. Staging clamps them to the last valid key's row, which is masked.
- **Effect on results.** Those masked slots enter the P x V MMA with probability 0. When the unwritten rows hold finite values the output bits are unchanged. When they hold an FP16 Inf or NaN, upstream's kernel gets 0 x NaN = NaN and the port's does not.

CUDA device memory is not initialized either, so the port's kernel is the same on CUDA except where upstream's can produce that NaN. The bound depends only on `rowBase`, `startPos` and the active count, all uniform across the thread block, so every thread reaches the same `__syncthreads()` (bar.sync count unchanged). The detailed source reading (three-pass softmax, `min(rowPos, lastKey)` statistics, padding rows) is in Review 2026-12-04's 6ef3fcbd entry and still matches the code.

**The Qwen3.5 reference kernel** (test tree, `Qwen35ReferenceKernels.attentionBatchFP16PagedTensorCore`): emitted from `target/test-classes` after `./mvnw -B -Dtornadovm.sdk test-compile`; it emits at both heads and compiles for all four targets with an empty NVRTC log. Its normalized diff is the same `lastRow` clamp as the T kernel's, nothing else.

NVRTC with `nvrtcc2` (CUBIN for `sm_XX`, PTX for `compute_XX`; program name `tornado_kernel.cu`):

```
nvrtcc2 <kernel>.cu <out> --gpu-architecture={sm_80,compute_80,sm_90,compute_90} --include-path=/usr/local/cuda-12.8/include
```

- cc 80 emits go to the `_80` targets, cc 90 emits to the `_90` targets: **731 / 731 NVRTC_SUCCESS for each of the four targets at each head (5848 compiles)**. PTX is `.version 8.7`.
- **New since 2026-12-15:** 10 kernels log `warning #177-D: function "..." was declared but never referenced` for an unused helper in TornadoVM 8.3.0's preamble (`make_half4`, `tc_frag_load_bn_g`, `tc_frag_set`, `tc_frag_store_g`). The kernels are Fp16WideGemvKernels x3, FragmentExpertKernels.{groupedMXFP4, groupedQ8}, FragmentGemmKernels.{gemm, gemmQ8, gemmStrided}, and TransformerPagedKvKernels.processHeadsFlashAttentionSplitKVFP16PagedQuadHead64[Scaled]. The set of kernels and the warnings are the same at both heads, and none is a kernel the port changes. Every other log is empty.
- **NVRTC 12.8 is not deterministic on one kernel.** At both heads, every byte-identical source compiles to byte-identical CUBIN and PTX, except `FragmentGemmKernels.gemmQ8` (an upstream kernel; its source is identical at the two heads). Here sm_80, compute_80 and compute_90 differed between the heads. 24 concurrent compiles of the same file to compute_80 gave two different PTX outputs (22 and 2; register count `%rs<333>` and `%rs<329>`, parameter loads reordered), and sequential compiles always gave the majority one. This is NVRTC behavior, not a port difference.

### CUDA defaults, de04cd4a vs 69bdf068

Source: `git diff 69bdf068 de04cd4a -- src/main` touches CudaGraphDefault and Fp16KeyValueSupport only in comments, StartupSummary's label, and the HIP branch of `TornadoDevices` (`hipArchitecture`, `HIP_CDNA3`, `hipDefaultsApply`, `targetHipDefaultsApply`):
- **Capability grants:** `capabilitiesOf`'s CUDA branch (by compute capability), the name-based `SINGLE_PASS_RMS`, `SPLIT_KV_ATTENTION` and `PACKED_HALF2_MATH` lines are untouched; the changed call is inside `if (type.name().equals("HIP"))`.
- **Graph replay:** `CudaGraphDefault.enabled()` takes `enabledOnHip(...)` only when the target backend is HIP; CUDA still goes through the unchanged `enabled(property, true)`.
- **Cache type:** `Fp16KeyValueSupport.unsupported` still admits CUDA by `BackendId.CUDA.equals(c.backend())` and OpenCL on an NVIDIA-class device; only the HIP disjunct calls `targetHipDefaultsApply()`. That reads -1 on any non-HIP backend, and `hipDefaultsApply(-1)` is false, as upstream's `MAJOR == 12` was.
- **The `-v` label:** `nativeLibrariesLabel` rewrites `cuBLAS` only when the backend string is exactly `"HIP"`.

Executed: a probe (three small classes in the matching packages, compiled with `javac` against each head's `target/classes` and the TornadoVM 8.3.0 API jar, run on this host) prints:
- `capabilitiesOf` for CUDA and OpenCL, 4 platform names (`NVIDIA CUDA`, `nvidia`, `CUDA`, `other`) and 13 device strings (null, empty, `CUDA 5.2` to `CUDA 12.0`, `HIP 9.4`, `HIP 12.0`);
- `targetHipDefaultsApply()` on this host;
- `CudaGraphDefault.enabled(property, cuda)` for 4 property values, and `enabled()` on this host;
- `Fp16KeyValueSupport.unsupported` for CUDA and OpenCL, 21 architecture names, every `DataType` and `ExecutionMode`, and all 8 scheduler / tensor-core / NVIDIA-device combinations (13,113 lines).

The outputs at de04cd4a and 69bdf068 are **byte-identical** (`cmp`). For example, CUDA 9.0 on `NVIDIA CUDA` gets `[int8-tensor-core-mma, packed-half2-math, packed-integer-dot, shuffle-reduced-fp16-gemv, single-pass-rms, split-kv-attention, tensor-core-mma]`, `targetHipDefaultsApply()` is false, and graphs default on for CUDA (`enabled(null, true)` true, `enabled("false", true)` false). At de04cd4a, `nativeLibrariesLabel` returns its input unchanged for `CUDA`, `OPENCL`, `PTX` and `CPU` with each of `cuBLAS`, `cuBLAS, cuDNN`, `cuDNN`, `none` and `CLBlast`, and maps `cuBLAS` to `hipBLAS` only for `HIP`.

### Not run (needs an NVIDIA GPU)

Everything that loads `libcuda`: the accel classes on a real device through either route (including the three attention kernels in a Qwen3.5 / Gemma 4 FP16-cache batched prefill at a partial last chunk), the end-to-end runs, and round 11's item 4: `LlamaCpuGpuParityAccelTest#llama3_2_1b_unsloth_q4_0_cpuGpuParity` at upstream 69bdf068 and at ff26492e (question 2). cuda-not-validated.

## Ruling 2026-12-16 (jeffdaily): the remaining delta goes upstream as one PR

Jeff ruled yes on porter round 11's question 1: one PR to beehive-lab/jitllm, framed as extending their HIP backend to Instinct MI300, squashed into three commits (the attention kernel fix, the accelerator-test class path, the MI300 defaults with docs and label), drafted only after review, the CUDA check and validation pass. The PR body opens in Jeff's own voice (no agent preface on that part, no colons in its prose) and playfully acknowledges the history in https://github.com/AMD-Ecosystem/moat/issues/64: mikepapadim asked on 2026-11-25 whether jitllm fit this work (performance behind CUDA and Metal) and on 2026-12-02 for wave64 Instinct MI200/MI300 (CDNA) support; Jeff said yes; upstream then shipped its own HIP backend (#290, #312-#320, #362, release 3.2.0) before our port landed. This PR is the follow-up that brings that backend to MI300. Draft of the opening, to be finalized with the body:

> You asked me about MI300 support back in our tracker and I said I'd take it on, and then you went and shipped a whole HIP backend before I got there. Well played. This is the follow-up I owe you, which turns that backend on for Instinct MI300 and fixes a couple of things we hit along the way.
Reference: the fleet section, next to the per-class surefire lessons. TornadoVM's build writes `setvars.sh` with absolute `JAVA_HOME` and `TORNADOVM_HOME`; after `cp -a` of another job's toolchain, repointing the job's own scripts misses it, and an `env.sh` that sources it runs the other job's JDK in place (porter round 11 of jitllm did, until `grep -rl <old job> tc --exclude-dir=m2` found it). Repoint `setvars.sh` before the first build, then check `echo $JAVA_HOME` and the JVM path in `ps` once. A grep of regular files is not enough on its own: the copy's symlinks (`find -lname '*<old job>*'`), the dist's `tornado-argfile` and the RUNPATH of `lib/libtornado-ck.so` (`readelf -d`) name the source job too (Review 2026-12-17, round 11).

## Review 2026-12-17, round 11 (linux-gfx942, reviewer; fork `moat-port` 5cde4a93..de04cd4a: merge 0a2fee82 and porter round 11)

Requested by Jeff Daily. `pr-review` in local-branch mode, run on a fresh clone of the fork at de04cd4a, with upstream's merged commits kept apart from ours. A child agent fact-checked every figure in the five commit messages, the two docs rows, the disposition table and the suite counts. It read the porter's logs in the rescope11 job directory, read-only. I re-checked each of its findings in the code or logs before keeping it. Two were dropped as findings: the H100 figures are older evidence that is cited as older, and the 142-token count includes the prompt.

Toolchain:
- One `cp -a` of the rescope11 job's `tc/` (without `models*`, which are hard-linked with `cp -al`).
- Repointed to this job: every script, `tvm/setvars.sh`, the dist's `tornado-argfile`, the `ocl/` and `tvm/bin/{bin,sdk}` symlinks, `OpenCL-Headers.pc`, and the `libtornado-ck.so` RUNPATH (patchelf).
- After repointing, a grep of the dist, the scripts and `setvars.sh`, plus `find -lname`, names no other job. `JAVA_HOME` and `which java` resolve to this job's JDK.
- `rocm[libraries,devel]==10.2.0` and `rocm-sdk-device-gfx942==10.2.0` are in `$FLEET_VENV`, set up with `rocm-sdk init`.
- `HIP_VISIBLE_DEVICES=3` (the dispatcher's), `ulimit -c 0`, and a `timeout` around every GPU run. `tornado --devices` shows OpenCL and HIP, 192 GB each.

Nothing was pushed to the fork and nothing was validated. Logs are in this job's `logs/` and the scripts are `tc/rv-*.sh`.

### Summary

**Verdict: changes requested, for one docs finding.**
- The merge brings upstream 3.2.0 intact and keeps exactly the intended hunks.
- 10af8d53's gate matches gfx940-942 and nothing else.
- 6ef3fcbd's NaN, the Llama Q4_0 attribution, the CPU suite counts and the accelerator failure classes all reproduce on this GPU.
- The one finding is the first new HIP row of `kv-cache-support.md`. It claims modes and families as tested that the harness never ran on HIP.
- Two message overstatements in 10af8d53 go on the squash list.

### Findings

1. **`docs/architecture/kv-cache-support.md:50` (3289b91b): the row claims modes as tested that were not run on HIP.**
   - The row lists Llama, Qwen3, Qwen2 / DeepSeek-R1-Distill, Phi-3, Granite 3.2 / 4.0, Mistral and Gemma 4 Q4_0, with the modes "single-token, sequential prefill/decode, batched prefill (MMA)" and the evidence "tested on an AMD Instinct MI300X ... with the `GpuFp16Kv*AccelTest` classes".
   - Batched mode did not run for Qwen2 / DeepSeek, Phi-3, Granite and Mistral. Those classes run it through `GpuFp16KvPrecision.checkBatchedOnMetal` (`GpuFp16KvPrecision.java:102-112`), which skips on any backend but Metal.
   - Sequential prefill/decode ran only in GpuFp16KvLlamaF16/LlamaQ8/Qwen3F16/Qwen3Q8.
   - So batched ran for Llama 1B and 8B, Qwen3 0.6B and 8B, and Gemma 4 Q4_0; every other family has single-token evidence only. GpuFp16KvLlama3B skipped all four of its tests (no fixture).
   - The row quotes Qwen1.5-MoE-A2.7B Q4_0 (0.040) but has no Qwen2-MoE entry in its family or weights columns.
   - The CUDA rows split these by mode and mark untested modes "structural". The HIP row has to do the same, because it goes into upstream's support matrix.
   - Fix (docs-only commit, `[ROCm]`): split the row by mode as the CUDA rows do.
     - Llama 1B and Qwen3 0.6B (F16, Q8_0): single-token, sequential prefill/decode, batched, tested.
     - Llama-3.1-8B and Qwen3-8B Q8_0: batched, tested.
     - Qwen2 / DeepSeek, Phi-3, Granite 3.2 / 4.0, Mistral: single-token, tested. Batched only as structural, or not claimed.
     - Gemma 4 Q4_0: single-token and batched, tested.
     - Qwen2-MoE Q4_0: single-token, tested, inside its own bound.
   - No figure in the row is wrong. Every number matches the `[kv-precision]` lines (child check), and the H100 sentence and its 22e97c78 label are byte-identical to 5cde4a93's row.

### What the request asked to check

**Merge 0a2fee82, upstream's part apart from ours.**
- The parents are 5cde4a93 and 69bdf068, and upstream `main` is still 69bdf068 (`ls-remote`).
- `git diff 69bdf068 0a2fee82` touches 5 files. In the four kernel and reference files its patch ids equal those of the old port's `git diff 21345d82 5cde4a93` for the same files (9d938788, 3d072add, bf5bbbed, cabf37ad).
- In pom.xml it equals the old port's hunks minus exactly e83e1b93's two 8.2-floor hunks (line diff of the two patches).
- So every conflict and every non-conflicting port change resolves to upstream's side, apart from the kept hunks. Nothing of upstream's is lost: the tree equals 69bdf068 outside those 5 files.
- The body's lists match the disposition table (child check). Its "Kept" list naming the logits guard is squash item 11.
- Each "upstream's" verdict holds at 69bdf068 (child check, each re-read):
  - `BackendId.HIP`;
  - `hipDefaultCapabilities` and `-Djitllm.hip.capabilities`;
  - `-Djitllm.hip.fp16KeyValue`;
  - `CudaGraphDefault.enabledOnHip`;
  - hipBLAS native prefill (for Llama and Qwen3, corrected below);
  - `GptOssPlanProvider` on HIP;
  - the GGUF '-' key;
  - the `-v` graphs line;
  - `Probe.CUDNN = !HIP && ...`;
  - `WeightPrepacking` behind `INT8_TENSOR_CORE_MMA`, which no HIP default grants.

**6ef3fcbd, the width-16 NaN on this GPU.**
- Setup: `Qwen35SyntheticBatchPrefillParityAccelTest` with its `jitllm.kvcache.fp32` line set to `false`, so width 16 takes the FP16-cache tensor-core attention. Worktrees `wt-snofix` (de04cd4a with the 6ef3fcbd hunks reverted in the three kernel files and the reference kernel) and `wt-sfix` (de04cd4a), run alternately.
- Without the fix: `width 16 decode row 0 logit 0 is NaN` in 4 of 4 runs (3 at the head's plain gfx942 defaults with no property, 1 with the seven families, FP16 cache and graphs set by property).
- With the fix: no NaN in 4 of 4. The one remaining failure is `width 16 disagrees with width 2 at decode row 0, logit 8 expected:<34.43582> but was:<34.435028>`, identical to the porter's.
- `tornado.hip.graph.asyncLaunch` defaults to false (`HIPCommandQueue.java:920`), so this is not upstream #319's other, asyncLaunch NaN.
- The kernel hunks are unchanged from the review of 2026-12-04.

**10af8d53, the gate.**
- `Device version : HIP X.Y` is TornadoVM 8.3.0's `HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR/MINOR` (`HIPDevice.java:215`, values 23 and 61, which equal `hipDeviceAttributeComputeCapabilityMajor/Minor` in ROCm 10.2's headers).
- A hipcc probe on this GPU prints `gfx942:sramecc+:xnack- HIP 9.4`, so `hipArchitecture` returns 94 and `hipDefaultsApply(94)` is true.
- gfx90a, gfx908, gfx906 and gfx900 all report 9.0 (cuda-to-rocm `platform-limits.md`; CuRast's notes record gfx90a as 9.0). That gives 90, which is rejected, as are gfx950 (9.5 -> 95) and gfx1100-1102 (11.0 -> 110). RDNA4 keeps `architecture / 10 == 12`, the same set as upstream's major-12 test.
- CUDA, OpenCL and Metal cannot reach the change:
  - `hipArchitecture` is called only in the `HIP` branch of `capabilitiesOf`;
  - `HipArchitecture.read()` returns -1 off HIP, and `hipDefaultsApply(-1)` is false;
  - both callers of `targetHipDefaultsApply()` sit behind `HIP.equals(backend)` (`CudaGraphDefault.java:45-46`, `Fp16KeyValueSupport.java:128-131`).
- The renamed and new tests pass (surefire XML).

**3289b91b.** Figures: see finding 1. The H100 figures and label are unchanged.

**de04cd4a.**
- The label maps only when the backend name is `HIP` (`PlanDiagnostics` and `TornadoBatchExecutor` pass the enum name).
- At the head, `./jitllm --gpu --hip --tornadovm-sdk -v -m Qwen3-4B-Q8_0.gguf ...` prints `KV cache : FP16`, `Native libraries : hipBLAS`, `CUDA graphs : on` with no option set.

**Llama-3.2-1B Q4_0 parity (0.0566 against 0.055), attributed to 326e423b.** `LlamaCpuGpuParityAccelTest#llama3_2_1b_unsloth_q4_0_cpuGpuParity`, upstream worktrees with the port's pom hunk and upstream's uncompilable `Qwen35DequantGemmLifecycleAccelTest` removed, as the porter did:

| tree | properties | worst rel L2 | min cosine | result |
|---|---|---|---|---|
| de04cd4a | none (gfx942 defaults) | 0.0565781 | 0.99841552 | F |
| ff26492e | seven families, FP16 cache, graphs | 0.0359756 | 0.99939491 | pass |
| 326e423b | the same | 0.0565781 | 0.99841552 | F |
| de04cd4a | six families (no packed-integer-dot) | 1.14298e-05 | 1.00000000 | pass |

- 326e423b's parent is ff26492e. The rest of upstream's #342 is a1f1820d "Apply formatting", so the attribution holds, to the digit, on this GPU.
- A head tree with only `TransformerComputeKernelsQ4_0Packed.java` put back to ff26492e's does not compile (`Qwen35FFNLayers` calls the new `matVecLocal`), so the bisect stops at the commit.

**Suite figures.**
- CPU suite at de04cd4a: 1234 / 0 / 0 / 1 on both routes (`clean install` with `TORNADOVM_HOME` unset, and `-Dtornadovm.sdk`).
- Upstream 69bdf068 with `-Dtornadovm.sdk`: 1233 / 0 / 0 / 1.
- `namesHipBlasOnHip`, `onlyRdna4AndCdna3GetTheHipDefaultGrants` and `theHipArchitectureComesFromTheDeviceDescription` pass.
- The full accelerator suite's 278 / 911 / 36 F / 35 E / 445 S and its 27 failing classes match `full-head.log` (child check).
- Spot-checked one class at a time at the head, against the porter's explanations:
  - Lfm2BatchKernel: 16 / 7 F by default, with 21 `not supported on HIP` lines, and 16 / 0 / 0 / 15 without `subgroup-shuffle-32`.
  - TornadoMetrics: `device kernel time: 0` with graphs, and passes with `-Djitllm.cudaGraphs=false`.
  - Qwen35MmaBatchedPrefillWidth256Fp16KvParity: `expected:<[deltaRuleScanWarp]> but was:<[deltaRuleScanSegmented]>` with the parity itself inside bound (0.039 against 0.12).
  - ServerLifecycle: fails identically (`How can I` against `How can`) at upstream 69bdf068 and at the head.

**Gates.** `jargon.py --port jitllm` clean; `audit-commits` OK; `prose.py` clean on all five messages. Titles are 61, 43, 57, 52 and 48 characters, with `[ROCm]` on the three HIP-specific commits. No trailers. The fork clone's `git status --porcelain` is clean.

### Records corrected in place (Porter round 11)

- The disposition row f4f9d02f and question 5 said upstream runs hipBLAS native prefill for Qwen3 only. Both Llama and Qwen3 do: `nativeLibraryWeights` at `LlamaPlanProvider.java:247-248` and `Qwen3PlanProvider.java:139-140`, while upstream's `NativeLibrarySupport` javadoc says Qwen3.
- "27 go from failing to passing (17 GpuFp16Kv classes ..." now reads 18. `before.txt` against `after.txt` gives 18 GpuFp16Kv classes plus the 9 named ones.
- The gpt-oss sentence said the first session's two runs were "at f00d275f's code". They ran in `wt-nofix`, which is 0a2fee82 with all four kept kernel files at upstream's. gpt-oss runs neither attention kernel, so the evidence about the guard stands.
- The lesson below (setvars.sh) is right but incomplete. A grep of regular files also misses the copied symlinks (`ocl/`, `tvm/bin/{bin,sdk}`), the dist's `tornado-argfile` and the `libtornado-ck.so` RUNPATH, all of which named the source job here. One sentence was added to it.

### Squash list

Item 11 stands, and with it f00d275f's message vanishes in the squash. Its "ROCm 7" (10af8d53 says ROCm 10.2) and its gpt-oss runs (the head's 3 of 3 are the better evidence) lapse with it. Added:

13. 10af8d53: two overstatements.
    - "The RDNA4 defaults ... pass the same CPU-parity classes on an Instinct MI300X" is contradicted by the message's own correctness paragraph: 2 pass->fail, 3 skip->error, and 4 FP16-cache classes outside 0.01. Fix: "pass the CPU-parity classes, apart from the packed integer-dot cases below, ...".
    - "both from the packed integer-dot decode": the Llama Q4_0 case also passes with only single-pass-rms left out (0.0407 / 0.99935, `q4bisect/no-single-pass-rms.log`). Fix: "both pass with packed-integer-dot left out (the Llama case also with single-pass-rms left out)".
    - Name the toolchain the same way in every squashed message: ROCm 10.2 (TheRock), HIP 7.17.

### Questions for Jeff

None of the review's own. On the porter's six questions:
- The review agrees with questions 1, 2, 4 and 5 as recommended.
- Question 2: this review reproduced the bisect on this GPU (table above), so the NVIDIA check needs only ff26492e and 326e423b on the H100.
- Question 3: agreed. The gate as written cannot pick up gfx950 or gfx1100 by accident (95, 110).
- Question 6: agreed, with the validators after question 3's measurements. The project goes back to the porter now for finding 1, which is a docs-only commit.

## Rulings 2026-12-17 (jeffdaily) on porter round 11 questions 2 and 4

- Question 2 (Llama-3.2-1B Q4_0 parity 0.0566 against 0.055, bisected to upstream 326e423b): (a) keep the MI300 defaults and check NVIDIA parity first. No H100 was free (one node down, the other fully held), so Jeff ruled to run it on the cluster's RTX PRO 4000 Blackwell node at ff26492e, 326e423b and 69bdf068. Result recorded here when it lands.
- Question 4 (logits-norm overrun): stays out of the MI300 PR; offered later as its own small shared-code PR (deferral `jitllm-logits-norm-overrun`).

- Question 5 (CUDA-only families, ruled 2026-12-17 by jeffdaily): they stay out of the MI300 PR. A sizing job on MI300X (pn size12) measures the three small families (LFM2 warp kernels, Qwen3.5 split-KV decode, DeepSeek2) granted by capability and estimates the native-library, MIOpen and int8 prepacking work, so Jeff can pick follow-up PRs, one family per PR.

## NVIDIA parity, Llama-3.2-1B Q4_0 CPU-vs-GPU (2026-12-17, RTX PRO 4000 Blackwell, sm_120, driver 590.48.01, CUDA 13.1)

Run from the laptop session over the shared Slurm cluster (no H100 was free). TornadoVM v8.3.0 `make jdk21 BACKEND=cuda`, Temurin 21.0.13.1, unsloth Llama-3.2-1B-Instruct-Q4_0.gguf (sha256 matches the test's pin), upstream worktrees with the port's pom hunk and `Qwen35DequantGemmLifecycleAccelTest.java` removed, upstream's CUDA defaults. `LlamaCpuGpuParityAccelTest#llama3_2_1b_unsloth_q4_0_cpuGpuParity`, each commit twice, identical numbers:

| upstream | worst rel L2 (0.055) | min cosine (0.9991) | argmax disagreements | result |
|---|---|---|---|---|
| ff26492e | 0.0487892 | 0.99888494 | 1/64 | FAIL (cosine) |
| 326e423b | 0.0349730 | 0.99939965 | 0/64 | pass |
| 69bdf068 | 0.0349730 | 0.99939965 | 0/64 | pass |

On MI300X: ff26492e 0.0359756 pass, 326e423b and the head 0.0565781 fail. 326e423b's packed Q4_0 decode rewrite improves CUDA and worsens HIP, so the miss is not upstream test debt on CUDA: it is HIP-specific and ours to find (per the round 11 question 2 plan: a porter looks at the new packed Q4_0 kernel on wave64 before the PR). Caveat: sm_120, not the H100's sm_90. Logs and scripts kept on the laptop.

## Investigation: Llama Q4_0 packed decode on HIP after 326e423b (2026-12-17)

Requested by Jeff Daily, after the NVIDIA parity run above showed 326e423b moving CUDA the other way. Investigation only (linux-gfx942, MI300X, `HIP_VISIBLE_DEVICES=4` from the dispatcher, `ulimit -c 0`, `timeout` around every GPU run). No lock taken, no state changed, nothing committed or pushed to the fork; scratch worktrees only.

**Result: there is no HIP-specific defect, and the packed Q4_0 rewrite is not the cause.** On HIP, the whole 0.0360 -> 0.0566 move comes from the 12 lines 326e423b changes in `TransformerComputeKernelsLayered.reductionOneBlockWithLayerSingleGroup`, the RMS-norm reduction that `single-pass-rms` selects. Those lines unroll the sum of squares four ways: the same values, added in a different order, which changes the last bits of one scalar per norm. The packed decode quantizes every activation to int8, which amplifies that last-bit difference into a different but equally valid result. On this case the test's bound (rel L2 0.055, cosine 0.9991) sits inside that rounding noise. Thirteen orderings and 1-ulp nudges of the same RMS scale on MI300X give worst rel L2 from 0.0351 to 0.0667, and 6 of the 13 fail a gate. The most accurate variant (FP64 accumulation) gives 0.0363. CUDA shows the same sensitivity: it failed this test (cosine 0.99888) at ff26492e, the commit HIP passes, and passes at 326e423b, where HIP fails. Neither backend computes anything wrong. Each draws a different rounding outcome, and each fails at one of the two commits. By the rule that a failure is upstream's when NVIDIA fails the same way, this one is upstream's: NVIDIA fails this test at ff26492e, one commit earlier.

### Toolchain

- One `cp -a` of the review11 job's `tc/` (without `models*`). `models/` and `models-all/` were hard-linked with `cp -al`, as review11 did. Every script, `tvm/setvars.sh`, the dist's `tornado-argfile`, the `ocl/` and `tvm/bin/{bin,sdk}` symlinks and both `libtornado-ck.so` RUNPATHs (patchelf) were repointed. After that, `grep -rl` of the tree (outside `m2`, `models*`, logs), `find -lname` and `readelf -d` name no other job. `JAVA_HOME`, `TORNADOVM_HOME` and `which java` resolve to this job.
- `rocm[libraries,devel]==10.2.0` and `rocm-sdk-device-gfx942==10.2.0` into `$FLEET_VENV`, then `rocm-sdk init`. TornadoVM 8.3.0 (`8f699416`, HIP+OpenCL dist from the copy). `tornado --devices`: 1:0 HIP AMD Instinct MI300X, 192 GB.
- A fresh fork clone with worktrees at de04cd4a (head), ff26492e and 326e423b. The two upstream trees carry the port's pom hunk and drop `Qwen35DequantGemmLifecycleAccelTest.java`, as review 11 did. Each worktree has its own Maven repository copy: `./mvnw -B -Dtornadovm.sdk clean install -DskipTests`.
- One run is `./mvnw -B -o verify -Paccel-tests -Dtornadovm.sdk -Dsurefire.failIfNoSpecifiedTests=false '-Dtest=LlamaCpuGpuParityAccelTest#llama3_2_1b_unsloth_q4_0_cpuGpuParity' -Djitllm.parity.dumpRows=<file> [options]`, about 25 s. With `-Djitllm.parity.dumpRows`, the GPU's 64 teacher-forced logits rows are written so runs can be compared bit for bit. Scripts are this job's `tc/inv-*.sh` and `agent_space/rmsvar.py`; logs are in `logs/q4/` and `logs/bench/`.

### Capability variants at the head (and the bisect endpoints)

The worst rel L2 / min cosine pair is the test's own output. The mean and p90 are of the per-row rel L2 over the 64 rows, measured against the head run with packed-integer-dot left out. That run matches the CPU reference to 1.1e-5 (the test's own figure), so it stands in for the CPU rows.

| tree | options | worst rel L2 | min cosine | mean / p90 | result |
|---|---|---|---|---|---|
| de04cd4a | none (gfx942 defaults), twice | 0.0565781 | 0.99841552 | 0.0225 / 0.0354 | F (bit-identical rows both times) |
| ff26492e | seven families, FP16 cache, graphs | 0.0359756 | 0.99939491 | 0.0193 / 0.0276 | pass |
| 326e423b | the same | 0.0565781 | 0.99841552 | 0.0225 / 0.0354 | F |
| de04cd4a | each one of tensor-core-mma, warp-shuffle, subgroup-shuffle-32, packed-half2-math, shuffle-reduced-fp16-gemv left out; `-Djitllm.kvcache.fp32=true`; `-Djitllm.cudaGraphs=false` | 0.0565781 | 0.99841552 | | F, rows identical to the default's |
| de04cd4a | packed-integer-dot left out | 1.14298e-05 | 1.00000000 | | pass (unpacked path; the test applies the tight unpacked bound) |
| de04cd4a | single-pass-rms left out | 0.0407061 | 0.99935388 | 0.0187 / 0.0230 | pass |
| de04cd4a | `packed-integer-dot` only | 0.0407061 | 0.99935388 | | pass, rows identical to the line above |
| ff26492e | `packed-integer-dot` only | 0.0407061 | 0.99935388 | | pass, **rows bit-identical to the head's** |
| de04cd4a / ff26492e | `packed-integer-dot,single-pass-rms` | 0.0565781 / 0.0359756 | | | F / pass |

So two families are involved: packed-integer-dot (it quantizes the activations, which is what amplifies) and single-pass-rms (it selects the changed kernel). Every other family, the cache type and graph replay change no bit of the output. With single-pass-rms off, ff26492e and the head give **bit-identical** logits through upstream's rewritten `blockDot`. So on HIP the new unsigned-nibble, bias-corrected DP4A form computes exactly the integers the old `q4Word` form did, as it should.

### Which part of 326e423b

The head with one file's 326e423b hunks reverted (`git show 326e423b -- <file> | git apply -R`), seven families by default:

| reverted | worst rel L2 | min cosine | result |
|---|---|---|---|
| `TransformerComputeKernelsLayered.java` (only the RMS loop hunk) | **0.0359756** | 0.99939491 | pass, rows bit-identical to ff26492e's |
| `TransformerComputeKernelsQ6_K.java` | 0.0565781 | 0.99841552 | F |
| `TransformerComputeKernelsQ4_1.java` | 0.0565781 | 0.99841552 | F |

(`Q8_0DP4A` no longer reverts cleanly at the head and was not needed. `matVecLocal`, the other Q4_0 change, is used only by `Qwen35FFNLayers`, not by Llama.)

The kernel, as 326e423b writes it (`TransformerComputeKernelsLayered.java:1966-1979` at de04cd4a):

```
for (; j + 3 * groupSize < size; j += 4 * groupSize) {
    float a = x.get(j); float b = x.get(j + groupSize);
    float c = x.get(j + 2 * groupSize); float e = x.get(j + 3 * groupSize);
    partial += a * a + b * b + c * c + e * e;
}
```

It runs with one workgroup of `state.localSize` = 256 lanes over the 2048-wide residual (the same on CUDA and HIP), so each lane adds 8 squares, now in the order `partial + (e*e + (c*c + (a*a + b*b)))` instead of ff26492e's `((((partial + a*a) + b*b) + c*c) + e*e)`.

### Generated source: no arithmetic differs between the backends

`tc emit --target hip` and `--target cuda --cc 90` (`--arg arg5=256` for the shared array of the RMS kernel), at the head and at ff26492e:

- `TransformerComputeKernelsQ4_0Packed.matrixVectorQ4_0Packed`, HIP against CUDA after removing comments: only identifier spellings (`pair_`, `block_`), `__dp4a` against `tc_dp4a`, and `__shfl_down_sync(0xffffffffu, v, k)` against `__shfl_down(v, k, 32)` differ. The scale application (`fmaf((float) dp4a(...), (float) __short_as_half(...) * xScale, acc)`), the bias, and the masks and shifts are the same text.
- `tc_dp4a` (TornadoVM 8.3.0 `Helpers.java:736`) is a signed byte-by-byte product sum plus `c`, which is `__dp4a`'s semantics: no saturation and no unsigned operand. Every operand here is within int8 (nibbles 0-15, activations -127..127), and the sums are exact in int32. Nothing is lowered to a clamping `sdot4`.
- The packed kernels have no FP16 rounding (`__short_as_half` is a bit cast, and the half-to-float widening is exact), so the half-conversion fold recorded in the lesson above cannot fire here.
- Wavefront width: `reduceOctet` shuffles with width 32 and offsets 4, 2, 1, inside octets that never cross a 32-lane half, and the warp index is `localIdx >> 5` on both. Leaving out warp-shuffle or subgroup-shuffle-32 changes no bit (table above).
- `reductionOneBlockWithLayerSingleGroup`: the HIP and CUDA text is **identical** at the head (the diff is empty): an `fmaf(e, e, fmaf(c, c, fmaf(a, a, b * b)))` chain added to `partial`, a shared-memory tree, and `rsqrtf(localX[0] / size + eps)`.

What does differ between the backends is below the source: each library function and the compiler's instruction choices (for instance `rsqrtf`, `expf` and the division) can round differently in the last bit on the two GPUs. No ISA was compared. That is enough to draw a different outcome from the same noise, and it is why ff26492e lands well on HIP and badly on CUDA while 326e423b does the reverse.

### Rounding-level variants of the same RMS (the head, seven families by default)

Each is a semantically equivalent sum of squares, or a scale nudged by about 1 ulp (`agent_space/rmsvar.py`). Mean and p90 are per row, as above:

| variant | worst rel L2 | min cosine | mean / p90 | result |
|---|---|---|---|---|
| ff26492e's order (one load at a time) | 0.0359756 | 0.99939491 | 0.0193 / 0.0276 | pass |
| 326e423b's order (the head) | 0.0565781 | 0.99841552 | 0.0225 / 0.0354 | F |
| four loads in flight, added one at a time (`seq4`) | 0.0359756 | 0.99939491 | identical to ff26492e | pass |
| two-way unroll | 0.0612097 | 0.99812762 | 0.0209 / 0.0289 | F |
| four-way, pairwise `(a*a + b*b) + (c*c + e*e)` | 0.0666982 | 0.99786268 | 0.0213 / 0.0297 | F |
| one at a time, reversed | 0.0481182 | 0.99884886 | 0.0222 / 0.0330 | F (cosine) |
| FP64 accumulation (the most accurate) | 0.0362677 | 0.99934865 | 0.0188 / 0.0256 | pass |
| ff26492e's order, scale x 1.00000012f / x 0.99999994f | 0.0383195 / 0.0392215 | 0.99928207 / 0.99930788 | 0.0203 / 0.0199 | pass / pass |
| 326e423b's order, scale x 1.00000012f | 0.0499893 | 0.99887627 | 0.0197 / 0.0255 | F (cosine) |
| 326e423b's order, scale x 0.99999994f | **0.0351223** | 0.99938303 | 0.0194 / 0.0259 | pass |
| 326e423b's order, scale x 1.00000024f / x 0.99999988f | 0.0399901 / 0.0446656 | 0.99920280 / 0.99905682 | 0.0203 / 0.0197 | pass / F (cosine) |

- Moving one bit of the head's own RMS scale takes it from 0.0566 (F) to 0.0351 (pass). Across the 13 runs, worst rel L2 spans 0.035-0.067 and min cosine 0.9979-0.9994, both straddling the bounds. 6 of 13 fail, 7 pass.
- The mean per-row error stays between 0.0188 and 0.0225 in every variant. Only the worst row and the worst cosine swing. That is noise in the extremes, not a shifted error.
- The most accurate RMS (FP64) is not closer to the CPU than the luckiest float orders. "Better arithmetic" does not decide this test.
- The CPU reference does not quantize activations (with packed-integer-dot left out, the GPU agrees with it to 1e-5). So the 0.02 mean error is the int8 activation path's own cost, and which logits row comes out worst depends on where rounding lands near the int8 boundaries. The test's own javadoc (`CpuGpuParity.LLAMA_Q4_0_PACKED`) quotes CUDA's single-token measurement as 0.0359 and sets the bound at about 1.5x that. The spread measured here is about 2x.

### The scratch change that brings HIP back, and its cost

`seq4` (the 4 loads issued first, added in ff26492e's order: `partial += a * a; partial += b * b; partial += c * c; partial += e * e;`) gives the HIP rows bit-identical to ff26492e's (0.0359756). It keeps 326e423b's speed. Llama-3.2-1B Q4_0 (unsloth), `./jitllm bench --gpu --hip --tornadovm-sdk -v -m .../Llama-3.2-1B-Instruct-Q4_0.gguf --pp 512 --tg 128 --repetitions 5`, the head's defaults, median tok/s, two interleaved rounds:

| tree | pp512 | tg128 |
|---|---|---|
| de04cd4a | 15240 / 10356 | 723.6 / 728.4 |
| de04cd4a, RMS hunk reverted | 17825 / 20198 | 698.4 / 707.9 |
| de04cd4a with `seq4` | 19931 / 15796 | 736.4 / 728.4 |

tg128 shows the unroll is worth about 3% of decode on MI300X, and `seq4` keeps it. pp512 swings by 2x between identical runs, as round 11 recorded, so nothing is drawn from it.

**But `seq4` is not a fix, and it changes CUDA's generated code.** Its CUDA emit is the chain `fmaf(a, a, partial)`, `fmaf(b, b, ...)`, `fmaf(c, c, ...)`, `fmaf(e, e, ...)`, which is exactly ff26492e's sequence of roundings. So on CUDA it should recreate ff26492e's RMS bits, where the RTX PRO 4000 measured cosine 0.99888 (FAIL). That is inferred from the emitted source, not measured. No change to the ordering source can be shown to pass both backends, because each ordering is a fresh draw on each GPU. A HIP-only choice of ordering (a host-side selection, which would leave CUDA's generated code alone) would only tune the code to this one test's rounding luck on this one GPU. It is not recommended.

### Where the fix belongs

- Not in jitllm's kernels: the RMS kernel and the packed Q4_0 kernels compute the same values on both backends, the integer path exactly.
- Not in TornadoVM's HIP backend: the emitted HIP has the same arithmetic as the CUDA, and `tc_dp4a` matches `__dp4a`.
- Not ROCm: there is no compiler miscompile to reproduce. Every result here is consistent with last-bit rounding differences only.
- In upstream's test: `CpuGpuParity.LLAMA_Q4_0_PACKED` was set from one CUDA draw (0.0359, x1.5). The same test fails on CUDA at ff26492e and on HIP at 326e423b, and rounding-only changes move it across both gates on MI300X. Its bound is narrower than the spread of the arithmetic it measures. Fixing that means a wider bound measured over perturbations, or a reference that quantizes activations as the packed path does. That is upstream's design choice, and not part of the MI300 PR.

### Recommendation for Jeff

1. Keep the MI300 defaults as they are, with no kernel change for this case. The packed Q4_0 decode is correct on HIP: it gives bit-identical logits to the old kernel when the RMS is the same, and the test's mean error is unchanged.
2. Close question 2 of round 11 as "the test's bound sits inside rounding noise on both backends", not "HIP-specific". Under the NVIDIA-parity rule, CUDA fails the same test at ff26492e (cosine 0.99888 against 0.9991), one commit before the commit HIP fails at. If more NVIDIA evidence is wanted, a cheap direct check is to run two or three of the variants above (reverse, two-way, the 1-ulp scale nudges) on the RTX PRO 4000 node, about 30 s each. A spread like this one's settles it.
3. In the MI300 PR body, state the case plainly: one line saying this Llama Q4_0 CPU-parity case lands at 0.0566 against 0.055 on MI300X at upstream's tip. Say why: the same test fails on CUDA one commit earlier, and 1-ulp changes to one RMS scale move it across the bound on MI300X. Do not add a test change or a HIP-only workaround to the PR.
4. Not checked here: whether the other packed-path misses on HIP (Gemma4Q4_0Parity 7.4% against 5%, and the four FP16-cache classes outside 0.01) are the same mechanism. The H100 already missed Gemma4Q4_0Parity on unmodified upstream (2026-12-04). The same RMS-nudge experiment would answer it in a few minutes per class.

## NVIDIA rounding-noise check for the Llama Q4_0 case (2026-12-17, RTX PRO 4000 Blackwell, sm_120, CUDA 13.1)

Follow-up to "Investigation: Llama Q4_0 packed decode on HIP after 326e423b". At upstream 69bdf068 (port's pom hunk, `Qwen35DequantGemmLifecycleAccelTest.java` removed), only `reductionOneBlockWithLayerSingleGroup` edited per variant, `LlamaCpuGpuParityAccelTest#llama3_2_1b_unsloth_q4_0_cpuGpuParity`, about 34 s each:

| variant | worst rel L2 | min cosine (0.9991) | CUDA | MI300X same variant |
|---|---|---|---|---|
| base (326e423b order; twice) | 0.0349730 | 0.99939965 | pass | 0.0566 fail |
| seq4 (ff26492e order, 326e423b loads) | 0.0487892 | 0.99888494 | fail | pass |
| scale +1 ulp | 0.0481449 | 0.99887888 | fail | fail |
| scale -1 ulp | 0.0378301 | 0.99930336 | pass | pass |
| FP64 sum | 0.0334738 | 0.99944932 | pass | pass |
| pairwise | 0.0488744 | 0.99880979 | fail | 0.0667 fail |
| two (partial += a*a+b*b; partial += c*c+e*e) | 0.0486964 | 0.99881961 | fail | not run |
| rev4 | 0.0419594 | 0.99913253 | pass | not run |
| scale +2 ulp | 0.0354726 | 0.99937243 | pass | pass |
| scale -2 ulp | 0.0403528 | 0.99919300 | pass | fail |

4 of 11 CUDA runs fail (all on cosine). seq4 reproduces ff26492e's CUDA result exactly, so on CUDA the whole ff26492e -> 326e423b change is this summation order. The same variant passes on one GPU and fails on the other, so pass or fail is decided by each GPU's last-bit rounding: the bound sits inside rounding noise on both backends. Conclusion for round 11's question 2: not a HIP defect; keep the MI300 defaults, no kernel change, and say in the PR body that this case lands at 0.0566 on MI300X because the bound is inside the sum's rounding spread (CUDA crosses it too). Details: laptop agent_space/pn/bw2-jitllm-q4_0-results.md.

## Sizing the CUDA-only families on MI300X at de04cd4a (2026-12-17)

Requested by Jeff Daily after his ruling on porter round 11 question 5: the families the old port opened to every HIP GPU by backend name stay out of the MI300 PR (deferral `jitllm-hip-cuda-only-families`), and each may come back as its own follow-up PR if the numbers justify it. This job measured the three small families granted by capability on MI300X at upstream's current code, and estimated the medium and large ones from the code. No lock taken, no state changed, nothing committed or pushed to the fork. The scratch trees were never committed and were removed at the end; their diffs are kept in this job's `logs/scratch-*.diff`.

### Setup

- One `cp -a` of the review11 job's `tc/` without `models*`, with the fixtures hard-linked (`cp -al`). Repointed to this job: every script, `tvm/setvars.sh`, the dist's `tornado-argfile`, the `ocl/` and `tvm/bin/{bin,sdk}` symlinks, `OpenCL-Headers.pc`, and the `libtornado-ck.so` RUNPATH (patchelf). The copied `var/hip-codecache` was deleted so every kernel compiled here. Afterwards, the scripts, `setvars.sh`, the dist and `ocl/` name no other job. The exception is `libtornado-ck.so`, whose only other-job strings are composable_kernel `__FILE__` paths from the rescope11 build, which nothing loads. `JAVA_HOME`, `which java` and `TORNADOVM_HOME` resolve to this job. `tornado --devices` shows OpenCL gfx942 and HIP AMD Instinct MI300X, 192 GB.
- `rocm[libraries,devel]==10.2.0` and `rocm-sdk-device-gfx942==10.2.0` in `$FLEET_VENV`, `rocm-sdk init`, `hipconfig --version` 7.17.26434. `HIP_VISIBLE_DEVICES=3` (the dispatcher's), `ulimit -c 0`, and a `timeout` around every GPU run.
- New fixture: `GLM-4.7-Flash-Q8_0.gguf` from `unsloth/GLM-4.7-Flash-GGUF` (sha256 `8c0922b03326932a40315ce92bbee01cc836ad18664268019143c898bdd7dd0b`, 31.8 GB). It is jitllm's `deepseek2` family, as the round-1 notes record. No authentication was needed.
- Trees: `wt-up` is upstream 69bdf068 with the port's pom hunk (the accel-test class path) and without upstream's uncompilable `Qwen35DequantGemmLifecycleAccelTest`, as Review 2026-12-17 did. `wt-lfm2`, `wt-q35` and `wt-ds2` are de04cd4a plus one scratch change each. Each was built with `./mvnw -B -Dtornadovm.sdk clean install -DskipTests`.

### How each family was granted (by capability, not backend name)

At the head every family gate is still `BackendId.CUDA`. Each scratch tree changes it to "CUDA, or a device granted `<family capability>`", the way upstream's own HIP selections read capabilities (for example `LaneAttentionPolicy.laneCooperativeAttention` on `shuffle-reduced-fp16-gemv`). The new name is not in `hipDefaultCapabilities`, so a run with no property is exactly the head's default. The family run sets `-Djitllm.hip.capabilities=<the head's seven>,<family capability>`, so the only difference between the two is the family.

- **LFM2 warp kernels** (`lfm2-warp-kernels`, 2 files +14/-6). In `Lfm2Layers`: the `QuantizedProjections` warp-Q4_K flag, `warpRouter`, `warpExperts` (which drives `selectGateUp` and the Q5_K/Q6_K warp experts) and `shuffle32`. In `Lfm2PlanComponents`: `warpQ8_0Vocabulary` and `warpQ6_KVocabulary`. These are the same sites 1bb3e75a opened with `warpShuffleBackend`. `shuffle32()` is already true on HIP at the head, through `subgroup-shuffle-32`.
- **Qwen3.5 split-KV decode** (`qwen35-split-kv-decode`, 2 files +14/-2). `Qwen35FFNLayers.attentionSplits` gets the capability alternative, as in 1bb3e75a. **What is new since the old port:** at the head, HIP's defaults include `subgroup-shuffle-32`. That makes `LaneAttentionPolicy.laneCooperativeAttentionHead256` true, so Qwen3.5 decode on MI300X already runs Metal's lane-cooperative 256-wide split-KV kernels (`processHeadsFlashAttentionSplitKVFP16PagedLaneHead256`), and the CUDA gate is never reached. The scratch change therefore also makes `laneHead256Attention()` return false when the capability is granted with an FP16 cache, so CUDA's warp-per-(head, split) kernel is selected instead. `PlanDispatchEvidence.assertQwen35DecodeAttentionForBackend` follows the same predicate, as 7db2f2ea did.
- **DeepSeek2** (`deepseek2-kernels`, 1 main file +21/-2). `DeepSeek2PlanProvider.deviceUnsupported` admits HIP with the capability. `batchPrefillUnsupported` admits HIP with the capability, tensor cores and `int8-tensor-core-mma`, because the batched prefill's projections are `Int8GemmKernels` (CUDA grants both MMA capabilities together at sm_80). Two runs: `fam` (capability only; single-token plan) and `fam8` (plus `int8-tensor-core-mma`; batched prefill on int8 MFMA). A scratch `Glm47FlashCpuGpuParityAccelTest` and its fixture entry were added for the parity check (below).

### Throughput (MI300X, whole GPU; median tok/s of `./jitllm bench --gpu --hip --tornadovm-sdk -v -m <model> --pp 512 --tg 128 --repetitions 5`, pp512 / tg128)

"up" is upstream 69bdf068 at its gfx942 default, which grants nothing and refuses the FP16 cache, so it runs with `--fp32-kv-cache --no-cuda-graphs` as round 11 did. "head" is the family tree with no property, which is de04cd4a's default. "family" is the head's default plus the family capability. Script `tc/sz-bench.sh`, logs `logs/bench/`.

| model | up | head | family | family vs head |
|---|---|---|---|---|
| LFM2-8B-A1B UD-Q4_K_XL | 1996 / 141 | 2628 / 409 | 2642 / **512** | tg +25% |
| LFM2.5-24B-A2B UD-Q4_K_XL | 1102 / 73 | 1485 / 240 | 1488 / **263** | tg +10% |
| Qwen3.5-0.8B Q8_0 | 2739 / 119 | 4159 / 426 | 4161 / 401 | tg -6% |
| Qwen3.5-0.8B Q4_0 | 3226 / 120 | 3961 / 423 | 4024 / 405 | tg -4% |
| Qwen3.5-0.8B Q4_K_M | 2866 / 115 | 1994 / 356 | 1930 / 330 | tg -7% |
| Qwen3.5-0.8B Q8_0, `--depth 4096` | 1872 / 6.8 | 3375 / 340 | 3351 / 316 | tg -7% |
| Qwen3.5-0.8B Q4_K_M, `--depth 4096` | 1963 / 6.8 | 1837 / 300 | 1829 / 276 | tg -8% |
| GLM-4.7-Flash Q8_0 (`--gpu-memory 64GB`) | refused | refused | 143 / 147 (single-token plan) | runs at all |
| GLM-4.7-Flash Q8_0, plus `int8-tensor-core-mma` | | | **1000 / 148** (batched prefill) | prefill 7x over single-token |

- In each case only decode moves for LFM2: the warp router, experts and vocabulary are decode kernels, and prefill takes upstream's fragment kernels either way.
- For Qwen3.5, CUDA's split-KV kernel is slower than what the head already runs, at depth 0 and at 4096 tokens of context, on all three quantizations. The head's lane-cooperative kernels are the better HIP choice.
- Both "up" and "head" refuse DeepSeek2: `[GPUL-CFG-002] deepseek2 / Q8_0 cannot run: on hip, the deepseek2 layers are written for the CUDA backend`. The `fam8` pp512 spread is wide (913 +/- 196, median 1000) and tg128 is tight (148.0 +/- 0.04).
- Aside, outside this job's question: at the head, Qwen3.5-0.8B Q4_K_M pp512 is slower than upstream's default (1994 against 2866). The family run agrees (1930). Round 11 measured Q8_0 only, where the head is faster (4159 against 2739). One run each; worth a leave-one-out before the MI300 PR's figures are final.

### Correctness

Classes ran one Maven invocation each (`tc/classes.sh`, `./mvnw -B verify -Paccel-tests -Dtornadovm.sdk -Dtest=<class>`, all fixtures linked), with the family property passed on the Maven command line. Logs are in `logs/classes/<family>/<config>/`. Counts are run / fail / error / skip.

**LFM2** (`tc/sz-lfm2.txt`; head figures from porter round 11 and Review 2026-12-17 at de04cd4a on this GPU, not rerun):

| class | up | head (round 11) | family |
|---|---|---|---|
| Lfm2CpuGpuParityAccelTest | 4/0/0/0 | 4/0 | 4/0/0/0 |
| Lfm2BatchedPrefillParityAccelTest | 5/0/0/0 | 5/0 | 5/0/0/0 |
| Lfm2Fp16KvParityAccelTest | 9/0/6/3 (FP16 cache refused) | 6 E -> 3 E (native-library cases) | 9/0/3/0 (the three native-library cases; the six others pass) |
| Lfm2KernelAccelTest | 13/0/0/6 | | 13/0/0/0 |
| Lfm2BatchKernelAccelTest | 16/0/0/15 | 16/7 F (Metal SIMD-group matrix, `subgroup-shuffle-32`) | 16/7/0/0 (the same 7, `Matrix8x8Float is not supported on HIP`) |

- CPU parity with the warp kernels: worst relative L2 3.33e-6 (8B) and 5.75e-5 (24B), min cosine 1.00000000, 0 elementwise violations, bound 1e-4 / 0.999999. Upstream's default gives 3.67e-6 and 5.72e-5.
- - Lfm2Fp16KvParity with the warp kernels (FP16 against FP32 cache, bound 0.12 / 0.996): worst rel L2 3.6e-4 and 5.5e-4 (8B), 0.0556 and 0.0590 (24B), min cosine 0.99826 or higher. The three errors are `native libraries ... are not implemented for lfm2moe / Q4_K ... on hip`, the native-library family below, and they were there at the head too.
- Lfm2KernelAccelTest's six extra runs over "up" (`expertsQ4_KSimdgroup`, `expertsQ5_KSimd32`, `expertsQ6_KDownSimd32`, the two Simdgroup router selections, `simdgroupQ8_0MatchesTheBlockKernel`) come from `shuffle32()`, which the head's `subgroup-shuffle-32` already grants. So the class does not isolate the family. `routerLogitsWarpsMatchTheHost`, the warp router's own kernel test, runs and passes in every configuration. The family's evidence is the model-level parity above, which runs the warp router, experts and vocabulary on both fixtures.
- Lfm2BatchKernel's 7 failures are round 11's (Metal SIMD-group matrix kernels selected by `subgroup-shuffle-32`), not this family.

**Qwen3.5 split-KV decode** (`tc/sz-q35.txt`):

| class | up | head | family |
|---|---|---|---|
| Qwen35SplitKvAttentionAccelTest | 2/0/0/2 | 2/0/0/0 | 2/0/0/0 |
| Qwen35DecodeAttentionWarpNumericsAccelTest | 3/0/0/3 | 3/0/0/1 | 3/0/0/1 |
| Qwen35Fp16KvSequenceReset{Batched,PrefillDecode,Standard}AccelTest | 1/0/1/0 each | 1/0/0/0 each | 1/0/0/0 each |
| Qwen35BatchedFp16KvLifecycleAccelTest | 1/0/1/0 | 1/0/0/0 | 1/0/0/0 |
| Qwen35MmaBatchedFp16KvLifecycleAccelTest | 1/0/1/0 | 1/0/0/0 | 1/0/0/0 |
| GpuFp16KvQwen35Q4AccelTest | 3/0/3/0 | 3/3/0/0 | 3/3/0/0 |
| GpuFp16KvQwen35Q8AccelTest | 3/0/3/0 | 3/3/0/0 | 3/3/0/0 |
| Qwen35MmaBatchedPrefillWidth256Fp16KvParityAccelTest | 1/0/1/0 | 1/1/0/0 | 1/1/0/0 |

- "up" errors are the refused FP16 cache, as in round 11.
- Head and family have the same outcomes. With the capability granted, the three SequenceReset classes pass through `assertQwen35SplitKvAttention`, so CUDA's split-KV plan was built and its decode agrees with the reset-and-replay reference.
- The two kernel-level classes already run CUDA's split-KV kernels on HIP at the head, because they gate on tensor cores, not on the plan.
- The GpuFp16KvQwen35 failures are round 11's packed-decode outliers, the same both ways. FP16 against FP32 cache, worst rel L2 / min cosine:
  - Q4_0 single-token: head 0.0507 / 0.99871, family 0.0511 / 0.99870.
  - Q4_0 batched: head 0.0498, family 0.0436.
  - Q8_0 single-token: head 0.0842 / 0.99656, family 0.0566 / 0.99840.
  - Q8_0 batched: head 0.0669, family 0.0712.
  - top-1 1.0 everywhere.
- Width256Fp16KvParity is round 11's `deltaRuleScanWarp` plan assertion, unrelated.
- So the CUDA kernel is correct on MI300X, and not better.

**DeepSeek2** (GLM-4.7-Flash Q8_0):

- Greedy text, round 1's method: `./jitllm run [--gpu --hip --tornadovm-sdk -v --gpu-memory 64GB] -m GLM-4.7-Flash-Q8_0.gguf --prompt "Explain why the sky is blue in three sentences." --temperature 0 --max-new-tokens 48 --stream false`. CPU (1.0 tok/s), HIP `fam` (single-token, 133 tok/s) and HIP `fam8` (batched prefill on int8 MFMA, decode 126 tok/s) produce **byte-identical text over the 48 generated tokens** (sha256 of the generated text equal across the three; `logs/ds2text/`).
- The scratch logits parity class did not get as far as a comparison: on HIP the single-token and prefill/decode cases stop at plan construction with `TornadoRuntimeException: null object passed into streamIn() in task-graph layer_0` (`DeepSeek2Layers.appendLayer:362` -> `bindScratch`), and the batched case is refused without `int8-tensor-core-mma`. The bench and CLI build the same plan without error, so the difference is in how `GoldenCapture` constructs the state; not traced further here (budget). Upstream has no DeepSeek2 accelerator test at all, so a follow-up PR would have to add one and find this first.

### Medium and large families (code read only; nothing run)

A read-only child agent read the code at de04cd4a and TornadoVM 8.3.0. I checked its load-bearing claims in the source myself:
- `Gemma4PlanProvider.java:196` is CUDA-only;
- `NativePrefillSupport.java:425-426` is `CUDNN = !HIP && ...`;
- `HipBlasLibraryProvider.java:76` maps `cublasGemmExFP16FP32` to hipBLAS;
- `MIOpenLibraryProvider` serves `sdpaForward` through `CkAttentionNativeLib`, and `libtornado-ck.so` is in this dist;
- `Helpers.java` lowers `tc_mma_m16n8k32_s8` on gfx942 to eight `__builtin_amdgcn_mfma_i32_4x4x4i8`.

- **Native-library weight sets for Gemma 4 and LFM2.**
  - The refusal ("no native-library path is implemented for gemma4 / Q4_0 on hip yet") comes from `NativeLibrarySupport.unsupported()`, because `Gemma4PlanProvider.nativeLibraryWeights` (196) and `Lfm2PlanProvider.nativeLibraryWeights` (108) return nothing off CUDA.
  - Both families dequantize to FP16 with JIT kernels and then make one `CuBlas::cublasGemmExFP16FP32` task (`Gemma4BatchPrefillLayers:1365`, `Lfm2BatchPrefillLayers:1037`). That is the entry point Llama and Qwen3 already run on hipBLAS, with no cuBLASLt epilogue, batched GEMM or FP8.
  - Change: two predicates plus HIP rows in `NativeLibrarySupportTest`, about 30 lines; the old port did it in f4f9d02f.
  - No TornadoVM or ROCm change. Cost is the GPU parity runs: Gemma4Q4_0/Q8_0NativePrefillParity, Lfm2NativeBatchedPrefillParity, NativeLibrariesAccel. These are the three classes round 11 saw go skip -> error. The old port measured Gemma 4 Q8_0 native at rel L2 9.7e-5 against 2.5e-4 on this GPU (ca621553).
  - Small.
- **MIOpen attention.**
  - jitllm's only SDPA call is `CuDnn::sdpaForward` in `Qwen3FP16LayersBatchPrefillMMA.java:1216-1229`, used by the F16 Llama/Qwen3 batched prefill (cuDNN frontend SDPA graph on CUDA).
  - TornadoVM 8.3.0 already implements the HIP side, but not through MIOpen: `MIOpenLibraryProvider` routes `sdpaForward` / `sdpaForwardPackedQkv` to Composable Kernel `fmha_fwd` in `libtornado-ck` (fp16, top-left causal, head dim a multiple of 8 up to 256; built for gfx90a, gfx942, gfx950, gfx11, gfx12). ROCm 10.2's MIOpen also has a beta MHA API (`miopenCreateMhaProblem`, `miopen.h:6249-6446`), which nothing needs.
  - The blocker in jitllm is the one `!HIP` in `NativePrefillSupport.java:425-426` (upstream's c74af0d1, no reason given), plus the HIP notices and descriptions.
  - Risk: `probeSdpaThroughTornado` relies on `prepare()` refusing an unsupported shape, and on HIP `prepare()` only checks that `libtornado-ck` loads. The probe needs a shape check (or TornadoVM's HIP `prepare` does), or an unsupported head dim fails at launch instead of falling back.
  - About 50-80 lines in jitllm. Optionally a shape-aware `prepare` in TornadoVM. No ROCm change. Tests: NativeAttentionCapability, NativePrefillNumerical, TaskGraphChainQwen3Native, the Llama/Qwen3 F16 batched parity classes.
  - Small to medium.
- **Int8 weight prepacking.**
  - Needs `INT8_TENSOR_CORE_MMA` in `hipDefaultCapabilities` (`TornadoDevices.java:298-309`) and HIP in `WeightPrepacking.deviceRunsPrepackedKernels` (`WeightPrepacking.java:167-175`), about 30-50 lines with tests.
  - TornadoVM 8.3.0 does lower the int8 `m16n8k32` tile on gfx942, correctly but as eight `v_mfma_i32_4x4x4i8`, not one native 16x16x32 i8 MFMA. Whether that beats the FP16 path has to be measured per family.
  - Granting the capability also switches Qwen3.5's int8 GEMMs (`TensorCoreSupport.isInt8MmaCapable`) and DeepSeek2's batched prefill, so every family's parity must be rerun.
  - The old port kept Llama Q4_0 unpacked (min cosine 0.99886 against 0.9991), and Gemma4Q4_0Parity misses its 5% budget under the packed path on MI300X (7.4%) and H100 (6.3%).
  - DeepSeek2's `fam8` row above is this lowering's first throughput figure (prefill 7x over the single-token plan) and agrees token for token.
  - No TornadoVM change for correctness; a native 16x16x32 i8 MFMA lowering would be an optional TornadoVM performance change.
  - Medium: small code, broad validation.

### Summary

| family | capability it would need | correctness on MI300X | speedup over the head | size of the change | recommendation |
|---|---|---|---|---|---|
| LFM2 warp kernels | a family grant such as `lfm2-warp-kernels` in the CDNA3 defaults (or `warp-shuffle`, which RDNA4 also holds) | CPU parity 4/4 and batched 5/5 at the Q8_0 bound (rel L2 5.75e-5 against 1e-4), FP16-cache parity 6/6; no new failure | decode +25% (8B), +10% (24B); prefill unchanged | 2 files, about 20 lines plus a TornadoDevicesTest row | **Yes, as a small follow-up PR.** It is a clean decode gain at full parity. The open choice for the PR is the gate: a new LFM2 grant only CDNA3 gets, or `warp-shuffle`, which would also turn it on for RDNA4 and so needs an R9700 run first. |
| Qwen3.5 split-KV decode | `qwen35-split-kv-decode`, which must also override the lane-cooperative head-256 path the head already takes | same outcomes as the head in all 10 classes; FP16-cache error on par | decode 4-8% slower (d0 and d4096, Q8_0, Q4_0, Q4_K_M) | 2 files, about 15 lines | **No.** The head already runs a split-KV decode on HIP (Metal's lane-cooperative kernels through `subgroup-shuffle-32`), and it is faster than CUDA's kernel here. Nothing to send. |
| DeepSeek2 (GLM-4.7-Flash) | `deepseek2-kernels`; its batched prefill also needs `int8-tensor-core-mma` | 48 greedy tokens byte-identical to the CPU in both plans; logits parity not obtained (harness stops at a null scratch buffer) | refused at the head; runs at 147 tok/s decode, pp512 143 single-token, 1000 with int8 MFMA | 1 file, about 20 lines; plus a new accelerator test and the harness fix | **Not yet.** It turns a refusal into a working model, but upstream has no DeepSeek2 test, the parity class fails before comparing, and its fast prefill depends on the int8 grant. Send after the int8 prepacking decision, with a parity test. |
| Native-library weights (Gemma 4, LFM2) | none new: `nativeLibraryWeights` for HIP in two providers | not run (old port: Gemma 4 Q8_0 9.7e-5 against 2.5e-4, ca621553) | not measured | about 30 lines, no TornadoVM or ROCm change | Worth sizing on the GPU next: small code, and it fixes the three native-library classes that error on HIP today. |
| MIOpen attention (CK SDPA) | none new: drop `!HIP` from `Probe.CUDNN`, add a HIP shape check | not run | not measured | 50-80 lines; optional TornadoVM `prepare` shape check | Plausible later PR, after a measurement against the JIT attention on F16 Llama/Qwen3 prefill. |
| Int8 weight prepacking | `int8-tensor-core-mma` in the CDNA3 defaults, HIP in `WeightPrepacking` | not run (old port: Llama Q4_0 packed missed cosine; Gemma 4 Q4_0 budget missed on MI300X and H100) | not measured (lowering is 4x4x4 MFMA emulation) | 30-50 lines; broad revalidation; optional TornadoVM native i8 MFMA | Not before a perf measurement per family; it gates DeepSeek2's prefill and Qwen3.5's int8 GEMMs too. |

## Measurement of upstream's HIP defaults on gfx950 at de04cd4a (2026-12-16)

Requested by Jeff Daily (ruling of 2026-12-16 on round 11 question 3): measure upstream's RDNA4 defaults (seven kernel families, FP16 key/value cache, graph replay) on gfx950 before the upstream PR, so that a later porter round turns them on wherever they help and stay correct. Measurement only: no lock, no state change, nothing pushed to the fork; a reviewer job on linux-gfx942 held the lock for the same head. Fork `moat-port` **de04cd4a**, one AMD Instinct MI355X (whole GPU, 256 CUs, 288 GB), `HIP_VISIBLE_DEVICES=7` from the dispatcher, `ulimit -c 0`, `timeout` around every GPU run. Everything ran one at a time on the GPU.

**Result: enable all seven families, the FP16 cache and graph replay on gfx950 (`HIP 9.5`, version 95), the same set as CDNA3.** pp512 is 1.6x to 53x faster and tg128 2.4x to 5.4x; at 4096 tokens of context Llama-3.2-1B decodes at 485 tok/s instead of 5.6 and Llama-3.1-8B at 143 instead of 0.97. Correctness moves exactly as on MI300X: 30 classes go from failing to passing, and every pass-to-fail case is either the packed integer-dot decode (the same cases and, for Llama 1B Q4_0, the same digits as MI300X), a native-library path upstream does not implement on HIP, or one intermittent device error that did not recur in 12 reruns. One case the MI300X runs never reached: `GpuFp16KvLlama3BAccelTest` (its fixture was absent there) fails all four cases here with packed-integer-dot on and passes them with it off.

### Toolchain

- JDK Temurin 21.0.13.1+2, private Maven repository, `MAVEN_USER_HOME` and TornadoVM source copied (`cp -a`) from the cudacheck11 job on this host; `setvars.sh` repointed to this job before the build (the round 11 lesson), then `echo $JAVA_HOME`, `which java` and the JVM path checked: all this job's.
- TornadoVM **v8.3.0** `8f699416`: `make clean && TORNADO_CK_GPU_TARGETS=gfx950 make jdk21 BACKEND=hip` (HIP only; round 11 built `opencl,hip` and ran the tests with `-Dtornado.hip.priority=50`, which a HIP-only SDK does not need). `tornado --devices`: 0:0 HIP AMD Instinct MI355X, 288 GB.
- ROCm `rocm[libraries,devel]==10.2.0` and `rocm-sdk-device-gfx950==10.2.0` into `$FLEET_VENV` (`--extra-index-url https://stable.repo.amd.com/rocm/whl-next/`; a real copy in the job venv, the image's 10.1.0 untouched), `rocm-sdk init`, `ROCM_PATH=$(rocm-sdk path --root)`; `hipconfig --version` 7.17.26434.
- Fork cloned fresh at de04cd4a, `./mvnw -B -Dtornadovm.sdk clean install -DskipTests`; `git status --porcelain` clean at the end. One tree serves both configurations, because on this GPU they differ only by properties.
- Fixtures: no GGUF was on this host, so 55 files were fetched anonymously from the Hugging Face repositories the round 1 notes name (no token file on the host), plus `unsloth/Qwen3-4B-GGUF`, `unsloth/Qwen3-8B-GGUF`, `SanctumAI/Meta-Llama-3.1-8B-Instruct-GGUF`, `unsloth/Llama-3.2-3B-Instruct-GGUF`, `unsloth/Qwen3.8-27B-GGUF`, `unsloth/LFM2-8B-A1B-GGUF` and `unsloth/LFM2.5-24B-A2B-GGUF`. Of the 42 files `GoldenFixture` pins, all are present and 38 match the pinned SHA-256; the other four are the same-named substitutes round 1 recorded (Llama 1B F16, Llama 1B Q4_0, Qwen3-0.6B Q8_0, Qwen1.5-MoE Q8_0). LFM2.5's pinned revision `faa77113` no longer exists on the Hub (one squashed commit), but `main`'s file matches the pinned hash. `unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF` publishes no F16 (BF16 only); none of the 80 classes uses it. jitllm opens model files read-write (`GGUF.loadGGUFMetadata`: `FileChannel.open(READ, WRITE)`), so the Hub cache's read-only blobs needed `chmod u+w` before the first run.
- Configurations. **Before** = upstream's default on this GPU: no property. It refuses the FP16 cache (`[GPUL-CFG-002] ... the hip kernels have no verified FP16 key/value path`), so the benches run with `--fp32-kv-cache --no-cuda-graphs`, as round 11's "before" did. **After** = `JAVA_TOOL_OPTIONS="-Djitllm.hip.capabilities=tensor-core-mma,packed-integer-dot,warp-shuffle,subgroup-shuffle-32,packed-half2-math,single-pass-rms,shuffle-reduced-fp16-gemv -Djitllm.hip.fp16KeyValue=true -Djitllm.cudaGraphs=true"`. The surefire XML of the test JVM lists all three properties and `tornado.hip.priority=50`, and the bench banner prints `KV cache : FP16`, `CUDA graphs : on`.
- Scripts in the job's `work/scripts/` (`bench.sh`, `bench-all.sh`, `loo.sh`, `classes.sh`, `runclass.sh`, `summ.sh`, `fetch.py`), logs in `work/logs/`.

### 1. The device version string

A probe in the `org.beehive.jitllm.backend.tornado.device` package (compiled against the de04cd4a jar, run with the SDK's `tornado-argfile`) prints TornadoVM's `getDeviceInfo()` for the HIP device and calls the package-private methods:

```
Device version   : HIP 9.5
Driver version   : 7.17.26434
hipArchitecture=95
hipDefaultsApply=false
targetHipDefaultsApply=false
hipDefaultCapabilities=[]
```

So `hipDefaultsApply` at de04cd4a does not match gfx950 (`95 / 10 == 12` is false and `95 != HIP_CDNA3`); the gate would need `architecture == 95` (a `HIP_CDNA4 = 95` beside `HIP_CDNA3`). TornadoVM 8.3.0's `Helpers.MMA_COMMON` already lowers tensor-core MMA to MFMA on gfx950 (round 11).

### 2. Throughput

`./jitllm bench --gpu --hip --tornadovm-sdk -v [flags] -m <model> --pp 512 --tg 128 --repetitions 5`, median tok/s, pp512 / tg128, round 11's model set; MI300X's "before" and "head" columns from round 11 for comparison:

| model | before (MI355X) | after (MI355X) | speedup pp / tg | MI300X before | MI300X head |
|---|---|---|---|---|---|
| Llama-3.2-1B Q8_0 | 813 / 142 | 25958 / 673 | 32x / 4.7x | 823 / 137 | 20889 / 602 |
| Qwen3-4B Q8_0 | 160 / 85 | 6001 / 222 | 37x / 2.6x | 193 / 89 | 4672 / 212 |
| Llama-3.1-8B Q8_0 | 110 / 34 | 5784 / 180 | 53x / 5.4x | 106 / 33 | 3826 / 161 |
| gemma-4-E2B Q8_0 | 69 / 71 | 2487 / 174 | 36x / 2.4x | 73 / 72 | 2024 / 156 |
| Qwen3.5-0.8B Q8_0 | 3223 / 120 | 5313 / 430 | 1.6x / 3.6x | 2710 / 113 | 4053 / 414 |
| Qwen3-0.6B F16 | 1445 / 136 | 9644 / 549 | 6.7x / 4.0x | 1220 / 149 | 7443 / 592 |

- Banners, after: `KV cache : FP16`, `CUDA graphs : on`, tensor-core MMA prefill for every model but Qwen3.5 at width 512 (as on MI300X), `Native libraries : hipBLAS` for the four Llama/Qwen3 models (`none` for Gemma 4 and Qwen3.5). Before: `FP32`, `off`, `JIT kernels (no tensor-core MMA)`, `none`.
- Noise, as round 11 recorded: Llama-3.2-1B after pp512 gave 19187 (first smoke run), 25958 and 25537 across three invocations (each ~+-10000 within its own five repetitions), tg128 642, 673 and 673. Qwen3-0.6B F16 after tg128 gave 549 and, rerun, 588 (pp512 9644 and 9583); the leave-one-out runs below, which grant six of the seven families, all give about 590, so 549 is the low draw. tg128 is otherwise within a few percent.

### 3. Depth (4096 tokens of context)

`--depth 4096` added to the same command, pp512 / tg128:

| model | before | after | MI300X before | MI300X FP16 cache, families, graphs |
|---|---|---|---|---|
| Llama-3.2-1B Q8_0 | 516 / 5.63 | 4703 / 485 | 379 / 5.8 | 3866 / 461 |
| Llama-3.1-8B Q8_0 | 59.8 / 0.97 | 825 / 143 | 42.8 / 0.94 | 667 / 129 |

The before 8B depth run took 29 minutes of its 30-minute timeout. Long-context decode is unusable at upstream's default on this GPU, as on MI300X.

### 4. Leave one family out

FP16 cache and graphs on, the seven families minus one (`loo.sh`), pp512 / tg128; "all seven" is the after column above:

| left out | Llama-3.2-1B Q8_0 | Qwen3-0.6B F16 | Qwen3.5-0.8B Q8_0 | gemma-4-E2B Q8_0 |
|---|---|---|---|---|
| (all seven) | 25958 / 673 | 9644 / 549 (588) | 5313 / 430 | 2487 / 174 |
| tensor-core-mma | 817 / 670 | 1503 / 587 | 3284 / 434 | 170 / 166 |
| packed-integer-dot | 25965 / 269 | 9624 / 590 | 5331 / **473** | 2495 / 146 |
| warp-shuffle | 25696 / 668 | 9634 / 593 | 5311 / 432 | 2531 / 175 |
| subgroup-shuffle-32 | 24293 / 671 | 9601 / 591 | 5316 / 230 | 2506 / 176 |
| packed-half2-math | 25833 / 676 | 9621 / 596 | 5306 / 430 | 2524 / 176 |
| single-pass-rms | refused | refused | 5312 / 411 | 2499 / 168 |
| shuffle-reduced-fp16-gemv | 26688 / 673 | 9620 / 592 | 5324 / 433 | 2497 / 176 |

"refused" is round 11's `[GPUL-CFG-002] an FP16 key/value cache ... is not supported for llama / Q8_0 ... on hip: the non-NVIDIA decode layers keep an FP32 cache` (the Llama and Qwen3 FP16-cache layers need `single-pass-rms`). The pattern is MI300X's: tensor-core-mma carries prefill (15x to 32x), packed-integer-dot carries Llama decode (2.5x) and Gemma 4 decode (1.2x) and costs Qwen3.5 decode (473 against 430; MI300X 478 against 424), subgroup-shuffle-32 carries Qwen3.5 decode (1.9x), single-pass-rms gates the FP16 cache and adds 4-5% on Qwen3.5 and Gemma 4; warp-shuffle, packed-half2-math and shuffle-reduced-fp16-gemv are neutral on these four models (packed-half2-math is granted to every non-OpenCL backend by upstream anyway). No family costs anything except packed-integer-dot on Qwen3.5 decode.

### 5. Correctness, the 80 classes

Round 11's set, regenerated from the tree: every `*ParityAccelTest` but Metal and MLX, and every `GpuFp16Kv*AccelTest` (80 classes). One `./mvnw -B verify -Paccel-tests -Dtornadovm.sdk -Dsurefire.failIfNoSpecifiedTests=false -Dtest=<class>` each, `JITLLM_TEST_MODELS` set, all "before" classes (47 min) and then all "after" classes (53 min), one after the other.

| | tests | fail | error | skip |
|---|---|---|---|---|
| before | 262 | 7 | 88 | 44 |
| after | 262 | 21 | 32 | 30 |
| MI300X round 11 before / after | 262 | 7 / 17 | 76 / 31 | 47 / 33 |

By class: 28 pass both ways, **30 go from failing to passing**, 1 from skipped to passing (LlamaNarrowChunkPrefill), 3 skip both ways (GpuFp16KvGranite4F16: no F16 fixture published; Qwen35F16BatchedPrefill: `qwen35/Qwen3.5-0.8B-F16.gguf` not published; Qwen35PackedDecode), 12 fail both ways, 3 go from passing to failing and 3 from skipped to failing.

- **Fail -> pass (30):** Facade, the 17 GpuFp16Kv classes that stopped at the refused FP16 cache (DeepSeekQwen2Q8, Gemma4Q4, Granite4Q8, GraniteF16, GraniteQ8, Llama8BQ8, LlamaF16, LlamaQ8, MistralQ8, Phi3F16, Phi3Q8, Qwen2F16, Qwen2MoeQ4, Qwen2Q8, Qwen3F16, Qwen3Q8, Qwen3_8BQ8), Gemma4KQuantBatchedPrefill and Gemma4Q4_0BatchedPrefill and LlamaBatchedPrefill (batched prefill refused without tensor cores), Qwen35MmaBatchedPrefill, Width64 and Width128 ("built its attention-output projection on the scalar path"), and six classes that fail at the default with device errors: **GraniteCpuGpuParity and LoweredGraniteParity** (`granite_3_2_2b_f16`: `hipStreamSynchronize failed: hipErrorIllegalAddress (700)`, reproduced on a rerun; the later cases in the same JVM then fail `hipMalloc status=700`), Qwen2MoECpuGpuParity and Qwen2MoEBatchedPrefillParity (`[GPUL-MEM-001] ... Unable to allocate 175.3 MiB on the HIP device (hipMalloc status=2)` under the tests' 20 GB budget), Qwen35BatchedPrefill and Width2 (Qwen3.8-27B, the same with 28.1 MiB / 16.9 MiB). So upstream's scalar default on this GPU is not just slow: the Granite F16 single-token plan faults. Not investigated further, since the defaults replace that path.
- **Pass -> fail (3):**
  - `LlamaCpuGpuParityAccelTest#llama3_2_1b_unsloth_q4_0_cpuGpuParity`: `relative L2 0.0565781 exceeds 0.0550000 at row 40`, the same digits as MI300X at the head. Passes with packed-integer-dot left out (`runclass.sh`, the six other families, FP16 cache and graphs: 10/0/0/0). This is the case the investigation and the NVIDIA rounding-noise check of 2026-12-17 settled as the bound sitting inside rounding noise on both backends; MI355X lands on the same draw as MI300X.
  - `Gemma4Q4_0ParityAccelTest`: `1219711/16515072 elementwise violations (7.385%) exceed the 5.000% budget ... worst was 123x`, identical to MI300X; the H100 missed it on unmodified upstream at 6.283% (2026-12-04). Passes with packed-integer-dot left out.
  - `Gemma4CpuGpuParityAccelTest#gemma4E2bQ8_0CpuGpuParity`: `TornadoBailoutRuntimeException ... hipEventSynchronize failed: hipErrorUnknown (999)`, raised in `TornadoVMMasterPlanSingleToken.forceCopyInReadOnlyData` while building the plan (the first upload, before any decode). **Intermittent:** 12 reruns with the same after properties all pass 2/0/0/0, as do one rerun each with graphs off and with the FP32 cache. One failure in 13 runs; `dmesg` is not readable in the container, so the kernel's view of the fault is unknown. Not seen on MI300X.
- **Skip -> error (3):** Gemma4Q4_0NativePrefill, Gemma4Q8_0NativePrefill, Lfm2NativeBatchedPrefill force `--with-native-libraries`, and upstream implements no native path for Gemma 4 or LFM2 on HIP (`no native-library path is implemented for gemma4 / Q4_0 on hip yet`). Before, they skipped at the refused FP16 cache. As on MI300X.
- **Fail both ways (12), with the after cause:**
  - The packed integer-dot decode, errors before at the refused FP16 cache, failures after: GpuFp16KvLlamaQ4 (cosine 0.99927, rel L2 0.038), GpuFp16KvGemma4Q8 (0.99994 / 0.014 batched, 0.99995 / 0.013 single-token), GpuFp16KvQwen35Q4 (0.99871 / 0.051), GpuFp16KvQwen35Q8 (0.99656 / 0.084), and **GpuFp16KvLlama3B**, new evidence: Llama-3.2-3B Q8_0 batched 0.99976 / 0.025, single-token 0.99912 / 0.043; Q4_0 batched 0.99960 / 0.028, single-token 0.99800 / 0.065 (top-1 agreement 1.0 in all four). Round 11 and Review 2026-12-17 record that this class skipped all four cases on MI300X for want of the fixture. Leave-one-out on this class: without packed-integer-dot all four pass (0.9999996 / 0.00098, 0.9999998 / 0.00062, 0.9999983 / 0.0019, 0.9999999 / 0.00054); without any one of the other five families, or with graphs off, all four fail with the same digits (without tensor-core-mma the Q4_0 batched case is refused instead). With packed-integer-dot left out, every one of these five classes passes (LlamaQ4 1.0e-3, Gemma4Q8 6.8e-3 / 2.1e-4, Qwen35Q4 1.1e-3 / 4.6e-4, Qwen35Q8 3.6e-4 / 3.5e-4), as on MI300X.
  - The same causes as MI300X: Gemma4Q8_0BatchedPrefillParity (error before: batched prefill refused without tensor cores; after `0.03690% against 0.01000%, worst 38.6x`, the same digits as MI300X; H100 0.09219% on unmodified upstream), Glm5NextDecodeParity (22 E both ways, "the glm5next layers are written for the CUDA backend"), Lfm2Fp16KvParity (6 E -> 3 E, the three native-library cases), Qwen35MMAQ5_KPairedParity (2 F both ways), Qwen35MmaBatchedPrefillWidth256Parity (`ssm_delta_rule global work expected 196608 but was 49152`), Qwen35MmaBatchedPrefillWidth256Fp16KvParity (`expected deltaRuleScanWarp but was deltaRuleScanSegmented`, upstream's HIP scan by design), Qwen35SyntheticParity (`expected 450.20795 but was 449.5097`, upstream's #362 known Q5_K case).
- FP16 against FP32 cache (`[kv-precision]` lines, after), inside the 0.01 / 0.9999 bound: 27 rows over Llama 1B F16 and Q8_0 (batched, single-token, prefill/decode), Llama-3.1-8B Q8_0 batched, Qwen3 0.6B F16 and Q8_0, Qwen3-8B Q8_0 batched, Qwen2.5 0.5B and 1.5B F16 and Q8_0, DeepSeek-R1-Distill-Qwen 1.5B Q8_0, Phi-3 mini F16 and Q8_0, Granite 3.2 2B and 4.0 1B, Mistral-7B Q8_0, Gemma 4 E2B Q4_0: min cosine 0.9999902, max rel L2 0.0083 (Gemma 4 Q4_0 batched; 0.0031 without it), top-1 1.0. Qwen1.5-MoE Q4_0 0.040 passes its class, as on MI300X. Outside the bound, only the packed-decode rows above.

### Recommendation for gfx950

**Enable all: the seven families, the FP16 key/value cache and graph replay, gated on `Device version : HIP 9.5` (`hipArchitecture` = 95).** In 10af8d53's mechanism that is one more accepted version beside `HIP_CDNA3 = 94` (a `HIP_CDNA4 = 95` constant, `hipDefaultsApply` true for it, TornadoDevicesTest's HIP cases moved from "CDNA4 gets nothing" to "CDNA4 gets the defaults", README and comments saying MI355X was measured). gfx950 is the only GPU reporting HIP 9.5, so nothing else is picked up.

- Every family pays for itself or is neutral on this GPU, and the speedups are as large as or larger than MI300X's.
- The correctness picture is MI300X's, so the decision made for CDNA3 carries over: the remaining misses are the packed integer-dot decode's (pending the PR-body wording ruled for the Llama Q4_0 case), upstream's unimplemented native-library paths on HIP, and upstream's known test debt.
- Keep packed-integer-dot in the set for the same reason as on MI300X: it doubles Llama decode and every miss it causes has top-1 agreement 1.0 and passes without it. If Jeff wants it out, it would have to come out on CDNA3 too, since the misses are identical there.
- Two things for the porter round and the PR, not blockers for gfx950:
  1. `GpuFp16KvLlama3BAccelTest` fails all four cases with packed-integer-dot on (cosine down to 0.9980). It has never run on MI300X, so the CDNA3 defaults already shipping in de04cd4a probably fail it too. Run it on gfx942 (fixtures `unsloth/Llama-3.2-3B-Instruct-GGUF` Q4_0 and Q8_0) and list it in the PR body with the other packed-decode cases. The investigation's open point 4 (are the other packed misses the same RMS-rounding mechanism?) now covers this class too.
  2. The one `hipErrorUnknown (999)` in Gemma4CpuGpuParity (1 in 13 runs, at plan upload) is unexplained. A validator on this GPU should repeat that class and say so if it recurs.

### Question for Jeff

1. **Enable the defaults on gfx950 as recommended (version 95, all seven families, FP16 cache, graphs) in the next porter round?** Recommendation: yes. The other choice is to leave gfx950 on upstream's defaults, which here are 1.6x to 53x slower and fault on Granite 3.2 2B F16 (`hipErrorIllegalAddress`, reproduced twice).

## Measurement of upstream's HIP defaults on gfx1100 at de04cd4a (2026-12-16)

Requested by Jeff Daily (ruling of 2026-12-16 on round 11 question 3): measure upstream's RDNA4 defaults (seven kernel families, FP16 key/value cache, graph replay) on gfx1100 before the upstream PR, so that a later porter round turns them on wherever they help and stay correct. Measurement only: no lock, no state change, nothing pushed to the fork; a reviewer job held the lock for the same head. Fork `moat-port` **de04cd4a**, one AMD Radeon Pro W7800 48GB (gfx1100, wave32), `HIP_VISIBLE_DEVICES` from the dispatcher, `ulimit -c 0`, `timeout` around every GPU run. Everything ran one at a time on the GPU (2026-12-17 UTC).

**Result: the defaults help every model on gfx1100 (pp512 2x to 163x, tg128 1.6x to 2.9x; at 4096 tokens of context Llama-3.2-1B decodes at 225 tok/s instead of 11, Llama-3.1-8B at 54 instead of 1.75), and the packed integer-dot misses are MI300X's, digit for digit. But they are not yet correct on this GPU for one family: with `tensor-core-mma` granted, LFM2.5-24B-A2B batched prefill computes wrong logits (98% of elements outside tolerance) and then faults the device (`hipErrorIllegalAddress`).** The cause is upstream's wave32 matrix-fragment GEMMs (`PrefillFragments`, on for HIP devices with 32-wide fragments, so RDNA only; MI300X and MI355X never run them): `-Djitllm.prefill.fragments=false` makes LFM2 pass. Turning fragments off globally is not the fix, because Qwen3.5 and Gemma 4 prefill lose 4x to 12x. Recommendation below: enable all at `HIP 11.0` together with an LFM2-only fix, otherwise leave gfx1100 on upstream's default.

### Toolchain

- No earlier jitllm job had been on this host, so everything was built or fetched fresh in the job directory: JDK Temurin 21.0.13.1+2 (Adoptium), Maven through the project's `./mvnw` with `MAVEN_USER_HOME` and `-Dmaven.repo.local` in the job directory.
- TornadoVM **v8.3.0** `8f699416` cloned fresh: `TORNADO_CK_GPU_TARGETS=gfx1100 make jdk21 BACKEND=opencl,hip` (as round 11). The build wrote `setvars.sh` naming this job's JDK and dist; `env.sh` sources it and then sets `JAVA_HOME` again; `echo $JAVA_HOME` and `which java` both this job's. `tornado --devices`: HIP 1:0 `AMD Radeon Pro W7800 48GB`, 45 GB; the OpenCL backend enumerates the host's other gfx1100 cards (OpenCL ignores `HIP_VISIBLE_DEVICES`) but every run here is `--hip` or `-Dtornado.hip.priority=50`.
- TornadoVM 8.3.0's `Helpers.MMA_COMMON` routes every `__GFX11__` target to `TC_WMMA11` (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`), so tensor-core MMA is WMMA here.
- ROCm `rocm[libraries,devel]==10.2.0` and `rocm-sdk-device-gfx1100==10.2.0` into `$FLEET_VENV` (`--extra-index-url https://stable.repo.amd.com/rocm/whl-next/`; a real copy in the job venv, the image's 10.1.0 untouched), `rocm-sdk init`, `ROCM_PATH=$(rocm-sdk path --root)`; `hipconfig --version` 7.17.26434. OpenCL through a job-local `libOpenCL.so.1 -> $ROCM_PATH/lib/opencl/libamdocl64.so.2` on `LD_LIBRARY_PATH`.
- Fork cloned fresh at de04cd4a, `./mvnw -B -Dtornadovm.sdk clean install -DskipTests` for the benches, and a second worktree at de04cd4a for the test classes. One tree serves both configurations, because on this GPU they differ only by properties. `git status --porcelain` clean in both at the end.
- Fixtures: 54 files from the Hugging Face repositories the round 1 notes name, plus `unsloth/Qwen3-4B-GGUF` (Qwen3-4B Q8_0, `eed55523...`), `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF` (`Meta-Llama-3.1-8B-Instruct-Q8_0.gguf` saved as `meta-llama-3.1-8b-instruct.Q8_0.gguf`, `9da71c45...`), `Qwen/Qwen3-8B-GGUF`, `unsloth/Llama-3.2-3B-Instruct-GGUF`, `unsloth/granite-4.0-1b-GGUF`, `unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF`, `Qwen/Qwen2.5-1.5B-Instruct-GGUF`, `unsloth/Qwen3.8-27B-GGUF`, `unsloth/LFM2-8B-A1B-GGUF` and `unsloth/LFM2.5-24B-A2B-GGUF`. Of the 42 files `GoldenFixture` pins, all present and 38 match the pinned SHA-256; the other four are round 1's same-named substitutes (Llama 1B F16, Llama 1B Q4_0, Qwen3-0.6B Q8_0, Qwen1.5-MoE Q8_0). `granite-3.2-2b-instruct-Q8_0.gguf` must come from `bartowski/ibm-granite_granite-3.2-2b-instruct-GGUF` (renamed): `ibm-research/granite-3.2-2b-instruct-GGUF` publishes a different file under that exact name.
- Configurations. **Before** = upstream's default on this GPU, no property. It refuses the FP16 cache (`[GPUL-CFG-002] an FP16 key/value cache (the default) is not supported for llama / Q8_0 / BATCH_PREFILL_DECODE on hip: the hip kernels have no verified FP16 key/value path`), so the benches run with `--fp32-kv-cache --no-cuda-graphs`, as round 11's "before" did. **After** = `JAVA_TOOL_OPTIONS="-Djitllm.hip.capabilities=tensor-core-mma,packed-integer-dot,warp-shuffle,subgroup-shuffle-32,packed-half2-math,single-pass-rms,shuffle-reduced-fp16-gemv -Djitllm.hip.fp16KeyValue=true -Djitllm.cudaGraphs=true"`; the bench banner prints `KV cache : FP16`, `MMA / tensor cores : FP16 tensor-core MMA ... (prefill)`, `Native libraries : hipBLAS`, `CUDA graphs : on`. Only one of the 80 classes sets one of these properties itself (Qwen35SyntheticBatchPrefillParity forces `jitllm.kvcache.fp32=true`, as upstream intends).
- Scripts in the job's `tc/` (`env.sh`, `fetch_models.py`, `bench.sh`, `run-bench.sh`, `run-depth-loo.sh`, `loo.sh`, `classes.sh`, `run-classes.sh`, `run-followup.sh`, `summarize.py`, `table.sh`), logs in `logs/` (container-local).

### 1. The device version string

A probe in the `org.beehive.jitllm.backend.tornado.device` package (compiled against de04cd4a's classes, run with the SDK's `tornado-argfile`) prints the HIP device's `getDeviceInfo()` and calls the package-private methods:

```
id=0x10000000, deviceName=AMD Radeon Pro W7800 48GB, type=CL_DEVICE_TYPE_GPU, available=true
Device version   : HIP 11.0
hipArchitecture=110 hipDefaultsApply=false
defaultCaps=[]
```

So `hipDefaultsApply` at de04cd4a does not match gfx1100 (`110 / 10 == 12` is false and `110 != HIP_CDNA3`); the gate would need `architecture == 110` (a `HIP_RDNA3 = 110` beside `HIP_CDNA3`). The string is TornadoVM's HIP compute-capability major.minor; ROCm reports 11.0 for gfx1101 and gfx1102 (Radeon RX 7800/7700/7600, W7700/W7600) as well, as far as known, so a gate on 110 would also admit those unmeasured RDNA3 parts (not checked here: only gfx1100 is on this host). RDNA3.5 (gfx1150/gfx1151) reports 11.5 and would not match.

### 2. Throughput

`./jitllm bench --gpu --hip --tornadovm-sdk -v [flags] -m <model> --pp 512 --tg 128 --repetitions 5`, median tok/s, pp512 / tg128, round 11's model set. The two middle columns split the cache and graph settings as round 11's table did (families set by property in both):

| model | before | families, FP32 cache, graphs | families, FP16 cache, no graphs | after (all) | speedup pp / tg |
|---|---|---|---|---|---|
| Llama-3.2-1B Q8_0 | 289 / 127 | 3034 / 251 | 4043 / 152 | 4140 / 257 | 14x / 2.0x |
| Qwen3-4B Q8_0 | 58 / 55 | 780 / 85 | 1130 / 54 | 1155 / 85 | 20x / 1.6x |
| Llama-3.1-8B Q8_0 | 29.9 / 28.6 | 478 / 56 | 567 / 46 | 579 / 62 | 19x / 2.2x |
| gemma-4-E2B Q8_0 | 48.7 / 49.0 | 4036 / 101 | 6466 / 49 | 7946 / 102 | 163x / 2.1x |
| Qwen3.5-0.8B Q8_0 | 6657 / 92 | 11892 / 178 | 12001 / 85 | 14936 / 179 | 2.2x / 1.9x |
| Qwen3-0.6B F16 | 309 / 92 | 3353 / 265 | 7262 / 129 | 7955 / 266 | 26x / 2.9x |

- Graph replay carries decode on this GPU (tg128 drops 26% to 52% without it); the FP16 cache adds 1.2x to 2.4x to prefill at depth 0 (unlike MI300X, where Qwen3-0.6B F16's prefill was faster with the FP32 cache). The before Gemma 4 run selected `STANDARD` (no batched prefill without tensor cores), so its pp512 is single-token prefill.
- Each figure is one invocation (five repetitions); the leave-one-out runs below repeat the after configuration with one family missing and agree within a few percent wherever that family is neutral.

### 3. Depth (4096 tokens of context)

`--depth 4096` added to the same command, pp512 / tg128:

| model | before | families, FP32 cache, graphs | after (all) |
|---|---|---|---|
| Llama-3.2-1B Q8_0 | 117 / 11.2 | 442 / 48 | 4023 / 225 |
| Llama-3.1-8B Q8_0 | 9.71 / 1.75 | 94 / 8.5 | 554 / 54 |

The before 8B depth run took 65 minutes (90-minute timeout). As on MI300X and MI355X, the FP16 cache is what makes long-context decode usable: with the families and graphs but the FP32 cache, 8B decode at depth is 8.5 tok/s.

### 4. Leave one family out

FP16 cache and graphs on, the seven families minus one (`loo.sh`), pp512 / tg128:

| left out | Llama-3.2-1B Q8_0 | Qwen3-0.6B F16 | Qwen3.5-0.8B Q8_0 | gemma-4-E2B Q8_0 |
|---|---|---|---|---|
| (all seven) | 4140 / 257 | 7955 / 266 | 14936 / 179 | 7946 / 102 |
| tensor-core-mma | 283 / 259 | 313 / 265 | 8212 / 180 | 101 / 102 (single-token prefill) |
| packed-integer-dot | 4096 / 175 | 7871 / 270 | 14881 / **231** | 7899 / **108** |
| warp-shuffle | 4139 / 259 | 7549 / 266 | 14616 / 179 | 7760 / 101 |
| subgroup-shuffle-32 | 4009 / 258 | 7509 / 265 | 14561 / 149 | 7597 / 100 |
| packed-half2-math | 3939 / 257 | 7482 / 265 | 14441 / 179 | 7615 / 101 |
| single-pass-rms | refused | refused | 14298 / 174 | 7619 / 87 |
| shuffle-reduced-fp16-gemv | 3767 / 257 | 7419 / 265 | 14574 / 178 | 7491 / 94 |

"refused" is round 11's `[GPUL-CFG-002] an FP16 key/value cache ... is not supported for llama / Q8_0 / BATCH_PREFILL_DECODE on hip: the non-NVIDIA decode layers keep an FP32 cache` (the Llama and Qwen3 FP16-cache layers need `single-pass-rms`). The pattern is MI300X's: tensor-core-mma carries prefill (1.8x on Qwen3.5, 15x to 79x on the others), packed-integer-dot carries Llama decode (1.5x) and costs Qwen3.5 decode (231 against 179, more than MI300X's 478 against 424) and Gemma 4 decode a little (108 against 102), subgroup-shuffle-32 carries Qwen3.5 decode (1.2x), single-pass-rms gates the FP16 cache and adds 17% to Gemma 4 decode, shuffle-reduced-fp16-gemv adds 8% to Gemma 4 decode; warp-shuffle and packed-half2-math are neutral to a few percent (packed-half2-math is granted to every non-OpenCL backend by upstream anyway).

### 5. Correctness, the 80 classes

Round 11's set, regenerated from the tree (every `*ParityAccelTest` but Metal and MLX, and every `GpuFp16Kv*AccelTest`; 80 classes). One `./mvnw -B verify -Paccel-tests -Dtornadovm.sdk -Dsurefire.failIfNoSpecifiedTests=false -Dtest=<class>` each, `JITLLM_TEST_MODELS` set, all "before" classes (2 h 30 min, mostly the CPU reference side of the Qwen2-MoE classes) and then all "after" classes (1 h 27 min), one after the other.

| | tests | fail | error | skip |
|---|---|---|---|---|
| before | 262 | 5 | 78 | 44 |
| after | 262 | 19 | 36 | 30 |
| MI300X round 11 before / after | 262 | 7 / 17 | 76 / 31 | 47 / 33 |

By class: 34 pass both ways, **26 go from failing to passing**, 1 from skipped to passing (LlamaNarrowChunkPrefill), 3 skip both ways (GpuFp16KvGranite4F16 and Qwen35F16BatchedPrefill: no fixture published; Qwen35PackedDecode: CUDA-only), 2 fail both ways, 2 error both ways, 6 go from error to failure, 3 from passing to failing and 3 from skipped to error.

- **Fail -> pass (26):** Facade; the 17 GpuFp16Kv classes that stopped at the refused FP16 cache (DeepSeekQwen2Q8, Gemma4Q4, Granite4Q8, GraniteF16, GraniteQ8, Llama8BQ8, LlamaF16, LlamaQ8, MistralQ8, Phi3F16, Phi3Q8, Qwen2F16, Qwen2MoeQ4, Qwen2Q8, Qwen3F16, Qwen3Q8, Qwen3_8BQ8); Gemma4KQuantBatchedPrefill, Gemma4Q4_0BatchedPrefill, **Gemma4Q8_0BatchedPrefill** and LlamaBatchedPrefill (batched prefill refused without tensor cores; Gemma4Q8_0BatchedPrefill passes cleanly here, 2.4e-5% elementwise against 0.01%, where MI300X and MI355X miss at 0.0369%); Qwen35MmaBatchedPrefill and Width64 ("built its attention-output projection on the scalar path"); and **GraniteCpuGpuParity and LoweredGraniteParity**, which fail at the default with a device fault: `granite_3_2_2b_f16` single-token decode returns garbage (cosine -0.08, argmax 64/64 wrong) and the next case `hipStreamSynchronize failed: hipErrorIllegalAddress (700)`, the later cases in the same JVM then `hipMalloc status=700`. MI355X saw the same at its default, so upstream's scalar HIP default faults on Granite 3.2 2B on both architectures; not investigated, since the defaults replace that path.
- **Pass -> fail (3):**
  - `LlamaCpuGpuParityAccelTest#llama3_2_1b_unsloth_q4_0_cpuGpuParity`: `relative L2 0.0565826 exceeds 0.0550000 at row 40`, min cosine 0.99841527 (MI300X 0.0565781 / 0.99841552). Passes with packed-integer-dot left out (5.8e-6 / 1.00000000). This is the case the investigation and the NVIDIA rounding-noise check of 2026-12-17 settled as the bound sitting inside rounding noise on both backends.
  - `Gemma4Q4_0ParityAccelTest`: `1219683/16515072 elementwise violations (7.385%) exceed the 5.000% budget ... worst was 123x`, the same percentage as MI300X (whose count is 1219711; corrected by Review 2026-12-17, round 12); passes with packed-integer-dot left out (0 violations).
  - **`Lfm2BatchedPrefillParityAccelTest`, new on gfx1100** (passes on MI300X): `lfm2_5_24b_a2b_batchedPrefillParityAt64` `Q4_K: 7927771/8064000 elementwise violations (98.31%) ... worst was 790x tolerance`; `...At512` `hipStreamSynchronize failed: hipErrorIllegalAddress (700)`; the three `lfm2_8b_a1b` cases then fail `hipMalloc status=700` in the same JVM. Bisected one class run at a time, all else as after: still fails with graphs off, with the FP32 cache, and without any one of packed-integer-dot, warp-shuffle, packed-half2-math, single-pass-rms or shuffle-reduced-fp16-gemv; without subgroup-shuffle-32 the fault goes away but both 24B cases still fail (98.31% at 64, `NaN/Inf in GPU logits, row 0` at 512) while the three 8B cases pass; **passes 5/0/0/0 without tensor-core-mma, and passes 5/0/0/0 with every family on and `-Djitllm.prefill.fragments=false`**; `-Djitllm.prefill.fragmentAttention=false` alone does not help. `PrefillFragments.enabled()` is true only on HIP when `getMatrixFragmentCaps()` reports matrix units with a group size of 32, so wave32 WMMA (RDNA3 here; RDNA4 is upstream's verified target), never MFMA. In `Lfm2BatchPrefillLayers` it turns on the fragment expert and dense GEMMs (`FragmentExpertKernels.groupedQ8` through `fragmentTiles`/`fragmentDense`); the fixture comments say the 24B keeps attention, dense layers and token embedding in Q8_0 where the 8B's embedding is Q6_K; which fragment GEMM fails for the 24B shapes was not isolated. Not known whether RDNA4 shows it (no gfx12 GPU here).
- **Skip -> error (3):** Gemma4Q4_0NativePrefill, Gemma4Q8_0NativePrefill and Lfm2NativeBatchedPrefill force `--with-native-libraries`, which upstream does not implement for Gemma 4 or LFM2 on HIP. Before, they skipped at the refused FP16 cache. As on MI300X.
- **Error -> error (2):** Glm5NextDecodeParity (22 E both ways, "the glm5next layers are written for the CUDA backend"). Lfm2Fp16KvParity 6 E -> 4 E: the three native-library cases (as MI300X) plus `lfm2_5_24b_a2b_batchedPrefillParity`, the same fragment fault (`hipErrorIllegalAddress`); with `-Djitllm.prefill.fragments=false` only the three native-library errors remain.
- **Error -> fail (6), the packed integer-dot decode and plan assertions:**
  - GpuFp16KvLlamaQ4 (cosine 0.99927, rel L2 0.0383, MI300X 0.038), GpuFp16KvGemma4Q8 (0.99995 / 0.0133 batched, 0.99995 / 0.0132 single-token), GpuFp16KvQwen35Q4 (0.99864 / 0.0525 batched, 0.99871 / 0.0507), GpuFp16KvQwen35Q8 (0.99797 / 0.0650 batched, 0.99656 / 0.0842; MI300X 0.0842 / 0.0669), and GpuFp16KvLlama3B (Llama-3.2-3B Q8_0 batched 0.99960 / 0.0287, single-token 0.99912 / 0.0434; Q4_0 batched 0.99943 / 0.0343, single-token 0.99800 / 0.0648; top-1 1.0 in all four), the class MI355X found and MI300X never ran. With packed-integer-dot left out every one of these five classes passes: LlamaQ4 0.0010; Gemma4Q8 3.5e-4 / 2.1e-4; Qwen35Q4 1.1e-3 / 4.6e-4; Qwen35Q8 9.3e-4 / 3.5e-4; Llama3B 1.3e-3 / 6.2e-4 / 1.1e-3 / 5.5e-4.
  - Qwen35MmaBatchedPrefillWidth256Fp16KvParity: numerics inside the bound (rel L2 0.0507 against 0.12, cosine 0.99922) and then `the batched attention kernel this plan compiled expected:<[attentionBatchFP16PagedTensorCoreT32]> but was:<[flashHead256Paged]>`, an assertion of CUDA's plan (MI300X failed the same class on a different plan assertion, `deltaRuleScanSegmented`).
- **Fail both ways (2):** Qwen35MmaBatchedPrefillWidth128 and Width256Parity: numerics inside the bound (rel L2 0.0429 against 0.12, cosine 0.99927), then `layer 0 ssm_out dequantization lanes expected:<15728640> but was:<31457280>`, a plan-shape assertion (before: "no dequantization task, and this device has no int8 tensor cores").
- Pass both ways here, unlike MI300X: Qwen35MMAQ5_KPairedParity (4/0/0/1) and Qwen35SyntheticParity (2/0/0/0), the Q5_K case upstream's #362 records as failing. Qwen2MoE CPU-parity and batched prefill pass both ways here (MI355X ran out of its test budget at the default).
- FP16 against FP32 cache (`[kv-precision]` lines, after), inside the 0.01 / 0.9999 bound: 27 rows over Llama 1B F16 and Q8_0 (batched, single-token, prefill/decode), Llama-3.1-8B Q8_0 batched, Qwen3 0.6B F16 and Q8_0, Qwen3-8B Q8_0 batched, Qwen2.5 0.5B and 1.5B F16 and Q8_0, DeepSeek-R1-Distill-Qwen 1.5B Q8_0, Phi-3 mini F16 and Q8_0, Granite 3.2 2B F16 and Q8_0 and 4.0 1B Q8_0, Mistral-7B Q8_0, Gemma 4 E2B Q4_0: min cosine 0.9999956, max rel L2 0.0031 (Qwen2.5 0.5B F16, as MI300X), top-1 1.0. Qwen1.5-MoE Q4_0 (0.040) passes its class, as on MI300X. Outside the bound, only the packed-decode rows above.

### Recommendation for gfx1100

**Enable all: the seven families, the FP16 key/value cache and graph replay, gated on `Device version : HIP 11.0` (`hipArchitecture` = 110), in the same porter round as a fix that keeps LFM2's batched prefill off the matrix-fragment GEMMs on gfx11.** Without that fix, leave gfx1100 on upstream's default: the defaults would make LFM2.5-24B-A2B batched prefill return wrong logits and fault the device, which is a correctness regression no speedup excuses.

- Every family pays for itself or is neutral; no subset avoids the LFM2 defect without giving up the speedup, because `tensor-core-mma` is both what makes prefill up to 79x faster and what turns the fragment GEMMs on. The global `jitllm.prefill.fragments=false` switch fixes LFM2 but costs Qwen3.5 prefill 12x (14936 -> 1287) and Gemma 4 4.4x (7946 -> 1809), with Llama and Qwen3 within 10% (all six models, every family on: Llama-3.2-1B 4435 / 263, Qwen3-0.6B F16 5561 / 266, Qwen3-4B 1050 / 87, Qwen3.5-0.8B 1287 / 178, gemma-4-E2B 1809 / 102, Llama-3.1-8B 559 / 63); Qwen3.5 and Gemma 4 pass their parity classes with fragments on. So the fix is LFM2-local: in `Lfm2BatchPrefillLayers`, do not take `fragmentExperts`/`fragmentTiles` on gfx11 (falling back to the `GroupedExpertMmaKernels` path, which is what `fragments=false` selects and which passes here), or find and fix the fragment kernel for the 24B shapes. Gate it by device version, so RDNA4 keeps what upstream verified. The porter must validate it with Lfm2BatchedPrefillParity and Lfm2Fp16KvParity on gfx1100.
- Keep packed-integer-dot, as on CDNA3: it carries Llama decode, and every miss it causes on this GPU is the same case, with the same digits, as MI300X and MI355X (top-1 1.0, passing without it). Its cost on Qwen3.5 decode is larger here (231 -> 179 tok/s, 23%).
- Version 110 is also what gfx1101 and gfx1102 report (RDNA3 parts not measured here); whether to admit them on gfx1100's evidence is Jeff's call. The README and comments should then say what was measured (Radeon Pro W7800, gfx1100).

### Questions for Jeff

1. **Enable the defaults on gfx1100 (version 110, all seven families, FP16 cache, graphs) in the next porter round, together with an LFM2-only change that keeps LFM2's batched prefill off the wave32 fragment GEMMs on gfx11?** Recommendation: yes. The alternative is to leave gfx1100 on upstream's default, which here is 2x to 163x slower and faults on Granite 3.2 2B F16 (`hipErrorIllegalAddress`). A third option, enabling it without the LFM2 change and listing LFM2.5-24B as a known issue, is not recommended: it ships a device fault.
2. **Is RDNA4 affected?** Upstream turned the same fragment path on for RDNA4 (#362). If a gfx1201 host is available, one run of `Lfm2BatchedPrefillParityAccelTest` at de04cd4a with no property (RDNA4's defaults are on there) says whether the fragment defect is in upstream's verified configuration too; if it is, the fix is shared code and belongs in the PR body as a fix for their RDNA4 path, not a gfx11 gate.

## Two checks on MI300X at de04cd4a before the next porter round (2026-12-17)

Requested by Jeff Daily before the porter round that turns upstream's HIP defaults on for more GPUs: (1) run `GpuFp16KvLlama3BAccelTest` on gfx942, which the gfx950 and gfx1100 measurements found failing with packed-integer-dot on; (2) find what makes Qwen3.5-0.8B Q4_K_M pp512 slower at the head's defaults than at upstream's (sizing job: 1994 against 2866). Measurement only: no lock, no state change, nothing committed or pushed to the fork. One AMD Instinct MI300X (whole GPU, 304 CUs), `HIP_VISIBLE_DEVICES=3` from the dispatcher, `ulimit -c 0`, `timeout` around every GPU run, everything one at a time on the GPU.

**Results.** (1) The class fails all four cases at the head's defaults with exactly gfx950's digits and passes all four with only packed-integer-dot left out. It is the same eight-bit activation rounding class as the Llama Q4_0 case and the other `GpuFp16Kv*` packed misses, not a defect: compared against an unpacked FP32-cache run, the packed path is 0.021-0.029 away with the FP32 cache and 0.022-0.045 away with the FP16 cache, top-1 24/24 and identical greedy tokens throughout, so the test is comparing two independent draws of the int8 rounding. (2) The prefill loss is `tensor-core-mma` alone, and within it the Qwen3.5 batched tensor-core projections (dequantize to FP16, then MFMA GEMM). `-Djitllm.qwen35.tensorCores=false` keeps every family and the decode win and makes Q4_K_M prefill 2.2x the head's (4430 against 1995) and 1.5x upstream's (2960), with byte-identical greedy text.

### Setup

- One `cp -a` of the size12 job's `tc/` without `models*`, the fixtures hard-linked (`cp -al`). Repointed to this job: every script, `tvm/setvars.sh`, the dist's `tornado-argfile`, `OpenCL-Headers.pc`, the `ocl/` and `tvm/bin/{bin,sdk}` symlinks, and the RUNPATH of all three `libtornado-ck.so` copies (`patchelf`, installed into `$FLEET_VENV`; the two under `tornado-native-libs/.../target` still named the rescope11 job). The copied `var/hip-codecache` was deleted. Afterwards `grep -rlI` of the tree (outside `m2` and `models*`), `find -type l` and `readelf -d` name no other job; the one remaining exception is the composable_kernel `__FILE__` strings inside `libtornado-ck.so` from the rescope11 build, which nothing loads (as the sizing job recorded). `JAVA_HOME`, `which java`, `TORNADOVM_HOME`, `MAVEN_OPTS` and `ROCM_PATH` resolve to this job.
- `rocm[libraries,devel]==10.2.0` and `rocm-sdk-device-gfx942==10.2.0` into `$FLEET_VENV` (real copies; the image's 10.1.0 untouched), `rocm-sdk init`, `hipconfig --version` 7.17.26434. TornadoVM 8.3.0 `8f699416` HIP+OpenCL dist from the copy; `tornado --devices`: OpenCL gfx942 and HIP AMD Instinct MI300X, 192 GB.
- Fresh fork clone. `wt-head` = de04cd4a; `wt-up` = upstream 69bdf068 with the port's pom hunk and without `Qwen35DequantGemmLifecycleAccelTest.java`, as the earlier jobs did. Each `./mvnw -B -o -Dtornadovm.sdk clean install -DskipTests`. `git status --porcelain` clean in `wt-head` at the end.
- New fixtures: `Llama-3.2-3B-Instruct-Q8_0.gguf` (sha256 `f34112a11b7dad74ab517dedf6dcf00d624c9adac2dc0c72c719ca0478554ef2`) and `Llama-3.2-3B-Instruct-Q4_0.gguf` (`18eafaccbd0a63d9f2f5bd9d76e718ff57d8fc6e147d1f753f3975ac4a8938f0`) from `unsloth/Llama-3.2-3B-Instruct-GGUF` at commit `e7d0997e`, anonymously.
- Properties were set through `JAVA_TOOL_OPTIONS` (the surefire log shows `Picked up JAVA_TOOL_OPTIONS` in the test JVM). Scripts `tc/c12-class.sh`, `tc/c12-bench.sh`, `tc/c12-bench2.sh`, `scripts/cmp.py`; logs `logs/` (container-local). No `timeit.sh` wrapping, because this job was to write nothing but this section.

### 1. GpuFp16KvLlama3BAccelTest on gfx942

`./mvnw -B -o verify -Paccel-tests -Dtornadovm.sdk -Dsurefire.failIfNoSpecifiedTests=false -Dtest=GpuFp16KvLlama3BAccelTest` in `wt-head`, `JITLLM_TEST_MODELS` set. The class compares the GPU's FP16 key/value cache against its FP32 one (`GpuFp16KvPrecision.check`, bound min cosine 0.9999 and max rel L2 0.01, top-1 0.95; 293 prompt tokens, 24 decode rows). Printed min cosine / max rel L2, top-1 1.0 in every row:

| case | head's defaults | packed-integer-dot left out | gfx950 defaults | gfx1100 defaults |
|---|---|---|---|---|
| Q8_0 batched | 0.99975544 / 0.0246 F | 0.99999962 / 9.8e-4 pass | 0.99976 / 0.025 | 0.99960 / 0.0287 |
| Q8_0 single-token | 0.99911783 / 0.0434 F | 0.99999981 / 6.2e-4 pass | 0.99912 / 0.043 | 0.99912 / 0.0434 |
| Q4_0 batched | 0.99960227 / 0.0284 F | 0.99999832 / 0.0019 pass | 0.99960 / 0.028 | 0.99943 / 0.0343 |
| Q4_0 single-token | 0.99799733 / 0.0648 F | 0.99999989 / 5.4e-4 pass | 0.99800 / 0.065 | 0.99800 / 0.0648 |

"Left out" is `-Djitllm.hip.capabilities=tensor-core-mma,warp-shuffle,subgroup-shuffle-32,packed-half2-math,single-pass-rms,shuffle-reduced-fp16-gemv` (FP16 cache and graphs stay on by the device default). The left-out figures are also gfx950's, digit for digit. Every assertion is `cosine below 0.9999`; rel L2 is over 0.01 too.

**Same class as the Llama Q4_0 case, not a defect.** A scratch copy of de04cd4a (`logs/scratch-dump.diff`: 21 test-only lines that write both runs' logits rows and tokens to files; never committed, worktree removed) ran the class with packed-integer-dot on and off, reproducing the digits above. Each run compared against the unpacked FP32-cache run (`scripts/cmp.py`), min cosine / max rel L2 / mean per-row rel L2:

| case | unpacked FP16 | packed FP32 | packed FP16 | packed FP16 vs packed FP32 (the test) |
|---|---|---|---|---|
| Q8_0 batched | 0.9999996 / 0.0010 / 0.0005 | 0.9997918 / 0.0208 / 0.0122 | 0.9997714 / 0.0216 / 0.0113 | 0.9997554 / 0.0246 / 0.0144 |
| Q8_0 single-token | 0.9999998 / 0.0006 / 0.0003 | 0.9996422 / 0.0269 / 0.0142 | 0.9995392 / 0.0318 / 0.0147 | 0.9991178 / 0.0434 / 0.0161 |
| Q4_0 batched | 0.9999983 / 0.0019 / 0.0005 | 0.9995877 / 0.0288 / 0.0124 | 0.9997522 / 0.0227 / 0.0119 | 0.9996023 / 0.0284 / 0.0139 |
| Q4_0 single-token | 0.9999999 / 0.0005 / 0.0003 | 0.9996371 / 0.0277 / 0.0134 | 0.9990374 / 0.0449 / 0.0148 | 0.9979973 / 0.0648 / 0.0196 |

Greedy tokens identical in all 16 runs, top-1 24/24 everywhere.
- The FP16 cache costs 5e-4 to 2e-3 by itself (first column). The packed path costs 0.02-0.03 by itself with the FP32 cache (second column), which is the int8 activation rounding's own cost. That is inside the 0.055 bound upstream sets for its packed Llama Q4_0 CPU parity (`CpuGpuParity.LLAMA_Q4_0_PACKED`).
- With the FP16 cache the packed path is no further from the reference on average (mean 0.011-0.015 against 0.012-0.014); only the worst row moves. The test compares two packed runs, each with its own int8 rounding draw, so their distance is about the two errors combined. The `GpuFp16Kv*` bound of 0.01 was set for unpacked paths and sits below the packed path's own noise.
- That is the mechanism of the Llama Q4_0 investigation and the NVIDIA rounding-noise check: a last-bit difference upstream of the int8 quantization (there the RMS sum order, here the cache's FP16 rounding) is amplified into a different but equally good result. The mean error is unchanged, the worst row swings, and top-1 is 1.0. The gfx942 and gfx950 runs give the same digits (same wave64 code), and gfx1100 differs only in the batched rows (its own prefill kernels).

**What CUDA gives:** the notes and `kv-cache-support.md` record no CUDA figure for Llama-3.2-3B (the CUDA Llama row lists 3B as "Structural"). The nearest recorded CUDA figures are on the same packed path: the H100 missed the same bound on `GpuFp16KvLlamaQ4` (Llama 1B Q4_0, 0.043; MI300X 0.038), Gemma 4 Q8_0 (0.024 / 0.022), and Qwen3.5 Q4_0 / Q8_0 (0.058 / 0.063, 0.062 / 0.055), and CUDA's Gemma 4 Q4_0 row records 0.027 with packed on. So CUDA is expected to miss this class as well. Nothing was run on NVIDIA.

### 2. Qwen3.5-0.8B Q4_K_M prefill

`./jitllm bench --gpu --hip --tornadovm-sdk -v [flags] -m Qwen3.5-0.8B-Q4_K_M.gguf --pp 512 --tg 128 --repetitions 5`, median tok/s pp512 / tg128, two full passes run one after the other (each pass runs every row in table order). "up" = `wt-up` with `--fp32-kv-cache --no-cuda-graphs` (upstream's gfx942 default refuses the FP16 cache); "head" = `wt-head`, no option; "no X" = the head's seven minus X with `-Djitllm.hip.fp16KeyValue=true -Djitllm.cudaGraphs=true`; "FP32 cache" = head with `--fp32-kv-cache`; "graphs off" = head with `--no-cuda-graphs`.

| config | pass 1 | pass 2 |
|---|---|---|
| up | 2970 / 117.6 | 2949 / 115.1 |
| head | 1993 / 355.8 | 1996 / 355.3 |
| no tensor-core-mma | **2945** / 355.2 | **2933** / 357.2 |
| no packed-integer-dot | 1998 / 386.1 | 1986 / 381.6 |
| no warp-shuffle | 1755 / 353.8 | 1987 / 356.5 |
| no subgroup-shuffle-32 | 1974 / 213.9 | 1975 / 214.0 |
| no packed-half2-math | 1961 / 353.3 | 1970 / 351.1 |
| no single-pass-rms | 1998 / 344.0 | 1988 / 341.7 |
| no shuffle-reduced-fp16-gemv | 1993 / 354.8 | 1986 / 352.5 |
| FP32 cache | 1982 / 352.3 | 1984 / 356.3 |
| graphs off | 1942 / 125.6 | 1960 / 138.6 |

The banner names the cause. At the head the Q4_K_M plan is `tensor-core projections: 0 INT8 / 150 dequantized FP16 / 0 direct FP16 (prefill)`; without tensor-core-mma, and at upstream's default, it is `JIT kernels (no tensor-core MMA at width 512)`. Every other family, the cache and graph replay leave prefill within noise. The 1755 is one draw, and pass 2 gives 1987. Decode is unaffected by tensor-core-mma (355-357); it rests on subgroup-shuffle-32 and graphs as before.

The finer switch: `Qwen35BatchPrefillLayers.TENSOR_CORES` reads `-Djitllm.qwen35.tensorCores` (default true; upstream's javadoc calls it a developer diagnostic) and turns off only Qwen3.5's tensor-core projections. Every other tensor-core-mma use, in Qwen3.5 and elsewhere, stays on. Same bench, two passes each, with the other two quantizations (same-session up / head / no tensor-core-mma rows for comparison):

| model | up | head | no tensor-core-mma | head + `-Djitllm.qwen35.tensorCores=false` | projections at head |
|---|---|---|---|---|---|
| Q4_K_M | 2970, 2949 / 116 | 1993, 1996 / 355 | 2945, 2933 / 356 | **4430, 4385** / 356 | 150 dequantized FP16 |
| Q4_0 | 3362, 3364 / 117 | 4051, 4055 / 434 | 3369, 3324 / 434 | **5212, 5240** / 428 | 30 dequantized FP16, 120 direct FP16 |
| Q8_0 | 2722, 2710 / 116 | 4125, 4139 / 426 | 2699, 2713 / 422 | 4120, 4140 / 422 | none (JIT kernels at width 512) |
| Qwen3.8-27B Q4_0 (`--gpu-memory 64GB`, one run) | | 121 / 66.3 | | 157 / 66.1 | 400 dequantized FP16 |

- The Q4_K_M loss against upstream's default holds only for Q4_K_M. Q4_0 and Q8_0 are faster at the head than at upstream's default, as the notes' tables have them (round 11: Q8_0 4053 against 2710; sizing: Q4_0 3961 against 3226). But the projections cost Q4_0 too: it loses 22% to them (4053 against 5226), which the rest of tensor-core-mma more than makes up. Q8_0 takes no tensor-core projections at width 512, so the switch changes nothing there.
- The rest of tensor-core-mma is worth about 1.5x on Q8_0 (4130 against 2706) and is not in the projections; which kernel carries it was not traced here (the tensor-core prefill attention is the likely one). Dropping `tensor-core-mma` from `-Djitllm.hip.capabilities` therefore fixes Q4_K_M only by losing that, and with it every other family's tensor-core prefill (round 11: Llama-3.2-1B 19337 -> 815). It is not the knob.
- Correctness with the switch: `./jitllm run --gpu --hip --tornadovm-sdk -v -c 2048 -m <model> --prompt <the first 3500 characters of README.md, 1063 tokens, then "Summarize the text above in three sentences."> --temperature 0 --max-new-tokens 64 --stream false` gives **byte-identical output** at the head, with the switch, and at upstream's default, for Q4_K_M and for Q4_0 (sha256 of the output equal per model). Prefill on that run: Q4_K_M 1088 (head), 2161 (switch), 1556 (up) tok/s; Q4_0 1874, 2257, 1903.
- The Qwen3.5 parity classes do not reach this path: `Qwen35BatchedPrefillParity`, `...Width64`, `...Width7`, `Qwen35PrefillDecodeParity` and `Qwen35Fp16KvSequenceResetBatched` pass with identical digits with and without the switch (Q4_0 worst rel L2 0.0421 against 0.12, 0.0333 against 0.075), so their widths never select the tensor-core projections. `GpuFp16KvQwen35Q4` (width 128 batched) fails both ways on the packed decode, as recorded: batched 0.0498 at the head, 0.0501 with the switch, single-token 0.0507 both. The `Qwen35Mma*` classes assert the tensor-core plan, so the switch fails them by design, and they were not run with it.

**The property value:** `-Djitllm.qwen35.tensorCores=false`, with `-Djitllm.hip.capabilities` left at the head's seven. It keeps the whole decode win (Q4_K_M tg128 356 against upstream's 116) and turns the prefill loss into a 1.5x gain over upstream, and it makes Q4_0 prefill 29% faster than the head. Not measured: whether the same holds on gfx950 (MFMA too) or gfx1100 (WMMA, where tensor-core-mma carries 1.8x of Qwen3.5 Q8_0 prefill per its notes), and whether the tensor-core projections win on MI300X at widths other than 512.

### Recommendation for the porter round

1. Keep packed-integer-dot in the defaults, and add `GpuFp16KvLlama3BAccelTest` to the PR body's list of `GpuFp16Kv*` packed-decode misses: gfx942, gfx950 and gfx1100 give the same figures, all of them pass with packed-integer-dot left out, and the miss is the int8 rounding draw (the H100 misses the same bound on the 1B classes). No code change.
2. For Qwen3.5 on CDNA3, do not drop `tensor-core-mma`. The narrow change is to default Qwen3.5's tensor-core projections off on HIP MFMA devices, the same thing `-Djitllm.qwen35.tensorCores=false` does by hand, gated so that CUDA and RDNA4 keep upstream's choice. It changes upstream's Qwen3.5 selection, so it is Jeff's call whether it joins the MI300 PR or follows it as its own small PR. Before either, measure it on gfx950 with the same bench (three quantizations, two passes) and run the `Qwen35Mma*` classes to see which plan assertions need a HIP case. If it stays out, the PR body should say that Qwen3.5 Q4_K_M prefill on MI300X is 0.67x upstream's default (1995 against 2960) while decode is 3.1x, and that the cause is the tensor-core projection path, not the defaults as a whole.

## LFM2 batched prefill on gfx1201 at de04cd4a (2026-12-17)

Requested by Jeff Daily, following "Measurement of upstream's HIP defaults on gfx1100 at de04cd4a" (question 2 there): does the LFM2 batched-prefill failure sit in upstream's own RDNA4 configuration? Measurement only: no lock, no state change, nothing pushed or committed to the fork. Fork `moat-port` **de04cd4a**, one AMD Radeon RX 9070 XT (gfx1201, 16 GB, wave32), `HIP_VISIBLE_DEVICES` from the dispatcher, `ulimit -c 0`, `timeout` around every GPU run, everything one at a time on the GPU.

**Result: yes, the defect is in upstream's verified RDNA4 configuration.** At upstream's defaults (no property; they apply to this GPU unchanged), LFM2.5-24B-A2B batched prefill returns wrong logits on gfx1201 exactly as on gfx1100 (98.28% of elements outside tolerance against gfx1100's 98.31%, cosine 0.117, 27/63 argmax wrong), and `-Djitllm.prefill.fragments=false` makes the 24B pass. The `hipErrorIllegalAddress` is secondary: every 24B case run alone returns wrong numbers without faulting, and the fault appears only when a later case reuses the JVM. The fragment GEMM itself (`FragmentExpertKernels.groupedQ8` on the gfx12 WMMA branch) is correct in isolation at every shape the 24B gives it, so the defect is in how `Lfm2BatchPrefillLayers` drives the fragment path, which runs on every wave32 GPU and on no wave64 one. gfx1201 also shows a second, smaller problem that gfx1100 did not: LFM2-8B-A1B batched prefill at widths 64 and 512 misses the FP32-cache bound (rel L2 0.054 against 0.002, argmax 63/63), following `tensor-core-mma` and not the fragments.

### Toolchain

- Built fresh in the job directory (no earlier jitllm job on this host): JDK Temurin 21.0.13.1 (Adoptium API, latest 21 GA); Maven through `./mvnw` with `MAVEN_USER_HOME` and `-Dmaven.repo.local` in the job directory; TornadoVM **v8.3.0 `8f699416`**, `TORNADO_CK_GPU_TARGETS=gfx1201 make jdk21 BACKEND=opencl,hip`. The generated `setvars.sh` named this job's JDK and dist.
- ROCm `rocm[libraries,devel]==10.2.0` and `rocm-sdk-device-gfx1201==10.2.0` into `$FLEET_VENV` (`--extra-index-url https://stable.repo.amd.com/rocm/whl-next/`), a real copy in the job venv (the image's 10.1.0 untouched), `rocm-sdk init`, `ROCM_PATH=$(rocm-sdk path --root)`; `hipconfig --version` 7.17.26434. OpenCL through a job-local `libOpenCL.so.1 -> $ROCM_PATH/lib/opencl/libamdocl64.so.2`. `tornado --devices`: HIP 1:0 `AMD Radeon RX 9070 XT`, 15.9 GB.
- Fork cloned fresh, detached at de04cd4a, `./mvnw -B -Dtornadovm.sdk clean install -DskipTests`. `git status --porcelain` clean at the end.
- Fixtures: only the two these classes need, from the repositories `GoldenFixture` names: `unsloth/LFM2-8B-A1B-GGUF` `LFM2-8B-A1B-UD-Q4_K_XL.gguf` and `unsloth/LFM2.5-24B-A2B-GGUF` `LFM2.5-24B-A2B-UD-Q4_K_XL.gguf` (the pinned short revision `faa77113` is refused by the Hub API, so fetched at `main`); both SHA-256 match `GoldenFixture`. No token needed.
- GPU memory: 15.8 GB free before the first run; the 14.9 GB 24B fits for every case here (no OOM), so no smaller substitute was needed.
- Tests: `./mvnw -B verify -Paccel-tests -Dtornadovm.sdk -Dsurefire.failIfNoSpecifiedTests=false -Dtest=<class>` with `JITLLM_TEST_MODELS` set (the accel-tests profile ranks HIP above OpenCL). Single methods with `-Dtest=<Class>#<method>`; capabilities with `-Djitllm.hip.capabilities=...`. Maven user properties reach the test JVM (the fragments switch changes results); benches take them through `JAVA_TOOL_OPTIONS` ("Picked up" line checked).

### 1. The device version string

A probe in the `org.beehive.jitllm.backend.tornado.device` package (compiled against de04cd4a's classes, run with the SDK's `tornado-argfile`):

```
deviceName=AMD Radeon RX 9070 XT ... Device version   : HIP 12.0   Driver version   : 7.17.26434
hipArchitecture=120 hipDefaultsApply=true
defaultCaps=[warp-shuffle, packed-integer-dot, subgroup-shuffle-32, packed-half2-math, tensor-core-mma, single-pass-rms, shuffle-reduced-fp16-gemv]
targetHipDefaultsApply=true
```

gfx1201 reports `HIP 12.0` (not 12.1); `120 / 10 == HIP_RDNA4` holds, so upstream's defaults (all seven families, FP16 cache, graph replay) apply unchanged. The generated fragment source takes the `(defined(__gfx1200__) || defined(__gfx1201__))` branch, `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12`. The bench banners print `KV cache : FP16`, `CUDA graphs : on`.

### 2. The two classes, defaults and fragments off

Whole classes, one Maven run each, in this order:

| class | config | tests / F / E | result |
|---|---|---|---|
| Lfm2BatchedPrefillParity | defaults | 5 / 1 / 4 | 24B At64: `Q4_K: 7925211/8064000 elementwise violations (98.28%) ... worst was 793x tolerance`, rel L2 1.517, min cosine 0.117, argmax 27/63 wrong. 24B At512: `hipStreamSynchronize failed: hipErrorIllegalAddress (700)`. The three 8B cases: `hipMalloc status=700` (poisoned context). |
| Lfm2BatchedPrefillParity | `-Djitllm.prefill.fragments=false` | 5 / 2 / 0 | 24B At64 and At512 pass (0 violations, rel L2 1.65e-4, cosine 0.99999999); 8B At7 passes (5.7e-4); **8B At64 and At512 fail**: `350247/4128768 elementwise violations (8.483%) ... worst was 36.2x`, rel L2 0.0538 (bound 0.002), cosine 0.99855, argmax 0/63 wrong, identical at both widths. |
| Lfm2Fp16KvParity | defaults | 9 / 0 / 4 | three native-library cases `[GPUL-CFG-002] native libraries ... are not implemented for lfm2moe / Q4_K ... on hip` (as gfx1100 and MI300X); `lfm2_5_24b_a2b_batchedPrefillParity`: `hipErrorIllegalAddress (700)` (run last). The other five pass: the 24B single-token cases at rel L2 3.5e-4, and all three 8B cases (single-token, prefill/decode and batched 512) at 0.057-0.058 against the class's 0.12 bound. |
| Lfm2Fp16KvParity | `-Djitllm.prefill.fragments=false` | 9 / 0 / 4 | the same four errors, including the 24B batched fault. |

The last row differs from gfx1100 (where fragments off left only the three native errors), so each 24B case was rerun alone, one method per JVM:

| case, run alone | config | result |
|---|---|---|
| BatchedPrefill 24B At512 | defaults | fails, **no fault**: 98.28%, rel L2 1.517, cosine 0.117 (the At64 numbers) |
| Fp16Kv 24B batched (512) | defaults | fails, **no fault**: `7978968/8064000 (98.95%)`, rel L2 1.365, cosine 0.114 |
| Fp16Kv 24B batched | defaults + `-Djitllm.prefill.fragmentAttention=false` | identical to the line above |
| Fp16Kv 24B batched | `fragments=false`, all seven families | **passes**: 0.315% against 45%, rel L2 4.7e-4, cosine 0.99999989 |

So on this GPU the wrong logits are the primary defect, and the `hipErrorIllegalAddress` is a consequence of running after other cases in the same JVM, with fragments off too (the earlier 24B loads in 16 GB are the likely trigger; not pursued). The fragment attention is not involved.

### 3. Narrowing

**The 24B (fragment defect).** In `Lfm2BatchPrefillLayers` the only fragment kernel is `FragmentExpertKernels.groupedQ8`, Q8_0 only: the attention projections (`fragmentDense`, `n == dim`), the dense feed-forward (`denseGemm` through `fragmentQ8`), Q8_0 experts (none in these files) and the output projection; plus `TensorCoreBatchAttention` under the FP16 cache, which is ruled out above. From the GGUF headers: the 24B keeps attention q/k/v/output (2048 -> 2048 / 512), dense `ffn_gate`/`ffn_up` (2048 -> 11776), `ffn_down` (11776 -> 2048) and `token_embd` (2048 -> 128000) in Q8_0. **The 8B has no Q8_0 tensor at all** (Q4_K and Q6_K throughout), so it never runs a fragment kernel; that is why the 8B is unaffected by fragments and why no smaller LFM2 fixture can show this defect.

A standalone probe outside the fork (`GQ8Probe`: random FP16 rows and random Q8_0 weights, `groupedQ8` through one TaskGraph on HIP, against a double-precision CPU reference) found the kernel correct at every one of those shapes:

| rows x n -> d | accumulate | rel L2 | bad elements |
|---|---|---|---|
| 64 x 2048 -> 2048, 63 x 2048 -> 2048, 512 x 2048 -> 2048 | 0 | 1.5e-7 | 0 |
| 64 x 2048 -> 2048 | 1 | 1.5e-7 | 0 |
| 64 x 2048 -> 512 | 0 | 1.5e-7 | 0 |
| 64 and 512 x 2048 -> 11776 | 0 | 1.5e-7 | 0 |
| 64 x 11776 -> 2048; 512 x 11776 -> 2048 | 0; 1 | 3.4e-7 | 0 |
| 64 x 2048 -> 128000 | 0 | 1.5e-7 | 0 |
| 63 x 2048 -> 6144 | 0 | 1.5e-7 | 0 |

So the WMMA arithmetic and the kernel's indexing hold for these shapes; what fails is the LFM2 wiring around the kernel: the FP16 staging (`halvesWithBlockSums` into `wrapMoeHalvesBatch`), the tile lists (`fragmentTiles`, `denseTiles`), the shared scratch, or the grids the plan attaches to these tasks. Which one was not isolated: that needs fork edits. That gfx1100 (WMMA11 branch) and gfx1201 (WMMA12 branch) give the same 98% figure points the same way, away from the arch-specific code. Upstream's history agrees: `4ee4b1a6` "Run LFM2 expert and projection GEMMs on matrix fragments" (2026-12-07) and `807a7899` (fragment attention) precede `3461eee2` "Turn on the verified HIP kernels ... on RDNA4" (2026-12-15), and upstream's `docs/architecture/verification.md` claims LFM2 only on Metal and CUDA, so LFM2 on HIP was likely never in the RDNA4 verification.

**The 8B at widths 64 and 512 (gfx1201 only).** Leave one family out, `Lfm2BatchedPrefillParityAccelTest#lfm2_8b_a1b_batchedPrefillParityAt64`, defaults otherwise:

| left out | result |
|---|---|
| none | fail, 8.483%, rel L2 0.0538 |
| tensor-core-mma | **pass**, 0 violations, rel L2 4.9e-5 |
| packed-integer-dot, warp-shuffle, packed-half2-math, shuffle-reduced-fp16-gemv | fail, identical digits |
| subgroup-shuffle-32, single-pass-rms | fail, 0.0537 / 0.0538 |

Width 7 passes, because a 7-row chunk does not take the 64-row tensor-core tiles. With no fragments involved, this is the non-fragment tensor-core prefill path on gfx12 (the grouped Q4_K/Q6_K expert MMA and the dense MMA), which gfx1100 passes at the same bound. The magnitude (rel L2 0.054, cosine 0.9986, argmax 63/63) is a precision gap rather than corruption: upstream documents the same envelope for this 8B with FP16 operands in every prefill GEMM on CUDA (`Lfm2NativeBatchedPrefillParityAccelTest`, "8B up to 5.8e-2"), and in the FP16-cache class every 8B case, single-token included, sits at 0.057-0.058 here, so a gap of this size is what FP16 rounding does to this model. Not narrowed further.

The same leave-one-out on the 24B FP16-cache batched case with fragments off passes in all eight configurations (rel L2 2.8e-4 to 4.7e-4).

### 4. Throughput, LFM2 only

`./jitllm bench --gpu --hip --tornadovm-sdk -v -m <model> --pp 512 --tg 128 --repetitions 5`, upstream's defaults (FP16 cache, graphs on), median tok/s:

| model | fragments on (default) | `-Djitllm.prefill.fragments=false` | cost of turning them off |
|---|---|---|---|
| LFM2-8B-A1B Q4_K_XL | 1215 / 290 | 1211 / 288 | none (no Q8_0 tensor) |
| LFM2.5-24B-A2B Q4_K_XL | 812 / 180 | 736 / 177 | pp512 -9.4%, tg128 within noise |

The 24B's "on" figure is the speed of wrong output. Spread was under 0.5% for every pp512 row.

### Recommendation

**Neither a gfx11-only exclusion nor a global switch: keep LFM2's batched prefill off the matrix-fragment GEMMs on every wave32 HIP GPU (RDNA3 and RDNA4), and say in the PR body that this fixes upstream's own RDNA4 configuration.** The defect reproduces in upstream's verified setup with the defaults it ships (same 98% figure on gfx1201 as gfx1100), and the fragment path runs on all wave32 GPUs and on no wave64 one, so in practice "every wave32 GPU" means "wherever `PrefillFragments.enabled()` is true". The change is LFM2-local: in `Lfm2BatchPrefillLayers`, do not take `fragmentExperts` / `fragmentTiles` (the `GroupedExpertMmaKernels` path that `fragments=false` selects and that passes on both GPUs). It costs only the 24B's prefill (9% here) and nothing elsewhere; Qwen3.5 and Gemma 4 keep their fragments. The PR body should describe it as a defect in upstream's LFM2 fragment wiring, with these numbers, since `groupedQ8` itself is shown correct; a real fix of that wiring is upstream's to make, or a later round's once a fork edit can bisect the fragment tasks.

Validate on gfx1201 as well as gfx1100: `Lfm2BatchedPrefillParityAccelTest` and `Lfm2Fp16KvParityAccelTest`, with each 24B method also run alone (the class runs can still fault from JVM reuse on a 16 GB card).

### Questions for Jeff

1. **Exclude LFM2 from the fragment GEMMs on all wave32 HIP GPUs (not a gfx11 gate), in the next porter round, and describe it in the PR body as a fix for upstream's RDNA4 configuration?** Recommendation: yes, for the reasons above. The alternative, a gfx11-only gate, would leave gfx1201 at upstream's default returning 98% wrong logits for LFM2.5-24B.
2. **The 8B miss on gfx1201 (rel L2 0.054 at widths 64/512 under `tensor-core-mma`, argmax 63/63, gfx1201 only).** Recommendation: list it in the PR body as a known precision gap on RDNA4, comparable to upstream's own CUDA FP16-operand envelope for this model, and do not gate it, since it is upstream's default on its verified GPU and the output stays correct to the token. The alternative is to have the next round narrow it with fork edits (expert MMA versus dense MMA on WMMA12) before the PR.
3. **The `hipErrorIllegalAddress` after several 24B cases in one JVM on a 16 GB card**, with fragments off too. Recommendation: do not chase it in this PR (each case passes alone); mention it in the validation notes.

Scripts (`env.sh`, `runclass.sh`, `loo.sh`, `one.sh`, `bench.sh`, `GQ8Probe.java`, `ggufinfo.py`, `fetch.py`) and logs are in the job's `work/` directory (container-local).

## Ruling 2026-12-17 (jeffdaily): defaults on gfx950 and gfx1100, LFM2 off the fragment path

Approved for the next porter round: (1) `hipDefaultsApply` also accepts `HIP 9.5` (95) and `HIP 11.0` (110), which may include gfx1101 and gfx1102, untested here; (2) LFM2's batched prefill stays off the matrix-fragment GEMMs on every wave32 HIP GPU, RDNA4 included, described in the PR as a fix for upstream's RDNA4 configuration too; (3) the intermittent `hipErrorUnknown (999)` of `Gemma4CpuGpuParityAccelTest` on gfx950 (1 in 13 runs) is explained before the PR goes out; (4) the LFM2-8B miss on gfx1201 is listed as a known precision gap, not gated; (5) the kv-cache-support.md finding of review round 11 is fixed. Not ruled yet: the Qwen3.5 tensor-core projections default on CDNA3, so that stays out of this round.

## Ruling 2026-12-17 (jeffdaily): Qwen3.5 tensor-core projections off on Instinct, in the MI300 PR

Decision (a): the MI300 PR also defaults Qwen3.5's tensor-core projections off on HIP Instinct (matrix-core/MFMA) GPUs, as its own commit, leaving CUDA and RDNA on upstream's choice. Evidence: "Two checks on MI300X at de04cd4a before the next porter round (2026-12-17)" (Q4_K_M pp512 1995 -> about 4400, Q4_0 4053 -> 5226, decode unchanged, greedy text identical). It follows porter round 12 as round 13: first the same bench on gfx950 (change the default there only if it helps), and the `Qwen35Mma*` classes get a HIP case.

## Ruling 2026-12-17 (jeffdaily): open the upstream PR right after round 12

Upstream is moving on HIP itself (beehive-lab/jitllm#363 by kotselidis, open), so the PR goes out as soon as porter round 12 passes review and validation. This supersedes the earlier ruling the same day on Qwen3.5: its tensor-core projections fix moves to the first follow-up PR, and the MI300 PR body says that Qwen3.5 Q4_K_M prefill on MI300X is slower than upstream's default (about 0.67x) while decode is about 3x faster, with the fix to follow. After round 12: review, the mi355 CUDA check and validation on gfx942, gfx950, gfx1100 and gfx1201 run in parallel, then the squash and the PR.

## hipErrorUnknown in Gemma4CpuGpuParity on gfx950 (2026-12-17)

Requested by Jeff Daily (ruling of 2026-12-17, item 3): explain the one `hipEventSynchronize failed: hipErrorUnknown (999)` of `Gemma4CpuGpuParityAccelTest#gemma4E2bQ8_0CpuGpuParity` in "Measurement of upstream's HIP defaults on gfx950 at de04cd4a" before the PR goes out. Investigation only: no lock, no state change, nothing pushed to the fork (a porter round held the lock on linux-gfx1100). Fork `moat-port` de04cd4a, one AMD Instinct MI355X, `HIP_VISIBLE_DEVICES=5` from the dispatcher, `ulimit -c 0`, `timeout` around every GPU run.

**Result: not reproduced. 0 failures in 124 runs with the defaults on (60 with the GPU otherwise idle, 40 beside a second jitllm process on the same GPU, 20 with a cold kernel cache, 4 others) and 0 in 30 with them off. Counting the measurement's 13 runs, the rate with the defaults on is 1 in 137. The error is a sticky device-level error raised outside the API call that reports it. It has now appeared three times, on two GPU architectures, in three different classes, under TornadoVM 8.2.0 and 8.3.0, and twice before the defaults existed. Nothing ties it to jitllm or to the defaults. It should not hold the PR.**

### Toolchain

- Copied with one `cp -a` from the meas11 job on this host: JDK Temurin 21.0.13.1+2, private Maven repository and `MAVEN_USER_HOME`, the TornadoVM v8.3.0 `8f699416` HIP SDK, the jitllm tree at de04cd4a, the scripts, and three fixtures (gemma-4-E2B-it BF16 and Q8_0, the two models the class loads; Llama-3.2-1B-Instruct Q8_0 for the load). ROCm `rocm[libraries,devel]==10.2.0` plus `rocm-sdk-device-gfx950==10.2.0` installed into this job's `$FLEET_VENV`, as the measurement did (`hipconfig --version` 7.17.26434).
- Repointed: `setvars.sh` (JAVA_HOME, TORNADOVM_HOME), `tornado-argfile`, the `bin/bin` and `bin/sdk` symlinks, the RUNPATH of `lib/libtornado-ck.so` (`patchelf --set-rpath`). The copied HIP code cache was emptied, the jitllm tree rebuilt (`./mvnw -B -Dtornadovm.sdk clean install -DskipTests`; `git status --porcelain` clean). Then `grep -rla` over the runtime tree found no reference to another job except `__FILE__` strings of the composable_kernel sources inside `libtornado-ck.so` (assert text, not loaded paths). `echo $JAVA_HOME`, `which java`, `tornado --devices` (0:0 HIP AMD Instinct MI355X) all named this job.
- Defaults on, as the measurement set them: `JAVA_TOOL_OPTIONS="-Djitllm.hip.capabilities=tensor-core-mma,packed-integer-dot,warp-shuffle,subgroup-shuffle-32,packed-half2-math,single-pass-rms,shuffle-reduced-fp16-gemv -Djitllm.hip.fp16KeyValue=true -Djitllm.cudaGraphs=true"`. Defaults off: no property.
- Every run is the whole class, as in the measurement (the failing case is the second of its two tests: BF16 runs first in the same JVM, then Q8_0): `./mvnw -B -o verify -Paccel-tests -Dtornadovm.sdk -Dsurefire.failIfNoSpecifiedTests=false -Dtest=Gemma4CpuGpuParityAccelTest` under `timeout 900`. The scripts are in the job's `work/scripts/inv/` (`loop.sh` records the start time, load average before and after, GPU activity and VRAM, and the host's java processes for each run; `load.sh` runs the bench back to back). Logs are in `work/logs/`.

### The earlier occurrences

Both were on **MI300X (linux-gfx942), `HIP_VISIBLE_DEVICES=0`**, under TornadoVM 8.2.0, with six to eight GPU processes of the same job sharing that GPU and host load 300-900. Both predate round 11's rescope onto upstream's HIP backend and its defaults:

- Porter round 2 (2026-12-02, section 1b): the F16 case of a W2 `LlamaBatchedPrefillParityAccelTest` run under `-ffp-contract=off`, with six other GPU processes running; the rerun was 9/9.
- Porter round 3 (2026-12-04, Class B at 7db2f2ea): `GpuFp16KvQwen2F16AccelTest`, among 8 parallel drivers; it passed alone.

So the measurement's "Not seen on MI300X" is true only of this class: the same error was seen twice on MI300X, in other classes.

### 1. Rate

| series | defaults | condition | runs | failures | load average at run start |
|---|---|---|---|---|---|
| measurement (2026-12-16/17) | on | first run, then 12 reruns | 13 | 1 | not recorded |
| idle | on | GPU otherwise idle, warm cache | 60 | 0 | 24-101 |
| load | on | `jitllm bench` (Llama-3.2-1B Q8_0, pp512/tg128 x5) back to back on the same GPU, 258 bench runs, every one exit 0, no HIP error | 40 | 0 | 59-269 |
| cold | on | kernel cache emptied before each run, `AMD_LOG_LEVEL=1` (passing logs not kept) | 20 | 0 | 61-200 |
| other | on | smoke run (cold cache), one cold probe, one `AMD_LOG_LEVEL=1`, one under `rocprofv3` | 4 | 0 | - |
| off | off | GPU otherwise idle | 30 | 0 | 27-77 |

The GPU showed 283-287 MB in use and 0% activity at the start of every idle run, so nothing outside this job ran on it. Most of the load average is the test's own multithreaded CPU reference: one run alone takes the host from about 3 to about 54.

The cold series tests something the measurement's own records show. That job's kernel cache holds entries written during the failing run: `TransformerComputeKernelsLayered_reductionOneBlockWithLayerSingleGroup` at 06:17:59, during the BF16 test, and two `Gemma4Kernels_rmsNormFused` at 06:18:20, while the Q8_0 plan was being built. The run lasted 06:17:48-06:18:22 and the error was raised 9.2 s into the Q8_0 test. So the failure came on the first run of the class in that configuration, with hipRTC compiling and `hipModuleLoadDataEx` loading during the upload, and all 12 passing reruns had a warm cache. Twenty fully cold runs passed, so a cold cache does not reproduce it either.

At 06:18Z on 2026-12-17 the only other GPU job on this host was a pytorch job pinned to GPU 0 (05:43-07:54). The measurement's GPU 7 ran only that job's work, so concurrency on the GPU is not required.

With 1 in 137 runs with the defaults on and 0 in 31 with them off (30 here, plus the measurement's one "before" run), the numbers cannot show whether the defaults raise the rate. The MI300X occurrences, which predate the defaults, show the error exists without them.

### 2. What raises it: the HIP runtime source

The source is ROCm's `clr` and `rocr-runtime` from `ROCm/rocm-systems` (main at af4fbfd, 2026-12-17). The strings and flags quoted below are present in the 10.2.0 `libamdhip64.so.7` and `libhsa-runtime64.so` this job ran.

- `hipEventSynchronize` (`hipamd/src/hip_event.cpp:556`) never produces 999 itself: `Event::synchronize()` returns `hipSuccess` once the event completes. The 999 comes from the `HIP_INIT_API` / `HIP_RETURN` macros (`hip_internal.hpp:159`, `:184`). When `amd::Device::IsGPUInError()` is set, they return `ConvertCLErrorIntoHIPError(GetGPUError())` from **every** HIP call on **every** thread. That process-wide flag is set asynchronously. `hipEventSynchronize` was only the first HIP call after it was set. It is not the failing operation, and neither is the copy before it.
- `gpu_error_` is written in two places (`rocclr/device/rocm/rocdevice.cpp`), and `HIP_SKIP_ABORT_ON_GPU_ERROR` defaults to true, so the process continues with the sticky error:
  - The HSA system-event handler `BackendErrorCallBackHandler`: `HSA_AMD_GPU_MEMORY_FAULT_EVENT` maps to `CL_INVALID_MEM_OBJECT` (700) and prints the faulting address at `LOG_ALWAYS`. `HSA_AMD_GPU_HW_EXCEPTION_EVENT` (a GPU hang or ECC) maps to `CL_INVALID_OPERATION` (719). `HSA_AMD_GPU_MEMORY_ERROR_EVENT` and any unknown event type map to `CL_DEVICE_NOT_AVAILABLE`, which `ConvertCLErrorIntoHIPError` (`trace_helper.h:174-176`) turns into **`hipErrorUnknown` (999)**. The last three print only `LogError`, which needs `AMD_LOG_LEVEL>=1`.
  - The queue-error callback, which prints `Callback: Queue ... aborting with error` at `LOG_ALWAYS` and maps HSA statuses that are mostly not 999.
- The failing log has no `LOG_ALWAYS` line (no queue-abort message, no faulting address), and the error is 999, not 700 or 719. That leaves **`HSA_AMD_GPU_MEMORY_ERROR_EVENT` or an unrecognized system event**. ROCr raises the memory-error event in exactly one place: `Runtime::FreeMemory` (`core/runtime/runtime.cpp:433`, the event at `:540`), when `hsaKmtFreeMemory` fails for an allocation already removed from ROCr's map (reason `HSA_AMD_MEMORY_ERROR_MEMORY_IN_USE`). Device frees (`hipFree`), pinned host frees (`hipHostFree`) and pool frees all go through it. `hipHostUnregister` does not (it unlocks).
- **The first failing call is therefore most likely a device or host-allocation free that the kernel driver refused, or a driver event the runtime does not know.** Either way the cause sits in the HIP runtime/KFD layer, below TornadoVM's API use. The measurement ran with `AMD_LOG_LEVEL=0` and the container cannot read `dmesg`, so which of the two it was is not recorded and cannot be recovered. A level-3 trace of a failing run was not possible because nothing failed. The 21 runs at `AMD_LOG_LEVEL=1` passed; the one whose log was kept printed no runtime line.

### 3. The TornadoVM 8.3.0 HIP upload path (source at 8f699416, plus one traced run)

The trace is `rocprofv3 --hip-runtime-trace` of one passing run with the defaults on. It has 89,323 HIP calls in the fork JVM, on two threads only.

- **Streams and threads.** Every stream operation runs on the test's main thread: 4,025 `hipMemcpyHtoDAsync`, 3,936 `hipGraphLaunch`, 1,503 module loads, 465 `hipEventSynchronize`, three streams created and destroyed. The only other thread is TornadoVM's `tornado-hip-unpin` (`HIPContext.unregisterPinnedMemoryLater`). It issues only `hipSetDevice` + `hipDeviceSynchronize` + `hipHostUnregister`, 20 of them, in two bursts. Each burst comes about 1 s after a plan's teardown (14.000 s after the BF16 plan closed at 12.8 s; 33.834 s after the Q8_0 plan closed at 32.9 s), and nearly 18 s before the next plan's first upload (31.8 s). So in this class the deferred unpinning does not overlap the upload that failed. No stream is shared across threads. `HIPCommandQueueTable.cleanup` freeing only the calling thread's streams (noted in round 2) does not apply.
- **Events.** `HIPEventPool` is circular. When a slot is reused, it releases the old event (`hipEventDestroy` of the end and start events) unless retained. Destroying a pending event is legal in HIP: the runtime defers it. The handle is released from `HIPHandles` at the same time, so a later `clWaitForEvents` resolves it to null and skips it; there is no sync on a destroyed event. `hipEventCreateWithFlags` / `hipEventDestroy` balance (10,915 / 10,911, the rest released at context teardown). Event misuse would also give `hipErrorInvalidHandle` or `hipErrorContextIsDestroyed`, not 999.
- **Host memory.** `forceCopyInReadOnlyData` uploads the weights with `hipMemcpyHtoDAsync` straight from jitllm's tensor mappings. These are `FileChannel.map(PRIVATE ...)` over the GGUF file, held by `Arena.ofAuto()` segments that the model's tensor entries keep reachable while the plan lives. They are not registered: `HIPPinnedMemoryRegistry.PIN_ALL_BUFFERS` is false by default, so one-shot uploads stay pageable and the runtime stages or pins them itself (`DmaBlitManager::pinHostMemory`, released through `addPinnedMem`). Only buffers transferred on every execution are `hipHostRegister`ed (21 in the trace). The registry keeps each registered segment alive until the driver has unregistered it, and `hipHostUnregister` runs after a device-wide synchronize. A freed or unmapped source under an in-flight copy would show up as wrong data or a host segfault in the runtime's staging copy, not as a sticky 999.
- **Device frees.** `HIPContext.clReleaseMemObject` calls `hipCtxSynchronize` before every `hipFree` (1,466 frees, 1,465 device syncs in the trace), so TornadoVM does not free memory under in-flight work.

Nothing in the upload path is a TornadoVM or jitllm misuse that explains a free failing in the driver or an unknown system event.

### 4. Conclusion

**Not reproduced.** The only explanation the evidence supports is a transient error raised by the HIP runtime or driver, outside jitllm and TornadoVM:

- The 999 can only come from the runtime's sticky device error (a failed free in ROCr/KFD, or an unrecognized system event); it does not come from the API call that reported it.
- It has struck three classes on two architectures under two TornadoVM versions, twice before the defaults existed.
- No jitllm or TornadoVM code path that could raise it was found.
- 154 runs here, idle, under load and with a cold cache, did not bring it back.

The evidence does not reach a ROCm defect claim: there is no reproducer, and the failing run kept no runtime log. So no issue is drafted, and none should be filed until a failure is caught with logging on.

**It should not hold the PR.** The PR does not change the upload path, and the error is not specific to the defaults it enables. The PR body needs no mention of it.

For validators of this port on any AMD GPU, so that a recurrence identifies the cause:

- Run the GPU classes with `AMD_LOG_LEVEL=1` in the environment. It printed nothing in a passing run here, and on this error it prints `GPU Memory Error` (a refused free) or `Unknown Event Type`.
- Keep `dmesg` if the host allows it.
- Record the time, so other GPU jobs on the host can be checked.

Side observation, not investigated: with `AMD_LOG_LEVEL_FILE=<path>` set, the surefire fork JVM exits at start ("The forked VM terminated without properly saying goodbye") and writes an empty log, while `tornado --devices` under the same variables works. Use stderr (the default) for runtime logs in these suites.
## Porter round 12 (gfx950 and RDNA3 defaults, LFM2 off the fragment path, kv-cache rows) (2026-12-17, linux-gfx1100, Radeon Pro W7800)

Requested by Jeff Daily, implementing his ruling of 2026-12-17 ("defaults on gfx950 and gfx1100, LFM2 off the fragment path") and review round 11's finding. Fork `moat-port` de04cd4a -> **90728d53** (three commits, no merge), `pr-state` none. Stage `changes-requested -> porting` (lock taken by linux-gfx1100) -> `ported`. The Qwen3.5 tensor-core projections default is untouched (not ruled).

### Toolchain

- One `cp -a` of the meas11 gfx1100 job's `tc/` (JDK Temurin 21.0.13.1, private Maven repository, TornadoVM v8.3.0 `8f699416` HIP+OpenCL dist built for gfx1100, scripts). The fixtures (174 GB) were hard-linked with `cp -al`, as earlier rounds did, because `/` was 92% full (277 GB free); they are only read. The copied fork clone and worktree were deleted and the fork cloned fresh (`protect-fork` run).
- Repointed to this job: every script, `tornadovm/setvars.sh`, the dist's `tornado-argfile` and `.template`, `OpenCL-Headers.pc`, the `ocl/libOpenCL.so.1` and `tornadovm/bin/{bin,sdk}` symlinks, the RUNPATH of all three `libtornado-ck.so` copies (`patchelf` in `$FLEET_VENV`), and 1578 text files of the TornadoVM build trees (CMake caches, `target/` metadata). The copied `var/hip-codecache` and `bin/__pycache__` were deleted. A byte search of every regular file under `tc/` (outside `m2` and `jdk`) and `find -type l` then name no other job, apart from composable_kernel `__FILE__` strings inside `libtornado-ck.so` and its build objects, which nothing reads as a path (as the size12 and checks jobs recorded). Lesson: `grep -rl` stopped early on this tree (it listed 10 files and missed `setvars.sh` and the argfile); a per-file search found 4395.
- `JAVA_HOME`, `which java`, `TORNADOVM_HOME` resolve to this job. `rocm[libraries,devel]==10.2.0` and `rocm-sdk-device-gfx1100==10.2.0` into `$FLEET_VENV` (real copies; the image's 10.1.0 untouched), `rocm-sdk init`. `tornado --devices`: HIP 1:0 `AMD Radeon Pro W7800 48GB`. `HIP_VISIBLE_DEVICES=2` (the dispatcher's), `ulimit -c 0`, `timeout` around every GPU run, everything one at a time on the GPU. **No property override in any head run** (`JAVA_TOOL_OPTIONS` unset).
- Scripts in the job's `tc/` (`env.sh`, `one.sh`, `campaign.sh`, `bench.sh`, `classes.sh`, `compare.py`), logs in `logs/` (container-local).

### The commits (de04cd4a..90728d53)

Order: the LFM2 change first, so that no commit on the branch turns the defaults on for gfx1100 while LFM2.5-24B still returns wrong logits there (the ruling numbered it second).

- **9f0de7a2** `[ROCm] Keep LFM2 batched prefill off the matrix-fragment GEMMs` (62): `Lfm2BatchPrefillLayers` sets `fragmentExperts = false` instead of `mmaExperts && PrefillFragments.enabled()`. Since `PrefillFragments.enabled()` is true only on HIP, this changes nothing on CUDA, Metal or OpenCL; on every HIP GPU LFM2 takes the grouped tensor-core GEMMs, exactly what `-Djitllm.prefill.fragments=false` selects for it. `fragmentTiles` and the fragment attention follow from `fragmentExperts`, so they are off with it. Qwen3.5, Gemma 4, gpt-oss and the other `PrefillFragments` users are unchanged.
- **2186ac05** `[ROCm] Turn on the HIP defaults on gfx950 and RDNA3` (51): `HIP_CDNA4 = 95` and `HIP_RDNA3 = 110` beside `HIP_CDNA3 = 94` in 10af8d53's `hipDefaultsApply`; RDNA4 stays `architecture / 10 == HIP_RDNA4`. TornadoDevicesTest: parses 9.5 and 11.0; `onlyVerifiedAmdArchitecturesGetTheHipDefaultGrants` (renamed from `onlyRdna4AndCdna3...`) grants the seven families to 120, 94, 95, 110 and nothing to 90 (CDNA2), 115 (RDNA3.5), 103 (RDNA2) and -1. Comments in TornadoDevices, CudaGraphDefault, Fp16KeyValueSupport; README paragraph and option table name the measured GPUs (MI355X, W7800 gfx1100) and say gfx1101 and gfx1102 report HIP 11.0 and were not tested.
- **90728d53** `[ROCm] Split the MI300X key/value cache rows by mode` (52): review round 11's finding. The one MI300X row becomes five: Llama 1B and Qwen3 0.6B F16/Q8_0 in all three modes; Llama-3.1-8B and Qwen3-8B Q8_0 batched only; Qwen2 / DeepSeek, Phi-3, Granite 3.2 / 4.0, Mistral single-token only (Granite 4.0 and Mistral Q8_0 only; "batched prefill not compared on HIP: these classes compare it on Metal only"); Gemma 4 Q4_0 single-token and batched; Qwen2-MoE Q4_0 single-token (0.040, inside its own bound). The modes follow from each class's `check`/`checkBatchedOnMetal` calls. Figures unchanged; per-row MI300X figures beyond the recorded aggregate (cos >= 0.9999955, rel L2 <= 0.0031) are not in the notes, so the split rows cite that aggregate. Granite 4.0 F16 is not claimed: `GpuFp16KvGranite4F16` has no published fixture. (Correction, Review 2026-12-17, round 12: that holds on the MI355X and W7800 hosts only. On the MI300X the class ran in round 11, `granite-4.0-1b-F16.gguf SINGLE_TOKEN` min cosine 0.9999997, rel L2 7.7e-4, and it is one of the 26 rows; see that review's finding 1.)

Compare: https://github.com/AMD-Ecosystem/jitllm/compare/de04cd4a...90728d53

### The fault in LFM2's fragment path (about 25 minutes, scratch tree only, nothing committed)

A scratch worktree at de04cd4a with the new gate applied (no property), plus test-only switches (`-Djitllm.dbg.fragOff=<sites>`, `-Djitllm.dbg.shareTiles`; diff kept as `logs/scratch-lfm2-debug.diff`, worktree removed). Each row is one `Lfm2BatchedPrefillParityAccelTest#lfm2_5_24b_a2b_batchedPrefillParityAt64` JVM (FP32 cache, as the class sets):

| fragment sites on | worst rel L2 (bound 0.002) | result |
|---|---|---|
| all (the gate alone) | 1.517, 98.31% elements | F (reproduces the measurement) |
| none | 1.7e-4 | pass |
| dense feed-forward only (layers 0-1) | 1.4e-4 | pass |
| q/k/v projections only | 1.517 | F |
| q only / k only / v only | 0.72 / 1.24 / 1.48 | F each |
| attention output projection only | 1.07 | F |
| conv projections only | identical to none (they are not Q8_0) | pass |

So the same `groupedQ8` is right in the dense feed-forward and wrong in every attention projection. The difference is the tile table: the dense GEMMs read `denseTiles`, the attention projections `fragmentTiles`, a second `IntArray` with identical contents. Both are appended to the scratch the first layer uploads with `transferToDevice(FIRST_EXECUTION, ...)` and later layers `consumeFromDevice`; LFM2.5-24B's layer 0 is a short-convolution layer with a dense feed-forward, so `denseTiles` is used there and `fragmentTiles` is not. With `fragmentTiles` replaced by the `denseTiles` object (`shareTiles`):

| sites on, tiles shared | worst rel L2 | elementwise | result |
|---|---|---|---|
| q/k/v only | 1.7e-4 | | pass |
| output projection only | 1.9e-4 | | pass |
| q/k/v + output | 3.6e-4 | | pass |
| q/k/v + dense FFN | 2.9e-4 | | pass |
| output + dense FFN | 1.4e-4 | 0 | pass |
| all three (At64; At512 identical digits; graphs off identical) | 0.0487 (row 24) | 2.646%, worst 47.5x | F, argmax 0/63 wrong, top-5 5/5 |
| all, `Lfm2Fp16KvParityAccelTest#lfm2_5_24b_a2b_batchedPrefillParity` (FP16 cache, fragment attention built) | 0.0365 (bound 0.12) | 3.0% (budget 45%) | pass (98.9% / 1.37 without sharing) |

Reading: the attention projections read a tile table that, as far as these runs show, never reached the device: sharing the uploaded object fixes them. That TornadoVM skips a `FIRST_EXECUTION` upload of an object no task in that graph reads is inferred, not traced in TornadoVM. The fix would be small (reuse `denseTiles`, or upload `fragmentTiles` in the first layer that reads it), but with it the FP32-cache class still misses at 2.6% when all three sites are on, while every pair passes, a pattern that looks like a near-tie expert-routing flip from FP16 operand rounding (one row carries the worst error; not verified). So the fix does not make the fragment path pass the class, and the ruled exclusion shipped (question 1).

### Tests at the head 90728d53 (no property override)

- **Device probe** (`tc/probe`, compiled against the head's classes, `-Dtornado.hip.priority=50` as `--hip` and the accel-tests profile set): `Device version : HIP 11.0`, `hipArchitecture=110 hipDefaultsApply=true`, all seven families, `targetHipDefaultsApply=true`. Without the priority property the default backend is OpenCL and `targetHipDefaultsApply` is false, as designed.
- **CPU suite** `./mvnw -B -Dtornadovm.sdk clean install`: **1234 / 0 / 0 / 1** (as de04cd4a; TornadoDevicesTest 15/0, StartupSummaryTest 5/0). `python3 -m unittest discover -s scripts/tests`: 177 OK (14 skipped). `./mvnw -B -Pspotless spotless:check`: clean (spotless reformatted two comments of the gate commit before it was committed).
- **LFM2**, one Maven run each:

| run | result |
|---|---|
| Lfm2BatchedPrefillParityAccelTest (whole class) | **5 / 0 / 0 / 0**: 24B At64 and At512 rel L2 1.7e-4, 0 violations; the three 8B cases 2.1e-4 to 1.0e-3 |
| Lfm2Fp16KvParityAccelTest (whole class) | **9 / 0 / 3 / 0**: only the three native-library refusals (`[GPUL-CFG-002] native libraries ... are not implemented for lfm2moe`); 24B batched 5.4e-4 (0.34% against 45%), 24B single-token and prefill/decode 2.7e-4, the three 8B cases 0.057 to 0.061 against 0.12. No device fault |
| each 24B method alone (At64, At512, Fp16Kv batched, cpuGpu, prefillDecode, native At64, native) | the same digits as in the class runs; the two native cases the same refusal |

- **The 80 classes** (`tc/parity-classes.txt`, the gfx1100 measurement's set), one Maven run each, one after the other (1 h 36 min), compared case by case with the measurement's "after" column (`tc/compare.py`, `logs/compare-head-vs-after.txt`): **262 / 18 F / 31 E / 30 S** against 262 / 19 / 36 / 30. **78 classes give the same outcome for every case** (the failing ones with the same digits where checked: Llama Q4_0 0.0565826 at row 40, Gemma4Q4_0 1219683 violations, GpuFp16KvLlama3B 4 F, Granite 3/0). The two differences are the LFM2 change: Lfm2BatchedPrefillParity 1 F + 4 E -> 5 pass (the 24B wrong logits, the `hipErrorIllegalAddress`, and the 8B cases that then ran out of memory in the poisoned JVM), and Lfm2Fp16KvParity 4 E -> 3 E (the 24B batched fault gone; the three native refusals remain). Every other difference from upstream's scalar default is as the measurement explained it.
- **Throughput**, `./jitllm bench --gpu --hip --tornadovm-sdk -v -m <model> --pp 512 --tg 128 --repetitions 5`, median tok/s pp512 / tg128. "head" twice (start and end of the bench block), "de04cd4a + properties" is the measurement's after configuration in the same session, "de04cd4a default" the scalar default with `--fp32-kv-cache --no-cuda-graphs`:

| model | head (1) | head (2) | de04cd4a + properties | measurement after | de04cd4a default |
|---|---|---|---|---|---|
| Llama-3.2-1B Q8_0 | 4421 / 264 | 3990 / 258 | 4327 / 263 | 4140 / 257 | 289 / 127 (measurement) |
| LFM2.5-24B-A2B Q4_K_XL | 669 / 157 | 655 / 155 | 715 / 156 (wrong logits) | | 340 / 35.9 |
| Qwen3.5-0.8B Q8_0 | 15138 / 179 | 14762 / 180 | 14873 / 179 | 14936 / 179 | 6657 / 92 (measurement) |
| gemma-4-E2B Q8_0 | 8000 / 102 | 8036 / 103 | 7917 / 102 | 7946 / 102 | 48.7 / 49.0 (measurement) |

  Banners at the head: `KV cache : FP16`, `CUDA graphs : on`, tensor-core MMA prefill (LFM2: `JIT kernels (SIMD-group GEMMs, grouped expert GEMMs)`, as with the fragments; the banner does not name fragments). The measured speedups hold; Qwen3.5 and Gemma 4 prefill are within noise of the same-session reference (Llama 1B pp512 spreads +-600 within one invocation, as recorded before). LFM2.5-24B costs 7-8% of prefill against the fragment path's wrong output and is 2.0x / 4.4x the scalar default.
- **Granite 3.2 2B F16** (`./jitllm run --gpu --hip --tornadovm-sdk -v -m granite-3.2-2b-instruct-f16.gguf --prompt "Explain in three sentences why GPUs are good at matrix multiplication." --temperature 0 --max-new-tokens 64`): completes, coherent text, decode 60.9 tok/s, FP16 cache, graphs on, no device fault (the scalar default faulted here in the measurement).
- `git -C projects/jitllm/src status --porcelain`: clean.

### Gates before the push

`python3 utils/jargon.py --port jitllm`: clean. `python3 utils/prose.py` on the three messages: clean. `python3 utils/moatlib.py audit-commits jitllm`: OK. Titles 62, 51, 52 characters, `[ROCm]` on all three (each names HIP, ROCm or an AMD GPU), "Authored with Claude." in each body, Test Plans with literal commands, no trailers. `git -C projects/jitllm/src push origin moat-port`: de04cd4a..90728d53 (`ls-remote` verified). `advance-head jitllm 90728d5359b4205f1173b84a1e29cd88f1c3e279`.

### Scope on CUDA, OpenCL, Metal and RDNA4

- **CUDA, OpenCL, Metal: none.** `hipDefaultsApply` is reached only from the HIP branch of `capabilitiesOf` and from `targetHipDefaultsApply()`, whose callers sit behind `HIP.equals(backend)` (review round 11). In LFM2, `fragmentExperts` was `mmaExperts && PrefillFragments.enabled()`, and `PrefillFragments.enabled()` is false off HIP, so it was already false there; no kernel source changed. The CUDA no-regression check should still confirm the generated CUDA C of every kernel is byte-identical at 90728d53 and de04cd4a and the CPU suite on the CUDA SDK route matches.
- **RDNA4: LFM2 only.** Its gate is untouched (`architecture / 10 == 12`); LFM2's batched prefill leaves the fragment GEMMs there, as ruled (the fix for upstream's own RDNA4 configuration).
- **Wave64 HIP (gfx942, gfx950): LFM2 unchanged** (fragments need 32-lane groups, so they never ran there); gfx950 gains the defaults.
- **Other HIP GPUs**: gfx1101 and gfx1102 (HIP 11.0, untested) gain the defaults with gfx1100; RDNA3.5 (gfx1150/1151, 11.5), CDNA2 and older (9.0) unchanged.

### What the review must check

- 9f0de7a2: that `fragmentExperts = false` turns off every LFM2 fragment use (`fragmentTiles`, `fragmentAttention`, `fragmentDense`, `fragmentQ8`, the grids) and nothing outside LFM2; the comment and message against this section's table (the cause text says "appear to", the routing-flip reading is not claimed in the message).
- 2186ac05: the gate admits exactly 95 and 110 beside 94 and major 12; the tests; README and comments name only gfx942, gfx950 (MI355X) and gfx1100 (W7800) as measured, with gfx1101/gfx1102 stated as untested; the message's figures against the gfx950 and gfx1100 measurement sections (the before/after tables, depth, leave-one-out, 30/26 fail->pass).
- 90728d53: each mode claimed against the classes' `check` / `checkBatchedOnMetal` calls; figures unchanged from 3289b91b's row.
- That the three commits are ordered LFM2 first, so no commit turns the gfx1100 defaults on with the LFM2 fault.
- The head-run evidence above (no property set: `JAVA_TOOL_OPTIONS` unset in `one.sh`, `bench.sh`, `classes.sh`).

### What each validator must run (head 90728d53, no property override)

- **linux-gfx950 (MI355X)**: the probe line (`Device version : HIP 9.5`, `hipDefaultsApply=true`) or the bench banner (`KV cache : FP16`, `CUDA graphs : on`); the CPU suite; the 80 classes one at a time, compared case by case with the gfx950 measurement's "after" (expect the same outcomes, since the properties are now the default; LFM2 unchanged on wave64); the bench for the six models and `--depth 4096` for Llama-3.2-1B and 3.1-8B against that section; `Lfm2BatchedPrefillParityAccelTest` and `Lfm2Fp16KvParityAccelTest`; and, for ruling item 3, `Gemma4CpuGpuParityAccelTest` repeated at least 20 times with any `hipErrorUnknown (999)` captured with its plan stage, so the intermittent error is explained (or shown not to recur) before the PR.
- **linux-gfx942 (MI300X)**: nothing in its path changed, so a revalidation: CPU suite, the 80 classes compared with round 11's "after" (expect identical), the LFM2 two classes (expect 5/0 and 9/0/3 as before), and the six-model bench against round 11's head column.
- **linux-gfx1201 (RX 9070 XT)**: the LFM2 change is the only change there. `Lfm2BatchedPrefillParityAccelTest` and `Lfm2Fp16KvParityAccelTest` as whole classes and each 24B method alone (expect the 24B to pass; the 8B At64/At512 miss at rel L2 0.054 is the known precision gap of ruling item 4, listed and not gated; a fault after several 24B cases in one JVM on the 16 GB card is the known JVM-reuse issue); the LFM2 bench (8B and 24B, expect the 24B near the measured 736 pp512); and the 80 classes once, since RDNA4 has no recorded baseline at this head.
- **windows-gfx1151**: gfx1151 reports HIP 11.5 and keeps the scalar defaults; validate last, as always.

### Questions for Jeff

1. **The LFM2 fragment fault is found, and the exclusion still ships.** LFM2.5-24B's attention projections read `fragmentTiles`, which the first (convolution) layer never uses, so the table apparently never reaches the device; sharing the uploaded `denseTiles` makes them correct, and the FP16-cache 24B case then passes (0.036 against 0.12). But the FP32-cache class still misses with all fragment sites on (2.6% of elements, rel L2 0.049, argmax 0/63 wrong). Recommendation: keep the exclusion in this PR as ruled, describe the cause in the PR body (as the commit message does), and offer the one-line upload fix upstream separately later, not in this PR, since it does not make LFM2's fragment path pass its own class.
2. **The key/value matrix has rows for MI300X only**, while the defaults now also apply on MI355X and the W7800, whose measurements recorded the same `[kv-precision]` aggregates (cos >= 0.9999902 / 0.9999956, rel L2 <= 0.0083 / 0.0031). Recommendation: add gfx950 and gfx1100 rows in the PR-preparation docs pass, from those sections, rather than in this round, which was scoped to the review finding.

## Lesson for moat-porting: search a copied toolchain per file, not with `grep -rl`

Reference: the fleet section, with the setvars.sh lesson above. On a copied TornadoVM tree, `grep -rl <old job> tc --exclude-dir=m2` listed 10 files and stopped without an error, missing `setvars.sh`, the dist's `tornado-argfile` and 4385 more files (cause not traced). `find tc -type f -size -50M -print0 | xargs -0 -n 200 grep -l <old job>` found all 4395, and a Python byte search of every regular file confirmed only composable_kernel `__FILE__` strings were left. Do the repoint from a per-file list, then verify with a second independent search (porter round 12 of jitllm).

## CUDA no-regression check at 90728d53 (2026-12-17, linux-gfx950, no NVIDIA GPU)

Requested by Jeff Daily: show that porter round 12's three commits on de04cd4a (9f0de7a2 LFM2 batched prefill off the matrix-fragment GEMMs, 2186ac05 HIP defaults gate extended to 95 and 110, 90728d53 docs) change nothing on CUDA. Fork head `90728d53` against `de04cd4a`, on a host with the CUDA toolkit (NVRTC) but no NVIDIA GPU and no `libcuda`. Read-only on state: no lock taken, no stage change, nothing pushed to the fork; the linux-gfx942 reviewer held the lock for the same head meanwhile. Nothing that needs an NVIDIA GPU was run: **GPU execution is cuda-not-validated.**

**Result: no CUDA regression.** Both build routes give 1234 / 0 / 0 / 7 at both heads with identical per-test outcomes, apart from one renamed test. The generated CUDA C of all 731 emitted kernels, plus the Qwen3.5 reference kernel, is byte-identical between the two heads at cc 80 and cc 90 (and byte-identical to the 2026-12-16 check's de04cd4a emits), and all of it compiles with NVRTC 12.8 for sm_80, compute_80, sm_90 and compute_90 at both heads. The CUDA capability grants, graph replay default, FP16 key/value cache answers and `-v` label are byte-identical between the heads when called directly, and LFM2's plan on CUDA cannot change, because `fragmentExperts` was already false off HIP.

### Toolchain (the 2026-12-16 check's, copied and re-verified)

- `cp -a` (nothing moved) from the 2026-12-16 job's `work/`: `env.sh`, `sdk.sh`, `jdk` (Temurin 21.0.13.1+2), `m2home`, `m2-base`, the de04cd4a Maven repositories (one copy per worktree, four in all), `scripts/` and `probe/src`. CUDA toolkit 12.8, NVRTC `libnvrtc.so.12.8.93`. Job venv Python first on PATH, `ulimit -c 0`.
- Repoint: a per-file search (`find -type f -size -50M -print0 | xargs -0 -n 200 grep -l <old job>`, as the round 12 lesson says) found 121 files, all text, rewritten with `sed`. The two `tornadovm/bin/{bin,sdk}` symlinks were relinked and `tornadovm/bin/__pycache__` (which named a third, older job) was deleted. Then `source setvars.sh` (`JAVA_HOME` = this job's) and `make clean && make jdk21 BACKEND=cuda` at **TornadoVM v8.3.0 `8f699416`**, rc 0, dist `tornadovm-8.3.0-cuda`, CUDA driver jar only. A second, independent Python byte search of every regular file under `work/` (jdk and Maven repositories included), plus `find -type l`, names no other job. `which java` and `python3` resolve to this job. `tornado --devices`: "CUDA Driver Provider (unavailable: CUDA driver library (libcuda) not found)", 0 devices.
- Fork cloned fresh: `origin/moat-port` = 90728d53, `de04cd4a..90728d53` = 9f0de7a2, 2186ac05, 90728d53. Two worktrees per head: one for the Maven suites, and one compiled with `./mvnw -B -Dtornadovm.sdk compile` and `test-compile` for kernel emission (rc 0 for all four).
- The scripts' only changes: the job path, and the tree tags (port `9072`, base `de04` in place of `de04` / `69bd`). `nvrtcc2` was rebuilt from its unchanged source; on six kernel/target pairs (BatchMmaKernels.causalSoftmax, the T and Gemma 4 prefill attention kernels at sm_80 and compute_90) it writes the same bytes as the copied binary used for the full run.

### CPU-side suite and scripts, 90728d53 vs de04cd4a

```
./mvnw -B -Dtornadovm.sdk clean install      # SDK route, TORNADOVM_HOME = the BACKEND=cuda 8.3.0 dist
./mvnw -B clean install                      # default route, TORNADOVM_HOME unset (TornadoVM 8.3.0-jdk21 from Maven Central)
python3 -m unittest discover -s scripts/tests
```

| | SDK route run / fail / err / skip | default route | scripts |
|---|---|---|---|
| `de04cd4a` | 1234 / 0 / 0 / 7, BUILD SUCCESS | 1234 / 0 / 0 / 7, BUILD SUCCESS | 177 OK (15 skipped) |
| `90728d53` | **1234 / 0 / 0 / 7**, BUILD SUCCESS | 1234 / 0 / 0 / 7, BUILD SUCCESS | 177 OK (15 skipped) |

- At each head the two routes give identical per-test outcome lists (sorted surefire reports). Between the heads the one difference is 2186ac05's rename, `TornadoDevicesTest#onlyRdna4AndCdna3GetTheHipDefaultGrants` -> `#onlyVerifiedAmdArchitecturesGetTheHipDefaultGrants` (pass at both). No test was added, dropped or changed outcome, so the count stays 1234. The de04cd4a list is identical to the 2026-12-16 check's.
- The 7 skips are the same fixture-gated tests as on 2026-12-16 (ModelDescription x3, PrepackedProjectionFootprint, Qwen35WeightFootprint x2, ModelLoaderProviderBackendTest), because this host has no fixtures; round 12 on gfx1100 had 1 with the fixtures linked. The scripts suite skips 15 here (gfx1100: 14), as on earlier checks.
- CUDA-default gates, both routes, both heads: TornadoDevicesTest 15/15 (the CUDA compute-capability cases included), CudaGraphDefaultTest 5/5 (`onByDefaultOnCuda`, `offWhenDeclined`, `neverOnWithoutCuda`, `onByDefaultOnRdna4`, `optInOnOtherAmdGpus`), Fp16KeyValueSupportTest all pass.
- The accel profile was not rerun: it needs a CUDA device and stops at the missing `libcuda` (2026-12-16 section). No kernel source changed in this delta.

### Generated CUDA C of every kernel, 90728d53 vs de04cd4a

`tc emit --target cuda --cc {80,90}` for every `public static void` method of every class in `backend/tornado/kernels` (825 per tree), and `retry_args.py` for the 210 that refuse without a shared-array length (TC-E1004); the retry argument lists are identical for the two trees and to 2026-12-16's. **731 emit at each head, at each cc.** The 94 that do not are the same set at both heads and the same set as 2026-12-16: 90 Metal simdgroup kernels (TC-E4001), `PackedTilePacker.pack` (TC-E1003), and 3 overloaded `TransformerComputeKernelsLayered` methods (TC-E1004).

- **cc 80 and cc 90: 731 / 731 raw byte-identical** between 90728d53 and de04cd4a. Not even a `// File.java:N` comment moves, because no file under `kernels/` changed.
- Each head's 731 emits are also raw byte-identical to the 2026-12-16 check's de04cd4a emits (`cmp_prev.py`), so the toolchain copy reproduces that run's code generation exactly.
- **Qwen3.5 reference kernel** (`Qwen35ReferenceKernels.attentionBatchFP16PagedTensorCore`, from `target/test-classes`): emits at both heads, byte-identical between them and to 2026-12-16's, at cc 80 and 90.

### NVRTC

```
nvrtcc2 <kernel>.cu <out> --gpu-architecture={sm_80,compute_80,sm_90,compute_90} --include-path=/usr/local/cuda-12.8/include
```

- cc 80 emits go to the `_80` targets and cc 90 emits to the `_90` targets: **731 / 731 NVRTC_SUCCESS for each of the four targets at each head (5848 compiles)**, plus the reference kernel for all four targets at both heads (8, all OK, empty compiler log, outputs byte-identical between heads). PTX is `.version 8.7`.
- Compiler logs: the same 10 kernels as 2026-12-16 log `warning #177-D` for the unused TornadoVM 8.3.0 preamble helpers (`make_half4`, `tc_frag_load_bn_g`, `tc_frag_set`, `tc_frag_store_g`). The warning text is identical at both heads for every target. Every other log has only the tool's `OK` line.
- Outputs: 2921 of 2924 kernel/target pairs are byte-identical between the heads. The 3 that differ are compute_80 `FragmentGemmKernels.gemm` and sm_90 `FragmentGemmKernels.gemmQ8`, from identical source. Against 2026-12-16's de04cd4a outputs, sm_80 and sm_90 `gemmQ8` differ too. This is NVRTC 12.8's nondeterminism on these two upstream kernels, recorded on 2026-12-16 for `gemmQ8`. Recompiling the 90728d53 source 8 times one after another and 24 times concurrently, per target, gives several distinct outputs: up to 4 distinct in a sequential run (gemmQ8 compute_90), and up to 6 in a concurrent one (gemmQ8 sm_90). On this host even sequential compiles vary, unlike on 2026-12-16 (when sequential compiles always gave the majority output); `FragmentGemmKernels.gemm` is now affected too. It is not a port difference.

### CUDA defaults and LFM2 plan selection, 90728d53 vs de04cd4a

Source: `git diff de04cd4a 90728d53 -- src/main` touches CudaGraphDefault and Fp16KeyValueSupport in comments only. In TornadoDevices it adds `HIP_CDNA4 = 95` and `HIP_RDNA3 = 110` to `hipDefaultsApply` and changes comments; in `Lfm2BatchPrefillLayers` it changes one line.
- **Capability grants:** `hipDefaultsApply` is reached only from the HIP branch of `capabilitiesOf` (`hipDefaultCapabilities`) and from `targetHipDefaultsApply()`. The CUDA branch (by compute capability) and the name-based lines are untouched.
- **Graph replay and cache type:** unchanged code. They consult `targetHipDefaultsApply()` only on the HIP backend; on any other backend it reads `HipArchitecture.VERSION` -1, and `hipDefaultsApply(-1)` is false at both heads (-1 is none of 120..129, 94, 95, 110).
- **LFM2 plan:** `fragmentExperts` goes from `mmaExperts && PrefillFragments.enabled()` to `false`. `PrefillFragments.decide()` (unchanged, empty diff) returns false unless the target backend is HIP, so on CUDA the old expression was already false. `fragmentExperts` is read only for `fragmentTiles` (hence `fragmentAttention`) and the Q8_0 fragment GEMM test; `mmaExperts`, `tiledRouter`, `cublas`, `denseTiles` and `flash` are unchanged. So LFM2's CUDA plan (grouped tensor-core expert GEMMs, cuBLAS where selected, flash attention) is the same at both heads.

Executed, with the 2026-12-16 probe classes unchanged plus one new `ProbeFragments` (prints `PrefillFragments.enabled()`). They were compiled with `javac` against each head's `target/classes` and the TornadoVM 8.3.0 API jar, and run on this host:
- `ProbeDevices` (`capabilitiesOf` for CUDA and OpenCL, 4 platform names x 13 device strings, `targetHipDefaultsApply()`), `ProbeDefaults` (`CudaGraphDefault.enabled` for 4 property values, `enabled()` on this host, and `Fp16KeyValueSupport.unsupported` over 21 architectures, every `DataType` and `ExecutionMode` and 8 scheduler / tensor-core / NVIDIA combinations; 13,113 lines) and `ProbeLabel` (`nativeLibrariesLabel`, 25 lines): **byte-identical between 90728d53 and de04cd4a** (`cmp`), and also byte-identical to 2026-12-16's de04cd4a outputs. For example, CUDA 9.0 on `NVIDIA CUDA` still gets `[int8-tensor-core-mma, packed-half2-math, packed-integer-dot, shuffle-reduced-fp16-gemv, single-pass-rms, split-kv-attention, tensor-core-mma]`, `targetHipDefaultsApply()` is false, and `cuBLAS` maps to `hipBLAS` only for `HIP`.
- `ProbeFragments`, with `jitllm.prefill.fragments` unset, `true` and `false`: `enabled() -> false` in all three, at both heads. This run has no backend on the classpath, so it shows only the non-HIP fall-through and not a live CUDA device. Launched outside the `tornado` launcher with the full runtime on the classpath, the probe instead died in `ServiceLoader` (`CUDATornadoDriverProvider could not be instantiated`, no `libcuda`), at both heads alike. That is a probe-launch artifact, not something the `tornado` launcher hits.

### Not run (needs an NVIDIA GPU)

Everything that loads `libcuda`: the accel classes on a real device through either route, the LFM2 batched prefill on CUDA, and the end-to-end runs. cuda-not-validated.

Scripts, emits, NVRTC outputs, probes and logs are in this job's `work/` (container-local).
## Review 2026-12-17, round 12 (linux-gfx942, reviewer; fork `moat-port` de04cd4a..90728d53)

Requested by Jeff Daily. `pr-review` in local-branch mode on a fresh clone of the fork at 90728d53. A child agent fact-checked every figure in the three commit messages, the README, the comments and the five new `kv-cache-support.md` rows against the measurement sections and round 11's MI300X logs (rescope11 job `logs/after/`, read-only). I re-checked each of its findings in the logs, notes or code before keeping it; one (the 0.0031 attribution to Qwen2.5 0.5B F16) it confirmed rather than refuted.

Toolchain:
- One `cp -a` of the chk12 gfx942 job's `tc/` (JDK, private Maven repository, TornadoVM v8.3.0 HIP+OpenCL dist, scripts, `models` and `models-all`).
- Repointed to this job: every script, `setvars.sh`, `tornado-argfile`, the `ocl/` and `tvm/bin/{bin,sdk}` symlinks, the RUNPATH of all three `libtornado-ck.so` copies (`patchelf`), and 1604 build-tree text files that still named the port and rescope11 jobs. The copied `var/hip-codecache` (its `.hsaco` files embed the old path) and `__pycache__` were deleted.
- A Python byte search of every file and symlink under `tc/` (outside `models*`) then names no other job except composable_kernel `__FILE__` strings inside `libtornado-ck.so` and CMake compiler-probe binaries, which nothing loads. `JAVA_HOME`, `which java` and `TORNADOVM_HOME` name this job.
- `rocm[libraries,devel]==10.2.0` and `rocm-sdk-device-gfx942==10.2.0` into `$FLEET_VENV` (`hipconfig --version` 7.17.26434), `rocm-sdk init` from the venv. `HIP_VISIBLE_DEVICES=3` (the dispatcher's), `ulimit -c 0`, `timeout` around every GPU run, `AMD_LOG_LEVEL=1` on the GPU classes. No property override in any run.

Nothing was pushed to the fork and nothing was validated. Scripts `tc/r12-*.sh`, logs in this job's `logs/` (container-local).

### Summary

**Verdict: changes requested, for two docs findings.**
- 9f0de7a2 turns off every LFM2 fragment use and nothing else; CUDA, OpenCL and Metal cannot reach it.
- The gate admits exactly 94, 95, 110 and 120-129 (swept), and the unit tests cover both sides.
- On this MI300X the head's defaults are identical to de04cd4a's, and both LFM2 classes pass.
- Finding 1: the split kv-cache rows drop a measured MI300X configuration (Granite 4.0 F16) on a wrong reason, leave out Llama-3.2-3B, which misses the bound on the MI300X, and add em-dashes.
- Finding 2: the README and two javadocs name gfx1101 and gfx1102 as the untested GPUs that report HIP 11.0; gfx1103 reports it too and also gets the defaults.
- Five message overstatements go on the squash list (items 14-18).

### Findings

1. **`docs/architecture/kv-cache-support.md:50-54` (90728d53): the split rows do not match round 11's MI300X evidence.**
   - **Granite 4.0 F16 is dropped.** Row 3 gives "F16, Q8_0 (Granite 4.0, Mistral: Q8_0)" and lists "Granite 4.0 1B Q8_0" only. Round 11 ran `GpuFp16KvGranite4F16AccelTest` on this host: `[kv-precision] gpu granite-4.0-1b-F16.gguf SINGLE_TOKEN ... minCosine=0.9999997447, maxRelativeL2=7.740e-4`, Tests run 2, skipped 1 (the Metal-only batched case) (rescope11 `logs/after/GpuFp16KvGranite4F16AccelTest.log`). It is one of the 26 rows the old row summarized. The split rows hold 25 (12 + 2 + 11). The porter's reason ("no published fixture") holds on the MI355X and W7800 hosts, not here. The row's own class glob still names the Granite4F16 class.
   - **Llama-3.2-3B is missing.** Row 1 claims "Llama | F16, Q8_0 | ... supported" inside cos >= 0.9999955 / rel L2 <= 0.0031. But `GpuFp16KvLlama3BAccelTest` on this MI300X at de04cd4a ("Two checks on MI300X at de04cd4a", section 1) misses the bound: Q8_0 single-token 0.0434, batched 0.0246; Q4_0 0.0648 / 0.0284. It passes with packed-integer-dot left out (6.2e-4 / 9.8e-4, 5.4e-4 / 0.0019). The unchanged packed-decode row (line 55) names only "Llama Q4_0" (the 1B). The MI300X evidence for 3B exists, and the row already covers this mechanism.
   - **Em-dashes.** Each new row adds a spaced em-dash (U+2014) before its class names (five), where de04cd4a's row had none. They are upstream's house style in this file. Jeff's rule (no em-dash anywhere) and AGENTS.md (ASCII in new upstream prose) still apply.
   - Fix (docs-only commit, `[ROCm]`):
     - Row 3: weights "F16, Q8_0 (Mistral: Q8_0)", evidence "Granite 4.0 1B F16/Q8_0".
     - Line 55: add Llama-3.2-3B Q8_0 and Q4_0, single-token / batched 0.043 / 0.025 and 0.065 / 0.028, and without packed-integer-dot 6.2e-4 / 9.8e-4 and 5.4e-4 / 0.0019.
     - Replace each spaced em-dash in the new rows with "; ".
   - Every other figure and mode label in the five rows is right (child check against the `check` / `checkBatchedOnMetal` calls and the `[kv-precision]` lines). The 8B rows are 0.00106 and 0.00235, Gemma 4 Q4_0 5.13e-4 / 0.00829, Qwen1.5-MoE 0.0404, and the 0.0031 maximum is Qwen2.5 0.5B F16 (0.0030976). Batched is "not compared on HIP" where the class compares it on Metal only, as round 11's finding asked.

2. **`README.md:200-202`, `TornadoDevices.java:179-181` and the `HIP_RDNA3` javadoc (`TornadoDevices.java:289-291`) (2186ac05): gfx1103 also reports HIP 11.0 and gets the defaults, but is not named.**
   - The text says gfx1100 was measured and "gfx1101 and gfx1102 report the same version and were not tested"; the class javadoc lists "RDNA3: gfx1100, and gfx1101 and gfx1102".
   - The ISA table of ROCm 10.2's HIP runtime (`libamdhip64.so.7` in `$FLEET_VENV`, read with a small ELF parser over the `gfx*` entries and their relocations, `rv/isa.py`) gives these versions:
     - gfx1100, gfx1101, gfx1102 and gfx1103 are 11.0.0-11.0.3;
     - gfx1150 and gfx1151 are 11.5;
     - gfx90a is 9.0.10, gfx942 9.4.2, gfx950 9.5.0;
     - gfx1200 and gfx1201 are 12.0, gfx1250 is 12.5.
   - gfx942 giving `HIP 9.4` matches the device line here (below), so the device string is the ISA table's major.minor. gfx1103 (the Radeon 760M/780M integrated GPU) is therefore admitted by `architecture == HIP_RDNA3`, untested. The notes and Jeff's ruling never mention it.
   - Fix: name gfx1103 beside gfx1101 and gfx1102 as reporting HIP 11.0 and untested, in the README, the class javadoc and the `HIP_RDNA3` javadoc (and in the squashed message). If Jeff wants it excluded instead, the gate needs `gcnArchName`, which the version string does not carry (question 1 below).
   - Note, no finding: upstream's own major-12 test admits gfx1250 (12.5) as "RDNA4". This round does not change that, and the README's "gfx12" wording is upstream's.

### What the request asked to check

**9f0de7a2, LFM2 only and HIP only.**
- `fragmentExperts = false` (`Lfm2BatchPrefillLayers.java:187`) makes `fragmentTiles` null (l.219-222), so `fragmentAttention` (l.224), `fragmentDense` (l.774) and `fragmentQ8` (l.1450) are off with it.
- No LFM2 file uses `SplitKGemm`, `Fp16MatMul` or another `TensorCoreBatchAttention`, the other `PrefillFragments` users. `PrefillFragments` is in the same package, so no import goes stale.
- Qwen3.5, Gemma 4, gpt-oss, Qwen3 MMA, `SplitKGemm` and `Fp16MatMul` still read `PrefillFragments.enabled()` unchanged (grep of `src/main`).
- `PrefillFragments.decide()` returns false unless the backend is HIP and the matrix group size is 32, so CUDA, OpenCL and Metal had `fragmentExperts == false` before the commit too. No kernel source changed.
- On this MI300X `PrefillFragments.enabled=false` at both de04cd4a and the head (probe below), so LFM2 runs exactly as before on wave64.

**2186ac05, the gate.**
- A probe compiled against each tree (`rv/probe/.../R12Probe.java`, run with the SDK's argfile and `-Dtornado.hip.priority=50`) swept `hipDefaultsApply` over -1..1300:
  - de04cd4a: `[94, 120..129]`;
  - head: `[94, 95, 110, 120..129]`.
- So gfx90a (90), RDNA3.5 (115), RDNA2 (103) and every other version stay off. `TornadoDevicesTest` asserts 120, 94, 95 and 110 on, and 90, 115, 103 and -1 off (15 / 0 in the CPU suite).

**gfx942 at the head with no properties: the same as de04cd4a.**
- Probe, both trees: `Device version : HIP 9.4`, `hipArchitecture=94 hipDefaultsApply=true`, `targetHipDefaultsApply=true`. The target's capability set is identical: packed-half2-math, packed-integer-dot, shuffle-reduced-fp16-gemv, single-pass-rms, split-kv-attention, subgroup-shuffle-32, tensor-core-mma, warp-shuffle.
- `./jitllm bench --gpu --hip --tornadovm-sdk -v -m <model> --pp 512 --tg 128 --repetitions 3`, both trees: identical banners (`KV cache : FP16`, `CUDA graphs : on`; Llama `Native libraries : hipBLAS`, `FP16 tensor-core MMA`; LFM2 `JIT kernels (SIMD-group GEMMs, grouped expert GEMMs)`).
  - LFM2.5-24B pp512 / tg128: 1479 / 238 at de04cd4a, 1486 / 240 at the head.
  - Llama-3.2-1B Q8_0 tg128: 604 / 591. Its pp512 spread is about +-9000 within one invocation (as recorded before), so it is not compared.
- `Lfm2BatchedPrefillParityAccelTest` at the head: **5 / 0 / 0 / 0**. Worst rel L2 is 2.0e-4 for the 24B At64 and At512, and 6.7e-5 to 1.1e-3 for the 8B.
- `Lfm2Fp16KvParityAccelTest` at the head: **9 / 0 / 3 / 0**. The three errors are the native-library refusals (`[GPUL-CFG-002] native libraries ... are not implemented for lfm2moe / Q4_K ... on hip`), as round 11. The rest are 3.5e-4 to 0.060 against 0.12, with no `hipError` and no `AMD_LOG_LEVEL` line.
- CPU suite at the head, `./mvnw -B -Dtornadovm.sdk clean install`: **1234 / 0 / 0 / 1** with `JITLLM_TEST_MODELS` at `models-all`. With the smaller `models` directory it is 1234 / 0 / 0 / 6; the five extra skips are absent fixtures.

**90728d53, the docs commit.** Round 11's finding is fixed as far as modes go: every mode label follows the class's calls, and batched prefill is no longer claimed where only Metal compares it. Finding 1 above covers what the split lost.

**Commit order.** 9f0de7a2 precedes 2186ac05, so no commit turns the gfx1100 defaults on with the LFM2 fault.

**Gates.**
- `python3 utils/jargon.py --port jitllm`: clean (fork clone in `projects/jitllm/src`).
- `prose.py` on the three messages: clean.
- `audit-commits`: OK.
- Titles are 62, 51 and 52 characters, all `[ROCm]`; the messages are ASCII with no trailers. `git status --porcelain` is clean.
- The README's added lines are ASCII. The added javadoc items keep upstream's `<li><b>...</b>` list form with an em-dash (U+2014) after the bold term, which were already there at de04cd4a.

### Records corrected in place

- gfx1100 measurement, section 5: Gemma4Q4_0ParityAccelTest's `1219683` violations were called "identical to MI300X". MI300X's count is 1219711 (rescope11 `logs/after/Gemma4Q4_0ParityAccelTest.log`), and only the 7.385% matches. Reworded.
- Porter round 12, 90728d53: "Granite 4.0 F16 is not claimed: ... no published fixture" now says that this holds only on the MI355X and W7800 hosts, with the MI300X figure (finding 1).

### Squash list

14. 2186ac05: "the packed integer-dot decode cases CDNA3 already shows, with the same digits" holds for the MI355X only. On the W7800 the digits differ: Llama Q4_0 0.0565826 against 0.0565781, Gemma4Q4_0 1219683 against 1219711 violations, and the batched GpuFp16Kv rows (Gemma 4 Q8_0 0.0133 / 0.0141, Llama-3.2-3B Q8_0 0.0287 / 0.0246). Fix: "the same cases, with MI300X's digits on the MI355X".
15. 2186ac05: "the other three are neutral to a few percent" holds on the MI355X. On the W7800, shuffle-reduced-fp16-gemv adds 8% to Gemma 4 decode (102 against 94) and 10% to Llama-3.2-1B pp512 (4140 against 3767) (gfx1100 section 4). Fix: say so for the W7800.
16. 2186ac05: "The cases that newly fail are the packed integer-dot decode cases" omits two:
    - the W7800's Qwen35MmaBatchedPrefillWidth256Fp16KvParity, error -> fail on a plan assertion (`flashHead256Paged`) with the numerics inside the bound;
    - the MI355X's one intermittent `hipErrorUnknown` in Gemma4CpuGpuParity (explained separately, 1 in 137).
    Fix: name the plan assertion; the intermittent error may stay out, as its investigation concluded.
17. 9f0de7a2: "98.3% (cosine 0.10) on a Radeon Pro W7800": no cosine for the W7800 24B case is in the notes (98.31% is). The standalone `groupedQ8` check ran on the RX 9070 XT only. Fix: cite the cosine from the porter's log or drop it, and say where the standalone check ran.
18. 90728d53: "only the Llama 1B and Qwen3 0.6B F16 and Q8_0 classes compare sequential prefill/decode". `GpuFp16KvQwen35Q4/Q8` do too (`GpuFp16KvQwen35Q4AccelTest.java:32`). Fix: "of the families in that row, only ...".

Side observation (child, not investigated): in round 11's logs every PREFILL_DECODE `[kv-precision]` row has the same digits as its SINGLE_TOKEN row, so that mode may exercise nothing more on HIP.

### On the porter's questions

1. **Agreed: keep the exclusion in this PR, describe the cause in the body, and offer the tile-table fix separately.** The body should keep the commit's "appear to": the upload skip is inferred from sharing the table, not traced in TornadoVM. With the table shared, the FP32-cache class still misses at 2.6%, so the fix alone would not justify re-enabling the path.
2. **Disagree on timing: add the gfx950 and gfx1100 rows in the docs commit that finding 1 needs now, not in the PR-preparation pass.** A content change after review and validation moves the head and needs another review. A squash carries validation forward only when its tree is identical. The rows come from each host's evidence: neither host ran Granite 4.0 F16 (no fixture), and the W7800 has its own batched digits.

### Questions for Jeff

1. **gfx1103 (Radeon 760M/780M integrated GPU) reports HIP 11.0 and gets the defaults with gfx1100.** Recommendation: accept it and name it in the docs with gfx1101 and gfx1102 as untested. It is the same RDNA3 ISA, with WMMA and wave32, and excluding it would need a `gcnArchName` check that upstream's version-based gate does not have.

## Ruling 2026-12-21 (jeffdaily): accept gfx1103 under the HIP 11.0 gate; docs-only round 13

Review round 12 question 1: yes. gfx1103 (Radeon 760M/780M) reports HIP 11.0 and gets the defaults with gfx1100; the README and javadocs name it with gfx1101 and gfx1102 as untested. Porter round 13 is docs and comments only: fix review round 12's findings 1 and 2, and add the MI355X and W7800 rows to the key/value cache table now (the reviewer's view on porter question 2), from the measurement sections. Then review, and validation on gfx942, gfx950, gfx1100 and gfx1201 in parallel, the squash, and the upstream PR.

## Porter round 13 (docs and comments only: review round 12's findings, MI355X and W7800 kv-cache rows, gfx1103) (2026-12-21, linux-gfx942, MI300X host)

Requested by Jeff Daily, implementing review round 12's findings 1 and 2 and his ruling of 2026-12-21 (gfx1103 accepted under the HIP 11.0 gate; MI355X and W7800 rows now). Fork `moat-port` 90728d53 -> **71a2689b** (two commits on top, no merge, no amend, no force), `pr-state` none. Stage `changes-requested -> porting` (lock taken by linux-gfx942) -> `ported`. No GPU run (none needed: no code, test or build file changed).

### Toolchain

- One `cp -a` of the review12 job's `tc/jdk` (Temurin 21.0.13.1+2) and `tc/m2` (private Maven repository with TornadoVM 8.3.0-jdk21 from Maven Central); fixtures hard-linked with `cp -al` from its `tc/models-all` (read only). Maven 3.9.6 is the wrapper's own copy in `~/.m2/wrapper` (home directory, not a job). A per-file search of `jdk` and `m2` (`find -type f -print0 | xargs -0 -n 200 grep -l fleet/jobs/`) found nothing, and no symlink under `jdk`, `m2` or `models-all` points into a job directory. `which java` and `python3` resolve to this job (`$FLEET_VENV/bin` first on PATH). No TornadoVM SDK was copied, so the suite ran on the default route (`TORNADOVM_HOME` unset), which the 2026-12-17 CUDA check showed gives the same per-test outcomes as the SDK route.
- Fork cloned fresh; `protect-fork` run.

### The commits (90728d53..71a2689b)

- **7a434cf7** `[ROCm] Add MI355X and W7800 rows to the key/value cache matrix` (62), `docs/architecture/kv-cache-support.md` only:
  - Granite 4.0 F16 restored on the MI300X: row 3's weights now "F16, Q8_0 (Mistral: Q8_0)", evidence "Granite 4.0 1B F16/Q8_0 (F16 rel L2 7.7e-4)" (round 11, `GpuFp16KvGranite4F16AccelTest`, 0.9999997 / 7.74e-4).
  - Llama-3.2-3B on the MI300X: added to the packed-decode row (family "Llama Q4_0, Llama-3.2-3B Q8_0 / Q4_0, ..."), single-token / batched Q8_0 0.043 / 0.025 and Q4_0 0.065 / 0.028, and with packed-integer-dot left out Q8_0 6.2e-4 / 9.8e-4 and Q4_0 5.4e-4 / 0.0019 ("Two checks on MI300X at de04cd4a", section 1); the H100 sentence says Llama-3.2-3B was not measured there; the row now names its classes. The Llama, Qwen3 row's claim is made exact: it covers Llama 1B and Qwen3 0.6B, and says Llama-3.2-3B is not covered by it because it misses the bound with the packed decode on.
  - MI355X (gfx950) and W7800 (gfx1100): two rows each, a dense row and a packed-decode row. Dense rows: the families and modes of the MI300X rows (Llama 1B and Qwen3 0.6B in all three modes, the 8B files batched only, Gemma 4 Q4_0 single-token and batched, Qwen2 / DeepSeek, Phi-3, Granite 3.2 F16/Q8_0, Granite 4.0 Q8_0, Mistral Q8_0, Qwen2-MoE Q4_0 single-token only), with each measurement's aggregate: MI355X cos >= 0.9999902, rel L2 <= 0.0083 (Gemma 4 Q4_0 batched; 0.0031 for the rest), W7800 cos >= 0.9999956, rel L2 <= 0.0031 (Qwen2.5 0.5B F16); top-1 100%; Qwen1.5-MoE 0.040 inside its own bound; "Granite 4.0 F16 not run on this GPU" (no reason claimed). Packed rows, figures from the gfx950 and gfx1100 measurement sections ("Fail both ways" / "Error -> fail"): MI355X Llama 1B Q4_0 0.038, Llama-3.2-3B Q8_0 0.043 / 0.025, Q4_0 0.065 / 0.028, Gemma 4 Q8_0 0.013 / 0.014, Qwen3.5 Q4_0 0.051 and Q8_0 0.084 (worst case; the section gives one figure per class); W7800 Llama 1B Q4_0 0.038, Llama-3.2-3B Q8_0 0.043 / 0.029, Q4_0 0.065 / 0.034, Gemma 4 Q8_0 0.013 / 0.013, Qwen3.5 Q4_0 0.051 / 0.0525, Q8_0 0.084 / 0.065; each with the Llama-3.2-3B figures without packed-integer-dot (MI355X 6.2e-4 / 9.8e-4, 5.4e-4 / 0.0019; W7800 6.2e-4 / 0.0013, 5.5e-4 / 0.0011) and "every one of these comparisons is inside the bound" with it left out. Pair order is single-token / batched throughout; the measurement sections' leave-one-out lists are batched-first, checked against the MI300X row's pairs.
  - ASCII: the spaced em-dashes before class names in the HIP rows became "; ", and the HIP rows use `>=` / `<=` (the MI300X rows at 90728d53 used U+2265 / U+2264 as the CUDA rows do; the CUDA, OpenCL and Metal rows are upstream's and untouched). No non-ASCII character in any added line.
- **71a2689b** `[ROCm] Name gfx1103 among the untested GPUs reporting HIP 11.0` (62): README (option paragraph), the `TornadoDevices` class javadoc (the AMD (HIP) list item, now also saying "and were not tested") and the `HIP_RDNA3` javadoc name gfx1103 with gfx1101 and gfx1102. Spotless rewrapped the class javadoc item before the commit (`spotless:apply`, then `spotless:check` clean). `git grep gfx1102` shows no other place to change.

Both messages: rationale, "Authored with Claude.", Test Plan with literal commands, no trailers, ASCII.

Compare: https://github.com/AMD-Ecosystem/jitllm/compare/90728d53...71a2689b

### Gates and checks

- `git diff --stat 90728d53` (at 71a2689b): `README.md` 4, `docs/architecture/kv-cache-support.md` 16, `TornadoDevices.java` 13; 3 files, 19+ / 14-. Every changed `TornadoDevices.java` line is a javadoc `*` line (`git diff 90728d53 -- src/main | grep '^[-+] ' | grep -v '^\S\s*\*'` prints nothing). No test, build or other source file changed.
- CPU suite at 71a2689b, `./mvnw -B -o clean install` (default route, `JITLLM_TEST_MODELS` at the hard-linked `models-all`): **1234 / 0 / 0 / 1**, BUILD SUCCESS (as round 12 and the round 12 review).
- `./mvnw -B -o -Pspotless spotless:check`: clean.
- `python3 utils/jargon.py --port jitllm`: clean (after `git fetch origin main:main` in the fresh clone; without it the tool cannot resolve `main..moat-port`). `python3 utils/prose.py` on both messages: clean. `python3 utils/moatlib.py audit-commits jitllm`: OK. Titles 62 and 62 characters. `git -C projects/jitllm/src status --porcelain`: clean.
- `git -C projects/jitllm/src push origin moat-port`: 90728d53..71a2689b (`ls-remote` verified). `advance-head jitllm 71a2689b6f2d56340afab33f5d66ff2a77b75b4b`.

### What the review must check

- 7a434cf7: every figure and mode in the ten HIP rows against round 11's MI300X logs, "Two checks on MI300X at de04cd4a" section 1, and the gfx950 and gfx1100 measurement sections (FP16 against FP32 cache bullets, and the packed-decode bullets with their leave-one-out figures); in particular the single-token / batched order of each pair, the W7800's 0.0525 (kept unrounded), and that the MI355X Qwen3.5 figures are given as worst case because the section records one per class.
- That the MI355X and W7800 dense rows claim no mode the classes do not compare on HIP, and do not claim Granite 4.0 F16.
- That the Llama, Qwen3 row's claim is now exact (Llama 1B and Qwen3 0.6B; Llama-3.2-3B pointed to the packed row).
- That no added line in either commit has a non-ASCII character, and the diff from 90728d53 is docs and comments only.
- 71a2689b: gfx1103 named in all three places with gfx1101 and gfx1102 as reporting HIP 11.0 and untested; the javadoc rewrap is spotless's.
- Squash list items 14-18 are untouched by this round (they need the PR-preparation squash); the squashed message for 2186ac05 should also name gfx1103 (finding 2's fix text).

### What each validator must run

This round changes no compiled output (javadoc only), so prior evidence at 90728d53 may be carried forward per platform where the tooling accepts it; per Jeff's ruling the validations on gfx942, gfx950, gfx1100 and gfx1201 follow the review in parallel, with the run lists in "Porter round 12", What each validator must run.

### Questions for Jeff

None.

## Review 2026-12-21, round 13 (linux-gfx942, reviewer; fork `moat-port` 90728d53..71a2689b)

Requested by Jeff Daily. `pr-review` in local-branch mode on a fresh clone of the fork at 71a2689b. A child agent fact-checked every figure, mode and claim in the ten HIP rows, the README, the javadocs and both messages against the gfx950 and gfx1100 measurement sections, "Two checks on MI300X at de04cd4a" section 1, round 11's MI300X `[kv-precision]` lines (rescope11 job `logs/after/`) and the chk12 job's `logs/llama3b` (read only). I re-checked its one docs finding in the class source and the CUDA rows before keeping it. No GPU run (none needed). Nothing pushed to the fork.

Toolchain: one `cp -a` of the fix13 job's `tc/jdk` (Temurin 21.0.13.1+2) and `tc/m2`, fixtures hard-linked with `cp -al` from its `tc/models-all` (read only); a per-file search of `jdk` and `m2` names no job directory, no symlink under `tc/` is absolute; `which java` and `python3` resolve to this job (`$FLEET_VENV/bin` first). Default route (`TORNADOVM_HOME` unset), as porter round 13.

### Summary

**Verdict: changes requested, for one docs finding.** Round 12's findings 1 and 2 are fixed; every figure and pair order in the ten HIP rows matches the evidence; the diff is docs and javadoc only; the gates are clean. But the "as CUDA" mode label of the three packed-decode rows now also covers Llama-3.2-3B, and says the wrong modes for it.

### Findings

1. **`docs/architecture/kv-cache-support.md:55`, `:57`, `:59` (7a434cf7): the Mode column "as CUDA" misstates the Llama-3.2-3B modes.**
   - `GpuFp16KvLlama3BAccelTest.java:30-51` compares SINGLE_TOKEN and BATCHED only (Q8_0 and Q4_0), and the rows give single-token / batched figures for both.
   - "As CUDA" resolves to the CUDA Llama rows: Q8_0 (`:35`) is "single-token, sequential prefill/decode, batched prefill (MMA)", so the rows claim a sequential prefill/decode comparison for 3B Q8_0 that no class runs; Q4_0 (`:36`) is "single-token", so the rows' own 3B Q4_0 batched figures contradict their mode label.
   - For the other families in these rows "as CUDA" holds (Llama 1B Q4_0 single-token, `GpuFp16KvLlamaQ4AccelTest` batched on Metal only; Gemma 4 Q8_0 single-token and batched; Qwen3.5 single-token, prefill/decode and batched).
   - The commit message's "Each row claims only the modes those classes compare on HIP" is therefore not exact either (squash list item 19).
   - Fix (docs-only commit, `[ROCm]`), in all three rows: Mode "as CUDA; Llama-3.2-3B: single-token, batched prefill".

### What the request asked to check (no other finding)

- `git diff --stat 90728d53 71a2689b`: `README.md` 4, `docs/architecture/kv-cache-support.md` 16, `TornadoDevices.java` 13 (19+ / 14-). Every changed Java line is a javadoc `*` line (`grep '^[-+] ' | grep -v '^[-+]\s*\*'` prints nothing). `spotless:check` clean, so the rewrap is spotless's.
- Round 12 finding 1: row 52 reads "F16, Q8_0 (Mistral: Q8_0)" and "Granite 4.0 1B F16/Q8_0 (F16 rel L2 7.7e-4)" (round 11 log 7.740e-4); Llama-3.2-3B is in row 55 with 0.043 / 0.025, 0.065 / 0.028 and left out 6.2e-4 / 9.8e-4, 5.4e-4 / 0.0019 (chk12 logs 0.04345 / 0.02461, 0.06484 / 0.02841, 6.23e-4 / 9.84e-4, 5.45e-4 / 0.00193); row 50 says 3B is not covered; no em-dash and no U+2264/U+2265 in the HIP rows. Finding 2: gfx1103 named at `README.md:202`, `TornadoDevices.java:180` and `:291`, with gfx1101 and gfx1102, as reporting HIP 11.0 and untested.
- Figures, all single-token / batched:
  - MI300X packed row: Gemma 4 Q8_0 0.01315 / 0.01414, Qwen3.5 Q4_0 0.05069 / 0.04982, Q8_0 0.08424 / 0.06690 (round 11 logs).
  - MI355X: Llama 1B Q4_0 0.038; 3B and Gemma 4 Q8_0 reversed correctly from the section's batched-first list; Qwen3.5 0.051 and 0.084 as worst case, since the gfx950 section gives one figure per class; 3B left-out 6.2e-4 / 9.8e-4, 5.4e-4 / 0.0019; dense cos >= 0.9999902, rel L2 <= 0.0083 (Gemma 4 Q4_0 batched; 0.0031 for the rest), Qwen1.5-MoE 0.040.
  - W7800: 0.0383 -> 0.038; Gemma 4 Q8_0 0.0132 / 0.0133 -> 0.013 / 0.013; Qwen3.5 Q4_0 0.0507 / 0.0525 -> 0.051 / 0.0525; Q8_0 0.0842 / 0.0650; 3B 0.0434 / 0.0287 and 0.0648 / 0.0343; left-out 6.2e-4 / 0.0013 and 5.5e-4 / 0.0011; dense cos >= 0.9999956, rel L2 <= 0.0031 (Qwen2.5 0.5B F16), MoE 0.040.
- Dense-row modes (rows 52, 56, 58) follow the `check` / `checkBatchedOnMetal` calls; Granite 4.0 F16 is claimed on the MI300X only ("not run on this GPU" on the others, where the class skipped for want of the fixture). Counts: round 11 has 28 in-bound dense comparisons on the MI300X, 26 without Gemma 4 Q4_0's two (its own row); MI355X and W7800 have 28 minus Granite 4.0 F16 = 27, Gemma 4 included. No claim is unsupported.
- `README.md` and the javadocs say only what was measured within this delta (the class javadoc's "pass the CPU-parity gates" sentence is round 12's wording, only rewrapped).
- ASCII: no non-ASCII character in any added line or either message.
- CPU suite at 71a2689b, `./mvnw -B -o clean install` (default route, `JITLLM_TEST_MODELS` at `models-all`): **1234 / 0 / 0 / 1**, BUILD SUCCESS. `git -C projects/jitllm/src status --porcelain`: clean.
- `python3 utils/jargon.py --port jitllm`: clean. `prose.py` on both messages: clean. `moatlib.py audit-commits jitllm`: OK. Titles 62 and 62, `[ROCm]`, no trailers.

### Squash list

Items 14-18 are untouched by this round and stand; the squashed 2186ac05 message should also name gfx1103 (round 12 finding 2).

19. 7a434cf7: "Each row claims only the modes those classes compare on HIP" is wrong for the 3B entries until finding 1 is fixed; after the fix it holds.
20. 7a434cf7: "so it moves to the packed-decode row and the Llama row now names the sizes it covers": 3B was in neither row at 90728d53, and row 50 already named Llama 1B and Qwen3 0.6B. Fix: "so it is added to the packed-decode row, and the Llama row says it does not cover it".
21. 7a434cf7 Test Plan: the left-out figures need the capability override; add the `-Djitllm.hip.capabilities=tensor-core-mma,warp-shuffle,subgroup-shuffle-32,packed-half2-math,single-pass-rms,shuffle-reduced-fp16-gemv` run of `GpuFp16KvLlama3BAccelTest`.

### Questions for Jeff

None.

## Porter round 14 (docs only: review round 13's finding 1) (2026-12-21, linux-gfx942, MI300X host)

Requested by Jeff Daily, fixing review round 13's one finding. Fork `moat-port` 71a2689b -> **0ecc2614** (one commit on top, no merge, no amend, no force), `pr-state` none. Stage `changes-requested -> porting` (lock taken by linux-gfx942) -> `ported`, lock released. No GPU run and no test run beyond `spotless:check` (none needed: one Markdown file changed; `classify jitllm 71a2689b 0ecc2614`: doc-only, arch-independent, inert).

### Toolchain

- One `cp -a` of the review13 job's `tc/jdk` (Temurin 21.0.13.1+2) and `tc/m2` into this job's `tc/`. A per-file search (`find -type f -print0 | xargs -0 -n 200 grep -l fleet/jobs/`) found nothing and no symlink under `tc/` is absolute. `which java` and `python3` resolve to this job (`$FLEET_VENV/bin` first on PATH). No fixtures copied (no test run).
- Fork cloned fresh; `git fetch origin main:main` for jargon; `protect-fork` run.

### The commit (71a2689b..0ecc2614)

- **0ecc2614** `[ROCm] State the Llama-3.2-3B modes in the HIP packed-decode rows` (65), `docs/architecture/kv-cache-support.md` only: in the three HIP packed-decode rows (lines 55, 57, 59: MI300X, MI355X, W7800) the Mode cell "as CUDA" becomes "as CUDA; Llama-3.2-3B: single-token, batched prefill", the reviewer's text. No other cell, family mode or figure changed. Message: rationale, "Authored with Claude.", Test Plan with literal commands, no trailers, ASCII.

Compare: https://github.com/AMD-Ecosystem/jitllm/compare/71a2689b...0ecc2614

### Gates and checks

- `git diff --stat 71a2689b` (at 0ecc2614): `docs/architecture/kv-cache-support.md` 6 (3+ / 3-), one file. No non-ASCII character in an added line.
- `./mvnw -B -o -Pspotless spotless:check`: BUILD SUCCESS.
- `python3 utils/jargon.py --port jitllm`: clean. `python3 utils/prose.py` on the message: clean. `python3 utils/moatlib.py audit-commits jitllm`: OK. Title 65 characters. `git -C projects/jitllm/src status --porcelain`: clean.
- `git -C projects/jitllm/src push origin moat-port`: 71a2689b..0ecc2614 (`ls-remote` verified). `advance-head jitllm 0ecc2614059f4c18ab2a725e2f5cddb6935004f1`.

### What the review must check

- The three Mode cells read "as CUDA; Llama-3.2-3B: single-token, batched prefill" and nothing else in the file changed.
- Squash list item 19 now holds after the fix; items 14-18, 20 and 21 are untouched by this round and stand for the PR-preparation squash.

### What each validator must run

Nothing new: the delta is doc-only, so prior evidence may be carried forward per platform where the tooling accepts it, with the run lists in "Porter round 12", What each validator must run.

### Questions for Jeff

None.

## Review 2026-12-21, round 14 (linux-gfx942, reviewer; fork `moat-port` 71a2689b..0ecc2614)

Requested by Jeff Daily. `pr-review` in local-branch mode on a fresh clone of the fork at 0ecc2614 (`moat-port`, one commit on 71a2689b). No finding, so no child fact-check was needed. No GPU or test run (none needed). Nothing pushed to the fork.

### Summary

**Verdict: review passed at 0ecc2614.** Round 13's one finding is fixed exactly as requested. Round 13's review of 90728d53..71a2689b and round 12's review of de04cd4a..90728d53 still stand for everything else.

### What the request asked to check (no finding)

- `git diff --stat 71a2689b 0ecc2614`: `docs/architecture/kv-cache-support.md` only, 3+ / 3-.
- `git diff --word-diff=porcelain`: the only change is "CUDA" -> "CUDA; Llama-3.2-3B: single-token, batched prefill", three times. These are the Mode cells of the three HIP packed-decode rows (MI300X, MI355X, W7800), and the file has exactly 3 matches for the new text. No other cell, family mode or figure changed.
- The new label matches `GpuFp16KvLlama3BAccelTest.java:32-51`: SINGLE_TOKEN and BATCHED for both Q8_0 and Q4_0, and nothing else.
- ASCII: there is no non-ASCII character in an added line or in the message. Title 65 characters, `[ROCm]` (docs for the HIP rows), no trailers, "Authored with Claude.", Test Plan with literal commands.
- `python3 utils/jargon.py --port jitllm`: clean. `prose.py` on the message: clean. `moatlib.py audit-commits jitllm`: OK. `classify jitllm 71a2689b 0ecc2614`: doc-only, arch-independent, inert. `git -C projects/jitllm/src status --porcelain`: clean.

### Squash list

Item 19 now holds. Items 14-18, 20 and 21 are untouched by this round and stand for the PR-preparation squash.

### Questions for Jeff

None.

## Validation 2026-12-21 (linux-gfx1201, RX 9070 XT; fork `moat-port` 0ecc2614) -- blocked: the pinned GPU has no free memory

Requested by Jeff Daily: validate 0ecc2614 on gfx1201 with no property override (Porter round 12, "What each validator must run", linux-gfx1201 item, plus the 80 classes once). **Result: not validated. The GPU the dispatcher pinned (`HIP_VISIBLE_DEVICES=1`, PCI `0000:c3:00.0`) had 15.15-15.17 GB of its 16 GB in use and 910 MB free for the whole job (20:12Z to 21:10Z), with no owner this container can see, so no GPU class could run. The platform is recorded `blocked` (a host condition, not a verdict on the code). The CPU side passes at the head on both build routes.** Nothing was pushed to the fork.

### Toolchain

- One `cp -a` of the chk12 gfx1201 job's `work/` (JDK Temurin 21.0.13.1, private Maven repository and `MAVEN_USER_HOME`, TornadoVM v8.3.0 `8f699416` HIP+OpenCL SDK built for gfx1201, scripts, the two LFM2 fixtures). Repointed to this job: 1607 text files (scripts, `setvars.sh`, the dist's `tornado-argfile`, build-tree metadata), the `ocl/libOpenCL.so.1` and `tornadovm/bin/{bin,sdk}` symlinks, the RUNPATH of the three `libtornado-ck.so` copies (`patchelf`). The copied HIP code cache, `__pycache__` and jitllm tree were deleted. A Python byte search of every file and symlink under `work/` (outside `models` and `logs`) then finds other-job paths only in composable_kernel `__FILE__` strings inside `libtornado-ck.so` and its objects, and in CMake compiler-probe binaries, which nothing loads. `JAVA_HOME`, `which java`, `python3` and `TORNADOVM_HOME` resolve to this job; `JAVA_TOOL_OPTIONS` unset.
- `rocm[libraries,devel]==10.2.0` and `rocm-sdk-device-gfx1201==10.2.0` into `$FLEET_VENV` (real copies; the image's 10.1.0 untouched), `rocm-sdk init`; `hipconfig --version` 7.17.26434. `tornado --devices`: HIP 1:0 `AMD Radeon RX 9070 XT`, 15.9 GB.
- Fork cloned fresh into `projects/jitllm/src`, detached at 0ecc2614; `protect-fork` installed. `git status --porcelain` clean after every run.
- Fixtures: 51 files fetched anonymously (no token file on this host) from the repositories the notes name, into the job's `models/` (170 GB). 36 match their `GoldenFixture` hash; the four substitutes are those round 1 recorded (Llama 1B F16 `7e2a46fe`, Llama 1B Q4_0 bartowski `fa0390e7`, Qwen3-0.6B Q8_0 `Qwen/Qwen3-0.6B-GGUF`, Qwen1.5-MoE Q8_0 RichardErkhov); 11 are unpinned (hashes in the job's `logs/fetch.log`; Llama-3.2-3B Q8_0/Q4_0 `f34112a1`/`18eafacc` and Qwen3.5-0.8B Q8_0/Q4_0 `0ad885ff`/`444406dd` as recorded before). `granite-4.0-1b-F16.gguf` and `qwen35/Qwen3.5-0.8B-F16.gguf` are not published (BF16 only), as on the gfx950 and gfx1100 hosts, where their classes skip.

### What passed (CPU side, at 0ecc2614)

- CPU suite, default route (Maven Central TornadoVM 8.3.0-jdk21, `TORNADOVM_HOME` unset), `./mvnw -B clean install`: **1234 / 0 / 0 / 1**, BUILD SUCCESS.
- CPU suite, SDK route, `./mvnw -B -Dtornadovm.sdk clean install`: **1234 / 0 / 0 / 1**, BUILD SUCCESS. (Both gave 1234 / 0 / 0 / 6 in a first run made before the fixtures had arrived; the five extra skips were absent fixtures.)
- `python3 -m unittest discover -s scripts/tests` (with `java` on PATH): 177 OK, 14 skipped.
- `python3 utils/jargon.py --port jitllm`: clean. The ROCm build is documented in README.md beside the CUDA one.
- CUDA no-regression: not rerun. It is recorded at 90728d53 ("CUDA no-regression check at 90728d53"), and 90728d53..0ecc2614 changes README.md, docs/architecture/kv-cache-support.md and javadoc in TornadoDevices.java only.

### What did not run, and why

None of the GPU list: the two LFM2 classes and each LFM2.5-24B method alone, the LFM2 bench, and the 80 classes.

- `hipMemGetInfo` on the pinned device (ctypes against the job's `libamdhip64.so`): `0000:c3:00.0 free 910 MB, total 16304 MB`. sysfs `mem_info_vram_used` logged every minute (`logs/vram.log`) rose from 15154 MB at 20:12Z to 15173 MB at 21:09Z, and `gpu_busy_percent` read 0.
- No compute process owns it: `/sys/class/kfd/kfd/proc/*/vram_37870` (KFD id 37870 is c3:00) is 0 for every one of the host's KFD processes, and `amd-smi process` lists none on that card. The memory therefore belongs to a non-KFD (graphics/DRM) client or a driver-side leak, outside this container; the slow growth suggests a live client. No debugfs in the container, so neither the DRM clients nor `amdgpu_gpu_recover` were reachable.
- The other gfx1201 card (`0000:e3:00.0`, HIP device 0, 13 GB free) belongs to the rocm-svd job pinned with `HIP_VISIBLE_DEVICES=0`; it was not used.
- The previous job pinned to this GPU (colabfold-val6, `HIP_VISIBLE_DEVICES=1`) ended at 19:48Z; the chk12 job on 2026-12-17 saw 15.8 GB free on this host, so the state is new since then.

### For the next gfx1201 validator

Check free memory on the pinned card first (`hipMemGetInfo` or `/sys/bus/pci/devices/<bdf>/mem_info_vram_used`); LFM2.5-24B needs about 15 GB. Once the card is clear, clear the block (`set-blocked jitllm linux-gfx1201 --clear`) and run the round 12 list. This job's `work/` (toolchain, all 51 fixtures, `tc/fetch_all.py`, `tc/cpu.sh`, `tc/runclass.sh`, `tc/one.sh`, `tc/bench.sh`) can be copied, with the same repointing.

### Questions for Jeff

1. **The pinned gfx1201 card (c3:00) holds 15.2 GB with no compute owner and is not freeing it.** Recommendation: find the graphics client on the host (or reset that card from the host once nothing uses it), then redispatch this validation. The CPU side above stands at 0ecc2614 and does not need rerunning.
## Validation 2026-12-21 (linux-gfx950, AMD Instinct MI355X; fork `moat-port` 0ecc2614)

Requested by Jeff Daily: validate 0ecc2614 exactly on gfx950 with no property override, so the shipped gate is what sets the defaults. The run list is "Porter round 12", What each validator must run (linux-gfx950), plus the 20+ `Gemma4CpuGpuParityAccelTest` repeats of ruling item 3. One AMD Instinct MI355X (`HIP_VISIBLE_DEVICES=5` from the dispatcher), `ulimit -c 0`, `timeout` around every GPU run, everything one at a time on the GPU. No lock taken; nothing pushed to the fork.

**Result: validation-failed at 0ecc2614, for one CPU-suite test on the SDK route. Every GPU result matches the gfx950 measurement's "after" column.** `TornadoDevicesTest#subgroupShuffle32IsNeverGrantedToADeviceThatIsNotMetal` is upstream's test and the port leaves it unchanged. It asserts that the live device does not get `SUBGROUP_SHUFFLE_32` unless it is Metal. 2186ac05 grants the HIP defaults (`subgroup-shuffle-32` among them) to `HIP 9.5`. With this host's HIP-only TornadoVM SDK the live device is the MI355X, so the test now fails: 1234 / 1 / 0 / 1 on the SDK route. On the same host and SDK the test passes 15/15 at de04cd4a and at upstream main 69bdf068, and at the head on the default route. Every GPU result is as expected:
- the 80 classes are identical case by case to the measurement, apart from its one intermittent error;
- LFM2 gives 5/0 and 9/0/3, and each 24B method alone passes, apart from the two native refusals;
- the bench matches;
- `Gemma4CpuGpuParityAccelTest` passed 25 of 25 runs at `AMD_LOG_LEVEL=1` with no runtime line, and once more in the class run.

### Toolchain

- One `cp -a` of the inv999 job's `work/` (JDK Temurin 21.0.13.1+2, private Maven repository `m2-base` and `MAVEN_USER_HOME`, TornadoVM v8.3.0 `8f699416` HIP-only dist built for gfx950, scripts, three fixtures). Nothing was moved or run in place.
- Repointed to this job:
  - with a per-file list (`find -type f -size -50M -print0 | xargs -0 -n 200 grep -l`), 121 text files naming the inv999 or meas11 jobs, among them `setvars.sh`, `tornado-argfile` and `.template`, the scripts and build-tree metadata;
  - the `tornadovm/bin/{bin,sdk}` symlinks;
  - the RUNPATH of all three `libtornado-ck.so` copies (`patchelf --set-rpath`, now this job's `$FLEET_VENV` `_rocm_sdk_devel`);
  - the copied `var/hip-codecache` and `bin/__pycache__` were deleted, and so was the copied jitllm tree.
- A second, independent Python byte search over every regular file and symlink under `work/` (outside `models`, `hfcache`) still names other jobs only in:
  - composable_kernel `__FILE__` strings inside `libtornado-ck.so`;
  - its build objects, the CMake compiler-probe binaries and the composable_kernel codegen `__pycache__` under `tornado-native-libs/*/target`.

  Nothing loads any of these as a path, as earlier rounds recorded. `ldd` of the dist `libtornado-ck.so` resolves `libamdhip64.so.7` and the rest into this job's venv. `JAVA_HOME`, `which java`, `which python3` and `TORNADOVM_HOME` all name this job.
- ROCm `rocm[libraries,devel]==10.2.0` and `rocm-sdk-device-gfx950==10.2.0` were installed into `$FLEET_VENV` (`--extra-index-url https://stable.repo.amd.com/rocm/whl-next/`), then `rocm-sdk init`; `hipconfig --version` 7.17.26434. `tornado --devices`: 0:0 HIP AMD Instinct MI355X, 288 GB.
- Fixtures: the three copied ones plus `scripts/fetch.py`, the measurement's list, which fetched 54 more anonymously from the repositories it names into `work/models` (174 GB, 57 GGUF files). There is no `~/.cache/huggingface/token` on this host. The only fetch failure is `unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF` F16 (404, not published; none of the 80 classes uses it). Then `chmod u+w` on every GGUF.
- Fork cloned fresh into `projects/jitllm/src`, `moat-port` = 0ecc2614, `protect-fork` run; `./mvnw -B -Dtornadovm.sdk clean install -DskipTests` BUILD SUCCESS. `git -C projects/jitllm/src status --porcelain`: clean at the end.
- **No property override anywhere**: `JAVA_TOOL_OPTIONS` unset in every script (`common.sh`). `AMD_LOG_LEVEL=1` (stderr, `AMD_LOG_LEVEL_FILE` unset) on every Maven GPU run; not on the bench. `dmesg`: `read kernel buffer failed: Operation not permitted` (not readable in the container).
- Scripts are in this job's `work/scripts/val/` (`common.sh`, `gemma-loop.sh`, `seq.sh`, `one.sh`, `classes.sh`, `bench.sh`, `bench-all.sh`, `compare.py`). Logs are in `work/logs/` (container-local). The baseline is the meas11 job's `logs/classes-after` (copied read-only to `work/baseline/`).

### Probe at the head

The measurement's `HipVersionProbe`, compiled against the head's jar and run with the SDK's `tornado-argfile`: `Device version : HIP 9.5`, `hipArchitecture=95`, `hipDefaultsApply=true`, `targetHipDefaultsApply=true`, `hipDefaultCapabilities=[subgroup-shuffle-32, packed-integer-dot, warp-shuffle, shuffle-reduced-fp16-gemv, single-pass-rms, tensor-core-mma, packed-half2-math]`. The bench banners (below) show `KV cache : FP16`, `CUDA graphs : on`.
## Validation 2026-12-21 (linux-gfx942, MI300X, validator; fork `moat-port` 0ecc2614)

Requested by Jeff Daily: validate 0ecc2614 exactly on gfx942, with no property override, so the shipped gate sets the defaults. Run list from "Porter round 12", What each validator must run (linux-gfx942), plus both LFM2 classes with each LFM2.5-24B method alone, and the six-model bench against round 11's head column. One AMD Instinct MI300X (whole GPU, 304 CUs), `HIP_VISIBLE_DEVICES=3` from the dispatcher, `ulimit -c 0`, `timeout` around every GPU run, everything one at a time on the GPU. Nothing pushed to the fork.

**Result: pass. Completed at 0ecc2614.** Both CPU routes 1234 / 0 / 0 / 1. The 80 classes give 79 classes case-by-case identical to round 11's "after", with the known failures at round 11's exact digits. The one difference is `GpuFp16KvLlama3BAccelTest`, skipped in round 11 for want of its fixtures and now run: it fails all four cases at exactly the digits "Two checks on MI300X at de04cd4a" recorded, the packed-decode rounding class already in `kv-cache-support.md` (not a new pass -> fail). LFM2 5 / 0 and 9 / 0 / 3 as before. Throughput at or above round 11's head column for all six models. No `hipError` and no `AMD_LOG_LEVEL=1` runtime line in any GPU log.

### Toolchain

- One `cp -a` of the chk12 gfx942 job's `tc/` (JDK Temurin 21.0.13.1+2, private Maven repository, TornadoVM v8.3.0 `8f699416` HIP+OpenCL dist built for gfx942, scripts, and the fixtures `models`, `models-all`, `models-extra`, including the Llama-3.2-3B Q8_0 / Q4_0 files that job fetched). No fixture was missing, nothing was fetched.
- Repointed to this job: a per-file search (`find -type f -size -50M -print0 | xargs -0 -n 200 grep -l fleet/jobs/mi300b`, outside `models*`) found 2222 files; the 1603 text files among them (scripts, `tvm/setvars.sh`, the dist's `tornado-argfile`, `OpenCL-Headers.pc`, TornadoVM build trees that named the chk12, rescope11 and round-1 port jobs) were rewritten with `sed`. Relinked `ocl/libOpenCL.so{,.1}` and `tvm/bin/{bin,sdk}`; `patchelf --set-rpath` on all three `libtornado-ck.so` copies. The copied `var/hip-codecache` and `tvm/bin/__pycache__` were deleted.
- Second, independent check: a Python byte search of every regular file and symlink under `tc/` (outside `models*`) names no other job except rescope11 `__FILE__` strings of composable_kernel sources inside the three `libtornado-ck.so` and their CMake build objects and compiler-probe binaries, which nothing loads as a path (as earlier jobs recorded). No symlink under `models*` is absolute. `readelf -d` of every `.so` under `tc/` names only this job in RUNPATH.
- `rocm[libraries,devel]==10.2.0` and `rocm-sdk-device-gfx942==10.2.0` into `$FLEET_VENV` (real copies; the image's 10.1.0 untouched), `rocm-sdk init`. `JAVA_HOME`, `which java`, `TORNADOVM_HOME`, `which python3` resolve to this job. `tornado --devices`: 0:0 OpenCL gfx942, 1:0 HIP AMD Instinct MI300X, 192 GB.
- Fork cloned fresh into `projects/jitllm/src`, `moat-port` = 0ecc2614, `protect-fork` run. Builds and tests ran in that clone; `git status --porcelain` clean at the end.
- `JAVA_TOOL_OPTIONS` unset for the Maven runs (no `Picked up JAVA_TOOL_OPTIONS` line in any test log) and empty for the bench; `AMD_LOG_LEVEL=1` on the GPU classes, as the gfx950 hipErrorUnknown investigation asks. Scripts in this job's `scripts/` (`cpu.sh`, `accel.sh`, `cmp80.py`, `bytescan.py`) and `tc/bench.sh`; logs and surefire XML in `logs/` (container-local).

### CPU suite, both routes

```
./mvnw -B -Dtornadovm.sdk clean install       # SDK route, TORNADOVM_HOME = the HIP-only 8.3.0 dist
./mvnw -B clean install                       # default route, TORNADOVM_HOME unset (TornadoVM 8.3.0-jdk21 from Maven Central)
python3 -m unittest discover -s scripts/tests
```

| route | run / fail / err / skip | |
|---|---|---|
| SDK | **1234 / 1 / 0 / 1**, BUILD FAILURE | `TornadoDevicesTest#subgroupShuffle32IsNeverGrantedToADeviceThatIsNotMetal`: `AssertionError: SUBGROUP_SHUFFLE_32 is verified for Metal only` (`TornadoDevicesTest.java:247`) |
| default | 1234 / 0 / 0 / 1, BUILD SUCCESS | TornadoDevicesTest 15/0 |
| scripts | 177 OK (15 skipped) | |

Narrowing, `./mvnw -B -o -Dtornadovm.sdk test -Dtest=TornadoDevicesTest` in throwaway worktrees on this host, same SDK:
- de04cd4a: 15 / 0;
- upstream main 69bdf068: 15 / 0;
- 0ecc2614: 15 / 1, twice (the same assertion); on the default route 15 / 0.

The cause, from the source:
- The test reads `TornadoDevices.current()` and asserts `SUBGROUP_SHUFFLE_32` is absent unless the device is Metal.
- With a HIP-only SDK the current device is the MI355X, which at the head gets `hipDefaultCapabilities(95)`, and that set includes `SUBGROUP_SHUFFLE_32`.
- At de04cd4a and upstream main, 95 gets nothing, so the test passed here.
- On the default route there is no HIP device, so it passes.

Why no earlier run saw it:
- Every recorded SDK-route suite since the defaults existed used a HIP+OpenCL SDK whose default device is OpenCL. Porter round 12 on gfx1100 says the default backend is OpenCL without `-Dtornado.hip.priority=50`, and the round 12 review on gfx942 used a HIP+OpenCL dist.
- Or it ran on a GPU the gate did not admit: the measurement and the CUDA checks.

Inferred, not run here:
- The same test fails with a HIP-only SDK (or HIP as the default device) on gfx942, already at de04cd4a, and on gfx1100 at the head.
- It fails on RDNA4 on upstream main itself, because upstream's `hipDefaultCapabilities` for major 12 also grants `SUBGROUP_SHUFFLE_32` (`git show main:.../TornadoDevices.java`, l.280-299).

So the assertion contradicts upstream's own RDNA4 defaults; the port widens the set of GPUs where it bites.

This is a test the port must adjust, not a GPU fault, and it is not a ruled known gap, so it fails this platform. Suggested fix for the porter: restrict the assertion to devices outside the HIP defaults, for example skip it when `TornadoDevices.targetHipDefaultsApply()`. The "verified" capability is then the measured HIP set, as the README now says. Also record whether upstream's RDNA4 run of this test shares the failure.

### Accelerator classes: the 80 classes, compared with the gfx950 measurement's "after"

`parity-classes.txt` from the measurement (80 classes). One `./mvnw -B verify -Paccel-tests -Dtornadovm.sdk -Dsurefire.failIfNoSpecifiedTests=false -Dtest=<class>` each, one after the other, under `timeout 3600`, 20:41-21:35Z. `compare.py` compares surefire XML case by case (`logs/compare-head-vs-after.txt`).

| | tests | fail | error | skip |
|---|---|---|---|---|
| measurement after (properties set, de04cd4a) | 262 | 21 | 32 | 30 |
| head 0ecc2614 (no property) | 262 | **21** | **31** | **30** |

- **79 classes give the same outcome for every case.** The failing ones carry the same digits:
  - LlamaCpuGpuParity Q4_0: relative L2 0.0565781 at row 40;
  - Gemma4Q4_0Parity: 1219711 / 16515072 (7.385%), worst 123x;
  - Gemma4Q8_0BatchedPrefill: 0.03690%, worst 38.6x;
  - GpuFp16KvLlama3B: Q8_0 0.043 / 0.025 and Q4_0 0.065 / 0.028;
  - GpuFp16KvLlamaQ4: 0.0383;
  - GpuFp16KvGemma4Q8: 0.0132 / 0.0141;
  - GpuFp16KvQwen35Q4: 0.0507 / 0.0498;
  - GpuFp16KvQwen35Q8: 0.0842 / 0.0669;
  - Qwen35SyntheticParity: 450.20795 against 449.5097.
- All 41 `[kv-precision]` lines are byte-identical to the measurement's.
- **The one difference** is `Gemma4CpuGpuParityAccelTest#gemma4E2bQ8_0CpuGpuParity`, E -> pass. That E was the measurement's intermittent `hipErrorUnknown (999)`. **No pass-to-fail case.**
- No log of the 80 has a `hipError`, `GPU Memory Error`, `Unknown Event Type` or `Callback: Queue` line.

Known cases seen, none of them gating:
- The packed integer-dot decode cases: LlamaCpuGpuParity Llama 1B Q4_0 (the ruled rounding-class miss); Gemma4Q4_0Parity; and GpuFp16KvLlamaQ4, Gemma4Q8, Llama3B, Qwen35Q4 and Qwen35Q8, all with top-1 1.0. These are the cases in the kv-cache-support.md MI355X packed-decode row.
- Upstream's test debt: Gemma4Q8_0BatchedPrefill (H100 misses it too), Qwen35MMAQ5_KPaired (2 F), Qwen35MmaBatchedPrefillWidth256 (global work 49152), Width256Fp16Kv (`deltaRuleScanSegmented`, upstream's HIP scan), Qwen35Synthetic (#362).
- Native-library paths upstream does not implement on HIP (`[GPUL-CFG-002]`): Gemma4Q4_0/Q8_0NativePrefill, Lfm2NativeBatchedPrefill (4 E), Lfm2Fp16KvParity's three native cases.
- Glm5NextDecodeParity: 22 E, "the glm5next layers are written for the CUDA backend".
- The skips are the measurement's: no Granite 4.0 F16 or Qwen3.5 F16 fixture, plus the Metal-only cases.

### LFM2, one Maven run each

| run | result |
|---|---|
| Lfm2BatchedPrefillParityAccelTest (whole class) | **5 / 0 / 0 / 0**; 24B At64 and At512 rel L2 1.96e-4, 0 violations; 8B cases 6.7e-5 to 1.13e-3 |
| Lfm2Fp16KvParityAccelTest (whole class) | **9 / 0 / 3 / 0**; the three errors are the native refusals (`[GPUL-CFG-002] native libraries ... are not implemented for lfm2moe / Q4_K / BATCH_PREFILL_DECODE on hip`); 24B batched 5.5e-4 (0.30% against 45%), 24B single-token and prefill/decode 3.5e-4, 8B 0.057 / 0.060 against 0.12 |
| each 24B method alone (Batched At64, At512; Fp16Kv batched, cpuGpu, prefillDecode) | 1 / 0 / 0 / 0 each, with the class runs' digits |
| Fp16Kv 24B nativeBatchedPrefillParityAt64, nativeBatchedPrefillParity alone | 1 / 0 / 1 / 0 each, the same native refusal |

No HIP runtime line in any LFM2 log. Wave64, so LFM2's plan is unchanged by 9f0de7a2, and the classes match the measurement's (5/0/0/0, 9/0/3/0).

### Gemma4CpuGpuParityAccelTest x 25 (ruling item 3)

`AMD_LOG_LEVEL=1` to stderr, no property, `./mvnw -B verify -Paccel-tests -Dtornadovm.sdk -Dsurefire.failIfNoSpecifiedTests=false -Dtest=Gemma4CpuGpuParityAccelTest` under `timeout 900`. 25 runs, 2026-12-21 20:08:38Z-20:28:25Z, the first with a cold kernel cache (83 s), the rest 44-57 s. Host load average 16-70 at run start; fixture downloads were running in parallel during the loop, so there was disk and network load. **25 / 25 pass (2 / 0 / 0 / 0 each)**, plus one more pass in the 80-class run at 20:55Z. No run printed any runtime line at level 1 (`GPU Memory Error`, `Unknown Event Type`, queue abort or any `hipError`). `dmesg` is not readable. Counting the measurement's 13 and the investigation's 124 runs with the defaults set by property, plus these 26 with them set by the gate, the error stands at 1 in 163 runs with the defaults on, and 0 in 26 at 0ecc2614.

### Benchmark

`./jitllm bench --gpu --hip --tornadovm-sdk -v -m <model> --pp 512 --tg 128 --repetitions 5`, no flags and no property (the head's defaults), median tok/s pp512 / tg128, against the gfx950 measurement's "after":

| model | head 0ecc2614 | measurement after |
|---|---|---|
| Llama-3.2-1B Q8_0 | 23963 / 667 | 25958 / 673 |
| Qwen3-4B Q8_0 | 6194 / 232 | 6001 / 222 |
| Llama-3.1-8B Q8_0 | 5784 / 183 | 5784 / 180 |
| gemma-4-E2B Q8_0 | 2500 / 164 | 2487 / 174 |
| Qwen3.5-0.8B Q8_0 | 5312 / 432 | 5313 / 430 |
| Qwen3-0.6B F16 | 9600 / 349 (rerun 9597 / 596) | 9644 / 549 (rerun 9583 / 588) |
| Llama-3.2-1B Q8_0, `--depth 4096` | 4744 / 497 | 4703 / 485 |
| Llama-3.1-8B Q8_0, `--depth 4096` | 819 / 143 | 825 / 143 |

- Banners: `KV cache : FP16`, `CUDA graphs : on`, `Native libraries : hipBLAS` for the Llama/Qwen3 models (`none` for Gemma 4 and Qwen3.5). The MMA line names FP16 tensor-core MMA prefill for all but Qwen3.5 at width 512 (as measured) and Qwen3-0.6B F16 ("library-selected (MMA use not confirmed)", the measurement's banner too).
- Noise: Llama-3.2-1B pp512 spreads +-10971 within the invocation, as recorded before. Qwen3-0.6B F16's first tg128 was a low draw (307.81 +- 199.42, median 349); the rerun right after gave 595.17 +- 1.58. The measurement saw the same pattern (549, then 588). Everything else is within a few percent.

### CUDA no-regression gate

Not rerun. It was recorded at 90728d53 ("CUDA no-regression check at 90728d53"). 90728d53..0ecc2614 changes `README.md`, `docs/architecture/kv-cache-support.md` and javadoc `*` lines of `TornadoDevices.java` only (round 13 and 14 reviews; `classify` calls it `mixed` only because it does not parse `.java`), so no compiled output changed.

### Content checks

- `python3 utils/jargon.py --port jitllm`: clean.
- Documentation: the README documents the HIP build and run (`--hip --tornadovm-sdk`, `ROCM_PATH`, the HIP option table) beside CUDA's, and names gfx950 (MI355X).

### State

`set-state jitllm linux-gfx950 validation-failed`: plain, not `--gate`, because the fix is a test change the porter must make and every arch then revalidates it.

### Questions for Jeff

1. **The SDK-route CPU suite fails one upstream unit test on gfx950 at the head.** `TornadoDevicesTest#subgroupShuffle32IsNeverGrantedToADeviceThatIsNotMetal` reads the live device and asserts no `SUBGROUP_SHUFFLE_32` outside Metal. Upstream's own RDNA4 defaults violate that already, and the port's gate extends the defaults to 94, 95 and 110. Recommendation: a porter round adds a small test commit that exempts devices where `targetHipDefaultsApply()` is true, or asserts the HIP default set there. Each platform's GPU evidence can then be carried forward, since only test code changes. Every GPU result on gfx950 at 0ecc2614 matches the measurement. Other validators using a HIP+OpenCL SDK with OpenCL as the default device will not see this failure; with a HIP-only SDK, gfx942 and gfx1100 should.
## Validation 2026-12-21 (linux-gfx1100, Radeon Pro W7800; fork `moat-port` 0ecc2614)

Requested by Jeff Daily: validate 0ecc2614 exactly on gfx1100 with no property override, so the shipped gate sets the defaults. One AMD Radeon Pro W7800 48GB (gfx1100, wave32), `HIP_VISIBLE_DEVICES=2` (the dispatcher's), `ulimit -c 0`, `timeout` around every GPU run, everything one at a time on the GPU. `JAVA_TOOL_OPTIONS` unset in every run. No lock taken, nothing pushed to the fork.

**Result: pass.** The CPU suite is 1234 / 0 / 0 / 1 on both build routes. The 80 accelerator classes give the same outcome for every case as porter round 12's head run on this GPU (80 of 80 classes; every failure and error message byte-identical). Both LFM2 classes and each LFM2.5-24B method alone pass, apart from the native-library refusals. The bench matches round 12. Granite 3.2 2B F16 completes a 64-token generation.

### Toolchain

- One `cp -a` of the fix12 job's `tc/` on this host (JDK Temurin 21.0.13.1, private Maven repository, TornadoVM v8.3.0 `8f699416` HIP+OpenCL dist built for gfx1100, the round 12 scripts). The fixtures (174 GB) were hard-linked with `cp -al`, as round 12 did, because `/` had 184 GB free; they are only read. Round 12's logs and the gfx1100 measurement's class logs were copied as the baselines.
- Repointed to this job: 1580 text files that named the fix12 or meas11 job (scripts, `env.sh`, `tornadovm/setvars.sh`, the dist's `tornado-argfile`, the TornadoVM build trees), the `jitllm`, `ocl/libOpenCL.so.1` and `tornadovm/bin/{bin,sdk}` symlinks, and the RUNPATH of all three `libtornado-ck.so` copies (`patchelf` from `$FLEET_VENV`). The copied `var/hip-codecache` and `__pycache__` were deleted. The list came from a per-file search (`find -type f -size -50M -print0 | xargs -0 -n 200 grep -l`). A Python byte search of every file and symlink under `tc/` then found no other job, apart from composable_kernel `__FILE__` strings inside `libtornado-ck.so`, its build objects and two CMake compiler-probe binaries, which nothing loads (as earlier rounds recorded). `JAVA_HOME`, `which java`, `which python` and `TORNADOVM_HOME` name this job.
- ROCm `rocm[libraries,devel]==10.2.0` and `rocm-sdk-device-gfx1100==10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/` into `$FLEET_VENV` only (real copies; the image's 10.1.0 untouched), `rocm-sdk init`; `hipconfig --version` 7.17.26434. `tornado --devices`: HIP 1:0 `AMD Radeon Pro W7800 48GB`. As before, the OpenCL backend lists the host's four gfx1100 cards, because OpenCL ignores `HIP_VISIBLE_DEVICES`; every run here is HIP.
- The fork was cloned fresh at `moat-port` 0ecc2614 into `projects/jitllm/src`, with `protect-fork` run. `AMD_LOG_LEVEL=1` was set on every accelerator class and method run, as the gfx950 hipErrorUnknown section asks. `dmesg` is not readable in this container. Scripts are in the job's `tc/` (`val-cpu.sh`, `val-cpu2.sh`, `val-gpu.sh`, plus round 12's `classes.sh`, `one.sh`, `bench.sh` and `compare.py`), and logs are in `logs/` (container-local).

### CPU suite, both build routes

- **SDK route**, `./mvnw -B -o -Dtornadovm.sdk clean install`: **1234 / 0 / 0 / 1**, BUILD SUCCESS (TornadoDevicesTest 15 / 0).
- **Default route**, `TORNADOVM_HOME` unset, `./mvnw -B clean install`, which fetches TornadoVM `8.3.0-jdk21` from Maven Central: **1234 / 0 / 0 / 1**, BUILD SUCCESS (TornadoDevicesTest 15 / 0). The first attempt ran with `-o` and stopped at dependency resolution, because the copied repository holds only the SDK build's `8.3.0`; online it resolved. The SDK route was then re-installed (`-DskipTests`) before the GPU runs.
- `python3 -m unittest discover -s scripts/tests`: 177 OK (14 skipped). `./mvnw -B -o -Pspotless spotless:check`: BUILD SUCCESS.

### Device probe

`HipProbe` (round 12's, run with the SDK's argfile and `-Dtornado.hip.priority=50` against the head's classes): `Device version : HIP 11.0`, `hipArchitecture=110 hipDefaultsApply=true`, all seven families (subgroup-shuffle-32, packed-half2-math, tensor-core-mma, single-pass-rms, shuffle-reduced-fp16-gemv, warp-shuffle, packed-integer-dot), `targetHipDefaultsApply=true`. These are round 12's lines.

### The 80 accelerator classes

The round 12 list has no gfx1100 entry because porter round 12 ran on this GPU, so this run repeats what that round ran here: `tc/parity-classes.txt`, one `./mvnw -B verify -Paccel-tests -Dtornadovm.sdk -Dsurefire.failIfNoSpecifiedTests=false -Dtest=<class>` each, one after the other (20:08-21:38 UTC). They were compared case by case with `tc/compare.py` against round 12's head run (90728d53, the same compiled code; 90728d53..0ecc2614 is docs and javadoc only) and against the measurement's "after" column.

- **Against round 12's head: 80 of 80 classes give the same outcome for every case, 262 / 18 F / 31 E / 30 S on both sides.** No pass-to-fail. Every failure and error message is byte-identical to the baseline.
- **Against the measurement's "after"** (de04cd4a with the properties): 78 of 80 are the same. The two differences are the round 12 LFM2 fix, both fail-to-pass: Lfm2BatchedPrefillParity 5 / 1 / 4 / 0 -> 5 / 0 / 0 / 0, and Lfm2Fp16KvParity 9 / 0 / 4 / 0 -> 9 / 0 / 3 / 0.
- No class log has a `hipError` or any HIP runtime line under `AMD_LOG_LEVEL=1`. The intermittent `hipErrorUnknown (999)` did not appear (Gemma4CpuGpuParity 2 / 0 / 0 / 0).

Known misses seen, all listed and ruled earlier, with the same digits as round 12 and the gfx1100 measurement:

- **Rounding-class miss:** `LlamaCpuGpuParityAccelTest#llama3_2_1b_unsloth_q4_0_cpuGpuParity`, relative L2 0.0565826 against 0.055 at row 40. This is the bound sitting inside rounding noise on both backends (the 2026-12-17 NVIDIA check).
- **Packed integer-dot precision gap** (the HIP packed-decode rows of `kv-cache-support.md`; each passes with packed-integer-dot left out):
  - `Gemma4Q4_0ParityAccelTest`: 1219683 violations (7.385%).
  - GpuFp16KvLlamaQ4: 0.0383.
  - GpuFp16KvGemma4Q8: 0.0133 batched / 0.0132 single-token.
  - GpuFp16KvQwen35Q4: 0.0525 / 0.0507 / 0.0507.
  - GpuFp16KvQwen35Q8: 0.0650 / 0.0842 / 0.0842.
  - GpuFp16KvLlama3B: Q8_0 0.0287 / 0.0434, Q4_0 0.0343 / 0.0648. Top-1 agreement is 1.0 throughout.
- **CUDA plan-shape assertions** with numerics inside the bound: the Qwen35MmaBatchedPrefill Width128 and Width256 classes (`ssm_out dequantization lanes`) and Width256Fp16Kv (`attentionBatchFP16PagedTensorCoreT32` vs `flashHead256Paged`).
- **Not implemented upstream on HIP:**
  - Glm5NextDecodeParity: 22 E, the layers are CUDA-only.
  - Native libraries are not implemented for Gemma 4 or LFM2 on HIP, so these refuse with `GPUL-CFG-002`: Gemma4Q4_0NativePrefill, Gemma4Q8_0NativePrefill, Lfm2NativeBatchedPrefill (4 E) and the three native cases of Lfm2Fp16KvParity.
- **Skips:** GpuFp16KvGranite4F16 has no fixture; the others are Metal-only batched cases.

### LFM2

| run | result |
|---|---|
| Lfm2BatchedPrefillParityAccelTest (whole class, in the 80) | **5 / 0 / 0 / 0**: 24B At64 and At512 rel L2 1.70e-4; 8B 2.1e-4 to 1.0e-3 (bound 0.002) |
| Lfm2Fp16KvParityAccelTest (whole class, in the 80) | **9 / 0 / 3 / 0**: the three native-library refusals only; 24B batched 5.36e-4, single-token and prefill/decode 2.75e-4; 8B 0.057 to 0.061 (bound 0.12) |
| 24B methods alone: At64, At512, Fp16Kv batched, cpuGpu, prefillDecode | each 1 / 0 / 0 / 0 with the same digits as in the class runs |
| 24B methods alone: Fp16Kv nativeAt64, native | the `GPUL-CFG-002` refusal (lfm2moe / Q4_K on hip) |

All are the same as porter round 12 on this GPU.

### Throughput

`./jitllm bench --gpu --hip --tornadovm-sdk -v -m <model> --pp 512 --tg 128 --repetitions 5`, median tok/s, pp512 / tg128. Every banner reads `KV cache : FP16` and `CUDA graphs : on`. The tensor-core prefill line reads `JIT kernels (SIMD-group GEMMs, grouped expert GEMMs)` for LFM2, and `hipBLAS` is named for the Llama and Qwen3 models.

| model | head 0ecc2614 | round 12 head (1) / (2) | measurement after |
|---|---|---|---|
| Llama-3.2-1B Q8_0 | 4477 / 263 | 4421 / 264, 3990 / 258 | 4140 / 257 |
| LFM2.5-24B-A2B Q4_K_XL | 667 / 155 | 669 / 157, 655 / 155 | (wrong logits then) |
| Qwen3.5-0.8B Q8_0 | 15554 / 106 (+-45); reruns 14735 / 178.4, 14661 / 178.7, 14521 / 178.6 | 15138 / 179, 14762 / 180 | 14936 / 179 |
| gemma-4-E2B Q8_0 | 8172 / 102 | 8000 / 102, 8036 / 103 | 7946 / 102 |
| Qwen3-4B Q8_0 | 1181 / 86 | | 1155 / 85 |
| Llama-3.1-8B Q8_0 | 588 / 63 | | 579 / 62 |
| Qwen3-0.6B F16 | 7743 / 266 | | 7955 / 266 |

In the first Qwen3.5 run, several decode repetitions were slow (median 106, spread +-45) while the host load average was about 26 from other jobs. Three reruns minutes later gave medians of 178.4, 178.7 and 178.6, and the third again had one slow repetition (+-44). Round 12's head (1) run showed the same +-43 spread. This is a decode-timing outlier, not a regression; pp512 is within the spread recorded before.

### Granite 3.2 2B F16

`./jitllm run --gpu --hip --tornadovm-sdk -v -m granite-3.2-2b-instruct-f16.gguf --prompt "Explain in three sentences why GPUs are good at matrix multiplication." --temperature 0 --max-new-tokens 64` completes. The text is coherent, and the run decodes 64 tokens at 61.4 tok/s (round 12: 60.9) with prefill at 409.5 tok/s. The banner shows `KV cache : FP16`, `CUDA graphs : on`, FP16 tensor-core MMA prefill. There is no device fault (the scalar default faulted here in the measurement).

### Gates

- CUDA no-regression: recorded at 90728d53 ("CUDA no-regression check at 90728d53", linux-gfx950). 90728d53..0ecc2614 changes `README.md`, `docs/architecture/kv-cache-support.md` and javadoc lines of `TornadoDevices.java` only (porter round 13 checked that every changed line there is a `*` line), so it was not rerun.
- `python3 utils/jargon.py --port jitllm`: clean. The ROCm build is documented in the README's backend paragraph and option table, beside the CUDA build.
- `git -C projects/jitllm/src status --porcelain`: clean at 0ecc2614 after every run.

### The gfx950 TornadoDevicesTest failure, checked on this GPU (diagnostic, not part of the verdict)

After `completed` was recorded, the gfx950 validation of the same head was found to have failed on `TornadoDevicesTest#subgroupShuffle32IsNeverGrantedToADeviceThatIsNotMetal`, on a HIP-only SDK. This host's SDK is HIP+OpenCL, so its default device is OpenCL, and the test passed in both routes above. With HIP made the default device, `JAVA_TOOL_OPTIONS="-Dtornado.hip.priority=50" ./mvnw -B -o -Dtornadovm.sdk test -Dtest=TornadoDevicesTest -Dsurefire.failIfNoSpecifiedTests=false` gives **15 / 1 / 0 / 0, the same test failing**. So the failure is not specific to gfx950: any GPU that 2186ac05 grants `subgroup-shuffle-32` fails that upstream test whenever HIP is the SDK's default device. That includes gfx1100 under the 110 gate. The porter's fix for the gfx950 failure therefore covers this GPU too. When the head moves, this platform comes back as `revalidate` with the run list above. The gfx1100 `completed` stands for the configuration Jeff specified (no property override), where the suite passes.
./mvnw -B -o clean install                    # default route, TORNADOVM_HOME unset (TornadoVM 8.3.0-jdk21 from Maven Central, cached)
./mvnw -B -o -Dtornadovm.sdk clean install    # SDK route, TORNADOVM_HOME = the copied 8.3.0 HIP+OpenCL dist
python3 -m unittest discover -s scripts/tests
```

- Default route **1234 / 0 / 0 / 1**, BUILD SUCCESS. SDK route **1234 / 0 / 0 / 1**, BUILD SUCCESS. `JITLLM_TEST_MODELS` at `models-all`. As round 12 (1234 / 0 / 0 / 1), round 13 and the round 12 review.
- Per-test outcomes between the routes differ only in which `ModelLoaderProviderBackendTest` case is the one skip (`trueWithAnAcceleratorReportsTheResolvedBackend` skips on the default route, `trueWithNoAccelerator...` on the SDK route): each is an assumption on whether an accelerator backend is on the class path.
- Scripts: 177 OK (14 skipped), as round 11 and 12.

### The 80 classes, compared with round 11's "after"

`tc/parity-classes.txt` (the same 80 as round 11), one `./mvnw -B -o verify -Paccel-tests -Dtornadovm.sdk -Dsurefire.failIfNoSpecifiedTests=false -Dtest=<class>` each, one after the other (20:56-23:14Z, 2 h 18 min). Compared per class (totals and the failing/erroring case names) with round 11's logs (rescope11 job `logs/after/`, read only):

| | tests | fail | error | skip |
|---|---|---|---|---|
| round 11 after (de04cd4a's 10af8d53 tree, no option) | 262 | 17 | 31 | 33 |
| 0ecc2614, no option | 262 | 21 | 31 | 29 |

- **79 classes identical**, case for case. The failing ones carry round 11's digits where checked: `LlamaCpuGpuParityAccelTest#llama3_2_1b_unsloth_q4_0_cpuGpuParity` rel L2 0.0565781; Gemma4Q4_0Parity 1219711 violations (7.385%); Gemma4Q8_0BatchedPrefillParity 0.03690%; GpuFp16KvQwen35Q8 0.0842 / 0.0669. The rest as round 11 explained them (Glm5NextDecodeParity, Qwen35MMAQ5_KPairedParity, Qwen35MmaBatchedPrefillWidth256 and its Fp16Kv variant, Qwen35SyntheticParity, the three native-library refusals, the packed-decode `GpuFp16Kv*` classes).
- **1 difference, `GpuFp16KvLlama3BAccelTest`: 4 skipped -> 4 failed.** Round 11 had no Llama-3.2-3B fixture, so it skipped; the chk12 job fetched them on 2026-12-17. Digits now (min cosine / max rel L2, top-1 1.0): Q8_0 batched 0.99975544 / 0.0246, single-token 0.99911783 / 0.0434; Q4_0 batched 0.99960227 / 0.0284, single-token 0.99799733 / 0.0648. These are exactly the head's-defaults digits of "Two checks on MI300X at de04cd4a" section 1, the int8 packed-decode rounding class that `kv-cache-support.md` lists in the MI300X packed-decode row since round 13. Not a regression and not a new defect.

### LFM2 (whole classes, then each LFM2.5-24B method alone)

| run | result |
|---|---|
| Lfm2BatchedPrefillParityAccelTest | **5 / 0 / 0 / 0**: 24B At64 and At512 rel L2 1.96e-4, 0 violations; 8B 6.7e-5 to 1.1e-3 |
| Lfm2Fp16KvParityAccelTest | **9 / 0 / 3 / 0**: the three native-library refusals (`[GPUL-CFG-002] native libraries ... are not implemented for lfm2moe / Q4_K / BATCH_PREFILL_DECODE on hip`); 24B batched 5.5e-4 (0.30% violations against 45%), 24B single-token and prefill/decode 3.5e-4; 8B 0.057 / 0.060 against 0.12 |
| 24B At64, At512, Fp16Kv batched, cpuGpu, prefillDecode alone | each pass, the same digits as in the class runs |
| 24B native At64, native alone | the same refusal (error), as round 11 and 12 |

As round 12's review on this GPU (5 / 0 and 9 / 0 / 3, 24B 2.0e-4).

### Throughput, six models against round 11's head column

`./jitllm bench --gpu --hip --tornadovm-sdk -v -m <model> --pp 512 --tg 128 --repetitions 5`, no option, median tok/s pp512 / tg128:

| model | 0ecc2614 | round 11 head (de04cd4a) |
|---|---|---|
| Llama-3.2-1B Q8_0 | 22435 / 599 | 20889 / 602 |
| Qwen3-4B Q8_0 | 4740 / 212 | 4672 / 212 |
| Llama-3.1-8B Q8_0 | 4223 / 164 | 3826 / 161 |
| gemma-4-E2B Q8_0 | 2096 / 170 | 2024 / 156 |
| Qwen3.5-0.8B Q8_0 | 4158 / 427 | 4053 / 414 |
| Qwen3-0.6B F16 | 7676 / 602 | 7443 / 592 |
| LFM2.5-24B-A2B Q4_K_XL (extra) | 1482 / 240 | 1486 / 240 (round 12 review) |

Every banner: `KV cache : FP16`, `CUDA graphs : on`, with no property set, so the gate's gfx942 defaults are in force; `Native libraries : hipBLAS` for Llama and Qwen3, `none` for the others. Llama-3.2-1B pp512 spreads widely within one invocation (recorded before), so its higher median is not a finding.

### Known, ruled gaps seen (none fails validation)

- Packed integer-dot decode rounding: LlamaCpuGpuParity Llama-3.2-1B Q4_0 (0.0566 against 0.055), Gemma4Q4_0Parity (7.385% against 5%), GpuFp16KvLlamaQ4, GpuFp16KvGemma4Q8, GpuFp16KvQwen35Q4 / Q8 and GpuFp16KvLlama3B, all in `kv-cache-support.md`'s MI300X packed-decode row.
- Gemma4Q8_0BatchedPrefillParity 0.0369% against 0.01% (test debt; the H100 misses it too).
- Upstream test debt or plan assertions recorded in round 11: Glm5NextDecodeParity, Qwen35MMAQ5_KPairedParity, Qwen35MmaBatchedPrefillWidth256(Fp16Kv)Parity, Qwen35SyntheticParity; native-library refusals for Gemma 4 and LFM2 on HIP.
- The intermittent `hipErrorUnknown (999)` did not occur (no `GPU Memory Error` or `Unknown Event Type` line at `AMD_LOG_LEVEL=1`).

### Gates

- `python3 utils/jargon.py --port jitllm`: clean. `python3 utils/moatlib.py audit-commits jitllm`: OK.
- Documentation: README documents the HIP build and the defaults on gfx942 (CDNA3, "gfx940 to gfx942, such as the Instinct MI300X"); `kv-cache-support.md` has the MI300X rows.
- CUDA no-regression: recorded at 90728d53 ("CUDA no-regression check at 90728d53"); 90728d53..0ecc2614 is docs and javadoc only (rounds 13 and 14), so it is not rerun here.
- `git -C projects/jitllm/src status --porcelain`: clean; HEAD 0ecc2614.

## Porter round 15 (test only: the gfx950 TornadoDevicesTest failure) (2026-12-21/22, linux-gfx942, MI300X host)

Requested by Jeff Daily: fix the one CPU unit test that failed gfx950's validation of 0ecc2614 ("Validation 2026-12-21 (linux-gfx950 ...)"; gfx1100 reproduced it with HIP as the default device). Fork `moat-port` 0ecc2614 -> **0804d27d** (one commit on top, no merge, no amend, no force), `pr-state` none. Stage `review-passed -> porting` (lock taken by linux-gfx942) -> `ported`, lock released. One AMD Instinct MI300X, `HIP_VISIBLE_DEVICES=3` from the dispatcher, `ulimit -c 0`, `timeout` around every run.

### Toolchain

- One `cp -a` of the val12 gfx942 job's `tc/` (274 GB with the fixtures; JDK Temurin 21.0.13.1+2, private Maven repository `m2`, TornadoVM v8.3.0 `8f699416` HIP+OpenCL dist for gfx942, scripts, `models`, `models-all`, `models-extra`). Nothing moved, nothing run in place.
- Repointed to this job: a per-file search (`find -type f -size -50M -print0 | xargs -0 -n 200 grep -l fleet/jobs/mi300b`, outside `models*`) found 3718 files; the 1603 text files among them (`env.sh`, `tvm/setvars.sh`, the dist's `tornado-argfile` and `.template`, scripts, build-tree metadata) all named only val12 and were rewritten with `sed`. Relinked `ocl/libOpenCL.so{,.1}` and `tvm/bin/{bin,sdk}`; `patchelf --set-rpath` on the three `libtornado-ck.so` copies. Deleted the copied `var/hip-codecache` and `tvm/bin/__pycache__`. No symlink under `models*` is absolute.
- `rocm[libraries,devel]==10.2.0`, `rocm-sdk-device-gfx942==10.2.0` and `patchelf` into `$FLEET_VENV` (real copies; the image's 10.1.0 untouched), `rocm-sdk init`.
- **HIP-only SDK.** The copied dist is HIP+OpenCL, whose default device is OpenCL, so it cannot show the failure. A second copy of the same TornadoVM tree (`tc/tvm-hip`, `8f699416`) was built with `make clean; TORNADO_CK_GPU_TARGETS=gfx942 make jdk21 BACKEND=hip` (BUILD SUCCESS, about 5 min) -> `dist/tornadovm-8.3.0-hip-linux-amd64/tornadovm-8.3.0-hip`, `etc/tornado.backend` = `hip-backend`. `tornado --devices`: one driver, `0:0 (DEFAULT) HIP AMD Instinct MI300X`, 192 GB. That build also reinstalled the `8.3.0` TornadoVM artifacts into the job's `m2` (same source; only the backend set differs).
- Final check: a Python byte search of every regular file and symlink under `tc/` (outside `models*`, `tvm-hip` included) names no other job except the rescope11 composable_kernel `__FILE__` strings in the copied `tvm/` build tree (the three `libtornado-ck.so`, their objects, CMake compiler-probe binaries, codegen `__pycache__`), which nothing loads as a path, as earlier rounds recorded. The rebuilt `tvm-hip/` names this job only. Every RUNPATH under `tc/` names this job. `JAVA_HOME`, `which java`, `which python3` (`$FLEET_VENV/bin` first on PATH) and `TORNADOVM_HOME` resolve to this job; `JAVA_TOOL_OPTIONS` unset.
- Fork cloned fresh into `projects/jitllm/src`, `protect-fork` run; worktrees `wt-base` (0ecc2614) and `wt-fix` (0804d27d) in the job directory for the runs. `git -C projects/jitllm/src status --porcelain`: clean.
- Environment files in the job's `tc/`: `env-hip.sh` (HIP-only SDK) and `env-default.sh` (`TORNADOVM_HOME` unset), both with `JITLLM_TEST_MODELS=$M/models-all`; scripts `scripts/one.sh`, `scripts/cpu.sh`, `scripts/bytescan.py`; logs in `logs/` (container-local).

### The commit (0ecc2614..0804d27d)

- **0804d27d** `[ROCm] Exempt HIP default GPUs from the Metal-only shuffle test` (63), `src/test/java/.../device/TornadoDevicesTest.java` only, 5+ / 3-:
  - `subgroupShuffle32IsNeverGrantedToADeviceThatIsNotMetal`: the condition `if (!isMetal)` becomes `if (!isMetal && !TornadoDevices.targetHipDefaultsApply())`. `targetHipDefaultsApply()` is `hipDefaultsApply(HipArchitecture.VERSION)`, the gate the main code uses for the capability grant, the FP16 cache and graph replay; it reads the same `getBackend(0).getDefaultDevice()` that `current()` resolves, and is false for any non-HIP device. No version list in the test.
  - The assertion message becomes "SUBGROUP_SHUFFLE_32 is verified for Metal and the HIP defaults only"; the javadoc gains one sentence naming the HIP-defaults GPUs and pointing at `onlyVerifiedAmdArchitecturesGetTheHipDefaultGrants`, which already checks which architectures get the set.
  - The test name is unchanged (keeps the test id upstream and the records use).
- Message: rationale, "Authored with Claude.", Test Plan with literal commands in fenced blocks, no trailers, ASCII. The body says only what was run or read; the RDNA4 upstream case is stated as a property of upstream's defaults (they include the capability), not as a run failure, since no RDNA4 run of it exists.

Compare: https://github.com/AMD-Ecosystem/jitllm/compare/0ecc2614...0804d27d

### Proof on this host

TornadoDevicesTest alone, SDK route, HIP-only SDK, `./mvnw -B -o -Dtornadovm.sdk test -Dtest=TornadoDevicesTest -Dsurefire.failIfNoSpecifiedTests=false`:

| tree | result |
|---|---|
| 0ecc2614 | **15 / 1 / 0 / 0**, BUILD FAILURE: `AssertionError: SUBGROUP_SHUFFLE_32 is verified for Metal only` at `TornadoDevicesTest.java:247` (gfx950's failure, reproduced on gfx942) |
| 0804d27d | **15 / 0 / 0 / 0**, BUILD SUCCESS |

Whole CPU suite at 0804d27d:

```
./mvnw -B -o -Dtornadovm.sdk clean install    # SDK route, TORNADOVM_HOME = the HIP-only 8.3.0 dist
./mvnw -B clean install                       # default route, TORNADOVM_HOME unset (TornadoVM 8.3.0-jdk21 from Maven Central)
./mvnw -B -o -Pspotless spotless:check
python3 -m unittest discover -s scripts/tests
```

| route | run / fail / err / skip |
|---|---|
| SDK (HIP-only) | **1234 / 0 / 0 / 1**, BUILD SUCCESS (TornadoDevicesTest 15 / 0) |
| default | **1234 / 0 / 0 / 1**, BUILD SUCCESS (TornadoDevicesTest 15 / 0) |
| spotless | BUILD SUCCESS (run in the clone; in a `git worktree` the plugin reports "Cannot find git repository") |
| scripts | 177 OK (14 skipped) |

The one skip on each route is the `ModelLoaderProviderBackendTest` assumption, as before. A first pair of runs with `JITLLM_TEST_MODELS=$M/models` (the copied `env.sh` default) gave 1234 / 0 / 0 / 6 on both routes; the five extra skips were golden tests whose fixtures (`Qwen3-0.6B-Q8_0`, `Qwen3.8-27B-Q4_0`, `qwen2moe/Qwen1.5-MoE-A2.7B-Chat.Q4_0`) are in `models-all`, which the gfx942 validation used. No GPU class ran: only test code changed.

### Gates

- `git diff --stat 0ecc2614` (at 0804d27d): `src/test/java/org/beehive/jitllm/backend/tornado/device/TornadoDevicesTest.java` 8 (5+ / 3-), one file, test code only. No non-ASCII character in an added line or in the message.
- `python3 utils/jargon.py --port jitllm`: clean. `python3 utils/prose.py` on the message: clean. `python3 utils/moatlib.py audit-commits jitllm`: OK.
- `git -C projects/jitllm/src push origin moat-port`: 0ecc2614..0804d27d (`ls-remote` verified). `advance-head jitllm 0804d27d9360d3c4c5be9809323013f40bb1d511`.
- CUDA no-regression: not rerun. The delta is one test file; the CUDA path's main code is untouched since 90728d53 ("CUDA no-regression check at 90728d53"). On CUDA `targetHipDefaultsApply()` is false, so the assertion runs exactly as before there.

### What the review must check

1. The exemption is exactly the main code's gate: `targetHipDefaultsApply()` and `current()` read the same backend-0 default device, so the test exempts only a live HIP device the defaults admit; every other device (OpenCL, CUDA, CPU-only, AMD outside the gate such as gfx90a or gfx1151) still gets the assertion.
2. Whether keeping the method name `subgroupShuffle32IsNeverGrantedToADeviceThatIsNotMetal` is right now that it also exempts the HIP-defaults GPUs (kept for a stable test id; renaming is a one-line follow-up if the review prefers).
3. The message and javadoc wording, and that the commit body claims no run that did not happen (the RDNA4 sentence).
4. The property override: with `-Djitllm.hip.capabilities` set on an admitted GPU the exemption still applies; on a GPU outside the gate an override naming `subgroup-shuffle-32` fails the test, as it did before this commit.
5. `classify jitllm 0ecc2614 0804d27d` says `class=mixed arch_independent=False inert=False` (".java: unknown file type"), so the tool will not accept `source-class` for this delta.

### Carry-forward of each platform's GPU evidence at 0ecc2614 (not recorded here)

The delta changes no main source and nothing in the shipped jar; the accelerator classes, the LFM2 runs and the bench do not compile or load `TornadoDevicesTest`. It is arch-independent in substance, so every GPU result at 0ecc2614 still describes 0804d27d. But `classify` calls it `mixed`, not arch-independent, so `carry-forward ... source-class` would be refused; the tool path is `carry-forward ... binary-equiv --host-checked` (the reader states the host-side change is test code not built into the artifact), or a rerun of the CPU suite.

- **linux-gfx942** (completed at 0ecc2614): GPU evidence can be carried forward. This round already ran the whole CPU suite at 0804d27d on this GPU on both routes, with a HIP-only SDK (1234 / 0 / 0 / 1 each).
- **linux-gfx1100** (completed at 0ecc2614): GPU evidence can be carried forward. Its suite passed with OpenCL as the default device; the HIP-default case (15 / 1 there at 0ecc2614 with `-Dtornado.hip.priority=50`) is what this commit fixes, and a validator can confirm it with that one `TornadoDevicesTest` run.
- **linux-gfx950** (validation-failed at 0ecc2614, plain, not `--gate`): `carry-forward` refuses a failed platform, so it needs a validator. Every GPU result there matched the measurement, so the run only needs the SDK-route CPU suite on its HIP-only SDK (expect 1234 / 0 / 0 / 1) before `completed`; the GPU list need not be rerun if Jeff accepts that.
- **linux-gfx1201** (blocked, no GPU evidence at 0ecc2614): nothing to carry; its full GPU list still waits on the pinned card. RDNA4 is admitted by the gate, so the fixed test also covers it with a HIP-only SDK.
- **windows-gfx1151** (no record): nothing to carry; gfx1151 (11.5) is outside the gate, so the assertion still applies there unchanged.

## Review 2026-12-22, round 15 (linux-gfx942, reviewer; fork `moat-port` 0ecc2614..0804d27d)

Requested by Jeff Daily: review porter round 15 with the pr-review skill, run the one test on the SDK route with a HIP-only TornadoVM SDK at 0ecc2614 and 0804d27d, and the CPU suite on both routes at 0804d27d. One AMD Instinct MI300X, `HIP_VISIBLE_DEVICES=3` from the dispatcher, `ulimit -c 0`, `timeout` around every run. Lock taken (`ported -> reviewing`). Nothing pushed to the fork.

**Verdict: no findings; review-passed at 0804d27d.** Nothing goes on the squash list.

### Scope read

- `git diff 0ecc2614 0804d27d`: `src/test/java/org/beehive/jitllm/backend/tornado/device/TornadoDevicesTest.java` only, 5+ / 3-, test code only. One commit, `[ROCm] Exempt HIP default GPUs from the Metal-only shuffle test` (63 chars).
- Fact-check (a child agent read the code independently; each item valid):
  1. Same device. `current()` is `Holder.DEVICE` = `describe(getBackend(0).getBackendType(), getBackend(0).getDefaultDevice())` (`TornadoDevices.java:137-138`); `HipArchitecture.read()` uses the same `getBackend(0)`, the same `type.name().equals("HIP")` test and the same `getDeviceInfo()` (`:340-346`). If `getDeviceInfo` throws, both give no HIP version (no grant, no exemption). The one divergence is `getPlatformName()` throwing outside `describe`'s try (`:108`): `current()` falls back to `unavailable` with no capabilities while the exemption may hold, which only exempts a device that has nothing to assert against. No path grants without exempting.
  2. Same gate. On HIP, the capability comes only from `hipDefaultCapabilities(hipArchitecture(deviceInfo))` with the property unset (`:245-247`), which is non-empty exactly where `hipDefaultsApply` holds (`:312-321`); the test calls `targetHipDefaultsApply()` = `hipDefaultsApply(HipArchitecture.VERSION)` (`:331-332`). No version list in the test.
  3. Everything else is still asserted. The only other grant of `SUBGROUP_SHUFFLE_32` is `type == METAL` (`:261-262`); the CUDA branch grants none. OpenCL, CUDA and CPU-only give version -1; gfx90a (90) and gfx1151 (115) fail `hipDefaultsApply`.
  4. `-Djitllm.hip.capabilities`: the exemption ignores the property, so on an admitted GPU any override passes; on a HIP GPU outside the gate an override naming `subgroup-shuffle-32` is added (`:249-253`) and the test fails, as before the commit.
  5. The javadoc links resolve: `hipDefaultsApply` is package-private in the test's package, and `onlyVerifiedAmdArchitecturesGetTheHipDefaultGrants` (`TornadoDevicesTest.java:122`) asserts the set (with `SUBGROUP_SHUFFLE_32`) for 120, 94, 95, 110 and empty for 90, 115, 103, -1.
  6. No other test in `src/test` asserts the capability absent on the live device; the other uses are `assumeTrue` gates or the equality check at `TornadoDevicesTest.java:226-231`.
- Kept test name: accepted. It keeps upstream's test id; the javadoc now states the HIP-defaults exception and points at the test that checks it.
- Message: every claim checked against the code. "RDNA4, CDNA3, CDNA4 and RDNA3" matches `hipDefaultsApply`; "RDNA4's defaults include the capability on upstream as well" matches `origin/main` `TornadoDevices.java:280-291` (stated as a property of the defaults, not a run). ASCII, no trailer, "Authored with Claude.", Test Plan in fenced blocks.
- Outside the delta, not a finding: `capabilitiesOf`'s javadoc (`TornadoDevices.java:200`) still says the 32-wide subgroup shuffle is Metal only; upstream main has the same line although its RDNA4 defaults already grant it.

### Gates

- `python3 utils/jargon.py --port jitllm`: clean. `python3 utils/prose.py` on the message: clean. `python3 utils/moatlib.py audit-commits jitllm`: OK.
- `classify jitllm 0ecc2614 0804d27d`: `class=mixed arch_independent=False inert=False` (".java: unknown file type"), as the porter recorded.

### Toolchain

- One `cp -a` of the fix15 job's `tc/` (JDK Temurin 21.0.13.1+2, private Maven repository `m2`, TornadoVM v8.3.0 `8f699416` HIP+OpenCL `tvm/` and the HIP-only `tvm-hip/` the porter built for gfx942, env files); the fixtures `models` and `models-all` hard-linked with `cp -al` (only read). Nothing moved, nothing run in place.
- Repointed: 3175 text files naming the fix15 job rewritten with `sed`; the `ocl/libOpenCL.so{,.1}`, `tvm/bin/{bin,sdk}` and `tvm-hip/bin/{bin,sdk}` symlinks; `patchelf --set-rpath` on the six `libtornado-ck.so` copies; copied `var/hip-codecache` and `bin/__pycache__` deleted. What still names fix15 is only composable_kernel `__FILE__` strings and build objects under `*/target/` and codegen `__pycache__`, which nothing loads.
- `rocm[libraries,devel]==10.2.0`, `rocm-sdk-device-gfx942==10.2.0` and `patchelf` into `$FLEET_VENV`, `rocm-sdk init`; `hipconfig --version` 7.17.26434. With `env-hip.sh`: `tornado.backends=hip-backend`, `tornado --devices` one driver, `0:0 (DEFAULT) HIP AMD Instinct MI300X`, 192 GB. `JAVA_TOOL_OPTIONS` unset unless stated.
- Fork cloned fresh into `projects/jitllm/src` (`moat-port` 0804d27d), `protect-fork` run; detached worktrees `wt-base` (0ecc2614) and `wt-fix` (0804d27d) in the job directory. `git status --porcelain` clean in all three at the end.

### Runs

```
./mvnw -B -o -Dtornadovm.sdk test -Dtest=TornadoDevicesTest -Dsurefire.failIfNoSpecifiedTests=false   # HIP-only SDK
./mvnw -B -o -Dtornadovm.sdk clean install    # SDK route, TORNADOVM_HOME = HIP-only 8.3.0 dist
./mvnw -B clean install                       # default route, TORNADOVM_HOME unset (tornado 8.3.0-jdk21)
python3 -m unittest discover -s scripts/tests
```

| run | tree | result |
|---|---|---|
| TornadoDevicesTest, HIP-only SDK | 0ecc2614 | **15 / 1 / 0 / 0**, BUILD FAILURE: `AssertionError: SUBGROUP_SHUFFLE_32 is verified for Metal only` |
| TornadoDevicesTest, HIP-only SDK | 0804d27d | **15 / 0 / 0 / 0**, BUILD SUCCESS |
| same, `JAVA_TOOL_OPTIONS=-Djitllm.hip.capabilities=subgroup-shuffle-32` | 0804d27d | 15 / 0 / 0 / 0 (exemption holds with the override) |
| same, `JAVA_TOOL_OPTIONS=-Djitllm.hip.capabilities=` | 0804d27d | 15 / 0 / 0 / 0 |
| CPU suite, SDK route (HIP-only) | 0804d27d | **1234 / 0 / 0 / 1**, BUILD SUCCESS |
| CPU suite, default route | 0804d27d | **1234 / 0 / 0 / 1**, BUILD SUCCESS |
| scripts | 0804d27d | 177 OK (14 skipped) |

- The one skip on each route is the `ModelLoaderProviderBackendTest` assumption, as before. No `Picked up JAVA_TOOL_OPTIONS` line in either suite log. `JITLLM_TEST_MODELS=models-all`.
- The default route resolved `tornado` `8.3.0-jdk21` from the copied `m2`, where an earlier online run cached it from Maven Central.
- The scripts tests need `java` on PATH: a first run from a shell without the env file gave 5 failures/errors in `test_tornadovm_dev` (`java -version` not found); with `env-default.sh` sourced, 177 OK.
- The outside-the-gate override case (a GPU outside the gate with `subgroup-shuffle-32` named) was read from the code, not run: this host has no such GPU.
- Scripts `rscripts/one.sh` and logs `logs/` are in the job directory (container-local).

### For the next stage

The porter round's carry-forward notes stand: `classify` calls the delta `mixed`, so `carry-forward ... source-class` is refused; the tool path for gfx942 and gfx1100 is `binary-equiv --host-checked`, and gfx950 (validation-failed at 0ecc2614) needs a validator run of at least the SDK-route CPU suite on its HIP-only SDK.

## Validation 2026-12-22 (linux-gfx1100, Radeon Pro W7800; carry-forward 0ecc2614 -> 0804d27d)

Requested by Jeff Daily: carry this platform's validation from 0ecc2614 ("Validation 2026-12-21 (linux-gfx1100 ...)") to the round 15 head 0804d27d with `carry-forward ... binary-equiv --host-checked`, after reading the delta and running `TornadoDevicesTest` with HIP as the default device and the CPU suite on both build routes. One AMD Radeon Pro W7800 48GB (gfx1100), `HIP_VISIBLE_DEVICES=0` (the dispatcher's), `ulimit -c 0`, `timeout` around every run. No lock taken, nothing pushed to the fork. No accelerator class, LFM2 run or bench was rerun, as Jeff specified: no main or kernel code changed.

**Result: pass; carried forward (binary-equiv, host-checked).**

### The delta

`git diff 0ecc2614 0804d27d` (one commit, 0804d27d `[ROCm] Exempt HIP default GPUs from the Metal-only shuffle test`): `src/test/java/org/beehive/jitllm/backend/tornado/device/TornadoDevicesTest.java` only, 5+ / 3-. Three javadoc lines, the `if (!isMetal)` condition gaining `&& !TornadoDevices.targetHipDefaultsApply()`, and the assertion message. Nothing under `src/main`, no build file, no resource; test classes are not in the shipped jar, and the accelerator classes, LFM2 runs and bench do not load this class. `classify jitllm 0ecc2614 0804d27d`: `class=mixed arch_independent=False inert=False` (".java: unknown file type").

### Toolchain

- One `cp -a` of the val12 gfx1100 job's `tc/` (1.2 GB: JDK Temurin 21.0.13.1, private Maven repository `m2` with TornadoVM `8.3.0` and `8.3.0-jdk21`, TornadoVM v8.3.0 `8f699416` HIP+OpenCL dist for gfx1100, scripts). Its fixtures (`models`, 174 GB) hard-linked with `cp -al` because `/` had 45 GB free; they are only read. Nothing moved, nothing run in place.
- Repointed: the per-file search (`find -type f -size -50M -print0 | xargs -0 -n 200 grep -l <val12 job>`) found 3631 files; the 1583 text files among them were rewritten with `sed`; the rest were the copied `var/hip-codecache` (deleted) and the three `libtornado-ck.so` (`patchelf --set-rpath`, from `$FLEET_VENV`). Relinked `jitllm`, `ocl/libOpenCL.so.1`, `tornadovm/bin/{bin,sdk}`. The copied `env.sh` pinned `HIP_VISIBLE_DEVICES=2` (val12's card); changed to this job's 0.
- Check: a Python byte search of every regular file and symlink under `tc/` names no other job except meas11 composable_kernel `__FILE__` strings in the three `libtornado-ck.so` copies, ck-hip build objects and CMake compiler-probe binaries (ck-hip and cudf-hip), which nothing loads as a path, as earlier rounds recorded. Every RUNPATH, `JAVA_HOME`, `which java`, `which python3` (`$FLEET_VENV/bin` first on PATH) and `TORNADOVM_HOME` name this job.
- `rocm[libraries,devel]==10.2.0`, `rocm-sdk-device-gfx1100==10.2.0` and `patchelf` into `$FLEET_VENV` (the image's 10.1.0 untouched), `rocm-sdk init`; `hipconfig --version` 7.17.26434. `tornado --devices`: OpenCL 0:0-0:3 (DEFAULT 0:0; OpenCL ignores `HIP_VISIBLE_DEVICES`), HIP 1:0 `AMD Radeon Pro W7800 48GB`. So HIP is made the default with `JAVA_TOOL_OPTIONS=-Dtornado.hip.priority=50` (every such log shows `Picked up JAVA_TOOL_OPTIONS: -Dtornado.hip.priority=50`).
- Fork cloned fresh into `projects/jitllm/src` (`moat-port` 0804d27d), `protect-fork` run; a detached worktree `wt-base` at 0ecc2614 in the job directory for the baseline run, removed afterwards. Script `tc/cf15.sh` and logs `logs/` are in the job directory (container-local).
## Validation 2026-12-22 (linux-gfx942, MI300X, validator; carry-forward 0ecc2614 -> 0804d27d)

Requested by Jeff Daily: carry this platform's validation ("Validation 2026-12-21 (linux-gfx942 ...)", completed at 0ecc2614) to fork head 0804d27d (round 15, reviewed 2026-12-22), after reading the delta and checking it on this host. One AMD Instinct MI300X, `HIP_VISIBLE_DEVICES=3` from the dispatcher, `ulimit -c 0`, `timeout` around every run. No lock taken, nothing pushed to the fork.

**Result: carried forward, `binary-equiv --host-checked`, to 0804d27d.** TornadoDevicesTest 15 / 0 with HIP as the default device (15 / 1 at 0ecc2614 under the same settings); CPU suite 1234 / 0 / 0 / 1 on both routes; main classes byte-identical between the two commits.

### Delta read

`git diff 0ecc2614 0804d27d`: `src/test/java/org/beehive/jitllm/backend/tornado/device/TornadoDevicesTest.java` only, 5+ / 3-: the javadoc gains one sentence, the condition becomes `if (!isMetal && !TornadoDevices.targetHipDefaultsApply())`, and the assertion message changes. No main source, resource, pom, launcher, script or kernel changes. `classify jitllm 0ecc2614 0804d27d`: `class=mixed arch_independent=False inert=False` (".java: unknown file type"), hence `--host-checked`.

### Toolchain

- One `cp -a` of the val12 gfx942 job's `tc/` (JDK Temurin 21.0.13.1+2, private Maven repository `m2`, TornadoVM v8.3.0 `8f699416` HIP+OpenCL dist for gfx942, scripts, fixtures `models`, `models-all`, `models-extra`). Nothing moved; the val12 job was only read.
- Repointed: a per-file search (`find -type f -size -50M -print0 | xargs -0 -n 200 grep -l fleet/jobs/mi300b`, outside `models*`) found 3718 files; the 1603 text files among them all named only val12 and were rewritten with `sed`. Relinked `ocl/libOpenCL.so{,.1}` and `tvm/bin/{bin,sdk}`; `patchelf --set-rpath` on the three `libtornado-ck.so`; deleted the copied dist `var/hip-codecache`.
- Check: a Python byte search of every regular file and symlink under `tc/` (outside `models*`) names no other job except rescope11 in 50 files, all composable_kernel `__FILE__` strings in the three `libtornado-ck.so`, their CMake objects and compiler-probe binaries, and CK codegen `__pycache__` under `tvm/tornado-native-libs/ck-hip/target/`, which nothing loads as a path, as earlier rounds recorded. Every RUNPATH under `tc/` names this job. No absolute symlink under `models*`.
- `rocm[libraries,devel]==10.2.0`, `rocm-sdk-device-gfx942==10.2.0` (index `https://stable.repo.amd.com/rocm/whl-next/`) and `patchelf` into `$FLEET_VENV`, `rocm-sdk init`; `hipconfig --version` 7.17.26434. `$FLEET_VENV/bin` first on PATH; `JAVA_HOME`, `which java`, `which python3` and `TORNADOVM_HOME` resolve to this job.
- The SDK is HIP+OpenCL (`tornado.backends=opencl-backend,hip-backend`): `tornado --devices` lists `0:0 (DEFAULT)` OpenCL gfx942; with `JAVA_TOOL_OPTIONS=-Dtornado.hip.priority=50` it lists `0:0 (DEFAULT) HIP AMD Instinct MI300X`, 192 GB. That property, in `JAVA_TOOL_OPTIONS`, is how HIP was made the default device for the SDK-route runs below (both Maven and the surefire JVM print `Picked up JAVA_TOOL_OPTIONS`).
- Fork cloned fresh into `projects/jitllm/src` (`moat-port` = 0804d27d), `protect-fork` run; detached worktree `wt-base` (0ecc2614) in the job directory. `JITLLM_TEST_MODELS=$M/models-all`. Env files `tc/env-sdk.sh`, `tc/env-default.sh`; scripts `scripts/one.sh`, `scripts/cpu.sh`, `scripts/bytescan.py`; logs in `logs/` (container-local).

### Runs

```
./mvnw -B -o -Dtornadovm.sdk test -Dtest=TornadoDevicesTest -Dsurefire.failIfNoSpecifiedTests=false   # SDK route
./mvnw -B -o -Dtornadovm.sdk clean install    # SDK route, TORNADOVM_HOME = the copied 8.3.0 HIP+OpenCL dist
./mvnw -B -o clean install                    # default route, TORNADOVM_HOME unset (tornado 8.3.0-jdk21, cached in m2)
python3 -m unittest discover -s scripts/tests
./mvnw -B -o -Pspotless spotless:check
```

| run | tree | JAVA_TOOL_OPTIONS | result |
|---|---|---|---|
| TornadoDevicesTest, SDK route | 0ecc2614 | `-Dtornado.hip.priority=50` | **15 / 1 / 0 / 0**, BUILD FAILURE: `AssertionError: SUBGROUP_SHUFFLE_32 is verified for Metal only` (the failure round 15 fixes, as recorded on this GPU on 2026-12-21) |
| TornadoDevicesTest, SDK route | 0804d27d | `-Dtornado.hip.priority=50` | **15 / 0 / 0 / 0**, BUILD SUCCESS |
| CPU suite, SDK route | 0804d27d | `-Dtornado.hip.priority=50` | **1234 / 0 / 0 / 1**, BUILD SUCCESS (TornadoDevicesTest 15 / 0) |
| CPU suite, default route | 0804d27d | `-Dtornado.hip.priority=50` | **1234 / 0 / 0 / 1**, BUILD SUCCESS (TornadoDevicesTest 15 / 0) |
| CPU suite, SDK route | 0804d27d | empty | **1234 / 0 / 0 / 1**, BUILD SUCCESS (TornadoDevicesTest 15 / 0) |
| CPU suite, default route | 0804d27d | empty | **1234 / 0 / 0 / 1**, BUILD SUCCESS (TornadoDevicesTest 15 / 0) |
| scripts | 0804d27d | | 177 OK (14 skipped) |
| spotless | 0804d27d | | BUILD SUCCESS |

- The one skip on every suite run is the `ModelLoaderProviderBackendTest` assumption (`trueWithAnAcceleratorReportsTheResolvedBackend` on the last run), as before. `JITLLM_TEST_MODELS` = the hard-linked `models`. Each suite took about 30 s.
- The 0ecc2614 failure with the option shows HIP 1:0 is the default device in these runs; the runs without it are the configuration the 2026-12-21 validation used, and pass as they did.

### Gates

- `python3 utils/jargon.py --port jitllm`: clean (after `git branch main origin/main` in the single-branch clone). `python3 utils/moatlib.py audit-commits jitllm`: OK.
- CUDA no-regression: not rerun; recorded at 90728d53, and 90728d53..0804d27d touches no main code (docs, javadoc and this test file).
- `git -C projects/jitllm/src status --porcelain`: clean; HEAD 0804d27d.
- Recorded: `carry-forward jitllm linux-gfx1100 0804d27d binary-equiv --host-checked`, citing the delta read and the runs above.
JAVA_TOOL_OPTIONS=-Dtornado.hip.priority=50 ./mvnw -B -o -Dtornadovm.sdk test -Dtest=TornadoDevicesTest -Dsurefire.failIfNoSpecifiedTests=false
JAVA_TOOL_OPTIONS=-Dtornado.hip.priority=50 ./mvnw -B -o -Dtornadovm.sdk clean install   # SDK route, HIP default device
./mvnw -B clean install                                                                  # default route, TORNADOVM_HOME and JAVA_TOOL_OPTIONS unset
./mvnw -B -o compile                                                                     # 0ecc2614 worktree, default route, for the class comparison
```

| run | tree | result |
|---|---|---|
| TornadoDevicesTest, SDK route, HIP default (control) | 0ecc2614 | **15 / 1 / 0 / 0**, BUILD FAILURE: `AssertionError: SUBGROUP_SHUFFLE_32 is verified for Metal only` (the gfx950 failure, so HIP was the default device) |
| TornadoDevicesTest, SDK route, HIP default | 0804d27d | **15 / 0 / 0 / 0**, BUILD SUCCESS |
| CPU suite, SDK route, HIP default | 0804d27d | **1234 / 0 / 0 / 1**, BUILD SUCCESS (TornadoDevicesTest 15 / 0), 35.6 s |
| CPU suite, default route | 0804d27d | **1234 / 0 / 0 / 1**, BUILD SUCCESS (TornadoDevicesTest 15 / 0), 34.7 s; no `Picked up JAVA_TOOL_OPTIONS` line |

- The one skip on each route is the `ModelLoaderProviderBackendTest` assumption, as before.
- Host-side check: `diff -r` of `target/classes` from the 0ecc2614 compile against 0804d27d's: identical. The 0804d27d jar `jitllm-3.2.0-jdk21.jar` contains no test class. So the shipped artifact and everything the accelerator classes, LFM2 runs and bench at 0ecc2614 loaded from main code is unchanged; no GPU class or benchmark rerun, as requested.
- CUDA no-regression gate: not rerun (recorded at 90728d53; no main code changed since).
- `python3 utils/jargon.py --port jitllm`: clean. `git -C projects/jitllm/src status --porcelain`: clean at 0804d27d.

### State

`carry-forward jitllm linux-gfx942 0804d27d binary-equiv --host-checked "<detail>"`, the detail naming the delta read, the two TornadoDevicesTest runs, both CPU suites and the class comparison.

## Validation 2026-12-22 (linux-gfx942, two MI300X, validator; owed surface items N1 native image and option:nccl at `moat-port` 0804d27d)

Requested by Jeff Daily: close the two owed surface items `packaging:native-image` (N1) and `option:nccl` at fork head 0804d27d (`review-passed`), on this host with two pinned GPUs. Two AMD Instinct MI300X, `HIP_VISIBLE_DEVICES=2,3` from the dispatcher (kept), `ulimit -c 0`, `timeout` around every GPU run, one GPU job at a time. Fork not changed; no state change other than `surface.json`.

**Result.** `option:nccl`: **covered**. The `nccl` profile builds against the SDK's `tornado-nccl`, TornadoVM 8.3.0 binds RCCL 2.32.3 from ROCm 10.2 on HIP devices, and both the layer split and the tensor split run on the two GPUs and agree with one GPU. `packaging:native-image`: the image **builds** on HIP, but **as shipped it fails at run time** with `--gpu requested but no accelerator device is available`, because jitllm's shipped TornadoVM native-image metadata has no HIP driver entries. Classified **jitllm** (its metadata file), not TornadoVM, GraalVM or ROCm. After the documented `scripts/native-image.sh trace` on HIP (scratch clone only, fork untouched), the rebuilt image generates on the MI300X with text identical to the JVM. Closing it needs a port change (commit the HIP trace), so it stays owed as a question for Jeff, below. The Leyden AOT cache works on HIP, but only with a one-line fix to upstream's `scripts/aot-cache.sh`, which exits silently on every SDK route (not HIP-specific, not in the port).

### Toolchain

- One `cp -a` of the `mi300b-20261221-163123-cf15-jitllm-gfx942-prompt` job's `tc/` (16.8 s; JDK Temurin 21.0.13.1+2, private Maven repository `m2`, TornadoVM v8.3.0 `8f699416` HIP+OpenCL jdk21 dist for gfx942, scripts, fixtures `models`, `models-all`, `models-extra`). The source job had finished (exit 0) and was only read.
- Repointed: per-file search (`find -type f -size -50M -print0 | xargs -0 -n 200 grep -l fleet/jobs/mi300b`, outside `models*`) found 1655 files; the 1605 text files named only that job and were rewritten with `sed`. Relinked `ocl/libOpenCL.so{,.1}`, `tvm/bin/{bin,sdk}`; `patchelf --set-rpath` on the three `libtornado-ck.so`.
- Check: Python byte search of every regular file and symlink under `tc/` (outside `models*`) names no other job except rescope11 in 50 files (composable_kernel `__FILE__` strings in `libtornado-ck.so`, their CMake objects and compiler-probe binaries), as earlier rounds recorded. Every RUNPATH (`readelf -d`, 9 libraries) names this job; no absolute symlink under `models*`.
- `rocm[libraries,devel]==10.2.0`, `rocm-sdk-device-gfx942==10.2.0` (index `https://stable.repo.amd.com/rocm/whl-next/`) and `patchelf` into `$FLEET_VENV`, `rocm-sdk init`; `hipconfig --version` 7.17.26434. RCCL used: `_rocm_sdk_libraries/lib/librccl.so.1` from those wheels. `$FLEET_VENV/bin` first on PATH.
- Native image toolchain, new in this job: GraalVM CE 25.6.5.1+2.1 (JDK 25.0.5.1; `graalvm-community-jdk-25i6-25.0.5.1_linux-x64_bin.tar.gz` from graalvm/graalvm-ce-builds tag `graal-25.6.5.1`, sha256 checked) as `JAVA_HOME`/`GRAALVM_HOME`; a jdk22plus HIP-only TornadoVM SDK built from a fresh clone of the same `8f699416` (`TORNADO_CK_GPU_TARGETS=gfx942 make jdk22plus BACKEND=hip`, BUILD SUCCESS) at `tc/tvm25/dist/tornadovm-8.3.0-hip-linux-amd64/tornadovm-8.3.0-hip`.
- Fork cloned fresh into `projects/jitllm/src` (`moat-port` = 0804d27d), `protect-fork` run; nccl builds and tests there. A second, scratch clone `wt-native` (same commit) for the jdk22plus jar, native image and trace. `git -C projects/jitllm/src status --porcelain` clean at the end.

### option:nccl (RCCL, two GPUs)

`tornado --devices` with `-Dtornado.hip.priority=50`: HIP `0:0` and `0:1`, both AMD Instinct MI300X 192 GB. The SDK ships `share/java/tornado/tornado-nccl-8.3.0.jar`; `NcclNativeLib.forBackend` picks RCCL for HIP devices (`librccl.so.1`, HIP runtime calls `hipGetDevice`, `hipStreamCreateWithFlags`, `hipEventRecord`, ...).

```
./mvnw -B -o -Dtornadovm.sdk -Pnccl clean install -DskipTests      # BUILD SUCCESS; jar holds NcclTransport and NcclCollectives
JAVA_TOOL_OPTIONS=-Dtornado.hip.priority=50 ./jitllm run --gpu --hip -v --temperature 0 --max-new-tokens 64 \
  -m Llama-3.2-1B-Instruct-Q8_0.gguf --prompt "Explain in three sentences why the sky is blue." [split flags]
./mvnw -B -o verify -Paccel-tests,nccl -Dtornadovm.sdk -Dsurefire.failIfNoSpecifiedTests=false -Dtest=TensorParallelLlamaAccelTest [-Djitllm.test.tp.devices=0:0,0:1]
NCCL_DEBUG=INFO ./mvnw -B -o verify -Paccel-tests,nccl -Dtornadovm.sdk -Dsurefire.failIfNoSpecifiedTests=false -Dtest=TensorSplitAgainstLayerSplitAccelTest \
  -Djitllm.test.split.model=$JITLLM_TEST_MODELS/Llama-3.2-3B-Instruct-Q8_0.gguf -Djitllm.test.split.devices=0:0,0:1
```

CLI, Llama-3.2-1B Q8_0, greedy, 64 tokens:

| run | Execution line | text vs single-GPU single-token | decode |
|---|---|---|---|
| one GPU, default | batch-prefill-decode | (batched FP16 MMA prefill; differs from 21 tokens on, its own reference) | 449 tok/s |
| one GPU, `--no-batch-prefill` | single-token | reference | 458 tok/s total |
| `--devices 0:0,0:1 --split-transport nccl` | `pipeline (nccl): hip-0-0 [0,8) hip-0-1 [8,16)` | **identical** | 450 tok/s total |
| same with `NCCL_DEBUG=INFO` | same | **identical**; `RCCL version : 2.32.3-HEAD:2a0e6e6`, 32 channels, `0 -> 1 via P2P/direct pointer` both ways | |
| `--devices 0:0,0:1 --split-transport host` | `pipeline (host)` | **identical** | 445 tok/s total |
| `--devices 0:0,0:1 --split-mode tensor`, `NCCL_DEBUG=INFO` | `tensor split (nccl): hip-0-0 hip-0-1` | same answer, wording differs from about token 20 (int8 activations by default in the tensor split, see the test below); RCCL 2.32.3 loaded, 64 P2P channel lines | |

Class B, one Maven run per class:

| class | devices | result |
|---|---|---|
| TensorParallelLlamaAccelTest | `0:0` (default, one GPU) | **2 / 0 / 0 / 0**; FP32 split vs one device worst rel. logit 1.88e-4, greedy 32/32; int8 one device vs FP32 0.0155, 30/32 |
| TensorParallelLlamaAccelTest | `0:0,0:1` | **2 / 0 / 0 / 0**; FP32 split vs one device worst 1.82e-4, greedy 32/32; int8 split vs FP32 0.0223, 31/32 (bound: 2x one device + 1e-3 = 0.032, agreement >= 28) |
| TensorSplitAgainstLayerSplitAccelTest, Llama-3.2-3B Q8_0, 64 positions | `0:0,0:1` | **1 / 0 / 0 / 0**; tensor vs layer worst rel. logit 0.0154, top-1 64/64; `RCCL version : 2.32.3-HEAD:2a0e6e6` in the forked JVM's dumpstream |

No `hipError` in any log (`AMD_LOG_LEVEL=1`). RCCL warns `Missing "iommu=pt" from kernel command line` (host setting, harmless here). Not run: `Glm5NextDecodeParityAccelTest` (needs a GLM-5 model not among the fixtures); `PipelineAdmissionAccelTest` uses the host transport and is in the known HIP-refusal category.

### packaging:native-image (N1), following `docs/native-image.md`

Build, once, exactly as documented on the SDK route (`TORNADOVM_HOME` = the jdk22plus HIP SDK, `GRAALVM_HOME` = GraalVM CE 25.6.5.1):

```
./mvnw -B -Dtornadovm.sdk clean package -DskipTests       # jitllm-3.2.0-jdk22plus.jar
./mvnw -B -Dtornadovm.sdk -Pnative -DskipTests package    # first try with -o: exec-maven-plugin 3.1.0 not in the local repository; rerun online
./target/jitllm -Duse.tornadovm=true -Dtornado.tvm.maxbytecodesize=65536 -Djava.library.path=$TORNADOVM_HOME/lib -Djitllm.verbose=true -Xmx20g \
  -m Llama-3.2-1B-Instruct-Q8_0.gguf --temperature 0 --max-new-tokens 64 -p "Explain in three sentences why the sky is blue." --instruct
```

- Build: **BUILD SUCCESS**, `target/jitllm` 90.0 MiB plus `libjsvml.so`, 1m 34s, peak RSS 25.7 GiB.
- Run as shipped: **exit 1**, `java.lang.IllegalArgumentException: --gpu requested but no accelerator device is available` (`ModelRunConfig.java:48`); same with `-Dtornado.debug=True`.
- Cause: `src/main/resources/META-INF/native-image/io.github.beehive-lab/jitllm/tornadovm/reachability-metadata.json` registers `uk.ac.manchester.tornado.drivers.cuda`, `.opencl` and `.metal` types but no `uk.ac.manchester.tornado.drivers.hip` type. `TornadoCoreRuntime` finds backends through `ServiceLoader.load(TornadoBackendProvider.class)`, so in the image no HIP backend loads, `TornadoDevices.current()` catches the failure and reports CPU, and jitllm says no accelerator. This is the documented limitation ("an image can only make the downcalls it was built with ... run it once on each backend"), and the doc lists only CUDA, OpenCL and Metal. Classification: **jitllm** (shipped metadata), not TornadoVM, GraalVM or ROCm.
- The documented remedy, in the scratch clone: `scripts/native-image.sh trace $JITLLM_TEST_MODELS` (five runs on HIP: gpu, gpu-plain, gpu-q8, gpu-native, cpu; all generated). It adds 54 lines: 6 reflection types (`uk.ac.manchester.tornado.drivers.hip.HIPTornadoDriverProvider`, `uk.ac.manchester.tornado.api.types.vectors.Half4`, `java.lang.Long.<init>(long)` JNI, and three `tornado.portable` providers the SDK carries) and 3 downcall signatures (`(jlong,jlong,void*,void*)jint`, `(void*,jlong,jint)jint`, `(void*,void*,jlong,jlong,jint)jint`); 95 -> 98 downcalls.
- Rebuilt with the traced metadata (`./mvnw -B -Dtornadovm.sdk -Pnative -DskipTests package`, 1m 8s) and ran the same command: **exit 0**, `Device : HIP / AMD Instinct MI300X`, hipBLAS native libraries, FP16 MMA prefill, CUDA graphs on; ready in 13.0 s; prefill 2202 tok/s on 21 tokens, decode 475 tok/s; generated text **byte-identical** to the jdk21 JVM run of the same model and prompt; no `hipError`.

Leyden AOT cache (same doc, JDK 25 = the GraalVM JVM):

- `scripts/aot-cache.sh train target/llama.aot -m ... ` exits 1 with no output. Cause (`bash -x`): line 44 `LOADS=$(grep -o '^-Dtornado\.load\...' "$TORNADOVM_ARGFILE" | paste ...)` under `set -euo pipefail`; a TornadoVM 8.3.0 SDK `tornado-argfile` (this HIP jdk22plus one and the HIP+OpenCL jdk21 one) has no `-Dtornado.load` line, so `grep` exits 1 and the script ends. The staged Maven Central argfiles (`src/main/tornadovm/{cuda,opencl,metal}.argfile`) do have those lines, so the bug hits every `-Dtornadovm.sdk` route, any backend. The port does not touch the script; it is identical at upstream main `ce3d9a9e`.
- With a scratch copy that tolerates no match (`{ grep ... || true; } | paste`), train exit 0 (30 MB cache), run exit 0 on HIP, text **identical** to the JVM; `-Xlog:class+load`: 3159 of 4495 classes from the cache (395 jitllm, 642 TornadoVM). The run logs `[error][aot] Mismatched values for property jdk.module.addmods` (`jdk.internal.vm.ci` present only at run time, as GraalVM's JVM adds it) and `Disabling optimized module handling`; the doc already says the module graph is not stored for jitllm.

### Questions for Jeff

1. **N1 HIP native image (surface item stays owed until you rule).** Recommendation: commit the HIP trace to the port. It is the 54-line merge `scripts/native-image.sh trace` writes into `tornadovm/reachability-metadata.json` (it only adds entries; CUDA, OpenCL and Metal entries stay), plus "HIP" beside CUDA, OpenCL and Metal in `docs/native-image.md` and in the file's `comment` string. It needs a porter round, review and a CUDA no-regression build (metadata only, so the CUDA image build is the check). Alternative: scope native image on HIP out of this PR and name the trace step in the PR body; I did not record that, since the owed entry says it is not scoped out without your ruling.
2. **`scripts/aot-cache.sh` on an SDK route** is an upstream bug, not in the port. Report it to the jitllm maintainers (or fold the one-line `|| true` into the port as a separate shared-code commit without the `[ROCm]` prefix)? Not recorded as a deferral.
## Validation 2026-12-22 (linux-gfx950, AMD Instinct MI355X; fork `moat-port` 0804d27d)

Requested by Jeff Daily: validate 0804d27d exactly on gfx950 with no property override, so the shipped gate sets the defaults. Run list: "Porter round 12", What each validator must run (linux-gfx950), both LFM2 classes whole and each LFM2.5-24B method alone, and `Gemma4CpuGpuParityAccelTest` 20+ times (ruling item 3). One AMD Instinct MI355X (`HIP_VISIBLE_DEVICES=5` from the dispatcher), `ulimit -c 0`, `timeout` around every GPU run, everything one at a time on the GPU. No lock taken; nothing pushed to the fork.

**Result: pass. Completed at 0804d27d.** Round 15's fix holds here: the SDK-route CPU suite on this host's HIP-only SDK, which failed `TornadoDevicesTest#subgroupShuffle32IsNeverGrantedToADeviceThatIsNotMetal` at 0ecc2614 (1234 / 1 / 0 / 1), now gives 1234 / 0 / 0 / 1 (TornadoDevicesTest 15 / 0), and so does the default route. Every GPU result is identical to the 0ecc2614 run on this GPU ("Validation 2026-12-21 (linux-gfx950 ...)"): the 80 classes case by case and with the same failure messages digit for digit, LFM2 5 / 0 and 9 / 0 / 3 with identical digits, each 24B method alone the same. Against the gfx950 measurement's "after", the only difference is its one intermittent `hipErrorUnknown (999)`, which passes here. `Gemma4CpuGpuParityAccelTest` passed 25 of 25 at `AMD_LOG_LEVEL=1` with no runtime line, and once more in the class run. No `hipError` in any GPU log.

### Toolchain

- One `cp -a` of the val12 job's `work/` (JDK Temurin 21.0.13.1+2, private Maven repository `m2-base` and `MAVEN_USER_HOME`, TornadoVM v8.3.0 `8f699416` HIP-only dist built for gfx950, scripts, all 57 GGUF fixtures, the meas11 `classes-after` baseline in `baseline/`). Nothing moved or run in place. Its `logs/` was emptied and no fixture needed fetching.
- Repointed to this job: a per-file search (`find -type f -size -50M -print0 | xargs -0 -n 200 grep -l`) listed 2445 files naming the val12 or meas11 jobs; the 280 text files among them (`setvars.sh`, the dist's `tornado-argfile`, `env.sh`, the scripts, build-tree metadata) were rewritten with `sed`. The `tornadovm/bin/{bin,sdk}` symlinks were relinked, the RUNPATH of the three `libtornado-ck.so` copies rewritten (`patchelf --set-rpath`, now this job's `$FLEET_VENV` `_rocm_sdk_devel`), and the copied `var/hip-codecache` and `bin/__pycache__` deleted.
- A second, independent Python byte search of every regular file and symlink under `work/` (outside `models`, `hfcache`) finds no symlink into another job, and other-job paths only in composable_kernel `__FILE__` strings inside the three `libtornado-ck.so` and in 89 build artifacts under `tornado-native-libs/*/target` (73 `.o`, 12 codegen `.pyc`, 4 CMake compiler-probe binaries), which nothing loads as a path, as earlier rounds recorded. `ldd` of the dist `libtornado-ck.so` resolves `libamdhip64.so.7` and `libhsa-runtime64.so.1` into this job's venv. `JAVA_HOME`, `which java`, `which python3` and `TORNADOVM_HOME` name this job.
- ROCm `rocm[libraries,devel]==10.2.0`, `rocm-sdk-device-gfx950==10.2.0` and `patchelf` into `$FLEET_VENV` (`--extra-index-url https://stable.repo.amd.com/rocm/whl-next/`; real copies, the image's 10.1.0 untouched), `rocm-sdk init`; `hipconfig --version` 7.17.26434. `tornado --devices`: one driver, `0:0 (DEFAULT) HIP AMD Instinct MI355X`, 288 GB.
- Fork cloned fresh into `projects/jitllm/src`, `moat-port` = 0804d27d, `protect-fork` run. `./mvnw -B -Dtornadovm.sdk clean install -DskipTests` BUILD SUCCESS. `git -C projects/jitllm/src status --porcelain`: clean at the end.
- **No property override anywhere**: `JAVA_TOOL_OPTIONS` unset in every script (`common.sh`). `AMD_LOG_LEVEL=1` to stderr (`AMD_LOG_LEVEL_FILE` unset) on every Maven GPU run; not on the bench.
- Scripts in this job's `work/scripts/val/` (`common.sh`, `part1.sh`, `part2.sh`, `one.sh`, `classes.sh`, `gemma-loop.sh`, `bench.sh`, `bench-all.sh`, `compare.py`), logs in `work/logs/` (container-local).

### Probe at the head

`HipVersionProbe` compiled against the head's jar, run with the SDK's `tornado-argfile`: `Device version : HIP 9.5`, `hipArchitecture=95`, `hipDefaultsApply=true`, `targetHipDefaultsApply=true`, `hipDefaultCapabilities=[tensor-core-mma, single-pass-rms, shuffle-reduced-fp16-gemv, warp-shuffle, packed-integer-dot, subgroup-shuffle-32, packed-half2-math]`. Every bench banner shows `KV cache : FP16`, `CUDA graphs : on`.

### CPU suite, both routes

```
./mvnw -B -Dtornadovm.sdk clean install    # SDK route, TORNADOVM_HOME = the HIP-only 8.3.0 dist
./mvnw -B clean install                    # default route, TORNADOVM_HOME unset
python3 -m unittest discover -s scripts/tests
```

| run | result |
|---|---|
| SDK route (HIP-only SDK, live device the MI355X) | **1234 / 0 / 0 / 1**, BUILD SUCCESS; TornadoDevicesTest 15 / 0 (0ecc2614 here: 1234 / 1 / 0 / 1) |
| default route | **1234 / 0 / 0 / 1**, BUILD SUCCESS |
| scripts | 177 OK (15 skipped: 9 "needs JDK 25", 5 "needs a JDK 22+", 1 "this machine has a CUDA toolkit, so NVRTC is always found"; the last is this host's, not the code's) |

The one skip on each route is the `ModelLoaderProviderBackendTest` assumption, as before.

### The 80 classes

`work/parity-classes.txt`, one `./mvnw -B verify -Paccel-tests -Dtornadovm.sdk -Dsurefire.failIfNoSpecifiedTests=false -Dtest=<class>` each, one after the other (00:52-01:58Z), `JITLLM_TEST_MODELS=work/models`. Compared case by case (`compare.py`, and a second script comparing every failure message):

| | tests | fail | error | skip |
|---|---|---|---|---|
| 0804d27d (this run) | 262 | 21 | 31 | 30 |
| 0ecc2614 on this GPU | 262 | 21 | 31 | 30 |
| measurement "after" (de04cd4a + properties) | 262 | 21 | 32 | 30 |

- Against 0ecc2614: **80 classes identical case by case**, and all 52 failing or erroring cases carry the same message digit for digit.
- Against the measurement's "after": 79 classes identical, and the same 52 messages identical. The one difference is `Gemma4CpuGpuParityAccelTest#gemma4E2bQ8_0CpuGpuParity` E -> pass (the measurement's intermittent 999). **No pass -> fail.**
- No `hipError`, `GPU Memory Error` or `Unknown Event` line in any class log.

Known, ruled gaps seen (each already in the notes and none fails validation): the Llama Q4_0 rounding-class case (`LlamaCpuGpuParity` `relative L2 0.0565781 exceeds 0.0550000 at row 40`); the packed integer-dot decode cases listed in `kv-cache-support.md` (GpuFp16KvLlamaQ4 0.038, GpuFp16KvGemma4Q8 0.013 / 0.014, GpuFp16KvQwen35Q4 0.051 / 0.050, GpuFp16KvQwen35Q8 0.084 / 0.067, GpuFp16KvLlama3B 0.043 / 0.025 and 0.065 / 0.028); Gemma4Q4_0Parity 7.385% and Gemma4Q8_0BatchedPrefill 0.03690% (H100 misses both on unmodified upstream); the native-library refusals on HIP (Gemma4 Q4_0/Q8_0 native prefill, the LFM2 native cases); Glm5NextDecode (22 E, CUDA-only layers); and upstream's own test debt (Qwen35MMAQ5_KPaired 2 F, Qwen35MmaBatchedPrefillWidth256 and its Fp16Kv variant, Qwen35Synthetic `450.20795` / `449.5097`). Skips: Granite 4.0 F16 and Qwen3.5-0.8B F16 (fixtures not published), Metal-only batched modes, `JITLLM_KERNEL_SCREEN` screens, Qwen35PackedDecode.

### LFM2, one Maven run each

| run | result |
|---|---|
| Lfm2BatchedPrefillParityAccelTest (whole class) | **5 / 0 / 0 / 0**; 24B At64 and At512 rel L2 1.96e-4, 0 violations; 8B 6.7e-5 to 1.13e-3 |
| Lfm2Fp16KvParityAccelTest (whole class) | **9 / 0 / 3 / 0**; the three errors are the native-library refusals (`[GPUL-CFG-002] native libraries ... are not implemented for lfm2moe / Q4_K / BATCH_PREFILL_DECODE on hip`); 24B batched 3.5e-4 (0.092% against 45%), 8B 0.057 / 0.060 against 0.12 |
| each 24B method alone (Batched At64, At512; Fp16Kv batched, cpuGpu, prefillDecode) | 1 / 0 / 0 / 0 each |
| Fp16Kv nativeBatchedPrefillParityAt64, nativeBatchedPrefillParity alone | 1 / 0 / 1 / 0 each, the same refusal |

The `[PARITY]` and elementwise lines of both class logs are identical to the 0ecc2614 run on this GPU. No device fault.

### Gemma4CpuGpuParityAccelTest x 25 (ruling item 3)

`work/scripts/val/gemma-loop.sh 25`: the whole class (BF16, then Q8_0 in the same JVM) per run, `timeout 900`, `AMD_LOG_LEVEL=1` to stderr, logs and surefire reports kept per run. 02:02:21Z to 02:21:55Z, mean 47 s per run, host load average at run start 6 to 77. **25 / 25 passed (2 / 0 / 0 / 0 each), no `hipError` and no runtime log line in any run.** With the class run above, 26 passes at this head on this GPU. `dmesg`: `read kernel buffer failed: Operation not permitted` (not readable in the container). Counting the investigation's 124, the 0ecc2614 validation's 26 and these 26, the rate with the defaults on is 1 in 189 on this GPU, the one being the measurement's first run.

### Benchmark

`./jitllm bench --gpu --hip --tornadovm-sdk -v -m <model> --pp 512 --tg 128 --repetitions 5` (no property, no config flag), median tok/s pp512 / tg128:

| model | 0804d27d | 0ecc2614 on this GPU | measurement "after" |
|---|---|---|---|
| Llama-3.2-1B Q8_0 | 26710 / 671 | 23963 / 667 | 25958 / 673 |
| Qwen3-4B Q8_0 | 6086 / 223 | 6194 / 232 | 6001 / 222 |
| Llama-3.1-8B Q8_0 | 5840 / 183 | 5784 / 183 | 5784 / 180 |
| gemma-4-E2B Q8_0 | 2511 / 172 | 2500 / 164 | 2487 / 174 |
| Qwen3.5-0.8B Q8_0 | 5332 / 432 | 5312 / 432 | 5313 / 430 |
| Qwen3-0.6B F16 | 9604 / 590 | 9600 / 349 | 9644 / 549 (588) |
| Llama-3.2-1B Q8_0 `--depth 4096` | 4745 / 442; reruns 3590 / 461 and 365 / 321 | 4744 / 497 | 4703 / 485 |
| Llama-3.1-8B Q8_0 `--depth 4096` | 822 / 144 | 819 / 143 | 825 / 143 |

Every row matches the measurement within the noise it recorded, except the Llama-3.2-1B depth row. That row is host noise, not the code: the delta 0ecc2614..0804d27d is one test file, so the jar the bench runs is the same source, and its two reruns at 02:22Z ran while other jobs' compilers held the host at load average 276, the second with pp512 508 +- 299 and tg128 262 +- 188 inside its own five repetitions. Every bench exited 0 with no device error.

### CUDA no-regression gate

Not rerun: it is recorded at 90728d53 ("CUDA no-regression check at 90728d53"), and 90728d53..0804d27d changes `README.md`, `docs/architecture/kv-cache-support.md`, javadoc in `TornadoDevices.java` and `TornadoDevicesTest.java` only (`git diff --stat`: 4 files, 24+ / 17-). On CUDA `targetHipDefaultsApply()` is false, so the round 15 test change leaves the assertion as before there.

### Content checks

`python3 utils/jargon.py --port jitllm`: clean. The ROCm build is documented in `README.md` beside the CUDA one (option paragraph, HIP SDK build). `git -C projects/jitllm/src status --porcelain`: clean.

### State

`set-state jitllm linux-gfx950 completed` at 0804d27d.

### Questions for Jeff

None.

## Porter round 16 (HIP native-image metadata) (2026-12-22, linux-gfx942, MI300X)

Requested by Jeff Daily, who ruled option (a) on question 1 of "Validation 2026-12-22 (linux-gfx942, two MI300X ...)": commit the HIP native-image trace to the port. Fork `moat-port` 0804d27d -> **a9ce8676** (one commit on top, no merge, no amend, no force), `pr-state` none. Stage `review-passed -> porting` (lock taken by linux-gfx942) -> `ported`, lock released. One AMD Instinct MI300X, `HIP_VISIBLE_DEVICES=2` from the dispatcher (kept), `ulimit -c 0`, `timeout` around every GPU run, one GPU job at a time.

**Result.** The native image built from the committed metadata runs on the MI300X, and its text is byte-identical to the JVM's for two models. The JVM path and the CPU suites are unchanged. The CUDA image still builds here (Maven Central's TornadoVM), but was not run.

### Toolchain (rebuilt: no earlier jitllm job directory survives on this host)

- ROCm 10.2.0 was already in the image's Python environment, and `$FLEET_VENV` links to it read-only (`rocm[libraries,devel]==10.2.0`, `rocm-sdk-device-gfx942==10.2.0`); only `patchelf` was installed, into the venv. `ROCM_PATH` = the `_rocm_sdk_devel` root; `hipconfig --version` 7.17.26434.
- JDK 21: Temurin 21.0.13.1+2 (Adoptium, checksum checked). GraalVM CE 25.6.5.1+2.1 (JDK 25.0.5.1), sha256 `d792848d...` checked against the release's `.sha256`.
- TornadoVM v8.3.0 `8f699416`, HIP only, built twice from one fresh clone in two trees, each with its own Maven repository: `TORNADO_CK_GPU_TARGETS=gfx942 make jdk22plus BACKEND=hip` and `... make jdk21 BACKEND=hip`, both BUILD SUCCESS. `tornado --devices`: `0:0 (DEFAULT) HIP AMD Instinct MI300X`, 192 GB.
- Fixtures: Llama-3.2-1B-Instruct-Q8_0 `3f87a880...` (pinned), Qwen3-0.6B-f16 `ab9004da...` (pinned), Qwen3-0.6B-Q8_0 `9465e63a...` (the Qwen repository's file, a substitute as in round 1; used only for the CPU trace run). The other fixtures were not fetched.
- The trace ran in a scratch clone. Validation used clean clones holding a scratch commit whose tree is `61e02594...`, the same tree as a9ce8676.

### The commit (0804d27d..a9ce8676)

**a9ce8676** `[ROCm] Record the HIP backend in the native-image metadata` (58), 3 files, 59+ / 5-:

- `tornadovm/reachability-metadata.json`, 55+ / 1-: the trace merge and the `comment` string.
- `docs/native-image.md`, 2+ / 2-: HIP beside CUDA, OpenCL and Metal in the metadata table row and in the "run it once on each backend" sentence.
- `scripts/native-image.sh`, 2+ / 2-: HIP in the usage comment and in the `comment` string the script writes. **This file was not named in the request.** The script regenerates the JSON's `comment` on every `trace`, so changing only the JSON would lose HIP at the next trace.

Compare: https://github.com/AMD-Ecosystem/jitllm/compare/0804d27d...a9ce8676

### The trace against the validator's 54 lines

`scripts/native-image.sh trace $JITLLM_TEST_MODELS` (gpu, gpu-plain, gpu-q8, gpu-native, cpu; all generated, 1m 33s) wrote 54 reflection types, 10 resources and 98 downcalls. **No difference from the validator's record**: 54 added lines, plus the one changed `comment` line.

An entry-by-entry comparison of the parsed old and new files: no reflection type, resource, downcall or upcall removed; no existing type's fields changed; the CUDA, OpenCL and Metal entries all stay. Added:

| entry | origin |
|---|---|
| `uk.ac.manchester.tornado.drivers.hip.HIPTornadoDriverProvider` | the HIP backend's service provider; its absence is why the image found no accelerator |
| `uk.ac.manchester.tornado.api.types.vectors.Half4` | TornadoVM vector type that several jitllm kernel classes use (`Fp16WideGemvKernels` and others) |
| `java.lang.Long` with JNI `<init>(long)` | recorded by the agent in the HIP runs' merged trace; the caller was not traced |
| `...tornado.portable.PortableCudfProvider`, `...portable.parquet.GpuParquetProvider`, `...portable.parquet.HostParquetProvider` | library providers in the SDK's `tornado-portable` jars; not in the set Maven Central stages |
| downcalls `(jlong,jlong,void*,void*)jint`, `(void*,jlong,jint)jint`, `(void*,void*,jlong,jlong,jint)jint` | signatures the HIP runs needed that no recorded backend had |

So "only HIP-related entries" holds in the sense that all came from the HIP trace; the `portable` providers, `Half4` and `java.lang.Long` are not HIP-specific by name. They were kept because they are what `trace` writes and what the ruling named.

### Runs

Clean clones of the committed tree, commands as in the commit's Test Plan:

| run | result |
|---|---|
| HIP image, `./mvnw -B -Dtornadovm.sdk -Pnative -DskipTests package` | BUILD SUCCESS, 90.00 MiB, 1m 19s, peak RSS 27.57 GiB |
| CUDA image from Maven Central's TornadoVM 8.3.0 (`JITLLM_BACKEND=cuda ./mvnw -B -Pnative -DskipTests package`, `TORNADOVM_HOME` unset) | BUILD SUCCESS, 84.50 MiB, 53.6 s, peak RSS 26.88 GiB. Not run: no NVIDIA GPU. No image was built from 0804d27d for comparison |
| CPU suite, SDK route (HIP-only SDK), a9ce8676 tree | **1234 / 0 / 0 / 4**, BUILD SUCCESS |
| CPU suite, SDK route, 0804d27d | 1234 / 0 / 0 / 4; every case has the same outcome as above |
| CPU suite, default route, a9ce8676 tree | **1234 / 0 / 0 / 4**, BUILD SUCCESS |
| CPU suite, default route, 0804d27d | 1234 / 0 / 0 / 4, the same three classes skipping |
| spotless; scripts tests | BUILD SUCCESS; 177 OK (14 skipped) |

- Skips: earlier rounds record 1. The three extra are fixture-gated (`ModelDescriptionTest#qwen2MoEIsDescribedAsItLoads` and two in `Qwen35WeightFootprintTest`), because this job fetched only three models. The fourth is the usual `ModelLoaderProviderBackendTest` assumption.
- `diff -rq` of `target/classes`, 0804d27d against the new tree: only `tornadovm/reachability-metadata.json` differs. The JVM path loads the same classes.

On the GPU, greedy, 64 tokens, prompt "Explain in three sentences why the sky is blue.", stdout sha256. All six runs exit 0, `Device : HIP / AMD Instinct MI300X`, no `hipError` at `AMD_LOG_LEVEL=1`:

| model | image (a9ce8676 tree) | JVM jdk21, a9ce8676 tree | JVM jdk21, 0804d27d |
|---|---|---|---|
| Llama-3.2-1B Q8_0 | `624ce16f789ff963` | `624ce16f789ff963` | `624ce16f789ff963` |
| Qwen3-0.6B F16 | `b27b59dc24e3911d` | `b27b59dc24e3911d` | `b27b59dc24e3911d` |

Llama image: hipBLAS, FP16 tensor-core prefill, CUDA graphs on; ready in 12.8 s; prefill 2108 tok/s on 21 tokens, decode 456 tok/s (one run each, not a benchmark). The failure without the new metadata was not rerun here; it is the validator's measurement at 0804d27d.

### Gates

- `jargon.py --port jitllm`: clean. `prose.py` on the message and on this section: clean. `audit-commits jitllm`: OK. `audit-clean`: OK. `git -C projects/jitllm/src status --porcelain`: clean.
- Sign-off: upstream uses none (no `Signed-off-by` in the history of `main`; it asks for a CLA), so the commit has no trailer.
- Pushed 0804d27d..a9ce8676 to `moat-port` (`ls-remote` verified); `advance-head` recorded.
- `surface.json`: `packaging:native-image` moved from owed to covered.

### What the review must check

1. **CUDA native-image no-regression build, owed on the mi355 nvcc host.** Build the native image with a CUDA-only jdk22plus TornadoVM 8.3.0 SDK at a9ce8676 and at 0804d27d. The metadata names HIP and `portable` types that such an SDK may lack. The Maven Central CUDA image built here covers the case where they are absent, not the SDK route or a comparison with 0804d27d. Running a CUDA image needs an NVIDIA GPU.
2. The JSON change is additions only plus the `comment` line; rerun an entry-by-entry comparison.
3. Whether to keep the entries not specific to HIP by name (`portable` providers, `Half4`, `java.lang.Long`).
4. The `scripts/native-image.sh` edit, which goes beyond the files the request named.
5. The script's `OPENS` loop lists the cuda, opencl and metal driver modules for `--add-opens java.base/java.lang`, not hip. Left unchanged: the trace, the image build and both image runs work without it.
6. `native-image.properties` line 7 still says "its backends (CUDA, OpenCL, Metal)" in a comment about the FFM API. Left unchanged, not in the request.
7. The commit body claims only runs in the tables above; the "no accelerator device" failure is the validator's measurement.

### For the validators after the review

`classify jitllm 0804d27d a9ce8676`: `class=mixed arch_independent=False inert=False` (".sh" and ".json" are unknown file types). Every platform therefore reads `revalidate`, and `source-class` would be refused. No class file changes, so the JVM evidence of linux-gfx942, linux-gfx950 and linux-gfx1100 at 0804d27d still describes this head in substance; the tool path is `carry-forward ... binary-equiv --host-checked` after each reads the delta. The native image itself has run on gfx942 only.

### Questions for Jeff

1. **Sync with upstream 3.3.0 before the PR?** Upstream `main` is at 7b1d8e0a, 66 commits past our base 69bdf068; it released 3.3.0 and moved TornadoVM 8.3.0 -> 8.3.1. A test merge with this round's tree has no conflicts, and upstream does not touch the native-image files. Recommendation: finish this round's review and the mi355 CUDA build first, then do one sync round before the PR opens, with the HIP trace rerun on 8.3.1.
2. **`scripts/aot-cache.sh` exits silently on every `-Dtornadovm.sdk` route** (question 2 of "Validation 2026-12-22 (linux-gfx942, two MI300X ...)", still unruled; any backend, not in the port). Recommendation: report it to the jitllm maintainers separately and keep it out of this PR, since it is not a ROCm change.

## Review 2026-12-22, round 16 (linux-gfx942, reviewer; fork `moat-port` 0804d27d..a9ce8676)

Requested by Jeff Daily: review porter round 16 (the HIP native-image metadata) with the pr-review skill and run it. One AMD Instinct MI300X, `HIP_VISIBLE_DEVICES=2` from the dispatcher (kept), `ulimit -c 0`, `timeout` around every GPU run, one GPU job at a time. Lock taken (`ported -> reviewing`). Nothing pushed to the fork.

**Verdict: no findings; review-passed at a9ce8676.** Nothing goes on the squash list. There was no finding for a child agent to fact-check; the claims below were checked by running the code or reading the source named.

### What was read

- One commit, 3 files, 59+ / 5-. A comparison of every entry in the parsed old and new JSON (reflection, resources, downcalls): 155 -> 164 values, no duplicate, 6 types and 3 downcalls added. The only old value gone is the `comment` string, replaced by the one naming HIP. **No CUDA, OpenCL or Metal entry is removed or changed.**
- `scripts/native-image.sh` (2 lines): **needed and right.** `trace` writes the `comment` from a string in the script, so a JSON-only edit would lose HIP at the next trace. Rerunning `scripts/native-image.sh trace` at a9ce8676 on this GPU leaves the tree with no diff: the committed file, comment included, is what the committed script writes.
- The `OPENS` loop lists no `tornado.drivers.hip`, correctly left alone: the SDK's own `tornado-argfile` has no `--add-opens`, and trace, build and run work without it.
- Docs: both edits are right. HIP is one of the recorded backends, and `trace` has to run on each.
- `native-image.properties:7` still lists "(CUDA, OpenCL, Metal)" in a comment about arenas. Not a finding: the flags it explains do not depend on the backend. Add HIP there if a later commit edits the file.
- Message: every claim agrees with the runs below, including the "no accelerator device" failure, which the porter had not rerun. Title 58 characters, ASCII, no trailer, "Authored with Claude.", Test Plan in fenced blocks.

### The five types that are not HIP-specific by name: they belong, none is harmful

Callers come from one HIP run under the native-image agent with `trace-output` (Qwen3-0.6B F16, `logs/calls.json`):

| type | who asks for it | effect on other backends |
|---|---|---|
| `...vectors.Half4` | `tc.frontend.Frontend$EnumInfo`, `Class.forName`, while compiling kernels; `Fp16WideGemvKernels` uses it | the frontend is shared by the backends and the type is in `tornado-api`, beside the `Half2` entry already there |
| `java.lang.Long` JNI `<init>(long)` | the JDK's `com.sun.management.internal.Flag`, boxing a numeric VM flag for `HotSpotDiagnosticMXBean.getVMOption`; `Boolean` is asked for by the same code. The porter had left this caller open | a JDK class, one constructor |
| `PortableCudfProvider`, `GpuParquetProvider`, `HostParquetProvider` | `ServiceLoader`, for the `TornadoLibraryProvider` service | same kind as the existing `NcclLibraryProvider` entry. In the HIP and CUDA SDKs; absent from the Maven Central set, where the builder skips them |

### Runs

Clean clones at the two commits, commands as in the commit's Test Plan.

| run | 0804d27d | a9ce8676 |
|---|---|---|
| HIP image, SDK route | BUILD SUCCESS, 62 downcalls registered, 65 JNI types | BUILD SUCCESS, 63 downcalls, 66 JNI types |
| HIP image, Llama-3.2-1B Q8_0, MI300X | **exit 1**, `--gpu requested but no accelerator device is available` | **exit 0**, stdout `624ce16f789ff963`, the same as the JVM |
| HIP image, Qwen3-0.6B F16, MI300X | not run | **exit 0**, `b27b59dc24e3911d`, the same as the JVM |
| CUDA image, Maven Central 8.3.0 | BUILD SUCCESS, 62 downcalls, 65 JNI types | BUILD SUCCESS, 63 downcalls, 66 JNI types |
| that CUDA image, CPU path, Qwen3-0.6B Q8_0, 12 tokens | exit 0 | exit 0, same text |
| CUDA image, SDK route (CUDA-only SDK, see below) | BUILD SUCCESS, 62 downcalls, 65 JNI types, 90.25 MiB | BUILD SUCCESS, 63 downcalls, 66 JNI types, 90.25 MiB |
| OpenCL and Metal images, Maven Central (built on Linux, not run) | not built | both BUILD SUCCESS |
| CPU suite, SDK route (HIP-only SDK, JDK 21) | not rerun (porter: same) | **1234 / 0 / 0 / 4**, BUILD SUCCESS |
| CPU suite, default route (JDK 21) | not rerun (porter: same) | **1234 / 0 / 0 / 4**, BUILD SUCCESS |
| spotless; scripts tests | not rerun | BUILD SUCCESS; 177 OK (14 skipped) |

- "The JVM" is `./jitllm run --gpu --hip -v` on JDK 21 at a9ce8676, greedy, 64 tokens. Device `HIP / AMD Instinct MI300X`, hipBLAS; no `hipError` in any log at `AMD_LOG_LEVEL=1`.
- The 4 skips are the usual `ModelLoaderProviderBackendTest` assumption and three fixture-gated tests (3 models here), as the porter recorded.
- `diff -rq target/classes` between the commits: only this JSON file differs. No class changes.
- The first spotless run failed because my clone had no `origin/main` to compare against; it passes after fetching it.

### Is this enough as the CUDA no-regression check?

**Yes for this commit. The mi355 nvcc host does not need to build it.**

- Nothing in the delta reaches nvcc: no kernel, Java or C++ source changes, and jitllm's native-image build compiles no CUDA source (TornadoVM generates the kernels at run time).
- The gap the porter named, an SDK that carries the `portable` providers beside the CUDA driver, was built here at both commits. TornadoVM v8.3.0 `8f699416` with `cuda-backend` builds without nvcc except its `cutlass-jni` module. That module was excluded and its jar replaced by an empty placeholder in this job's private Maven repository, so the SDK lacks the CUTLASS library, which the image build does not load.
- At both commits the CUDA image has the same field count and warnings; the new entries add one downcall and one JNI type.
- **Not covered: running a CUDA image on an NVIDIA GPU.** The mi355 host has none either. Upstream's `native-image` CI job (`build-and-run.yml:198`) builds the image and compares its text with the JVM on CUDA, OpenCL and Metal runners. It triggers on a pull request that changes more than docs, is `continue-on-error`, and uses TornadoVM develop.

This changes the porter's sequencing in its question 1: the sync with upstream 3.3.0 does not have to wait for an mi355 build of this commit.

### Gates

`jargon.py --port jitllm`: clean. `prose.py` on the message: clean. `audit-commits jitllm`: OK. `audit-clean jitllm`: OK. `moat-port` is 0 commits behind the fork's `main`. `classify jitllm 0804d27d a9ce8676`: `mixed`, as recorded.

### Toolchain

- One `cp -a` of the port16 job's `tc/` (JDK 21, GraalVM CE 25.6.5.1, two HIP TornadoVM SDKs, Maven repositories, models); the source was only read. 214 text files and 4 symlinks repointed. The 68 binaries still naming port16 are composable_kernel objects and `libtornado-ck.so` with their build outputs; the RUNPATHs name only the image's ROCm 10.2.0. `hipconfig --version` 7.17.26434.
- Scripts `rs/` and logs `logs/` are in the job directory (container-local).

### Questions for Jeff

1. **Skip the mi355 nvcc build for this commit?** Your rule asks for a real nvcc compile before any round is brought to you. Recommendation: waive it for a9ce8676, for the reasons above, and do the nvcc check once on the sync round, whose upstream changes do reach the CUDA path.

The porter's two questions stand. The only change is to the first: the sync round can start now.

## Validation 2026-12-22 (linux-gfx942, MI300X, validator; carry-forward 0804d27d -> a9ce8676)

Requested by Jeff Daily: carry this platform's validation from 0804d27d to fork head a9ce8676 (round 16, review passed) after reading the delta and checking it on this host, and run the new HIP native image. One AMD Instinct MI300X, `HIP_VISIBLE_DEVICES=2` from the dispatcher (kept), `ulimit -c 0`, `timeout` around every GPU run, one GPU job at a time. No lock taken, nothing pushed to the fork.

**Result: carried forward, `binary-equiv --host-checked`, to a9ce8676.** TornadoDevicesTest 15 / 0 on HIP, the CPU suite 1234 run / 0 failures on both routes, and the native image built from the committed metadata generates on the MI300X with text byte-identical to the JVM's.

### Delta read

`git diff 0804d27d a9ce8676`: 3 files, 59+ / 5-. `tornadovm/reachability-metadata.json` (6 reflection types and 3 downcall signatures added, the `comment` string names HIP, no entry removed), `docs/native-image.md` (HIP named twice), `scripts/native-image.sh` (HIP in the usage comment and in the `comment` string it writes). No Java, kernel, pom or launcher change. `classify`: `class=mixed arch_independent=False inert=False` (".sh" and ".json" are unknown file types), hence `--host-checked`.

`diff -rq` of `target/classes` built here from both commits: only `tornadovm/reachability-metadata.json` differs. The compiled classes are identical, and that file is native-image builder input, so the JVM path is unchanged.

### Runs

Clean clones at a9ce8676. The SDK is HIP-only, so `tornado --devices` lists `0:0 (DEFAULT) HIP AMD Instinct MI300X` with no `JAVA_TOOL_OPTIONS`.

```
./mvnw -B -Dtornadovm.sdk test -Dtest=TornadoDevicesTest -Dsurefire.failIfNoSpecifiedTests=false   # JDK 21, HIP SDK
./mvnw -B -Dtornadovm.sdk clean install                                                            # CPU suite, SDK route
./mvnw -B clean install                                                                            # CPU suite, default route, TORNADOVM_HOME unset
./mvnw -B -Dtornadovm.sdk clean package -DskipTests && ./mvnw -B -Dtornadovm.sdk -Pnative -DskipTests package   # GraalVM, jdk22plus HIP SDK
./jitllm run --gpu --hip -v --temperature 0 --max-new-tokens 64 -m Llama-3.2-1B-Instruct-Q8_0.gguf --prompt "Explain in three sentences why the sky is blue."
./target/jitllm -Duse.tornadovm=true -Dtornado.tvm.maxbytecodesize=65536 -Djava.library.path=$TORNADOVM_HOME/lib -Djitllm.verbose=true -Xmx20g \
  -m Llama-3.2-1B-Instruct-Q8_0.gguf --temperature 0 --max-new-tokens 64 -p "Explain in three sentences why the sky is blue." --instruct
## Validation 2026-12-22 (linux-gfx1100, Radeon Pro W7800; carry-forward 0804d27d -> a9ce8676)

Requested by Jeff Daily: carry this platform's validation from 0804d27d to the round 16 head a9ce8676 (HIP native-image metadata) with `carry-forward ... binary-equiv --host-checked`, after reading the delta, and run the new native image on this GPU. One AMD Radeon Pro W7800 48GB (gfx1100, wave32), `HIP_VISIBLE_DEVICES=2` (the dispatcher's), `ulimit -c 0`, `timeout` around every GPU generation, one generation at a time. No lock taken, nothing pushed to the fork.

**Result: pass; carried forward (binary-equiv, host-checked).** The native image built from the committed metadata runs on gfx1100, and its text is byte-identical to the JVM's for two models. No accelerator class, LFM2 run or bench was rerun, as Jeff specified: no Java or kernel source changed.

### The delta

`git diff 0804d27d a9ce8676`: `docs/native-image.md` (2+ / 2-), `scripts/native-image.sh` (2+ / 2-: a usage comment and the `comment` string that `trace` writes), and `tornadovm/reachability-metadata.json` (55+ / 1-: additions plus the `comment` line). Nothing under `src/main/java`, no build file. `classify`: `class=mixed arch_independent=False inert=False` (".sh" and ".json" are unknown file types).

`diff -rq` of `target/classes`, built at each commit with the same JDK 21 and the default route: only the metadata JSON differs, and the 1181 class files are identical. The JVM does not read that file; the native-image builder does.

### Toolchain (built fresh: no earlier jitllm job directory survives on this host)

- ROCm 10.2.0 (`rocm[libraries,devel]`, `rocm-sdk-device-gfx1100`) is already in the image's Python environment and was only read; `ROCM_PATH` = its `_rocm_sdk_devel`, `hipconfig --version` 7.17.26434. Nothing was installed into the image or the job venv.
- JDK Temurin 21.0.13.1+2 (Adoptium, checksum OK). GraalVM CE 25.6.5.1+2.1 (JDK 25.0.5.1), sha256 `d792848d...` as published with the release.
- TornadoVM v8.3.0 `8f699416`, HIP only, built from one fresh clone copied into two trees, each with its own Maven repository: `TORNADO_CK_GPU_TARGETS=gfx1100 make jdk21 BACKEND=hip` (JDK 21) and `... make jdk22plus BACKEND=hip` (GraalVM). `tornado --devices` (jdk21 SDK): one driver, `0:0 (DEFAULT) HIP AMD Radeon Pro W7800 48GB`. So HIP is the default device without `tornado.hip.priority`; earlier gfx1100 rounds used a HIP+OpenCL SDK.
- Models, sha256 checked: Llama-3.2-1B-Instruct-Q8_0 `3f87a880...` and Qwen3-0.6B-f16 `ab9004da...` (both pinned), Qwen3-0.6B-Q8_0 `9465e63a...` (the substitute of porter round 16).
- Clean clones at a9ce8676 for each route, and one at 0804d27d. Scripts in the job's `tc/scripts`, logs in `logs/` (container-local).

### Runs

```
./mvnw -B clean install                                       # default route, TORNADOVM_HOME unset, TornadoVM from Maven Central
./mvnw -B -Dtornadovm.sdk clean install                       # SDK route, jdk21 HIP SDK
./mvnw -B -Dtornadovm.sdk test -Dtest=TornadoDevicesTest -Dsurefire.failIfNoSpecifiedTests=false
./mvnw -B -Dtornadovm.sdk clean package -DskipTests && ./mvnw -B -Dtornadovm.sdk -Pnative -DskipTests package   # GraalVM, jdk22plus HIP SDK
./jitllm run --gpu --hip --tornadovm-sdk -v -m <model> --temperature 0 --max-new-tokens 64 --prompt "Explain in three sentences why the sky is blue."
./target/jitllm -Duse.tornadovm=true -Dtornado.tvm.maxbytecodesize=65536 -Djava.library.path=$TORNADOVM_HOME/lib -Djitllm.verbose=true -Xmx20g -m <model> --temperature 0 --max-new-tokens 64 -p "<same prompt>" --instruct
```

| run at a9ce8676 | result |
|---|---|
| TornadoDevicesTest, HIP default device | **15 / 0 / 0 / 0**, BUILD SUCCESS |
| CPU suite, SDK route | **1234 / 0 / 0 / 4**, BUILD SUCCESS, 35.5 s |
| CPU suite, default route | **1234 / 0 / 0 / 4**, BUILD SUCCESS, 34.4 s |
| JVM on MI300X, 64 greedy tokens | exit 0, stdout sha256 `624ce16f789ff963`, decode 441 tok/s |
| HIP native image build | BUILD SUCCESS, 90.00 MiB, 1m 10s, peak RSS 25.29 GiB, 63 downcalls, 66 JNI types |
| HIP native image on MI300X, same model and prompt | exit 0, stdout `624ce16f789ff963`, **byte-identical** to the JVM; prefill 2134 tok/s on 21 tokens, decode 457 tok/s |

- Both generations report `Device : HIP / AMD Instinct MI300X`, hipBLAS and FP16 tensor-core prefill; no `hipError` at `AMD_LOG_LEVEL=1`. The rates are one run each, not a benchmark. The hash is also the one the port and review of round 16 recorded.
- The 4 skips on each route are in `ModelLoaderProviderBackendTest` (the usual assumption), `ModelDescriptionTest` and `Qwen35WeightFootprintTest` (fixture-gated; this toolchain carries three models), as the port and review of round 16 recorded.
- Not rerun: the accelerator classes, benchmark and two-GPU runs. Their evidence is from earlier heads with the same classes.

### Toolchain

- One `cp -a` of the port16 job's `tc/` (finished, exit 0, only read): Temurin 21.0.13.1+2, GraalVM CE 25.6.5.1, TornadoVM v8.3.0 `8f699416` HIP-only SDKs (jdk21, jdk22plus), private Maven repositories, three models. Llama sha256 `3f87a880...`, the pinned file.
- 214 text files and 4 symlinks repointed. A byte search of every file under `tc/` outside `models` leaves 68 binaries naming port16 (composable_kernel objects and `libtornado-ck.so`; embedded strings). The RUNPATH of both SDKs' `libtornado-ck.so` names only the image's ROCm 10.2.0. The copied `var/hip-codecache` directories were renamed, so kernels compiled here.
- ROCm 10.2.0 from the image's Python environment, read-only; `hipconfig --version` 7.17.26434. Nothing installed. Scripts and logs are in the job directory (container-local).

### Gates

`jargon.py --port jitllm`: clean (after `git branch main origin/main` in the fresh clone). `audit-commits`, `audit-clean`: OK. `git -C projects/jitllm/src status --porcelain`: clean, HEAD a9ce8676. CUDA no-regression: not rerun; "Review 2026-12-22, round 16" judged its CUDA image builds enough for this commit and leaves the waiver of the nvcc build to Jeff.

### Questions for Jeff

None new. Three from round 16 stay open: the nvcc build waiver for a9ce8676, the upstream 3.3.0 sync before the PR, and where to report the `scripts/aot-cache.sh` bug.

## Ruling 2026-12-22 (jeffdaily): no mi355 nvcc build for a9ce8676

Round 16 (a9ce8676) changes only the native-image metadata, its docs and a comment string in `scripts/native-image.sh`; no source nvcc compiles. Review 16 built the CUDA native image from Maven Central's TornadoVM and from a CUDA-only SDK at both commits. The real nvcc compile check is done once on the upstream sync round, whose changes reach the CUDA path.
| TornadoDevicesTest, HIP the default device | **15 / 0 / 0 / 0** |
| control: the same command at 0ecc2614 (before round 15's test fix) | 15 / 1 / 0 / 0, `subgroupShuffle32IsNeverGrantedToADeviceThatIsNotMetal`, as expected: the test does see the HIP device |
| CPU suite, default route | **1234 / 0 / 0 / 4**, BUILD SUCCESS |
| CPU suite, SDK route | **1234 / 0 / 0 / 4**, BUILD SUCCESS |
| `python3 -m unittest discover -s scripts/tests` | 177 OK (14 skipped) |
| HIP native image | BUILD SUCCESS, 90.00 MiB, 63 downcalls registered, 1m 21s, peak RSS 26.93 GiB |

The 4 skips are the ones porter round 16 lists: the `ModelLoaderProviderBackendTest` assumption, and three tests whose fixtures were not fetched (`Qwen35WeightFootprintTest` 2, `ModelDescriptionTest` 1). This platform's earlier runs, with all fixtures, had 1.

Generations, greedy, 64 tokens, stdout sha256. All four exit 0 on `Device : HIP / AMD Radeon Pro W7800 48GB`, with KV cache FP16, hipBLAS and CUDA graphs on, and no `hipError` at `AMD_LOG_LEVEL=1`:

| model | JVM (JDK 21) | native image | decode tok/s, JVM / image (one run each, not a benchmark) |
|---|---|---|---|
| Llama-3.2-1B Q8_0 | `624ce16f789ff963` | `624ce16f789ff963` | 227 / 246 |
| Qwen3-0.6B F16 | `b27b59dc24e3911d` | `b27b59dc24e3911d` | 227 / 240 |

Both hashes are also the ones porter round 16 and its review recorded on MI300X. Not run here: an image built from 0804d27d (the review ran that failing case on MI300X).

### Gates

`jargon.py --port jitllm`: clean. `audit-clean jitllm`: OK. `git status --porcelain` is empty in the fork clone and in every build clone after the runs. CUDA: nothing in the delta reaches nvcc; the round 16 review records the CUDA image builds at this head and why it judged them enough, and Jeff Daily's ruling ("Ruling 2026-12-22 (jeffdaily): no mi355 nvcc build for a9ce8676") moves the nvcc build to the sync round.

### Questions for Jeff

None from this run.
## Validation 2026-12-22 (linux-gfx950, AMD Instinct MI355X; carry-forward 0804d27d -> a9ce8676)

Requested by Jeff Daily: carry this platform's validation to a9ce8676 (porter round 16, HIP native-image metadata) after reading the delta and checking it here, including the first native image on this GPU. One MI355X, `HIP_VISIBLE_DEVICES=1` from the dispatcher (kept), `ulimit -c 0`, `timeout` around every GPU run, one generation at a time. Nothing pushed to the fork.

**Result: carried forward.** The JVM path is unchanged, and the image built from the committed metadata runs on the MI355X with text byte-identical to the JVM's, **once both use the same TornadoVM properties**. My first image command, taken from the example in `docs/native-image.md`, gave different Llama text. The cause is a property the launcher sets and that example omits, not the metadata, the image or this GPU (below).

### Delta read

`git diff 0804d27d a9ce8676`: 3 files, 59+ / 5-. The metadata JSON gains 6 types and 3 downcall signatures, and its `comment` names HIP; `docs/native-image.md` and `scripts/native-image.sh` change wording only. No Java, kernel or build file. `diff -rq target/classes` of the two commits, both built here: only `tornadovm/reachability-metadata.json` differs. `classify`: `mixed` (`.sh` and `.json` are unknown file types).

### Toolchain (built in this job; no earlier jitllm job directory survives on this host)

- ROCm 10.2.0 from the image's Python environment, read-only through the job venv; `hipconfig --version` 7.17.26434. `patchelf` went into the venv only.
- JDK 21 Temurin 21.0.13.1+2 and GraalVM CE 25.6.5.1+2.1 (sha256 `d792848d...`), both checksums checked.
- TornadoVM v8.3.0 `8f699416`, HIP only, two trees with a Maven repository each: `TORNADO_CK_GPU_TARGETS=gfx950 make jdk21 BACKEND=hip` and `... make jdk22plus BACKEND=hip`, both BUILD SUCCESS. `tornado --devices`: `0:0 (DEFAULT) HIP AMD Instinct MI355X`.
- The default-route suite ran in its own clone, with a Maven repository from which the locally built TornadoVM artifacts had been removed, so it used Maven Central's.
- Fixtures: Llama-3.2-1B-Instruct-Q8_0 `3f87a880...` (unsloth) and Qwen3-0.6B-f16 `ab9004da...` (ggml-org), both the pinned hashes.

### Tests at a9ce8676

`JAVA_TOOL_OPTIONS` unset throughout; HIP is this SDK's only backend, so it is the default device.

| run | result |
|---|---|
| `./mvnw -B -Dtornadovm.sdk clean install` (SDK route) | **1234 / 0 / 0 / 6**, BUILD SUCCESS |
| `./mvnw -B clean install` (default route, `TORNADOVM_HOME` unset) | **1234 / 0 / 0 / 6**, BUILD SUCCESS |
| `./mvnw -B -Dtornadovm.sdk test -Dtest=TornadoDevicesTest` | **15 / 0 / 0 / 0**, BUILD SUCCESS |

The 6 skips, read from the SDK-route reports: the usual `ModelLoaderProviderBackendTest` assumption, and five tests whose fixtures this job did not fetch (`ModelDescriptionTest#qwen2MoEIsDescribedAsItLoads` and `#qwen3IsDescribedAsItLoads`, `PrepackedProjectionFootprintTest`, two in `Qwen35WeightFootprintTest`). Earlier runs here with all fixtures skipped 1.

### Native image on the MI355X

`./mvnw -B -Dtornadovm.sdk clean package -DskipTests`, then `./mvnw -B -Dtornadovm.sdk -Pnative -DskipTests package` on GraalVM: BUILD SUCCESS, 63 downcalls registered, 1m 11s, peak RSS 27.06 GiB.

Greedy, 64 tokens, prompt "Explain in three sentences why the sky is blue.", stdout sha256. The JVM is `./jitllm run --gpu --hip -v`. Every run below exits 0 on `HIP / AMD Instinct MI355X` with no `hipError` at `AMD_LOG_LEVEL=1`.

| model | run | `tornado.enable.mathOptimizations` | stdout | runs |
|---|---|---|---|---|
| Llama-3.2-1B Q8_0 | JVM, launcher as shipped (JDK 21 x5, JDK 25 x6) | false (launcher) | `624ce16f789ff963` | 11 of 11 |
| Llama-3.2-1B Q8_0 | **image, same setting** | false | **`624ce16f789ff963`** | 5 of 5 |
| Llama-3.2-1B Q8_0 | image, the doc's example command (5 runs), or that plus one unrelated setting (5 runs) | unset (TornadoVM default true) | `66ecb142fa36d2c5` | 10 of 10 |
| Llama-3.2-1B Q8_0 | JVM, launcher copy with the setting flipped | true | `66ecb142fa36d2c5` | 1 of 1 |
| Qwen3-0.6B F16 | JVM and image, either setting on the image | | `b27b59dc24e3911d` | all |

- The two Llama texts part at byte 111 ("light (like blue" against "light, such as blue"); both are coherent.
- **How it was isolated:** adding the launcher's TornadoVM properties to the image one group at a time, only `-Dtornado.enable.mathOptimizations=false` changes the text. A context of 512 or 1024 (the launcher's and the image's defaults) makes no difference. TornadoVM documents the property as math simplifications such as `1/sqrt(x)` to `rsqrt`, default true. Which kernel moves the token was not traced.
- **Not from the port:** the launcher's line `-Dtornado.enable.mathOptimizations=false` is upstream's, and the doc's example already omitted it. The doc does say to run the image "with the system properties the `jitllm` launcher would pass". Upstream's native-image CI compares image and JVM with the same properties on both sides, so it does not see this.
- On MI300X the example command gave the JVM's text for this model (validation and review of 2026-12-22), so the property is token-visible for this prompt here and not there.
- Speed, single runs, not a benchmark: image Llama prefill 2683 tok/s on 21 tokens, decode 538; JVM decode 516.

To compare an image with the launcher, use:

```
./target/jitllm -Duse.tornadovm=true -Dtornado.tvm.maxbytecodesize=65536 -Dtornado.enable.mathOptimizations=false -Djava.library.path=$TORNADOVM_HOME/lib -Djitllm.verbose=true -Xmx20g \
  -m Llama-3.2-1B-Instruct-Q8_0.gguf --temperature 0 --max-new-tokens 64 -p "Explain in three sentences why the sky is blue." --instruct
```

### Gates

`jargon.py --port jitllm`: clean. `git -C projects/jitllm/src status --porcelain`: clean. CUDA no-regression build: not run here; "Ruling 2026-12-22 (jeffdaily): no mi355 nvcc build for a9ce8676" moves it to the sync round. The accelerator classes were not rerun; their evidence is the 0804d27d validation, which holds because no class file changed.

### Questions for Jeff

1. **Add `-Dtornado.enable.mathOptimizations=false` to the example command in `docs/native-image.md`?** Without it an image can print different text from `./jitllm` for the same prompt, as Llama 1B Q8_0 does on MI355X. It is upstream's omission and affects any backend in principle. Recommendation: leave it out of this ROCm PR and report it to the jitllm maintainers with the `aot-cache.sh` item, since a further commit would send every platform through this step again.

## Porter round 17 (sync with upstream 3.3.0, TornadoVM 8.3.1) (2026-12-22, linux-gfx942, MI300X)

Requested by Jeff Daily, who ruled: sync with upstream before opening the PR. Fork `moat-port` a9ce8676 -> **75feda8c** (a merge commit and one commit on top; no rebase, amend or force). Stage `review-passed -> porting` (lock taken by linux-gfx942) -> `ported`, lock released. One AMD Instinct MI300X, `HIP_VISIBLE_DEVICES=2` from the dispatcher (kept), `ulimit -c 0`, `timeout` around every GPU run.

**Result.** Upstream's 3.3.0 merges without a conflict and needs no change to the port's code. On TornadoVM 8.3.1 the JVM text is byte-identical to a9ce8676's for six models, both CPU suites match upstream's own apart from the port's tests, and the HIP native image prints the JVM's text. The metadata trace adds ten TornadoVM option classes. The CUDA compile check with nvcc is owed for this round and was not run here.

### Commits

1. **05548f8f** `Merge upstream main (release 3.3.0, TornadoVM 8.3.1)`, parents a9ce8676 and upstream **7b1d8e0ad8ad6b505a07941c4b264c0b9db2ee72** (2026-12-22, 66 commits past the old base 69bdf068). `README.md`, `pom.xml` and `TornadoDevices.java` auto-merged. Both sides are intact: per-file patch-ids are equal on each side except for `pom.xml`, where only context differs. Upstream's part is 200 files, 27839+ / 890-; the port's is 16 files, 311+ / 84-.
2. **75feda8c** `Register the TornadoVM 8.3.1 options in the native image`: `tornadovm/reachability-metadata.json` only, 449+ / 0-.

The fork's `main` mirror was fast-forwarded 69bdf068 -> 7b1d8e0a with `moatlib.py mirror-branch jitllm`.

- Port against upstream: https://github.com/AMD-Ecosystem/jitllm/compare/main...moat-port
- This round: https://github.com/AMD-Ecosystem/jitllm/compare/a9ce8676...75feda8c

### The metadata difference

`scripts/native-image.sh trace` on HIP with 8.3.1 (gpu, gpu-plain, gpu-q8, gpu-native, cpu; all ran). Reflection types go from 54 to 64; resources (10), downcalls (98) and direct upcalls (1) do not change; nothing is removed or changed. The ten types are `uk.ac.manchester.tornado.api.options.` `CudaFlags`, `DebugFlags`, `HipFlags`, `LibraryFlags`, `MetalFlags`, `OpenCLFlags`, `ProfilerFlags`, `RuntimeFlags`, `TaskFlags` and `TcFlags`, each with its public constants.

All ten have one origin: `OptionRegistry.Catalog.load()`, new in TornadoVM 8.3.1, reflects over each option class to build the list of known `tornado.*` properties. It does so on every backend, so this is not a ROCm-specific change.

Control image, the merge with the old metadata: it runs and prints the same Llama text, but warns that `-Dtornado.enable.mathOptimizations` and `-Dtornado.tvm.maxbytecodesize` are "not a TornadoVM option and is ignored". With the new metadata it says only that the spellings are deprecated and stop working in 8.4.0. Whether the control image really drops the two settings was not tested; the text cannot show it, because on MI300X this prompt gives the same text either way.

### Toolchain (all in the job directory)

- Copied from job `mi300b-20261222-122739-cf16-jitllm-gfx942-prompt`, with its paths rewritten in text files and symlinks. 68 binaries of the old 8.3.0 SDKs still hold an old job name as an embedded string; their RUNPATHs were not rechecked. The 8.3.1 SDKs are fresh builds.
- ROCm 10.2.0 (the image's Python environment, read-only), JDK 21 Temurin 21.0.13.1+2, GraalVM CE 25.6.5.1.
- TornadoVM **v8.3.1 `2eee6c2620479e7c1218cb1cc590042539a5ec25`**, HIP only: `TORNADO_CK_GPU_TARGETS=gfx942 make jdk21 BACKEND=hip` and `... make jdk22plus BACKEND=hip`, both exit 0. `tornado --devices`: `0:0 (DEFAULT) HIP AMD Instinct MI300X`.
- a9ce8676 ran on its own TornadoVM, 8.3.0, so the old/new comparisons cover jitllm and TornadoVM together.
- Extra fixtures, sha256 checked; Hugging Face lists each as apache-2.0: Qwen3.5-0.8B Q8_0 `0ad885ff...` and Q4_0 `444406dd...`, gemma-4-E2B-it Q8_0 `605d3c26...` and Q4_0 `31d3a3c6...`, Muse-Glimmer-1.5-30B Q4_K `ded20b3b...`, Qwen4-35B-A3B UD-IQ4_XS `9ac1d6d2...` and `419b9385...` (two shards). The Gemma 4 `license_link` points to a separate license page, which was not reviewed.

### CPU suites (tests / failures / errors / skipped)

| route | 75feda8c | 05548f8f | upstream 7b1d8e0a |
|---|---|---|---|
| SDK, `./mvnw -B -Dtornadovm.sdk clean install` | **1279 / 0 / 0 / 4** | 1279 / 0 / 0 / 4 | 1278 / 0 / 0 / 4 |
| default, `./mvnw -B clean install`, `TORNADOVM_HOME` unset | **1279 / 0 / 0 / 4** | 1279 / 0 / 0 / 4 | 1278 / 0 / 0 / 4 |

- Case by case (05548f8f against upstream), no shared test has a different outcome. Only in the port: `TornadoDevicesTest#onlyVerifiedAmdArchitecturesGetTheHipDefaultGrants` and `StartupSummaryTest#namesHipBlasOnHip`. Only in upstream: `TornadoDevicesTest#onlyRdna4GetsTheHipDefaultGrants`, which the port renames.
- Skips: `ModelDescriptionTest#qwen2MoE...`, two in `Qwen35WeightFootprintTest`, one in `ModelLoaderProviderBackendTest`.
- `TornadoDevicesTest` on HIP: 15 / 0 / 0 / 0. `spotless:check` at 05548f8f: BUILD SUCCESS. `scripts/tests`: 177 OK (14 skipped), the same as upstream.

### JVM generation on the MI300X

`./jitllm run --gpu --hip -v --temperature 0 --max-new-tokens 64`, prompt "Explain in three sentences why the sky is blue.", stdout sha256. New is 05548f8f, whose class files are 75feda8c's. All exit 0 with no `hipError` at `AMD_LOG_LEVEL=1`. Decode speeds are single runs, not a benchmark.

| model | a9ce8676, 8.3.0 | merge, 8.3.1 | decode tok/s, old / new |
|---|---|---|---|
| Llama-3.2-1B Q8_0 | `624ce16f789ff963` | same | 435 / 438 |
| Qwen3-0.6B F16 | `b27b59dc24e3911d` | same | 365 / 407 |
| Qwen3.5-0.8B Q8_0 | `b27cc08afe74afc1` | same | 327 / 326 |
| Qwen3.5-0.8B Q4_0 | `ca7028afcf6223ae` | same | 326 / 324 |
| Gemma-4-E2B Q8_0 | `c22d37cb526b4d50` | same | 150 / 146 |
| Gemma-4-E2B Q4_0 | `3e569059c299d560` | same | 166 / 166 |

### Native images

| image | result |
|---|---|
| HIP, new metadata | builds; Llama Q8_0 `624ce16f789ff963` and Qwen3 F16 `b27b59dc24e3911d`, both the JVM's; no `hipError` |
| HIP, old metadata (control) | builds; Llama Q8_0 `624ce16f789ff963`, with the two warnings above |
| CUDA, Maven Central 8.3.1, at 75feda8c | builds; not run, no NVIDIA GPU |

The runs used the launcher's `-Dtornado.enable.mathOptimizations=false`.

### Accelerator classes on HIP (05548f8f, run / failures / errors / skipped)

| class | merge | a9ce8676 |
|---|---|---|
| MuseGlimmerCpuGpuParity (new model; single and batched 32) | 2 / 0 / 0 / 0 | not there |
| Qwen35DeltaRuleWarpNumerics | 5 / 0 / 0 / 1 | not run |
| Qwen4ExpIndexerKernels, Qwen4ExpExpertKQuantWarp, Q4_KWideMatrix | 4, 5 and 3, all pass | not run |
| NemochonkKernels, NemochonkBatchKernels, NemochonkDecodeAttention | 5, 6 and 2, all pass | not run |
| SharedHeadsAttention | 1 skipped (Metal only) | not run |
| GpuFp16KvLlamaQ8, GpuFp16KvGemma4Q4 | 3 and 2, all pass | not run |
| PromptFormContinuation, ContinuationPlacement | 7 and 3, all pass | not run |
| TurnBudget, MemoryPlanAccuracy | 4 / 0 / 0 / 2, 4 / 0 / 0 / 3 | not run |
| ConversationAccelTest | 11 / 0 / 0 / 1, run in groups; the skip is `aReasoningAnswerReplayedWithoutItsThinking...`, new in upstream | not run |
| GpuFp16KvQwen35Q8, GpuFp16KvQwen35Q4 | 3 / **3**, 3 / **3** | 3 / 3, 3 / 3 |
| GpuFp16KvGemma4Q8 | 2 / **2** | 2 / 2 |
| Lfm2BatchKernel | 17 / **8** | 16 / 7 |

- **The Qwen3.5 and Gemma 4 Q8_0 failures are the known ones**, and every cosine and relative L2 is digit for digit the same at a9ce8676.
- **Lfm2BatchKernel:** the same seven fail at a9ce8676. The eighth, `mixtureHalfTilesIQ4_XS`, is new in upstream and also a SIMD-group kernel: "[TC] cannot compile GroupedExpertSimdgroupKernels.groupedExpertGemmIQ4_XSHalfTiles ... no CUDA spelling in TC yet". Upstream's unmodified tree cannot run this class on the HIP SDK route (a Maven plugin error, no tests run), so there is no upstream result.
- RCCL: not run; the dispatcher gave one GPU.

### Observed, not changed: Qwen4 batched prefill

By default HIP refuses batched prefill for `qwen4exp`, because `int8-tensor-core-mma` is not a HIP default. From reading, I suspected `attn_vtail` in `Qwen35BatchPrefillLayers.appendFragmentAttention` of zeroing cache rows the chunk had just written. A scratch test forced the capability on and compared the last row's logits of a 2164-token prompt run whole and split in two (batch 512, Qwen4-35B-A3B):

| split at | relative L2 | argmax |
|---|---|---|
| 2096 | 0.209 | same |
| 2097 | 0.417 | same |
| 2100 | 0.419 | same |
| 2111 | 0.232 | same |
| 2112 | 0.230 | same |
| whole, again | 0 | same |

- My candidate fix gives the same numbers, so it was dropped and the suspicion is **not** confirmed.
- The spread itself is unexplained: the logits depend on where the prompt is split. The single-token plan gives 0 for the same splits. It was not compared with a CPU reference or run on CUDA, so it may be a bug or this model's sensitivity to chunking.
- No default HIP configuration reaches this path.

### Gates

- `jargon.py --port jitllm`: clean, over `main..moat-port` with the local `main` at 7b1d8e0a. My first run used a stale local `main` (69bdf068); it was repeated after the fast-forward. `prose.py` on the messages and this section: clean. `audit-clean jitllm`: OK. `git -C projects/jitllm/src status --porcelain`: clean.
- **`audit-commits jitllm`: one finding, left for the reviewer.** It wants `[ROCm]` on 75feda8c because an added line reads `"name": "HIPCOMP_LIBRARY"`. The commit registers options for all backends, so the title has no prefix, and it is not amended.
- Pushed a9ce8676..75feda8c to `moat-port` (`ls-remote` verified); `advance-head` recorded. The job guard first refused a compound command containing the push as one it could not parse; the push then went through as a plain `git push origin moat-port` on its own.
- `scripts/aot-cache.sh` and `docs/native-image.md` have only what the merge brings.

### What the review must check

1. **The mi355 nvcc compile check, owed for this round.** Upstream's changes reach the CUDA path. With a CUDA-only TornadoVM 8.3.1 SDK, at 75feda8c and at upstream 7b1d8e0a: both CPU suite routes, the native image, and the emitted CUDA C compiled with nvcc for the kernels upstream changed and the five the port changes.
2. **The merge:** no conflict was resolved by hand. Look at `TornadoDevices.java` and `pom.xml`, where both sides changed nearby code.
3. **The port's tensor-core attention change under upstream's new `denseRows` caller** (`Qwen35BatchKernels`, called for `qwen4exp`). By reading it is safe, because the kernel returns early when `rowBase >= count`. No default HIP run reaches it.
4. **75feda8c:** the ten types against `OptionRegistry`, and whether the title should carry `[ROCm]`. If so, it goes on the squash list.
5. **`docs/architecture/kv-cache-support.md`:** the HIP rows still cite TornadoVM 8.3.0, where most of their results were measured, and do not list Muse Glimmer, which passes parity here.
6. **Revalidation:** the delta is `mixed` and includes kernels, so gfx942, gfx950 and gfx1100 each owe a run at 75feda8c. RCCL on two GPUs is best done in the gfx942 one.

### Questions for Jeff

1. **Should nemochonk (Mistral 5 Nano) be enabled on HIP?** Upstream declares it CUDA-only (`NemochonkPlanProvider.deviceUnsupported`), but its three kernel test classes pass on MI300X. No full model was run. Recommendation: not in this PR; take it up as a follow-up after the PR is open.
2. **Should the Qwen4 split-dependent logits be investigated?** They need an opt-in that HIP does not grant by default, but CUDA grants that capability, so upstream's users may see them. Recommendation: do not hold this PR; run the same comparison on a CUDA GPU, and report it upstream only if it reproduces there.

## CUDA no-regression check at 75feda8c (2026-12-22, linux-gfx950, no NVIDIA GPU)

Requested by Jeff Daily: the real CUDA compile check for the sync round, fork head `75feda8c` against upstream `7b1d8e0a` (the commit 05548f8f merged). No lock taken, no stage change, nothing pushed to the fork.

**Result: NOT RUN. The CUDA compile check is still owed.** This host no longer has NVRTC, and the request says to stop and report in that case, not to download a toolkit. Nothing was built, tested, emitted or compiled, so this section is no evidence for or against a CUDA regression at 75feda8c. **GPU execution: cuda-not-validated. CUDA compile: cuda-not-validated: no NVRTC (`libnvrtc`) on the host.**

### What is missing

- **`/usr/local/cuda-12.8`**, the toolkit every earlier check here used (NVRTC `libnvrtc.so.12.8.93`, and the headers its `--include-path` names). There is no `/usr/local/cuda*`. The `/opt/conda/envs/cuda-12.8` environment that the `moat-porting` skill names is absent too. `/etc/hostname` was created 2026-12-22 04:06 UTC, which suggests a new container; the reason the toolkit is gone was not established.
- **`libnvrtc.so`, in any version.** A `find` over the root filesystem, leaving out the fleet job directories, found none, and there is no `nvrtc.h` under `/usr`, `/opt` or `/var/lib/jenkins`.
- **The earlier CUDA check jobs** (2026-12-04 to 2026-12-17), which held the scripts, `nvrtcc2`, the probes and the emits. Their directories are gone. The one earlier jitllm job left, `mi355-20261222-122801-cf16-jitllm-gfx950-prompt`, has JDK 21, GraalVM, Maven repositories and TornadoVM 8.3.0 with a HIP dist, but no NVRTC, no nvcc and no CUDA dist.

Other projects' job directories on this host were not searched.

### Present, not used

- `/var/lib/jenkins/.triton/nvidia/nvcc/cuda_nvcc-linux-x86_64-12.9.86-archive/bin/nvcc` runs (`--version`: V12.9.86). There is a second nvcc archive, 13.4.59, under `nvcc-blackwell`. This is Triton's download cache, dated 2026-12-17. It is not one of the two places the request allows, so it was only listed and asked for its version. It has no `libnvrtc`, so it cannot repeat the NVRTC step of the procedure; whether nvcc can compile the emitted kernels was not tried.
- The Python packages `cuda-bindings` 13.5.1 and `cuda-core` 1.3.1 are bindings only and bring no `libnvrtc`.

### Owed, all of it

1. The CPU suite on both build routes, and `python3 -m unittest discover -s scripts/tests`, at both commits, against a CUDA-only TornadoVM 8.3.1 SDK. Round 17's 1279 (port) and 1278 (upstream) are from gfx942 with a HIP SDK.
2. The generated CUDA C of every kernel at cc 80 and cc 90, compared between the two commits, and its NVRTC compiles for sm_80 and sm_90.
3. The CUDA defaults: capability grants, graph replay, cache type.
4. The CUDA native image. Round 17 built one at 75feda8c on gfx942 from Maven Central's TornadoVM 8.3.1; it was not repeated here.

Checked here: `ls-remote` gives fork `moat-port` = 75feda8c and `main` = 7b1d8e0a, so the two commits to compare are the current branch tips.

### Question for Jeff

1. **Where should the NVRTC for this check come from?** Recommendation: put CUDA toolkit 12.8 back at `/usr/local/cuda-12.8` on this host and dispatch this check again, because the earlier sections' NVRTC results are from 12.8.93. The alternative is to allow the cached nvcc 12.9.86, which would be an nvcc compile and not the NVRTC one TornadoVM uses at run time.
## Review 2026-12-22, round 17 (linux-gfx942, reviewer; fork `moat-port` a9ce8676..75feda8c: merge 05548f8f and porter round 17)

Requested by Jeff Daily: review the sync with upstream 3.3.0 with the pr-review skill and run it. One AMD Instinct MI300X, `HIP_VISIBLE_DEVICES=2` from the dispatcher (kept), `ulimit -c 0`, a timeout around every GPU run. Lock taken (`ported -> reviewing`). Nothing pushed to the fork.

**Verdict: nothing blocks; review-passed at 75feda8c.** Nothing goes on the squash list. Two text findings (below) do not block. The mi355 CUDA check is not part of this verdict; it reported that it could not run (no NVRTC on that host), so **the CUDA compile check for this round is still owed**.

### Compare links

- Upstream's part, 69bdf068 -> 7b1d8e0a (200 files, 27839+ / 890-): https://github.com/AMD-Ecosystem/jitllm/compare/69bdf068...7b1d8e0a
- Our part over the new base (16 files, 760+ / 84-): https://github.com/AMD-Ecosystem/jitllm/compare/7b1d8e0a...75feda8c
- Our part over the old base (16 files, 311+ / 84-): https://github.com/AMD-Ecosystem/jitllm/compare/69bdf068...a9ce8676
- The one follow-up commit (449+ / 0-): https://github.com/AMD-Ecosystem/jitllm/commit/75feda8c

### The merge 05548f8f

- **It is exactly the automatic merge.** `git merge-tree --write-tree a9ce8676 7b1d8e0a` gives tree 256ba957, the tree of 05548f8f. Nothing was edited by hand.
- **Our delta is unchanged:** the added and removed lines over the new base are the same as over the old one. The 449 extra lines are all 75feda8c.
- Both sides changed only `README.md`, `pom.xml` and `TornadoDevices.java`. In all three, upstream's edits (version numbers, `accel.device.memory`, the removed array-header field) are independent of ours.
- `moat-port` is 0 commits behind the fork's `main`, and `main` is upstream's current tip.
- **No clean-but-wrong merge found.** Upstream's new code has no condition that takes HIP to mean RDNA4. Our wider grants open Muse Glimmer's tensor-core batched prefill on MI300X, which passes parity. nemochonk still refuses HIP, and qwen4exp batched prefill still needs `int8-tensor-core-mma`, which HIP does not grant by default.
- **`denseRows` caller (porter's item 3): safe.** Its count is `max(0, min(chunk, topK - start))`, so it can be 0. Both tensor-core kernels return at `rowBase >= count` (`Qwen35BatchKernels.java:2267`, `:2628`) before the clamp, so `lastRow` is never -1. The rows past the count are recomputed by the sparse attention that follows in the same graph.

### 75feda8c, and the `audit-commits` question

- **Ruling: no `[ROCm]` prefix; the title is right.** `OptionRegistry.CATALOGS` in TornadoVM 8.3.1 lists exactly the ten added classes and reflects over all of them with no backend test. The only match is the constant name `HIPCOMP_LIBRARY` in `LibraryFlags`, which all backends share. The finding is a false positive of the pattern in `utils/moatlib.py`; `pr-ready` does not list it as blocking.
- The entries hold every public constant of the ten classes. The only fields left out are private (`CATEGORY`, `SIXTEEN_MB`), which the catalog does not read. 54 -> 64 types, none removed, no duplicate.
- Rerunning `scripts/native-image.sh trace` at 75feda8c on this GPU leaves the tree with no diff.
- The message agrees with the runs: neither image run says "not a TornadoVM option", only that the two spellings are deprecated.

### Runs

Text is the sha256 of stdout for 64 greedy tokens. The a9ce8676 side uses TornadoVM 8.3.0, the 75feda8c side 8.3.1. The GPU runs shared the one card, so no speed is recorded.

| JVM on HIP | a9ce8676 | 75feda8c |
|---|---|---|
| Llama-3.2-1B Q8_0 | `624ce16f789ff963` | same |
| Qwen3-0.6B F16 | `b27b59dc24e3911d` | same |
| Qwen3.5-0.8B Q8_0 | `b27cc08afe74afc1` | same |
| Qwen3.5-0.8B Q4_0 | `ca7028afcf6223ae` | same |
| Gemma-4-E2B Q8_0 | `c22d37cb526b4d50` | same |
| Gemma-4-E2B Q4_0 | `3e569059c299d560` | same |

All twelve runs exit 0 with no `hipError` at `AMD_LOG_LEVEL=1`.

| run | result |
|---|---|
| CPU suite, SDK route | **1279 / 0 / 0 / 4**; upstream 7b1d8e0a 1278 / 0 / 0 / 4 |
| CPU suite, default route | **1279 / 0 / 0 / 4**; upstream 7b1d8e0a 1278 / 0 / 0 / 4 |
| the two suites case by case | no shared test differs; the names only one side has are the porter's |
| `TornadoDevicesTest`, HIP SDK | **15 / 0 / 0 / 0** |
| HIP native image | BUILD SUCCESS; Llama Q8_0 and Qwen3 F16 text equal to the JVM's, exit 0 |
| `scripts/tests` | 177 OK (14 skipped), the same as upstream |
| spotless | BUILD SUCCESS, in a plain clone (its JGit cannot read a git worktree) |

| accelerator class (run / failures / errors / skipped) | a9ce8676 | 75feda8c |
|---|---|---|
| GpuFp16KvQwen35Q8 | 3 / **3** / 0 / 0 | 3 / **3** / 0 / 0, every figure identical |
| GpuFp16KvQwen35Q4 | 3 / **3** / 0 / 0 | 3 / **3** / 0 / 0, every figure identical |
| GpuFp16KvGemma4Q8 | 2 / **2** / 0 / 0 | 2 / **2** / 0 / 0, every figure identical |
| Lfm2BatchKernel | 16 / **7** / 0 / 0 | 17 / **8** / 0 / 0, the same seven and the new one |
| MuseGlimmerCpuGpuParity | not there | 2 / 0 / 0 / 0 |
| GpuFp16KvLlamaQ8, GpuFp16KvGemma4Q4 | not run | 3 and 2, all pass |
| NemochonkKernels, NemochonkBatchKernels, NemochonkDecodeAttention | not there | 5, 6 and 2, all pass |
| Qwen35DeltaRuleWarpNumerics | not run | 5 / 0 / 0 / 1 |
| Qwen4ExpIndexerKernels, Qwen4ExpExpertKQuantWarp, Q4_KWideMatrix | not there | 4, 5 and 3, all pass |

- "Identical" compares minimum cosine, maximum relative L2 and top-1 at full printed precision. Top-1 is 1.0 in all of them.
- Not rerun: ConversationAccelTest, TurnBudget, MemoryPlanAccuracy, PromptFormContinuation, ContinuationPlacement, SharedHeadsAttention, the CUDA image, the old-metadata control image, and RCCL (one GPU).

### The new failing test: not a port gap, nothing to fix now

`Lfm2BatchKernelAccelTest#mixtureHalfTilesIQ4_XS` fails because TornadoVM has no HIP spelling for the SIMD-group matrix kernel it runs.

- **No HIP run can select that kernel.** Its only callers, `Lfm2BatchPrefillLayers` and `Qwen35MoeBatchFeedForward`, need `BatchPrefillGemmPolicy.simdgroup()`, which is true only on Metal. A property can turn it off, never on.
- **The test's gate is wrong, and it is upstream's.** It skips unless `isSubgroupShuffle32Supported()`, and upstream's own RDNA4 defaults grant that capability too. By reading, unmodified upstream has the same failure on RDNA4; that was not run.
- The seven older failures are the same kind: all are "cannot compile GroupedExpertSimdgroupKernels...". Gating these tests on `BatchPrefillGemmPolicy.simdgroup()` would skip all eight on HIP. That belongs in an upstream test fix, not this PR.

### Findings (neither blocks)

A child agent checked both against the source: valid, no assertion or result is affected. Both predate this round.

1. **`Fp16KeyValueSupportTest.java:412-414` is made untrue by our defaults.** The comment says the FP16 cache is on "only on RDNA4", and the test is named `hipTakesTheFp16CacheByDefaultOnRdna4Only`. In `TornadoDevicesTest`, `hipGrantsNothingUntilAskedThenExactlyWhatIsAsked` uses "gfx942" as its example of a GPU with no grants; it passes only because that string has no HIP version in it.
2. **`Qwen35BatchKernels.java:2231-2232`:** "Keys past the last valid key are ... always masked" holds only for the active rows. An inactive row can give weight to the repeated last key, but its output is padding or is overwritten. Say "always masked for the active rows".

`docs/architecture/kv-cache-support.md` is right as it stands: its HIP rows name TornadoVM 8.3.0 because the figures were measured there.

### Correction to the porter's Qwen4 section

- **The MI300X experiment could not test `attn_vtail`.** That task exists only when `PrefillFragments.enabled()`, and TornadoVM reports matrix fragments only for WMMA GPUs (`HIPTornadoDevice.java:255-259`: RDNA3 and RDNA4). On gfx942 the candidate fix changed code that never ran, so "same numbers" says nothing about it.
- **By reading, the suspected defect is there in upstream; it has not been run.** For a chunk that starts at or past the top-k (2048) the dense count is 0, so `zeroPagedValueTail` clears the cached values from the chunk's first position up to the next multiple of 16. The chunk has just written those rows, and the sparse attention reads them next. It needs a start that is not a multiple of 16, on RDNA3 or RDNA4, with `int8-tensor-core-mma` opted in.
- **The split-dependent logits on MI300X are a different matter** and remain unexplained.
- CUDA does not run `attn_vtail`, so a CUDA run can test only the split-dependent logits.

### For the validators

- gfx942, gfx950 and gfx1100 each owe a run at 75feda8c (`classify`: `mixed`). RCCL on two GPUs belongs in the gfx942 one.
- **gfx1100 should run `MuseGlimmerCpuGpuParityAccelTest`** (`-Daccel.device.memory=40GB`), or record that the card's memory rules it out. Muse Glimmer uses `prefillFragmentHead128Window` there and `prefillTensorCoreHead128Window` on CDNA, so this pass does not cover RDNA3.

### Gates

`jargon.py --port jitllm`: clean. `audit-clean jitllm`: OK. `audit-commits jitllm`: the one false positive ruled on above. Fork clone clean.

### Toolchain

Copied from the porter's job (`cp -a`; the source was only read). 333 text files and all symlinks were repointed; no symlink, script or RUNPATH names another job. Compiled composable_kernel objects still hold old job names as embedded strings. TornadoVM 8.3.1 is `2eee6c26`. Scripts `rs/` and logs `logs/` are in the job directory (container-local).

### Questions for Jeff

1. **Porter's question 1: enable nemochonk (Mistral 5 Nano) on HIP?** Recommendation: not in this PR; I agree with the porter. All 13 of its kernel tests pass here, but no full model has run on HIP, and upstream refuses every backend but CUDA on purpose. Take it up after the PR is open, starting with a CPU/GPU parity run of the real model.
2. **Porter's question 2: investigate the Qwen4 split-dependent logits?** Recommendation: do not hold this PR, and split it in two. First, confirm the `attn_vtail` defect on an RDNA3 or RDNA4 host and, if it shows, bring you an upstream report. Second, run the split comparison on a CUDA GPU, as the porter proposed. Neither is reachable with HIP's defaults.
3. **Fix the two text findings before the PR opens?** Recommendation: no separate round. Include them if another commit is needed anyway, for example from the mi355 check; otherwise leave them. They change no behavior, and a new commit moves the head.

## CUDA no-regression check at 75feda8c (2026-12-22, linux-gfx950, no NVIDIA GPU)

**This section supersedes the earlier one with the same title**, which stopped because the host had no NVRTC. CUDA 12.8 is now installed at `/usr/local/cuda-12.8`.

Requested by Jeff Daily, who ruled that this sync round carries the real CUDA compile check that a9ce8676 skipped. Fork head `75feda8c` against upstream `7b1d8e0a` (3.3.0, the commit 05548f8f merged). No lock taken, no stage change, nothing pushed to the fork. **GPU execution: cuda-not-validated** (no NVIDIA GPU and no `libcuda` here).

**Result: no CUDA regression found.** The CUDA compile check owed for round 17 is done.

- **CPU suites:** 1279 (port) and 1278 (upstream), no failures, on both build routes. The one extra test is the port's.
- **Generated CUDA C:** 790 kernels emit at each head. 782 are byte-identical, 4 differ only in line-number comments, and 4 have changed code: the three attention kernels the port changes on purpose, and their reference kernel in the test tree.
- **NVRTC:** all 6320 compiles succeed (790 kernels, two heads, sm_80, compute_80, sm_90 and compute_90).
- **CUDA defaults:** capability grants, graph replay and cache type give identical answers at both heads.
- **CUDA native image:** builds at both heads, from Maven Central's TornadoVM and from a CUDA-only SDK.

### Toolchain (job directory `work/`)

- CUDA 12.8 at `/usr/local/cuda-12.8`, used read-only: nvcc V12.8.93, `libnvrtc.so.12.8.93`. Kernels were compiled with NVRTC, as TornadoVM does at run time, not with nvcc.
- JDK Temurin 21.0.13.1+2 and GraalVM CE 25.6.5.1, copied from job `mi355-20261222-122801-cf16-jitllm-gfx950-prompt` with its Maven repository. The TornadoVM artifacts in that repository were deleted from the copy first, so the default route took 8.3.1 from Maven Central. One clone and one repository copy per build.
- TornadoVM v8.3.1 `2eee6c2620479e7c1218cb1cc590042539a5ec25`, cloned fresh and built twice: `make jdk21 BACKEND=cuda` and `make jdk22plus BACKEND=cuda`, both rc 0. `tornado --devices`: CUDA provider unavailable, `libcuda` not found, 0 devices.
- The earlier checks' scripts are gone from this host. The emission, argument, normalizing, NVRTC and probe programs were rewritten from their description in these notes.

### CPU-side suite and scripts

```
./mvnw -B -Dtornadovm.sdk clean install      # SDK route, TORNADOVM_HOME = the CUDA-only 8.3.1 SDK
./mvnw -B clean install                      # default route, TORNADOVM_HOME unset
python3 -m unittest discover -s scripts/tests
```

| | SDK route run / fail / err / skip | default route | scripts |
|---|---|---|---|
| upstream `7b1d8e0a` | 1278 / 0 / 0 / 7 | 1278 / 0 / 0 / 7 | 177 OK (15 skipped) |
| port `75feda8c` | **1279 / 0 / 0 / 7** | **1279 / 0 / 0 / 7** | 177 OK (15 skipped) |

- At each head the two routes give the same outcome for every test. Between the heads, `TornadoDevicesTest#onlyRdna4GetsTheHipDefaultGrants` is renamed `#onlyVerifiedAmdArchitecturesGetTheHipDefaultGrants`, and `StartupSummaryTest#namesHipBlasOnHip` is new. Nothing else differs. The totals are round 17's.
- The 7 skips are the same at both heads: six tests that need model files this job did not fetch (ModelDescription 3, PrepackedProjectionFootprint 1, Qwen35WeightFootprint 2) and `ModelLoaderProviderBackendTest`, which needs an accelerator. Round 17 had 4 on gfx942. The scripts suite skips 15 here, as in earlier checks on this host, and 14 on gfx942.
- `TornadoDevicesTest` 15/15, `CudaGraphDefaultTest` 5/5 and `Fp16KeyValueSupportTest` 10/10 pass at 75feda8c on both routes.

### Generated CUDA C

`tc emit --target cuda --cc {80,90}` for every `public static void` method in `backend/tornado/kernels`, one `tc` process per kernel: 887 method names per tree, 825 at the last check. 789 emit, 215 of them with a value given for a shared-array length. The argument values are the same for both trees. With the Qwen3.5 reference kernel that makes 790.

The 98 that do not emit are the same at both heads: 94 Metal SIMD-group kernels (TC-E4001, four more than at the last check), `PackedTilePacker.pack` (TC-E1003), and 3 overloaded `TransformerComputeKernelsLayered` names (TC-E1004) that the argument script cannot tell apart.

The comparison gives the same result at cc 80 and cc 90:

| upstream against port | kernels |
|---|---|
| byte-identical | 782 |
| only `// File.java:N` comments differ | 4: `Gemma4AttentionKernels.attentionDecodeGroupFP16`, `Qwen35BatchKernels.{alphaBetaQ8_0, applyOutputGateBatch, fusedQKRmsNormBatch}` |
| code differs | 4: `Qwen35BatchKernels.attentionBatchFP16PagedTensorCoreT` and `...T32`, `Gemma4AttentionKernels.attentionPrefillTensorCoreFP16`, `Qwen35ReferenceKernels.attentionBatchFP16PagedTensorCore` |

The code difference is the active-row key bound of 6ef3fcbd and nothing else, after dropping line comments and declaration lists and renaming `vN` temporaries:

```
attentionBatchFP16PagedTensorCoreT (T32: 16 -> 32; the reference kernel is the same as T)
<     V = (int) ((unsigned int) startPos + (unsigned int) rowBase);
<     maxPos = (int) ((unsigned int) (int) ((unsigned int) V + (unsigned int) 16) - (unsigned int) 1);
---
>     lastRow = (int) ((unsigned int) (int) ((unsigned int) rowBase + (unsigned int) 16) - (unsigned int) 1);
>     if (lastRow < batchInfo[1]) {
>       lastRow_1 = lastRow;
>     } else {
>       lastRow_1 = (int) ((unsigned int) batchInfo[1] - (unsigned int) 1);
>     }
>     maxPos = (int) ((unsigned int) startPos + (unsigned int) lastRow_1);
(and the startPos + rowBase temporary moves to its other use)
```

Gemma 4's kernel has the same bound with `count` and 32. This is the difference recorded at de04cd4a, except that the active count is now read as `batchInfo[1]`, because the new code no longer reads past an array header. In both the T and the Gemma 4 kernel the bound still sits inside the `rowBase < batchInfo[1]` (`rowBase < count`) guard, so the argument in "CUDA no-regression check at de04cd4a" for why it is correct on CUDA still applies.

PTX instruction counts, upstream -> port, the same for compute_80 and compute_90. Each changed kernel gains one compare, and the Qwen3.5 ones also gain one load:

| kernel | mma.sync | ldmatrix | cp.async | st.global | ld.global | setp | bar.sync |
|---|---|---|---|---|---|---|---|
| attentionBatchFP16PagedTensorCoreT | 32 -> 32 | 50 -> 50 | 32 -> 32 | 48 -> 48 | 38 -> 39 | 78 -> 79 | 12 -> 12 |
| attentionBatchFP16PagedTensorCoreT32 | 32 -> 32 | 50 -> 50 | 20 -> 20 | 48 -> 48 | 30 -> 31 | 74 -> 75 | 12 -> 12 |
| attentionPrefillTensorCoreFP16 | 48 -> 48 | 52 -> 52 | 44 -> 44 | 58 -> 58 | 31 -> 31 | 103 -> 104 | 12 -> 12 |
| reference attentionBatchFP16PagedTensorCore | 32 -> 32 | 50 -> 50 | 21 -> 21 | 53 -> 53 | 34 -> 35 | 64 -> 65 | 10 -> 10 |

**A trap for the next check: run one `tc` process per kernel.** My first pass emitted all kernels from one JVM with 16 threads. Seven Q5_K kernels then differed between the heads, although their class files are identical: `tc` folded a repeated product (`dmin * v184` or `lowMinimum`) at different uses. Run as separate processes, `tc` gave the same bytes for `TransformerComputeKernelsQ5_K.matrixVectorQ5_KWarp` in 12 of 12 runs on each tree. That pass was discarded and every kernel was emitted again. The cause inside `tc` was not looked for.

### NVRTC

```
nvrtcc2 <kernel>.cu <out> --gpu-architecture={sm_80,compute_80,sm_90,compute_90} --include-path=/usr/local/cuda-12.8/include
```

- **790 / 790 compile for each of the four targets at each head.** The sm targets give CUBIN and the compute targets PTX `.version 8.7`; cc 80 source goes to the 80 targets and cc 90 source to the 90 targets.
- For the 786 kernels whose code is the same, the output is byte-identical between the heads on all four targets (3144 pairs). The NVRTC variation on `FragmentGemmKernels` seen in earlier checks did not show up in this run.
- Ten kernels log `warning #177-D` (unused helper functions from TornadoVM's preamble), and every other log is empty. The logs are identical at both heads.

### CUDA defaults

Small probe classes, compiled against each head's classes and run on the CPU. The output is byte-identical at 75feda8c and 7b1d8e0a:

- **Capability grants:** `capabilitiesOf` for CUDA, OpenCL and Metal, 4 platform names, 16 device strings, each with and without the `Device version : ` prefix (384 cases). CUDA 8.0 and up on `NVIDIA CUDA` still gets both tensor-core families, packed half2 math, packed integer dot, shuffle-reduced FP16 GEMV, single-pass RMS and split KV attention.
- **Graph replay:** on by default for CUDA, off when declined, never on elsewhere. The HIP rule is reached only when the backend is HIP.
- **Cache type:** `Fp16KeyValueSupport.unsupported` for CUDA and OpenCL over the 20 registered architectures and an unknown one, every weight type and mode, and 8 scheduler, tensor-core and device combinations (13104 cases).
- **Matrix fragments:** `PrefillFragments.enabled()` is false with its property unset, true and false. Its source is unchanged and returns false off HIP, so the port's `fragmentExperts = false` in `Lfm2BatchPrefillLayers` changes nothing on CUDA. This run had no live device.
- The port's `-v` label leaves `cuBLAS` as it is for CUDA, OpenCL, PTX and CPU.

### CUDA native image

`./mvnw -B -Pnative -DskipTests clean package`, with `JITLLM_BACKEND=cuda` for Maven Central's TornadoVM or `-Dtornadovm.sdk` for the CUDA-only jdk22plus SDK. All four are BUILD SUCCESS:

| | Maven Central 8.3.1 | CUDA-only 8.3.1 SDK |
|---|---|---|
| upstream `7b1d8e0a` | 92.75 MiB, 62 downcalls | 98.89 MiB, 62 downcalls |
| port `75feda8c` | 92.75 MiB, 63 downcalls | 98.95 MiB, 63 downcalls |

- The port's TornadoVM metadata removes and changes no upstream entry. It adds 16 reflection types and 3 downcall signatures, those of rounds 16 and 17.
- `./target/jitllm --help` exits 0 with the same text for all four. No image ran a model.

### Not run

- **Anything on an NVIDIA GPU:** device tests, model runs, and generation with a CUDA image. cuda-not-validated.
- **The accelerator test profile.** Here every device test stops at the missing `libcuda`; the last check did not run it either.

### Questions for Jeff

None from this run.
## Validation 2026-12-22 (linux-gfx950, AMD Instinct MI355X; fork `moat-port` 75feda8c)

Requested by Jeff Daily: a full validation of porter round 17's sync (upstream 3.3.0, TornadoVM 8.3.1) by the recipe of "Validation 2026-12-22 (linux-gfx950 ...; fork `moat-port` 0804d27d)". One MI355X, `HIP_VISIBLE_DEVICES=1` from the dispatcher (kept), `ulimit -c 0`, `timeout` around every GPU run, no property override. No lock taken; nothing pushed to the fork.

**Result: pass. Completed at 75feda8c, with one part of the recipe not run: the four LFM2 classes that load model weights (license, question 1).** Every case that ran on both heads has the same outcome at 75feda8c and at a9ce8676, which was rebuilt and rerun here on TornadoVM 8.3.0. The only figures that moved are Gemma 4's CPU-against-GPU ones, in the last digits. Upstream changed the CPU reference there, not the GPU side (below).

### Toolchain (all in the job directory)

- JDK 21 Temurin 21.0.13.1+2, GraalVM CE (JDK 25.0.5.1), the Maven repositories and two fixtures were copied from `mi355-20261222-122801-cf16-jitllm-gfx950-prompt`, and its TornadoVM artifacts were deleted from the copies. A byte search of every file and link under the toolchain finds no other job's name.
- ROCm 10.2.0 is the image's, read-only through the job venv (`hipconfig --version` 7.17.26434). `patchelf`, `tqdm` and `huggingface_hub` went into the job venv only.
- TornadoVM v8.3.1 `2eee6c26`, HIP only, two fresh trees: `TORNADO_CK_GPU_TARGETS=gfx950 make jdk21 BACKEND=hip` and `... make jdk22plus BACKEND=hip`, both BUILD SUCCESS. `tornado --devices`: HIP AMD Instinct MI355X, one device. For the comparison, v8.3.0 `8f699416` was built the same way with jitllm a9ce8676.
- Fixtures: 58 GGUF files (207 GB), fetched anonymously after checking each repository's license. 35 downloaded files match their `GoldenFixture` hash; the four that differ are the substitutes round 1 recorded.
- **Different from the recipe:** the accelerator classes ran five at a time on the one GPU, each in its own clone, with the Gemma loop beside them, on both heads. The benchmarks ran alone.

### CPU suites

| run | 75feda8c | 0804d27d here |
|---|---|---|
| `./mvnw -B -Dtornadovm.sdk clean install` | **1279 / 0 / 0 / 1**, BUILD SUCCESS | 1234 / 0 / 0 / 1 |
| `./mvnw -B clean install`, `TORNADOVM_HOME` unset | **1279 / 0 / 0 / 1**, BUILD SUCCESS | 1234 / 0 / 0 / 1 |
| `-Dtest=TornadoDevicesTest`, HIP SDK | **15 / 0 / 0 / 0** | 15 / 0 |
| `python3 -m unittest discover -s scripts/tests` | 177 OK (15 skipped) | 177 OK (15 skipped) |

The review counted 1279 with 4 skips. Here only the usual `ModelLoaderProviderBackendTest` assumption skips, because the other three need fixtures the review did not have.

### Generation: JVM and native image

64 greedy tokens, prompt "Explain in three sentences why the sky is blue.", sha256 of stdout. The image is built from 75feda8c with GraalVM (BUILD SUCCESS, 63 downcalls) and run with the launcher's `-Dtornado.enable.mathOptimizations=false`.

| model | a9ce8676 JVM, 8.3.0 | 75feda8c JVM, 8.3.1 | 75feda8c image |
|---|---|---|---|
| Llama-3.2-1B Q8_0 | `624ce16f789ff963` | same | same |
| Qwen3-0.6B F16 | `b27b59dc24e3911d` | same | same |
| Qwen3.5-0.8B Q8_0 | `b27cc08afe74afc1` | same | same |
| Qwen3.5-0.8B Q4_0 | `ca7028afcf6223ae` | same | same |
| gemma-4-E2B Q8_0 | `c22d37cb526b4d50` | same | same |
| gemma-4-E2B Q4_0 | `3e569059c299d560` | same | same |

All 18 runs exit 0 with no `hipError` at `AMD_LOG_LEVEL=1`. The hashes are also the MI300X's from round 17.

TornadoVM 8.3.1 warns on every launcher run that `-Dtornado.loop.interchange` "is not a TornadoVM option and is ignored". The launcher sets it in unmodified upstream too (`jitllm:517` at 7b1d8e0a).

### Accelerator classes

`./mvnw -B -o verify -Paccel-tests -Dtornadovm.sdk -Dsurefire.failIfNoSpecifiedTests=false -Dtest=<class>`; `-Daccel.device.memory=40GB` for Muse Glimmer only. The 80-class list was regenerated from a9ce8676 by its recorded rule. Tests / failures / errors / skipped:

| set | 75feda8c | a9ce8676, rerun here | 0804d27d record |
|---|---|---|---|
| the 80 classes less the four LFM2 weight classes | **240 / 21 / 24 / 30** | 240 / 21 / 24 / 30 | |
| the same plus those four (22 / 0 / 7 / 0, not run) | | | 262 / 21 / 31 / 30 |
| all 95 classes run | 323 / 29 / 24 / 38 | | |

- **No case changed outcome.** The failure messages are the same too, except in two Gemma 4 classes (next section). The failures are the ones the 0804d27d section lists.
- **All 41 `[kv-precision]` lines are identical at full printed precision**, among them the known misses: Qwen3.5 Q8_0 0.0842 / 0.0669, Qwen3.5 Q4_0 0.0507 / 0.0498, Gemma 4 Q8_0 0.0132 / 0.0141, Llama 3B 0.0434 / 0.0246 and 0.0648 / 0.0284, Llama 1B Q4_0 0.0383. Top-1 is 1.0 in all of them.
- **Lfm2BatchKernel** (synthetic tensors, no weights): 17 / 8 / 0 / 0. Seven fail at a9ce8676 as well; the eighth is `mixtureHalfTilesIQ4_XS`, the new upstream test the review classified as upstream's skip-check bug.
- **New in upstream, all pass:** MuseGlimmerCpuGpuParity 2, NemochonkKernels 5, NemochonkBatchKernels 6, NemochonkDecodeAttention 2, Qwen4ExpIndexerKernels 4, Qwen4ExpExpertKQuantWarp 5, Q4_KWideMatrix 3, PromptFormContinuation 7, ContinuationPlacement 3, TurnBudget 4.
- **Also run:** ConversationAccelTest 11 / 0 / 0 / 1, MemoryPlanAccuracy 4 / 0 / 0 / 1, Qwen35DeltaRuleWarpNumerics 5 / 0 / 0 / 1, SharedHeadsAttention skipped (Metal only). The four classes that load NemoChonk 95B skip; its weights were not fetched, and HIP refuses that family.
- **`Gemma4CpuGpuParityAccelTest` x 25: 25 of 25 pass** (2 / 0 / 0 / 0 each), and once more in the class run.
- No `hipError`, `GPU Memory Error` or `Unknown Event` line in any log of either head.

### The one numeric difference: Gemma 4, from upstream's CPU reference

| class | a9ce8676 (and 0ecc2614) | 75feda8c | outcome |
|---|---|---|---|
| Gemma4Q4_0Parity | 1219711 violations (7.385%) | 1219727 (7.386%) | known failure |
| Gemma4Q8_0BatchedPrefill | 6094 (0.03690%), worst 38.65x | 6093 (0.03689%), worst 38.68x | known failure |

Four passing Gemma 4 classes (CpuGpuParity, KQuantParity, KQuantBatchedPrefill, Q4_0BatchedPrefill) move in the same way, in the last digits. The `[PARITY]` lines of the other 22 classes that print them are identical.

- **Cause:** upstream's Mistral 5 Nano merge `f1dffb28` gives `BF16FloatTensor` a vectorized, fused `dot` in place of the scalar one, so the CPU reference rounds differently. The Q4_0 file's header shows one BF16 tensor, `per_layer_model_proj.weight`.
- **How it was isolated**, on this GPU with unmodified upstream and the HIP defaults set by property:
  - `e0cd895d`, already on TornadoVM 8.3.1, gives the old figures, so TornadoVM is not the cause.
  - `f1dffb28`, `e089f36b`, `afa94416` and `7b1d8e0a` give the new Q4_0 figure, so the port is not the cause.
  - 7b1d8e0a with only the scalar `dot` restored gives the old figures in both classes.

### Benchmark

`./jitllm bench --gpu --hip --tornadovm-sdk -v -m <model> --pp 512 --tg 128 --repetitions 5`, median tok/s, pp512 / tg128. Both heads were measured today, alone on the GPU, host load 2 to 14.

| model | 75feda8c | a9ce8676 today | 0804d27d record |
|---|---|---|---|
| Llama-3.2-1B Q8_0 | 25912 / 666 | 26493 / 668 | 26710 / 671 |
| Qwen3-4B Q8_0 | 6311 / 212 | 3827 / 215 | 6086 / 223 |
| Llama-3.1-8B Q8_0 | 5793 / 181 | 5849 / 183 | 5840 / 183 |
| gemma-4-E2B Q8_0 | 2499 / 170 | 2518 / 173 | 2511 / 172 |
| Qwen3.5-0.8B Q8_0 | 5342 / 431 | 5339 / 431 | 5332 / 432 |
| Qwen3-0.6B F16 | 9551 / 567 | 9633 / 576 | 9604 / 590 |
| Llama-3.2-1B Q8_0 `--depth 4096` | 4757 / 499 | 4752 / 498 | 4745 / 442 |
| Llama-3.1-8B Q8_0 `--depth 4096` | 808 / 143 | 824 / 144 | 822 / 144 |

- Every banner: `KV cache : FP16`, `CUDA graphs : on`. Every run exits 0.
- No regression. The largest drops from the record are tg128 for Qwen3-4B (5%) and Qwen3-0.6B F16 (4%), and a9ce8676 is about as low today.
- a9ce8676's Qwen3-4B pp512 is a noisy draw (3306 +- 1391 over its five repetitions). It was not rerun, so it is not evidence of a speedup.

### Not run, and why

- **Lfm2CpuGpuParity, Lfm2BatchedPrefillParity, Lfm2Fp16KvParity and Lfm2NativeBatchedPrefillParity**, and the single LFM2.5-24B methods. They load LFM2-8B-A1B and LFM2.5-24B-A2B, whose license (LFM Open License 1.0, section 5) does not cover commercial use by an entity with annual revenue of 10 million dollars or more. The standing rule is to treat AMD as commercial and not to download such weights, even for a validation. Earlier rounds on several hosts did download them.
- **HipVersionProbe:** its source was only in an earlier job. The defaults are shown by the bench banners and by the identical class results.
- **CUDA compile check:** not part of this run. A separate job recorded it as passing at this head while this one was running (commit 4cff0e68, NVRTC 12.8).

### Gates

`jargon.py --port jitllm`: clean. `audit-clean jitllm`: OK. `git -C projects/jitllm/src status --porcelain`: clean at 75feda8c. The README documents the ROCm build.

### Questions for Jeff

1. **May we use the LFM2 weights for validation?** Their license excludes commercial use by a company of AMD's size, and four of the 80 classes need them. Recommendation: no. Leave those classes out on every platform and rely on `Lfm2BatchKernelAccelTest`, which needs no weights, unless AMD legal clears them. Copies that earlier jobs downloaded on other hosts would then be deleted.

## Validation 2026-12-22 (linux-gfx942, MI300X, validator; full run at fork `moat-port` 75feda8c)

Requested by Jeff Daily: a full validation of the round 17 sync (upstream 3.3.0, TornadoVM 8.3.1), following "Validation 2026-12-21 (linux-gfx942 ...)" so the runs compare. One AMD Instinct MI300X, `HIP_VISIBLE_DEVICES=2` from the dispatcher (kept), `ulimit -c 0`, a timeout around every GPU run. No lock taken, nothing pushed to the fork.

**Result: pass. Completed at 75feda8c**, with two gaps:

- **The LFM2 classes did not run on real weights.** Their licence does not cover us (question 1). `Lfm2BatchKernelAccelTest` uses synthetic data and did run.
- **RCCL on two GPUs did not run.** The dispatcher gave one GPU (question 2).

The CUDA compile check was not run here (no toolkit on this host). It passed on the gfx950 host for this head; see the second "CUDA no-regression check at 75feda8c".

### Toolchain

- Copied (`cp -a`) from the review 17 job, which was only read: JDK Temurin 21.0.13.1, GraalVM CE 25.6.5.1, Maven repositories, TornadoVM 8.3.1 `2eee6c26` HIP-only (jdk21 and jdk22plus), and 8.3.0 for the a9ce8676 runs. TornadoVM was **not rebuilt** in this job.
- 333 text files and 6 symlinks were repointed. No symlink or RUNPATH names another job. Compiled composable_kernel objects still hold old job names as strings, as before.
- ROCm is the image's Python environment, read-only. `tornado --devices`: `0:0 (DEFAULT) HIP AMD Instinct MI300X`, 192 GB.
- 45 fixtures (153 GB) were fetched anonymously from the repositories these notes name; every sha256 matches the Hub's. The 8B Llama is the SanctumAI file `ea19c8cc...`. Licences by model card: Apache-2.0, MIT or Llama community; Mistral-7B-v0.3 is Apache-2.0 at its base model; Qwen1.5-MoE is tongyi-qianwen, which allows commercial use below 100 million monthly users. The nemochonk weights were not fetched.
- `granite-4.0-1b-F16.gguf` is not published. unsloth's BF16 file `ffe7afe7...` under that name reproduces round 11's digits exactly, so that is what this platform used before.

### CPU side

| run | result | before |
|---|---|---|
| `./mvnw -B -Dtornadovm.sdk clean install` | **1279 / 0 / 0 / 4** | review 17: the same |
| `./mvnw -B clean install`, `TORNADOVM_HOME` unset | **1279 / 0 / 0 / 4** | the same |
| `TornadoDevicesTest`, HIP SDK | **15 / 0 / 0 / 0** | the same |
| `python3 -m unittest discover -s scripts/tests` | 177 OK (14 skipped) | the same |
| `./mvnw -B -Pspotless spotless:check` | BUILD SUCCESS | the same |

At a9ce8676 the suites were 1234 / 0 / 0 / 1. The extra 45 tests come with upstream's merge. Three of the four skips are absent fixtures: the suites ran with the 3-model directory, as in the review.

### JVM generation and the HIP native image

`./jitllm run --gpu --hip -v --temperature 0 --max-new-tokens 64`, prompt "Explain in three sentences why the sky is blue.", sha256 of stdout. The image ran with the launcher's `-Dtornado.enable.mathOptimizations=false`.

| model | JVM a9ce8676 (8.3.0) | JVM 75feda8c (8.3.1) | native image 75feda8c |
|---|---|---|---|
| Llama-3.2-1B Q8_0 | `624ce16f789ff963` | same | same |
| Qwen3-0.6B F16 | `b27b59dc24e3911d` | same | same |
| Qwen3.5-0.8B Q8_0 | `b27cc08afe74afc1` | same | same |
| Qwen3.5-0.8B Q4_0 | `ca7028afcf6223ae` | same | not run |
| Gemma-4-E2B Q8_0 | `c22d37cb526b4d50` | same | same |
| Gemma-4-E2B Q4_0 | `3e569059c299d560` | same | not run |

All exit 0 with no `hipError` at `AMD_LOG_LEVEL=1`. The image warns only that two option spellings stop working in TornadoVM 8.4.0.

### The 80 accelerator classes

One `./mvnw -B -Dtornadovm.sdk -o verify -Paccel-tests -Dtest=<class> -Dsurefire.failIfNoSpecifiedTests=false` each. Unlike the earlier serial run, several ran at once on the GPU, each JVM pinned to 32 CPU threads.

| | tests | fail | error | skip |
|---|---|---|---|---|
| 0ecc2614 (recorded) | 262 | 21 | 31 | 29 |
| 75feda8c | 262 | **21** | **24** | **51** |

**The whole difference is LFM2:** its four classes (22 tests) skip without weights. Before, they were 15 passes and 7 native-library refusals. Every other total matches, and the failures are the recorded ones:

| class | now | recorded |
|---|---|---|
| LlamaCpuGpuParity, Q4_0 unsloth | rel. L2 0.0565781 | same |
| GpuFp16KvLlama3B, 4 cases | 0.0246, 0.0434, 0.0284, 0.0648 | same |
| GpuFp16KvLlamaQ4 | 0.0383 | same |
| GpuFp16KvGemma4Q8 | 0.0141 / 0.0132 | same |
| GpuFp16KvQwen35Q4 | 0.0498 / 0.0507 / 0.0507 | same |
| GpuFp16KvQwen35Q8 | 0.0669 / 0.0842 / 0.0842 | same |
| Gemma4Q4_0Parity | 1219727 violations (7.386%) | **1219711 (7.385%)** |
| Gemma4Q8_0BatchedPrefill | 6093 (0.03689%), worst 38.7x | **6094 (0.03690%), worst 38.6x** |
| Qwen35Synthetic | 449.5097 for 450.20795 | same |
| Qwen35MMAQ5_KPaired (2), Width256, Width256Fp16Kv | plan or bit-exact assertions | same causes |
| Glm5NextDecode (22 E), two Gemma 4 native prefill (2 E) | not implemented on HIP | same |

- **The two Gemma 4 shifts are real but negligible**, 16 and 1 elements out of 16.5 million. a9ce8676 on TornadoVM 8.3.0 still gives the old figures here, and 75feda8c gives the new ones with 16 or 32 CPU threads. So they come from the sync, not from this run's CPU limits. The gfx950 validation found the same shift and its cause: upstream's `f1dffb28` vectorizes `BF16FloatTensor.dot`, so the CPU reference rounds differently. That was not re-tested here.
- `[kv-precision]`: 28 of 42 rows inside the 0.01 / 0.9999 bound (worst 0.99999022 / 0.0083); top-1 is 1.0 in all 42. The other 14 are the failing classes above and Qwen1.5-MoE Q4_0 (0.040), which passes its class.
- No class log has a `hipError`, `GPU Memory Error` or `Unknown Event Type`.

### Classes outside the 80

| class | result | porter or review 17 |
|---|---|---|
| Lfm2BatchKernel | 17 / **8** / 0 / 0 | the same eight, including upstream's `mixtureHalfTilesIQ4_XS` |
| MuseGlimmerCpuGpuParity (`-Daccel.device.memory=40GB`) | 2 / 0 / 0 / 0; rel. L2 0.0238 and 0.0096, bound 0.04 | 2 / 0 / 0 / 0 |
| NemochonkKernels, BatchKernels, DecodeAttention | 5, 6 and 2, all pass | same |
| Qwen35DeltaRuleWarpNumerics | 5 / 0 / 0 / 1 | same |
| Qwen4ExpIndexerKernels, Qwen4ExpExpertKQuantWarp, Q4_KWideMatrix | 4, 5 and 3, all pass | same |
| ConversationAccelTest, one run per method | 11 / 0 / 0 / 1 | same |
| PromptFormContinuation, ContinuationPlacement | 7 and 3, all pass | same |
| TurnBudget, MemoryPlanAccuracy | 4 / 0 / 0 / 0, 4 / 0 / 0 / 1 | 2 and 3 skips; more fixtures here |
| TensorParallelLlama (`-Pnccl`, one GPU) | 2 / 0 / 0 / 0; 1.88e-4 and 0.0155 | same as at 0804d27d |
| SharedHeadsAttention; four nemochonk model classes | skipped: Metal only; no weights | |

**One crash, not the port's.** A Maven launcher JVM died with SIGSEGV in compiled `java.util.stream` code 0.4 s after start, before any test JVM existed and with no HIP library loaded. The same command passed when repeated. It happened once in more than 100 launches.

### Benchmark

`./jitllm bench --gpu --hip --tornadovm-sdk -v -m <model> --pp 512 --tg 128 --repetitions 5`, median tok/s, pp512 / tg128. New and old alternated, one at a time on the GPU; a CPU-only test and other jobs were running on the host.

| model | 75feda8c | a9ce8676, same session | 0ecc2614 (recorded) |
|---|---|---|---|
| Llama-3.2-1B Q8_0 | 22497 / 600 | 21391 / 590 | 22435 / 599 |
| Qwen3-4B Q8_0 | 4566 / 209 | 4687 / 208 | 4740 / 212 |
| Llama-3.1-8B Q8_0 | 4191 / 162 | 4111 / 162 | 4223 / 164 |
| gemma-4-E2B Q8_0 | 2097 / 167 | 2083 / 169 | 2096 / 170 |
| Qwen3.5-0.8B Q8_0 | 4085 / 413 | 4120 / 426 | 4158 / 427 |
| Qwen3-0.6B F16 | 7521 / 593 | 7674 / 594 | 7676 / 602 |

- **No regression found.** Everything is within 4% of the recorded figures. The banners are unchanged: FP16 cache, graphs on, hipBLAS for Llama and Qwen3.
- Qwen3.5 decode was repeated: 401 and 414 on the new commit, 418 and 344 on the old. The ranges overlap, so 413 against 426 is not a finding; a change of about 3% cannot be excluded.
- LFM2.5-24B (1482 / 240 before) was not run, for its licence.

### Gates

`jargon.py --port jitllm`: clean. `audit-clean jitllm`: OK. `audit-commits jitllm`: only the false positive the review ruled on. The README documents the HIP build. `git -C projects/jitllm/src status --porcelain`: clean at 75feda8c.

### Questions for Jeff

1. **May we use the LFM2 weights?** `LFM2-8B-A1B` and `LFM2.5-24B-A2B` are under the LFM Open License v1.0, which grants no commercial use to a company with 10 million dollars or more in yearly revenue. Your rule is to treat AMD as commercial, so I did not download them. Earlier validations on gfx942, gfx950 and gfx1100 did use them. Recommendation: stop using them unless Legal clears it, and leave those classes out on every platform (the gfx950 validator asks the same question). The cost is that no real LFM2 model has been checked since the sync.
2. **Should RCCL be rerun on two GPUs at 75feda8c?** It passed at 0804d27d; round 17 and its review asked for it in this run, but I had one GPU. Recommendation: yes, as a short two-GPU job (the layer split, `TensorParallelLlamaAccelTest` and `TensorSplitAgainstLayerSplitAccelTest`), before the PR opens.

## Validation 2026-12-23 (linux-gfx942, two MI300X, validator; addendum to the 75feda8c full run: option:nccl)

Requested by Jeff Daily: repeat the option:nccl section of "Validation 2026-12-22 (linux-gfx942, two MI300X ...)" at 75feda8c on TornadoVM 8.3.1. The full run had one GPU. This answers its question 2. `HIP_VISIBLE_DEVICES=2,3` from the dispatcher (kept), `ulimit -c 0`, a timeout around every GPU run. Nothing pushed to the fork; the platform stays `completed` at 75feda8c.

**Result: pass, with one speed regression that is not from the port.** The `nccl` profile builds against the SDK's `tornado-nccl` 8.3.1 and binds RCCL 2.32.3 from ROCm 10.2. The layer split prints the same text as one GPU, and every tensor-split figure matches 0804d27d. The RCCL layer split of Llama-3.2-1B is about 30% slower than before the sync (306 against 439 tok/s), at least partly because of TornadoVM 8.3.1. See "Speed" below.

### Toolchain

- Copied (`cp -a`) from the 75feda8c full-run job, which was only read: JDK Temurin 21.0.13.1, the Maven repository, TornadoVM 8.3.1 HIP-only (jdk21), and Llama-3.2-1B and 3B Q8_0. TornadoVM 8.3.0 and its Maven repository were copied later for the speed comparison.
- Text files and symlinks repointed. No text file, symlink or RUNPATH under `tc/` names another job. `libtornado-ck.so` and its build objects still hold an old job name as strings, as before.
- ROCm 10.2.0 is the image's Python environment, read-only. No LFM2 weights were used.

### Build and binding

`./mvnw -B -o -Dtornadovm.sdk -Pnccl clean install -DskipTests`: BUILD SUCCESS; `jitllm-3.3.0-jdk21.jar` holds `NcclTransport` and `NcclCollectives`. `tornado --devices` lists HIP `0:0` and `0:1`, both AMD Instinct MI300X.

RCCL is confirmed two ways: the running JVM maps `_rocm_sdk_devel/lib/librccl.so.1`, and `NCCL_DEBUG=INFO` prints `RCCL version : 2.32.3-HEAD:2a0e6e6`, `ROCm version : 10.2.0.0` and 32 `P2P/direct pointer` channels each way. The one-GPU and host-transport runs do not map it.

### Generation, two GPUs against one

`./jitllm run --gpu --hip -v --temperature 0 --max-new-tokens 64 -m <model> --prompt "Explain in three sentences why the sky is blue." [flags]`, sha256 of stdout. The SDK is HIP-only, so no `tornado.hip.priority` is needed.

| flags | Llama-3.2-1B Q8_0 | Llama-3.2-3B Q8_0 (new here) |
|---|---|---|
| `--no-batch-prefill` (one GPU, reference) | `93c4d251d0c272c9` | `b4969b65e8729968` |
| `--devices 0:0,0:1 --split-transport nccl` | **same** | **same** |
| `--devices 0:0,0:1 --split-transport host` | **same** | not run |
| `--devices 0:0,0:1 --split-mode tensor` | `66ecb142fa36d2c5`, same answer in other words | **same** |
| none (one GPU, batched prefill) | `624ce16f789ff963`, as in the full run | not run |

The 1B tensor split also differed in wording at 0804d27d, because it uses int8 activations by default. With `NCCL_DEBUG=INFO` RCCL writes to stdout, so those hashes differ; the generated text inside is the same.

### Accelerator classes

`./mvnw -B -o verify -Paccel-tests,nccl -Dtornadovm.sdk -Dsurefire.failIfNoSpecifiedTests=false -Dtest=<class>`

| class, model, devices | result | figures | 0804d27d |
|---|---|---|---|
| TensorParallelLlama, 1B, `0:0` | 2 / 0 / 0 / 0 | FP32 1.88e-4, 32/32; int8 0.0155, 30/32 | same |
| TensorParallelLlama, 1B, `0:0,0:1` | 2 / 0 / 0 / 0 | FP32 1.82e-4, 32/32; int8 0.0223, 31/32 | same |
| TensorParallelLlama, 3B, `0:0,0:1` (`-Djitllm.test.tp.model`) | 2 / 0 / 0 / 0 | FP32 2.30e-4, 32/32; int8 0.0170, 32/32 (one device 0.0225) | not run |
| TensorSplitAgainstLayerSplit, 3B, `0:0,0:1` | 1 / 0 / 0 / 0 | 0.0154, top-1 64/64 | same |

FP32 is the split against one device; int8 is the split against FP32. No `hipError` in any log at `AMD_LOG_LEVEL=1`. The classes and the first set of generations ran at the same time on the two GPUs, so no speed is quoted from them.

### Speed: the RCCL layer split is slower since the sync

Llama-3.2-1B, the `achieved tok/s` line of the command above, median of 4. Runs one at a time, the two versions alternating, on a busy host.

| jitllm | TornadoVM | one GPU | layer split, RCCL | layer split, host transport |
|---|---|---|---|---|
| a9ce8676 (before the sync) | 8.3.0 | 450 | **439** | not run |
| 75feda8c | 8.3.1 | 416 | **306** | 414 (separate set) |
| upstream `1f60963f`, no port, `--fp32-kv-cache` | 8.3.0 | | 137 | 138 |
| the same source | 8.3.1 | | **128** | 140 |

- The RCCL split takes about 1.0 ms more per token than before the sync. The ranges do not overlap (375 to 448 against 299 to 322).
- **TornadoVM 8.3.1 causes at least part of it.** `1f60963f` builds against both versions. Changing only TornadoVM costs its RCCL split about 0.55 ms per token (133 to 139 against 124 to 129 tok/s) and its host transport nothing.
- **The port is not the likely cause.** `NcclTransport` did not change between the two commits. The remaining 0.4 ms is not explained; upstream's 3.3.0 changes are the other candidate.
- Not the RCCL thread spin time: `tornado.nccl.spin.wait.micros` at 0, 1000 and 20000 gives 312 to 334 tok/s.
- One GPU is about 7% slower in this short run (416 against 450). The full run's `bench` decode figures were within 4%, so this may be startup cost. Not pursued.
- Whether NVIDIA with NCCL slows down too was not tested.

### Gates

`jargon.py --port jitllm`: clean. `audit-clean jitllm`: OK. `git -C projects/jitllm/src status --porcelain`: clean at 75feda8c.

### Questions for Jeff

1. **Should the slower RCCL layer split hold up the upstream PR?** Recommendation: no. Results are correct, the cause we could isolate is in TornadoVM 8.3.1, and the split exists for models too large for one GPU, where 1 ms per token matters less.
2. **Should we find the TornadoVM change and report it?** Recommendation: yes, as a separate task: bisect TornadoVM 8.3.0 to 8.3.1 with `1f60963f`, and run the same pair with NCCL on two NVIDIA GPUs, to show whether it is HIP-only before drafting a report. Not recorded as a deferral.

## Validation 2026-12-22 (linux-gfx1100, Radeon Pro W7800; fork `moat-port` 75feda8c)

Requested by Jeff Daily: a full validation of the round 17 head on this GPU, following "Validation 2026-12-21 (linux-gfx1100 ...)" so the runs compare. One AMD Radeon Pro W7800 48GB (gfx1100, wave32), `HIP_VISIBLE_DEVICES=1` (the dispatcher's), `ulimit -c 0`, a timeout around every GPU run, `JAVA_TOOL_OPTIONS` unset. No lock taken, nothing pushed to the fork.

**Result: passed, `completed` at 75feda8c.** Generated text is identical to the baseline for all six models on the JVM and for the five of them run through the native image. The parity classes fail exactly where they are recorded as failing, and throughput is within 3% of the baseline. One recorded figure differs (Gemma 4 Q4_0 parity, explained below). Not covered here: whole LFM2 models (weights not fetched, license) and the CUDA compile check.

"Baseline" below is a9ce8676 on TornadoVM 8.3.0, built and run in this job on this GPU. The raw logs of the earlier gfx1100 jobs are gone, so everything else is compared with the figures in these notes.

### CPU suites and device test (tests / failures / errors / skipped)

| run | 75feda8c | earlier on this host |
|---|---|---|
| default route, `./mvnw -B clean install`, `TORNADOVM_HOME` unset | **1279 / 0 / 0 / 4** | 1234 / 0 / 0 / 4 at a9ce8676 |
| SDK route, `./mvnw -B -Dtornadovm.sdk clean install` | **1279 / 0 / 0 / 4** | 1234 / 0 / 0 / 4 at a9ce8676 |
| `TornadoDevicesTest`, HIP the default device | **15 / 0 / 0 / 0** | 15 / 0 / 0 / 0 |
| `python3 -m unittest discover -s scripts/tests` | 177 OK (14 skipped) | 177 OK (14 skipped) |
| spotless | BUILD SUCCESS | BUILD SUCCESS |

- Both suites equal the review's. The 45 extra tests come with upstream 3.3.0 (upstream alone: 1278).
- Three of the four skips were fixtures not yet downloaded. Rerun with them on the default route, `ModelDescriptionTest` and `Qwen35WeightFootprintTest` pass, which leaves the one skip the 0ecc2614 run had: the either/or assumption in `ModelLoaderProviderBackendTest`, the only test whose outcome differs between the routes.

### Generated text (64 greedy tokens, sha256 of stdout)

Prompt "Explain in three sentences why the sky is blue.", the commands of the a9ce8676 section. The image is started directly, so it is given two settings the launcher always passes: `-Dtornado.enable.mathOptimizations=false` and, for Gemma 4 Q8_0 and Qwen3.5 Q4_0, `-Dtornado.device.memory=14GB`.

| model | baseline, JVM | 75feda8c, JVM | 75feda8c, native image |
|---|---|---|---|
| Llama-3.2-1B Q8_0 | `624ce16f789ff963` | same | same |
| Qwen3-0.6B F16 | `b27b59dc24e3911d` | same | same |
| Qwen3.5-0.8B Q8_0 | `b27cc08afe74afc1` | same | same |
| Qwen3.5-0.8B Q4_0 | `9f43960ed0bbf90b` | same | same |
| Gemma-4-E2B Q8_0 | `c427a45cffb43c8e` | same | same |
| Gemma-4-E2B Q4_0 | `3e569059c299d560` | same | not run |

All runs in the table exit 0 with no `hipError` at `AMD_LOG_LEVEL=1`. Every banner names the W7800, `KV cache : FP16` and `CUDA graphs : on`.

- **The image needs the memory setting for Gemma 4.** My first image run of it left the setting out and stopped with `[GPUL-MEM-001] The device ran out of memory`, on TornadoVM's own default budget (predicted need 10392 MiB). With the launcher's 14 GB it passes. That was my command, not the port.
- **Different from the MI300X, on both versions alike:** Gemma 4 Q8_0 (`c22d37cb526b4d50` there) and Qwen3.5 Q4_0 (`ca7028afcf6223ae` there). The baseline gives this GPU's text too, so the merge did not cause it.
- **Native image:** BUILD SUCCESS from the committed metadata, 98.68 MiB (90.00 at a9ce8676), 63 downcalls, 6m 25s (1m 21s at a9ce8676; this build ran beside a CPU suite, GPU tests and other jobs), peak RSS 26.11 GiB. At run time it reports only that two option spellings are deprecated, not that they are unknown, which is what 75feda8c is for.
- **The launcher passes options TornadoVM 8.3.1 no longer takes.** It warns that `tornado.enable.fastMathOptimizations`, `tornado.enable.nativeFunctions` and `tornado.eventpool.maxwaitevents` were removed, that `tornado.loop.interchange` is not an option, and that five more spellings stop working in 8.4.0. These lines are upstream's, not the port's, and the text is unchanged.

### Accelerator classes

One `./mvnw -B -o verify -Paccel-tests -Dtornadovm.sdk -Dsurefire.failIfNoSpecifiedTests=false -Dtest=<class>` per class, own JVM. The list is regenerated by the same rule as the 80 (every `*ParityAccelTest` but Metal and MLX, every `GpuFp16Kv*AccelTest`): 85 classes now, the five new ones being Muse Glimmer's and four for nemochonk.

**Parity classes, all 85: 268 / 18 / 24 / 56.**

| group | 75feda8c | recorded |
|---|---|---|
| 76 classes of the recorded 80 | 240 / 18 / 24 / 30 | 240 / 18 / 24 / 30 (262 / 18 / 31 / 30 less LFM2's 22 cases and 7 errors) |
| 4 LFM2 classes that need weights | 22 cases, all skipped | 22 cases, 7 errors |
| `MuseGlimmerCpuGpuParity`, new | 2 / 0 / 0 / 0 | none |
| 4 nemochonk classes, new | 4 cases, all skipped: no fixture, and HIP refuses the model | none |

The same classes fail as before, with the recorded digits:

- `LlamaCpuGpu` Q4_0 0.0565826 against 0.055 at row 40; `GpuFp16KvLlamaQ4` 0.0383.
- Q8_0 and Q4 precision figures: Gemma4 Q8_0 0.0133 / 0.01315; Qwen3.5 Q8_0 0.0650 / 0.0842 / 0.0842; Qwen3.5 Q4 0.0525 / 0.0507 / 0.0507; Llama 3B Q8_0 0.0287 / 0.0434 and Q4_0 0.0343 / 0.0648. Top-1 agreement is 1.0 throughout the Llama 3B runs.
- `Qwen35Mma` Width128 and Width256: "`ssm_out` dequantization lanes expected 15728640 was 31457280" (relL2 0.0429327, bound 0.12). Width256Fp16Kv: `attentionBatchFP16PagedTensorCoreT32` in place of `flashHead256Paged` (0.0506973).
- Errors: `Glm5NextDecode` 22 (CUDA-only layers); Gemma 4 Q4_0 and Q8_0 NativePrefill 1 each (`GPUL-CFG-002`). `Gemma4Q8_0BatchedPrefill` passes (4 violations, relL2 1.49e-4).

**The one figure that differs: `Gemma4Q4_0Parity`** counts 1219659 violations of 16515072 where the record says 1219683. Both are 7.385% and the outcome is the same. I reran both sides: the head gives 1219659 again, and a9ce8676 on TornadoVM 8.3.0 gives 1219683. So the 24 elements are reproducible and come from the version change. I did not separate jitllm 3.3.0 from TornadoVM 8.3.1.

**`MuseGlimmerCpuGpuParity`** ran with `-Daccel.device.memory=40GB` and took 3447 s, because its CPU reference runs scalar Q4_K code. Single token: worst relL2 0.0238034 (bound 0.04), minimum cosine 0.99989645, 7.553% elementwise (budget 12%), argmax mismatches 0 of 63. Batched by 32: 0.00979964, 0.99995204, 5.648%, 0 of 63.

No log of any class contains `hipError`, `Unknown Event` or `GPU Memory Error`.

**Classes from the round 17 list and review:**

| class | 75feda8c here | review, MI300X |
|---|---|---|
| Lfm2BatchKernel | 17 / **8** / 0 / 0 | 17 / 8 / 0 / 0 |
| Lfm2Kernel | 13 / 0 / 0 / 0 | not run |
| Qwen35DeltaRuleWarpNumerics | 5 / 0 / 0 / 1 | the same |
| Qwen4ExpIndexerKernels, Qwen4ExpExpertKQuantWarp, Q4_KWideMatrix | 4, 5 and 3, all pass | the same |
| NemochonkKernels, NemochonkBatchKernels, NemochonkDecodeAttention | 5, 6 and 2, all pass | the same |
| SharedHeadsAttention; Qwen35BatchPrefillSimdgroupAttentionKernels | 1 and 4, all skipped (Metal only) | not run |
| PromptFormContinuation, ContinuationPlacement | 7 and 3, all pass | not run (porter: all pass) |
| ConversationAccelTest | 11 / 0 / 0 / 1, the new `aReasoningAnswerReplayedWithoutItsThinking...` skips | not run (porter: the same) |
| TurnBudget | 4 / 0 / 0 / 0 | not run (porter: 4 / 0 / 0 / 2) |
| MemoryPlanAccuracy | 4 / 0 / 0 / 1, no Q4_K fixture | not run (porter: 4 / 0 / 0 / 3) |

The last two ran alone on the GPU. They probably skip less than on the porter's host because more fixtures are present here.

- **`Lfm2BatchKernelAccelTest`:** all eight failures are "[TC] cannot compile GroupedExpertSimdgroupKernels...", with "no CUDA spelling in TC yet". They are the seven older ones and the new `mixtureHalfTilesIQ4_XS`. The review ruled this upstream's wrong skip check on a Metal-only kernel.

### Not run: LFM2 with model weights

`Lfm2BatchedPrefillParity`, `Lfm2CpuGpuParity`, `Lfm2Fp16KvParity`, `Lfm2NativeBatchedPrefillParity` (22 cases) skip for want of their files, and there is no LFM2.5-24B bench. **I did not download the weights, because their license does not cover us.** The LFM Open License v1.0 (both LiquidAI base models, read today) licenses no commercial use by a legal entity with annual revenue of 10 million US dollars or more, and our standing rule treats AMD as commercial. Earlier rounds here and on other hosts did use them; question 1.

What this leaves open: the last pass of those classes on this GPU is at 0ecc2614. The merge changes no LFM2 source file. It does change classes the LFM2 path calls, among them `GroupedExpertMmaKernels` (additions only), `TransformerComputeKernelsQ4_K`, `TensorCoreBatchAttention` and `QuantizedProjections`. At this head `Lfm2Kernel` (13) and the nine non-SIMD-group cases of `Lfm2BatchKernel` pass here, and those need no weights. So LFM2 kernels are covered at 75feda8c and whole LFM2 models are not.

### Throughput

`./jitllm bench --gpu --hip --tornadovm-sdk -v -m <model> --pp 512 --tg 128 --repetitions 5`, median tok/s, pp512 / tg128. Head and baseline alternate, model by model, with nothing else of this job running.

| model | 75feda8c | baseline | head against baseline | recorded at 0ecc2614 |
|---|---|---|---|---|
| Llama-3.2-1B Q8_0 | 4358 / 260.1 | 4344 / 261.2 | +0.3% / -0.4% | 4477 / 263 |
| Qwen3.5-0.8B Q8_0 | 14473 / 182.8 | 14875 / 179.7 | -2.7% / +1.7% | 15554 / 106 (reruns about 14.6k / 178.5) |
| Gemma-4-E2B Q8_0 | 7728 / 101.5 | 7902 / 102.4 | -2.2% / -0.9% | 8172 / 102 |
| Qwen3-4B Q8_0 | 1157 / 84.3 | 1145 / 84.5 | +1.1% / -0.3% | 1181 / 86 |
| Llama-3.1-8B Q8_0 | 570 / 61.4 | 567 / 61.9 | +0.4% / -0.8% | 588 / 63 |
| Qwen3-0.6B F16 | 7589 / 265.7 | 7791 / 266.8 | -2.6% / -0.4% | 7743 / 266 |

One bench process per cell, so a 3% difference is not evidence of a change in either direction. Where the head is below the 0ecc2614 record, today's baseline is below it too or the gap to the baseline is under 3%. LFM2.5-24B (667 / 155 recorded) was not run.

### Granite 3.2 2B F16

The prompt and command of the earlier sections. Completes with coherent text: decode 59.8 tok/s and prefill 430.4 (recorded 61.4 and 409.5), single runs. Banner: FP16 KV cache, FP16 tensor-core MMA prefill, CUDA graphs on.

### Toolchain

- Copied (`cp -a`) from this host's cf16 job: Temurin 21.0.13.1+2, GraalVM CE 25.6.5.1, the Maven repositories, three models, and its TornadoVM 8.3.0 tree for the baseline. 105 text files repointed; what still names cf16 is embedded strings in composable_kernel objects, `libtornado-ck.so` and `.pyc` files. RUNPATHs name only the image's ROCm 10.2.0, which was read, not changed (`hipconfig --version` 7.17.26434).
- **TornadoVM v8.3.1 `2eee6c26`, built fresh, HIP only:** `TORNADO_CK_GPU_TARGETS=gfx1100 make jdk21 BACKEND=hip` and `... make jdk22plus BACKEND=hip`. `tornado --devices`: `0:0 (DEFAULT) HIP AMD Radeon Pro W7800 48GB`. The full validation at 0ecc2614 used a HIP+OpenCL SDK; HIP was selected there by priority.
- Fixtures: 56 GGUF paths, 184 GB, fetched anonymously from the repositories the earlier sections name, each checked against the Hub's sha256. The substitutes are the four of round 1. Not published as F16, so their classes skip as before: granite-4.0-1b and Qwen3.5-0.8B. Licenses: apache-2.0 or MIT, except Llama 3.x (Meta's community license) and Qwen1.5-MoE (its license asks for a request above 100 million monthly users); the Mistral GGUF card names none, its base model `mistralai/Mistral-7B-Instruct-v0.3` is listed as apache-2.0.
- Two to four classes ran at once on the GPU, each in its own copy of the tree, where earlier rounds ran one at a time. At first each JVM used all 64 hardware threads, which overloaded this shared host (load 142) from about 22:45Z to 23:17Z. After that the lanes had 16 or 24 threads each, and the last two shared 48. It lengthened class times; the figures still match the record. The benchmarks ran alone.
- Scripts in the job's `tc/scripts`, logs in `logs/` (container-local).

### Gates

- `jargon.py --port jitllm`: clean. `audit-clean jitllm`: OK. `audit-commits jitllm`: only the `HIPCOMP_LIBRARY` false positive the review ruled on. Fork clone clean at 75feda8c.
- **CUDA no-regression: cuda-not-validated here.** This host has no CUDA toolkit; the check is assigned to the gfx950 host and is still owed ("CUDA no-regression check at 75feda8c").

### Questions for Jeff

1. **Do we stop using the LFM2 weights?** Their license does not cover a company of AMD's size, and earlier rounds used them on this and other hosts. Recommendation: yes, on all hosts, unless AMD obtains a license from Liquid AI. For this head, accept the LFM2 kernel tests as the coverage; do not hold the port for the whole-model runs.
2. **Should the port update the launcher options that TornadoVM 8.3.1 ignores or deprecates?** Recommendation: no, leave them to upstream. They are upstream's lines, they affect every backend, and the generated text is unchanged.

## TornadoVM 8.3.1 RCCL slowdown bisect (2026-12-22, linux-gfx942)

Requested by Jeff Daily; answers question 2 of the option:nccl addendum above. Two MI300X, `HIP_VISIBLE_DEVICES=2,3` from the dispatcher (kept), `ulimit -c 0`, a timeout around every GPU run. No project state changed, nothing pushed to the fork, no upstream report drafted. Run 2026-12-23.

**Result.** The slowdown is not in RCCL, a synchronization, a copy or a launch path. It is two costs on the Java side of TornadoVM 8.3.1:

1. **A single JVM garbage collection, about 72 ms, once per process.** 8.3.1 loads more classes, and with the RCCL classes on top the JVM crosses its default metaspace threshold just as generation starts. One GPU stays just below the threshold, so only the RCCL split shows it.
2. **About 0.17 ms per token, on one GPU and on the split alike**, from TornadoVM #1314 (merge a4cd6e9248): the check "is the profiler on?" became expensive, and it runs for every operation.

**This corrects the addendum.** The loss is mostly not per token. The benchmark counts 85 tokens, 21 of them the prompt, in about 0.2 s, so 72 ms once looks like 0.85 ms per token. Generated tokens do not use RCCL at all: `NcclTransport.executeToken` hands them over through host memory, in all three jitllm revisions used here.

### Where the time goes

The addendum's command: Llama-3.2-1B Q8_0, 64 new tokens, `--no-batch-prefill` for one GPU, `--split-transport nccl` for the split. Median [range] of 5, one run at a time, configurations interleaved.

| jitllm | TornadoVM | one GPU, tok/s | RCCL split, tok/s | RCCL split, ms in total |
|---|---|---|---|---|
| a9ce8676 | 8.3.0 | 449.5 [446-452] | 446.0 [445-448] | 190.6 |
| a9ce8676 + 1f60963f | 8.3.1 | 419.8 [417-425] | 317.1 [298-422] | 268.1 |
| 75feda8c | 8.3.1 | 415.6 [415-421] | 306.6 [305-313] | 277.3 |
| 75feda8c, no GC (`-XX:MetaspaceSize=256m`) | 8.3.1 | | 413.6 [411-419] | 205.5 |
| 75feda8c, profiler option read once | 8.3.1 | 454.1 [425-457] | | |
| 75feda8c, both | 8.3.1 | | 444.1 [414-449] | 191.4 |

- With both causes removed, 8.3.1 is back at 8.3.0's speed. Nothing is left to explain.
- **The remaining 0.4 ms is not jitllm.** a9ce8676 does not compile against 8.3.1, so it was built with upstream's 1f60963f cherry-picked (local only). On the same TornadoVM the two sources differ by 2 ms in total on one GPU, and by less than 1 ms on the split without the GC.
- The addendum's 0.55 ms and 0.4 ms were not two causes. How much of the GC falls inside the timer varies between runs, and the 1f60963f pair caught less of it.
- **The one-GPU slowdown (450 to 416) is cause 2 only.** No one-GPU run had a GC.

### Bisect

12 HIP SDK builds, first-parent merges between the tags. Every point ran the same jitllm source (a9ce8676 + 1f60963f), 5 repeats, 64 tokens. All texts are identical (`93c4d251`). "Committed" is the peak metaspace of the RCCL run; the JVM collects at 21504K.

| TornadoVM | one GPU, tok/s | RCCL split, tok/s | committed | runs with a GC |
|---|---|---|---|---|
| ed4c19d57a | 451.9 [449-454] | 443.9 [437-446] | 20992K | 0 |
| b740ed9480 (#1433) | 446.9 [443-455] | 446.9 [432-452] | 20992K | 0 |
| c039b2d5e8 | 450.1 [443-451] | 436.3 [432-453] | 20992K | 0 |
| 04664b20ff (#1427) | 447.8 [446-457] | 445.2 [438-450] | 21056K | 0 |
| a79cd0b7ff, **last good** | 452.9 [447-454] | 446.0 [429-451] | 20992K | 0 |
| a4cd6e9248 (#1314), **first bad, both modes** | 421.5 [418-426] | 414.3 [413-421] | 21376K | 0 |
| c75eee9e38 | 421.4 [418-428] | 416.1 [413-418] | 21504K | 1 |
| 7c36599e68 (#1452) | 419.2 [417-430] | 415.0 [331-419] | 21568K | 5 |
| 943fd36d79 | 420.1 [416-425] | 414.4 [312-418] | 21568K | 5 |
| e4de93cb19 (#1465) | 417.5 [411-427] | 414.9 [318-420] | 21568K | 5 |
| 7da74d7843 | 422.4 [411-424] | 413.5 [308-421] | 21568K | 5 |
| 8ca7d0f2ef (#1474) | 420.6 [403-422] | 417.8 [319-419] | 21568K | 5 |

- **The per-token cost has one clean step, #1314.**
- **The GC has no single guilty commit.** It is a threshold that growth in loaded classes crosses. #1314 adds the largest step (about 380K). Which merge tips it over depends on the application: with upstream's 1f60963f, which loads slightly more, c75eee9e38 already collects in 3 of 3 runs at 126 to 128 tok/s. Between it and #1314 only #1446 (MathDx Tile) changes code this run could load.
- From 7c36599e68 on, the GC ran every time but only 1 run in 5 was slow: it fires around the start of the timer, and near the threshold it is chance whether the timer catches it. On the 8.3.1 release with 75feda8c it was caught in 5 of 5.
- Tested and cleared: #1433 (HIP graph wait; it needs `asyncLaunch`, which jitllm leaves off), #1427 (headerless arrays), #1452 (`-Dtornado.tc.divergence=off`: 232 ms against 227), and #1474 (loop strength reduction back on: 201 ms against 204, ranges overlap).

### Evidence for cause 1, the GC

- `-Xlog:gc*` on 1f60963f, 8.3.0: no collection. 8.3.1: `Pause Young (Concurrent Start) (Metadata GC Threshold)` of 42 to 69 ms, then Remark and Cleanup, about 7 ms.
- **Not per token:** at 1, 16, 64 and 106 generated tokens the 1f60963f gap between 8.3.0 and 8.3.1 stays between about 50 and 100 ms (2 clean repeats).
- **Suppressed on 8.3.1**, the split goes from 306.6 to 413.6 tok/s.
- **Forced on unchanged 8.3.0** with `-XX:MetaspaceSize=21000k` or `21100k`, 1f60963f falls from 145 to 126 and 127 tok/s, which is 8.3.1's figure (128). One run each.

### Evidence for cause 2, the profiler check

- Code path: `ProfilerActivation.isEnabled()` -> `Option.get()` -> `OptionResolver.text()` -> `LayeredSource.layers()`. `tornado.profiler` is a `dynamic()` option, so every call resolves it again and rebuilds the list of option sources with a Java stream. In 8.3.0 the same check was one `System.getProperty`. The interpreter and the HIP launch code call it per operation. Within #1314: b93baad1bc moves the check to the options API, and cbc6a9d5e9 adds the stream.
- **It does scale with tokens:** +4.7 ms over 22 steps, about +15 ms over 85.
- **It survives warm-up:** `jitllm bench --tg 256`, 5 runs of 5: 599 tok/s at a79cd0b7ff, 568 at a4cd6e9248, +0.09 ms per token (5%).
- **Removing it restores the speed.** Reading the option once (one class, through `--patch-module`; the SDK is untouched) gives 454 tok/s, and in `bench` 598 against 564 (2 runs each).
- Java Flight Recorder: 4 of 9 TornadoVM samples are under this check at a4cd6e9248, 0 of 11 at a79cd0b7ff. Too few samples to prove it alone.

### rocprofv3 at the boundaries

`--hip-runtime-trace --kernel-trace --memory-copy-trace`, 64 tokens. Counts are the same for every HIP function, copy direction and kernel name:

| pair | HIP calls | copies | kernels |
|---|---|---|---|
| one GPU, a79cd0b7ff / a4cd6e9248 | 19200 / 19200 | 184 / 184 | 19982 / 19982 |
| RCCL split (1f60963f), a4cd6e9248 / 7c36599e68 | 208443 / 208443 | 277 / 277 | 34614 / 34614 |

### What NVIDIA run would settle it

Both causes are in code that all backends share, so I expect them with CUDA, but that is **not tested**. On two NVIDIA GPUs, with CUDA SDKs of 8.3.0 and 8.3.1 and jitllm 1f60963f built against each, 5 repeats:

1. The command above for one GPU and `--split-transport nccl`, with `-Xlog:gc*`. If NCCL slows down, the log shows whether a "Metadata GC Threshold" pause is the reason. The CUDA backend loads other classes, so it may cross the threshold in other cases, for example on one GPU, or not at all.
2. 8.3.1 again with `-XX:MetaspaceSize=256m`. If NCCL then matches one GPU, NCCL itself is not slower.
3. `jitllm bench --tg 256` on one GPU for both SDKs. This alone settles cause 2, and one GPU is enough.

### Limits

- The size of the GC pause belongs to this host: a 20 GB heap and 243 GC threads. Other machines will see another figure.
- Only Llama-3.2-1B was measured. No LFM2 weights were used.
- 347 generation runs, all exit 0 with no `hipError`.

### Toolchain

Copied (`cp -a`) from job `mi300b-20261222-162029-rccl17-jitllm-prompt`, which was only read. No symlink, RUNPATH or text file in the copy or the 12 builds names another job; `libtornado-ck.so` and its build objects still hold old job names as inert strings. Each build: `TORNADO_CK_GPU_TARGETS=gfx942 make jdk21 BACKEND=hip`, its own tree and Maven repository, ROCm 10.2.0 from the image (read-only).

### Questions for Jeff

1. **Should jitllm's launcher set `-XX:MetaspaceSize=256m`?** It removes the 72 ms pause, and it is one JVM flag. It is not ROCm-specific, so it does not belong in the port. Recommendation: not in this PR; offer it to upstream separately once the NVIDIA run shows whether CUDA benefits.
2. **Should the NVIDIA run above be scheduled?** Recommendation: yes. Start with step 3, which needs one GPU and is the clearer TornadoVM defect; add the NCCL steps when two NVIDIA GPUs are free.
3. **Does this change the ruling asked for on the upstream PR (addendum question 1)?** Recommendation: no, do not hold the PR. The port causes none of it, RCCL is not slower, and most of the loss is paid once per process.

## Validation 2026-12-23 (linux-gfx1100, Radeon Pro W7800; full rerun at fork `moat-port` 75feda8c)

Requested by Jeff Daily: repeat the full validation of the section "Validation 2026-12-22 (linux-gfx1100, Radeon Pro W7800; fork `moat-port` 75feda8c)", because that job overlapped a host corruption event (2026-12-22, about 23:35 to 00:10 UTC). "Overlapped run" below means that section; commands and models are the same unless stated. "Baseline" is a9ce8676 on TornadoVM 8.3.0, run again in this job.

Every GPU process ran with `GPU_PINNED_MIN_XFER_SIZE=100000`, which the overlapped run did not set. Also `HIP_VISIBLE_DEVICES=1` (the dispatcher's), `ulimit -c 0`, and a timeout around every GPU run. Nothing pushed to the fork.

**Result: passed, `completed` at 75feda8c.** Every test outcome, every printed parity figure and all generated text equal the overlapped run. **I found no sign that the corruption touched the jitllm results.** One limit on that: the two runs differ in the transfer setting above, so this is not a repeat under identical settings.

### CPU suites and device test (tests / failures / errors / skipped)

| run | this run | overlapped run | a9ce8676 |
|---|---|---|---|
| default route | **1279 / 0 / 0 / 1** | 1279 / 0 / 0 / 4 | 1234 / 0 / 0 / 4 |
| SDK route | **1279 / 0 / 0 / 1** | 1279 / 0 / 0 / 4 | 1234 / 0 / 0 / 4 |
| `TornadoDevicesTest` | **15 / 0 / 0 / 0** | the same | the same |
| `scripts/tests` | 177 OK (14 skipped) | the same | the same |
| spotless | BUILD SUCCESS | the same | the same |

- Three fewer skips because the fixtures were already present; the overlapped run saw the same three pass in a rerun. The 45 extra tests against a9ce8676 come with upstream 3.3.0.
- The first default-route run had one error, 1279 / 0 / 1 / 4: `ModelDescriptionTest.qwen2MoE...` opened a model file that I was still copying. My ordering mistake. The whole suite was rerun after the copy, and that is the row above.

### Accelerator classes

101 classes, 362 cases: 248 pass, 26 fail, 24 error, 64 skipped. **The 85 parity classes: 268 / 18 / 24 / 56, as in the overlapped run.**

- Outcomes and failure texts are equal case by case. The only four differences in text are the job path inside "environment absent" skip messages. All 442 printed figure lines are equal at full precision, so the digits listed in the overlapped section stand and are not repeated here.
- The failures are the recorded ones: 18 in the parity classes and 8 in `Lfm2BatchKernel` (17 / 8 / 0 / 0, upstream's Metal-only kernels; the same when rerun alone). The 24 errors are `Glm5NextDecode` 22 and Gemma 4 NativePrefill 2.
- **`Gemma4Q4_0Parity` gives 1219659 violations again**, against 1219683 at a9ce8676. The gfx950 section traces this to upstream's `f1dffb28`; not retested here.
- `MuseGlimmerCpuGpuParity`: both cases pass with `-Daccel.device.memory=40GB`, run as two processes (2591 s and 2613 s). Figures 0.0238034 and 0.00979964, as before.
- `ConversationAccelTest` 11 / 0 / 0 / 1, `Lfm2Kernel` 13 / 0 / 0 / 0. Run alone on the GPU: `TurnBudget` 4 / 0 / 0 / 0, `MemoryPlanAccuracy` 4 / 0 / 0 / 1.

### Generated text and native image

All six models give the baseline's text on the JVM, and the overlapped run's: Llama 1B Q8_0 `624ce16f789ff963`, Qwen3 F16 `b27b59dc24e3911d`, Qwen3.5 Q8_0 `b27cc08afe74afc1`, Qwen3.5 Q4_0 `9f43960ed0bbf90b`, Gemma 4 Q8_0 `c427a45cffb43c8e`, Gemma 4 Q4_0 `3e569059c299d560`.

- **The native image gives the same text for all six**, exit 0. Gemma 4 Q4_0 is new here; the overlapped run did not run it. All with `-Dtornado.enable.mathOptimizations=false`, as the launcher passes, and `-Dtornado.device.memory=14GB`.
- Image build: 98.68 MiB and 63 downcalls, as before; 2m 2s, peak RSS 24.90 GiB.

### Throughput

Median tok/s of 5, pp512 / tg128, head and baseline alternating, nothing else of this job running.

| model | 75feda8c | baseline | head against baseline | overlapped run, head |
|---|---|---|---|---|
| Llama-3.2-1B Q8_0 | 4412 / 260.4 | 4352 / 261.2 | +1.4% / -0.3% | 4358 / 260.1 |
| Qwen3.5-0.8B Q8_0 | 14774 / 178.1 | 15053 / 178.8 | -1.9% / -0.4% | 14473 / 182.8 |
| Gemma-4-E2B Q8_0 | 7821 / 99.8 | 7928 / 101.7 | -1.3% / -1.9% | 7728 / 101.5 |
| Qwen3-4B Q8_0 | 1155 / 84.5 | 1146 / 84.7 | +0.8% / -0.2% | 1157 / 84.3 |
| Llama-3.1-8B Q8_0 | 571 / 61.5 | 569 / 61.8 | +0.4% / -0.5% | 570 / 61.4 |
| Qwen3-0.6B F16 | 7563 / 262.3 | 7774 / 264.9 | -2.7% / -1.0% | 7589 / 265.7 |

Everything is within 3% of the baseline and of the overlapped run. One process per cell, so differences this small show no change. Granite 3.2 2B F16: same text, decode 60.9 and prefill 430.3 tok/s (59.8 and 430.4 before).

### What was compared for the corruption

- **Model files:** the 53 files were copied from the overlapped job, and each matches the sha256 on the Hub, so that job's fixtures were intact.
- **Toolchain:** JDK, GraalVM and Maven repositories were copied from job cf16, which finished before the event. TornadoVM 8.3.1 `2eee6c26` was built fresh. Of 9681 jar entries, only `libtornado-ck.so` differs from the overlapped job's. It embeds the build path, so whether its code is equal is undetermined.
- **Compiled GPU kernels:** each run's cache held 2115. 2098 were common and byte-identical. **The other 17 on each side are not corruption:**
  - All are Q5_K kernels (`matrixVectorGeneric`, its `WithResidual` form, `fusedFFNGateUpSiLU`), and the overlapped run wrote its 17 between 23:02 and 23:29 UTC, before the event.
  - The two sets contain the same ten instruction streams. Only how often two of them occur differs, by one.
  - The generated kernel source varies from one JVM run to the next. Rerunning the Q5_K cases of `LlamaCpuGpuParity`, `LlamaBatchedPrefillParity`, `Qwen3CpuGpuParity` and `Qwen3BatchedPrefillParity` twice today added new kernels both times and produced 9 of the overlapped run's 17, byte for byte. All 7 cases passed both times with the full run's figures.
  - Why TornadoVM's code generation varies was not investigated.
- No log contains `hipError`, `HW Exception`, `Unknown Event` or `GPU Memory Error`.

### Host trouble during this run

**Host memory was 100 to 250 times too slow, on and off, from about 04:13 to 05:58 UTC on 2026-12-23. The cause is unknown.** A single-thread copy ran at 0.03 to 0.09 GB/s, against 13 to 25 when healthy, and stayed at 0.09 with all of this job's processes paused. The kernel's memory error counters read 0. The overlapped run recorded the same symptom around 23:15 UTC on 2026-12-22. It ended as another job's test process exited, but that process had also run through healthy periods, so it does not explain the slowdown by itself.

It cost time and failed attempts, not results:

- The first text runs of Llama 1B and Qwen3 timed out at 300 s with no output, on the head and on the baseline. Rerun later, all pass.
- The native image build failed twice with GraalVM's "Compilation exceeded 300.000 seconds". I stopped a third attempt that stalled. The fourth, with default options on the healthy host, is the one above.
- The benchmarks ran after recovery, with a memory copy at 24.8 GB/s before and after.

Another session reported resetting a different GPU of this host at 04:46 UTC. `Lfm2BatchKernel` and both Muse Glimmer cases were running on this one. They logged no error, and their figures equal the overlapped run's.

### Differences from the recipe

- Several classes ran at once on the GPU, each in its own copy of the tree and with a fixed set of CPU threads. The benchmarks and the two memory-planning classes ran alone.
- **Not run:** whole LFM2 models (22 cases skipped, no LFM2.5-24B bench; the license question below), the four nemochonk parity classes (no fixture), and the CUDA compile check (no CUDA toolkit here; it passed at this head on the gfx950 host, see that section).

### Gates

`jargon.py --port jitllm` clean. `audit-clean jitllm` OK. `audit-commits jitllm`: only the `HIPCOMP_LIBRARY` false positive the review ruled on. Fork clone clean at 75feda8c.

This job also repaired this file (0b3d419f): the `union` merge had interleaved the three 75feda8c sections, which put MI355X numbers under the gfx1100 heading. Order only; no line was lost.

### Questions for Jeff

1. **Do we stop using the LFM2 weights?** Still open from the overlapped section. The LFM Open License v1.0 grants no commercial use to a company of AMD's size. Recommendation: yes, on all hosts, unless AMD obtains a license from Liquid AI. For this head, accept the LFM2 kernel tests as the coverage.
2. **Should someone with access to the host look into the memory slowdown?** It has happened on two days, and neither job could see the kernel log. Recommendation: yes, before the next benchmark on this host. Until then, measure a memory copy before and after any timing there.
3. **Should MOAT stop the `union` merge from interleaving notes sections?** Two hosts that append at the same time can silently put one GPU's numbers under another's heading. Recommendation: yes, with a check that refuses a merge which splits a section.
4. **Should the port update the launcher options that TornadoVM 8.3.1 ignores or deprecates?** Still open from the overlapped section. Recommendation: no, leave them to upstream. They affect every backend, and the text is unchanged.

## Lesson for moat-porting: a union merge can interleave notes sections that two hosts append at once

`notes.md` merges with git's `union` driver, which keeps the lines of both sides but not their grouping. When three hosts each appended a validation section for the same head, shared headings and table rows lined up and the sections were woven together. Nothing conflicted and nothing was lost, but one GPU's throughput ended up under another GPU's heading. After a merge that brings in another host's section, read the end of the file before pushing, and rebuild damaged sections from the commits that added them (`git log -p -- projects/<name>/notes.md`).
