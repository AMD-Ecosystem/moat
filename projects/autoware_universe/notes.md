# autoware_universe notes

## Intake screen (2026-11-05, intake agent, windows-gfx1151 host)

Source: third-party "AMD AI Software Gap Matrix" seed ("Autoware perception (TensorRT-based nodes)", verdict not-yet, AMD path none). Treated as a lead; findings below are from upstream at `03961e45e0bdc95bab79a49a420b053a5be7bc22` (shallow clone in `agent_space/aw-screen`).

### Licence

- `utils/licenses.py check`: Apache-2.0, tier 1, cleared to contribute. Read LICENSE: plain Apache-2.0.
- `utils/licenses.py scan-nvidia agent_space/aw-screen`: no NVIDIA proprietary licence text.
- Per-file headers in all 16 CUDA-bearing packages read by hand: Apache-2.0 (TIER IV, Autoware Contributors, Multicoreware), BSD-3 (occupancy grid map, ROS-derived), MIT (torch_scatter-derived segment_csr in autoware_tensorrt_plugins, Matthias Fey 2020; NVIDIA 2020 MIT calibrator.hpp in tensorrt_yolox/classifier), CC0 (a small helper in centerpoint/transfusion/streampetr). Every NVIDIA header found is `SPDX-License-Identifier: Apache-2.0`. `autoware_tensorrt_bevformer/TensorRT/` carries code "derived from the BEVFormer TensorRT implementation by Derry Lin", stated Apache-2.0. No submodules, no per-package LICENSE files. Clean.
- External GPU dependencies: `autowarefoundation/autoware_cuda` (Apache-2.0; holds `autoware_cuda_utils`, `autoware_tensorrt_common`, `autoware_cuda_dependency_meta`) and `autowarefoundation/cuda_blackboard` (Apache-2.0).

### Duplicate effort

- Upstream PRs/issues searched (`hip OR rocm OR amd OR migraphx`, all states): nothing relevant. No `hip|rocm|amd|migraphx` branches. README/docs grep: no AMD mention. Same searches on `autoware_cuda` and `cuda_blackboard` PRs: nothing.
- No ROCm/AMD-Ecosystem repo named autoware; no GitHub fork found doing a HIP port.
- AMD presence in the Autoware org exists but elsewhere: `autowarefoundation/auto_speed` has an AMD HPO tutorial (`Models/tutorials/auto_speed_hpo_amd`), `autoware.trucks` VisionPilot and `vision_pilot_model_recipes` mention ROCm in model CMake (inference runtime selection), not universe.
- AMD Silo AI announced a collaboration with the Autoware Foundation on 2025-12-16 (https://www.amd.com/en/blogs/2025/advancing-open-autonomous-driving-perception-at-scale.html): training and deployment on Instinct / Radeon Pro, initial focus the AutoDrive end-to-end model, "open source releases" promised without repos or dates. Nothing public touches autoware_universe's CUDA kernels. This is a coordination question, not a duplicate port (see Questions).
- MOAT: no prior record or disposition for autoware. A stale `origin/port/spconv` branch exists but holds no spconv record (`moatlib.py show spconv`: no record), so it is not a dependency to wire.

### Viability and the realistic portable unit

About 797 KB of `.cu/.cuh` across 16 packages. Split by what the CUDA serves:

Pure CUDA, no TensorRT (the realistic first unit, about 250 KB, 31%):
- `sensing/autoware_cuda_pointcloud_preprocessor` (153 KB): crop box, distortion correction, ring outlier filter, voxel downsample, concatenate-and-time-sync. cub, thrust, `cuda/std/optional` (libhipcxx), legacy `find_package(CUDA)` + `cuda_add_library` with sm_75..sm_120 gencode lists. Has gtests (`test/test_cuda_pointcloud_preprocessor.cpp`, `test/cuda_concatenate_data`).
- `perception/autoware_ground_segmentation_cuda` (33 KB): same pattern, depends on the preprocessor.
- `perception/autoware_probabilistic_occupancy_grid_map` (61 KB): CUDA path is optional (CPU fallback when CUDA is not found); has gtests and launch tests.
- Shared base outside this repo: `autoware_cuda_utils` (11 KB Cuda, helpers: memory pool, unique_ptr, thrust_utils, gtest utils) and `cuda_blackboard` (C++ only, CUDA runtime API for GPU-resident ROS 2 message transport). Both must build on ROCm first. Neither is a MOAT project, so nothing for `set-deps` yet; they need their own intake (or to be carried in the same planner scope as companion forks).

TensorRT-bound (the matrix's actual entry; about 545 KB, 69%):
- Pre/postprocessing kernels around a TensorRT engine: lidar_centerpoint, lidar_transfusion, bevfusion, lidar_frnet, ptv3, camera_streampetr, tensorrt_yolox, tensorrt_classifier, image_projection_based_fusion, calibration_status_classifier, e2e/autoware_tensorrt_vad, plus TensorRT-only nodes with no .cu (traffic_light_classifier/fine_detector, shape_estimation, simpl_prediction, diffusion_planner, lidar_apollo_instance_segmentation).
- Custom TensorRT plugins: `autoware_tensorrt_plugins` (85 KB: spconv implicit-GEMM via cumm/spconv, multi-scale deformable attention, segment_csr, unique, argsort, rotate, quick_cumsum) and `autoware_tensorrt_bevformer` (133 KB, own plugin set).
- All engine handling goes through `autoware_tensorrt_common` (in autoware_cuda): builds engines from ONNX, INT8 calibration, plugin registration. The custom kernels hipify mechanically, but they are useless on ROCm without an inference backend. MIGraphX is the only same-shape option (ONNX in, compiled program out); it would mean a new `autoware_migraphx_common`-style backend plus re-implementing every TensorRT plugin as a MIGraphX custom op, and MIGraphX support for consumer RDNA targets is thinner than for Instinct. Plausible for the plugin-free models (yolox, classifier, centerpoint/transfusion whose ONNX uses standard ops and does voxelization/NMS in our CUDA); not plausible for bevfusion/ptv3/bevformer/VAD without the spconv and deformable-attention plugins. This is a multi-package re-architecture an upstream is unlikely to take as one PR, and it is the planner's call whether to attempt it, as a separate later phase.

Platform: Autoware is a Linux-only ROS 2 (Humble/Jazzy) stack. The `windows` gate is very unlikely to be satisfiable; expect a waiver request if adopted (a person decides).

Upstream: very active (pushed 2026-11-05, 1.8k stars), not archived. The Autoware Foundation's AMD partnership makes a ROCm build path more likely to be welcome than usual, but nothing confirms that.

### Recommendation

Fork (take up), scoped to the pure-CUDA unit: autoware_cuda_utils + cuda_blackboard (companion repos), then cuda_pointcloud_preprocessor, ground_segmentation_cuda and probabilistic_occupancy_grid_map on Linux wave64/wave32, with their gtests as the GPU gate. The TensorRT nodes (what the matrix entry actually names) stay out of scope for the first round; a MIGraphX backend is a separate planner question. Because that is a partial port of what the matrix entry names, the scope cut needs jeff's explicit answer before a porter starts.

### Questions for jeff (left by the intake screen; nobody was available to answer)

1. Scope cut: the only realistic first unit is the non-TensorRT CUDA (pointcloud preprocessor, CUDA ground segmentation, occupancy grid map, about 31% of the CUDA) plus the two companion repos autowarefoundation/autoware_cuda and autowarefoundation/cuda_blackboard. The TensorRT perception nodes the matrix names would need a MIGraphX backend and MIGraphX custom ops for the spconv and deformable-attention plugins. Do you approve starting with the non-TensorRT unit and deferring the TensorRT/MIGraphX work, and should autoware_cuda and cuda_blackboard be screened as their own MOAT projects (dependencies) or carried inside this one?
2. Coordination: AMD Silo AI announced a collaboration with the Autoware Foundation (2025-12-16, AutoDrive end-to-end model on Instinct/Radeon Pro). Nothing public touches autoware_universe's CUDA, but should someone check with that team before we fork, so we are not racing an unpublished internal port?
3. Windows: Autoware is Linux-only ROS 2. If adopted, should the planner request a `windows` gate waiver up front?

## Scope ruling (2026-11-11, Jeff Daily)

Jeff Daily approved the full scope, staged:
1. The two companion repos as their own MOAT projects, recorded as hard dependencies (`set-deps autoware_universe autoware_cuda cuda_blackboard`): https://github.com/autowarefoundation/autoware_cuda and https://github.com/autowarefoundation/cuda_blackboard (both Apache-2.0; claimed and in intake 2026-11-11).
2. The pure-CUDA packages: cuda_pointcloud_preprocessor, ground_segmentation_cuda, probabilistic_occupancy_grid_map, with their gtests as the GPU gate.
3. A MIGraphX backend for the TensorRT perception nodes: an engine layer equivalent to `autoware_tensorrt_common` (ONNX in, compiled program out), plugin-free models first (yolox, classifier, centerpoint, transfusion), then the custom TensorRT plugins (autoware_tensorrt_plugins: spconv implicit GEMM, multi-scale deformable attention, segment_csr, unique, argsort, rotate, quick_cumsum; autoware_tensorrt_bevformer) re-implemented as MIGraphX custom ops, then bevfusion, ptv3, bevformer and VAD. The CUDA/TensorRT path is preserved.

Windows gate: waiver approved by Jeff Daily (Linux-only ROS 2 stack). Coordination with AMD Silo AI (Autoware Foundation collaboration, 2025-12-16) is Jeff's call and was not made a precondition.

## Planning (2026-11-23, planner, linux-gfx942 fleet job; no GPU used, nothing built)

### Decisions for Jeff (rule before the porter of the named stage starts)

Nobody could answer these during the planning job. plan.md is written for the recommended answer to each and says what changes otherwise. The 2026-11-11 full-scope ruling stands; none of these re-opens it.

**Q1. Sparse convolution: how stage 4 gets a ROCm spconv (blocking for stage 4 only: the four spconv plugins in `autoware_tensorrt_plugins`, the bevfusion voxeliser and backbone, ptv3's backbone).** Upstream gets spconv from `autowarefoundation/spconv_cpp` (Apache-2.0), a pre-generated C++ snapshot of spconv 2.3.8 + cumm 0.5.3 for CUDA 13 (`python -m spconv.gencode`; 19k generated files; tensor-core PTX, SM-keyed tuner). It is generated code, so it belongs to its generator: MOAT's `spconv` and `cumm` projects (both `awaiting-fork`, adopted 2026-11-20, HIP via a cumm backend). Options:
- **A (recommended): wait for spconv/cumm, then a ROCm spconv_cpp.** Take `autowarefoundation/spconv_cpp` up as its own MOAT project (intake, then regenerate with the HIP cumm backend, plus its CMake HIP branch), depending on `spconv` and `cumm`. autoware_universe adds `set-deps ... spconv_cpp` only when stage 4 starts (adding it now would hold stages 1-3 behind it). Stage-4 items stay `owed`.
- **B: native HIP sparse conv inside `autoware_tensorrt_plugins`.** A HIP rulebook (hash-table indice pairs) plus gather-GEMM-scatter on hipBLASLt, and a HIP voxeliser for bevfusion (ptv3's sort-based voxeliser is a template). Independent of spconv/cumm, but a large amount of new code for upstream to review, with no tuned implicit GEMM.
- **C: scope stage 4 out** (bevfusion and ptv3 inference and the spconv plugins not ported). A partial port of the ruled scope; listed for completeness only.

**Q2. `autoware_tensorrt_bevdet` (blocking for that package only).** Its GPU code (TensorRT engine, BEVPool/AlignBEV/GatherBEV plugins, IoU3D NMS, preprocessing; about 96 KB CUDA) lives in the external `autowarefoundation/bevdet_vendor`, which has **no licence**: no LICENSE file, GitHub detects none, and its package.xml says `<license>LCH1238</license>` (an author handle). The universe package itself is a thin node. Options:
- **A (recommended): leave bevdet unscheduled** (surface `owed` "awaiting licence ruling") until the licence is clarified; the port does not touch it.
- **B: screen `bevdet_vendor` as a MOAT project**; intake would stop at licence clearance, which is your decision.
- **C: scope it out** with the reason "dependency carries no licence".

**Q3. Where the CUDA-to-HIP compat mapping lives (blocking for stage 1; touches autoware_cuda round 2, now being ported).** `autoware_cuda_utils`' shim maps exactly the 34 runtime names it uses, and its notes say each consumer brings its own header for the rest. autoware_universe needs about 70 runtime names plus `cub/cub.cuh`, `cuda_fp16.h`, `cuda/std/optional`, `cuda/functional`. Options:
- **A (recommended): extend the shim in autoware_cuda round 2** to the full set autoware_universe needs (list in plan.md, "Compat headers"; plus the libcu++ shims), so a consumer that links `autoware_cuda_utils` needs no runtime header of its own. One mapping in one place; costs autoware_cuda a small extra delta in a round that is already open.
- **B: per-package HIP-only compat headers** in autoware_universe, force-included on the HIP branch (`-include`), sources byte-identical. No autoware_cuda change; about 20 near-duplicate headers in the universe diff.
- **C: a new shared package in autoware_universe** (e.g. `autoware_hip_compat`). One copy, but a new package upstream has to accept.

**Q4. Delivery shape (blocking before the first upstream PR, not for porting).** About 25 packages over 4 stages; upstream's norm is one package per PR (semantic titles `feat(autoware_xxx): ...`) with DCO sign-off. Recommended staging either way: one `moat-port` branch, one porting round per stage, later stages `owed` in surface.json (the autoware_cuda Q3 = i pattern), each later stage dispatched deliberately once its gate holds. For the PRs:
- **i: one upstream PR at the end.** Simplest bookkeeping; a 25-package PR is unlikely to be reviewed.
- **ii (recommended): one upstream PR per stage**, stage 1 first (three packages, no TensorRT). Each PR before the last is a partial port of the ruled scope, so this needs your explicit approval; MOAT records one PR per project, so each later stage would go out as a fix/sync-style round or a follow-up PR, which needs a tooling decision at PR time.
- **iii: one PR per package.** Matches upstream's norm best; about 20 PRs and the most tooling work.

**Q5. Agnocast variant (non-blocking for the porter's code).** `autoware_cuda_pointcloud_preprocessor` and the occupancy grid have an optional `ENABLE_AGNOCAST` build (agnocastlib); no CUDA of its own. Same question as cuda_blackboard's open Q1, and the same options: **A (recommended)** default build only, Agnocast `scoped_out` as "optional, no HIP-specific code"; **B** validators also build agnocast. surface.json keeps it `owed` until you rule; a ruling on cuda_blackboard's Q1 can cover both.

### Interface autoware_cuda round 2 must provide (for whoever drives that round; not a question)

From the consumer census below. Under Q1 = A the consumers compile unchanged only if the MIGraphX `TrtCommon` and its stand-in `NvInfer.h` cover all of this:
- Value types: `nvinfer1::Dims`, **`Dims2`, `Dims3`** (transfusion), `DataType` incl. **`kINT64`**, `kINT32`, `kHALF`, `kFLOAT` (ptv3, streampetr), **`TensorIOMode`** (streampetr), the calibrator family incl. **`IInt8LegacyCalibrator`** (yolox and classifier subclass it besides `IInt8EntropyCalibrator2` and `IInt8MinMaxCalibrator`), `CalibrationAlgoType`, `NvInferRuntimeBase.h` and `NvInferRuntime.h` include names (simpl, streampetr `memory.cuh`).
- Methods and overloads: constructors `(config)` and `(config, Profiler, plugin_paths)`; `setup(profiles)` and `setup(profiles, network_io)` incl. ptv3's **optional** NetworkIO/ProfileDims with `std::optional<DataType>`; **integer-keyed** `ProfileDims` and `setInputShape(int, Dims)` (centerpoint); `setTensor(name, ptr[, Dims])` (transfusion); `setTensorsAddresses(vector)`; `getTensorDataType`; profiles with **min 0** dims (bevfusion camera tensors).
- `getNetwork()`/`getBuilderConfig()` return `nullptr` (diffusion_planner already null-checks; streampetr does not and gets a guarded edit here), plus the optional HIP-only `TrtCommonConfig` field to keep named op types (`sigmoid`, `softmax`) out of `quantize_fp16`, which streampetr needs.
- Plugin libraries: the `plugin_paths` dlopen with `register_experimental_custom_op` from a static initialiser in the loaded library, so `autoware_tensorrt_plugins` can ship custom ops at its current install path.
- An exported backend variable (`autoware_tensorrt_common_BACKEND`), and no `CUDA`/`CUDAToolkit` exports on the HIP branch (autoware_cuda review 2026-11-23b, finding B), or every consumer's configure trips `check_gpu_backend.cmake`.
- `autoware::cuda_utils::is_cuda_runtime_available()` and `SKIP_TEST_IF_CUDA_UNAVAILABLE` working on HIP (traffic_light_pipeline and ptv3 tests use them; round 1 already maps `cudaGetDeviceCount`).
- If Q3 = A, the extended runtime/libcu++/CUB shim.

### What was done

- Resumed from the intake section and the 2026-11-11 scope ruling; no earlier planning existed. Took the planning lock (`set-state autoware_universe linux-gfx942 planning --agent planner`), `set-ext-type autoware_universe cmake`.
- Read the dependency records on their branches: autoware_cuda plan, notes and rulings (round 1 at `992d703`, Install as a dependency, the `check_gpu_backend.cmake` contract), cuda_blackboard notes (compat alias list, the `hip::host`-only export lesson, the `hipStreamLegacy` event workaround, ROS 2 Jazzy source recipe).
- Shallow clone of upstream at `6cea1ac` in `projects/autoware_universe/src`. Package census: 21 packages with GPU code or TensorRT (16 with `.cu`, 741 KB), plus bevdet (external code) and bytetrack (declared, unused). Four read-only analysis passes (stage-1 packages; TensorRT plugins and bevformer; lidar consumers; camera and other consumers), and the high-risk claims re-checked by hand: ground segmentation's 32-lane design and masks, segment_csr's mask, select_and_pad's workspace overrun, streampetr's unguarded `getNetwork()`, frnet's raw-pointer `device_vector`, bevfusion's spconv `Point2Voxel`, and the pooled `make_unique` memset in the fork's `cuda_unique_ptr.hpp:76`.
- Header checks against the ROCm 10.1 pip SDK on this host: `thrust::hip::par_nosync` exists (`thrust/system/hip/detail/par.h`); hipCUB has `DeviceMergeSort`, `DeviceRunLengthEncode`, and a transform input iterator; no libhipcxx and no MIGraphX in the SDK.
- Checked `autowarefoundation/spconv_cpp` (Apache-2.0, generated from spconv/cumm) and `autowarefoundation/bevdet_vendor` (no licence) with read-only `gh api` queries. MOAT's `spconv` and `cumm` are `awaiting-fork`; `ccimport` unclaimed.
- Upstream issue #7724 (open): the centerpoint, transfusion and occupancy-grid GPU tests are commented out only because upstream CI has no GPU. The validator builds them from the fork's test sources in a scratch project instead of the port editing them in.

### Package census (6cea1ac)

| package | stage | GPU code | TensorRT / plugins | tests |
|---|---|---|---|---|
| sensing/autoware_cuda_pointcloud_preprocessor | 1 | 8 .cu, 36 kernels; CUB, Thrust `par_nosync`, libcu++ `optional`, `__constant__`, pools | none | 2 gtests (20 GPU + 8 CPU cases) |
| perception/autoware_ground_segmentation_cuda | 1 | 1 .cu + .cuh, 11 kernels; 32-lane warp-synchronous sector kernel | none | none |
| perception/autoware_probabilistic_occupancy_grid_map | 1 | 5 .cu, 13 kernels; 64-bit atomicMin, Eigen in device code, RDC | none | all disabled upstream (#7724) |
| perception/autoware_tensorrt_classifier | 2 | 1 .cu, 10 kernels | TrtConvCalib, 3 calibrator subclasses | none |
| perception/autoware_tensorrt_yolox | 2 | 1 .cu, 3 kernels | TrtConvCalib, calibrators; default model has EfficientNMS_TRT; int8 default for yolox_s_plus_opt | test_label (CPU), 2 GPU+model |
| perception/autoware_traffic_light_classifier | 2 | none | via classifier; TrtCommon direct in lamp recognizer | 4 CPU, 2 GPU+model |
| perception/autoware_traffic_light_fine_detector | 2 | none | via yolox | test_utils (GPU-gated build) |
| perception/autoware_traffic_light_pipeline | 2 | none | via yolox + classifier | 1 GPU+model |
| perception/autoware_lidar_centerpoint | 2 | 4 .cu, 8 kernels; Thrust | 2 TrtCommon, fixed profiles, index overloads | 3 CPU; 3 GPU disabled (#7724) |
| perception/autoware_image_projection_based_fusion | 2 | 1 .cu, 3 kernels | via centerpoint (pointpainting) | 3 CPU, test_pointpainting |
| perception/autoware_lidar_transfusion | 2 | 3 .cu, 6 kernels; Thrust | dynamic profiles, Dims2/Dims3 | 2 CPU; 3 GPU disabled (#7724) |
| perception/autoware_lidar_frnet | 2 | 2 .cu, 3 kernels; half, 64-bit CAS, CUB+Thrust `cuda::par`, `__constant__` | dynamic profiles | lint only |
| sensing/autoware_calibration_status_classifier | 2 | 1 .cu, 4 kernels; 64-bit atomicMin | dynamic H/W profile | test_preprocessing (GPU), 2 GPU+model, 2 CPU |
| perception/autoware_camera_streampetr | 2 | 5 .cu, 8 kernels; Thrust | 3 engines, `getNetwork()` layer walk | none |
| perception/autoware_simpl_prediction | 2 | none | TrtCommon | test_simpl (CPU, 11 sources) |
| perception/autoware_shape_estimation | 2 | none | TrtCommon, `USE_CUDA` macro | test_shape_estimation (CPU) |
| perception/autoware_lidar_apollo_instance_segmentation | 2 | none | TrtCommon | lint only |
| planning/autoware_diffusion_planner | 2 | none | TrtCommon, plugins_path, CUDA graphs, optional ORT CUDA/TRT EP | test_diffusion_planner (mostly CPU) |
| perception/autoware_tensorrt_plugins | 3 (+4) | 7 .cu, 16 kernels; hipCUB; segment_csr mask; select_and_pad overrun | 11 IPluginV3 (4 need spconv) | reference_kernels_test (GPU) |
| e2e/autoware_tensorrt_vad | 3 | 3 .cu, 4 kernels | 3 engines, MSDA/Rotate/SelectAndPad | none |
| perception/autoware_tensorrt_bevformer | 3 | 4 .cu, 20 kernels; half2, dp4a PTX, cuBLAS | own engine code, 3 IPluginV2DynamicExt (x2 variants) | lint only |
| perception/autoware_bevfusion | 4 | 4 .cu, 5 kernels + spconv Point2Voxel | plugins: spconv, QuickCumsumCuda | none |
| perception/autoware_ptv3 | 4 | 4 .cu, 28 kernels; hipCUB, Thrust `cuda::par`, events, pinned | 3 engines, int64 and optional IO; SegmentCSR + spconv | 2 CPU, 5 GPU synthetic |
| perception/autoware_tensorrt_bevdet | Q2 | in bevdet_vendor (no licence) | own engine | none |
| perception/autoware_bytetrack | none | none (unused GPU deps in package.xml) | none | none |

### Notes for the porters

- Stage 1 can start once Q3 is ruled (and with Q3 = A, once autoware_cuda round 2 carries the extended shim; the porter may start the CMake and kernel work earlier, since only the header location moves).
- autoware_cuda's notes: hosts with both toolkits need `-DAUTOWARE_CUDA_USE_HIP=ON`, and the consumer must skip `find_package(CUDA)` then; `utils/timeit.sh` `cd`s to the moat root, so wrap `colcon` with explicit `--base-paths/--build-base/--install-base/--log-base`; every colcon build needs `-DPython3_EXECUTABLE=<venv python>`; installed binaries need `$ROCM_SDK/lib` on `LD_LIBRARY_PATH`.
- cuda_blackboard's `hipStreamLegacy` workaround already covers subscribers built with the deprecated stream-less constructor (ground segmentation uses the deprecated cuda_blackboard API, `-Wno-error=deprecated-declarations`).
- Ground segmentation is the stage-1 item to get right on both widths; plan.md gives the sub-wave fix and the validator's sector-boundary scene.

## Rulings on the planner's questions (Jeff Daily, 2026-11-23)

- Q1 (ROCm spconv for stage 4): **A**. Take `autowarefoundation/spconv_cpp` up as its own project depending on `spconv` and `cumm`; add it to `depends_on` only when stage 4 starts.
- Q2 (bevdet): **B**. Screen `autowarefoundation/bevdet_vendor` as a project; its licence clearance is Jeff's decision when intake reaches it. bevdet stays `owed` here meanwhile.
- Q3 (where the CUDA-to-HIP compat mapping lives): **B** (ruled later the same day). Per-package HIP-only compat headers in autoware_universe, force-included on the HIP branch; no autoware_cuda change for it. This fits Q4 = iii: each package PR carries its own header.
- Q4 (delivery shape): **iii**, one upstream PR per package, following upstream's norm.
- Q5 (Agnocast variant): **A**. Default build only; the Agnocast variant is scoped out because it has no GPU code (same ruling as cuda_blackboard).

## Porter, stage 1 (2026-11-23, porter agent, linux-gfx942 fleet job; AMD Instinct MI300X, HIP_VISIBLE_DEVICES=3 pinned by the dispatcher)

Stage 1 only, as Jeff dispatched it: the three pure-CUDA packages. Every stage 2-4 surface entry stays `owed`; no TensorRT consumer was touched. Fork `moat-port` = upstream `6cea1ac` + 5 commits, head **`9574fe17a463fa3384bfa0aa0f715923deb9787f`**, pushed. Built and tested at that tree.

### Open for a person (nothing below was decided by the porter)

1. **Fork default branch.** `moat-port` now exists on AMD-Ecosystem/autoware_universe; making it the fork's GitHub default branch (the standing practice for MOAT forks) is a repository-settings change a person makes. The recorded `fork_default_branch` stays `main`.
2. **DCO sign-off.** Upstream requires DCO (`Signed-off-by`). The fork commits carry none, matching the autoware_cuda port. Whether the per-package upstream PRs (Q4 = iii) add sign-off, and under whose name, is Jeff's call at PR time; adding it then means new commits or a person-made rewrite.
3. **CUDA compile gate owed.** This host has no nvcc. The CUDA branches are unchanged by reading (the only CUDA-visible edits: shuffle `width = WARP_SIZE`, identical on a 32-thread warp; `[[nodiscard]]` moved before `__device__`; source lists moved into variables; `if(NOT ${CUDA_FOUND})` -> `if(NOT CUDA_FOUND)`), but the rule is a real nvcc compile on the mi355 host before this is brought to Jeff.
4. **libhipcxx requirement.** The pointcloud preprocessor's libcu++ use (`cuda::std::optional` in device code, `cuda::proclaim_return_type`) is served by libhipcxx, present in the TheRock ROCm 10.2 SDK (`include/hipccl`, `lib/cmake/libhipcxx`) but not in the ROCm 10.1 pip SDK the planner checked. The package's HIP branch requires it (configure warns and skips the package without it, or fails under `AUTOWARE_CUDA_USE_HIP=ON`). A `std::` shim was tried and rejected: libstdc++'s `std::optional::value()` calls a host-only throw helper, which hip-clang refuses in device code. Reviewer: confirm this minimum is acceptable, and the wave32 validator needs an SDK with libhipcxx.

### Dependency status as the selector reported it

`moatlib.py deps`: `autoware_universe: depends_on=['autoware_cuda', 'cuda_blackboard'] -> READY (deps complete)`. Built from the forks: `autoware_cuda_utils` at `992d7034b5396900593126e8f19a1982ae7bc682` (configure: `cuda is not found, building autoware_cuda_utils with HIP 7.17.26434`; `autoware_tensorrt_common` COLCON_IGNOREd), `cuda_blackboard` at `moat-port` tip `9e0fb865cd2e38dcc0db5e0e55497f40fb71f733` (configure: `cuda was not found, building cuda_blackboard with HIP 7.17.26434`).

### What changed on the fork (one commit set per package, per Q4 = iii; each package carries its own compat header, per Q3 = B)

- `5fb1c77` `fix(autoware_cuda_pointcloud_preprocessor): put [[nodiscard]] first` -- shared fix, no prefix: `__device__ [[nodiscard]] inline` is rejected by clang ("an attribute list cannot appear here"); nvcc takes both orders.
- `175821e` `[ROCm] Build autoware_cuda_pointcloud_preprocessor with HIP` -- CMake HIP branch (`AUTOWARE_CUDA_USE_HIP` option; skips `find_package(CUDA)` when ON; `find_package(hip/hipcub/libhipcxx)`; `enable_language(HIP)`); `hip/include/cub/{cub.cuh,device/device_radix_sort.cuh,device/device_run_length_encode.cuh}` -> hipCUB with `namespace cub = hipcub`; `hip/include/cuda_pointcloud_preprocessor_hip_compat.hpp` force-included (`$<$<COMPILE_LANGUAGE:HIP>:-include;...>`) with the runtime-name map, `<cuda/std/cmath>` and `<cuda/std/functional>` (CCCL pulls them in transitively on CUDA; the sources use `cuda::std::abs` on floats and `cuda::std::not_equal_to` without including them), and `namespace thrust { namespace cuda = ::thrust::hip; }` for the four `thrust::cuda::par_nosync` sites (sources unchanged). `cudaMemcpyToSymbolAsync` needs no `HIP_SYMBOL`: HIP 7.17 has the `const T&` template overload. All package sources (node `.cpp` and tests too) compile as HIP, because libhipcxx headers do not compile under g++ (`'__host__' does not name a type`) and the installed outlier-filter header exposes `cuda::std::optional` in member signatures. The lib links `autoware_cuda_utils::autoware_cuda_utils` (cuda_runtime.h shim, rocThrust includes, `hip::host`) and `libhipcxx::libhipcxx`; hipCUB comes in as include directories only (no `hip::device`, cuda_blackboard lesson). README section.
- `60bb32c` `[ROCm] Keep ground segmentation warp ops within 32-thread groups` -- the plan's fix: every `__shfl*_sync` gets `width = WARP_SIZE` (13 sites); the two ballots go through a `warpBallot` helper that on HIP shifts `__ballot_sync` right by `__lane_id() & ~(WARP_SIZE - 1)`; on HIP `FULL_MASK` is `0xFFFFFFFFull << (__lane_id() & ~(WARP_SIZE - 1))`, the calling group's 32 lanes (a full 64-bit mask would trap in a debug build when the two groups of a wavefront diverge, `__hip_check_mask`). Correct on wave32 too (offset 0). `WARP_SIZE` stays the logical group size 32.
- `caae48b` `[ROCm] Build autoware_ground_segmentation_cuda with HIP` -- same CMake pattern; `hip/include/cub/cub.cuh`, `hip/include/cuda_ground_segmentation_hip_compat.hpp`; node source compiled as HIP. README section.
- `9574fe1` `[ROCm] Build autoware_probabilistic_occupancy_grid_map with HIP` -- HIP branch builds `<pkg>_cuda` from the 5 `.cu` with `-fgpu-rdc` (compile and link, link with `--hip-link --offload-arch=<CMAKE_HIP_ARCHITECTURES>`): `occupancy_grid_map_{fixed,projective}_kernel.cu` call `raytrace`/`setCellValue` defined in `utils_kernel.cu` (why the CUDA build sets `CUDA_SEPARABLE_COMPILATION`). All package sources compile as HIP with `hip/include/probabilistic_occupancy_grid_map_hip_compat.hpp` force-included. `autoware_package()` turns on `CMAKE_COMPILE_WARNING_AS_ERROR`, which nvcc-built `.cu` never saw: the HIP kernel target sets `COMPILE_WARNING_AS_ERROR OFF` (sign-compare/unused warnings in upstream kernels), and HIP sources get `-Wno-error=unused-value` (`hipError_t` is `[[nodiscard]]`; upstream ignores some results deliberately). The CPU-only fallback (no CUDA, no HIP) is unchanged. README section.

`python3 utils/jargon.py --port autoware_universe`: clean. clang-format 23.1.1 (the repository's pre-commit version) applied to new and edited C++ files.

### Environment (job directory only; nothing shared on the host was modified)

- ROCm: TheRock ROCm 10.2.0 wheels in `$FLEET_VENV` (`$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx942]==10.2.0'`, `rocm-sdk init`), HIP 7.17.26434, AMD clang 24.0.0git. gcc 13.3, CMake 3.31.6, Python 3.11.17.
- A helper agent built the dependency closure; its full report (every repo, commit, flag and timing) was written to `<job>/logs/env_report.md`. Summary:
  - ROS 2 Jazzy from source, merge-install underlay (198 packages; cuda_blackboard recipe plus tier4 glog; iceoryx COLCON_IGNORE; Fast-DDS asio/tinyxml2 submodules; `-DTRACETOOLS_DISABLED=ON -DCV_BRIDGE_DISABLE_PYTHON=ON -DENABLE_SHM=OFF`).
  - System libraries into `<job>/deps/prefix`: Boost 1.83 (compiled libs), Eigen 3.4.0, lz4 1.9.4, FLANN 1.9.2, OpenCV 4.6.0 (core imgproc imgcodecs highgui photo calib3d features2d flann), PCL 1.14.1 (no VTK/OpenNI/realsense/pcap/qhull, no -march=native), GMP 6.3.0, MPFR 4.2.1, CGAL 5.6.1, fmt 9.1.0, Sophus 1.22.10, GeographicLib 2.3, pugixml 1.14, range-v3 0.12.0, tl-expected 1.1.0, tinyxml2 10.0.0, GraphicsMagick 1.3.43.
  - Overlay `<job>/aw_ws` (74 packages). **Autoware repos are not at the autoware.repos tags**: universe main (6cea1ac) needs newer autoware_core APIs (`autoware::point_types::is_data_convertible_to`, autoware_core c3ebc08d, in no tag), so autoware_core `15408eb6`, autoware_utils `055603da`, autoware_internal_msgs `fe5ab82d`, autoware_adapi_msgs `35a7aeb9`, managed_transform_buffer `6c9a65b5`, tier4_autoware_msgs (tier4/universe) `efa41293` are each the last commit before the universe tip's time; autoware_msgs 1.13.0, autoware_cmake 1.4.0, autoware_lanelet2_extension 1.3.0, tier4 pointcloud_to_laserscan `d969ec69` stay on their pins. Third party (Jazzy branches): grid_map `d9614992`, navigation2 `c7046550`, perception_pcl `c5e7e72d`, pcl_msgs `8a925a7c`, diagnostics `20667d1d`, angles `a96224f9`, filters `42c04007`, bond_core `8f024dde`, Lanelet2 1.2.3, mrt_cmake_modules 1.0.11, point_cloud_msg_wrapper `5eabe4cc`, geographic_info `f70b81a4`. Agnocast not cloned (Q5 = A).
  - `env.sh` sets `CPATH`/`LIBRARY_PATH` to `deps/prefix` (autoware_utils_geometry relies on Boost in /usr/include; polygon_remover links bare `gmp`).
- **Environment defect, not the port:** the job-built `libdistortion_corrector_core.so` (autoware_pointcloud_preprocessor) uses `fmt::v9` symbols without a `NEEDED` entry for libfmt, so linking an executable against it fails under ld.lld's `--no-allow-shlib-undefined` (the HIP link driver uses lld). Workaround for this environment only: `-DCMAKE_EXE_LINKER_FLAGS="-Wl,--no-as-needed -L<job>/deps/prefix/lib -lfmt -Wl,--as-needed"` on the stage-1 builds. A validator reusing this recipe needs the same (or an Ubuntu-packaged fmt/spdlog closure).
- The `cppcheck` lint test fails because the cppcheck binary is not installed in this environment; copyright, cpplint and lint_cmake pass on all three packages.

### Build

```
source <job>/env.sh
colcon --log-base log build --base-paths src --build-base build --install-base install \
  --packages-select autoware_cuda_pointcloud_preprocessor autoware_ground_segmentation_cuda autoware_probabilistic_occupancy_grid_map \
  --cmake-args -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$ROCM_SDK;<job>/deps/prefix" -DCMAKE_HIP_ARCHITECTURES=gfx942 \
  -DAUTOWARE_CUDA_USE_HIP=ON -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DBUILD_TESTING=ON "<fmt workaround above>"
```
`src/` holds symlinks to the three fork packages. rc 0. Configure logs: `cuda was not found, building autoware_cuda_pointcloud_preprocessor with HIP 7.17.26434`, `... autoware_ground_segmentation_cuda with HIP 7.17.26434`, `... autoware_probabilistic_occupancy_grid_map with HIP 7.17.26434`. Remaining warnings are upstream's (unused private fields, sign-compare, `-Wreorder-ctor`) plus HIP's `[[nodiscard]]` on ignored `hipError_t`.

Errors met on the way, each fixed in the commits above: the `[[nodiscard]]` order (3 sites); `cuda::std::abs` ambiguous and `::cuda::std::not_equal_to` undeclared (transitive CCCL includes); 64-bit mask static_assert in ground segmentation (fixed by the group mask); `-Werror` from `CMAKE_COMPILE_WARNING_AS_ERROR` on the occupancy-grid kernels and on ignored `hipError_t` results.

### Tests (all under `ulimit -c 0`, with `timeout`, HIP_VISIBLE_DEVICES=3)

- **autoware_cuda_pointcloud_preprocessor:** `colcon test --packages-select autoware_cuda_pointcloud_preprocessor --ctest-args -R test_cuda --repeat until-fail:20`: test_cuda_combine_cloud_handler 8/8 and test_cuda_pointcloud_preprocessor 20/20 (12 device + 8 CPU), each 20 times: 40 `[  PASSED  ]` blocks, 0 failed, 0 skipped. `AMD_LOG_LEVEL=3 ./test_cuda_pointcloud_preprocessor`: `Gfx Major/Minor/Stepping: 9/4/2`, `Device ID: 0x74a1`, 1070 `hipLaunchKernel`. The noise, outlier and downsample filter nodes have no upstream test; they compile and link (validator: run them in the example launches).
- **autoware_ground_segmentation_cuda (no upstream tests):** harness kept in `projects/autoware_universe/harness/ground_segmentation/` (`harness.cpp`, `CMakeLists.txt`, `make_naive.sh`). It builds a synthetic scene (seeded `std::mt19937`, 163,196 points over all 361 one-degree sectors; terrain by `sector % 4`: flat, climbing 0.07, descending 0.03, flat-then-ramp, so the two sectors sharing a 64-wide wavefront always differ; obstacles 0.7-1.5 m above ground; empty-cell gaps in every 7th sector for DISCONTINUOUS/BREAK modes; sparse far cells; points kept clear of sector and cell boundaries), runs `CudaScanGroundSegmentationFilter::classifyPointCloud` from the installed `libcuda_ground_segmentation_lib.so`, and compares every point's ground/non-ground label with a sequential CPU replica of the same algorithm (box filter, polar cells, per-sector queue and slope fit, the four segmentation modes, recheck).
  - Fixed kernel, seeds 7 / 11 / 23: **0 label differences**, 0 missing, 20 runs identical to run 0, each. Label hashes (FNV-1a over per-input-point labels, input order; for the wave32 validator to match): seed 7 `04516cba11e18f95`, seed 11 `7cd4bb48f4483e7f`, seed 23 `957f6d786c501316`. Seed 7: 150,516 ground, 4,848 non-ground, 7,832 removed by the box filter (climbing sectors exceed `max_z`).
  - Naive wave64 variant (`make_naive.sh`: shuffles without width, ballot truncated to 32 bits, full 64-bit mask), same scenes: ~66,900 label differences each, **all in the 180 odd-numbered sectors** (the upper group of each wavefront), ground reference handed across sectors exactly as plan.md predicted. Seed 7 naive hash `53c7d5f9646c3315`. This shows the scene detects the fault.
  - The recheck "keep the last ground point" branch (`32 - __ffs(backup_res)`) is never reached with a positive `non_ground_height_threshold` (the lowest ground point can never exceed min + threshold); the CPU replica prints if it ever is, and it did not. Reviewer note: that expression is not "the last thread with a ground point" (`32 - __ffs` gives 31 when lane 0 voted); upstream, unreachable, left alone.
  - Not guarded (planner note confirmed by reading): `computeCellId` does not bound `point_cell_id`; the box filter does not apply `max_radius`, so a point beyond `max_num_cells_per_sector * cell_divider_size_m` that passes the box writes out of bounds. Not reproduced (the harness keeps radii within range); upstream behaviour, for the reviewer.
- **autoware_probabilistic_occupancy_grid_map:** upstream tests are commented out (#7724). Built out of tree from the fork's own test sources against the installed package (`projects/autoware_universe/harness/occupancy_grid_map/`, no fork edit): `colcon test --packages-select ogm_tests --ctest-args --repeat until-fail:20`: test_utils 1/1, costmap_unit_tests 2/2, fusion_policy_unit_tests 2/2, test_pointcloud_based_method.py (3 tests, GPU node) and test_synchronized_grid_map_fusion_node.py (2 tests), each 20 times, "100% tests passed, 0 tests failed out of 5". Geometry probe `test_ogm_geometry.py` (a wall of points 10.1 m ahead, 5 frames, pointcloud-based node on the GPU): cells 2-9 m ahead = 1 (free), wall cells = 99, cells 12-20 m behind the wall = 50 and cells to the side = 50 (unknown): pass. No CPU path is left for the pointcloud-based maps in this upstream version, so the plan's GPU-vs-CPU comparison is replaced by this by-construction check.

### Surface

All 23 stage-1 components `covered` with evidence; `feature:agnocast` moved to `scoped_out` citing ruling Q5 = A; `library:autoware_tensorrt_bevdet` stays `owed` with the reason updated to ruling Q2 = B; every stage 2-4 entry unchanged under `owed`.

### For the validators

- wave64 (this platform) and wave32 gates. Rebuild with the recipe above (libhipcxx needed). Run the preprocessor gtests 20x, the ground-segmentation harness (`./gs_fixed 20 <seed>` for seeds 7, 11, 23; the wave32 label hashes must equal the ones above), the out-of-tree occupancy-grid tests and the geometry probe, and the example launches for every node (the noise/outlier/downsample filters have no upstream test).

## Lesson for cuda-to-rocm: libhipcxx headers need a HIP compiler

Promoted to cuda-to-rocm/references/libraries.md in 9d8549ee.

For `references/libraries.md`. libcu++ (`cuda::std::optional`, `cuda::proclaim_return_type`, `<cuda/functional>`) maps to libhipcxx, which recent ROCm SDKs ship under `include/hipccl` (`find_package(libhipcxx)`, target `libhipcxx::libhipcxx`; it provides the `cuda/std/...` spellings). Unlike libcu++ under g++, its headers do not compile with a plain host compiler (`'__host__' does not name a type`), so a host `.cpp` that includes a header exposing `cuda::std` types must be compiled as HIP too, or the ABI of those types would differ between translation units. A `namespace cuda::std = ::std` shim is not a substitute in device code: libstdc++'s `std::optional::value()` calls a host-only throw helper that hip-clang rejects. Also include `<cuda/std/cmath>` / `<cuda/std/functional>` explicitly in a compat header when the sources rely on CCCL including them transitively (`cuda::std::abs(float)` is otherwise ambiguous).

## Lesson for cuda-to-rocm: CMAKE_COMPILE_WARNING_AS_ERROR outranks -Wno-error

Promoted to cuda-to-rocm/references/build-cmake-link.md in 9d8549ee.

For `references/build-cmake-link.md`. A project that sets `CMAKE_COMPILE_WARNING_AS_ERROR` (Autoware's `autoware_package()` does on CMake >= 3.24) gets `-Werror` appended after every target compile option, so `target_compile_options(t PRIVATE -Wno-error)` has no effect. When `.cu` sources move from nvcc (which never saw the flag through `CUDA_NVCC_FLAGS`) to the HIP language, upstream kernel warnings become errors; set the target property `COMPILE_WARNING_AS_ERROR OFF` on the HIP kernel target instead.

## Review 2026-11-23 (reviewer, linux-gfx942 fleet job; stage 1, fork `moat-port` at 9574fe1)

Scope: `git diff 6cea1ac...9574fe1` (5 commits, 16 files), pr-review skill, every claim below re-checked against the code and the ROCm 10.2 (HIP 7.17.26434) headers. Later-stage surface entries `owed` by design (rulings Q1-Q5), not reviewed.

Verdict: **pass, no findings.** What was checked, so a later round does not redo it:

- Ground segmentation warp change (`cuda_common.hpp:35-41`, `cuda_scan_ground_segmentation_filter.cu:273-283` and the 13 shuffle sites). A group is 32 consecutive threads (`sector_id = index / 32`, block 256 or `num_sectors*32` if smaller, so groups never straddle a wavefront and `sector_stride` is even): on wave64, groups 2k and 2k+1 share a wavefront at lane offsets 0 and 32. HIP `__shfl(v, src, w)` indexes `(src & (w-1)) + (self & ~(w-1))` and `__shfl_down` clamps at `(self & (w-1)) + delta >= w` (`amd_warp_functions.h:152-158, 400-402`), so width 32 keeps every shuffle inside the group; the source lanes are always active because each group is converged at these points (the same precondition upstream's FULL_MASK already relies on on CUDA). `__ballot_sync` returns `__ballot(p) & mask` (`amd_warp_sync_functions.h:187-194`), so with the group mask and the shift by `__lane_id() & ~31` the helper yields bit i for group thread i; `__ffs(backup_res)` and `== 0` tests then see exactly the CUDA 32-bit value. `__hip_check_mask` (debug only) waterfalls over distinct masks and asserts each equals the active lanes with that mask, which the per-group mask satisfies even when the two groups diverge (different cell counts, `continue` on empty cells) and which a 64-bit all-ones mask would not. wave32: `__lane_id()` < 32, offset 0, mask `0xFFFFFFFF` as 64-bit, ballot upper half zero: identical to the CUDA semantics. CUDA: the width argument is 32 = warpSize (the default), `FULL_MASK` and `warpBallot` take the unchanged `#else` path, so code generation is unchanged. `__syncwarp()` on HIP is a wavefront fence plus `wave_barrier` (no hardware barrier), so it cannot hang when the other group is elsewhere.
- Porter's synthetic test exercises the shared wavefront: `harness/ground_segmentation/harness.cpp` uses 361 one-degree sectors with terrain chosen by `sector % 4`, so sectors 2k and 2k+1 (the two groups of one wave64) always need different ground references; recheck is on (`recheck_start_distance` 20 m). The naive build (`make_naive.sh` strips the width and shift; CMake defines `FULL_MASK` all-ones) fails only in odd sectors, which is the upper-group signature. It links the installed library, not a copy.
- Force-included compat headers: in all three packages the `-include` sits in `add_compile_options("$<$<COMPILE_LANGUAGE:HIP>:...>")` inside `if(USE_HIP)`, and `hip/include` (with the `cub/*.cuh` stand-ins) is on the include path only in that branch; `USE_HIP` is set only when CUDA was not found or was skipped by `AUTOWARE_CUDA_USE_HIP`. `ament_auto_package` installs `include/` only, so `hip/` never reaches a consumer. A CUDA build cannot see them. The only installed-header change (`cuda_common.hpp`) is behind `__HIP_PLATFORM_AMD__`. Repeated `namespace cub = hipcub;` aliases are legal redeclarations.
- Occupancy grid `-fgpu-rdc`: required, `occupancy_grid_map_{fixed,projective}_kernel.cu` call non-inline `__device__` `raytrace`/`setCellValue` defined in `utils_kernel.cu:77,173`; mirrors upstream's `CUDA_SEPARABLE_COMPILATION ON`; the five `.cu` all get `-fgpu-rdc` and the device link happens inside `<pkg>_cuda` (the only target that launches kernels), with `--offload-arch` taken from `CMAKE_HIP_ARCHITECTURES` (always set after `enable_language(HIP)`).
- Relaxed `-Werror`: checked with CMake 3.31 that `CMAKE_COMPILE_WARNING_AS_ERROR` appends `-Werror` after target options (`CXX_FLAGS = -Wall -Wno-error -Werror`), and with AMD clang 24 that a discarded `[[nodiscard]]` enum is `-Wunused-value`. FindCUDA's `cuda_add_library` never passed `-Werror` to nvcc, so `COMPILE_WARNING_AS_ERROR OFF` on the HIP kernel target and `-Wno-error=unused-value` (HIP sources only; `cudaError_t` is not nodiscard on CUDA) restore CUDA parity and touch no CUDA flag.
- libhipcxx minimum (porter's question 4): acceptable. The HIP branch skips the package with the same warning as a CUDA-less host when libhipcxx is missing; TheRock ROCm 10.2 ships it (`include/hipccl`, `lib/cmake/libhipcxx`); g++ indeed rejects its headers (`__cccl/assert.h`), so compiling the node sources as HIP is needed. The wave32 validator needs an SDK with libhipcxx.
- Commits: titles <= 72, `[ROCm]` on the four ROCm commits and not on the shared `[[nodiscard]]` fix, AI disclosure, Test Plans, no trailer; `jargon.py --port`: clean.
- Lessons: both verified as stated (libhipcxx under g++ fails; `-Wno-error` loses to the appended `-Werror`). For the promoter: say that the specific form `-Wno-error=<group>` still works after the appended `-Werror` (this port relies on it), so the lesson is not read as "no per-warning relaxation is possible".

Not the port's to fix (upstream behaviour, unchanged on every backend, porter already noted): `computeCellId` unbounded cell id beyond `max_radius`; the unreachable `32 - __ffs(backup_res)` recheck branch.

Owed elsewhere: the CUDA compile check. This host has no nvcc; the real nvcc compile of the three packages runs on the mi355 fleet host before the port is brought to Jeff.

## CUDA no-regression compile check (2026-11-23, mi355 fleet job, real nvcc 12.8.93; no GPU used)

Requested by Jeff Daily; closes the "CUDA compile gate owed" item above. Compile and link only, nothing run: CUDA run-time behaviour is `cuda-not-validated`.

**Result: pass, no CUDA regression.** All three stage-1 packages configure on their CUDA branch (`CUDA_VERSION=12.8`, `AUTOWARE_CUDA_USE_HIP=OFF` at the head), compile and link with nvcc at both fork head `9574fe1` and upstream `6cea1ac`, rc 0 each: autoware_cuda_pointcloud_preprocessor (8 `.cu`, plus both gtest executables), autoware_ground_segmentation_cuda (1 `.cu`), autoware_probabilistic_occupancy_grid_map (5 `.cu`; `CUDA_SEPARABLE_COMPILATION` path). No configure message about HIP or skipping a package.

What nvcc and the host compiler see is the same at both commits. Every artifact below was diffed with the workspace and source paths normalized:
- nvcc invocations: the FindCUDA per-object scripts (`*.cu.o.Release.cmake`, 14 files, 4410 lines) are identical: same `CUDA_NVCC_FLAGS` (`--expt-relaxed-constexpr -diag-suppress 20012`, `--extended-lambda` on the preprocessor, `-gencode` sm_75/86/87/89/101/120 plus compute_120 PTX), same include dirs, defines and host flags (`-fno-lto -fPIC -O3 -DNDEBUG`). The occurrence count of `hip` in them is 0.
- Host `.cpp` compile commands (`compile_commands.json`, 33 files) and link lines (`link.txt`, 23 targets): identical. Object lists identical.
- Warnings: identical sets (117 compiler warnings at each commit, all upstream code: nvcc #940-D missing return in `cuda_polar_voxel_{noise,outlier}_filter.hpp`, #550-D `valid_count` unused, #68-D/#191-D in point_cloud_msg_wrapper, g++ `-Wreturn-type` on the same two headers; plus CMake dev warnings, whose only difference is CMakeLists line numbers). Neither `[[nodiscard]]` order draws an nvcc diagnostic.
- Device code: `cuobjdump -sass` (nvdisasm 12.8.90) and `cuobjdump -ptx` of all 14 `.cu.o`, after normalizing nvcc's path-derived `_INTERNAL_<hash>` / `_GLOBAL__N__<hash>` module names: **byte-identical** for every object, every arch (e.g. ground segmentation 90 SASS functions / 46,529 lines, polar voxel outlier filter 240 / 401,807).

So for the shared-source edits: the `[[nodiscard]]`-first order, `width = WARP_SIZE` on the 13 shuffles (the default width on a 32-thread warp), and `warpBallot` / `FULL_MASK` (the HIP code sits behind `__HIP_PLATFORM_AMD__`) leave the generated device code unchanged. Moving the source lists into variables and `if(NOT CUDA_FOUND)` leave the CUDA target sources, flags and link lines unchanged.

Dependencies, all built for CUDA inside the job directory: `autoware_cuda_utils` + `autoware_cuda_dependency_meta` from AMD-Ecosystem/autoware_cuda `992d7034b5396900593126e8f19a1982ae7bc682` (CUDA branch: `CCCL::CCCL`, `CUDA::cudart`), cuda_blackboard `9e0fb865cd2e38dcc0db5e0e55497f40fb71f733` (CUDA, static cudart), negotiated `eac198b5` (cuda_blackboard's `build_depends.repos` pin), autoware_point_types and autoware_agnocast_wrapper from autoware_core `15408eb6` (the released 1.9.0 debs are too old for universe main: no `PointXYZIRCT`; duplicate `FilterBase` instantiation), managed_transform_buffer `6c9a65b`, tier4_debug_msgs (tier4_autoware_msgs `efa4129`), autoware_pointcloud_preprocessor and autoware_pcl_extensions from upstream `6cea1ac`. These are the porter's commits where the porter recorded one.

Environment (job directory only, nothing on the host changed): ROS 2 Jazzy plus PCL/OpenCV/nav2_costmap_2d/grid_map/the released autoware debs, 689 debs fetched with a private `APT_CONFIG` (packages.ros.org noble snapshot 2026-11-05, Ubuntu noble) and unpacked with `dpkg-deb -x` into `<job>/root`, then relocated (see the moat-porting lesson below). colcon 0.21 driven by `/usr/bin/python3` (the ROS debs target Python 3.12), `$FLEET_VENV/bin` first on PATH, CMake 3.31.6, gcc 13.3, nvcc `/usr/local/cuda` 12.8.93. Build, per workspace (`ws_up` = `6cea1ac`, `ws_head` = `9574fe1`, three package symlinks each, `ws_deps` underlay):
```
colcon build --merge-install --base-paths src --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DPython3_EXECUTABLE=/usr/bin/python3
```
About 2 min per workspace at `-j21`. Not checked: anything at run time, the lint tests (not run), and other CUDA versions or host compilers.

## Lesson for moat-porting: ROS 2 from debs on a fleet host with no root

Promoted to moat-porting/SKILL.md in 9d8549ee.

The fleet container blocks mounts in user namespaces (`unshare -Urm` then `mount` gives "cannot mount read-only"), so overlaying debs onto `/usr` and `/opt` is out. What works: a private apt (`APT_CONFIG` with `Dir::State::Lists`/`Dir::Cache` in the job dir, `Dir::State::status "/var/lib/dpkg/status"` so only missing packages download, `Debug::NoLocking`, ROS key passed with `signed-by`), `apt-get install --download-only`, `dpkg-deb -x` each deb into `<job>/root`, then repair: (1) rewrite `/opt/ros/jazzy` to the job path in the text files; (2) rewrite `/usr/...` paths that exist only in the job tree; (3) in CMakePackageConfigHelpers configs, where the `_realOrig` path was rewritten, also rewrite the `set(PACKAGE_PREFIX_DIR "/usr")` that follows, and in Qt5 configs the `"/usr/lib/x86_64-linux-gnu/../../"` prefix; (4) point dangling `.so` dev symlinks at the host's runtime libraries; (5) symlink in host entries missing from the job tree's `lib/x86_64-linux-gnu`, `share` and `include` (dev packages such as Qt need their host runtime libraries beside them), **but not** the host's top-level `include/*.h` or the `c++`/`sys`/`linux`/`asm-generic` directories: FindCUDA turns every include dir into `-I`, so a mirrored `math.h` lands ahead of libstdc++'s wrapper and CCCL's `<cmath>` fails ("the global scope has no fpclassify"); do not set `CPATH` to it either; (6) delete any released package that the build replaces from source when its headers are unscoped (autoware_point_types), so the stale copy cannot shadow the new one. Also: colcon hangs (pipe write blocked, 0 CPU) with `CMAKE_VERBOSE_MAKEFILE=ON` on these packages, because one output line exceeds asyncio's 64 KiB reader limit. Take nvcc command lines from FindCUDA's `*.cu.o.<config>.cmake` scripts instead. The CUDA install on the mi355 host has no `nvdisasm`; `apt-get download cuda-nvdisasm-12-8` into the job dir and set `NVDISASM_PATH` for `cuobjdump -sass`.
## Validation 2026-11-23 (validator, linux-gfx942 fleet job; AMD Instinct MI300X gfx942, HIP_VISIBLE_DEVICES=3 pinned by the dispatcher; fork `moat-port` at 9574fe1)

Verdict: **validation-failed** (plain, a GPU run failed). `cuda_voxel_grid_downsample_filter_node` aborts on its first point cloud. Everything else passes. Fixing it needs one shared line (below), verified here in a scratch copy. Correction to my review above: I accepted the porter's note that `cudaMemcpyToSymbolAsync` maps directly (it compiles), but a compile proves nothing about the copy kind. This was a runtime fault the review should have asked to see exercised.

### Failure for the porter

- `sensing/autoware_cuda_pointcloud_preprocessor/src/cuda_downsample_filter/cuda_voxel_grid_downsample_filter.cu:395-396`: `cudaMemcpyToSymbolAsync(voxel_info_dev, &voxel_info_, sizeof(VoxelInfo), 0, cudaMemcpyDefault, stream_)` returns `hipErrorInvalidMemcpyDirection (21)` on HIP 7.17.26434, so `CHECK_CUDA_ERROR` throws and the node aborts (`terminate called after throwing an instance of 'std::runtime_error' what(): hipErrorInvalidMemcpyDirection (21)@.../cuda_voxel_grid_downsample_filter.cu#L396`). This is the only `MemcpyToSymbol` call with `Default` in stage 1 (the other `__constant__`, `undistort_kernels.cu:30`, is never copied to).
- Minimal reproducer (`agent_space/sym_repro/sym.hip`, hipcc `--offload-arch=gfx942`): `hipMemcpyToSymbol` and `hipMemcpyToSymbolAsync` with `hipMemcpyDefault` both return `hipErrorInvalidMemcpyDirection`; with `hipMemcpyHostToDevice` both succeed and a kernel reads the value. CUDA documents `cudaMemcpyDefault` as accepted (and recommended) for `cudaMemcpyToSymbol[Async]`, so this is a HIP divergence: registered as `hip-memcpytosymbol-default-kind` (rocm-bug-report, not filed).
- Fix, verified: change the kind to `cudaMemcpyHostToDevice` (the source is the host member `voxel_info_`, so CUDA behaviour is identical; a shared one-line change, no `#ifdef`, and it should not be done by remapping `cudaMemcpyDefault` in the compat header). Built in a scratch copy outside the fork clone (`<job>/fixcheck`, `sed -i '396s/cudaMemcpyDefault/cudaMemcpyHostToDevice/'`), the node then downsamples correctly on the GPU (probe below: 4096/4096 voxels, max centroid error 1.7e-6). Nothing was pushed or committed to the fork; the fork clone is clean at 9574fe1.

### Environment (all inside the job directory)

- TheRock ROCm 10.2.0 into `$FLEET_VENV` (`$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx942]==10.2.0'`, `rocm-sdk init`): HIP 7.17.26434, AMD clang 24.0.0git, libhipcxx, hipCUB, rocThrust. No system ROCm used.
- Dependency closure rebuilt from scratch per the porter's environment report (sources copied from the porter's job, its build products not reused): 17 system libraries into `<job>/deps/prefix` (430 s), ROS 2 Jazzy underlay 198 packages (228 s), overlay 74 packages (353 s), all rc 0. Deviations: Boost, OpenCV, GMP, MPFR, GraphicsMagick re-extracted from the tarballs (the copies had in-source build output); OpenCV also with apps/Java/VTK off; colcon `--parallel-workers 8`, `MAKEFLAGS=-j8` (64 = MAX_JOBS).
- GPU dependencies, fresh clones: AMD-Ecosystem/autoware_cuda at `992d7034b5396900593126e8f19a1982ae7bc682` (autoware_tensorrt_common COLCON_IGNOREd; `-- cuda is not found, building autoware_cuda_utils with HIP 7.17.26434`), AMD-Ecosystem/cuda_blackboard at `9e0fb865cd2e38dcc0db5e0e55497f40fb71f733` (`-- cuda was not found, building cuda_blackboard with HIP 7.17.26434`).
- Same fmt link workaround as the porter (`-DCMAKE_EXE_LINKER_FLAGS="-Wl,--no-as-needed -L<job>/deps/prefix/lib -lfmt -Wl,--as-needed"`), needed only for the environment.

### Build (rc 0, 1 min 39 s)

```
colcon --log-base log build --parallel-workers 3 --base-paths src --build-base build --install-base install \
  --packages-select autoware_cuda_pointcloud_preprocessor autoware_ground_segmentation_cuda autoware_probabilistic_occupancy_grid_map \
  --cmake-args -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$ROCM_SDK;<job>/deps/prefix" -DCMAKE_HIP_ARCHITECTURES=gfx942 \
  -DAUTOWARE_CUDA_USE_HIP=ON -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DBUILD_TESTING=ON "<fmt workaround>"
```
All three configure with `cuda was not found, building <pkg> with HIP 7.17.26434`.

### Tests (all under `ulimit -c 0` and `timeout`)

- **Preprocessor gtests**, `colcon test --packages-select autoware_cuda_pointcloud_preprocessor --ctest-args -R test_cuda --repeat until-fail:20`: test_cuda_combine_cloud_handler 8/8 and test_cuda_pointcloud_preprocessor 20/20, 20 times each (20 + 20 `[  PASSED  ]` blocks, 0 failed, 0 skipped). `AMD_LOG_LEVEL=3`: `Gfx Major/Minor/Stepping: 9/4/2, Device ID: 0x74a1`, 1070 `hipLaunchKernel`.
- **Preprocessor filter nodes without upstream tests** (probes in `agent_space/`, published as plain `PointCloud2` into the nodes' compatible subscriptions):
  - polar voxel outlier and noise filters, GPU node vs upstream's CPU node (`autoware_pointcloud_preprocessor` `polar_voxel_{outlier,noise}_filter_node`, same param file) on an 83,000-point PointXYZIRC scene (4 dense rings, 3,000 isolated points, mixed return types and intensities), seeds 3/11/29: noise filter identical point sets on all three (66,373 / 66,442 / 66,259 kept); outlier filter identical on seeds 3 and 11 (47,064 / 46,925), seed 29 same count 47,007 with one point swapped. Traced: point 60977 lies 3.8e-6 voxel units below the 60 m radial edge (r/0.5 = 119.9999962); the GPU's float (`sqrtf`, FMA-contracted) keeps it in voxel 119 with point 60747, the CPU node's rounding puts it in 120, leaving 60747 alone (count 1 < threshold 2). Re-sending just that pair reproduces it regardless of return type. Float-versus-double edge rounding is upstream's design (the CUDA kernel has the same float path and nvcc contracts FMAs by default), not a ROCm fault. Deterministic over 3 reruns.
  - voxel grid downsample: aborts at 9574fe1 (failure above). With the one-line fix: a 32x16x8 grid of 0.3x0.3x0.1 voxels, 6 points each, shuffled (24,576 points), gives 4096 outputs, one per voxel, max centroid error 1.7e-6 vs a CPU mean: pass. On a 40x25x8 grid (8000 voxels) it returns 27,548 points: an **upstream bug, not the port's**: `searchValidVoxel` passes `most_significant_bit_index = floor(log2(num_voxels))` as `end_bit` to `DeviceRadixSort::SortPairs`, where end_bit is exclusive (CUB and hipCUB alike), so the key's top bit is not sorted and equal voxels split into several runs. A CPU model of a stable sort on the low 12 bits predicts exactly 27,548 runs. Any grid whose voxel count is not a power of two is affected, on CUDA too. Registered as `cuda-voxel-downsample-radix-end-bit` (other; reporting it upstream is a person's call).
- **Ground segmentation reference comparison** (`harness/ground_segmentation`, built against the installed library): `./gs_fixed 20 <seed>`: seeds 7 / 11 / 23 each 0 label differences, 0 missing, 20 runs identical; label hashes `04516cba11e18f95`, `7cd4bb48f4483e7f`, `957f6d786c501316`, identical to the porter's. Naive variant (`gs_naive 3 7`): 66,910 mismatches, all in the 180 odd sectors, hash `53c7d5f9646c3315` (identical to the porter's). Extra check of the mask claim: the fork's kernel source compiled with HIP's debug mask check on (`-UNDEBUG -O1`, which enables `__hip_check_mask`): pass, same hash `04516cba11e18f95`; the same build with `FULL_MASK` forced to `0xFFFFFFFFFFFFFFFF`: `HSA_STATUS_ERROR_EXCEPTION` in `sectorProcessingKernel`, `hipErrorLaunchFailure (719)`. So the group mask is required for debug builds on wave64, as the porter said.
- **Occupancy grid** (upstream tests disabled, #7724; built out of tree from the fork's test sources, `harness/occupancy_grid_map`): `colcon test --packages-select ogm_tests --ctest-args --repeat until-fail:20`: test_utils, costmap_unit_tests, fusion_policy_unit_tests, test_pointcloud_based_method, test_synchronized_grid_map_fusion_node and the geometry probe test_ogm_geometry, 20 times each, "100% tests passed, 0 tests failed out of 6". `AMD_LOG_LEVEL=3` shows the `map_fixed::{prepareTensor,fillEmptySpace,fillObstacles,fillUnknownSpace}Kernel`, `applyBBFKernel` and `copyMapRegionKernel` launches on the MI300X (fillEmptySpace calls `raytrace` across the `-fgpu-rdc` link). The projective map, which no test covers, was run once with a scratch copy of the probe (`grid_map_type: OccupancyGridMapProjectiveBlindSpot`, `scan_origin_frame` 1.8 m above base_link): all five `map_projective::*` kernels run; wall cells 99, behind and side 50, free cells only up to 5.5 m. That matches a hand computation of upstream's formula (`obstacle_z = 0.5 - 1.8`, `dz = 3.1`, ratio -0.419, projected point at 5.86 m, on the sensor side), so the GPU result is upstream's algorithm. That the projection lands sensor-side looks like an upstream quirk. Not registered: it needs a person with the algorithm's intent.
- **Non-GPU tests**: full `colcon test` of the three packages: copyright, cpplint, lint_cmake pass; `cppcheck` fails (binary not installed in the environment) and `xmllint` does not run, the same environment gaps the porter saw; ground segmentation registers no tests.

### Gates

- CUDA compile check: not run on this host (no nvcc; Jeff's instruction puts it elsewhere). It was recorded at 9574fe1 by the nvcc 12.8 job (`## CUDA no-regression compile check` section, commit efd4791b, merged while this validation ran) and is owed again at the head that carries the downsample fix.
- `jargon.py --port autoware_universe`: clean. README ROCm sections present in all three packages. Fork clone clean at 9574fe1 (`git status --porcelain` empty).

## Lesson for cuda-to-rocm: hipMemcpyToSymbol rejects hipMemcpyDefault

Promoted to cuda-to-rocm/references/faults-memory-streams.md in 9d8549ee.

For `references/faults-memory-streams.md`. CUDA documents `cudaMemcpyDefault` as accepted (and recommended) for `cudaMemcpyToSymbol` and `cudaMemcpyToSymbolAsync`. HIP 7.17 (ROCm 10.2) returns `hipErrorInvalidMemcpyDirection` for `hipMemcpyDefault` on all three of `hipMemcpyToSymbol`, `hipMemcpyToSymbolAsync` and `hipMemcpyFromSymbol`. The explicit direction works (tested: `hipMemcpyHostToDevice` and `hipMemcpyDeviceToDevice` to a symbol, `hipMemcpyDeviceToHost` from one). The call compiles, so a port that only builds never sees it, and an error-check macro turns it into an abort at the first use. Grep the CUDA sources for `MemcpyToSymbol` with `Default` and change the kind at the call site to the real direction, which is behaviour-preserving on CUDA. Do not remap `cudaMemcpyDefault` in a compat header: other copies rely on it.

## Porter round 2 (2026-11-24, porter agent, linux-gfx942 fleet job; AMD Instinct MI300X, HIP_VISIBLE_DEVICES=3 pinned by the dispatcher)

Requested by Jeff Daily: fix the validator's downsample failure, then search all three stage-1 packages for every other call whose correctness is only checked at run time and run each node end to end on the GPU. Stage 1 only; every stage 2-4 surface entry stays `owed`. Fork `moat-port` = `9574fe1` + 3 commits, head **`fb4072979a73b23cf225e2bb3ecc52300d0be3b4`**, pushed. **This host has no nvcc: the CUDA compile check is owed again at fb40729** (mi355 host). By reading, the CUDA path changes only in `cudaMemcpyDefault` -> `cudaMemcpyHostToDevice` at one call site; the CMake edits are inside `if(USE_HIP)`.

### What changed on the fork

- `bb4cd9a` `fix(autoware_cuda_pointcloud_preprocessor): name the symbol copy kind` -- shared, no prefix: `cuda_voxel_grid_downsample_filter.cu:396` `cudaMemcpyDefault` -> `cudaMemcpyHostToDevice` (the source is always the host member `voxel_info_`, so CUDA does the same copy). Not done by remapping `cudaMemcpyDefault` in the compat header, as the validator advised.
- `41440f4` `[ROCm] Compile the concatenate node with the host compiler` -- **a second run-time fault, found by running the node**: `cuda_concatenate_and_time_sync_node` died on its first frame with `symbol lookup error: libcuda_pointcloud_preprocessor.so: undefined symbol: _ZN24managed_transform_buffer22ManagedTransformBuffer12getTransformIN13geometry_msgs3msg17TransformStamped_ISaIvEEEEENSt9enable_ifIXsr3stdE9is_same_vIT_S6_EESt8optionalIS6_EE4typeE...`. The node source instantiates `concatenate_and_time_sync_node.ipp` (autoware_pointcloud_preprocessor), which calls `managed_tf_buffer_->getTransform<geometry_msgs::msg::TransformStamped>(...)`, whose return type is `std::enable_if_t<std::is_same_v<T, ...>, ...>`. clang mangles the qualified variable template as `Xsr3stdE9is_same_v...`, GCC 13 as `X9is_same_v...` (raw `nm -D` of both above), so the HIP-compiled reference never binds to the g++-built managed_transform_buffer. It links (shared libraries may have undefined symbols) and fails only when the call is first bound. The concatenate node source uses no libcu++/Thrust types, so on the HIP branch it now compiles with the host compiler (`list(REMOVE_ITEM ...)` from the HIP source list), as it does under CUDA; it gets `__HIP_PLATFORM_AMD__` and the `cuda_runtime.h` shim through `autoware_cuda_utils`/`hip::host`, and cuda_blackboard's headers already switch on that macro, so no force-include is needed for it.
- `fb40729` `[ROCm] Say the compat header reaches only HIP sources` -- comment fix for the two comments that said every source.
- Not committed to the fork (MOAT harness): `harness/ground_segmentation/harness.cpp` gains `gs_fixed dump <seed> <file>` (scene + CPU reference labels) for the node probe.

### Run-time-only audit of the three packages

Every CUDA runtime call that compiles whatever its arguments are was listed (`grep -rnoE 'cuda[A-Z]\w*'` over the three packages) and each pattern was exercised on the GPU exactly as the packages call it, in a HIP probe (`agent_space/rt_probe/rt.hip`, hipcc `--offload-arch=gfx942 -O2`):

| Pattern (sites) | HIP 7.17.26434 result |
| --- | --- |
| `MemcpyToSymbol[Async]` with `Default` (1 site, the fixed one) | `hipErrorInvalidMemcpyDirection`, host and device source |
| `MemcpyToSymbolAsync` `HostToDevice` / `DeviceToDevice`; `MemcpyFromSymbol` `DeviceToHost` | success; `MemcpyFromSymbol` `Default` also fails (no site uses it) |
| `__constant__ double time_diff_threshold = 0.1` (undistort, never copied to) | kernel reads 0.1 |
| `cudaMemcpy[Async]` with `Default` host<->device (none in the packages; checked anyway) | success |
| `cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)` (preprocessor node), before and after a stream exists | success both |
| `cudaMemPoolCreate` with `allocType Pinned`, `location {Device, cudaGetDevice()}`; `SetAttribute(ReleaseThreshold)`; `MallocFromPoolAsync`/`FreeAsync` incl. size 0 (downsample, polar filters, ground segmentation) | success; size 0 gives nullptr, freeing it succeeds |
| `cudaMallocAsync`/`FreeAsync` on the default pool, incl. size 0 (ground segmentation `device_vector`) | success; `MemoryPoolsSupported` = 1 |
| `cudaStreamCreate`, `cudaStreamCreateWithFlags(NonBlocking)` (OGM node, return unchecked), `cudaDeviceGetAttribute(MultiProcessorCount)` | success (304 CUs) |
| zero-size grid launch (concat kernel guards it; others launch only with work) | `hipErrorInvalidConfiguration`, as CUDA |

No events, graphs, managed memory, texture objects, `cudaFuncSetAttribute` or host registration in the three packages. Launch configurations: 256-thread blocks everywhere; the only dynamic shared memory is ground segmentation's `8 * (sizeof(Cell)+4) * gnd_cell_buffer_size` (a few hundred bytes). `ldd -r` over every stage-1 library and executable (run-time symbol resolution, the class of the second fault): after the fix 0 undefined symbols, except 4 cuda_blackboard symbols in `libcuda_ground_segmentation_lib.so`, which upstream does not link (its CUDA link line is the same, per the nvcc check) and which every consumer loads first; left alone.

### Minimal reproducer for the HIP symbol-copy behaviour (deferral `hip-memcpytosymbol-default-kind`)

HIP 7.17.26434 (TheRock ROCm 10.2.0 wheels, `rocm[devel,device-gfx942]==10.2.0`), AMD clang 24.0.0git (ROCm llvm-project bdc35841c97f), MI300X gfx942, amdgpu 6.16.13, Linux 6.8.0-134. The validator's reproducer:

```
#include <hip/hip_runtime.h>
#include <cstdio>
struct S { int a[42]; };
__constant__ S s_dev;
__global__ void k(int* o) { *o = s_dev.a[41]; }
int main() {
  S h{}; h.a[41] = 7; hipStream_t st; hipStreamCreate(&st);
  const hipMemcpyKind kinds[] = {hipMemcpyDefault, hipMemcpyHostToDevice};
  const char* names[] = {"hipMemcpyDefault", "hipMemcpyHostToDevice"};
  for (int i = 0; i < 2; ++i) {
    hipError_t e1 = hipMemcpyToSymbolAsync(HIP_SYMBOL(s_dev), &h, sizeof(S), 0, kinds[i], st);
    hipError_t e2 = hipMemcpyToSymbol(HIP_SYMBOL(s_dev), &h, sizeof(S), 0, kinds[i]);
    printf("%s: async=%s sync=%s\n", names[i], hipGetErrorName(e1), hipGetErrorName(e2));
    (void)hipGetLastError();
  }
  int* o; hipMalloc(&o, 4); k<<<1,1,0,st>>>(o); int r = 0; hipMemcpy(&r, o, 4, hipMemcpyDeviceToHost);
  printf("kernel read %d\n", r);
}
```
`hipcc --offload-arch=gfx942 sym.hip -o sym && ./sym` prints `hipMemcpyDefault: async=hipErrorInvalidMemcpyDirection sync=hipErrorInvalidMemcpyDirection`, `hipMemcpyHostToDevice: async=hipSuccess sync=hipSuccess`, `kernel read 7`. This round's wider probe adds: a device source with `hipMemcpyDefault` -> same error; `hipMemcpyFromSymbol(..., hipMemcpyDefault)` -> same error; plain `hipMemcpy[Async]` with `hipMemcpyDefault` -> success. CUDA documents `cudaMemcpyDefault` as accepted for `cudaMemcpyToSymbol[Async]` and `cudaMemcpyFromSymbol`. Filing is Jeff's decision.

### Environment (job directory only; nothing shared modified)

TheRock ROCm 10.2.0 into `$FLEET_VENV` (same pip command as the earlier rounds; HIP 7.17.26434), plus colcon and the ROS Python build tools into the same venv. Dependency closure rebuilt from the validator's source trees (copied; boost, OpenCV, GMP, MPFR, GraphicsMagick re-extracted from the tarballs): system libraries 435 s, ROS 2 Jazzy underlay 232 s, overlay 74 packages 366 s, all rc 0, `MAX_JOBS=48` respected (6 workers x `-j8`). `autoware_cuda_utils` from AMD-Ecosystem/autoware_cuda at `992d7034b5396900593126e8f19a1982ae7bc682` (`-- cuda is not found, building autoware_cuda_utils with HIP 7.17.26434`; autoware_tensorrt_common COLCON_IGNOREd), cuda_blackboard at `9e0fb865cd2e38dcc0db5e0e55497f40fb71f733` (`-- cuda was not found, building cuda_blackboard with HIP 7.17.26434`). Same fmt link workaround as before (environment only).

### Build and tests at fb40729 (all under `ulimit -c 0` and `timeout`)

- Clean build of the three packages (recipe as in the Porter stage 1 section): rc 0, 1 min 39 s, each `cuda was not found, building <pkg> with HIP 7.17.26434`.
- Preprocessor gtests 20x: test_cuda_combine_cloud_handler 8/8 and test_cuda_pointcloud_preprocessor 20/20, 20 `[  PASSED  ]` blocks each, 0 skipped.
- Occupancy grid out-of-tree tests 20x (`harness/occupancy_grid_map`): test_utils, costmap_unit_tests, fusion_policy_unit_tests, test_pointcloud_based_method (GPU node), test_synchronized_grid_map_fusion_node, test_ogm_geometry: "100% tests passed, 0 tests failed out of 6".
- Lint: copyright, cpplint, lint_cmake pass on all three; cppcheck (binary missing) and xmllint (not run) are the environment gaps of the earlier rounds.

### Each node run end to end on the GPU (probes in the job's `agent_space/`, plain `PointCloud2` in and out)

- `cuda_voxel_grid_downsample_filter_node`: 32x16x8 grid of 0.3x0.3x0.1 voxels, 6 points each, shuffled (24,576 points) -> 4096 outputs, one per voxel, max centroid error 1.74e-6: pass. The 40x25x8 grid reproduces the upstream radix `end_bit` bug exactly (27,548 outputs for 8000 voxels), as the validator traced; registered `cuda-voxel-downsample-radix-end-bit`, not the port's.
- `cuda_pointcloud_preprocessor_node`: static TF base_link->lidar (1.0, 0.5, 2.0, yaw 30 deg), twist at 200 Hz, 32 rings x 1800 azimuth steps over a 100 ms sweep (PointXYZIRCAEDT, rings shuffled, time-ordered within a ring) with 15 spikes and 3 zero-distance returns per ring, negative crop box around the vehicle. Compared with a float32 numpy model of the kernels (stable sort by ring, transform, crop box, 2D undistortion, ring outlier filter): vx = 0: 54,831 of 57,600 points (2,111 cropped, 801 ring outliers), vx = 10 m/s: 54,827 (793 ring outliers), max error 3.81e-6 m both: pass. `cudaSetDeviceFlags` raised nothing.
- `cuda_concatenate_and_time_sync_node` vs upstream's CPU `concatenate_and_time_sync_node`, same parameter file, both subscribed to the same two XYZIRC lidars (8192 points each, every point carries a unique id in intensity/channel, static TFs at +-40 deg yaw): at 9574fe1 + the downsample fix it died (symbol lookup error above); after `41440f4`: stationary, both equal the numpy transform within 3.8e-6 m; with vx = 5 m/s and `lidar_r` stamped 40 ms later, both shift `lidar_r` by +0.2000 m and leave `lidar_l` in place, GPU vs CPU max 3.81e-6 m, ids one to one, return types equal: pass.
- `cuda_polar_voxel_{outlier,noise}_filter_node` vs the CPU nodes (validator's probe, 83,000 points, seeds 3/11/29): noise filter identical sets on all three; outlier filter identical on 3 and 11, seed 29 the same one-point float-versus-double voxel-edge swap the validator traced (upstream design).
- `cuda_scan_ground_segmentation_filter_node` (shipped param file, which equals the harness parameters): harness scenes for seeds 7/11/23 (163,196 points) published to the node; its `output/pointcloud` and `output/ground_pointcloud` equal the CPU reference's non-ground and ground sets exactly (seed 7: 150,516 ground, 4,848 non-ground), no duplicates.
- Occupancy grid pointcloud-based node: covered by test_pointcloud_based_method and test_ogm_geometry (above).
- One component container (`launch_ros` ComposableNodeContainer) with the preprocessor and ground segmentation nodes: both pass their probes (ground segmentation twice, seeds 7 and 11). Loaded in the other order the preprocessor component does not load ("Failed to find class with the requested plugin name"): `libcuda_ground_segmentation.so` has a NEEDED entry for `libcuda_pointcloud_preprocessor.so` (upstream `ament_auto_add_library` links every build dependency's libraries, the same on CUDA), so class_loader never sees its factories. Registered `autoware-gs-component-preloads-preprocessor-components` (upstream, a person's call).

### For the reviewer and validators

- Review `9574fe1..fb40729`. The validator re-runs everything above at fb40729 plus the ground-segmentation reference comparison (`./gs_fixed 20 <seed>`, hashes in the Porter stage 1 section).
- The wave32 validator needs the same: the node probes are what found the second fault, and unit tests do not load the concatenate component.

## Lesson for cuda-to-rocm: host sources compiled as HIP can miss symbols in g++-built libraries

Promoted to cuda-to-rocm/references/build-cmake-link.md in 9d8549ee.

For `references/build-cmake-link.md`, beside its undefined-symbol and load-time failures. When a port compiles ordinary host `.cpp` files as HIP (clang) and links them against libraries built with GCC, a few template signatures mangle differently: a return type of `std::enable_if_t<std::is_same_v<T, X>, ...>` is `Xsr3stdE9is_same_v...` from clang and `X9is_same_v...` from GCC 13. The shared library still links (undefined symbols are allowed in `.so` files). Under the default lazy binding the process dies with "symbol lookup error" only when the call is first bound, so unit tests that never reach that path pass; with `-Wl,-z,now` or `LD_BIND_NOW=1` it fails at load instead. Run `ldd -r` on every built library and executable (it resolves all symbols eagerly and lists the missing ones). It also lists symbols a plugin library legitimately leaves to the process that loads it (this port has four such in a library its consumers always load after their provider), so look at each hit rather than fixing them all. Compile as HIP only the sources that need a HIP compiler; leave sources that only call into host libraries on the host compiler, as the CUDA build does. (autoware_universe, ROCm 10.2, GCC 13.3.)

## Review 2026-11-24 (reviewer, linux-gfx942 fleet job; delta `9574fe1...fb40729`, 3 commits)

Same job as Porter round 2, so the review was done by two independent read-only child checks (an ABI/build check and a correctness/records check), with every finding re-verified by hand against the fork. **Verdict: Request Changes** (four small items; nothing affects run-time behaviour or the CUDA path). Validation was not started: Jeff's instruction for this job is to record requested changes and stop.

### Port correctness / minimal footprint
1. `sensing/autoware_cuda_pointcloud_preprocessor/hip/include/cuda_pointcloud_preprocessor_hip_compat.hpp:53-55`: `#define cudaMemcpyDefault hipMemcpyDefault` is now unused (grep over all `.cu/.cpp/.hpp/.cuh/.h` of the three packages finds only the define; cuda_blackboard does not use it either). bb4cd9a left it orphaned, and the header describes itself as mapping the names used here. Remove the three lines in a new `[ROCm]` commit. (Removing it is not the remap the validator warned against.)

### Documentation
2. `sensing/autoware_cuda_pointcloud_preprocessor/README.md:22` says "The sources are unchanged". The branch edits `cuda_voxel_grid_downsample_filter.cu` (bb4cd9a) and `cuda_polar_voxel_outlier_filter.cu` (5fb1c77), both shared CUDA-valid fixes. Reword, e.g. "The sources need no HIP-specific code: ...".

### Lessons (promoted to a published skill, so wording counts)
3. `## Lesson for cuda-to-rocm: hipMemcpyToSymbol rejects hipMemcpyDefault`: "accepts only an explicit `hipMemcpyHostToDevice` / `hipMemcpyDeviceToDevice` (`hipMemcpyDeviceToHost` from a symbol)" implies other FromSymbol kinds are rejected; only Default and DeviceToHost were tested for `hipMemcpyFromSymbol`. Say: Default is rejected on all three; the explicit direction works (tested: HtoD and DtoD to a symbol, DtoH from one).
4. `## Lesson for cuda-to-rocm: host sources compiled as HIP can miss symbols in g++-built libraries`: name one home, `references/build-cmake-link.md` (it already covers undefined-symbol and load-time failures); say the failure is at first call only under lazy binding (`-Wl,-z,now` / `LD_BIND_NOW` makes it a load failure); and say `ldd -r` also lists symbols a plugin library legitimately leaves to its loader (this port has four such in `libcuda_ground_segmentation_lib.so`), so each hit needs a look rather than a blanket fix.

Checked and not a finding (for the next round, so it is not redone): `cudaMemcpyHostToDevice` is the real direction (`voxel_info_` is a host member, `cuda_voxel_grid_downsample_filter.hpp:122`, not rewritten before the stream syncs at `.cu:319`/`.cu:461`); it is the only symbol copy in stage 1. The host-compiled concatenate node and the HIP translation units agree on every shared type: a probe compiled with the real CXX and HIP flags gives identical `sizeof`/`alignof`/member offsets for `CombineCloudHandler<CudaPointCloud2>` (464/8), `CudaConcatStruct`, `CudaPointCloud2` (144/8), `CudaUniquePtr`, the synchronizer component (1488); the only compiler-dependent conditional in its headers is `__HIP_PLATFORM_AMD__`, defined in both (from `hip::host` via cuda_blackboard's hip extras and `autoware_cuda_utils::rocthrust_system`, i.e. declared dependencies, not incidental); the node object's 5 references into `libcuda_pointcloud_preprocessor_lib.so` match exactly. `ldd -r`: no undefined symbol in any library or executable of the preprocessor or occupancy-grid packages; no other `managed_transform_buffer` user in stage 1. Commit titles 69/58/53 chars, prefixes right (the shared fix names no HIP/ROCm target), disclosure, fenced Test Plans, no trailer, ASCII, jargon clean. The Test Plans omit `source install/setup.bash`, as the reviewed 5fb1c77 does; not raised.

## Porter round 3 (2026-11-24, porter agent, linux-gfx942 fleet job; AMD Instinct MI300X, HIP_VISIBLE_DEVICES=3 pinned by the dispatcher)

Requested by Jeff Daily: address the four items of `## Review 2026-11-24` and nothing else. Stage 1 only; every stage 2-4 surface entry stays `owed` (surface.json untouched). Fork `moat-port` = `fb40729` + 2 commits, head **`4f3358ee0ccb8b0e6e6f3fd3ab8651a7399b6783`**, pushed (plain push). **This host has no nvcc**, so no CUDA compile was run here; neither commit touches anything a CUDA build compiles (a define inside the HIP-only force-included header, and the README).

- Item 1: `f45a1ac` `[ROCm] Drop the unused cudaMemcpyDefault name from the compat header` -- removes the three lines from `hip/include/cuda_pointcloud_preprocessor_hip_compat.hpp`. `grep -rn cudaMemcpyDefault` over the three packages (all `.cu/.cpp/.hpp/.cuh/.h`) now finds nothing.
- Item 2: `4f3358e` `[ROCm] Correct the README note on source changes for ROCm builds` -- `README.md:22` now reads "The sources need no HIP-specific code: ...".
- Item 3: lesson `hipMemcpyToSymbol rejects hipMemcpyDefault` reworded: Default rejected on all three calls; explicit direction works, naming exactly what was tested (HtoD and DtoD to a symbol, DtoH from one; round 2's probe table).
- Item 4: lesson `host sources compiled as HIP can miss symbols ...` now names one home (`references/build-cmake-link.md`), says the failure is at first call only under lazy binding (`-Wl,-z,now` / `LD_BIND_NOW` makes it a load failure), and says `ldd -r` also lists symbols a plugin library leaves to its loader, so each hit needs a look.

Environment: rebuilt inside this job directory from the round-2 job's sources (scripts copied with paths repointed): TheRock ROCm 10.2.0 wheels into `$FLEET_VENV` (`rocm[devel,device-gfx942]==10.2.0`, HIP 7.17.26434) plus colcon and the ROS Python tools; system libraries 462 s, ROS 2 Jazzy underlay and the 74-package overlay, all rc 0 (1175 s total). `autoware_cuda_utils` from AMD-Ecosystem/autoware_cuda at `992d7034b5396900593126e8f19a1982ae7bc682` (`-- cuda is not found, building autoware_cuda_utils with HIP 7.17.26434`), cuda_blackboard at `9e0fb865cd2e38dcc0db5e0e55497f40fb71f733` (`-- cuda was not found, building cuda_blackboard with HIP 7.17.26434`), both cloned and built in the job's `aw_ws`. `MAX_JOBS=48` respected (6 workers x `-j8`, then 3 x `-j16`). Same fmt link workaround as earlier rounds (environment only).

Build at 4f3358e (recipe of the Porter stage 1 section): rc 0, 1 min 39 s, all three `cuda was not found, building <pkg> with HIP 7.17.26434`. Pre-push check: `colcon test --packages-select autoware_cuda_pointcloud_preprocessor --ctest-args -R test_cuda` under `ulimit -c 0` and `timeout`: test_cuda_combine_cloud_handler 8/8, test_cuda_pointcloud_preprocessor 20/20. `jargon.py --port autoware_universe`: clean. Fork clone clean.

## Review 2026-11-24, round 3 delta (reviewer, linux-gfx942 fleet job; delta `fb40729...4f3358e`, 2 commits, plus the two corrected lessons)

pr-review skill, local-branch mode, run inline in the same job as Porter round 3 (no child agents); every claim below re-checked by hand against the fork and, where cheap, by probe on the MI300X. **Verdict: Request Changes** (one item, same class as item 1 of the previous review; nothing affects run-time behaviour or the CUDA path). Per Jeff's instruction for this job, validation was not started.

### Port correctness / minimal footprint
1. `sensing/autoware_cuda_pointcloud_preprocessor/hip/include/cuda_pointcloud_preprocessor_hip_compat.hpp:41-43`: `#define cudaErrorInvalidValue hipErrorInvalidValue` maps a name nothing in this package compiles. `grep -rlw cudaErrorInvalidValue` over the package's `.cu/.cpp/.hpp/.cuh/.h/.ipp` (minus the header itself), cuda_blackboard's and autoware_cuda_utils' include trees and the job's overlay `install/*/include` finds no user; its only users are `autoware_ground_segmentation_cuda/include/.../cuda_utility.cuh:57,113` (served by that package's own compat header) and stage-2 `autoware_lidar_frnet`. Orphaned since `175821e` (likely carried over from the ground-segmentation header); earlier reviews missed it. It matters now because `f45a1ac`'s message says the header "maps only the names the package uses", which is false while this line stays. Remove the three lines in a new `[ROCm]` commit (no amend). The same check over the ground-segmentation (30 defines) and occupancy-grid (9 defines) compat headers finds no other unused name, so this is the last one.

Checked and not a finding (so the next round does not redo it): the removed `cudaMemcpyDefault` has no user in any compiled source or included header (grep as above, and the package builds and its gtests pass without it at 4f3358e). README line 22 "need no HIP-specific code" is true: the package's only source edits on the branch are the two shared CUDA-valid fixes (`cuda_voxel_grid_downsample_filter.cu`, `cuda_polar_voxel_outlier_filter.cu`), and `src/`, `include/`, `test/` contain no `__HIP`/`hip*` spelling. Both commit titles <= 72 (68, 64), `[ROCm]` right on each (HIP-only header; README ROCm section), AI disclosure, fenced Test Plans, no trailer, ASCII, `jargon.py --port`: clean. Lesson `hipMemcpyToSymbol rejects hipMemcpyDefault`: probe (`agent_space/rev_probe/sym.hip`, HIP 7.17.26434, gfx942) gives `hipErrorInvalidMemcpyDirection` for Default on `hipMemcpyToSymbol`, `hipMemcpyToSymbolAsync`, `hipMemcpyFromSymbol` and also `hipMemcpyFromSymbolAsync`; `HostToDevice` and `DeviceToDevice` to a symbol succeed sync and async, `DeviceToHost` from one sync and async, kernel reads the copied value; the lesson as written is accurate (for the promoter: the Async FromSymbol variant fails the same way). Lesson `host sources compiled as HIP ...`: probe with a library calling an undefined function: lazy binding starts and dies with "symbol lookup error" only at the call (rc 127); `LD_BIND_NOW=1` and a library linked `-Wl,-z,now` die at load; `ldd -r` lists it; `ldd -r libcuda_ground_segmentation_lib.so` at 4f3358e lists exactly the 4 cuda_blackboard symbols the lesson alludes to. Both lessons now name one reference file each.

## Porter round 4 (2026-11-24, porter agent, linux-gfx942 fleet job; AMD Instinct MI300X, HIP_VISIBLE_DEVICES=3 pinned by the dispatcher)

Requested by Jeff Daily: address the one item of `## Review 2026-11-24, round 3 delta`. Because two reviews in a row found an unused compat-header name, also check every name in all three packages' compat headers against real uses in that package and remove every unused one in the same commit. Nothing else changes. Stage 1 only; every stage 2-4 surface entry stays `owed` (surface.json untouched). Fork `moat-port` = `4f3358e` + 1 commit, head **`129d61b2dc9d63a7cab5d4b1e4bebf5f2c92030e`**, pushed (plain push). **This host has no nvcc**, so no CUDA compile was run here. The commit changes only the two HIP-only force-included headers, which a CUDA build never sees.

### What changed on the fork

- `129d61b` `[ROCm] Drop runtime names the packages never use from compat headers`, 21 lines deleted:
  - `cuda_pointcloud_preprocessor_hip_compat.hpp`: removes `cudaErrorInvalidValue` (the review's finding), plus four more unused names the review missed: `cudaError_t`, `cudaSuccess`, `cudaGetErrorName`, `cudaGetErrorString`.
  - `cuda_ground_segmentation_hip_compat.hpp`: removes `cudaGetErrorName` and `cudaGetErrorString`.

  The occupancy-grid header has no unused name.

### Why the round-3 review undercounted

It counted a name as used when it appeared anywhere the package's code could reach, including the headers of its dependencies. This round's criterion is stricter: a name is used only if some source in the package itself spells it (any `.cu/.cpp/.hpp/.cuh/.h/.ipp` outside `hip/`, macros included). The seven removed names appear only in `autoware_cuda_utils`' `cuda_check_error.hpp` (`::cudaError_t`, `::cudaSuccess`, `::cudaGetErrorName`, `::cudaGetErrorString`) and cuda_blackboard's `cuda_error.hpp`. On HIP, each of those headers maps the names itself before using them: `cuda_check_error.hpp` includes `<cuda_runtime_api.h>`, which resolves to autoware_cuda_utils' `hip/include` shim (`cuda_runtime_hip_compat.h`), and `cuda_error.hpp` includes `cuda_blackboard/cuda_runtime_compat.hpp`. So the package compat headers' copies did no work. `cudaErrorInvalidValue` has no user at all in the preprocessor or its dependencies' headers.

The build confirms it. All three packages build rc 0 at 129d61b with the names gone, and `harness/ground_segmentation` (which force-includes the ground-segmentation header) uses none of them.

### Every remaining name and its use (package source that spells it; count of whole-word occurrences outside `hip/`)

autoware_cuda_pointcloud_preprocessor (27 names):
- Types: `cudaStream_t` (51, every kernel/filter source and header), `cudaMemPool_t` (10: `cub_executor.hpp`, `cuda_pointcloud_preprocessor.hpp`, the polar filters, downsample, `thrust_custom_allocator.hpp`), `cudaMemPoolProps` (1, `cuda_voxel_grid_downsample_filter.cu`).
- Constants:
  - `cudaMemcpyHostToDevice` (8: preprocessor, polar filters, downsample, undistort, the combine-cloud test)
  - `cudaMemcpyDeviceToHost` (13: same files plus `test_cuda_pointcloud_preprocessor.cpp`)
  - `cudaMemcpyDeviceToDevice` (3: downsample, `cuda_combine_cloud_handler.cpp`)
  - `cudaMemAllocationTypePinned`, `cudaMemLocationTypeDevice`, `cudaMemPoolAttrReleaseThreshold` (1 each, downsample pool setup)
  - `cudaDeviceScheduleBlockingSync` (1, `cuda_pointcloud_preprocessor_node.cpp`)
  - `cudaDevAttrMultiProcessorCount` (1, `cuda_pointcloud_preprocessor.cu`)
- Errors and devices: `cudaGetLastError` (11, after kernel launches in common/outlier/undistort/combine kernels and the preprocessor), `cudaGetDevice` (3, polar filters and downsample pool location), `cudaSetDeviceFlags` (1, preprocessor node), `cudaDeviceGetAttribute` (1, preprocessor).
- Memory:
  - `cudaMemcpy` (4: downsample, both gtests)
  - `cudaMemcpyAsync` (21)
  - `cudaMemcpyToSymbolAsync` (1, downsample `voxel_info_dev`)
  - `cudaMemsetAsync` (6: preprocessor, downsample, `thrust_custom_allocator.hpp`)
  - `cudaMemPoolCreate` (1, downsample), `cudaMemPoolDestroy` (1, noise filter), `cudaMemPoolSetAttribute` (1, downsample)
  - `cudaMallocFromPoolAsync` (4), `cudaFreeAsync` (5) (polar filters, downsample, thrust allocator)
- Streams: `cudaStreamCreate` (5: preprocessor, polar filters, downsample, combine-cloud handler), `cudaStreamDestroy` (1, noise filter), `cudaStreamSynchronize` (24).
- Non-macro content, all used:
  - `<cuda/std/cmath>`: `::cuda::std::abs` on floats, `cuda_polar_voxel_{outlier,noise}_filter.cu:174/156`.
  - `<cuda/std/functional>`: `::cuda::std::not_equal_to`, `cuda_voxel_grid_downsample_filter.cu:494`.
  - `thrust::cuda = ::thrust::hip` alias: the four `thrust::cuda::par_nosync` calls, downsample `.cu:356,482,491,498`.
  - The cub stand-ins: `cub/cub.cuh` is included by the preprocessor and both polar filters, and `cub/device/device_radix_sort.cuh` and `cub/device/device_run_length_encode.cuh` by the downsample filter.

autoware_ground_segmentation_cuda (27 names; every use is in the package's own headers `cuda_utility.cuh`, `cuda_mempool_wrapper.hpp`, `cuda_stream_wrapper.hpp`, `device_vector.hpp` or in `cuda_scan_ground_segmentation_filter.cu`):
- `cuda_utility.cuh`: `cudaError_t` (6), `cudaSuccess` (3), `cudaErrorInvalidValue` (2), `cudaErrorLaunchFailure` (1), `cudaGetLastError` (2); `cudaStream_t` (4, also in `cuda_stream_wrapper.hpp`).
- `cuda_mempool_wrapper.hpp`: `cudaMemPool_t` (2), `cudaMemPoolProps`, `cudaMemAllocationTypePinned`, `cudaMemLocationTypeDevice`, `cudaMemPoolAttrReleaseThreshold`, `cudaMemPoolCreate`, `cudaMemPoolDestroy`, `cudaMemPoolSetAttribute` (1 each).
- `cudaGetDevice` (2): `cuda_mempool_wrapper.hpp` and the filter `.cu`.
- `cudaMalloc` (1): the filter `.cu`.
- `device_vector.hpp`:
  - `cudaMemcpyHostToDevice`, `cudaMemcpyDeviceToHost`, `cudaMemcpyDeviceToDevice` (1 each)
  - `cudaMallocAsync` (1), `cudaMemcpyAsync` (3), `cudaMemsetAsync` (2)
  - `cudaMallocFromPoolAsync`, `cudaFreeAsync`, `cudaStreamSynchronize` (1 each)
- `cuda_stream_wrapper.hpp`: `cudaStreamCreate`, `cudaStreamDestroy` (1 each).
- The `cub/cub.cuh` stand-in: included by `cuda_utility.cuh:23` and the filter `.cu:19`.

autoware_probabilistic_occupancy_grid_map (8 names, no change):
- `cudaStream_t` (31, every kernel header and `.cu`, `occupancy_grid_map_base`, `cuda_pointcloud.hpp`, the node header).
- `cudaMemcpyHostToDevice` (13: `utils.cpp`, the fixed and projective maps, `binary_bayes_filter_updater.cpp`, `cuda_pointcloud.hpp`).
- `cudaMemcpyDeviceToHost` (1, `occupancy_grid_map_base.cpp`).
- `cudaStreamNonBlocking` and `cudaStreamCreateWithFlags` (1 each, `pointcloud_based_occupancy_grid_map_node.cpp`).
- `cudaMemcpyAsync` (14), `cudaMemsetAsync` (8), `cudaStreamSynchronize` (3).

Audit command (each name, per package): `grep -rnw --include='*.cu' --include='*.cpp' --include='*.hpp' --include='*.cuh' --include='*.h' --include='*.ipp' <name> <pkg> --exclude-dir=hip`.

### Environment and checks

- Rebuilt inside this job directory from the round-3 job's sources and scripts, with paths repointed, in 1125 s, all steps rc 0:
  - TheRock ROCm 10.2.0 wheels into `$FLEET_VENV` (`rocm[devel,device-gfx942]==10.2.0`, HIP 7.17.26434); no system ROCm.
  - System libraries in 438 s, then the ROS 2 Jazzy underlay and the 74-package overlay.
  - `autoware_cuda_utils` from AMD-Ecosystem/autoware_cuda at `992d7034b5396900593126e8f19a1982ae7bc682` (`-- cuda is not found, building autoware_cuda_utils with HIP 7.17.26434`).
  - cuda_blackboard at `9e0fb865cd2e38dcc0db5e0e55497f40fb71f733`, the current `moat-port` tip (`-- cuda was not found, building cuda_blackboard with HIP 7.17.26434`).
  - Both dependencies were cloned and built in the job's `aw_ws`, with `MAX_JOBS=48` respected. The fmt link workaround of earlier rounds is still needed (environment only).
- Build at 129d61b (recipe of the Porter stage 1 section): rc 0, 1 min 38 s, all three `cuda was not found, building <pkg> with HIP 7.17.26434`.
- Pre-push gtests under `ulimit -c 0` and `timeout`: test_cuda_combine_cloud_handler 8/8, test_cuda_pointcloud_preprocessor 20/20.
- `jargon.py --port autoware_universe`: clean. Fork clone clean.
- Tooling note: the fleet guard resolves a `git push` remote from the directory the command starts in, so `cd <fork> && git push origin` from the moat checkout is refused as a push to the moat repository. `git -C <fork path> push origin moat-port` is the form it accepts.

## Review 2026-11-24, round 4 delta (reviewer, linux-gfx942 fleet job; delta `4f3358e...129d61b`, 1 commit)

pr-review skill, local-branch mode, run in the same job as Porter round 4. Independence came from a read-only child check (its own read of the delta, the dependency headers, the build's include paths and the commit message), and every point was re-verified by hand. **Verdict: pass.** The code delta has no findings. One commit-message inaccuracy is confirmed. It cannot be fixed by a new commit, so it is recorded below for the person preparing the upstream PRs rather than sent back to the porter.

### For the person preparing the per-package PRs (not a porter action; no amend or force-push is allowed on the branch)

1. **The `129d61b` message body overstates one name.** It says "These names appear only inside the error-check helpers of autoware_cuda_utils and cuda_blackboard, whose headers map them themselves before using them." That is true for `cudaError_t`, `cudaSuccess`, `cudaGetErrorName` and `cudaGetErrorString`. It is not true for `cudaErrorInvalidValue`: no header the preprocessor includes spells it. Its only occurrences are autoware_cuda_utils' own mapping (`hip/include/cuda_runtime_hip_compat.h:41-42`) and `autoware_cuda_utils/test/test_cuda_check_error.cu:31`, and cuda_blackboard does not map it at all. The removal is still right; only the sentence is wrong. Correct wording: "...map them themselves before using them; cudaErrorInvalidValue is used nowhere."
2. **The commit spans two packages.** Ruling Q4 = iii means one upstream PR per package, so preparing those PRs has to split `129d61b` into a preprocessor part and a ground-segmentation part anyway. Jeff asked for the removals in one commit on this branch. The split rewrites history, which is a person's step under the porter rules. Doing the split then is the natural moment to fix item 1.

Options for item 1:
- (a) Reword it when splitting the commit per package at PR preparation (recommended: no branch churn now).
- (b) Have a porter revert `129d61b` and re-apply it as two new per-package commits with corrected messages. This is allowed without amend or force-push, but it adds two commits of history and costs a revalidation.
- (c) Leave it as is. Not recommended: the text is upstream-visible.

### Checked and not a finding (so the next round does not redo it)

- **No removed name is needed.** No source in either package outside `hip/` spells any removed name (any `.cu/.cpp/.hpp/.cuh/.h/.ipp`, macros included). The only macro that expands to some of them is autoware_cuda_utils' `CHECK_CUDA_ERROR`. Its header `cuda_check_error.hpp` includes `<cuda_runtime_api.h>`, which in the build's `flags.make` resolves to the installed `autoware_cuda_utils/hip/cuda_runtime_api.h` shim; no other `cuda_runtime_api.h` is on the host's paths. That shim maps every name the helper uses, to the same HIP targets as the deleted lines. cuda_blackboard's `cuda_error.hpp` includes `cuda_runtime_compat.hpp` first, which maps the same names under `__HIP_PLATFORM_AMD__`. The installed `autoware_pointcloud_preprocessor` headers spell none of the names. Ground segmentation still maps the names its own `cuda_utility.cuh` spells (`cudaError_t`, `cudaSuccess`, `cudaErrorInvalidValue`, `cudaErrorLaunchFailure`).
- **Every remaining name is used.** Each remaining name in all three compat headers is spelled by at least one source of its package outside `hip/`, as tabulated in Porter round 4. So is the non-macro content of the preprocessor header: `cuda::std::abs` and `not_equal_to`, the `thrust::cuda` alias for the four `par_nosync` calls, and the three cub stand-ins. The two ground-segmentation `<cub/cub.cuh>` includes use its stand-in.
- **Binary equivalence on gfx942.** 4f3358e was built in a separate worktree (`<job>/sB`, a path of the same length as `<job>/s1`, because `CHECK_CUDA_ERROR` instantiates `cuda_check_error<char const(&)[N]>` on the `__FILE__` length). `utils/codeobj_diff.py <job>/sB/install/<pkg> <job>/s1/install/<pkg>` gives `verdict=identical` for all three packages (7 + 3 + 8 ELF files; exported symbols and device ISA identical). A first comparison from a path one character longer differed only in those `__FILE__`-length template names, which is how that cause was found.
- **CUDA path.** The headers are force-included only on the `USE_HIP` branch (`$<$<COMPILE_LANGUAGE:HIP>:-include;...>`), so nothing a CUDA build compiles changed. This host has no nvcc, so the CUDA compile was not re-run; by the same reasoning the delta is invisible to nvcc.
- **Commit hygiene.** Title 68 chars, `[ROCm]` right (HIP-only headers), AI disclosure present, fenced Test Plan, no trailer, ASCII, `jargon.py --port autoware_universe` clean.

## Validation 2026-11-24 (validator, linux-gfx942 fleet job; AMD Instinct MI300X gfx942, HIP_VISIBLE_DEVICES=3 pinned by the dispatcher; fork `moat-port` at 129d61b)

Verdict: **completed** (wave64). It is a full run, not a carry-forward: the platform came back from `validation-failed` at 9574fe1. Every GPU test of the three packages passes, every node was run end to end, and the ground-segmentation reference comparison is exact. Two probes exit non-zero, and both are known upstream behaviour, reproduced exactly as in earlier rounds (below). The fork clone is clean and checked out at `129d61b2dc9d63a7cab5d4b1e4bebf5f2c92030e`.

### Environment

As in `## Porter round 4` (same job):
- TheRock ROCm 10.2.0 wheels in `$FLEET_VENV`, HIP 7.17.26434; no system ROCm.
- `autoware_cuda_utils` from AMD-Ecosystem/autoware_cuda `992d7034b5396900593126e8f19a1982ae7bc682`; cuda_blackboard `9e0fb865cd2e38dcc0db5e0e55497f40fb71f733`. Both built inside the job directory.
- `MAX_JOBS=48`. Every GPU step ran under `ulimit -c 0` and `timeout`.

### Build

Recipe of the Porter stage 1 section, with the fmt link workaround (environment only). rc 0, 1 min 38 s. All three packages configure with `cuda was not found, building <pkg> with HIP 7.17.26434`.

### Tests (driver `agent_space/validate_all.sh`; per-step logs in `<job>/logs/val-*.log`)

- **Preprocessor gtests**, `colcon test --packages-select autoware_cuda_pointcloud_preprocessor --ctest-args -R test_cuda --repeat until-fail:20`: test_cuda_combine_cloud_handler 8/8 and test_cuda_pointcloud_preprocessor 20/20, 20 `[  PASSED  ]` blocks each, "100% tests passed".
- **Occupancy grid** (upstream tests disabled, #7724; built out of tree from the fork's test sources, `harness/occupancy_grid_map`), `--repeat until-fail:20`: "100% tests passed, 0 tests failed out of 6":
  - test_utils, costmap_unit_tests, fusion_policy_unit_tests
  - test_pointcloud_based_method (GPU node)
  - test_synchronized_grid_map_fusion_node
  - test_ogm_geometry
- **Ground-segmentation reference comparison**, `harness/ground_segmentation`, built against the installed 129d61b library:
  - `./gs_fixed 20 <seed>` for seeds 7, 11 and 23: 60 of 60 runs with 0 label mismatches, 0 missing, and identical to run 0. Label hashes `04516cba11e18f95`, `7cd4bb48f4483e7f` and `957f6d786c501316`, identical to every earlier round.
  - Naive wave64 variant (`gs_naive 3 7`): 66,910 mismatches, all in the 180 odd sectors, hash `53c7d5f9646c3315` (unchanged), so the scene still detects the fault.
  - The scenes dumped by this build (`gs_fixed dump <seed>`) are byte-identical to the round-3 copies.
- **Each node end to end** (probes in the job's `agent_space/`, plain `PointCloud2` in and out):
  - `cuda_voxel_grid_downsample_filter_node`:
    - Power-of-two grid: 4096 of 4096 voxels, max centroid error 1.74e-6: PASS.
    - 40x25x8 grid: 27,548 outputs for 8,000 voxels (probe rc 1). This is exactly the upstream radix `end_bit` bug (`cuda-voxel-downsample-radix-end-bit`; the CPU model predicts 27,548), not the port's.
  - `cuda_pointcloud_preprocessor_node`, against the numpy kernel model:
    - vx 0: 54,839 of 57,600 points (2,111 cropped, 806 ring outliers).
    - vx 10 m/s: 54,837 points.
    - Max error 3.81e-6 m both: PASS. The counts differ from round 2's 54,831 / 54,827 only because round 2 ran the same probe with seed 5 and this driver uses seed 7.
  - `cuda_concatenate_and_time_sync_node` vs upstream's CPU node:
    - Stationary: max GPU-vs-CPU difference 3.81e-6 m.
    - vx 5 m/s with `lidar_r` 40 ms late: both nodes shift `lidar_r` by +0.200 m; max difference 3.81e-6 m.
    - PASS both.
  - `cuda_polar_voxel_noise_filter_node` vs the CPU node: identical point sets on seeds 3, 11 and 29 (66,373 / 66,442 / 66,259 kept).
  - `cuda_polar_voxel_outlier_filter_node` vs the CPU node:
    - Seeds 3 and 11: identical (47,064 / 46,925).
    - Seed 29 (probe rc 1): the same count, 47,007, with the same one-point swap every earlier round saw. Re-running round 1's `ambig.py` shows both halves are voxel-edge rounding:
      - The GPU-only point 60747 keeps its partner 60977, which lies 3.8e-6 voxel units below the 60 m radial edge. The CPU node bins 60977 into the next radial voxel, so the CPU drops 60747.
      - The CPU-only point 14844 loses its partner 6876 under float32 arithmetic. 6876 is the scene's only point whose voxel differs between float32 and double, so the GPU drops 14844.
    - Upstream design (the CUDA kernel uses the same float path), not a ROCm fault. Deterministic, and identical to rounds 1-3.
  - `cuda_scan_ground_segmentation_filter_node` (shipped parameter file), harness scenes for seeds 7, 11 and 23: both outputs equal the CPU reference's ground and non-ground sets exactly (seed 7: 150,516 / 4,848), no duplicates: PASS.
  - **Component container** with the ground-segmentation and preprocessor nodes, loaded in the order that works (`container_prefirst.launch.py`): ground segmentation passes twice and the preprocessor once. The other load order is still the upstream issue `autoware-gs-component-preloads-preprocessor-components`.
  - **Occupancy grid, projective map** (`OccupancyGridMapProjectiveBlindSpot`, scan origin 1.8 m above base_link; covered by no upstream test):
    - All five `map_projective::*` kernels launch, 5 frames each.
    - Wall cells 99, behind and side cells 50, free cells to 5.5 m and unknown from there to the wall. This is what round 1 recorded and matched against a hand computation of upstream's projection formula.
    - The round-3 copy of this probe (`test_ogm_proj.py`) still asserted the fixed map's free range (2-9 m), so its first run here failed on that assertion. A corrected copy (`test_ogm_proj_v.py`: free for 2-5.5 m, unknown for 5.5-9 m, other assertions unchanged) passes. The GPU output is the same in both runs.
- **Non-GPU tests**, full `colcon test` of the three packages: copyright, cpplint and lint_cmake pass. The only failing xunit files are the two `cppcheck` results (binary not installed in this environment); xmllint does not run. Both are the environment gaps of every earlier round. Ground segmentation registers no tests.

### Gates

- **CUDA compile: not run here.** This host has no nvcc. The last real nvcc check is at 9574fe1 (`## CUDA no-regression compile check`). Since then the CUDA-visible changes are `bb4cd9a` (one copy-kind argument in a `.cu`) and `41440f4` (CMake inside `if(USE_HIP)`); `129d61b` and the README/comment commits touch nothing nvcc sees. The check is therefore owed at 129d61b on the mi355 host before this is brought to Jeff.
- `jargon.py --port autoware_universe`: clean.
- ROCm README sections are present in all three packages.
- Fork clone clean at 129d61b (`git status --porcelain` empty).

## Validation 2026-11-24 (validator, linux-gfx1100 fleet job; AMD Radeon RX 7900 gfx1100, wave32, HIP_VISIBLE_DEVICES=1 pinned by the dispatcher; fork `moat-port` at 129d61b)

Verdict: **validation-failed --gate docs** (the GPU run passed; the documented ROCm build does not link). Every GPU test of the three packages passes, every node runs end to end and matches its reference, and the ground-segmentation comparison is exact on this 32-wide GPU. What fails is the build, with the packages' documented command: the two preprocessor gtests do not link (below). Earlier rounds recorded this as an environment problem of the hand-built dependency closure. It is not. It reproduces with Ubuntu noble's packaged libfmt 9.1, so anyone following the README hits it. The fork clone is clean at `129d61b2dc9d63a7cab5d4b1e4bebf5f2c92030e`.

### For the porter: the documented ROCm build fails to link the preprocessor gtests

- Command: the README's `colcon build --packages-up-to autoware_cuda_pointcloud_preprocessor --cmake-args ... -DCMAKE_HIP_ARCHITECTURES=gfx1100`, with tests built (colcon's default). Errors: `ld.lld: error: undefined reference: fmt::v9::vprint(...)` (also `throw_format_error`, `locale_ref::get`, `is_printable`) `>>> referenced by .../autoware_pointcloud_preprocessor/lib/libdistortion_corrector_core.so (disallowed by --no-allow-shlib-undefined)`.
- Only `test_cuda_pointcloud_preprocessor` and `test_cuda_combine_cloud_handler` fail. Every library and node executable links. Checked with `make -k` in a scratch build dir (`build_nofmt`).
- Cause: upstream's `libdistortion_corrector_core.so` (autoware_pointcloud_preprocessor, built by g++) uses fmt but has no `NEEDED` entry for libfmt (`readelf -d`: only autoware_utils_math, memory_utils, libstdc++, libm, libgcc_s, libc). The HIP test executables link with the SDK's clang, whose linker is ld.lld. ld.lld refuses an undefined symbol in a shared library that nothing on the link line defines. GNU ld accepts it. The same build with `-DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=bfd` links both tests, and `test_cuda_pointcloud_preprocessor` passes 20/20. The CUDA build links these tests with GNU ld, which is why the nvcc check passed.
- Not an environment artefact: this job used Ubuntu noble's `libfmt9` 9.1.0 and `libspdlog` from the archive (ROS debs, see Environment), not the hand-built fmt of earlier rounds.
- Why fail now when rounds 1-4 passed with the workaround: under the standing rule, a port's ROCm build must work with its documented command, and toolchain workarounds belong in the build files, guarded to the platform. The fix belongs in a build file, not in the validation recipe. Candidates, for the porter to choose: link `fmt` to `distortion_corrector_core` in autoware_pointcloud_preprocessor (a shared fix to an underlinked upstream library, CUDA-neutral), or add fmt to the two HIP test targets inside `if(USE_HIP)`. Wave64 has the same toolchain, so it is affected identically; its `completed` at 129d61b stays until the head moves.

### Environment (job directory only; nothing shared on the host changed)

- TheRock ROCm 10.2.0 into `$FLEET_VENV`: `$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx1100]==10.2.0'`, `rocm-sdk init`. HIP 7.17.26434, with libhipcxx, hipCUB and rocThrust. No system ROCm.
- ROS 2 Jazzy and the released Autoware packages from debs, the mi355 recipe (`## Lesson for moat-porting: ROS 2 from debs on a fleet host with no root`), not a source build:
  - 421 debs (packages.ros.org noble snapshot 20261105 plus the Ubuntu noble archive), fetched with a private `APT_CONFIG` and unpacked with `dpkg-deb -x` into `<job>/root`.
  - Relocated (`agent_space/fixroot.py`); host `.so` files symlinked in, except the host's Ubuntu ROCm 5.7 runtime (see the lesson below).
  - colcon 0.21 from a `/usr/bin/python3` (3.12) venv, with `-DPython3_EXECUTABLE=/usr/bin/python3`.
  - `CPATH`/`LIBRARY_PATH` point at `<job>/root/usr/include` and `<job>/root/usr/lib/x86_64-linux-gnu` (range-v3, tl-expected, CGAL).
- Built from source in `<job>/ws`:
  - `autoware_cuda_utils` + `autoware_cuda_dependency_meta`, AMD-Ecosystem/autoware_cuda `992d7034b5396900593126e8f19a1982ae7bc682` (`-- cuda is not found, building autoware_cuda_utils with HIP 7.17.26434`).
  - cuda_blackboard `9e0fb865cd2e38dcc0db5e0e55497f40fb71f733` (`-- cuda was not found, building cuda_blackboard with HIP 7.17.26434`), negotiated `eac198b5`.
  - autoware_point_types and autoware_agnocast_wrapper from autoware_core `15408eb6`, managed_transform_buffer `6c9a65b5` (autowarefoundation), tier4_debug_msgs from tier4_autoware_msgs `efa41293`.
  - autoware_pointcloud_preprocessor and autoware_pcl_extensions from the fork tree.
  - Everything else is the released 20261105 debs (autoware_utils 1.9.0, autoware_msgs 1.13.0, grid_map 2.2.2, nav2_costmap_2d 1.3.14, pcl_ros 2.6.5, pointcloud_to_laserscan 2.0.2).
- `MAX_JOBS=16` respected (4 workers x `-j4`, then 3 x `-j6`). Every GPU step ran under `ulimit -c 0` and `timeout`.

### Build at 129d61b (rc 0, 1 min 45 s, with the fmt workaround; without it, the two gtests fail as above)

```
source <job>/env.sh && source <job>/ws/install/setup.bash
colcon build --parallel-workers 3 --base-paths src --build-base build --install-base install \
  --packages-select autoware_cuda_pointcloud_preprocessor autoware_ground_segmentation_cuda autoware_probabilistic_occupancy_grid_map \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=/usr/bin/python3 -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DAUTOWARE_CUDA_USE_HIP=ON -DBUILD_TESTING=ON "-DCMAKE_EXE_LINKER_FLAGS=-Wl,--no-as-needed -L/usr/lib/x86_64-linux-gnu -l:libfmt.so.9 -Wl,--as-needed"
```
All three configure with `cuda was not found, building <pkg> with HIP 7.17.26434`. The code objects in all three device libraries are `amdgcn-amd-amdhsa--gfx1100` only.

### Tests (logs in `<job>/logs/`; probes in `<job>/agent_space/probes/`)

- **Preprocessor gtests**, `colcon test --packages-select autoware_cuda_pointcloud_preprocessor --ctest-args -R test_cuda --repeat until-fail:20`: test_cuda_combine_cloud_handler 8/8 and test_cuda_pointcloud_preprocessor 20/20, 20 `[  PASSED  ]` blocks each, "100% tests passed". `AMD_LOG_LEVEL=3`: `Gfx Major/Minor/Stepping: 11/0/0, Device ID: 0x7449`, 1080 `hipLaunchKernel`.
- **Occupancy grid** (out of tree, `harness/occupancy_grid_map`; this environment needs `-DCMAKE_PROJECT_INCLUDE` with `enable_language(C)` + `find_package(MPI COMPONENTS C)`, because the harness's bare `find_package(PCL)` pulls VTK's MPI target), `--repeat until-fail:20`:
  - test_utils, costmap_unit_tests, fusion_policy_unit_tests, test_pointcloud_based_method (GPU node) and test_ogm_geometry: 20/20 each.
  - test_synchronized_grid_map_fusion_node failed on its 4th repetition. Run alone: 9 of 40 pass. `IndexError: list index out of range` at `self.msg_buffer[-1]`: no fused grid arrived.
  - Cause: upstream's test publishes immediately after creating its publishers and never waits for discovery, so the first frames are lost. A copy that only waits until both publishers and the output subscription match (`agent_space/ogm_fusion/test_fusion_matched.py`) passes 20/20 with the expected values (1, 99, 50; unknown fusion 1, 99, 50).
  - The fusion node launches no kernel; it links the HIP library only because `ament_auto` links every dependency.
  - So this is an upstream test race that this host's load exposes, not a port fault. Upstream has these tests disabled anyway (#7724). Not registered.
- **Ground segmentation**, wave32 confirmation (`harness/ground_segmentation` against the installed 129d61b library):
  - `./gs_fixed 20 <seed>`, seeds 7 / 11 / 23: 60 of 60 runs give 0 label mismatches against the CPU reference, 0 missing, and are identical to run 0.
  - Label hashes `04516cba11e18f95`, `7cd4bb48f4483e7f`, `957f6d786c501316`: identical to the wave64 runs. Seed 7: 150,516 ground, 4,848 non-ground, 7,832 box-filtered.
  - Naive variant (`gs_naive 3 7`): 0 mismatches, hash `04516cba11e18f95`. On a 32-wide wavefront each 32-thread group is a whole wavefront, so the undone fix is harmless here (on wave64 the same binary gives 66,910 mismatches).
  - Debug mask check (`-UNDEBUG -O1`, `__hip_check_mask` on, fork kernel source): pass, hash `04516cba11e18f95`. The same build with `FULL_MASK` forced to 64-bit all-ones also passes on wave32: `__ballot_sync` first trims the mask to the wavefront (`__hip_adjust_mask_for_wave32`). The trap the wave64 validator saw is wave64-only.
- **Each node end to end** (plain `PointCloud2` in and out; this environment needs a Fast DDS profile with a 64 MiB shared-memory segment, see the lesson below):
  - `cuda_voxel_grid_downsample_filter_node`:
    - 32x16x8 grid (24,576 points, 6 per voxel, shuffled): 4096 outputs, one per voxel, max centroid error 1.75e-6: PASS.
    - 40x25x8 grid (8000 voxels): 27,601 outputs. That equals the upstream radix `end_bit` model for this point order (stable sort on the low 12 bits, count runs), so it is upstream's bug (`cuda-voxel-downsample-radix-end-bit`), not the port's.
  - `cuda_pointcloud_preprocessor_node` vs a float32 numpy model of its kernels (stable ring sort, transform, negative crop box, 2D undistortion, ring outlier filter). Scene: 32 rings x 1800 steps over a 100 ms sweep (PointXYZIRCAEDT, rings shuffled), 15 spikes and 3 zero-distance returns per ring, static TF base_link->lidar (1.0, 0.5, 2.0, yaw 30 deg), `use_imu:=false`, 200 Hz twist.
    - vx 0: 39,944 of 57,600 points, the same points in the same order as the model, max error 1.91e-6 m.
    - vx 10 m/s: 39,749 points, max error 2.86e-6 m.
    - vx 0 repeated: identical.
    - PASS.
  - `cuda_concatenate_and_time_sync_node` vs upstream's CPU node, two XYZIRC lidars (8192 points each, id in intensity/channel, static TFs at +-40 deg yaw):
    - Stationary: max GPU-vs-CPU difference 3.81e-6 m, ids one to one, return types equal.
    - vx 5 m/s with `lidar_r` 40 ms late: both shift `lidar_r` by +0.200 m and leave `lidar_l` in place; max difference 3.81e-6 m.
    - PASS.
  - `cuda_polar_voxel_noise_filter_node` vs the CPU node (83,000 points: 4 dense rings, 3,000 isolated points, mixed return types and intensities; shipped parameter file): identical point sets on seeds 3, 11 and 29 (62,206 / 62,021 / 62,286 kept). PASS.
  - `cuda_polar_voxel_outlier_filter_node` vs the CPU node:
    - Seeds 3 and 11: identical (71,884 / 71,775).
    - Seed 29: GPU 71,843 vs CPU 71,846. The 3 CPU-only points are deterministic over 3 repeats and reproduce in an 825-point neighbourhood.
    - Traced (`agent_space/probes/edge29.py`, `probe_polar_tiny.py`): point 59759 lies 3.9e-6 voxel units below an azimuth edge (az/res = 156.999996 with res = 2*pi/359 after `adjust_resolution_to_circle`).
      - The CPU node rounds the double azimuth to float and divides it by the double resolution, so the point falls in voxel 156, beside 61292. Two primary returns: the CPU keeps 59759, 61292 and 56041.
      - The GPU kernel rounds the quotient to float before `floorf`, giving exactly 157.0, so the point is alone in voxel 157 and dropped. A correctly rounded float atan2 gives the same 157.
    - So this is upstream's float kernel path (the same on CUDA), not GPU math error. It is the edge-rounding class of the wave64 round (radial axis there, azimuth here).
    - A whole-frame model of both nodes (`model_outlier_full.py`) predicts the node counts exactly on all three seeds (CPU-only 0 / 0 / 3).
    - The kernel uses no warp-level operation, so the wavefront width plays no part.
  - `cuda_scan_ground_segmentation_filter_node` (shipped parameter file), harness scenes for seeds 7, 11 and 23 (`gs_fixed dump`): ground and non-ground sets equal the CPU reference exactly (seed 7: 150,516 / 4,848), no duplicates. PASS.
  - **Component container** (`agent_space/probes/container.launch.py`):
    - Preprocessor loaded first: ground segmentation passes on seeds 7 and 11, and the preprocessor probe passes all three cases.
    - Ground segmentation loaded first: `Failed to find class with the requested plugin name 'autoware::cuda_pointcloud_preprocessor::CudaPointcloudPreprocessorNode'`, the registered upstream issue `autoware-gs-component-preloads-preprocessor-components`.
  - **Occupancy grid, projective map** (`OccupancyGridMapProjectiveBlindSpot`, scan origin 1.8 m above base_link, `agent_space/ogm_proj/test_ogm_proj.py`):
    - All five `map_projective::*` kernels launch, 5 frames each.
    - Wall cells 99, behind and side cells 50, free cells (1) from 2 to 5.5 m, the 5.5-6 m cell and 6-9 m unknown (50). Matches round 1's hand computation and the wave64 run.
- **Non-GPU tests**, full `colcon test` of the three packages: 213 results, 0 failures, 0 errors.
  - copyright, cpplint, lint_cmake and xmllint pass (xmllint runs here: 6 and 3 checks).
  - cppcheck is skipped by `ament_cppcheck` (Ubuntu's cppcheck 2.13.0 is on its slow-version list: the 64 skips). With `AMENT_CPPCHECK_ALLOW_SLOW_VERSIONS=1` it fails to start: the relocated deb looks for `std.cfg` under its compiled-in `/usr/lib/x86_64-linux-gnu/cppcheck`. That is an environment gap, as in every earlier round.
  - Ground segmentation registers no tests.
- **`ldd -r`** over every stage-1 library and executable: 0 undefined symbols, except the 4 cuda_blackboard symbols in `libcuda_ground_segmentation_lib.so` that round 2 recorded.

### Gates

- CUDA compile: not run here (no nvcc on this host). Still owed at 129d61b, as the wave64 validation says.
- `jargon.py --port autoware_universe`: clean (after `git fetch origin main:main` in the fork clone; the tool needs the local `main`).
- ROCm README sections present in all three packages, but the documented command does not build with tests (above).
- Fork clone clean at 129d61b (`git status --porcelain` empty).

## Lesson for cuda-to-rocm: ld.lld rejects underlinked g++ shared libraries that GNU ld accepted

Promoted to cuda-to-rocm/references/build-cmake-link.md in 9d8549ee.

For `references/build-cmake-link.md`. A HIP executable links with the ROCm SDK's clang, and the TheRock SDK's clang uses ld.lld. ld.lld rejects any undefined symbol in a linked shared library that no input on the link line defines (`undefined reference ... (disallowed by --no-allow-shlib-undefined)`). The CUDA build links the same executable with GNU ld, which accepts it. A host library that uses a dependency without linking it (no `NEEDED` entry, e.g. a g++-built library calling fmt) therefore breaks only the ROCm link, and only for executables that link it directly (here, unit tests). Diagnose with `readelf -d <lib> | grep NEEDED`. Confirm with `-DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=bfd`: if GNU ld links it, the library is underlinked. The proper fix is to link the dependency to that library. Otherwise add it to the affected HIP targets in the build files, guarded to the HIP build. A linker flag in a validation recipe is not a fix. (autoware_universe, TheRock ROCm 10.2, Ubuntu noble libfmt 9.1.)

## Lesson for moat-porting: ROS 2 from debs, three more traps

Promoted to moat-porting/SKILL.md in 9d8549ee.

Extends `## Lesson for moat-porting: ROS 2 from debs on a fleet host with no root`.
- **ROCm runtime shadowing.** When symlinking host libraries into the unpacked tree, skip the host's Ubuntu ROCm runtime (`libhsa-runtime64.so.1`, `libamdhip64.so.5`, `libhsakmt.so.1`), and put `$ROCM_SDK/lib` first in `LD_LIBRARY_PATH`. Otherwise GNU ld resolves `libamdhip64.so.7`'s dependency against ROCm 5.7's `libhsa-runtime64.so.1` and fails with `undefined reference to hsa_amd_vmem_*@ROCR_1`. CMake package configs in the tree also compute their prefix from their own location, so their libraries must exist there: symlinking the host's `.so` files in is what makes `fmt::fmt` and the like resolve.
- **Fast DDS shared-memory limit.** A best-effort subscriber silently drops any message over about 500 KB on localhost, because Fast DDS's default shared-memory segment is 512 KB. A 48,000-point PointCloud2 never arrives, which looks like a node that publishes nothing. Use a profile (`FASTRTPS_DEFAULT_PROFILES_FILE`) with an SHM transport of `segment_size` 64 MiB plus UDPv4 and `useBuiltinTransports false`.
- **Relocated cppcheck.** The cppcheck deb cannot run from a relocated tree: `std.cfg` is looked up under the compiled-in `/usr/lib/x86_64-linux-gnu/cppcheck`. Also, `ament_cppcheck` skips cppcheck 2.13 unless `AMENT_CPPCHECK_ALLOW_SLOW_VERSIONS` is set.

## Porter round 5 (2026-11-24, porter agent, linux-gfx942 fleet job; AMD Instinct MI300X, HIP_VISIBLE_DEVICES=3 pinned by the dispatcher)

Requested by Jeff Daily: make the README's documented ROCm build work with tests enabled (the linux-gfx1100 docs-gate failure at 129d61b), with the workaround in the build files, guarded to ROCm, and the CUDA link lines unchanged; prove it from an empty workspace on Ubuntu's packaged libfmt; check the other two packages' tests the same way. Stage 1 only; surface.json untouched. Fork `moat-port` = `129d61b` + 3 commits, head **`fc79489cfa73487ee4a497ce6940e609f528910f`**, pushed (plain push). **This host has no nvcc** (no `/opt/conda/envs`, no `/usr/local/cuda`): no CUDA compile was run. Every edit is inside `if(NOT CUDA_FOUND)` (HIP branch) or `if(USE_HIP)`, so by reading nothing a CUDA configure, compile or link sees changed.

### Two failures, not one

Run as documented (no `-DAUTOWARE_CUDA_USE_HIP=ON`, which the README only asks for on machines that also have CUDA), the build fails before it reaches the link error gfx1100 recorded. Earlier rounds and both validators always passed `-DAUTOWARE_CUDA_USE_HIP=ON`, which skips `find_package(CUDA)`, so nobody had run the command exactly as written:

1. **Generate fails (preprocessor and ground segmentation).** On a machine without CUDA, `find_package(CUDA)` (FindCUDA, "CUDA_TOOLKIT_ROOT_DIR not found") leaves `CUDA_LIBRARIES` = `CUDA_CUDART_LIBRARY-NOTFOUND` and `CUDA_INCLUDE_DIRS` = `CUDA_TOOLKIT_INCLUDE-NOTFOUND`. The preprocessor links `${CUDA_LIBRARIES}` into `cuda_pointcloud_preprocessor` and both gtests and adds `${CUDA_INCLUDE_DIRS}` to `test_cuda_combine_cloud_handler`; ground segmentation links `${CUDA_LIBRARIES}` into `cuda_ground_segmentation`. CMake: "The following variables are used in this project, but they are set to NOTFOUND ... CUDA_CUDART_LIBRARY (ADVANCED) linked by target test_cuda_pointcloud_preprocessor ..." (`<job>/logs/readme-base.log`, at 129d61b). In that run ground segmentation is never configured, because its dependency failed first; its own failure was observed separately, at 129d61b on top of the fixed preprocessor: "... set to NOTFOUND ... linked by target cuda_ground_segmentation" (`<job>/logs/readme-gs-old.log`). The occupancy grid uses both only inside `if(CUDA_FOUND)` and built.
2. **The gtests do not link (preprocessor), gfx1100's failure.** With only fix 1 applied (scratch copy, `<job>/logs/readme-novars.log`): `ld.lld: error: undefined reference: fmt::v9::vprint(...)`, `throw_format_error`, `locale_ref::get`, `is_printable`, each `>>> referenced by .../libdistortion_corrector_core.so (disallowed by --no-allow-shlib-undefined)`, for both test executables, exactly as on gfx1100. Where fmt comes from: `distortion_corrector.hpp` includes `sophus/se3.hpp`, which includes fmt; `distortion_corrector_core` links neither Sophus nor fmt (`readelf -d`: autoware_utils_math, memory_utils, libstdc++, libm, libgcc_s, libc; `nm -D --undefined-only` lists 5 fmt symbols). GNU ld resolves them because `libautoware_utils_debug.so`, also on the test link line, has `NEEDED libfmt.so.9` and GNU ld reads dependencies of shared libraries; ld.lld does not.

### What changed on the fork

- `37ff42215` `[ROCm] Build the preprocessor with HIP when CUDA is absent`: `set(CUDA_LIBRARIES "")` and `set(CUDA_INCLUDE_DIRS "")` right after `set(USE_HIP TRUE)`.
- `09f6d52dd` `[ROCm] Link fmt into the preprocessor gtests on ROCm`: inside the second `if(BUILD_TESTING)` block, `if(USE_HIP)` -> `find_package(fmt REQUIRED)` and `target_link_libraries(<test> fmt::fmt)` for both gtests.
- `fc79489cf` `[ROCm] Build ground segmentation with HIP when CUDA is absent`: `set(CUDA_LIBRARIES "")` in its HIP branch.

Why this form of the fmt fix (of the validator's two candidates): linking fmt to `distortion_corrector_core` is the root fix but changes that library's link line on CUDA too, and it belongs to another package (another upstream PR under Q4 = iii); Jeff asked for the CUDA link lines unchanged. A third option, `-Wl,--allow-shlib-undefined` on the two tests, needs no new `find_package`, but it switches off the check for every library on those link lines; linking the one missing library keeps the check and gives the tests a real `NEEDED libfmt.so.9`. fmt is present wherever this package builds: autoware_utils, a dependency of this package, links it (`libautoware_utils_debug.so` has `NEEDED libfmt.so.9`), and the undefined references exist only when Sophus uses fmt. No `package.xml` entry was added: `test_depend` has no CMake effect here (`ament_auto_find_build_dependencies` finds only build and buildtool dependencies), and fmt reaches every install through sophus and spdlog; a reviewer may ask for `<test_depend>fmt</test_depend>` as documentation.

`python3 utils/jargon.py --port autoware_universe`: clean (after `git fetch origin main:main` in the fork clone). `utils/prose.py` on the three message bodies: clean.

### Environment (job directory only; nothing shared on the host changed)

- TheRock ROCm 10.2.0 into `$FLEET_VENV`: `"$FLEET_VENV/bin/pip" install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx942]==10.2.0'`, `rocm-sdk init`; HIP 7.17.26434, `rocm-sdk version` 10.2.0. (The fleet guard refuses the same pip command spelled with the venv's literal path instead of `$FLEET_VENV`.)
- **fmt from Ubuntu noble's packages**, not a source build: `apt-get download libfmt9 libfmt-dev` (9.1.0+ds1-2), `dpkg-deb -x` both, copied into `<job>/deps/prefix` (so `lib/x86_64-linux-gnu/libfmt.so.9.1.0` and its CMake config); Sophus and every later build found it there (`fmt_DIR=<job>/deps/prefix/lib/x86_64-linux-gnu/cmake/fmt`).
- Everything else is the round-4 recipe (`<job>/agent_space/setup_env.sh`, `build_deps.sh`; sources copied from the round-4 job): 16 system libraries in 441 s, ROS 2 Jazzy underlay, the 74-package overlay, 1060 s total, all rc 0. `autoware_cuda_utils` from AMD-Ecosystem/autoware_cuda `992d7034b5396900593126e8f19a1982ae7bc682` (`-- cuda is not found, building autoware_cuda_utils with HIP 7.17.26434`), cuda_blackboard `9e0fb865cd2e38dcc0db5e0e55497f40fb71f733` (`-- cuda was not found, building cuda_blackboard with HIP 7.17.26434`), both cloned and built in the job's `aw_ws`. `autoware_pointcloud_preprocessor` (which holds `distortion_corrector_core`) is built from the fork tree with g++ in the overlay. `MAX_JOBS=48` respected (6 workers x `-j8`; README builds `-j16`). Every GPU step under `ulimit -c 0` and `timeout`.

### Proof: the README commands from an empty workspace, tests enabled

Driver `<job>/agent_space/readme_build.sh <fork tree> <workspace>`: removes and recreates the workspace, links the three packages into `src/`, sources the environment, then runs each package README's command in turn, exactly as written except the ROCm prefix (the TheRock SDK is not in `/opt/rocm`; the README says to put the prefix in `CMAKE_PREFIX_PATH`):
```
colcon build --packages-up-to <package> --cmake-args -DCMAKE_PREFIX_PATH=$ROCM_SDK -DCMAKE_HIP_ARCHITECTURES=gfx942
```
for `autoware_cuda_pointcloud_preprocessor`, `autoware_ground_segmentation_cuda`, `autoware_probabilistic_occupancy_grid_map`. No build type, no `AUTOWARE_CUDA_USE_HIP`, no linker flag; `BUILD_TESTING` is colcon's default ON.
- At 129d61b (`<job>/ws_base`): preprocessor and ground segmentation fail (generate, failure 1); occupancy grid rc 0.
- At 129d61b + fix 1 only (scratch): preprocessor fails (link, failure 2); ground segmentation not reached (its dependency failed); occupancy grid rc 0.
- Ground segmentation at 129d61b on top of the fixed preprocessor (scratch, `<job>/logs/readme-gs-old.log`): generate fails on `CUDA_LIBRARIES` (failure 1).
- At the pushed head (`<job>/ws_fix`, `<job>/logs/readme-fix.log`): **all three rc 0**, each `cuda was not found, building <pkg> with HIP 7.17.26434`. Both gtests carry `NEEDED libfmt.so.9`; `ldd -r` on each: 0 undefined symbols.
- Lint in that workspace: copyright, cpplint, lint_cmake pass; cppcheck errors (binary not installed, the environment gap of every round). Ground segmentation registers no tests.

### The gtests in the README build: one upstream assert

`colcon test --packages-select autoware_cuda_pointcloud_preprocessor --ctest-args -R test_cuda --repeat until-fail:20` in `ws_fix`: test_cuda_combine_cloud_handler 8/8, 20 times. test_cuda_pointcloud_preprocessor aborts on its first run in `UndistortionLeavesXyzirctTimeStampsUntouched`: `undistort_kernels.cu:234: ... setupTwist2DStructs(...): Assertion 'twist_global_stamp_nsec > pointcloud_stamp_nsec' failed.` The test sends a twist at 1 s 0 ns and the cloud is stamped 1 s 0 ns (`make_twist(0, 1)`, `cloud.header.stamp.sec = 1`), so the stamps are equal and upstream's "by construction" assert fails. The README command sets no build type, so `NDEBUG` is not defined; every earlier round built Release, which compiles the assert out. Neither the test nor the kernel file is changed by the port (`git diff 6cea1ac -- test src/cuda_pointcloud_preprocessor/undistort_kernels.cu` is empty), the assert is host code, and FindCUDA adds no `NDEBUG` with an empty build type, so a CUDA build aborts identically. The other 19 tests pass, 3 runs of `--gtest_filter=-*UndistortionLeavesXyzirctTimeStampsUntouched`. Registered `autoware-undistort-test-trips-stamp-assert` (other; reporting upstream is a person's call).

**Decision for Jeff (not taken; nothing depends on it in this round):** what the README build should do about this upstream test.
- (a) Leave the READMEs as they are. The build works as documented, and the abort is upstream's, in a build type upstream does not document. Recommended for this port.
- (b) Add `-DCMAKE_BUILD_TYPE=Release` to the three ROCm README blocks. That matches Autoware's documented source build (`colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release`), and the tests then pass. It is a documentation-only delta.
- (c) Send upstream a separate test fix (e.g. the first twist 1 ns after the cloud stamp). This is a shared change outside the port's scope, and a person decides whether to send it.

### The other two packages' tests

- Ground segmentation registers no tests (lint only), so with tests enabled the documented build compiles nothing more; it is fixed above for the generate failure.
- The occupancy grid's tests are commented out upstream (#7724), so the documented build compiles no test there. As a check, they were uncommented in a scratch copy (not on the fork) and built with the README command (`<job>/logs/readme-ogm-tests*.log`). Generate failed on `${CUDA_LIBRARIES}` in `test_utils` (the same FindCUDA leftover). With that variable emptied as above, `costmap_unit_tests` and `fusion_policy_unit_tests` build (the latter links through the HIP link driver, with no lld error), and `test_utils` fails to compile: `test/test_utils.cpp` is compiled by g++ and reaches `cuda_pointcloud.hpp` (`cudaMemcpyAsync`, `cudaMemcpyHostToDevice`, a discarded `hipError_t` under `-Werror`), which only the HIP sources' force-included mapping serves. Upstream keeps these tests disabled, so this is not a break of the documented build, and porting tests upstream disabled is out of this round's scope. Registered `autoware-ogm-tests-hip-when-reenabled` for when upstream re-enables them. The out-of-tree harness (`harness/occupancy_grid_map`) remains how they are run here.

### For the reviewer and validators

- Review `129d61b...fc79489cf` (3 commits, CMake only).
- Validators: build with the README command from an empty workspace (as above), and run the GPU tests and node probes. Run the preprocessor gtests either from a Release build or with the upstream test above excluded, and record which. A wave32 run should check the same README command; gfx1100's earlier README reproduction must have passed `-DAUTOWARE_CUDA_USE_HIP=ON`, because without it the generate step fails first.

## Lesson for cuda-to-rocm: FindCUDA leaves NOTFOUND variables behind on a machine without CUDA

Promoted to cuda-to-rocm/references/build-cmake-link.md in 9d8549ee.

For `references/build-cmake-link.md`. When a CMake project calls the legacy `find_package(CUDA)` and falls back to a HIP branch on `NOT CUDA_FOUND`, FindCUDA on a machine with no CUDA still leaves `CUDA_LIBRARIES` (`CUDA_CUDART_LIBRARY-NOTFOUND`) and `CUDA_INCLUDE_DIRS` (`CUDA_TOOLKIT_INCLUDE-NOTFOUND`) set. Any target line shared by both backends that uses them (`target_link_libraries(t ${CUDA_LIBRARIES} ...)`, often in tests) makes the generate step fail: "The following variables are used in this project, but they are set to NOTFOUND". The failure does not appear when the configure skips `find_package(CUDA)` (for example under a "use HIP even if CUDA is found" option), so a port tested only that way can ship a documented command that fails. Empty every FindCUDA result variable that a line shared by both backends uses (here `CUDA_LIBRARIES` and `CUDA_INCLUDE_DIRS`; FindCUDA leaves its other library results, such as `CUDA_CUBLAS_LIBRARIES`, NOTFOUND too) on the HIP branch, or move those lines into the CUDA branch, and test the build command exactly as documented, on a machine without CUDA. (autoware_universe, CMake 3.31, FindCUDA under CMP0146 OLD.)

## Review 2026-11-24, round 5 delta (reviewer, linux-gfx942 fleet job; delta `129d61b...fc79489cf`, 3 commits, CMake only)

pr-review skill, local-branch mode, run in the same job as Porter round 5. Independence came from a read-only child check (its own read of the delta, FindCUDA.cmake 3.31, the ament gtest macros, the build trees and logs, the commit messages and the notes), and every point was re-verified by hand. **Verdict: pass.** The code delta has no findings. Two commit-message Test Plans are inaccurate. They cannot be fixed by a new commit, so they are recorded below for the person preparing the per-package PRs, as in the round-4 review. Four inaccuracies in the Porter round 5 notes and the new lesson were corrected in place before this verdict (listed at the end).

### For the person preparing the per-package PRs (not a porter action; no amend or force-push on the branch)

1. **`09f6d52dd` Test Plan fails as written.** It runs `colcon test ... --ctest-args -R test_cuda` after the README build, which sets no build type. `-R test_cuda` also runs `test_cuda_pointcloud_preprocessor`, whose upstream test `UndistortionLeavesXyzirctTimeStampsUntouched` aborts on upstream's assert without `NDEBUG` (`<job>/logs/fix-gtests.log`; deferral `autoware-undistort-test-trips-stamp-assert`). Corrected plan: add `-DCMAKE_BUILD_TYPE=Release` to the build line (as Autoware's documented source build does), or wait for Jeff's README decision in Porter round 5.
2. **`37ff42215` Test Plan does not pass at that commit alone.** It builds with tests on, and the gtests fail to link until `09f6d52dd` (`<job>/logs/readme-novars.log`). When the per-package split (ruling Q4 = iii) folds the two preprocessor commits together, this disappears. Otherwise say the plan applies to the series.

Options, as in round 4: (a) correct both when splitting per package at PR preparation (recommended); (b) a porter reverts and re-applies with corrected messages, which adds history and a revalidation; (c) leave them, not recommended, since the text is upstream-visible.

### Checked and not a finding (so the next round does not redo it)

- **Guarding.** Every added line is after `set(USE_HIP TRUE)` inside `if(NOT CUDA_FOUND)` (preprocessor `CMakeLists.txt:30-32`, ground segmentation `:25-26`) or inside `if(USE_HIP)` (preprocessor `:278-284`).
  - CUDA found: no line reached, so configure, compile and link lines are unchanged.
  - CUDA present with `AUTOWARE_CUDA_USE_HIP=ON`: `find_package(CUDA)` is skipped and the variables were already undefined.
  - This host has no nvcc, so this rests on reading. The CUDA compile check is owed at fc79489 on the mi355 host, as it already was at 129d61b.
- **FindCUDA variables.** `CUDA_LIBRARIES` and `CUDA_INCLUDE_DIRS` are normal variables in CMake 3.31's FindCUDA (built with `list(APPEND)`, and from the cached `CUDA_TOOLKIT_INCLUDE`), so empty normal variables override them. No other FindCUDA result is used on a HIP-reachable line: `CUDA_VERSION` only builds `CUDA_NVCC_FLAGS`, which HIP never reads, and an empty value compares false. No config found by `ament_auto_find_build_dependencies` sets `CUDA_LIBRARIES` again. The occupancy grid uses them only under `if(CUDA_FOUND)` and in the commented-out test block.
- **Both failures observed.**
  - Preprocessor generate: `readme-base.log`. Ground segmentation generate: `readme-gs-old.log`, run by the reviewer (it was hidden behind the preprocessor in the porter's runs).
  - The fmt link failure: `readme-novars.log`. All three pass at fc79489 (`readme-fix.log`).
- **fmt fix.** It sits after both `ament_add_gtest` calls. Every earlier link of the two targets uses the plain signature (`ament_add_gtest_executable`, `ament_target_dependencies` with no keyword, the explicit calls), so the added plain calls are legal. The causal chain is verified: `libdistortion_corrector_core.so` has no libfmt NEEDED and 5 undefined fmt symbols, and `libautoware_utils_debug.so` (`NEEDED libfmt.so.9`) is on the link line. Linking the one library keeps lld's check, where `--allow-shlib-undefined` would drop it. `find_package(fmt REQUIRED)` cannot fail where autoware_utils is installed, because autoware_utils links fmt. `fmt::fmt` adds `-DFMT_SHARED` to the two test compiles, which is harmless.
- **Commit hygiene.** Titles 58/52/61, `[ROCm]` right (HIP-branch-only changes), AI disclosure, fenced Test Plans, no trailer, ASCII. `jargon.py --port`: clean; `prose.py`: clean. The claims about which targets use the variables match the file (`:195-196`, `:250-254`, `:267-270`; ground segmentation `:128-129`).
- **Notes corrected before this verdict.** In Porter round 5, ground segmentation's generate failure is now cited from its own observed run, and "fix 1 only" now says ground segmentation was not reached. The fmt-presence argument now rests on autoware_utils, not Sophus. In the lesson, "every FindCUDA result variable a shared line uses" replaces "the two variables", "does not appear" replaces "works", and an article is fixed.

## Validation 2026-11-24 (validator, linux-gfx942 fleet job; AMD Instinct MI300X gfx942, Device ID 0x74a1, HIP_VISIBLE_DEVICES=3 pinned by the dispatcher; fork `moat-port` at fc79489cfa73487ee4a497ce6940e609f528910f)

Verdict: **completed** (wave64). This is a full run on the **documented build**, the package READMEs' command run from an empty workspace, not the earlier rounds' Release + `AUTOWARE_CUDA_USE_HIP=ON` + linker-flag recipe. Every GPU test passes, every node runs end to end, and the ground-segmentation reference comparison is exact. Three results deviate, each known and upstream, each reproduced exactly as recorded before (below). The fork clone is clean at the head.

### Environment

As in `## Porter round 5` (same job). TheRock ROCm 10.2.0 in `$FLEET_VENV` (HIP 7.17.26434), no system ROCm. Ubuntu noble's libfmt9/libfmt-dev 9.1.0. `autoware_cuda_utils` from AMD-Ecosystem/autoware_cuda `992d7034b5396900593126e8f19a1982ae7bc682`, cuda_blackboard `9e0fb865cd2e38dcc0db5e0e55497f40fb71f733`, both built in the job's `aw_ws`. `MAX_JOBS=48`. Every GPU step under `ulimit -c 0` and `timeout`.

### Build

`<job>/agent_space/readme_build.sh <fork> <job>/ws_val` (wrapped in `utils/timeit.sh ... compile`), on a new empty workspace. The three README commands in turn, `colcon build --packages-up-to <pkg> --cmake-args -DCMAKE_PREFIX_PATH=$ROCM_SDK -DCMAKE_HIP_ARCHITECTURES=gfx942`, with no build type, no `AUTOWARE_CUDA_USE_HIP`, no linker flag, and tests on (colcon's default). All rc 0 (1 min 28 s, 47 s, 29 s), each `cuda was not found, building <pkg> with HIP 7.17.26434`. The device code in all three device libraries is `amdgcn-amd-amdhsa--gfx942` only. `ldd -r` over the 23 stage-1 libraries, node executables and gtests: 0 undefined symbols, except the 4 cuda_blackboard symbols in `libcuda_ground_segmentation_lib.so` recorded since round 2. Both gtests have `NEEDED libfmt.so.9`.

A second build with the same command plus `-DCMAKE_BUILD_TYPE=Release` (`<job>/ws_rel`) also rc 0. It is used only for the full gtest run below.

### Tests (driver `<job>/agent_space/validate_all.sh`, wrapped in `utils/timeit.sh ... test`; logs `<job>/logs/val-*.log`)

- **Preprocessor gtests** (`<job>/val/test_pre.sh`):
  - Documented build: test_cuda_combine_cloud_handler 8/8, 20 of 20 runs. test_cuda_pointcloud_preprocessor 19/19, 20 of 20 runs, excluding `UndistortionLeavesXyzirctTimeStampsUntouched`. Run alone, that test aborts on upstream's `undistort_kernels.cu:234` assert (equal twist and cloud stamps; the build has no `NDEBUG`; deferral `autoware-undistort-test-trips-stamp-assert`, identical on CUDA).
  - Release build, `colcon test --packages-select autoware_cuda_pointcloud_preprocessor --ctest-args -R test_cuda --repeat until-fail:20`: 20/20 and 8/8, 20 `[  PASSED  ]` blocks each, "100% tests passed".
  - `AMD_LOG_LEVEL=3`: Device ID `0x74a1`, 1014 `hipLaunchKernel` in the 19-test run.
- **Occupancy grid** (upstream tests disabled, #7724; built out of tree from the fork's test sources, `harness/occupancy_grid_map`, against the documented build's install), `--repeat until-fail:20`: "100% tests passed, 0 tests failed out of 6". The six: test_utils, costmap_unit_tests, fusion_policy_unit_tests, test_pointcloud_based_method (GPU node), test_synchronized_grid_map_fusion_node and test_ogm_geometry.
  - **`test_synchronized_grid_map_fusion_node`**: known upstream test race on a CPU-only node (it publishes before discovery completes; recorded on the Radeon host, 31 failures in 40 runs there). Not changed by this port. Here it failed **0 times in 60 runs**: 20 inside the repeat run above, and 40 alone (`ctest -R test_synchronized_grid_map_fusion_node`, `ROS_DOMAIN_ID=64`, nothing else running).
- **Ground-segmentation reference comparison** (`harness/ground_segmentation`, built against the documented build's `libcuda_ground_segmentation_lib.so`):
  - `./gs_fixed 20 <seed>` for seeds 7, 11 and 23: 60 of 60 runs with 0 label mismatches, 0 missing, and identical to run 0. Label hashes `04516cba11e18f95`, `7cd4bb48f4483e7f` and `957f6d786c501316`, identical to every earlier round and to wave32.
  - Naive wave64 variant (`gs_naive 3 7`): 66,910 mismatches, all in the 180 odd sectors, hash `53c7d5f9646c3315`, unchanged.
  - Scenes regenerated with `gs_fixed dump <seed>` are byte-identical to the earlier rounds' copies.
- **Each node end to end** (plain `PointCloud2` in and out; probes in `<job>/agent_space/`; the nodes ran with asserts enabled, and none fired):
  - `cuda_voxel_grid_downsample_filter_node`:
    - 32x16x8 grid: 4096 of 4096 voxels, max centroid error 1.74e-6: PASS.
    - 40x25x8 grid: 27,548 outputs for 8,000 voxels (probe rc 1). This is the upstream radix `end_bit` bug (`cuda-voxel-downsample-radix-end-bit`), the exact count of every earlier wave64 round.
  - `cuda_pointcloud_preprocessor_node` vs the numpy kernel model:
    - vx 0: 54,839 of 57,600 (2,111 cropped, 806 ring outliers).
    - vx 10 m/s: 54,837.
    - Max error 3.81e-6 m in both: PASS.
  - `cuda_concatenate_and_time_sync_node` vs upstream's CPU node:
    - Stationary: max GPU-vs-CPU 0.
    - vx 5 m/s with `lidar_r` 40 ms late: both shift `lidar_r` by +0.200 m; max difference 3.81e-6 m.
    - PASS.
  - `cuda_polar_voxel_noise_filter_node` vs the CPU node: identical sets on seeds 3, 11 and 29 (66,373 / 66,442 / 66,259): PASS.
  - `cuda_polar_voxel_outlier_filter_node` vs the CPU node:
    - Seeds 3 and 11: identical (47,064 / 46,925).
    - Seed 29 (probe rc 1): 47,007 on both with the same one-point swap as every earlier round (only-GPU point at r/0.5 = 119.8436, only-CPU point at az/res = 336.3876). This is the float-versus-double voxel-edge rounding traced in rounds 1-4: upstream design, the same on CUDA.
  - `cuda_scan_ground_segmentation_filter_node` (shipped parameter file), seeds 7, 11 and 23: ground and non-ground sets equal the CPU reference exactly, no duplicates: PASS.
  - Component container (preprocessor and ground segmentation, the working load order, `container_prefirst.launch.py`): ground segmentation passes twice and the preprocessor once. The other load order is the registered upstream issue `autoware-gs-component-preloads-preprocessor-components`.
  - Occupancy grid, projective map (`agent_space/ogm_proj/test_ogm_proj_v.py`): 25 `map_projective::*` kernel launches (5 kernels x 5 frames). The cell assertions pass (wall 99, behind and side 50, free to 5.5 m): OK.
  - Occupancy grid, pointcloud-based node: test_pointcloud_based_method and test_ogm_geometry above.
- **Non-GPU tests**, `colcon test` of the three packages excluding the gtests: copyright, cpplint and lint_cmake pass. The only errors are the two cppcheck results ("Could not find 'cppcheck' executable", the environment gap of every round). Ground segmentation registers no tests.

### Gates

- **CUDA compile: not run. This host has no nvcc** (no `/opt/conda/envs`, no `/usr/local/cuda`). The last real nvcc check is at 9574fe1. Since then the CUDA-visible change is `bb4cd9a` (one copy-kind argument). `41440f4` and this round's three commits are HIP-branch-only CMake, and the rest are README, comment and HIP-header edits. The check is owed at fc79489 on the mi355 host before this is brought to Jeff.
- Documentation: every package README's ROCm command builds from an empty workspace with tests enabled (above). Jeff's README build-type question is in Porter round 5.
- `jargon.py --port autoware_universe`: clean. Fork clone clean at fc79489 (`git status --porcelain` empty).
- linux-gfx1100 (wave32) reads `port-ready` after the head move and needs a full run of the documented build on a wave32 host.

## CUDA no-regression compile check at fc79489 (2026-11-24, mi355 fleet job, real nvcc 12.8.93; no GPU used)

Requested by Jeff Daily; closes the "owed at fc79489" items in the round-5 porter notes, the round-5 review and the gfx942/gfx1100 validations. Compile and link only. Nothing ran on a GPU, so CUDA run-time behaviour is `cuda-not-validated`.

**Result: pass, no CUDA regression.** All three stage-1 packages configure on their CUDA branch (`CUDA_VERSION=12.8`, `AUTOWARE_CUDA_USE_HIP=OFF` at the head), and compile and link with nvcc at fork head `fc79489` and at upstream `6cea1ac`, rc 0 each: autoware_cuda_pointcloud_preprocessor (8 `.cu`, both gtest executables), autoware_ground_segmentation_cuda (1 `.cu`), autoware_probabilistic_occupancy_grid_map (5 `.cu`, `CUDA_SEPARABLE_COMPILATION` path). No configure message mentions HIP or skips a package. Install trees have the same 191 files at both commits.

Compared with workspace and source paths normalized (head built twice: `ws_head`, and `ws_hd`, whose path has the same length as `ws_up` so host objects can be compared byte for byte):
- **nvcc command lines**: FindCUDA's per-object scripts (`*.cu.o.Release.cmake`, 14 files, 4410 lines) are identical. Same `CUDA_NVCC_FLAGS` (`--expt-relaxed-constexpr -diag-suppress 20012`, `--extended-lambda` on the 8 preprocessor objects, `--compiler-options -fPIC` on the 5 occupancy grid objects, `-gencode` sm_75/86/87/89/101/120 plus compute_120 PTX), same include dirs, defines (`-m64 -D<target>_EXPORTS`) and host flags (`-fno-lto -fPIC -O3 -DNDEBUG`). `hip` occurs 0 times in them.
- **Host compile and link**: `compile_commands.json` (33 entries, 3 packages) and `link.txt` (22 targets) are identical.
- **Warnings**: the same multiset at both commits, 117 compiler warnings each (nvcc #940-D missing return in `cuda_polar_voxel_{noise,outlier}_filter.hpp`, #550-D, #68-D/#191-D in point_cloud_msg_wrapper, g++ `-Wreturn-type` on the same two headers) plus 16 CMake dev warnings that differ only in CMakeLists line numbers. Neither `[[nodiscard]]` order draws a diagnostic.
- **Device code**: `cuobjdump -sass` (nvdisasm 12.8.90) and `cuobjdump -ptx` of all 14 `.cu.o`, with nvcc's path-derived `_INTERNAL_<hash>` / `_GLOBAL__N__<hash>` names normalized, are **identical** for every object and every arch (e.g. ground segmentation 46,565 SASS lines, polar voxel outlier filter 401,843).
- **Host code** (`objdump -d -r` of all 48 objects, `ws_up` against `ws_hd`): 40 identical. The 8 that differ, each explained:
  - `cuda_voxel_grid_downsample_filter.cu.o`: one instruction, `mov $0x4,%r8d` -> `mov $0x1,%r8d`, the copy kind of `cudaMemcpyToSymbolAsync` (`cudaMemcpyDefault` = 4 -> `cudaMemcpyHostToDevice` = 1, commit `bb4cd9a`). This is the one intended CUDA-visible behaviour change. The symbol is a `__constant__` and the source is a host stack variable, so both kinds do the same copy on CUDA.
  - `cuda_scan_ground_segmentation_filter.cu.o`: 17 instructions, each the `__LINE__` immediate of a `CHECK_CUDA_ERROR` call, every one +15 (e.g. 576 -> 591, 812 -> 827), because the `warpBallot` helper and the `FULL_MASK` branch add 15 lines above them. The instructions are otherwise identical.
  - The 5 occupancy grid `.cu.o` and its `_intermediate_link.o`: only the RDC module id inside `__fatbinwrap_<id>_...` / `__cudaRegisterLinkedBinary_<id>_...` differs, which nvcc derives from the build path. Identical with it normalized.
  - Data sections: `.rodata.str1.8` differs only in the hashed internal kernel names (identical normalized), and `.nv_fatbin` only through those names (its SASS and PTX are identical, above).

So for the shared-source edits: the `[[nodiscard]]`-first order (3 functions in `cuda_polar_voxel_outlier_filter.cu`), `width = WARP_SIZE` on the 14 shuffles (the earlier check said 13; `git diff 6cea1ac fc79489 -- '*.cu'` adds 14), and `warpBallot` / `FULL_MASK` (HIP code behind `__HIP_PLATFORM_AMD__`) change nothing nvcc generates for the device. On the host they change only the line numbers in error messages. Moving the source lists into variables, `if(NOT CUDA_FOUND)`, the empty `CUDA_LIBRARIES` / `CUDA_INCLUDE_DIRS` in the HIP branches, and the HIP-only fmt link leave CUDA target sources, flags and link lines unchanged.

Dependencies, all built for CUDA inside the job directory (`ws_deps`, Release, `BUILD_TESTING=OFF`, rc 0, 100 s): `autoware_cuda_utils` + `autoware_cuda_dependency_meta` from AMD-Ecosystem/autoware_cuda `992d7034b5396900593126e8f19a1982ae7bc682` (the round-1 commit the port was built and validated against, not autoware_cuda's round-2 head `b60c8d7`; CUDA branch, installed `check_gpu_backend.cmake` has `autoware_cuda_utils_USE_HIP FALSE`), cuda_blackboard `9e0fb865cd2e38dcc0db5e0e55497f40fb71f733` (CUDA 12.8), negotiated `eac198b5`, autoware_point_types and autoware_agnocast_wrapper from autoware_core `15408eb6`, managed_transform_buffer `6c9a65b`, tier4_debug_msgs (tier4_autoware_msgs `efa4129`), autoware_pointcloud_preprocessor and autoware_pcl_extensions from upstream `6cea1ac` (the port does not touch them).

Environment (job directory only; nothing on the host changed): ROS 2 Jazzy, PCL, OpenCV, nav2_costmap_2d, grid_map and the released autoware debs: 693 debs plus 52 colcon debs (`python3-colcon-common-extensions`) fetched with a private `APT_CONFIG` (packages.ros.org noble, Ubuntu noble; host dpkg status so only missing packages download), unpacked with `dpkg-deb -x` into `<job>/work/root` and relocated per the lessons above. colcon driven by `/usr/bin/python3` (3.12), `$FLEET_VENV/bin` first on PATH, CMake 3.31.6, gcc 13.3, nvcc `/usr/local/cuda` 12.8.93, `cuda-nvdisasm-12-8` unpacked into the job dir for `cuobjdump -sass`. Build per workspace (three package symlinks, `ws_deps` underlay, `MAKEFLAGS=-j14`, 3 workers):
```
colcon build --merge-install --parallel-workers 3 --base-paths src \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DPython3_EXECUTABLE=/usr/bin/python3
```
118 s (`6cea1ac`), 138 s and 140 s (`fc79489`). Not checked: anything at run time (no GPU), the gtests' execution, the lint tests, a build with no build type (the README form, where upstream's undistort assert is live; the compile is the same apart from `NDEBUG`), and other CUDA versions or host compilers.

## Lesson for moat-porting: comparing CUDA host objects across two checkouts

Extends `## Lesson for moat-porting: ROS 2 from debs on a fleet host with no root`. (1) When mirroring host entries into the unpacked tree, recurse into directories both trees have: `lib/x86_64-linux-gnu/cmake` exists in the debs, so mirroring only top-level entries hides the host's Boost configs (`BoostDetectToolset-1.83.0.cmake` not found from PCLConfig). Also export `LIBRARY_PATH=<tree>/usr/lib/x86_64-linux-gnu`, or `-llttng-ust` from rclcpp's tracing fails to link. (2) To diff host code between the base and the port, build both in workspace paths of the same length: `__FILE__` strings shift `.rodata` offsets and every object differs otherwise. Then normalize `_INTERNAL_<hash>`, `_GLOBAL__N__<hash>` and, with separable compilation, the module id in `__fatbinwrap_<id>_` / `__cudaRegisterLinkedBinary_<id>_`. Whatever differs after that is real, and lines added above an error-check macro show up as shifted `__LINE__` immediates.

## Validation 2026-11-24 (validator, linux-gfx1100 fleet job; AMD Radeon RX 7900 gfx1100, wave32, Device ID 0x7449, HIP_VISIBLE_DEVICES=1 pinned by the dispatcher; fork `moat-port` at fc79489cfa73487ee4a497ce6940e609f528910f)

Verdict: **completed** (wave32). This is a full run of the **documented build**: each package README's command, run from an empty workspace with tests enabled. The docs-gate failure this platform recorded at 129d61b is closed, because all three README builds link and pass under ld.lld. Every GPU test passes and every node runs end to end. The ground-segmentation comparison against the CPU reference is exact on this 32-wide GPU. The results that deviate are the known upstream ones, each reproduced with the same numbers as this platform's 129d61b round. The fork clone is clean at the head.

### Environment (job directory only; nothing shared on the host changed)

- TheRock ROCm 10.2.0 in `$FLEET_VENV`: `"$FLEET_VENV/bin/pip" install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx1100]==10.2.0'`, `rocm-sdk init`. HIP 7.17.26434, `rocm-sdk version` 10.2.0. No system ROCm.
- ROS 2 Jazzy and the released Autoware packages come from the debs unpacked in this platform's 129d61b round (`<job>/root`, Ubuntu noble's packaged libfmt9 9.1.0). They were copied into this job and their absolute paths rewritten, with no rebuild. The colcon venv (`/usr/bin/python3` 3.12) was copied and relocated the same way, because the fleet guard refuses `pip` into any venv except `$FLEET_VENV`.
- Underlay `<job>/ws`, built fresh: `autoware_cuda_utils` + `autoware_cuda_dependency_meta` from AMD-Ecosystem/autoware_cuda `992d7034b5396900593126e8f19a1982ae7bc682` (`-- cuda is not found, building autoware_cuda_utils with HIP 7.17.26434`), cuda_blackboard `9e0fb865cd2e38dcc0db5e0e55497f40fb71f733` (`-- cuda was not found, building cuda_blackboard with HIP 7.17.26434`), negotiated `eac198b5`, autoware_core `15408eb6`, managed_transform_buffer `6c9a65b5`, tier4_autoware_msgs `efa41293`, plus `autoware_pointcloud_preprocessor` and `autoware_pcl_extensions` from the fork tree at fc79489. 11 packages, 3 min 32 s, rc 0 (`agent_space/build_deps.sh`, Release, `-DCMAKE_HIP_ARCHITECTURES=gfx1100`, 2 workers x `-j5`).
- `MAX_JOBS=10` respected. Every GPU step ran under `ulimit -c 0` and `timeout`. GPU 1 was also carrying another job's load during this run (about 66% busy, 5.7 GB).

### Build: the README commands, empty workspace (`agent_space/readme_build.sh <fork> <job>/ws_val`, wrapped in `utils/timeit.sh ... compile`)

The driver deletes the workspace, links the three packages into `src/`, sources the environment and the underlay, and runs the three README commands in turn:
```
colcon build --packages-up-to <package> --cmake-args -DCMAKE_PREFIX_PATH=$ROCM_SDK -DCMAKE_HIP_ARCHITECTURES=gfx1100
```
That is each README's command with the SDK prefix in place of `/opt/rocm` (the README says ROCm outside `/opt/rocm` goes in `CMAKE_PREFIX_PATH`) and gfx1100 as the README's Radeon example. There is no build type, no `AUTOWARE_CUDA_USE_HIP`, no linker flag, and `BUILD_TESTING` is colcon's default ON (CMakeCache: `BUILD_TESTING=ON`, `CMAKE_BUILD_TYPE=` empty, `AUTOWARE_CUDA_USE_HIP=OFF`).
- **All three rc 0**: preprocessor 51 s, ground segmentation 30 s, occupancy grid 93 s. Each prints `cuda was not found, building <pkg> with HIP 7.17.26434`.
- Both preprocessor gtests link under ld.lld, each with `NEEDED libfmt.so.9`.
- The device code in all three device libraries is `hip-amdgcn-amd-amdhsa--gfx1100` only (`clang-offload-bundler --list` on each `.hip_fatbin`).
- `ldd -r` over the 20 stage-1 libraries, node executables and gtests: 0 undefined symbols, except the 4 cuda_blackboard symbols in `libcuda_ground_segmentation_lib.so` recorded since round 2.
- Environment note, not a port issue: the first attempt failed at configure, before any of the port's CMake ran. `$FLEET_VENV` is an active venv (`VIRTUAL_ENV` set), and CMake's FindPython prefers an active venv, so ament ran its `package.xml` parser with the venv's Python 3.11, which has no `catkin_pkg`/`pyparsing`. The driver now puts the 3.12 colcon venv first on PATH and unsets `VIRTUAL_ENV` for the build step. The underlay avoids this with `-DPython3_EXECUTABLE`. Anyone building ROS from inside an unrelated venv hits the same thing.

A second build with the same command plus `-DCMAKE_BUILD_TYPE=Release` (`<job>/ws_rel`) is also rc 0 (66 s, 31 s, 114 s). It is used only for the full gtest run below.

### Tests (wrapped in `utils/timeit.sh ... test`; logs `<job>/logs/val-*.log`, probe output `<job>/logs/probes/`)

- **Preprocessor gtests** (`agent_space/test_pre.sh`):
  - Documented build, 20 runs of each executable: test_cuda_combine_cloud_handler 8/8 and test_cuda_pointcloud_preprocessor 19/19 (`--gtest_filter=-*UndistortionLeavesXyzirctTimeStampsUntouched`) passed in all 20 runs. Run alone, the excluded test aborts on upstream's `undistort_kernels.cu:234` assert `twist_global_stamp_nsec > pointcloud_stamp_nsec` (equal stamps, and this build has no `NDEBUG`). This is the deferral `autoware-undistort-test-trips-stamp-assert`; CUDA behaves the same, as on gfx942.
  - Release build, `colcon test --packages-select autoware_cuda_pointcloud_preprocessor --ctest-args -R test_cuda --repeat until-fail:20`: 20 `[  PASSED  ] 20 tests` and 20 `[  PASSED  ] 8 tests` blocks, "100% tests passed, 0 tests failed out of 2".
  - `AMD_LOG_LEVEL=3` on the Release test: `Gfx Major/Minor/Stepping: 11/0/0`, `Device ID: 0x7449`, 1080 `hipLaunchKernel`.
- **Occupancy grid** (upstream tests disabled, #7724). Built out of tree from the fork's test sources (`harness/occupancy_grid_map`, `agent_space/ogm.sh`, with `-DCMAKE_PROJECT_INCLUDE` of `enable_language(C)` + `find_package(MPI COMPONENTS C)` as before), linked against the documented build's `libautoware_probabilistic_occupancy_grid_map_{common,cuda}.so`:
  - The five gating tests, `--repeat until-fail:20 -E test_synchronized_grid_map_fusion_node`:
    - First pass: test_pointcloud_based_method (GPU node) failed on its 9th repetition, in `test_null_input` (`AssertionError: 0 != 1`, no grid received within one `spin_once(timeout_sec=3.0)`). The test creates its publishers and publishes in the same instant, with no wait for discovery. The other two cases in that run passed.
    - Run alone with the upstream file, the test passed 40 of 40. A copy that waits for the two publishers and the output topic to match before publishing (`agent_space/ogm_pcb/test_pcb_matched.py`) also passed 40 of 40.
    - Second pass of the same command: "100% tests passed, 0 tests failed out of 5": test_utils, costmap_unit_tests, fusion_policy_unit_tests, test_pointcloud_based_method and test_ogm_geometry, 20/20 each.
    - So upstream's test_pointcloud_based_method failed once in 69 runs (one failure in the first 9, none in the next 40 or 20), the same publish-before-discovery shape as the fusion test below, while GPU 1 was carrying another job's load. It passed 20/20 here at 129d61b and on gfx942 at fc79489. Not a port fault, and not registered as a separate deferral.
  - **`test_synchronized_grid_map_fusion_node`** (known upstream test race on a CPU-only node, not gated): **0 of 40** runs alone pass, every failure `IndexError: list index out of range` at `self.msg_buffer[-1]`. It was 9 of 40 at 129d61b on this host and 60 of 60 on gfx942. The discovery-waiting copy from the 129d61b round (`agent_space/ogm_fusion/test_fusion_matched.py`) passes **20 of 20** with the expected values (same 1 / 99 / 50, unknown fusion 1 / 99 / 50).
- **Ground segmentation, wave32 confirmation** (`harness/ground_segmentation`, `agent_space/gs_build.sh` + `gs_run.sh`; `gs_fixed` links the documented build's `ws_val/.../libcuda_ground_segmentation_lib.so`):
  - `./gs_fixed 20 <seed>`, seeds 7 / 11 / 23: 60 of 60 runs give 0 label mismatches against the CPU reference, 0 missing, and are identical to run 0. "PASS: 0 of 20 runs differ" for each seed.
  - Label hashes `04516cba11e18f95`, `7cd4bb48f4483e7f`, `957f6d786c501316`, identical to every wave64 and wave32 round. Seed 7: 150,516 ground, 4,848 non-ground, 7,832 box-filtered.
  - Naive variant (`gs_naive 3 7`): 0 mismatches, hash `04516cba11e18f95`. As at 129d61b, the undone fix is harmless on a 32-wide wavefront; on wave64 the same harness gives 66,910 mismatches.
  - Debug mask check (`agent_space/gs_dbg`, fork kernel source at fc79489 built with `-UNDEBUG -O1`, `__hip_check_mask` on): `gs_dbg` and `gs_dbg64` (`FULL_MASK` forced to 64-bit all-ones) both pass, hash `04516cba11e18f95`.
  - The scenes dumped by this build (`gs_fixed dump <seed>`) are byte-identical to the 129d61b round's copies.
- **Each node end to end** on the documented build (plain `PointCloud2` in and out, Fast DDS profile with a 64 MiB shared-memory segment; probes in `agent_space/probes/`):
  - `cuda_voxel_grid_downsample_filter_node`:
    - 32x16x8 grid: 4096 outputs, one per voxel, max centroid error 1.75e-6: PASS.
    - 40x25x8 grid: 27,601 outputs for 8,000 voxels, equal to the upstream radix `end_bit` model (`cuda-voxel-downsample-radix-end-bit`), as at 129d61b.
  - `cuda_pointcloud_preprocessor_node` vs the float32 numpy kernel model (seed 7):
    - vx 0: 39,944 of 57,600 points (crop box 16,529, zero-distance 96, ring outliers 1,031), the same points in the same order as the model, max error 0 m.
    - vx 10 m/s: 39,749 points, max error 9.54e-7 m.
    - vx 0 repeated: identical.
    - PASS. The counts equal the 129d61b round's. The errors are smaller than there (1.91e-6 / 2.86e-6 m), presumably because this build has no build type where that one was Release.
  - `cuda_concatenate_and_time_sync_node` vs upstream's CPU node:
    - Stationary: max difference 0 m.
    - vx 5 m/s with `lidar_r` 40 ms late: both nodes shift `lidar_r` by +0.200 m; max difference 3.81e-6 m.
    - Stationary repeated: 0 m.
    - PASS.
  - `cuda_polar_voxel_noise_filter_node` vs the CPU node: identical point sets on seeds 3, 11 and 29 (62,206 / 62,021 / 62,286 kept): PASS.
  - `cuda_polar_voxel_outlier_filter_node` vs the CPU node:
    - Seeds 3 and 11: identical (71,884 / 71,775).
    - Seed 29: GPU 71,843 vs CPU 71,846, the same 3 CPU-only points as at 129d61b. This is the azimuth-edge rounding traced there: upstream's float kernel path, the same on CUDA.
    - `model_outlier_full.py` again predicts both nodes' counts exactly on all three seeds (CPU-only 0 / 0 / 3).
  - `cuda_scan_ground_segmentation_filter_node` (shipped parameter file), seeds 7 / 11 / 23: ground and non-ground sets equal the CPU reference exactly, no duplicates: PASS.
  - **Component container** (`agent_space/container_run.sh`):
    - Preprocessor loaded first: ground segmentation passes on seeds 7 and 11, and the preprocessor probe passes all three cases.
    - Ground segmentation loaded first: `Failed to find class with the requested plugin name 'autoware::cuda_pointcloud_preprocessor::CudaPointcloudPreprocessorNode'`, the registered upstream issue `autoware-gs-component-preloads-preprocessor-components`. Ground segmentation still passes in that container.
  - **Occupancy grid, projective map** (`OccupancyGridMapProjectiveBlindSpot`, scan origin 1.8 m above base_link, `agent_space/ogm_proj/test_ogm_proj.py`):
    - "Ran 1 test ... OK". All five `map_projective::*` kernels launch, 5 frames each.
    - Wall cells 99, behind and side cells 50, free cells 1 from 2 to 5.5 m, and the 5.5-6 m cell plus 6-9 m unknown (50). Same as the 129d61b round and gfx942.
- **Non-GPU tests**, `colcon test` of the three packages on the documented build with `-E test_cuda`: 183 results, 0 errors, 0 failures. copyright, cpplint, lint_cmake and xmllint pass. The 64 skips are cppcheck: Ubuntu's 2.13 is on `ament_cppcheck`'s slow-version list, the environment gap of every round. Ground segmentation registers no tests.

### Gates

- CUDA compile: not run here (no nvcc on this host). It passed at fc79489 on the mi355 host (`## CUDA no-regression compile check at fc79489`).
- Documentation: every package README's ROCm command builds from an empty workspace with tests enabled on gfx1100 (above). This closes the docs gate this platform failed at 129d61b. Jeff's README build-type question (Porter round 5) is unchanged.
- `jargon.py --port autoware_universe`: clean. This needed a local `moat-port` branch in the fork clone (`git branch moat-port origin/moat-port`) as well as `main`.
- Fork clone clean at fc79489 (`git status --porcelain` empty). Nothing was pushed to the fork.

## Lesson for moat-porting: a fleet job's active venv steers CMake's FindPython away from ROS

On a fleet host `$FLEET_VENV` is an active venv (`VIRTUAL_ENV` is set), and CMake's FindPython prefers an active venv over PATH (`Python3_FIND_VIRTUALENV=FIRST`). A ROS 2 colcon build that passes no `-DPython3_EXECUTABLE` therefore runs ament's `package_xml_2_cmake.py` with the job venv's interpreter. That interpreter lacks `catkin_pkg`/`pyparsing`, and configure fails in `ament_package_xml` before any package CMake runs. Putting another Python first on PATH does not help. For a build that must run a documented command verbatim, `unset VIRTUAL_ENV` and put the ROS-compatible Python (here a `/usr/bin/python3` venv with system site packages) first on PATH for the build step only. (autoware_universe, linux-gfx1100 validation at fc79489.)

## Jeff Daily's ruling of 2026-12-02: the AUTOWARE_HIP strategy for the Autoware packages

Applies to autoware_cuda, cuda_blackboard and autoware_universe alike (the same text is in each project's notes). Nothing of these three is upstream yet, so this replaces earlier choices without any upstream cost.

1. **HIP is a peer backend, selected by one shared switch named `AUTOWARE_HIP`.** It replaces `AUTOWARE_CUDA_USE_HIP` everywhere (option, backend checks and their messages, README, test commands, commit bodies from now on). The behavior is unchanged: CUDA is tried first and HIP is taken when CUDA is not found, or when `-DAUTOWARE_HIP=ON` asks for it on a host with both toolkits. cuda_blackboard gains the same option (Decision 11 Q2 (b)). Each installed package still exports `<pkg>_USE_HIP`. Where a package follows upstream's per-package `option(CUDA_AVAIL ...)` / `TRT_AVAIL` pattern (15 autoware_universe CMakeLists.txt use `CUDA_AVAIL`), it sets a local `HIP_AVAIL` beside it.
2. **One mapping method everywhere: an explicit, namespaced compat header that each file includes, never a stand-in `cuda_runtime.h` / `cuda_runtime_api.h` on the include path and never a force-include.** cuda_blackboard already does this (`cuda_blackboard/cuda_runtime_compat.hpp`, measured 7/7 layouts on 2026-12-01 where an exported stand-in failed 5/7). autoware_cuda_utils replaces its exported stand-in directory with such a header. autoware_universe packages include a header explicitly in place of the force-include; whether that is each package's own header (keeping Q3 = B and one PR per package) or autoware_cuda_utils' header for packages that already depend on it is decided when that rework starts.
3. **The TensorRT stand-ins of autoware_tensorrt_common (`NvInfer.h`, `NvInferRuntime.h`, `NvOnnxParser.h`) stay for now**, documented as limited. A neutral inference interface implemented by both engines is to be raised with upstream before stage 2 of autoware_universe, not built alone.

Order: autoware_cuda first (rework of round 1's header plus the rename, folded into the pass that also fixes Review 2026-12-02's docstring finding), cuda_blackboard in parallel (option round), then autoware_universe stage 1 once autoware_cuda's header and option exist. Every round: nvcc recheck on the CUDA path before it is presented.

## Porter stage 2 (2026-12-07, porter agent, linux-gfx942 fleet job mi300c-20261207-113740-stage2-autoware-universe-prompt; AMD Instinct MI300X CPX slice, HIP_VISIBLE_DEVICES=4 pinned by the dispatcher)

Requested by Jeff Daily: stage 2 of plan.md ("plugin-free TensorRT consumers") against AMD-Ecosystem/autoware_cuda `moat-port` be397b6 (the MIGraphX `TrtCommon`, review page AMD-Ecosystem/autoware_cuda#1, with upstream #10's scoped header install) and cuda_blackboard `moat-port` 2a12124, under the AUTOWARE_HIP ruling of 2026-12-02. moatlib accepted `set-state ... porting` directly from `review-passed` (no detour needed); the work lock was taken by this job. `pr-state`: none, before and after the push.

Fork `moat-port` fc79489 -> **07ecd94f98abe64db6a07e969172a450e81a3da8**, 14 commits, one per package (Q4 = iii), pushed with a plain `git push`; `advance-head` recorded. All 15 stage-2 packages build with HIP and run their model through `TrtCommon` on MIGraphX, and `autoware_traffic_light_pipeline`, `autoware_bytetrack` and `autoware_euclidean_cluster` build unchanged on top. Not all of them produce correct results yet: two defects in autoware_tensorrt_common (autoware_cuda, below) and four model-level MIGraphX failures stop yolox, the fine detector, the pipeline's detections, StreamPETR, FRNet, the diffusion planner and the lamp recognizer. Each is recorded with its evidence; none is worked around in the consumers.

### Open for a person (nothing below was decided by the porter)

1. **Two autoware_tensorrt_common defects block part of stage 2; the fixes belong in autoware_cuda** (a round there is Jeff's call to dispatch). Registered here as deferrals because this is where they were found:
   - `autoware-tensorrt-common-migraphx-output-layout`: outputs are handed back in MIGraphX's compiled layout. The run path binds the caller's buffer with the compiled parameter shape (`src/migraphx_common.cpp`, `parameters.add(binding.name.c_str(), migraphx::argument(binding.shape, address))`), and MIGraphX 2.19 compiles the yolox-family outputs with strides `{E, 1, N}` (for example `{1, 18900, 8}` with strides `{151200, 1, 18900}`). The bytes returned equal CPU ONNX Runtime's output transposed (max |d| 1.3e-5) and differ from it as returned (max |d| 4.36). Hit: `yolox_s_car_ped_tl_detector_960_960_batch_1`, `yolox-sPlus-opt`, `yolox-sPlus-T4-960x960-pseudo-finetune`, `tlr_car_ped_yolox_s_batch_1/_6`. Not hit (row-major outputs): the multitask `yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls`, every classifier, CenterPoint, pointpainting, TransFusion, calibration, StreamPETR, SIMPL, apollo (`probes/layout_census.txt` in the job; table below).
   - `autoware-tensorrt-common-migraphx-many-outputs`: MIGraphX names output parameters from the eleventh on `main:#output_:00010` (colon, zero padding), and `migraphx_common.cpp:806` parses the index with `std::stoul`, which throws (`Fail to build engine: stoul`). Any model with more than 10 outputs fails `setup()`; StreamPETR's `simplify_pts_head_memory.onnx` has 14.
2. **Stage 1 still uses the pre-ruling scheme.** fc79489's three stage-1 packages keep `AUTOWARE_CUDA_USE_HIP` and force-included compat headers; the 2026-12-02 ruling replaces both, and that rework was not dispatched here. The stage-2 commits follow the ruling (`AUTOWARE_HIP`, one explicit namespaced compat header per package, CUDA tried first), so the branch now mixes both until the stage-1 rework round runs. A workspace built with `-DAUTOWARE_HIP=ON` (or on a machine without CUDA) builds both sets.
3. **Ruling item 3 is still open:** "a neutral inference interface implemented by both engines is to be raised with upstream before stage 2". Raising it is a person's act; nothing was posted.
4. **EfficientNMS_TRT: left in stage 3.** It is not cheap here: MIGraphX's ONNX parser rejects `yolox-tiny.onnx` ("Unknown operator: EfficientNMS_TRT"), and autoware_cuda's round 2 found that plugin libraries cannot supply ONNX operators to that parser (its open item 1), so the op needs the stage-3 mechanism first. The plain-decode YOLOX models need nothing new.
5. **Models that cannot run on MIGraphX 2.19 (recorded, not papered over):** `frnet_ot128` and `frnet_qt128` (ScatterND "incorrect update shape"; autoware_cuda deferral `autoware-frnet-construction-parse`); the diffusion planner v5.0 set (autoware_cuda deferrals `autoware-diffusion-planner-construction-parse`, `-decoder-`, `-turn-indicator-`); `traffic_light_lamp_recognizer_comlops.onnx` (setup refuses it: computed `[N, 48, 64, 64]` vs declared `[-1, 7, 256, 256]` for output `030_route`, as autoware_cuda's notes record). The shape estimation model is not on the AutowareFoundation Hugging Face repositories (S3 only), so its GPU path was not run.
6. **Fork default branch and the stage-1 README build-type question** (Porter round 5) are unchanged.

### What changed on the fork (fc79489..07ecd94; every commit `Signed-off-by: Jeff Daily <jeff.daily@amd.com>`)

- `3e4bce7` `[ROCm] Build autoware_tensorrt_classifier with HIP and MIGraphX`
- `41df63f` `[ROCm] Build autoware_tensorrt_yolox with HIP and MIGraphX`
- `8de235b` `[ROCm] Build the traffic light CNN classifier with MIGraphX`
- `4791fc8` `[ROCm] Build autoware_traffic_light_fine_detector with MIGraphX`
- `71d803b` `[ROCm] Build autoware_lidar_centerpoint with HIP and MIGraphX`
- `50a4395` `[ROCm] Build pointpainting with HIP and MIGraphX`
- `b854441` `[ROCm] Build autoware_lidar_transfusion with HIP and MIGraphX`
- `e278390` `[ROCm] Build autoware_lidar_frnet with HIP and MIGraphX`
- `4a79d7e` `[ROCm] Build calibration_status_classifier with HIP, MIGraphX`
- `aff2ecc` `[ROCm] Build autoware_camera_streampetr with HIP and MIGraphX`
- `0bd42b1` `[ROCm] Build autoware_simpl_prediction with MIGraphX`
- `c0a2a1b` `[ROCm] Build autoware_shape_estimation with MIGraphX`
- `a8f247e` `[ROCm] Build lidar_apollo_instance_segmentation on ROCm`
- `07ecd94` `[ROCm] Build autoware_diffusion_planner with MIGraphX`

The pattern, the same in every package:
- **CMake.** `option(AUTOWARE_HIP ...)` skips `find_package(CUDA)` (and `TENSORRT`/`CUDAToolkit` where the package uses them) when ON. A local `HIP_AVAIL` (or `USE_HIP` in the classifier, which has no `CUDA_AVAIL`) is set beside upstream's `CUDA_AVAIL`/`TRT_AVAIL` when CUDA is not found and the installed autoware_tensorrt_common reports `autoware_tensorrt_common_BACKEND` = `migraphx`; with the option ON and no MIGraphX build, configure stops with a `FATAL_ERROR`, otherwise upstream's warn-and-skip stays. Upstream's GPU gates become `(TRT_AVAIL AND CUDA_AVAIL) OR HIP_AVAIL`. The HIP branch empties the FindCUDA and `find_library(nvinfer ...)` leftovers that shared link lines use (`CUDA_LIBRARIES`, `CUDA_INCLUDE_DIRS`, `CUDA_curand_LIBRARY`, `NVINFER`, `NVONNXPARSER`, `NVINFER_PLUGIN`), since NOTFOUND values fail the generate step (the stage-1 lesson). `.cu` files get `LANGUAGE HIP` and a plain `add_library`; `cuda_add_library` stays on the CUDA branch. HIP kernel libraries set `COMPILE_WARNING_AS_ERROR OFF` (nvcc never saw `autoware_package()`'s -Werror; the classifier and yolox kernels have dozens of unused-parameter warnings), and `-Wno-error=unused-result` is added on the HIP branch because `hipError_t` is `[[nodiscard]]` (HIP 7.17 has no opt-out macro) while upstream ignores some results, e.g. `cudaStreamSynchronize(*stream_);`. Device-only targets (`hip::hipcub`, `roc::rocthrust`) are linked PRIVATE so `hip::device` never reaches g++ consumers. The classifier exports CUDA/TensorRT dependencies on the CUDA branch only.
- **Compat headers (ruling item 2).** `include/autoware/<pkg>/cuda_runtime_compat.hpp`, generated from the names each package actually spells (the header is the list; generator in the job's `agent_space/gen_compat.py`): under `__HIP_PLATFORM_AMD__` it includes `<hip/hip_runtime.h>` and `#define`s each name, otherwise `<cuda_runtime.h>`. It replaces each existing `<cuda_runtime*.h>` include and is added where a file used names with no include at all (nvcc pre-includes the runtime, hip-clang does not: streampetr `preprocess.hpp`, centerpoint and transfusion `circle_nms_kernel.hpp`, apollo `detector.cpp`). Unused `cuda.h` includes went with it (classifier, yolox, centerpoint, pointpainting, transfusion, streampetr), and the classifier's unused `cublas_v2.h` and `curand.h`. Notable mappings: `cudaMallocHost` -> `hipHostMalloc` (template with default flags), `cudaGraphInstantiate(exec, graph, flags)` -> `hipGraphInstantiateWithFlags` (HIP's `hipGraphInstantiate` has CUDA 11's 5-argument signature). streampetr's header also maps `cuda_fp16.h`; frnet's maps the half type, the CUB radix sort (`namespace cub = hipcub`) and `thrust::cuda::par` (`namespace thrust { namespace cuda = ::thrust::hip; }`), the last two only for device compiles, and on CUDA includes `cuda_fp16.h`, `cuda_runtime.h` and `<cub/device/device_radix_sort.cuh>` under `__CUDACC__`, which the kernel sources included directly before. No stand-in headers on the include path, no force-include.
- **Source edits beyond includes:** only streampetr `network.cpp`: under `AUTOWARE_TENSORRT_COMMON_MIGRAPHX` the head's config sets `fp16_excluded_ops = {"sigmoid", "softmax"}` and the TensorRT layer walk is skipped.
- **READMEs:** a short `## AMD GPUs (ROCm)` section per package with the build command (stage-1 form).
- transfusion does not depend on autoware_cuda_utils, so its HIP branch finds rocThrust itself and hands its include directories to the host sources through `CUDA_INCLUDE_DIRS` (commented), which the existing lines already add.
- autoware_lidar_apollo_instance_segmentation has no backend detection (it builds whenever autoware_tensorrt_common is found); it only gains the compat include and, when the backend is MIGraphX, `-Wno-error=unused-result`.

### Checked and not changed (so the review does not redo it)

- CenterPoint `generateFeatures_kernel` (and pointpainting's copy) returns before `__syncthreads()` for 32-thread pillar groups past `num_pillars`. On AMD the exited lanes are masked in a partly exited wavefront and a fully exited wavefront no longer counts at the barrier, so no change; both model paths match ONNX Runtime and the node-level runs are the validators'.
- frnet builds `thrust::device_vector<Coord>(raw, raw + n)` from raw device pointers (host iterators to Thrust). Standalone check on this stack (`probes/dv/dv.hip`, 1,048,576 24-byte elements): 0 mismatches, identical to `thrust::device_pointer_cast`. Upstream style only; not changed.
- `__constant__` copies (frnet) use `cudaMemcpyHostToDevice`, which `hipMemcpyToSymbol` accepts (the stage-1 deferral is about `cudaMemcpyDefault`).
- Wave-size: no stage-2 kernel uses warp intrinsics; circle NMS uses 64-bit masks per thread, not lanes.

### Environment (job directory only; nothing shared on the host changed)

- TheRock ROCm 10.2.0 into `$FLEET_VENV` (`"$FLEET_VENV/bin/python" -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx942]==10.2.0'`, `rocm-sdk init`), HIP 7.17.26434.
- MIGraphX 2.19.0 (f0239c9655a4, rocMLIR e0fd0da, CK off) rebuilt here for gfx942 from sources copied (`cp -a`) from job mi300c-20261207-100959-val4, build trees not copied, paths rewritten, `scripts/build_mgx.sh` with 192 jobs.
- ROS 2 Jazzy and released Autoware packages from debs (the moat-porting recipe), by a helper agent: packages.ros.org noble (InRelease 2026-11-30; Autoware debs from the 20261105 builds) plus the Ubuntu noble archives, 930 downloaded, 926 unpacked into `<job>/root` (the Ubuntu ROCm 5.7 runtime debs skipped), relocated by `scripts/fixroot.py`. Source-built underlay `<job>/aw_ws` (18 packages, rc 0): autoware_cuda be397b6 (`AUTOWARE_HIP is ON, building autoware_cuda_utils with HIP 7.17.26434`, `building autoware_tensorrt_common with MIGraphX 2.19.0`), cuda_blackboard 2a12124 (+ osrf/negotiated eac198b5), autoware_core 15408eb6 (point_types, agnocast_wrapper, object_recognition_utils, test_utils: the 1.9.0 debs lack `pointcloud_classification.hpp` and `AutowareTestManager::test_pub_msg`), managed_transform_buffer 6c9a65b5, tier4_autoware_msgs efa41293, and eight in-repo dependencies from `git archive fc79489`. Recipe: `<job>/scripts/build_env.sh`, `env.sh`.
- Copy check (text and binary): `grep -rlaE 'mi300c-2026(11|1207-(09|10))'` over `root`, `aw_ws/install`, `deps/mgx-prefix`, `deps/prefix`, `deps/ws-src`, `scripts` and both workspace installs finds nothing; the 20 ELF files with a RUNPATH under `deps/mgx-prefix`, `aw_ws/install` and `ws-hip/install` point only inside this job.
- Environment-only workarounds: `-DPython3_EXECUTABLE=/usr/bin/python3` (the debs' Python 3.12); calibration's `test_ros_utils` links bare `gtest` and finds its headers only in a system include directory, so the builds pass `-DCMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES=<job>/deps/gtest-inc` (gtest/gmock symlinks only); tests run with `HOME=<job>` because upstream tests look for models in `$HOME/autoware_data/ml_models` (`<job>/autoware_data` links the Hugging Face downloads).
- Models: AutowareFoundation Hugging Face repositories at the artifacts role's tags (tensorrt_yolox v1.0, traffic_light_classifier v4.0, traffic_light_fine_detector v3.0, lidar_centerpoint v4.1, lidar_transfusion v2.1, lidar_frnet v2.0, calibration_status_classifier v2.0, camera_streampetr v1.0, simpl_prediction v0.1, lidar_apollo_instance_segmentation v1.0, diffusion_planner v5.0, image_projection_based_fusion v5.0), `hf download` into `<job>/models/hf` (`scripts/fetch_models.sh`).
- `MAX_JOBS` 192 respected; every GPU run under `ulimit -c 0` and `timeout`.

### Build at 07ecd94 (fresh workspaces from `git archive`, `scripts/fresh_build.sh`)

```
colcon build --packages-up-to <the 15 packages> autoware_traffic_light_pipeline autoware_euclidean_cluster autoware_bytetrack \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DAUTOWARE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx942 "-DCMAKE_PREFIX_PATH=<ROCm SDK>;<MIGraphX prefix>"
```
rc 0, 17 packages, each GPU package printing `AUTOWARE_HIP is ON, building <pkg> with HIP 7.17.26434 and MIGraphX` (or `... with HIP and MIGraphX` where there are no kernels). The README command (no option, no build type, `-DCMAKE_PREFIX_PATH=<ROCm SDK>;<MIGraphX prefix> -DCMAKE_HIP_ARCHITECTURES=gfx942`) in a second empty workspace: rc 0 (`cuda is not found, building ...`). Every HIP kernel library carries a `.hip_fatbin` section. `ament_lint_cmake` on the 14 changed CMakeLists, `ament_copyright` on the 13 new headers, cpplint on the new headers: clean; clang-format 23.1.1 (the repository's pre-commit pin) applied. `utils/jargon.py --port autoware_universe`: clean; `utils/prose.py` on the 14 commit messages: clean.

### Tests at 07ecd94 (`colcon test ... --ctest-args -R test_` in the fresh workspace; GPU 4)

379 results, 1 real failure, 2 skips:
- autoware_tensorrt_yolox: test_label 10/10, test_tensorrt_yolox_node 1/1, test_tensorrt_yolox_detector 2/3. **Fails** `DetectReturnsEmptyObjectsForBlankImage`: a black image yields detections. Cause traced to the output layout deferral: MIGraphX fp32 output scores up to 9.8 (impossible after the model's sigmoid); CPU ONNX Runtime on the same input gives max score 6.7e-6. The two passing cases assert only coarse properties, so they are not evidence of correct boxes.
- autoware_traffic_light_classifier: test_cnn_classifier 10/10 (GPU), test_cnn_lamp_recognizer 10 pass, **2 skip** (lamp model refused at setup, item 5), test_color_classifier 9/9, test_traffic_light_classifier 14/14, integration 2/2, test_utils 13/13.
- autoware_traffic_light_fine_detector test_utils 6/6; autoware_traffic_light_pipeline test_traffic_light_recognition_node 1/1 on the GPU (composes the affected fine detector, so not evidence of correct detections).
- autoware_lidar_centerpoint 9/9 CPU; autoware_image_projection_based_fusion test_pointpainting 4/4 + 11 CPU; autoware_lidar_transfusion 3/3 CPU.
- autoware_calibration_status_classifier: test_preprocessing (5 samples; worst counts R 4588, G 4552, B 4554, depth 44,014, intensity 29,198 pixels over the per-pixel threshold, within the test's array limit), test_model_inference 2/2 and test_calibration_status_classifier 2/2 with the v2.0 model, test_filters 14/14, test_ros_utils 3/3.
- autoware_simpl_prediction test_simpl 49/49; autoware_shape_estimation 37/37; autoware_euclidean_cluster 27/27; autoware_diffusion_planner 122/122.

### Every model through TrtCommon vs CPU ONNX Runtime (`probes/model_check.py`, `probes/trt_probe/probe2.cpp`; seeded standard-normal inputs, profiles pinned to the input shape, fp32)

| model | result |
|---|---|
| traffic_light_classifier_mobilenetv2 b1 / b6, ped b6 | rel 8.9e-8 / 3.4e-6 / 4.7e-6 |
| yolox seg16 multitask | det output rel 2.6e-4, segmenter rel 2.3e-5 |
| yolox_s_car_ped_tl_detector b1, yolox-sPlus-opt, yolox-sPlus-T4-ft, tlr_car_ped_yolox_s b6 | **rel 1.35 / 1.38 / 1.11 / 1.28: same values, transposed** (output layout deferral) |
| lamp recognizer | setup refused (item 5) |
| CenterPoint encoder [40000,32,9] / head [1,32,560,560] | rel 2.7e-7 / <= 8.8e-6 (six heads) |
| pointpainting encoder [40000,32,12] / head | rel 5.1e-7 / <= 1.3e-5 |
| TransFusion (10000 voxels, unique cells) | same 500 proposals one to one, worst \|d\| 1.9e-3, median 5e-5; TopK order differs on near-tied random scores |
| calibration [1,5,1080,1920] | rel 2.8e-7 |
| StreamPETR image features / position embedding | rel 1.2e-6 / 2.2e-6 |
| StreamPETR pts_head_memory (14 outputs) | setup fails (`stoul`, many-outputs deferral) |
| SIMPL | rel 2.1e-6 |
| apollo vls-128 | rel 7.6e-7 |
| frnet, diffusion planner | do not parse (item 5) |

Same check with `fp16` (the precision most nodes default to), raw comparison, random inputs, which exaggerate fp16 error against an fp32 reference: CenterPoint encoder rel 1.9e-3, head 3.2e-2 (worst output `rot`); pointpainting head 6.2e-2 (`rot`); calibration 1.4e-3; StreamPETR image features 2.1e-3; SIMPL 9.4e-3; apollo 1.4e-3; traffic light classifier b6 2.3e-2; yolox seg16 3.5e-1 on the decoded box output and 7.3e-2 on the segmenter; TransFusion's raw rel 1.93 is dominated by the TopK order (not proposal-matched for fp16). These bound nothing on real data; the validators' node runs on recorded inputs are the fp16 evidence to collect.

### Upstream's disabled lidar kernel tests (#7724), built out of tree from the fork sources (`harness/lidar_kernel_tests`, no fork edit; 20 repetitions each)

- TransFusion `test_preprocess_kernel` 4/4 x20.
- TransFusion `test_postprocess_kernel` 3/4 x20: `SingleDetectionTest` fails because the test predates upstream #9052, which swapped length and width in the kernel (expects width 3.2, gets 9.3, the test's length), and because it demands bit-exact `atan2f`.
- CenterPoint `test_postprocess_kernel` 4/5 x20: `SingleDetectionTest` fails only on `EXPECT_EQ(detection_yaw, det_box3d.yaw)`: GPU `atan2f` 0.785398126 vs host 0.785398185 (1 ulp; CUDA documents up to 2 ulp for `atan2f`).
- Not built because they call APIs the packages no longer have (stale since disabled; would not compile on CUDA either): CenterPoint `test_preprocess_kernel` and `test_voxel_generator`, TransFusion `test_voxel_generator`.

### Where this round stopped

All 15 packages are ported, built, tested as far as their models allow, committed and pushed (07ecd94). surface.json: 20 stage-2 entries `covered` with evidence, 19 `owed` with the exact reason (the two autoware_tensorrt_common deferrals, the four model-level MIGraphX failures, the shape model's absence, int8 calibrators and the ONNX Runtime path not exercised, EfficientNMS_TRT in stage 3, three upstream tests that no longer compile). Stage 3 and 4 entries are untouched. Next stage is whatever moatlib gives; nothing was dispatched.

### What the review must check

1. Delta `fc79489...07ecd94`, 14 commits: that every edit is on the HIP branch or CUDA-equivalent. CUDA-visible edits: the compat header replaces `<cuda_runtime*.h>` and drops unused `cuda.h` (and the classifier's `cublas_v2.h`/`curand.h`), frnet's kernel sources get `cuda_fp16.h`, `cuda_runtime.h` and the CUB header through the compat header, source lists moved into variables, `if(NOT (${CUDA_FOUND} AND ${TENSORRT_FOUND}))` -> `if(NOT USE_HIP AND NOT (CUDA_FOUND AND TENSORRT_FOUND))` in the classifier, streampetr's layer walk wrapped in `#ifndef AUTOWARE_TENSORRT_COMMON_MIGRAPHX`.
2. That each compat header's name list is complete and the mappings are right, especially `cudaMallocHost` -> `hipHostMalloc`, `cudaGraphInstantiate` -> `hipGraphInstantiateWithFlags`, and frnet's CUB/Thrust aliases being device-compile only.
3. That no `hip::device` reaches a g++ target (transfusion and frnet PRIVATE links) and that transfusion handing rocThrust's include directories through `CUDA_INCLUDE_DIRS` is acceptable, or ask for an explicit variable.
4. That the two failures traced to autoware_tensorrt_common are real and not a consumer mistake: the job's `probes/` (layout census, `out_fp32.bin` vs ONNX Runtime, the `stoul` log) reproduce them.
5. Commit hygiene: titles <= 72 with `[ROCm]` (all HIP-specific), AI disclosure, Test Plans with literal commands, Jeff's sign-off, no trailer. The Test Plans' `colcon test` lines run the GPU tests, which need the models under `autoware_data`.
6. Whether the stage-1/stage-2 scheme mix (item 2) should block review of this round or be fixed by the stage-1 rework first.

### For the CUDA compile check (nvcc 12.8 + TensorRT on the gfx950 host)

Files a CUDA + TensorRT build compiles that changed (fc79489..07ecd94), all in the 14 packages above:
- New headers included on CUDA (each `#include <cuda_runtime.h>` there; frnet's also `cuda_fp16.h` and, under `__CUDACC__`, `cub/device/device_radix_sort.cuh`; streampetr's also `cuda_fp16.h`): `include/autoware/{tensorrt_classifier,tensorrt_yolox,traffic_light_classifier,lidar_centerpoint,image_projection_based_fusion,lidar_transfusion,lidar_frnet,calibration_status_classifier,camera_streampetr,simpl_prediction,shape_estimation,lidar_apollo_instance_segmentation,diffusion_planner}/cuda_runtime_compat.hpp`.
- Headers and sources whose includes changed: classifier `preprocess.h` (drops cublas_v2.h, cuda.h, curand.h), `calibrator.hpp`; yolox `preprocess.hpp`, `calibrator.hpp`; traffic light classifier `cnn_lamp_recognizer.cpp`, `test/test_cnn_lamp_recognizer.cpp`; centerpoint `cuda_utils.hpp`, `scatter_kernel.hpp`, `circle_nms_kernel.hpp`, `postprocess_kernel.hpp`, `preprocess_kernel.hpp`; pointpainting `preprocess_kernel.hpp`; transfusion `cuda_utils.hpp`, `circle_nms_kernel.hpp`, `postprocess_kernel.hpp`, `preprocess_kernel.hpp`; frnet `preprocess_kernel.hpp`, `postprocess_kernel.hpp`, `preprocess_kernel.cu`, `postprocess_kernel.cu`; calibration `preprocess_cuda.hpp`, `test/test_model_inference.cpp`; streampetr `cuda_utils.hpp`, `camera_ego_mask.hpp`, `memory.cuh`, `network.hpp`, `node.hpp`, `preprocess.hpp`, `circle_nms_kernel.hpp`, `postprocess_kernel.hpp`; simpl `trt_simpl.hpp`; shape estimation `tensorrt_shape_estimator.cpp`; apollo `detector.cpp`; diffusion planner `inference/utils.hpp`, `single_step_inference.hpp`, `multi_step_inference.hpp`.
- Source logic: streampetr `lib/network/network.cpp` (`#ifdef`/`#ifndef AUTOWARE_TENSORRT_COMMON_MIGRAPHX`; on CUDA the same code as before).
- CMakeLists.txt of all 14 packages: the CUDA branch's `cuda_add_library` calls now take source-list variables in centerpoint, transfusion, frnet and streampetr; everything else added is inside `if(NOT AUTOWARE_HIP)` / HIP-only blocks, except `option(AUTOWARE_HIP ...)` and `set(HIP_AVAIL OFF)`.
- Compare install trees and object files with upstream fc79489 as the earlier checks did; the expected differences are the new header files and preprocessed include order.

### Lesson for cuda-to-rocm: MIGraphX may compile outputs with non-standard strides

For `references/no-hip-equivalent.md` (TensorRT -> MIGraphX). After `program.compile(gpu, options)` with `offload_copy` off, an output parameter (`main:#output_N`) can have a non-standard layout: MIGraphX 2.19 gave YOLOX's `{1, 18900, 8}` output the strides `{151200, 1, 18900}`. A wrapper that binds the caller's buffer as `migraphx::argument(compiled_shape, ptr)` then fills it in that layout, while TensorRT-style callers expect row-major data, so detections decode as garbage with no error. Ask MIGraphX for row-major outputs with the GPU compile option `standardize_outputs` (`compile_options.set_advance_backend_option("standardize_outputs", true)`, MIGraphX 2.16 and later); as a fallback, check `shape.standard()` on every output parameter (ignoring length-1 dimensions) after compiling and after loading a saved program, and when it is not standard run into a scratch buffer and copy out row-major. A `contiguous` cannot be inserted before a parsed program's return through the C/C++ API. Compare an output byte for byte with ONNX Runtime on one fixed input to catch it; random-input agreement between MIGraphX's GPU and reference targets (`migraphx-driver verify`) does not, because both see the same layout. (autoware_universe stage 2, autoware_tensorrt_common at autoware_cuda be397b6.)

### Lesson for cuda-to-rocm: MIGraphX output parameter names change format past ten outputs

For `references/no-hip-equivalent.md`. MIGraphX names a compiled program's output parameters `main:#output_0` ... `main:#output_9`, then `main:#output_:00010`, `main:#output_:00011` (a colon and zero padding). Code that recovers the output index by parsing the digits after `#output_` (`std::stoul`) throws on the eleventh output, so only models with more than ten outputs fail. Parse leniently (the digits after `#output_` and one optional colon). Do not map parameters to outputs by order: MIGraphX folds an output that depends only on constants into a literal with no output parameter (StreamPETR's output 12), so later outputs would shift by one; take such an output from the program's return values, which stay in model order. (MIGraphX 2.19.0; StreamPETR's 14-output head.)

## CUDA 12.8 + TensorRT 10.8 compile check at 07ecd94 (2026-12-07, linux-gfx950)

Requested by Jeff Daily (fleet job mi355-20261207-131524-nvcc-cumm-autoware-universe-prompt) as the CUDA no-regression gate for stage 2: fork `moat-port` 07ecd94f98abe64db6a07e969172a450e81a3da8 compared with the previous validated head fc79489cfa73487ee4a497ce6940e609f528910f, with the procedure of "CUDA no-regression compile check at fc79489". Compile and link only. This host has no NVIDIA GPU, so run-time behavior on CUDA is `cuda-not-validated`: no engine build, no inference, and no gtest was executed. No state was changed, no lock was taken, nothing was pushed, and no GPU was used.

**Result: pass, no CUDA regression.** All 17 packages (3 stage-1, 14 stage-2) plus autoware_euclidean_cluster configure on their CUDA/TensorRT branch, and compile and link with nvcc 12.8.93 and TensorRT 10.8.0.43 at both commits, rc 0, tests included. nvcc command lines, host compile commands, link lines and NEEDED entries are identical. Device code is identical for 30 of 32 `.cu.o`. Every host-code difference is a `__LINE__` value or comes from which CUDA system headers a TU includes. One CUDA-visible difference goes beyond line numbers: frnet's `postprocess_kernel.cu` now gets `<cub/device/device_radix_sort.cuh>` and `<cuda_fp16.h>` through the new compat header, which it did not include before. That adds `cub::EmptyKernel<void>` and nvtx helper code to that one object. It leaves `libautoware_lidar_frnet_cuda_lib.so`'s exported and imported symbols, its NEEDED entries and every other kernel unchanged (details below).

- **Scope of the two commits.** `git diff --stat 6cea1ac fc79489`: 17 files, +651 -45, all in the three stage-1 packages (autoware_cuda_pointcloud_preprocessor 8, autoware_ground_segmentation_cuda 6, autoware_probabilistic_occupancy_grid_map 3), so the stage-2 packages at fc79489 are untouched upstream. `git diff --stat fc79489 07ecd94`: 78 files, +1383 -105, in the 14 stage-2 packages only: 13 new `cuda_runtime_compat.hpp`, 29 changed headers, 8 changed sources (streampetr `network.cpp`, apollo `detector.cpp`, frnet `preprocess_kernel.cu` and `postprocess_kernel.cu`, shape estimation `tensorrt_shape_estimator.cpp`, `cnn_lamp_recognizer.cpp` and its test, calibration `test_model_inference.cpp`), 14 CMakeLists.txt and 14 READMEs. `git diff --stat fc79489 07ecd94 --` on the three stage-1 packages is empty: they are identical at the two commits.
- **Workspaces.** `ws_bs` = `git archive fc79489`, `ws_hd` = `git archive 07ecd94`. The two names have the same length, so host objects compare byte for byte. Each holds the 17 packages plus autoware_euclidean_cluster, which depends on autoware_shape_estimation and so must build above it. Build per workspace (`<job>/w-aw/scripts/build_ws.sh`, over the `ws_deps` underlay):
```
colcon build --merge-install --parallel-workers 4 --base-paths src --event-handlers console_direct+ \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_VERBOSE_MAKEFILE=ON \
    -DPython3_EXECUTABLE=/usr/bin/python3
```
with `MAKEFLAGS=-j16` (64 compile jobs at most, since a cumm build was running beside this job). Both: rc 0, 18 packages finished, 349 s (fc79489) and 334 s (07ecd94).
- **Every package is on its CUDA/TensorRT branch.** Each log has `Found CUDA: /usr/local/cuda (found version "12.8")`. No log has `TensorRT is NOT Available`, `CUDA NOT FOUND`, `cuda is not found`, or any HIP or MIGraphX message. The caches have `AUTOWARE_HIP:BOOL=OFF` in the 13 packages that gained the option (apollo has no backend option) and `AUTOWARE_CUDA_USE_HIP:BOOL=OFF` in the three stage-1 packages. `hip` and `migraphx` occur 0 times in the compile commands and the FindCUDA scripts, so `AUTOWARE_TENSORRT_COMMON_MIGRAPHX` is not defined anywhere. The installed autoware_tensorrt_common reports `autoware_tensorrt_common_BACKEND tensorrt` and `autoware_tensorrt_common_USE_HIP FALSE`, and links libnvinfer.so.10, libnvonnxparser.so.10, libnvinfer_plugin.so.10 and libcudart.so.12. The GPU libraries exist in install at both commits. There are 11 kernel libraries with a `.nv_fatbin` section: classifier and yolox `*_gpu_preprocess`, the centerpoint, transfusion, frnet, streampetr and calibration `*_cuda_lib`, `libpointpainting_cuda_lib`, `libcuda_pointcloud_preprocessor_lib`, `libcuda_ground_segmentation_lib` and `libautoware_probabilistic_occupancy_grid_map_cuda`. Every stage-2 package has its TensorRT library linking libautoware_tensorrt_common. A silent skip would show up here: the first attempt, before TensorRT was on the prefix path, printed `TensorRT is NOT Available` and failed to link yolox at both commits (Environment below).
- **nvcc command lines:** FindCUDA's per-object scripts (`*.cu.o.Release.cmake`) are **identical**: 32 files, 10,048 lines. Per package: preprocessor 8, occupancy grid 5, streampetr 5, centerpoint 4, transfusion 3, frnet 2, and one each for ground segmentation, pointpainting, calibration, classifier and yolox.
- **Host compile and link lines:** the 251 `compile_commands.json` entries and the 132 `link.txt` files are **identical** with workspace paths normalized.
- **Warnings:** the compiler warnings form the same multiset at both commits, 135 each. 117 are stage-1 upstream warnings, as at fc79489: nvcc #940-D in `FieldDataComposer::operator[]`, #550-D `valid_count`, the sign-change and meaningless-qualifier notes, and g++ `-Wreturn-type`. The other 18 are TensorRT 10.8 deprecations in streampetr (`IPluginV2`, `IPluginCreator`, `IGpuAllocator`, `IOutputAllocator`). The CMake warnings number 109 at each commit, and the 15 that differ differ only in the CMakeLists line number. 13 CMP0146 (FindCUDA) warnings move +2 because of the added `option(AUTOWARE_HIP ...)` and `if(NOT AUTOWARE_HIP)` lines. The traffic light classifier's CMP0167 (FindBoost) moves 49 -> 52. The diffusion planner's `ONNX Runtime is NOT Available` message moves 64 -> 91, below the HIP detection block. That message is upstream's optional ONNX Runtime backend, the same at both commits.
- **Install trees:** 990 files (fc79489) and 1002 (07ecd94). The 12 extra files are the new `include/autoware/<pkg>/cuda_runtime_compat.hpp` headers. The 13th, apollo's, is not installed because that package installs no include directory, upstream or here. The 29 changed headers differ as sources. All 78 installed ELF files have **identical** NEEDED, SONAME and RUNPATH entries (`readelf -d`) and identical dynamic symbol tables (`nm -D`, nvcc hash names masked). With `.note.gnu.build-id` removed and the workspace name substituted, 60 are byte-identical. The other 18 are the 11 kernel libraries, which differ through nvcc's path-derived names, and the 7 libraries that contain the line-number objects below.
- **Device code** (`cuobjdump -sass` with nvdisasm 12.8.90, and `cuobjdump -ptx`, nvcc's path-derived `_INTERNAL_<hash>` / `_GLOBAL__N__<hash>` names masked): **identical for 30 of 32 `.cu.o`**, every architecture (sm_75/86/87/89/101/120 SASS plus compute_120 PTX), 2,069,432 SASS and 175,683 PTX lines. The 30 include all 14 stage-1 objects; ground segmentation is 46,565 SASS lines and the polar voxel outlier filter 401,843, the same counts as at fc79489. The two frnet objects, compared function by function (`scripts/sassfunc.py`):
  - `preprocess_kernel.cu.o`: the same 162 SASS functions and 27 PTX entries, each identical. Only their order in the cubin changes, and with it PTX's `$L__BB<n>_` label numbers, because the CUB include moved from after `cuda_check_error.hpp` in the `.cu` to the compat header at the top of `preprocess_kernel.hpp`.
  - `postprocess_kernel.cu.o`: its 48 SASS functions and 8 PTX entries are identical. Added: `cub::EmptyKernel<void>` (6 SASS architectures and PTX) and 28 libcu++ placeholder variables (`cuda::std::__cpo::begin` and the like), from the CUB header the TU now includes.
- **Host code** (`objdump -d -r` of all 284 objects, `ws_bs` against `ws_hd`): 242 are byte-identical once the workspace name is substituted. 31 have identical disassembly and relocations and differ only in nvcc's path-derived names: in `.strtab` (all 30 non-frnet `.cu.o`), in `.nv_fatbin` (8 of them), and in the occupancy grid `_intermediate_link.o`'s module-id symbol order. The remaining 11 differ, and each was checked against the source (`scripts/linecheck.py`, which requires that an instruction differ only in an immediate, with fc79489's line <old> equal to 07ecd94's line <new> in a changed file of that package):
  - 7 objects, `__LINE__` of `CHECK_CUDA_ERROR` only, each immediate matched to its source line: `tensorrt_classifier.cpp.o` and `tensorrt_yolox.cpp.o`, 9 lines each of their `calibrator.hpp` +1 (12 instructions each); `multi_step_inference.cpp.o` and `single_step_inference.cpp.o`, `inference/utils.hpp` 107 -> 108 and 121 -> 122 (16 instructions each); apollo `detector.cpp.o`, 149 -> 150 and 160 -> 161; `tensorrt_shape_estimator.cpp.o`, 4 lines +2; `cnn_lamp_recognizer.cpp.o`, 224/255/259 +1.
  - `test_cnn_lamp_recognizer.cpp.o`: 85 immediates, 61 distinct lines, all gtest assertion lines of the test file +1.
  - streampetr `network.cpp.o`: one immediate, `mov $0xeb,%edx` -> `$0xea`. That is the length passed to `fwrite` for rcutils' "error initializing logging" message, whose `__FILE__:__LINE__` in `network.hpp` went 101 -> 99 and so got one character shorter. The other such strings in `.rodata` moved 91 -> 89 (`network.hpp`) and 152 -> 156 (`network.cpp`, the `#ifdef AUTOWARE_TENSORRT_COMMON_MIGRAPHX` lines). The `set_sigmoid_and_softmax_layers_to_fp32` call is compiled as before.
  - frnet `preprocess_kernel.cu.o`: the same 196 functions. The 7 `CHECK_CUDA_ERROR(cudaMemcpyToSymbol(...))` lines moved -3 (50 -> 47 ... 72 -> 69), and two thrust `deallocate` helpers changed their alignment padding (`nop; xchg` <-> `nopl`). `__sti____cudaRegisterAll` registers the same 55 symbols in a different order.
  - frnet `postprocess_kernel.cu.o`: its 5 `CHECK_CUDA_ERROR` lines moved -2 (43 -> 41 ... 53 -> 51). The object also gains 69 weak functions (the nvtx3 `*_impl_init_v3` stubs and `nvtxEtiGetModuleFunctionTable_v3` that CUB's headers define inline, plus the `EmptyKernel` host stub), the registration of `EmptyKernel` and the 28 device variables, and new undefined `dlopen`/`dlsym`/`dlclose`/`getenv`/`sched_yield`. Linked, `libautoware_lidar_frnet_cuda_lib.so` exports the same 227 dynamic symbols, imports the same ones and has the same NEEDED entries, because `preprocess_kernel.cu` already brings the same COMDAT code into that library.
- **Preprocessed changed headers** (`scripts/hdrcmp.py`; each of the 29 headers through `g++ -E -P` and `nvcc -x cu -E` with its package's real `-I`/`-isystem`/`-D` flags from `compile_commands.json`, line markers stripped, paths normalized). Raw: 8 comparisons exact, 3 order-only and 11 with only integers differing. The other 36 differ in content, and in every one the set of included files differs (`-H`). The headers drop `cuda.h` (streampetr `network.hpp`, `node.hpp`, `postprocess_kernel.hpp`; centerpoint, pointpainting and transfusion `*_kernel.hpp`; yolox `preprocess.hpp`) and the classifier's `preprocess.h` drops `cublas_v2.h`, `cuda.h` and `curand.h`. Under g++, `cuda_runtime.h` replaces `cuda_runtime_api.h`; nvcc pre-includes `cuda_runtime.h`, so there it makes no difference. streampetr's and frnet's headers gain `cuda_fp16.h`, and frnet's gain the CUB radix sort under nvcc. With a common prelude that includes every one of those system headers first at both commits (`scripts/hdrprelude.py`: `cstdlib`, `cstdint`, `cuda_runtime_api.h`, `cuda_runtime.h`, `cuda_fp16.h`, `cuda.h`, `cublas_v2.h`, `curand.h`, and CUB under `__CUDACC__`), **all 58 comparisons agree**: 44 exactly, and 14 up to order and integers. The integers are the `__LINE__` values of `CHECK_CUDA_ERROR` and the rclcpp logging macros in the two `calibrator.hpp`, the three diffusion planner headers, and streampetr's `network.hpp` and `node.hpp`. So the headers declare the same things, and the only change a CUDA consumer of an installed header can see is fewer transitive CUDA headers (`cuda.h`, `cublas_v2.h`, `curand.h`) and more of others (`cuda_runtime.h`, `cuda_fp16.h`).
- **The 13 compat headers on CUDA** (`scripts/compatcheck.sh`): the source's non-HIP branch is only `#include <cuda_runtime.h>` in 11 headers, `<cuda_fp16.h>` + `<cuda_runtime.h>` in streampetr's, and those two plus `<cub/device/device_radix_sort.cuh>` under `#if defined(__CUDACC__)` in frnet's. The `-dM` macro set of `#include <compat header>` minus that of the same plain CUDA includes is exactly the header's include guard, for g++ and for nvcc, in all 13 (1,354 / 2,371 macros for the plain ones, 1,621 / 2,632 streampetr, 1,621 / 4,879 frnet). The `-E -P` token streams are identical. Whether the extra includes replace includes the sources already had:
  - streampetr: `cuda_fp16.h` was included before by `memory.cuh`, `network.hpp` and `node.hpp`. Through the compat header it now also reaches `cuda_utils.hpp`, `camera_ego_mask.hpp`, `preprocess.hpp`, `circle_nms_kernel.hpp` and `postprocess_kernel.hpp`. No streampetr object changes from it: its 5 `.cu.o` have identical device and host code, and `network.cpp.o` differs only by the line number above.
  - frnet: `preprocess_kernel.cu` included `<cub/device/device_radix_sort.cuh>`, `<cuda_fp16.h>` and `<cuda_runtime.h>` itself, so there the compat header replaces existing includes. `postprocess_kernel.cu` included only `<cuda_runtime.h>`, and both kernel headers only `<cuda_runtime_api.h>`. So the porter's note ("which the kernel sources included directly before") holds for `preprocess_kernel.cu` only, and `postprocess_kernel.cu` gains CUB and `cuda_fp16.h`. The effect is the one measured above, and it is the only CUDA-visible difference beyond line numbers. frnet's g++ objects, which get `cuda_fp16.h` through the headers, are byte-identical. Not a regression; recorded for the review in case the CUB include should stay limited to the preprocess TU.
- **Tests compiled** (`BUILD_TESTING=ON`): the same 32 gtest executables and 97 ctest entries at both commits. They include the GPU ones on the CUDA branch: `test_tensorrt_yolox_node`, `test_tensorrt_yolox_detector`, `test_cnn_classifier`, `test_cnn_lamp_recognizer`, `test_model_inference`, `test_calibration_status_classifier`, `test_preprocessing`, `test_pointpainting` and both preprocessor gtests. Each loads and lists its cases with `--gtest_list_tests`, which needs no GPU: 392 cases, identical lists. None was run.
- **Other in-repo consumers of the changed installed headers** (`scripts/build_consumers.sh`): autoware_traffic_light_pipeline (consumes yolox and the traffic light classifier) and autoware_detection_by_tracker (shape estimation), with their unchanged dependencies (traffic_light_category_merger, map_based_detector, selector). They were built over each workspace, `ws_cbs` over `ws_bs` and `ws_chd` over `ws_hd`, same flags: rc 0 at both commits (204 s, 210 s), 5 packages each. All 69 objects and link.txt are identical with workspace names substituted, the compile commands are identical up to entry order, and the 40 warning lines are identical. The dropped transitive `cuda.h`/`cublas_v2.h`/`curand.h` breaks no consumer in the repository.

Dependencies, all built for CUDA in one underlay `<job>/w-aw/ws_deps` (Release, `BUILD_TESTING=OFF`, `scripts/build_deps.sh`): rc 0, 22 packages, 95 s.
- AMD-Ecosystem/autoware_cuda `moat-port` be397b6c2652afc26ba5a29070b31323f1fad126 (autoware_cuda_utils, autoware_tensorrt_common, autoware_cuda_dependency_meta). CUDA branch with TensorRT 10.8: `Found TENSORRT ... (found version "10.8.0")`, installed `check_gpu_backend.cmake` with `autoware_cuda_utils_USE_HIP FALSE`, `autoware_tensorrt_common_USE_HIP FALSE` and `autoware_tensorrt_common_BACKEND tensorrt`.
- AMD-Ecosystem/cuda_blackboard `moat-port` 2a121244557e06bf2a5de13c9a11af024ba4dfec (CUDA 12.8), with osrf/negotiated eac198b55dcd052af5988f0f174902913c5f20e7.
- From autoware_core 15408eb691befcda852a3e4c1a77883032e7c93c: autoware_point_types, autoware_agnocast_wrapper, autoware_object_recognition_utils and autoware_test_utils. Only these four were built from source; their released debs were not unpacked.
- managed_transform_buffer 6c9a65b56af01ad5fc434d8f9010c0652167ce37, and tier4_debug_msgs and tier4_perception_msgs from tier4_autoware_msgs efa4129394ad0b83a1de6c6d90ad937d74e9e426.
- autoware_cmake and autoware_lint_common 9849ad2e125558699528d0fb64bd70f308a7000a, tensorrt_cmake_module c93843021db6e0006c1857dd8f4e0f66e9b42bc1.
- In-repo dependencies from `git archive 07ecd94`, untouched in 6cea1ac..07ecd94: autoware_pointcloud_preprocessor, autoware_pcl_extensions, autoware_image_transport_decompressor, autoware_traffic_light_utils, perception_utils and autoware_tensorrt_plugins. The last configures as upstream does without spconv (`spconv is NOT available`) and builds no plugin library; the diffusion planner only finds the package. The same underlay serves both commits.

Environment (job directory `<job>/w-aw` only; nothing shared on the host changed; `ulimit -c 0` and `$FLEET_VENV/bin` first on PATH in every script):
- Copied (`cp -a`, not moved) from an earlier autoware_cuda job on this host, mi355-20261207-102800-cudacheck-autoware-cuda-be397b6-prompt: the extracted TensorRT-10.8.0.43 tree, `TensorRT-10.8.0.43.tar.gz`, and clean clones of autoware_cmake and tensorrt_cmake_module (`git status --porcelain` empty). Re-verified after the copy: the tar's sha256 is `577d6d8af538153414b9867c666b4f65852fc2eb1e7c0ea3a206e5fafbc7d49e` (the recorded value); `include/` and `targets/x86_64-linux-gnu/lib/` re-extracted from it are identical to the copy (`diff -r --no-dereference`); `NvInferVersion.h` says 10.8.0 build 43.
- That job's source-built ROS 2 was not used: it lacks PCL, cv_bridge, image_transport, tf2_eigen, pcl_conversions and the autoware messages.
- Old-directory check after all builds: `grep -rlaF` (text and binary) of the names of all 5 earlier autoware job directories over the whole of `<job>/w-aw`, TensorRT included, found only a reference copy of autoware_cuda's notes I had extracted for reading. After that copy was deleted, the only hit is this notes section, which names the job on purpose. `readelf -d` over the 3,210 ELF files outside TensorRT and the apt cache found 620 with a RUNPATH, 282 naming this job and **0 naming an earlier job**.
- ROS 2 Jazzy plus PCL, OpenCV, grid_map, nav2_costmap_2d, lanelet2 and the released Autoware 1.9.0 packages, from debs per the moat-porting recipe (`scripts/apt_env.sh`, `unpack_root.sh`, `fixroot.py`). A private `APT_CONFIG` read the host's dpkg status and `apt-get install --download-only` fetched 697 debs: 277 from packages.ros.org noble (ROS debs from the 20261105 builds, e.g. rclcpp 28.1.23-1noble.20261105) and 420 from the Ubuntu noble archives. 679 were unpacked with `dpkg-deb -x` into `<job>/w-aw/root`, skipping 18 that were upgrades of packages installed on the host. `fixroot.py` then relocated the tree: `/opt/ros/jazzy` and root-only `/usr` paths rewritten in 207 and 173 text files, `PACKAGE_PREFIX_DIR` in 61 configs, `prefix=` in 156 `.pc` files, 400 dangling links repointed to the host, and 4,992 host entries mirrored, recursing into shared directories. Top-level `include/*.h` and the `c++`/`sys`/`linux`/`asm*`/`bits`/`x86_64-linux-gnu` include directories were not mirrored, and no ROCm runtime was.
- Toolchain: colcon-core 0.21.3 driven by `/usr/bin/python3` 3.12.3, CMake 3.31.6 (job venv), g++ 13.3.0, nvcc `/usr/local/cuda` V12.8.93, and `cuda-nvdisasm-12-8` 12.8.90 (`apt-get download`, unpacked in the job dir) for `cuobjdump -sass`.
- Environment-only settings, the same for both commits:
  - `-DPython3_EXECUTABLE=/usr/bin/python3` with `VIRTUAL_ENV` unset.
  - `CMAKE_PREFIX_PATH=<root>/usr:<TensorRT>`: yolox, the classifiers and others find TensorRT with a bare `find_library(nvinfer)`. Without it they print `TensorRT is NOT Available`, and yolox then fails to link `libautoware_tensorrt_yolox.so` against its unbuilt GPU preprocess functions, at both commits.
  - `CPATH=<root>/usr/include:<TensorRT>/include`: TensorRT as a system include, as the Ubuntu TensorRT packages install it. Without it, streampetr's `memory.cuh` cannot find `NvInferRuntime.h` at either commit. The orocos-kdl config also expects `/usr/include` to hold its headers.
  - `LIBRARY_PATH` and `LD_LIBRARY_PATH` set to the unpacked tree.
  - colcon run through `scripts/colcon_big.py`, so that `CMAKE_VERBOSE_MAKEFILE=ON` does not hang it (lesson below).

Not checked: anything at run time on an NVIDIA GPU (`cuda-not-validated`: engine builds, inference, the GPU gtests, node runs), the lint tests, a build without a build type, other CUDA, TensorRT or host-compiler versions, and the stage-1 packages beyond the identity shown, since they did not change.

## Lesson for moat-porting: an Autoware CUDA + TensorRT check from a TensorRT tarball and the ROS debs

Extends `## Lesson for moat-porting: ROS 2 from debs on a fleet host with no root` and `## Lesson for moat-porting: comparing CUDA host objects across two checkouts`.
- **Verbose colcon builds.** colcon reads each build's output through asyncio with the default 64 KiB line limit, so `CMAKE_VERBOSE_MAKEFILE=ON` hangs it on an over-long link or nvcc line. Rather than dropping the verbose build, start colcon from a ten-line wrapper that replaces `asyncio.create_subprocess_exec` and `create_subprocess_shell` with versions defaulting `limit=1 << 26`, then calls `colcon_core.command.main()` (`<job>/w-aw/scripts/colcon_big.py`). Assigning `__kwdefaults__` does not work on Python 3.12.
- **TensorRT from the tarball.** Many Autoware packages find TensorRT with a bare `find_library(nvinfer)` and include `NvInfer.h` without an include directory. With the tarball, put its root on `CMAKE_PREFIX_PATH` and its `include` on `CPATH`. Otherwise they print `TensorRT is NOT Available` and silently drop their GPU targets: a false pass, or, for yolox, a link failure.
- **CPATH is safe after all if the mirror is.** The unpacked tree's `usr/include` may be put on `CPATH` (orocos-kdl's config adds no include directory and expects `/usr/include` to hold `kdl/`), provided the mirroring step never links the host's top-level `include/*.h` or the libc/libstdc++ directories into it. The earlier "do not set CPATH" warning applies to a tree whose mirror did that.
- **The private apt drops other lists.** `apt-get update` with a narrower source list (for example only the CUDA repository, to fetch `cuda-nvdisasm-12-8`) deletes the lists of every source no longer configured. Add the extra repository to the private `sources.list.d` instead of overriding `SourceList`.
- **Comparing objects across workspaces.** Substitute the equal-length workspace name in the raw bytes before comparing. For linked ELF files, also remove `.note.gnu.build-id`, which hashes those paths. When an include moves (a compat header at the top of a header instead of a direct include in the `.cu`), nvcc may emit the same kernels in a different order. Then `__cudaRegisterAll`, the cubin order and PTX's `$L__BB<n>_` labels all change. Compare per function (SASS `Function :` blocks, PTX `.entry` bodies with labels masked, host `objdump` split by symbol) instead of whole listings.

## Porter: stage 1 rework (AUTOWARE_HIP) (2026-12-09/10, porter agent, linux-gfx942 fleet job mi300c-20261209-151018-s1rework-autoware-universe-prompt; AMD Instinct MI300X, HIP_VISIBLE_DEVICES=3 pinned by the dispatcher)

Requested by Jeff Daily (Decision 8 b, then 8a a, 2026-12-09): move the three stage-1 packages to the 2026-12-02 AUTOWARE_HIP ruling, each package with its own explicit, namespaced compat header that each file includes (no force-include, no stand-in CUDA header on the include path), nothing in autoware_cuda changed and its header not used. Fork `moat-port` 07ecd94 -> **47cbc73a0985936ae6473583629f1e7f1472487c**, 3 commits (one per package), plain `git push`, `advance-head` recorded. `pr-state`: none, before and after. surface.json unchanged (no entry named the old mechanism; the 23 stage-1 entries stay `covered`).

**State path.** moatlib refused `set-state ... porting` from `ported` ("illegal transition ported -> porting"; it named no route). The table allows `ported -> reviewing -> changes-requested -> porting`, so the records took that path (records only: no review was performed, no finding recorded, and the lock was held by this job from the first step). The review that follows covers stage 2 and this rework together.

**Local redo before the first push.** My first local commit of the preprocessor accidentally also carried the staged deletions of the other two packages' old headers. Nothing had been pushed; I reset the three local commits (`git reset --soft 07ecd94`) and re-made them so each touches only its own package. The tree is identical to the first attempt (`git diff` empty). No pushed or validated commit was rewritten.

### Open for a person (nothing below was decided by the porter)

1. **`<pkg>_USE_HIP` export.** The request said `<pkg>_USE_HIP` is "still exported"; no autoware_universe package exports it, stage 1 or stage 2 (no `CONFIG_EXTRAS`, no `<pkg>_USE_HIP` anywhere in the 17 packages at 07ecd94). Only autoware_cuda's and cuda_blackboard's packages export theirs. I added nothing (question 1 below).
2. **Stage 1 and stage 2 headers now differ on CUDA.** Stage 1 follows the request's "guarded so CUDA builds see no change in preprocessed output": each stage-1 header is empty with CUDA, and the original `<cuda_runtime.h>` / `<cuda_runtime_api.h>` / `<cub/...>` includes stay in place under `#if !defined(__HIP_PLATFORM_AMD__)`. Stage 2's headers include `<cuda_runtime.h>` (and frnet/streampetr more) on CUDA and replaced the original includes, which reorders includes for g++ TUs and added CUB to frnet's postprocess TU (the gfx950 check at 07ecd94). Question 2 below.
3. **07ecd94's stage 1 no longer built against autoware_cuda `moat-port`.** autoware_cuda_utils stopped exporting its stand-in `cuda_runtime.h` (gone already at be397b6; 78e40fa has `autoware/cuda_utils/cuda_runtime_compat.hpp` only), so at 07ecd94 the preprocessor fails with `'cuda_runtime.h' file not found` (this job's environment proof build, `env/logs/build_ws-ws_check.log`). This rework is what fixes it. The stage-2 porter's note that all 17 built against be397b6 cannot be reproduced here.
4. **Deferral `autoware-ogm-tests-hip-when-reenabled`.** Its cause was that `test/test_utils.cpp`, compiled by g++, reached `cuda_pointcloud.hpp`, which only the force-included mapping served. `cuda_pointcloud.hpp` now includes the package header, and `test_utils.cpp` compiled by g++ in the out-of-tree harness builds and passes 20/20 against this head. Whether that closes the deferral is a person's call (`deferred.py close`); I did not uncomment upstream's disabled tests.
5. Unchanged: fork default branch, the stage-1 README build-type question (Porter round 5), the stage-2 open items.

### What changed on the fork (07ecd94..47cbc73; each commit `Signed-off-by: Jeff Daily <jeff.daily@amd.com>`, AI disclosure, fenced Test Plan; titles 66/69/72)

- `3751f560e` `[ROCm] Use AUTOWARE_HIP and an included header in the preprocessor` (autoware_cuda_pointcloud_preprocessor, 27 files)
- `c7cf1e553` `[ROCm] Use AUTOWARE_HIP and an included header in ground segmentation` (autoware_ground_segmentation_cuda, 10 files)
- `47cbc73a0` `[ROCm] Use AUTOWARE_HIP and an included header in the occupancy grid map` (autoware_probabilistic_occupancy_grid_map, 8 files)

The pattern, the same in each package:
- **CMake.** `option(AUTOWARE_CUDA_USE_HIP ...)` -> `option(AUTOWARE_HIP "Build with HIP for AMD GPUs even if CUDA is found" OFF)`; `if(NOT AUTOWARE_HIP) find_package(CUDA)`; the `FATAL_ERROR` names `AUTOWARE_HIP`; the status line is `AUTOWARE_HIP is ON, building <pkg> with HIP <ver>` with the option and `cuda was not found, building <pkg> with HIP <ver>` without (stage 2's wording pattern; stage 1 keeps upstream's "was"). CUDA is still tried first. The force-include (`add_compile_options("$<$<COMPILE_LANGUAGE:HIP>:-include;...>")`) and `${CMAKE_CURRENT_SOURCE_DIR}/hip/include` on the include path are gone; hipCUB is still added as SYSTEM include directories only. The occupancy grid keeps `-Wno-error=unused-value` for HIP sources. No package uses upstream's `CUDA_AVAIL` pattern (all three test `CUDA_FOUND`), so no `HIP_AVAIL` was added; the existing local `USE_HIP` stays. A `# cspell: ignore` line was added in the preprocessor and ground segmentation, as stage 2 has.
- **Headers.** `hip/` deleted in all three packages (the force-included `*_hip_compat.hpp`, and the CUB stand-ins `cub/cub.cuh`, `cub/device/device_radix_sort.cuh`, `cub/device/device_run_length_encode.cuh`). New, installed with the package's includes: `include/autoware/cuda_pointcloud_preprocessor/cuda_runtime_compat.hpp`, `include/autoware/cuda_scan_ground_segmentation/cuda_runtime_compat.hpp`, `include/autoware/probabilistic_occupancy_grid_map/cuda_runtime_compat.hpp`. Under `__HIP_PLATFORM_AMD__` each includes `<hip/hip_runtime.h>` and `#define`s exactly the names the old force-included header mapped (re-checked against every `cuda[A-Z]*` identifier the package spells; all mappings that overlap cuda_blackboard's and autoware_cuda_utils' headers are token-identical, so redefinition is legal; the build has 0 macro-redefinition warnings). In HIP-compiled sources (`__HIPCC__`) the preprocessor's header also includes hipCUB (`namespace cub = hipcub`), `<cuda/std/cmath>`, `<cuda/std/functional>` and `<thrust/system/hip/execution_policy.h>` with `namespace thrust { namespace cuda = ::thrust::hip; }`, and ground segmentation's includes hipCUB. With CUDA each header is empty apart from its include guard.
- **Sources.** 30 files: each file that included `<cuda_runtime.h>`, `<cuda_runtime_api.h>` or a CUB header now includes `"autoware/<ns>/cuda_runtime_compat.hpp"` (placed by clang-format 23.1.1 in its first include group), and the original CUDA include lines stay where they were inside `#if !defined(__HIP_PLATFORM_AMD__)` ... `#endif`. No other source line changed.
- **READMEs.** The ROCm sections name the header instead of the force-include and stand-ins, and `-DAUTOWARE_HIP=ON` replaces `-DAUTOWARE_CUDA_USE_HIP=ON`.
- **Harness (MOAT side, `harness/ground_segmentation/CMakeLists.txt`).** Uses the old force-include only when the fork tree still has `hip/include/cuda_ground_segmentation_hip_compat.hpp`, so it builds against fc79489 and against this head.

### What a CUDA build sees (no nvcc on this host; checked structurally, the nvcc compile is owed on the gfx950 host)

`agent_space/cuda_view_check.py` (evaluates the `__HIP_PLATFORM_AMD__` guards as a CUDA build does and drops the compat include) over all 30 changed C/C++/CUDA files vs fc79489: 22 identical, 8 differ only by one blank line where the compat include sits, 0 with any other difference, include order unchanged. `g++ -E -P` of each new header without `__HIP_PLATFORM_AMD__` is empty and `-dM` adds exactly one macro (its include guard). So a CUDA TU sees one extra small header file that defines its include guard, plus `__LINE__` values shifted by 2-5 lines below the edits (as in `CHECK_CUDA_ERROR`); the token streams are otherwise those of fc79489. CMake on CUDA: only `option(AUTOWARE_HIP ...)` (rename) and `if(NOT AUTOWARE_HIP)` are reached; every other changed line is inside `if(NOT CUDA_FOUND)` / `if(USE_HIP)`.

### For the CUDA compile check (nvcc 12.8 + TensorRT on the gfx950 host)

Compare 07ecd94 with 47cbc73 (stage 2 untouched: `git diff --stat 07ecd94 47cbc73` is the 3 stage-1 packages only). CUDA-visible changes:
- New installed headers (empty on CUDA): the three `cuda_runtime_compat.hpp` above.
- Files gaining the compat include and a guard around their existing CUDA include(s): preprocessor `include/autoware/cuda_pointcloud_preprocessor/{common_kernels.hpp, outlier_kernels.hpp, undistort_kernels.hpp, cuda_concatenate_data/cuda_combine_cloud_handler_kernel.hpp, cuda_downsample_filter/cuda_voxel_grid_downsample_filter.hpp, cuda_downsample_filter/thrust_custom_allocator.hpp, cuda_outlier_filter/cub_executor.hpp, cuda_outlier_filter/cuda_polar_voxel_noise_filter.hpp, cuda_outlier_filter/cuda_polar_voxel_outlier_filter.hpp}`, `src/cuda_concatenate_data/{cuda_combine_cloud_handler.cpp, cuda_combine_cloud_handler_kernel.cu}`, `src/cuda_downsample_filter/cuda_voxel_grid_downsample_filter.cu`, `src/cuda_outlier_filter/{cuda_polar_voxel_noise_filter.cu, cuda_polar_voxel_outlier_filter.cu}`, `src/cuda_pointcloud_preprocessor/{cuda_pointcloud_preprocessor.cu, cuda_pointcloud_preprocessor_node.cpp}`, `test/test_cuda_pointcloud_preprocessor.cpp`, `test/cuda_concatenate_data/test_cuda_combine_cloud_handler.cpp`; ground segmentation `include/autoware/cuda_scan_ground_segmentation/{cuda_common.hpp, cuda_mempool_wrapper.hpp, cuda_stream_wrapper.hpp, device_vector.hpp, cuda_scan_ground_segmentation_filter.hpp, cuda_utility.cuh}`, `src/cuda_scan_ground_segmentation/cuda_scan_ground_segmentation_filter.cu`; occupancy grid `include/autoware/probabilistic_occupancy_grid_map/{utils/utils_kernel.hpp, utils/cuda_pointcloud.hpp, updater/binary_bayes_filter_updater_kernel.hpp, updater/log_odds_bayes_filter_updater_kernel.hpp}`, `src/pointcloud_based_occupancy_grid_map/pointcloud_based_occupancy_grid_map_node.hpp`.
- CMakeLists.txt of the three packages: the option rename and `if(NOT AUTOWARE_HIP)` on the CUDA path; the rest is HIP-branch only. Cache entry `AUTOWARE_HIP:BOOL=OFF` replaces `AUTOWARE_CUDA_USE_HIP:BOOL=OFF`.
- Expected result: nvcc command lines, host compile commands, link lines and device SASS/PTX identical to 07ecd94; host objects differ only in `__LINE__` immediates; install trees gain the three headers.

### Environment (job directory only; nothing shared on the host changed)

The stage-2 job directory and all autoware_cuda job directories were gone from this host, so nothing could be copied; everything was rebuilt here from the recorded recipes by a helper agent (full report `env/logs/env_report.md` in the job):
- TheRock ROCm 10.2.0 in `$FLEET_VENV` (`rocm[devel,device-gfx942]==10.2.0`, `rocm-sdk init`), HIP 7.17.26434, AMD clang 24.0.0git.
- MIGraphX 2.19.0 (AMDMIGraphX f0239c9655a4, rocMLIR e0fd0dab, protobuf v30.0 built with the SDK clang, abseil 20250512.0, json v3.8.0, msgpack cpp-3.3.0, rocm-cmake 6a7c5b73), `GPU_TARGETS=gfx942`, package registry off; `migraphx-driver verify` passes mnist-12 and dummy_network on GPU 3.
- ROS 2 Jazzy and the released Autoware debs (1024 debs unpacked, relocated; libfmt-dev 9.1.0, gtest 1.14, libarmadillo12 added after a runtime gap); colcon 0.21.3 from the debs under `/usr/bin/python3` 3.12 (the OS Python the ROS debs need; `VIRTUAL_ENV` unset, `-DPython3_EXECUTABLE=/usr/bin/python3`); every other Python step used `$FLEET_VENV/bin/python`.
- Underlay (25 packages, rc 0): **AMD-Ecosystem/autoware_cuda `moat-port` 78e40fa3ece6b53766c659e8917ce5227d69dff6** (`AUTOWARE_HIP is ON, building autoware_cuda_utils with HIP 7.17.26434`, `building autoware_tensorrt_common with MIGraphX 2.19.0`), **cuda_blackboard `moat-port` 2a121244557e06bf2a5de13c9a11af024ba4dfec** with negotiated eac198b5, autoware_core 15408eb6 (4 packages), managed_transform_buffer 6c9a65b5, tier4_autoware_msgs efa41293, autoware_cmake/lint_common 9849ad2e, tensorrt_cmake_module c9384302, and 9 in-repo dependencies from the fork at 07ecd94.
- Models: the 12 AutowareFoundation Hugging Face repositories at the stage-2 tags, linked under `env/autoware_data/ml_models`; tests run with `HOME=<job>/env`.
- Checks: `grep -rao 'fleet/jobs/...'` over `env` names only this job; all 26 CMakeCache.txt files reference only this job; RUNPATHs point only inside this job or to system paths; an `ldd` sweep over 382 ELF files finds nothing "not found".
- `MAX_JOBS` 96 respected; every GPU run under `ulimit -c 0` and `timeout`, GPU 3.

### Baseline for comparison

fc79489's stage 1 cannot build against autoware_cuda 78e40fa (item 3). For a like-for-like baseline, `git archive fc79489` was built over the same underlay with autoware_cuda_utils 992d7034's stand-in directory (`autoware_cuda_utils/hip/include`, the commit fc79489 was validated with) added by `-isystem` for that build only (`w/ws_fc`); the rework was built from `git archive 47cbc73` in a path of the same length (`w/ws_s1`). Both Release, `BUILD_TESTING=ON`, gfx942.
- **Device code:** gfx942 ISA (`clang-offload-bundler --unbundle`, `llvm-objdump -d`) identical for all 9 device objects (8 preprocessor `.cu`, ground segmentation 6,766 lines) and for the occupancy grid's `-fgpu-rdc` linked device library (6,541 lines).
- **Host code:** `objdump -d -r` of all 47 objects: 36 identical once HIP's per-TU `__hip_cuid_<hash>` names are masked; the other 11 differ only in integer immediates shifted by +3, +4 or +5, the line counts added above `CHECK_CUDA_ERROR` (`__LINE__`) sites.

### Builds at 47cbc73 (all rc 0)

- Stage 1, `-DCMAKE_BUILD_TYPE=Release -DAUTOWARE_HIP=ON -DBUILD_TESTING=ON`: `AUTOWARE_HIP is ON, building <pkg> with HIP 7.17.26434` for all three; 0 macro-redefinition warnings; remaining warnings are upstream's (unused-value from `[[nodiscard]]` hipError_t, sign-compare, unused private fields, reorder-ctor), as before.
- Stage 1, the README commands in turn from an empty workspace (`colcon build --packages-up-to <pkg> --cmake-args -DCMAKE_PREFIX_PATH=<ROCm SDK> -DCMAKE_HIP_ARCHITECTURES=gfx942`, no build type, no option, tests on; plus the environment-only `-DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DPython3_EXECUTABLE=/usr/bin/python3`): 53 s, 35 s, 93 s, each `cuda was not found, building <pkg> with HIP 7.17.26434`; caches `AUTOWARE_HIP:BOOL=OFF`, `CMAKE_BUILD_TYPE=` empty, `BUILD_TESTING=ON`.
- All 17 port packages plus autoware_traffic_light_pipeline, autoware_euclidean_cluster and autoware_bytetrack, Release `-DAUTOWARE_HIP=ON`, `-DCMAKE_PREFIX_PATH=<ROCm SDK>;<MIGraphX prefix>`: 20 packages, 469 s.
- The same 20 in the README form (no option, no build type, tests on): 20 packages, 353 s, 16 HIP status lines (`pointpainting` prints for image_projection_based_fusion, apollo prints none by design).

### Tests at 47cbc73 (`ulimit -c 0`, `timeout`, GPU 3)

- **Preprocessor gtests**, Release build, `colcon test --packages-select autoware_cuda_pointcloud_preprocessor --ctest-args -R test_cuda --repeat until-fail:20`: 20 `[  PASSED  ] 20 tests` and 20 `[  PASSED  ] 8 tests` blocks, 40 ctest passes, 0 failures. Documented build: test_cuda_combine_cloud_handler 8/8 in 20/20 runs, test_cuda_pointcloud_preprocessor 19/19 in 20/20 runs with `--gtest_filter=-*UndistortionLeavesXyzirctTimeStampsUntouched`; that test alone aborts on upstream's `twist_global_stamp_nsec > pointcloud_stamp_nsec` assert, exactly as at fc79489 (deferral `autoware-undistort-test-trips-stamp-assert`). `AMD_LOG_LEVEL=3`: `Gfx Major/Minor/Stepping: 9/4/2`, `Device ID: 0x74a1`.
- **Ground-segmentation reference harness** (`harness/ground_segmentation`, against the 47cbc73 library): `./gs_fixed 20 <seed>` for seeds 7/11/23: 60 of 60 runs with 0 mismatches against the CPU reference, 0 missing, identical to run 0; label hashes `04516cba11e18f95`, `7cd4bb48f4483e7f`, `957f6d786c501316` (identical to every earlier round); seed 7 150,516 ground / 4,848 non-ground. Naive variant `gs_naive 3 7`: 66,910 mismatches, all in the 180 odd sectors, hash `53c7d5f9646c3315` (unchanged).
- **Occupancy grid** (`harness/occupancy_grid_map` built out of tree against the 47cbc73 install, with the harness-only `-DCMAKE_PROJECT_INCLUDE` of `enable_language(C)` + `find_package(MPI COMPONENTS C)` for VTK, as on gfx1100), `--repeat until-fail:20`: test_utils, costmap_unit_tests, fusion_policy_unit_tests, test_pointcloud_based_method (GPU node) and test_ogm_geometry 20/20 each; test_synchronized_grid_map_fusion_node failed once (`IndexError ... msg_buffer[-1]`, the known publish-before-discovery race on that CPU-only node). Counted over 40 single runs each, back to back: **2 of 40 failures on 47cbc73 and 2 of 40 on the fc79489 baseline** (the fc79489 baseline's own x20 run passed 120/120). Same rate on both, and the fusion node's objects differ from fc79489 only in `__LINE__` immediates, so it is the environment's race, not the rework.
- **Stage-1 lint** (documented build, `-E test_cuda`): 183 results, 0 errors, 0 failures, 64 skipped (cppcheck 2.13 on ament_cppcheck's slow list), the same as gfx1100's fc79489 run.
- **Stage 2 still passes** (`colcon test --packages-select <14 stage-2 packages + 3 consumers> --ctest-args -R test_ --timeout 1200`, `HOME=<job>/env`, Release `AUTOWARE_HIP=ON` workspace): **379 results, 0 errors, 0 failures, 2 skipped** (the lamp recognizer, item 5 of stage 2). At 07ecd94 against autoware_cuda be397b6 it was 379 with 1 failure: `DetectReturnsEmptyObjectsForBlankImage` now passes (test_tensorrt_yolox_detector 3/3), consistent with autoware_cuda 78e40fa's row-major MIGraphX outputs (`a219e86`). Not a change in this round's code; the stage-2 output-layout open item should be re-read against 78e40fa by the review.
- **Node probes, baseline vs rework** (rewritten by a helper agent because the 2026-11-24 probes were lost with their job directory; scripts now kept in `harness/node_probes/`, run as `AW_JOB=<job> run.sh <fc|s1> <probe>.py <ROS_DOMAIN_ID>`; each node under `ulimit -c 0` and `timeout`, baseline and rework run one after the other on the same seeded inputs; `compare.py` compares the raw bytes of every output message):

| # | Probe | Counts | fc79489 vs 47cbc73 | Self-check |
|---|---|---|---|---|
| 1a | voxel downsample, 32x16x8 grid | 4096 of 4096 | byte-identical | max centroid error 4.77e-7 |
| 1b | voxel downsample, 40x25x8 grid | 19,713 for 8,000 voxels | byte-identical | equals a numpy model of the upstream radix `end_bit` bug (`cuda-voxel-downsample-radix-end-bit`); the earlier 27,548 came from the lost scene |
| 2 | preprocessor, 57,600-pt 32-ring scan, vx 0 / vx 10 + yaw / vx 0 | 56,582 / 56,586 / 56,582 | byte-identical | vx 0 output equals the transformed input subset, max error 3.81e-6 m |
| 3 | concatenate, 3 lidars, GPU vs upstream CPU node | 60,000 per case | identical sorted by point id | max GPU-CPU 3.81e-6 m; late lidar shifted +0.200 m by both |
| 4 | polar noise filter vs CPU node, seeds 3/11/29 | 69,382 / 69,054 / 69,187 | byte-identical | GPU set == CPU set |
| 5 | polar outlier filter vs CPU node, seeds 3/11/29 | 68,676 / 68,580 / 68,501 | byte-identical | GPU set == CPU set (the earlier one-point swap did not occur with these scenes) |
| 6 | ground segmentation node, harness scenes 7/11/23 | seed 7: 150,516 / 4,848 | byte-identical | exact vs the CPU reference, no duplicates |
| 7 | component container, preprocessor loaded first | as 2 and 6 | byte-identical | both correct; ground-segmentation-first fails to load the preprocessor ("Failed to find class"), the registered upstream issue `autoware-gs-component-preloads-preprocessor-components`, on both |
| 8 | occupancy grid, projective blind spot, wall at 10.1 m, 5 frames | 13 cells 99, 144 cells 1, rest 50 | byte-identical | wall 99, behind and side 50; free cells end at 5.0 m with this scene (5.5 m with the lost one), the same on both builds |

  Probe 3's GPU output orders the lidar segments differently from run to run within each build (upstream behavior), so it is compared sorted by point id. The preprocessor's shipped `cuda_pointcloud_preprocessor.param.yaml` lacks the required `crop_box.negative` and has an all-zero crop box, so probe 2 supplies a crop box (upstream config, not the port). **New finding, not the rework:** `cuda_polar_voxel_noise_filter_node` sometimes crashes on SIGINT after publishing (segfault, or "corrupted double-linked list"), baseline 3 of 7 runs and rework 5 of 7; outputs are unaffected; registered as deferral `autoware-cuda-noise-filter-sigint-crash` (not root-caused, not checked on CUDA).

### What the review must check

The review covers stage 2 (`fc79489...07ecd94`, see "Porter stage 2", its own list) and this rework (`07ecd94...47cbc73`, 3 commits) together.
1. That every CUDA-visible edit in the rework is an added compat include, a guard around an existing CUDA include, or the option rename (`cuda_view_check.py` result above; reproduce by reading the diff).
2. That each header's name list is complete and every mapping right, and that the `__HIPCC__`-only parts (hipCUB, libcu++ extras, `thrust::cuda` alias) are never needed by a g++-compiled source (the preprocessor's concatenate node stays on g++ and builds).
3. The design choice in Open item 2 (empty-on-CUDA headers and guarded original includes in stage 1, versus stage 2's headers that include the CUDA headers), and whether the branch should use one form.
4. Upstream style: clang-format placed the compat include in the first include group; the guard sits mid-group in four `.cu` files (e.g. `cuda_pointcloud_preprocessor.cu` keeps `<cub/cub.cuh>` and `<cuda_runtime.h>` guarded in place). cpplint, copyright and lint_cmake pass.
5. Commit hygiene of the 3 commits: titles 66/69/72, `[ROCm]`, AI disclosure, fenced Test Plans with literal commands (`/opt/rocm` stands for the ROCm prefix, as the READMEs say), Jeff's sign-off, no trailer. The Test Plan of the occupancy grid commit refers to tests "built separately" (upstream keeps them disabled), without naming the harness.
6. The fc79489 baseline used autoware_cuda_utils 992d7034's stand-in directory on the include path; that is a comparison device only, never part of the fork.

### Questions for Jeff (one per item, each with a recommendation)

1. **`<pkg>_USE_HIP` for autoware_universe packages.** None of the 17 exports it, and nothing consumes one. Options: (a) leave it out; (b) add a `CONFIG_EXTRAS` export to each package that has a HIP branch. Recommended: (a), since no package reads it and adding one is new CMake on both paths.
2. **One header form across the branch.** Stage 1 now uses headers that are empty with CUDA, with the original CUDA includes guarded in place (zero preprocessed change on CUDA). Stage 2 uses headers that include the CUDA headers, which reorders includes for g++ TUs and added CUB to frnet's postprocess TU. Options: (a) a stage-2 follow-up round converts stage 2 to the guarded form; (b) convert stage 1 back to stage 2's form; (c) keep both. Recommended: (a), because it is the form that leaves CUDA builds unchanged, and doing it before the review avoids reviewing stage 2 twice.
3. **Deferral `autoware-ogm-tests-hip-when-reenabled`.** Its cause (g++-compiled `test_utils.cpp` reaching names only the force-include mapped) is gone, and that file now builds and passes 20/20 out of tree. Recommended: close it as done (`deferred.py close`).
4. **Deferral `autoware-cuda-noise-filter-sigint-crash`** (new, upstream behavior on ROCm at fc79489 and 47cbc73 alike). Recommended: defer, and run the same probe once on an NVIDIA host before anyone reports it upstream.

### Lesson for moat-porting: a removed stand-in in a dependency silently breaks consumers that are not rebuilt

When a dependency stops exporting a stand-in header (autoware_cuda_utils' `cuda_runtime.h` directory, replaced by an explicit header), every consumer that still `#include <cuda_runtime.h>` on its HIP branch breaks at its next build, while the consumer's recorded validation (made against the old dependency) still reads green. After any dependency round that removes a stand-in or an exported include directory, rebuild every consumer port against the new dependency head before trusting its status, and record the dependency sha with each validation. For a like-for-like comparison of the old consumer commit, put the old dependency's stand-in directory on that one build's include path (`-isystem`) instead of building the old dependency, so both sides share every other dependency. (autoware_universe stage 1 against autoware_cuda 78e40fa.)

## NVIDIA H100 check of `autoware-cuda-noise-filter-sigint-crash` (2026-12-09, Jeff's ruling)

Upstream 6cea1ac, unmodified, built with CUDA 13.0.88 (Autoware Foundation image `universe-devel-cuda-jazzy-20261125-amd64` under rootless enroot, bounded Slurm `srun` jobs on an H100; only `-DCUDA_NVCC_FLAGS=-gencode arch=compute_90,code=sm_90` added because upstream lists no sm_90 for CUDA >= 12.8), same probe (`harness/node_probes/p45_polar.py --filter noise`), same RMW profile: `cuda_polar_voxel_noise_filter_node` segfaults at SIGINT shutdown in 28 of 30 runs (exit 245), the other 2 hang past 8 s and are killed; GPU output correct in all 30 (counts 69,382 / 69,054 / 69,187, as on ROCm). ROCm gfx942: 3/7 at fc79489, 5/7 at 47cbc73. Backtrace: `cuMemFreeAsync` <- `cudaFreeAsync` <- `autoware::cuda_utils::make_unique` deleter <- `~CudaPolarVoxelNoiseFilter()`. Cause (source read at upstream main, consistent with the backtrace; fix not tested): the destructor body destroys `mem_pool_` and `stream_`, and the members declared after them (`cub_executor_`'s pooled buffers) are destroyed after the body and call `cudaFreeAsync` on the destroyed stream and pool. **Upstream bug, not ROCm-specific.** Scripts and logs: laptop `agent_space/autoware-nvidia-sigint/` (RESULT.md, run2.log).
## Porter: stage 2 header form (2026-12-10, porter agent, linux-gfx942 fleet job mi300c-20261209-170515-s2guard-autoware-universe-prompt; AMD Instinct MI300X, HIP_VISIBLE_DEVICES=3 pinned by the dispatcher)

Requested by Jeff Daily as a short follow-up to the stage 1 rework, answering its question 2 with (a): convert stage 2's compat headers to the guarded form stage 1 uses, so the branch has one header form. Fork `moat-port` 47cbc73 -> **b2267776c56ca7348b28419588d23a51f646bcd8**, 10 commits on top, plain `git push`, `advance-head` recorded. `pr-state`: none, before and after. surface.json unchanged.

**State path.** moatlib again refused `set-state ... porting` from `ported` ("illegal transition ported -> porting"), so the records took `ported -> reviewing -> changes-requested -> porting` (records only: no review was performed, no finding recorded; the lock was this job's from the first step).

### What changed on the fork (47cbc73..b2267776; every commit `Signed-off-by: Jeff Daily <jeff.daily@amd.com>`, prose AI mention, Test Plan with literal commands)

- `884d814` `[ROCm] Guard the CUDA includes in autoware_tensorrt_classifier`
- `f3b4b1d` `[ROCm] Guard the CUDA includes in autoware_tensorrt_yolox`
- `a576c92` `[ROCm] Guard the CUDA includes in autoware_lidar_centerpoint`
- `2190a17` `[ROCm] Guard the CUDA includes in autoware_image_projection_based_fusion`
- `47040a2` `[ROCm] Guard the CUDA includes in autoware_lidar_transfusion`
- `9291216` `[ROCm] Guard the CUDA includes in autoware_lidar_frnet`
- `bec5325` `[ROCm] Guard the CUDA includes in autoware_calibration_status_classifier` (72 characters)
- `a562bc5` `[ROCm] Guard the CUDA includes in autoware_camera_streampetr`
- `c0cbdea` `[ROCm] Guard the CUDA includes in autoware_diffusion_planner`
- `b226777` `[ROCm] Make four packages' CUDA runtime compat headers empty on CUDA` (traffic_light_classifier, simpl_prediction, shape_estimation, lidar_apollo_instance_segmentation: each changes only its header, because no file in them includes a CUDA runtime header itself)

38 files, +134 -60. The pattern:
- **Headers (13).** The `#else` branch (`<cuda_runtime.h>`; streampetr also `<cuda_fp16.h>`; frnet also `<cuda_fp16.h>` and, under `__CUDACC__`, `<cub/device/device_radix_sort.cuh>`) is removed, and the line `// With CUDA it is empty: the sources include the CUDA headers themselves.` (stage 1's wording) follows the "Maps ..." comment. The HIP branch of every header is byte-for-byte unchanged, frnet's `__HIPCC__`-only hipCUB and `thrust::cuda` aliases included. All 16 compat headers on the branch now have the same form.
- **Sources (25).** Each file whose upstream 6cea1ac text had CUDA includes was regenerated from that upstream text (`harness/header_form/s2_guard.py`): every run of `<cuda_runtime.h>`, `<cuda_runtime_api.h>`, `"cuda_runtime_api.h"`, `<cuda.h>`/`"cuda.h"`, `<cuda_fp16.h>`, `<cublas_v2.h>`, `<curand.h>` and `<cub/...>` includes stays where it was inside `#if !defined(__HIP_PLATFORM_AMD__)` ... `#endif`, and `#include "autoware/<ns>/cuda_runtime_compat.hpp"` is inserted before the first include, then clang-format 23.1.1 placed it. This restores the `cuda.h` includes stage 2 had dropped (classifier, yolox, centerpoint, pointpainting, transfusion, streampetr) and the classifier's `cublas_v2.h`/`curand.h`, guarded, so CUDA consumers of the installed headers see the upstream includes. Files whose upstream text has no CUDA include (stage 2 only added the compat include: streampetr `preprocess.hpp` and `circle_nms_kernel.hpp`, centerpoint and transfusion `circle_nms_kernel.hpp`, apollo `detector.cpp`, `tensorrt_shape_estimator.cpp`, `trt_simpl.hpp`, both `calibrator.hpp`, `cnn_lamp_recognizer.cpp` and its test) and streampetr `network.cpp` (the `AUTOWARE_TENSORRT_COMMON_MIGRAPHX` blocks) were left as they were. Files that had dropped their CUDA includes and relied on the header coming in through another include (streampetr `network.hpp`, `node.hpp`, `postprocess_kernel.hpp`, centerpoint `postprocess_kernel.hpp`, transfusion `preprocess_kernel.hpp`, the two diffusion planner inference headers, both frnet `.cu` files) now include the compat header themselves, as the ruling's "each file includes" asks. No CMakeLists.txt, README or non-include line changed.

### CUDA side, shown by script (no nvcc on this host; the nvcc + TensorRT compile is owed on the gfx950 host)

- `harness/header_form/cuda_view_check.py <repo> 6cea1ac <stage-2 package dirs>` (stage 1's `cuda_view_check.py`, extended to treat `#ifdef`/`#ifndef AUTOWARE_TENSORRT_COMMON_MIGRAPHX` as a CUDA build does and to accept `<...>` compat includes): every C/C++/CUDA file stage 2 changed, 37 files, reduces to its upstream 6cea1ac text: **24 identical, 13 differing only in blank lines, 0 other, include order unchanged**. With `__LINE__`, the only effect a CUDA TU sees is the line shift from the added compat include and guard lines (as in `CHECK_CUDA_ERROR` and the rclcpp logging macros). The stage-1 packages against fc79489: 30 files, 22 identical, 8 blank-line only, unchanged from the rework.
- Every one of the 16 compat headers (13 stage 2 + 3 stage 1): `g++ -x c++ -E -P <header>` prints nothing, and its `-dM` macro set minus that of an empty TU is exactly its include guard, without and with `-D__CUDACC__`.
- So the CUB pull-in that the 07ecd94 CUDA check found in frnet's `postprocess_kernel.cu` is gone (that TU again includes only `<cuda_runtime.h>` plus its own headers), as are the extra `cuda_fp16.h` in five streampetr headers and `cuda_runtime.h` in place of `cuda_runtime_api.h` under g++.

### ROCm side: gfx942 device code identical to 47cbc73

`git archive 47cbc73` (`w/src_b`) and the converted tree (`w/src_g`, verified identical to `git archive b2267776` for the 20 packages after committing) built side by side over the same underlay, Release, `-DAUTOWARE_HIP=ON`, `BUILD_TESTING=ON`, 20 packages each, rc 0, 6 min 36 s / 6 min 33 s. 0 macro-redefinition warnings in either; 1138 compiler warning lines in each. `harness/header_form/isa_cmp2.py`: for every ELF under build/ and install/ with a `.hip_fatbin` section, every offload bundle in it, the gfx942 code object compared by `llvm-objdump -d --mcpu=gfx942`, `llvm-readelf --notes` (kernel metadata: register counts, LDS, arguments), the `.rodata` dump (kernel descriptors) and the symbol set, with the path-derived `__hip_cuid_<hash>` masked: **49 of 49 identical** (27 per-TU kernel objects, 268,173 ISA lines, plus the 11 kernel libraries in build/ and install/, including the occupancy grid's `-fgpu-rdc` device link). Raw `.hip_fatbin` bytes differ for every object, the untouched stage-1 objects included, only because the cuid is derived from the source path; the symbol table also orders that one symbol differently.

### Builds at b2267776 (all rc 0)

- All 17 port packages plus autoware_traffic_light_pipeline, autoware_euclidean_cluster and autoware_bytetrack, Release, `-DAUTOWARE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx942 "-DCMAKE_PREFIX_PATH=<ROCm SDK>;<MIGraphX prefix>"`: 20 packages, 16 `AUTOWARE_HIP is ON, building ...` lines (apollo prints none by design; image_projection_based_fusion prints `pointpainting`).
- The README form in an empty workspace (no option, no build type, tests on; plus the environment-only `-DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DPython3_EXECUTABLE=/usr/bin/python3`): 20 packages, 345 s, 16 HIP status lines, none `AUTOWARE_HIP is ON`; caches `AUTOWARE_HIP:BOOL=OFF`, `CMAKE_BUILD_TYPE=` empty, `BUILD_TESTING=ON`.
- Lint: `ament_cpplint` on the 38 changed files: 1 error, `runtime/int` on `unsigned long long` in calibration's `preprocess_cuda.hpp`, which upstream 6cea1ac has too (line 108 there); `ament_copyright`: no problems, 35 files; `clang-format --dry-run --Werror` (23.1.1): clean. `utils/jargon.py --port autoware_universe`: clean (after creating the local `main` branch the tool resolves). `utils/prose.py` on the 10 commit messages: clean.

### Tests at b2267776 (`ulimit -c 0`, `timeout`, GPU 3)

- **Stage 2** (`colcon test --packages-select <14 stage-2 packages + 3 consumers> --ctest-args -R test_ --timeout 1200`, `HOME=<job>/env`, the Release `AUTOWARE_HIP=ON` workspace): **379 results, 0 errors, 0 failures, 2 skipped** (the lamp recognizer, stage 2 item 5), the same as the stage 1 rework. The first run took 24 s because it reused the compiled MIGraphX programs (`*.gfx942.fp16.mxr`) that the stage 1 rework job had left beside the models; they were moved aside (kept in `<job>/w/mxr_from_s1rework`) and the run repeated with every program compiled fresh: 379 / 0 / 0 / 2 again, 3 min 41 s, 6 programs rebuilt. Among them test_tensorrt_yolox_detector 3/3, test_cnn_classifier 10/10, test_cnn_lamp_recognizer 10 pass + 2 skip, test_model_inference, test_preprocessing, test_pointpainting 4/4, test_simpl 49/49, test_diffusion_planner 122/122, test_traffic_light_recognition_node 1/1.
- **Stage 1 gtests.** Release workspace, `colcon test --packages-select autoware_cuda_pointcloud_preprocessor --ctest-args -R test_cuda --repeat until-fail:20`: 20 `[  PASSED  ] 20 tests` and 20 `[  PASSED  ] 8 tests`, 40 ctest passes. README-form workspace: test_cuda_combine_cloud_handler 8/8 in 20/20 runs, test_cuda_pointcloud_preprocessor 19/19 in 20/20 runs with `--gtest_filter=-*UndistortionLeavesXyzirctTimeStampsUntouched`; that test alone aborts on upstream's `twist_global_stamp_nsec > pointcloud_stamp_nsec` assert, as before (deferral `autoware-undistort-test-trips-stamp-assert`). `AMD_LOG_LEVEL=3`: `Gfx Major/Minor/Stepping: 9/4/2`, `Device ID: 0x74a1`.
- Not rerun: the ground-segmentation and occupancy-grid harnesses and the node probes; their device code and the stage-1 sources are identical to 47cbc73.

### Environment (copied, not moved, from job mi300c-20261209-151018-s1rework-autoware-universe-prompt; nothing shared on the host changed)

- Copied with `cp -a`: the TheRock ROCm 10.2.0 SDK (`_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries`, `rocm_sdk*` and their dist-info) into `$FLEET_VENV`'s site-packages, then `hardlink` restored the hard links the per-directory copy had split (5.9 GiB saved); and from `env/`: `root` (relocated ROS debs), `deps` (MIGraphX 2.19.0 prefix, gtest-inc), `aw_ws` (underlay install and sources; build and log trees dropped), `models`, `autoware_data`, `etc`, `scripts`, `logs`, `env.sh`, and the source clones (autoware_cuda 78e40fa3, cuda_blackboard 2a121244, negotiated eac198b5, autoware_core 15408eb6, managed_transform_buffer 6c9a65b5, tier4_autoware_msgs efa41293, autoware_cmake 9849ad2e, tensorrt_cmake_module c9384302, autoware_universe), each `git status` clean. Not copied: the MIGraphX source and build tree, the apt cache, the GPU caches and the old workspaces. `env/bin` recreated with links to this venv's cmake 3.31.6, ctest, cpack and ninja.
- Repath: 25 symlinks relinked; 743 text files rewritten to this job's path; in 1,194 binary files (ELF, static archives, `.pyc`) the old path was replaced in place by this job's path plus a slash (same length), and the 12 RUNPATHs that then held `prompt//` normalized with patchelf (pip-installed in the venv). Afterwards `grep -rlaF mi300c-20261209-151018` over `env` and the venv finds only `env/logs/env_report.md`, the earlier job's report, which names that job on purpose; no symlink points there; the absolute RUNPATHs under the MIGraphX prefix, the underlay, the relocated root and the ROCm SDK point only into this job (25) or to system and build-farm paths that were there before; `ldd` on every `libmigraphx*.so` finds nothing missing.
- Re-verified: `hipconfig --version` 7.17.26434-0000000; `migraphx-driver verify` passes mnist-12 (22.9 s) and autoware_tensorrt_common's `dummy_network.onnx` (1.1 s) on GPU 3, `[ MIGraphX Version: 2.19.0.f0239c9 ]`.
- Disk: the host's root filesystem had 25 GB free at the start and fell to 0 while three other jobs were writing; the first pair of builds failed with ENOSPC and was deleted and redone after space came back (about 70 GB). `MAX_JOBS` 64 respected (two builds of 32 in parallel). Build and test commands were not wrapped with `utils/timeit.sh`, so no telemetry was recorded for this round.

### What the review must check

The review covers stage 2 (`fc79489...07ecd94`), the stage 1 rework (`07ecd94...47cbc73`) and this round (`47cbc73...b2267776`, 10 commits) together.
1. That each of this round's source edits is a guard around an upstream CUDA include, a restored upstream CUDA include inside a guard, or an added compat include (`harness/header_form/cuda_view_check.py` result above), and that each header's change is only the removed `#else` branch and the comment line.
2. That no HIP-compiled or g++-compiled ROCm TU lost a declaration it needed: on ROCm, files that dropped their CUDA includes now include the compat header themselves, so nothing relies on another header's include order any more. The 49/49 ISA identity and the two clean builds cover the HIP TUs; a host-object comparison was not made.
3. Commit bodies of stage 2 that are now stale: `3e4bce7` and the other 13 stage-2 commits say the compat header includes `cuda_runtime.h` on CUDA and (classifier, yolox and others) that unused `cuda.h`/`cublas_v2.h`/`curand.h` includes were dropped. Pushed history cannot change; this belongs on the PR-preparation squash list (see the question below).
4. Commit hygiene of the 10 commits: titles 54-72 characters with `[ROCm]`, AI disclosure, fenced Test Plans with literal commands (`/opt/rocm` stands for the ROCm prefix, as the READMEs say), Jeff's sign-off, no trailer.
5. The stage-2 READMEs describe the build only and do not name the header; the stage-1 READMEs do. Left as it was.

### For the CUDA compile check (nvcc 12.8 + TensorRT on the gfx950 host)

Compare 47cbc73 with b2267776 (`git diff --stat 47cbc73 b2267776`: the 13 stage-2 packages only, 38 files). CUDA-visible changes:
- The 13 stage-2 headers become empty apart from their include guard: `include/autoware/{tensorrt_classifier,tensorrt_yolox,traffic_light_classifier,lidar_centerpoint,image_projection_based_fusion,lidar_transfusion,lidar_frnet,calibration_status_classifier,camera_streampetr,simpl_prediction,shape_estimation,lidar_apollo_instance_segmentation,diffusion_planner}/cuda_runtime_compat.hpp`.
- Files whose CUDA includes are restored in place, guarded: classifier `include/autoware/tensorrt_classifier/preprocess.h`; yolox `include/autoware/tensorrt_yolox/preprocess.hpp`; centerpoint `include/autoware/lidar_centerpoint/{cuda_utils.hpp, network/scatter_kernel.hpp, postprocess/postprocess_kernel.hpp, preprocess/preprocess_kernel.hpp}`; pointpainting `include/autoware/image_projection_based_fusion/pointpainting_fusion/preprocess_kernel.hpp`; transfusion `include/autoware/lidar_transfusion/{cuda_utils.hpp, postprocess/postprocess_kernel.hpp, preprocess/preprocess_kernel.hpp}`; frnet `include/autoware/lidar_frnet/{preprocess_kernel.hpp, postprocess_kernel.hpp}`, `lib/preprocess/preprocess_kernel.cu`, `lib/postprocess/postprocess_kernel.cu`; calibration `include/autoware/calibration_status_classifier/preprocess_cuda.hpp`, `test/test_model_inference.cpp`; streampetr `include/autoware/camera_streampetr/{cuda_utils.hpp, network/camera_ego_mask.hpp, network/memory.cuh, network/network.hpp, node.hpp, postprocess/postprocess_kernel.hpp}`; diffusion planner `include/autoware/diffusion_planner/inference/{utils.hpp, single_step_inference.hpp, multi_step_inference.hpp}`.
- Files that include a now-empty header without other change: streampetr `preprocess.hpp`, `circle_nms_kernel.hpp`; centerpoint and transfusion `circle_nms_kernel.hpp`; apollo `src/detector.cpp`; `lib/tensorrt_shape_estimator.cpp`; `trt_simpl.hpp`; both `calibrator.hpp`; `cnn_lamp_recognizer.cpp` and `test/test_cnn_lamp_recognizer.cpp`.
- Expected, compared with upstream fc79489 (= 6cea1ac for these packages) rather than 07ecd94: nvcc command lines, host compile commands, link lines and NEEDED entries identical; device SASS/PTX identical for all 32 `.cu.o`, frnet's two included (no `cub::EmptyKernel<void>` in `postprocess_kernel.cu.o` any more, and `preprocess_kernel.cu.o`'s kernel order back to fc79489's); host objects differing only in `__LINE__` immediates; preprocessed headers identical to fc79489 up to line numbers, with no common prelude needed; install trees gain only the 12 installed compat headers.

### Question for Jeff (with a recommendation)

1. **Stale stage-2 commit bodies.** The 14 stage-2 commits (`3e4bce7` ... `07ecd94`) describe the old header form ("on CUDA the compat header includes cuda_runtime.h", and dropped `cuda.h`/`cublas_v2.h`/`curand.h` includes), which this round reverses. Options: (a) put them on the squash list so each package's PR commit describes the final form; (b) leave them. Recommended: (a), since the squash for the per-package PRs rewrites those messages anyway and nothing upstream has seen them.

## Lesson for moat-porting: compiled MIGraphX programs travel with a copied model directory

autoware_tensorrt_common's MIGraphX build saves each compiled program as `<model>.<gfx>.<precision>.mxr` (with a `.mxr.key`) beside the ONNX file and reuses it on the next run. A job that copies an earlier job's model directory therefore runs its GPU tests on programs compiled by that job (here a 24 s run instead of 3 min 41 s). Move the `*.mxr*` files aside before a validation run that should compile from the ONNX file, and say in the record which was done.

## CUDA 12.8 + TensorRT 10.8 compile check at b2267776 (2026-12-10, linux-gfx950)

Requested by Jeff Daily (fleet job mi355-20261209-180653-nvcc4-autoware-universe-prompt): the CUDA no-regression gate for the stage 1 rework and the stage 2 header form. Fork `moat-port` b2267776c56ca7348b28419588d23a51f646bcd8 was compared with upstream 6cea1ac7b729f1125ec9b9cfe6426128d88f6367, and with the last checked head 07ecd94 for the frnet CUB question, using the procedure of "CUDA 12.8 + TensorRT 10.8 compile check at 07ecd94". This was compile and link only. The host has no NVIDIA GPU, so run-time behavior on CUDA is **`cuda-not-validated`**: no engine was built, no inference ran and no gtest was executed. No lock was taken, no state was changed, nothing was pushed to any fork, and no GPU was used. The reviewer job holds the work lock; this section is the only write.

**Result: pass, no CUDA regression.** All 17 ported packages (3 stage 1, 14 stage 2) plus autoware_euclidean_cluster configure on their CUDA/TensorRT branch at both commits and compile and link with nvcc 12.8.93 and TensorRT 10.8.0.43, rc 0, tests included. The nvcc command lines, host compile commands, link lines, NEEDED/SONAME/RUNPATH entries and dynamic symbol tables are identical. Device code is identical in all 32 `.cu.o`, including the raw bytes of all 2,034 cubin `.text` sections. The warning multiset is identical apart from line numbers. Every host-object difference is a `__LINE__` immediate except one, which is the earlier stage-1 fix `bb4cd9a69` (below). The CUB pull-in into frnet's `postprocess_kernel.cu` found at 07ecd94 is gone. With the guarded header form, a CUDA TU at b2267776 includes exactly upstream's files plus the empty compat header. That holds for all 32 nvcc TUs and all 251 g++ TUs.

- **Scope.** `git diff --stat 6cea1ac b2267776`: 117 files, +1963 -99 (16 added, 101 modified), only in the 17 packages; 41 commits. The 6 in-repo underlay packages are unchanged between the two commits (empty `git diff --stat`).
- **Workspaces.** `ws_bs` = `git archive 6cea1ac`, `ws_hd` = `git archive b2267776`. The names have equal length, so objects compare byte for byte after substitution. Each workspace holds the 17 packages plus autoware_euclidean_cluster. Built with `<job>/w-aw/scripts/build_ws.sh` over one underlay:
```
colcon build --merge-install --parallel-workers 4 --base-paths src --event-handlers console_direct+ \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_VERBOSE_MAKEFILE=ON \
    -DPython3_EXECUTABLE=/usr/bin/python3
```
  with `MAKEFLAGS=-j16` (4 workers x 16 = the exported `MAX_JOBS` 64), run one after the other. Both builds: rc 0, 18 packages, 336 s (6cea1ac) and 329 s (b2267776).
- **CUDA branch everywhere, no HIP or MIGraphX message.** 16 of the 18 logs have `Found CUDA: /usr/local/cuda (found version "12.8")`. The other two are apollo, which uses `find_package(CUDAToolkit)` (`Found CUDAToolkit ... 12.8.93`, `Found TensorRT libs at <TensorRT>/lib/libnvinfer.so;...`, library NEEDED libcudart.so.12 and libautoware_tensorrt_common.so), and euclidean_cluster, which has no CUDA code. At both commits no log matches `TensorRT is NOT Available|CUDA NOT FOUND|cuda is not found|cuda was not found|building .* with HIP|MIGraphX|AUTOWARE_HIP is ON`. At b2267776, 16 caches have `AUTOWARE_HIP:BOOL=OFF`: every ported package except apollo, which has no option by design. `hip` and `migraphx` occur 0 times in the compile commands and in the 32 FindCUDA scripts. 11 kernel libraries carry `.nv_fatbin`, the same set as at 07ecd94.
- **nvcc command lines:** the FindCUDA per-object scripts (`*.cu.o.Release.cmake`) are **identical**: 32 files, 10,048 lines. Per package: preprocessor 8, occupancy grid 5, streampetr 5, centerpoint 4, transfusion 3, frnet 2, and 1 each for ground segmentation, pointpainting, calibration, classifier and yolox.
- **Host compile and link lines:** the 251 `compile_commands.json` entries and the 132 `link.txt` files are **identical**.
- **Warnings:** 244 warning lines at each commit: 135 compiler, 109 CMake. With file line numbers masked, the two multisets are **identical** (117 distinct entries). Only line numbers differ. The stage-1 upstream nvcc #940-D (`FieldDataComposer::operator[]`), #550-D (`valid_count`) and g++ `-Wreturn-type` move +3 in the preprocessor's polar-filter headers and `.cu`. In CMake, the 16 CMP0146 (FindCUDA) warnings move +3 (stage 1, the option and guard lines) or +2 (stage 2). The classifier's CMP0167 moves 49 -> 52, and the diffusion planner's upstream `ONNX Runtime is NOT Available` moves 64 -> 91.
- **Install trees:** 990 files (6cea1ac) and 1005 (b2267776). The 15 extra files are the installed `cuda_runtime_compat.hpp` headers; apollo's 16th is not installed because that package installs no include directory. All 78 installed ELF files have **identical** NEEDED/SONAME/RUNPATH entries (`readelf -d`), defined dynamic symbols (`nm -D`, nvcc hash names masked) and undefined dynamic symbols; frnet's cuda lib exports 227. With `.note.gnu.build-id` removed and the workspace name substituted, 56 ELF files are byte-identical. The other 22 are the 11 kernel libraries, which differ by nvcc's path-derived names, and the 11 libraries containing the line-number objects below.
- **Device code** (`cuobjdump -sass` with nvdisasm 12.8.90 and `cuobjdump -ptx`, `_INTERNAL_<hash>` / `_GLOBAL__N__<hash>` masked): **identical for 32 of 32 `.cu.o`**, every architecture (sm_75/86/87/89/101/120 SASS plus compute_120 PTX), 2,351,368 SASS and 202,716 PTX lines. A second, independent check (`scripts/cubintext.py`) extracts every cubin with `cuobjdump -xelf all` and compares the raw bytes of each `.text.<kernel>` section by architecture and masked kernel name: **32 of 32 objects identical, 2,034 sections, 18,712,192 bytes**.
- **Host code** (`objdump -d -r` of all 284 objects): 232 are byte-identical once the workspace name is substituted. 24 have identical disassembly and relocations and differ only in nvcc's path-derived names (`.strtab`, plus `.nv_fatbin` in 2), or, for streampetr `network.cpp.o`, in the rcutils `__FILE__:__LINE__` strings in `.rodata`/`.data.rel.local`. The remaining 28 differ, and `scripts/linecheck.py` explains every differing instruction. Each one differs only in an immediate, and 27 objects' immediates all match a source line L at 6cea1ac that equals line L+d at b2267776 in a changed file of that package (`CHECK_CUDA_ERROR`, rclcpp logging and gtest assertion `__LINE__`s). No differing instruction has any other structure.
  - Deltas by package: classifier and yolox `tensorrt_*.cpp.o` +1 (`calibrator.hpp`); lamp recognizer and its test +1; apollo `detector.cpp.o` +1; shape estimation +2; preprocessor +3 (+5 in `cuda_pointcloud_preprocessor.cu.o`), its two tests +3 (83 and 141 immediates); ground segmentation +3/+4, and +18 in `cuda_scan_ground_segmentation_filter.cu.o` lines 576-594 (earlier stage-1 rounds' edits above them); diffusion planner `{single,multi}_step_inference.cpp.o` +4; centerpoint and transfusion host and kernel objects +4; frnet `postprocess_kernel.cu.o` +3 (5 lines) and `preprocess_kernel.cu.o` +5 (7 lines); calibration `test_model_inference.cpp.o` +3.
  - **The one non-`__LINE__` difference:** the preprocessor's `cuda_voxel_grid_downsample_filter.cu.o`, `CudaVoxelGridDownsampleFilter::searchValidVoxel`, has `mov $0x4,%r8d` -> `mov $0x1,%r8d`. That is the `kind` argument of `cudaMemcpyToSymbolAsync(voxel_info_dev, &voxel_info_, ...)`: `cudaMemcpyDefault` (4) -> `cudaMemcpyHostToDevice` (1), from stage-1 commit `bb4cd9a69` "fix(autoware_cuda_pointcloud_preprocessor): name the symbol copy kind" (Porter round 2; `hipMemcpyToSymbol` rejects `hipMemcpyDefault`). The source is a host struct copied to a device symbol, so on CUDA both kinds perform the same copy. It is an intended source change since fc79489, not part of the header work.
- **Included files** (nvcc's per-TU `.cu.o.depend` from FindCUDA, and g++'s `-MD` `.o.d`): for all 32 nvcc TUs the dependency sets are identical once the compat header is removed (one hash over all 32). For all 251 g++ TUs they are identical apart from the compat header, which 61 of them include. So at b2267776 a CUDA build includes exactly upstream's files plus one empty header in each TU that names it. That includes the `cuda.h`, `cublas_v2.h` and `curand.h` includes that stage 2 had dropped at 07ecd94.
- **The 16 compat headers on CUDA** (`scripts/compatcheck2.sh`): for each one, under g++, under g++ with `-D__CUDACC__` and under nvcc `-x cu`, `-E -P` gives the same token stream as an empty TU, and the `-dM` macro set adds exactly its include guard and removes nothing (48 of 48).
- **Preprocessed changed headers** (`scripts/hdrcmp.py`; the 49 changed headers through `g++ -E -P` and `nvcc -x cu -E` with their package's real flags from `compile_commands.json`, line markers stripped): **no common prelude needed**. 28 of 49 are exact under each compiler. The other 21 differ only in integers, line for line, in the same order: `CHECK_CUDA_ERROR`/logging `__LINE__` values, +1 in the two `calibrator.hpp` and +3/+4 elsewhere. Under both compilers the included files differ only by the compat header (`-H`), and the macro set adds only its guard.
- **frnet CUB check, with a positive control.** frnet alone was built at 07ecd94 the same way (`scripts/build_frnet.sh ws_07 07ecd94`, rc 0, 37 s). `postprocess_kernel.cu.o` at 07ecd94 has `cub::EmptyKernel<void>` in 6 SASS architectures, 54 SASS functions, 69 nvtx symbols, an undefined `dlopen`, and 59 `cub/` headers plus `cuda_fp16.h` in its dependency list. At 6cea1ac and at b2267776 it has none of these: 48 SASS functions and 0 `cub/` headers. Its dependency list is 328 files at 6cea1ac and 329 at b2267776, the extra one being the compat header. `preprocess_kernel.cu.o`'s cubin function order is back to upstream's (same order hash at 6cea1ac and b2267776, different at 07ecd94). **The CUB pull-in is gone.**
- **Tests compiled:** the same 32 gtest executables and 97 ctest entries at both commits. Each lists its cases with `--gtest_list_tests`, which needs no GPU: 392 cases, identical lists. None was run.
- **In-repo consumers of the installed headers** (`scripts/build_consumers.sh`): autoware_traffic_light_pipeline and autoware_detection_by_tracker with traffic_light_category_merger, map_based_detector and selector, built over each workspace (`ws_cbs` over `ws_bs`, `ws_chd` over `ws_hd`): rc 0 at both commits, 5 packages, 200 s / 201 s. All 65 objects and `link.txt` files are identical with workspace names substituted, and the compile commands are identical.

Dependencies, one CUDA underlay `<job>/w-aw/ws_deps` (Release, `BUILD_TESTING=OFF`, `scripts/build_deps.sh`): rc 0, 22 packages, 94 s.
- **AMD-Ecosystem/autoware_cuda `moat-port` 78e40fa3ece6b53766c659e8917ce5227d69dff6** (= `origin/moat-port`): `Found TENSORRT ... (found version "10.8.0")`. The installed configs set `autoware_cuda_utils_USE_HIP FALSE`, `autoware_tensorrt_common_USE_HIP FALSE` and `autoware_tensorrt_common_BACKEND tensorrt`. The build log has no `hip` or `migraphx` line.
- **AMD-Ecosystem/cuda_blackboard `moat-port` 2a121244557e06bf2a5de13c9a11af024ba4dfec** (= `origin/moat-port`), with osrf/negotiated eac198b5.
- autoware_core 15408eb6 (autoware_point_types, autoware_agnocast_wrapper, autoware_object_recognition_utils, autoware_test_utils), managed_transform_buffer 6c9a65b5, tier4_autoware_msgs efa41293 (tier4_debug_msgs, tier4_perception_msgs), autoware_cmake and autoware_lint_common 9849ad2e, tensorrt_cmake_module c9384302. In-repo from `git archive b2267776`: autoware_pointcloud_preprocessor, autoware_pcl_extensions, autoware_image_transport_decompressor, autoware_traffic_light_utils, perception_utils and autoware_tensorrt_plugins (no spconv, so no plugin library, as upstream does).

Environment (this job's `<job>/w-aw` only; nothing shared on the host changed; `ulimit -c 0` and `$FLEET_VENV/bin` first on PATH in every script; colcon is driven by `/usr/bin/python3` with `VIRTUAL_ENV` unset because the ROS debs need the OS Python; every other Python step used `$FLEET_VENV/bin/python -I`):
- Copied (`cp -a`, not moved) from the 07ecd94 check's job directory mi355-20261207-131524-nvcc-cumm-autoware-universe-prompt, which still existed on this host: its scripts, the private apt cache (698 debs), the TensorRT tarball and extracted tree, the nvdisasm deb and tree, and the source clones. Nothing was imported or run from that directory. The scripts were rewritten to this job's path. `build_deps.sh` archives the in-repo deps from b2267776, and `compare.py`, `linecheck.py` and `hdrcmp*.py` were relabeled to 6cea1ac/b2267776. New: `cubintext.py`, `compatcheck2.sh`, `build_frnet.sh`.
- Re-verified after the copy. The tarball's sha256 is `577d6d8af538153414b9867c666b4f65852fc2eb1e7c0ea3a206e5fafbc7d49e`, the recorded value. `include/` and `targets/x86_64-linux-gnu/lib/` re-extracted from it are identical to the copied tree (`diff -r --no-dereference`), and `NvInferVersion.h` reads 10.8.0 build 43. The nvdisasm tree is identical to a fresh `dpkg-deb -x` of `cuda-nvdisasm-12-8_12.8.90-1_amd64.deb` and reports V12.8.90. Every clone is `git status` clean. autoware_cuda was fetched and checked out at 78e40fa3 (the copy was at be397b6), and the fork clone was fetched to b2267776.
- The relocated ROS tree was **rebuilt, not copied**, because the old tree embeds the old job path, which has a different length. `unpack_root.sh` and `fixroot.py` ran over the copied debs: 679 unpacked, 18 skipped as host-installed. fixroot reported `{'ros': 207, 'usr': 173, 'ppd': 61, 'pc': 156, 'dangling': 400, 'mirrored': 4992}`, the same counts as the 07ecd94 job.
- Toolchain: nvcc `/usr/local/cuda` V12.8.93, g++ 13.3.0, CMake 3.31.6 (job venv), colcon-core 0.21.3. Environment-only settings are the same at both commits, as in the 07ecd94 section: TensorRT root on `CMAKE_PREFIX_PATH`, `<root>/usr/include:<TensorRT>/include` on `CPATH`, `LIBRARY_PATH`/`LD_LIBRARY_PATH` set to the unpacked tree, `-DPython3_EXECUTABLE=/usr/bin/python3`, and colcon started through `scripts/colcon_big.py`.
- Hygiene, checked after the builds. The private apt files `apt/etc/sources.list` and `apt/apt.conf` were copied naming the old job; they were regenerated with `apt_env.sh` (apt itself was not run). After that, `grep -rlaF` of the names of the 9 other autoware job directories finds none under `scripts`, `cmp`, `root`, the workspaces or the apt config. `readelf -d` over 3,427 ELF files outside TensorRT and the apt cache: 669 with a RUNPATH, 331 naming this job, **0 naming an earlier job**.
- Disk: `df -h /` showed 1.8 TB free at the start; the job directory uses 23 GB.

Not checked: anything at run time on an NVIDIA GPU (`cuda-not-validated`: engine builds, inference, the GPU gtests, node runs), the lint tests, a build without a build type, and other CUDA, TensorRT or host-compiler versions.
## Review 2026-12-10 (reviewer, linux-gfx942 fleet job mi300c-20261209-180645-review2-autoware-universe-prompt; AMD Instinct MI300X, HIP_VISIBLE_DEVICES=3 pinned by the dispatcher; delta `fc79489...b2267776`, 27 commits: stage 2, the stage-1 AUTOWARE_HIP rework and the stage-2 header form)

Requested by Jeff Daily. pr-review skill, local-branch mode on `moat-port` b2267776c56ca7348b28419588d23a51f646bcd8; five child agents read the 17 packages (A: tensorrt_classifier, tensorrt_yolox, traffic_light_classifier, traffic_light_fine_detector and the pipeline; B: centerpoint, pointpainting, transfusion; C: frnet, calibration_status_classifier, streampetr; D: simpl, shape_estimation, apollo, diffusion_planner; E: the three stage-1 packages), a sixth read records and commit hygiene, and two independent agents re-checked every finding below against the code (verdicts folded in; wording follows the re-check). **Verdict: changes requested** (findings 1 and 2: documentation and CMake). Nothing was pushed to the fork.

### Findings (porter)

1. **ROCm README sections claim more than the port delivers** (upstream-visible documentation). Each new `## AMD GPUs (ROCm)` section says "the model runs on MIGraphX through the MIGraphX build of `autoware_tensorrt_common`" with no limitation, and for these packages that is false or incomplete:
   - `planning/autoware_diffusion_planner/README.md:21`: every v5.0 model fails MIGraphX 2.19's construction parse (autoware_cuda deferrals `autoware-diffusion-planner-construction-parse`, `-decoder-`, `-turn-indicator-`, still failing in autoware_cuda 78e40fa's census).
   - `perception/autoware_lidar_frnet/README.md` (ROCm section, first paragraph): frnet_ot128/qt128 fail the parse (`autoware-frnet-construction-parse`).
   - `perception/autoware_camera_streampetr/README.md` (ROCm section, first paragraph): the node cannot bind the head model (finding R1 below, deferral `autoware-tensorrt-common-migraphx-double-output`).
   - `perception/autoware_tensorrt_yolox/README.md:11`: the README's own sample model, `yolox-tiny.onnx` (README.md:104-106, the `launch/yolox_tiny.launch.xml:9` default), carries `EfficientNMS_TRT`, which MIGraphX rejects (surface `feature:yolox-efficientnms-trt-custom-op`). The other launch files default to models that work.
   - `perception/autoware_lidar_apollo_instance_segmentation/README.md:12,19`: "When CUDA is not found, the package builds on ROCm instead" and the `-DAUTOWARE_HIP=ON` / `ROCM_PATH` text describe detection this package does not do (its CMakeLists.txt has no option, no `find_package(CUDA)`, no `ROCM_PATH`; it follows whichever backend `autoware_tensorrt_common` was built with). The command works through `--packages-up-to`, so the fix is wording: say the backend comes from `autoware_tensorrt_common` and the option and prefix go to it and `autoware_cuda_utils`.
   Fix: state the limitation in each section (or, if Jeff rules those packages out of their PRs until the blockers clear, question 3, drop the claim with them). The traffic light classifier's sentence holds for its documented default (the CNN); the undocumented lamp recognizer (`classifier_type` 2) is refused at setup, recorded.
2. **`USE_HIP` is read without being initialized** in `perception/autoware_tensorrt_classifier/CMakeLists.txt` (set only at :29 inside `if(NOT CUDA_FOUND)`; read at :38, :68, :113) and in the three stage-1 packages (`sensing/autoware_cuda_pointcloud_preprocessor/CMakeLists.txt` set :34, read :70/:137/:279; `perception/autoware_ground_segmentation_cuda/CMakeLists.txt` set :29, read :52/:89; `perception/autoware_probabilistic_occupancy_grid_map/CMakeLists.txt` set :24, read :31/:44/:114/:195). With no normal variable, `if(USE_HIP)` falls back to a cache entry, so a `-DUSE_HIP=ON` reaching a CUDA configure would skip the classifier's warn-and-return, send `.cu` files down the HIP branch without `enable_language(HIP)`, drop the CUDA/TensorRT exports, and in the occupancy grid run the HIP and CUDA blocks together. No package in the workspace or underlay sets a bare `USE_HIP` today (re-checked), so this is robustness of the CUDA path, not an observed break. Fix: `set(USE_HIP FALSE)` before each block, as the stage-2 packages do with `set(HIP_AVAIL OFF)`. On CUDA that line is the only change.

### Records corrected in place (records only; no porter action)

- **R1 StreamPETR's blocker moved.** autoware_cuda 78e40fa fixed output names past the tenth and constant outputs, and its census runs the head through TrtCommon. But the head's output `post_memory_timestamp` is DOUBLE (`simplify_pts_head_memory.onnx`, checked with onnx 1.21.0), and 78e40fa's `toDataType()` (`migraphx_common.cpp:112-136`) has no DOUBLE case, so `getTensorDataType()` returns nullopt, `SubNetwork::set_bindings` (`network.hpp:93-97`) returns false and `network.cpp:183-184` throws "Failed to setup pts_head TRT bindings". The node also treats the buffer as float (`network.cpp:195`, `memory.cuh:47`, `memory.cu:61,83`), so mapping DOUBLE to a type is not enough: TrtCommon must hand it back as float (as the TensorRT path evidently does; not checked on TensorRT, no onnx-tensorrt source here) or the model must change. autoware_cuda's census sized that output at 8 bytes in its probe, so its "the head runs" holds for the engine, not the node. Read from code and the model file; not run. Registered deferral `autoware-tensorrt-common-migraphx-double-output` (fix in autoware_cuda); surface `library:autoware_camera_streampetr` and `feature:streampetr-fp32-sigmoid-softmax` reasons rewritten, plus the node's stand-in version log (`node.cpp:148-150` prints "nvinfer: 10.0.0" on ROCm, autoware_cuda's census line).
- **R2 Per-frame input shapes were never recorded here.** autoware_tensorrt_common on MIGraphX compiles a program per distinct input shape in `enqueueV3` and keeps every one (78e40fa `migraphx_common.cpp:523`, `:1366-1410`; README l.91). `lidar_transfusion` binds the frame's voxel count every frame (`transfusion_trt.cpp:242-249`, profile 5000/30000/60000), so a running node compiles on nearly every frame with an unbounded cache; frnet would too once it parses (`lidar_frnet.cpp:256-259`); calibration compiles once per camera resolution (opt 1860x2880). CenterPoint and pointpainting are fixed-shape. autoware_cuda's open item 1 leaves this choice to autoware_universe. Added surface `feature:migraphx-per-frame-input-shapes` (owed), a sentence on transfusion's covered entry, deferral `autoware-migraphx-per-frame-input-shapes`; question 1 below.
- **R3 Stale owed reasons from the output-layout defect** (fixed in autoware_cuda 78e40fa, `standardize_outputs` plus the staging copy; its model check at that tree: tl_yolox_b1 rel 2.6e-6, yolox_splus_opt 1.7e-4, yolox_splus_ft 1.1e-4, tlr b1 9.8e-6, tlr b6 1.0e-5). `library:autoware_tensorrt_yolox` and `test:yolox-gpu-tests` moved to covered (test_tensorrt_yolox_detector 3/3 here, fresh compiles); the yolox node, fine detector, recognition library/node and its test keep owed with the real remaining reason (no node run checking detections). The two autoware_cuda deferrals `autoware-tensorrt-common-migraphx-output-layout` and `-many-outputs` are still `open` in deferred.json; a person closes them (question 4).
- **R4 Coverage overstated.** `library:autoware_tensorrt_classifier`: the preprocess kernels compile but never run (upstream's `preprocessGpu` has no caller; `doInference` preprocesses on the CPU, `tensorrt_classifier.cpp:374-380`). `library:pointpainting_cuda_lib`: test_pointpainting is the four CPU `isInsideBbox` cases; no pointpainting kernel ran. `library:autoware_lidar_centerpoint`: only the postprocess kernel ran; preprocess (`generateFeatures_kernel`, whose `__syncthreads()` follows an early return, `preprocess_kernel.cu:225`, pointpainting `:173`) and scatter never ran, so stage 2's "Checked and not changed" note about that barrier rests on reasoning only (likely safe: 128-thread blocks of 32-thread pillar groups), not on hardware. frnet's kernels have never run on a GPU (no tests, model does not parse). Evidence texts corrected; node runs on recorded input are the validators'.
- **R5 Other records.** `library:autoware_diffusion_planner_component`: behind the parse failure, every model's input NetworkIO (`to_dynamic_dims`, hard numbers for dims the files leave symbolic: `multi_step_inference.cpp:116-174`, `single_step_inference.cpp:112-144`) would be refused, not only the encoder output entry (inferred). Stage-1 surface entries `feature:pointcloud_preprocessor-thrust-par_nosync` (named the force-included header) and `-libcuxx` ("all package sources compiled as HIP", false since fb40729) rewritten. Stage-2 covered entries now also cite this review's b2267776 re-run. Two lessons corrected in their sections above: the strides lesson's "make the outputs contiguous before compiling" (impossible through the C/C++ API; the remedy is the `standardize_outputs` compile option, with the scratch-copy fallback, checked also after loading a saved program), and the output-names lesson's "map parameters to outputs by order" (wrong: a constant-only output has no parameter, so later outputs shift). `bec5325`'s title is 72 characters, not 71. plan.md's Port strategy now says the 2026-12-02 ruling supersedes its `AUTOWARE_CUDA_USE_HIP` and force-include text. The diffusion planner's ONNX Runtime path on ROCm: when an ONNX Runtime is found, `ort_cpu` works and `ort_cuda`/`ort_tensorrt` throw at node start; nothing maps to the MIGraphX execution provider (plan.md:52 proposed it); recorded here only.
- Not changed, for a person: deferral `autoware-cuda-noise-filter-sigint-crash`'s summary still says "not checked on CUDA", though the H100 check reproduced it on upstream CUDA (28 of 30 runs); `deferred.py amend` is a person's tool (question 4).

### Squash list (already-pushed messages; only the per-package PR squash can fix them; not blocking, per Jeff's standing rule)

- Stage 2, 14 commits: "include ... in place of the CUDA runtime headers" (3e4bce7, 41df63f, 71d803b, 50a4395, b854441, 4a79d7e, aff2ecc, 07ecd94; never true for 8de235b, 0bd42b1, c0a2a1b); "on CUDA the compat header includes cuda_runtime.h" (all; streampetr's also `cuda_fp16.h`, apollo a8f247e "which there includes cuda_runtime.h"); dropped `cuda.h` (3e4bce7, 41df63f, 71d803b, 50a4395, b854441, aff2ecc) and the classifier's `cublas_v2.h`/`curand.h` (3e4bce7); frnet e278390 "on CUDA includes cuda_fp16.h, cuda_runtime.h and the CUB radix sort header, which the kernel sources included directly before" (false now, and already false for `postprocess_kernel.cu`). All reversed by 884d814..b226777.
- Stage-1 rework 3751f560e, c7cf1e553, 47cbc73a0 and all 10 header-form commits narrate changes from states upstream never saw (`AUTOWARE_CUDA_USE_HIP`, force-include, "With CUDA, that header included the CUDA headers itself"); so do 11 stage-1 commits before fc79489 (175821e, 60bb32c, caae48b, 9574fe1, 41440f4, fb40729, f45a1ac, 129d61b, 37ff422, fc79489 and their README text).
- Test Plans: c7cf1e553 launches `cuda_scan_ground_segmentation_filter.launch.xml`, which does not exist (the package has `launch/cuda_scan_ground_filter.launch.py`), and its CPU-reference claim rests on a harness the plan does not show; 3751f560e, c7cf1e553, 47cbc73a0 show the no-option `colcon build` in the same workspace as the `-DAUTOWARE_HIP=ON` one, where the cached option would print "AUTOWARE_HIP is ON" (needs a fresh workspace or `--cmake-clean-cache`); 47cbc73a0's "built separately" names no command and says test_synchronized_grid_map_fusion_node passes, where the records show 2 of 40 failures from an environment race present on the baseline too.
- No sign-off, authorship or trailer problem: all 27 are by and signed off by Jeff Daily, `[ROCm]`, titles 48-72, AI disclosure, fenced Test Plans, ASCII; `utils/jargon.py --port autoware_universe`: clean.

### Checked, with no finding (evidence for the next round)

- **CUDA path, sources.** `harness/header_form/cuda_view_check.py . 6cea1ac <14 stage-2 dirs>`: 24 identical, 13 blank-line only, 37 files, rc 0 (porter's result reproduced). A stricter positional check (`agent_space/strict_view.py`: CUDA view of the new file, compat include dropped, full line sequence without blank lines vs the base) over all 67 changed C/C++/CUDA files of the 17 packages against fc79489: 65 identical sequences; the other 2 (ground segmentation `cuda_common.hpp`, `cuda_scan_ground_segmentation_filter.cu`) differ only because fc79489 already had the stage-1 `#if defined(__HIP_PLATFORM_AMD__)` branches the script does not evaluate on the base side. All 16 compat headers: `g++ -x c++ -E -P` prints nothing, with and without `-D__CUDACC__`, and `-dM` adds exactly the include guard. streampetr `network.cpp`'s `#ifdef AUTOWARE_TENSORRT_COMMON_MIGRAPHX` blocks are the only logic edit; `fp16_excluded_ops` exists in 78e40fa's `TrtCommonConfig` and `{"sigmoid","softmax"}` selects the same 12 Softmax and 8 Sigmoid nodes as upstream's layer walk.
- **CUDA path, CMake** (all 17 read by the child agents): the only lines a CUDA + TensorRT configure newly reaches are `option(AUTOWARE_HIP ...)`, `if(NOT AUTOWARE_HIP)` around `find_package(CUDA)` (and TENSORRT/CUDAToolkit where used), `set(HIP_AVAIL OFF)`, gates `(TRT_AVAIL AND CUDA_AVAIL) OR HIP_AVAIL`, `cuda_add_library` with source-list variables expanding to the same arguments, and the classifier's `if(NOT USE_HIP AND NOT (CUDA_FOUND AND TENSORRT_FOUND))` (same result as upstream when `USE_HIP` is unset; finding 2). No CMakeLists.txt changed after 07ecd94 in stage 2, and the gfx950 nvcc 12.8 + TensorRT 10.8 compile check of b2267776 against upstream 6cea1ac (section "CUDA 12.8 + TensorRT 10.8 compile check at b2267776", recorded while this review ran) found identical nvcc, host compile and link lines, identical device code in all 32 `.cu.o`, and host differences only in `__LINE__` immediates plus the earlier stage-1 fix; it agrees with the source-level result here. A change for finding 2 adds one CMake line per package and needs no new nvcc check beyond the porter's usual one.
- **AUTOWARE_HIP per the ruling**: CUDA first; HIP when CUDA is absent or the option is ON; FATAL_ERROR with the option ON and no HIP/MIGraphX build; upstream warn-and-skip otherwise; `autoware_tensorrt_common_BACKEND` is defined before each check (`autoware_package()` -> `ament_auto_find_build_dependencies`); NOTFOUND leftovers emptied on HIP; no `hip::device` on a g++ target (flags.make of every `_lib`); `HIP_AVAIL` beside `CUDA_AVAIL` where upstream has it. Build logs: `-DAUTOWARE_HIP=ON` gives 16 `AUTOWARE_HIP is ON, building ...` lines; the README form (no option, no build type) gives 16 `cuda is/was not found, building ...` lines, caches `AUTOWARE_HIP:BOOL=OFF` (16), `CMAKE_BUILD_TYPE=` empty and `BUILD_TESTING=ON` (20). Upstream's own "CUDA NOT FOUND" / "TensorRT is NOT Available" messages still print on a HIP configure; left as upstream wrote them.
- **Compat headers**: every `cuda*` name each package spells (tests included) is defined by its header, cuda_blackboard's or autoware_cuda_utils'; no dead define apart from centerpoint `cudaMemset` and transfusion `cudaMemcpy`, used only by upstream's disabled kernel tests (kept for the out-of-tree harness); all overlapping defines across the 39 compat headers of the three repositories are token-identical (514 definitions), 0 redefinition warnings. Stage-1 name lists equal fc79489's force-included headers exactly (27/27/8). Mappings checked in HIP 7.17 headers: `cudaMallocHost` -> `hipHostMalloc<T>(T**, size, flags = hipHostMallocDefault)`, `cudaGraphInstantiate(&exec, graph, 0)` -> `hipGraphInstantiateWithFlags` (HIP's `hipGraphInstantiate` has 5 arguments), `hipHostAllocPortable` 0x1, `hipHostAllocWriteCombined` 0x4, half intrinsics, hipCUB `SortPairs` argument order and in-place safety, 64-bit `atomicCAS`/`atomicMin`. `__HIPCC__`-only parts (hipCUB, libcu++ extras, `thrust::cuda` alias) are never needed by a g++ TU (the concatenate node's `.o.d` has only cuda_blackboard's header and `hip_runtime_api.h`).
- **TrtCommon use and ruling (ii)**: no package multiplies a reported -1 into a buffer size; centerpoint/pointpainting are fixed-shape; transfusion's NetworkIO hard dims are static in the model; calibration's and frnet's NetworkIO match the files; simpl derives NetworkIO from the reported dims; classifier, yolox, fine detector pin profiles and pass no NetworkIO; the lamp recognizer maps d <= 0 to defaults and its model is refused at setup (recorded); its 2 test skips are upstream's own `GTEST_SKIP` on a constructor throw (no test edited). int8 calibrator subclasses match the stand-in; int8 stays owed. Custom ops: EfficientNMS_TRT (stage 3) and the stage-4 `autoware::*` plugins are recorded owed.
- **Fault classes**: no warp intrinsics in any stage-2 kernel; circle NMS uses 64-bit masks per thread; atomics are 32-bit except the 64-bit CAS/min that exist in HIP; `__constant__` copies use `cudaMemcpyHostToDevice`; streampetr's early return before `__syncthreads` is block-uniform. Stage-1 kernels unchanged since fc79489.
- **Include form**: files that spell CUDA names but get the compat header through their own package header exist in most packages (they had no CUDA include upstream either; the porter added the header where upstream had a CUDA include, and to files that had dropped theirs). Every such TU reaches the header before first use. Not a finding; question 2.
- **Tests, this host** (`ulimit -c 0`, `timeout`, GPU 3, Device ID 0x74a1, gfx942; 12 cached `*.mxr*` moved aside to `<job>/w/mxr_aside` first):
  - Build of `git archive b2267776` over the copied underlay (autoware_cuda 78e40fa = its `moat-port` head, cuda_blackboard 2a12124 = its head), `env/scripts/build_ws.sh` (Release, `-DAUTOWARE_HIP=ON`, gfx942): 20 packages, rc 0, 343 s, 0 macro-redefinition warnings, 1138 warning lines (as the porter's).
  - README form (`w/readme_build.sh`, empty workspace, no option, no build type): rc 0, 341 s.
  - Stage 2 (`colcon test --packages-select <14 stage-2 packages + 3 consumers> --ctest-args -R test_ --timeout 1200`, `HOME=<job>/env`): **379 results, 0 errors, 0 failures, 2 skipped** (lamp recognizer), 215 s, 6 MIGraphX programs compiled fresh.
  - Stage 1, Release workspace (`colcon test --packages-select autoware_cuda_pointcloud_preprocessor --ctest-args -R test_cuda --repeat until-fail:20`): 20 `[  PASSED  ] 20 tests` and 20 `[  PASSED  ] 8 tests`, 2/2 ctest. README-form workspace: test_cuda_combine_cloud_handler 8/8 in 20/20 runs, test_cuda_pointcloud_preprocessor 19/19 in 20/20 runs with `--gtest_filter=-*UndistortionLeavesXyzirctTimeStampsUntouched`; that test alone aborts on upstream's `twist_global_stamp_nsec > pointcloud_stamp_nsec` assert (deferral `autoware-undistort-test-trips-stamp-assert`), as before.
  - Not rerun: the ground-segmentation and occupancy-grid harnesses and the node probes (stage-1 sources unchanged since 47cbc73, where they ran); no node of stage 2 was run (validators).
- **Harness** `harness/ground_segmentation/CMakeLists.txt` builds against fc79489 and b2267776 (force-include only when the old header exists); `make_naive.sh`'s sed patterns still match.

### Environment (copied, not moved, from job mi300c-20261209-170515-s2guard-autoware-universe-prompt; nothing shared on the host changed)

`cp -a` of that job's `env/` (ROS debs root, MIGraphX 2.19.0 prefix, underlay, models, scripts) and of its venv's TheRock ROCm 10.2.0 SDK packages (plus clang-format, cpplint, patchelf) into this job's venv; the old job name and this one have equal length, so the 4,530 files (text and binary) naming it were rewritten in place and 30 symlinks relinked; afterwards `grep -rlaF` of the old name over `env`, `w` and the venv finds nothing, no symlink points there, and every RUNPATH under the MIGraphX prefix and the underlay points into this job or system paths. The 195 dangling links under `env` and the venv are the same count as in the source job (doc and icon links of the debs, ROCm SDK test links). Re-verified: `hipconfig --version` 7.17.26434-0000000; `migraphx-driver verify --onnx dummy_network.onnx` passes on GPU 3 (`MIGraphX Version: 2.19.0.f0239c9`). Disk: 60 GB free at the start, 36 GB after the copy; the two workspaces were deleted at the end. Build and test commands were wrapped with `utils/timeit.sh`.

### Questions for Jeff (one per item, each with a recommendation)

1. **Per-frame input shapes on MIGraphX (R2).** transfusion compiles a new program on nearly every frame; frnet would; calibration once per camera size. Options: (a) bucket shapes inside autoware_tensorrt_common (round each dynamic dim up to a few sizes within the profile and pad), one fix for every consumer; (b) pad in each consumer; (c) record it and ship as is. Recommended: (a), as an autoware_cuda round, because it fixes all consumers in one place and keeps the universe packages unchanged; transfusion's PR waits for it.
2. **"Each file includes" in ruling item 2.** Files that spell CUDA names but had no CUDA include upstream get the compat header through their own package header. Options: (a) accept that reading (header added where upstream had a CUDA include, and where a file dropped one); (b) add a direct include to every file that spells a CUDA name (blank-line-only on CUDA). Recommended: (a), because it mirrors upstream's include structure exactly and every TU reaches the header before first use.
3. **Packages whose model does not run on ROCm yet** (frnet: parse; diffusion_planner: parse; streampetr: DOUBLE output). Options: (a) hold their per-package PRs until the blocker clears; (b) send them as build-only ports with a README caveat. Recommended: (a), since a PR whose node cannot run is a partial port, and the other 14 packages need not wait.
4. **Deferral housekeeping.** `autoware-tensorrt-common-migraphx-output-layout` and `-many-outputs` are fixed in autoware_cuda 78e40fa; `autoware-cuda-noise-filter-sigint-crash` reproduced on upstream CUDA (H100). Recommended: mark the first two done and amend the third's summary as an upstream bug-report candidate.
5. **`autoware-tensorrt-common-migraphx-double-output` (new).** Recommended: fix it in autoware_tensorrt_common (hand DOUBLE outputs back as float, converting in the staging copy) in the same autoware_cuda round as question 1.

## Porter: review 2026-12-10 fixes (2026-12-10, porter agent, linux-gfx942 fleet job mi300c-20261210-104141-fix3-autoware-universe-prompt; AMD Instinct MI300X, Device ID 0x74a1, HIP_VISIBLE_DEVICES=3 pinned by the dispatcher)

Requested by Jeff Daily: fix the two findings of "Review 2026-12-10" (README limits, uninitialized `USE_HIP`), each in its own commits on top of b2267776, no amend/rebase/force. `set-state ... porting` from `changes-requested` was accepted. Pushed `moat-port` b2267776..49f57b12f535f1a3597c9380d529c21407ca487e (plain push, fork pre-push hook ran), `advance-head` done. The review's five questions for Jeff were not acted on.

### Commits (11, all `[ROCm]`, titles 52-70, AI disclosure in prose, fenced Test Plan, `Signed-off-by: Jeff Daily <jeff.daily@amd.com>`)

- `a3ffef2a6` `[ROCm] Initialize USE_HIP in autoware_tensorrt_classifier`
- `f6afa09df` `[ROCm] Initialize USE_HIP in autoware_cuda_pointcloud_preprocessor`
- `3d712372f` `[ROCm] Initialize USE_HIP in autoware_ground_segmentation_cuda`
- `74569523c` `[ROCm] Initialize USE_HIP in autoware_probabilistic_occupancy_grid_map`
- `37c42d90f` `[ROCm] Say the diffusion planner models do not parse on MIGraphX`
- `1be3372f3` `[ROCm] Say the FRNet models do not parse on MIGraphX`
- `b97e80bf4` `[ROCm] Say the StreamPETR node cannot bind its head model on ROCm`
- `b361bff67` `[ROCm] Say EfficientNMS_TRT YOLOX models do not run on MIGraphX`
- `580040e19` `[ROCm] Describe how apollo instance segmentation picks its backend`
- `0f836695d` `[ROCm] Say the shape estimation model was not run on MIGraphX`
- `49f57b12f` `[ROCm] Note per-frame MIGraphX compiles in lidar_transfusion's README`

### Finding 2: `set(USE_HIP FALSE)`

One line, `set(USE_HIP FALSE)`, right before the `if(NOT CUDA_FOUND)` detection block in `perception/autoware_tensorrt_classifier`, `sensing/autoware_cuda_pointcloud_preprocessor`, `perception/autoware_ground_segmentation_cuda` and `perception/autoware_probabilistic_occupancy_grid_map` (`CMakeLists.txt`); the only CMake files that read a bare `USE_HIP` (`git grep -n 'USE_HIP\b' -- '*CMakeLists.txt' '*.cmake'`). The normal variable now shadows any `USE_HIP` cache entry, as `set(HIP_AVAIL OFF)` does in the stage-2 packages.

No CUDA on this host, so the CUDA side is shown with the CMake logic itself: `harness/use_hip/use_hip_logic.sh <fork> <rev> <scratch> cuda|nocuda` extracts each package's real detection block from `<rev>` into a one-file project, sets `CUDA_FOUND`/`TENSORRT_FOUND` (TRUE as `find_package(CUDA)`/`find_package(TENSORRT)` leave them on a CUDA host; `nocuda`: FALSE plus `-DCMAKE_DISABLE_FIND_PACKAGE_hip=ON`, so neither is found), configures with and without `-DUSE_HIP=ON` (cmake 3.31.6), and prints which way `if(USE_HIP)` then goes:

    cuda b2267776 autoware_tensorrt_classifier (none) -- if(USE_HIP) -> upstream (non-HIP) branch
    cuda b2267776 autoware_tensorrt_classifier -DUSE_HIP=ON -- if(USE_HIP) -> HIP branch
    cuda b2267776 autoware_ground_segmentation_cuda (none) -- if(USE_HIP) -> upstream (non-HIP) branch
    cuda b2267776 autoware_ground_segmentation_cuda -DUSE_HIP=ON -- if(USE_HIP) -> HIP branch
    cuda b2267776 autoware_probabilistic_occupancy_grid_map (none) -- if(USE_HIP) -> upstream (non-HIP) branch
    cuda b2267776 autoware_probabilistic_occupancy_grid_map -DUSE_HIP=ON -- if(USE_HIP) -> HIP branch
    cuda b2267776 autoware_cuda_pointcloud_preprocessor (none) -- if(USE_HIP) -> upstream (non-HIP) branch
    cuda b2267776 autoware_cuda_pointcloud_preprocessor -DUSE_HIP=ON -- if(USE_HIP) -> HIP branch
    cuda 49f57b12f autoware_tensorrt_classifier (none) -- if(USE_HIP) -> upstream (non-HIP) branch
    cuda 49f57b12f autoware_tensorrt_classifier -DUSE_HIP=ON -- if(USE_HIP) -> upstream (non-HIP) branch
    cuda 49f57b12f autoware_ground_segmentation_cuda (none) -- if(USE_HIP) -> upstream (non-HIP) branch
    cuda 49f57b12f autoware_ground_segmentation_cuda -DUSE_HIP=ON -- if(USE_HIP) -> upstream (non-HIP) branch
    cuda 49f57b12f autoware_probabilistic_occupancy_grid_map (none) -- if(USE_HIP) -> upstream (non-HIP) branch
    cuda 49f57b12f autoware_probabilistic_occupancy_grid_map -DUSE_HIP=ON -- if(USE_HIP) -> upstream (non-HIP) branch
    cuda 49f57b12f autoware_cuda_pointcloud_preprocessor (none) -- if(USE_HIP) -> upstream (non-HIP) branch
    cuda 49f57b12f autoware_cuda_pointcloud_preprocessor -DUSE_HIP=ON -- if(USE_HIP) -> upstream (non-HIP) branch
    nocuda b2267776 autoware_tensorrt_classifier (none) -- if(USE_HIP) -> upstream (non-HIP) branch
    nocuda b2267776 autoware_tensorrt_classifier -DUSE_HIP=ON -- if(USE_HIP) -> HIP branch
    nocuda b2267776 autoware_ground_segmentation_cuda (none) (block returned: package not built)
    nocuda b2267776 autoware_ground_segmentation_cuda -DUSE_HIP=ON (block returned: package not built)
    nocuda b2267776 autoware_probabilistic_occupancy_grid_map (none) -- if(USE_HIP) -> upstream (non-HIP) branch
    nocuda b2267776 autoware_probabilistic_occupancy_grid_map -DUSE_HIP=ON -- if(USE_HIP) -> HIP branch
    nocuda b2267776 autoware_cuda_pointcloud_preprocessor (none) (block returned: package not built)
    nocuda b2267776 autoware_cuda_pointcloud_preprocessor -DUSE_HIP=ON (block returned: package not built)
    nocuda 49f57b12f autoware_tensorrt_classifier (none) -- if(USE_HIP) -> upstream (non-HIP) branch
    nocuda 49f57b12f autoware_tensorrt_classifier -DUSE_HIP=ON -- if(USE_HIP) -> upstream (non-HIP) branch
    nocuda 49f57b12f autoware_ground_segmentation_cuda (none) (block returned: package not built)
    nocuda 49f57b12f autoware_ground_segmentation_cuda -DUSE_HIP=ON (block returned: package not built)
    nocuda 49f57b12f autoware_probabilistic_occupancy_grid_map (none) -- if(USE_HIP) -> upstream (non-HIP) branch
    nocuda 49f57b12f autoware_probabilistic_occupancy_grid_map -DUSE_HIP=ON -- if(USE_HIP) -> upstream (non-HIP) branch
    nocuda 49f57b12f autoware_cuda_pointcloud_preprocessor (none) (block returned: package not built)
    nocuda 49f57b12f autoware_cuda_pointcloud_preprocessor -DUSE_HIP=ON (block returned: package not built)

So at b2267776 a stray `-DUSE_HIP=ON` turned every package's `if(USE_HIP)` to the HIP branch on a CUDA configure (and in the classifier and occupancy grid on a configure with neither CUDA nor HIP); at 49f57b12f it changes nothing. The preprocessor and ground segmentation return inside the block when neither is found, before any `USE_HIP` read. A real configure on this host with `-DCMAKE_DISABLE_FIND_PACKAGE_hip=ON` agrees for those two (rc 0, "cuda was not found, so ... will not be built", with and without `-DUSE_HIP=ON`, both revs); for the classifier and occupancy grid it cannot run here, because the HIP-built underlay's `autoware_cuda_utils` config does `find_package(hip REQUIRED)` (rc 1 at both revs, both options, before the package's own block).

### Finding 1: README sections

Every stage-2 `## AMD GPUs (ROCm)` section was checked against surface.json and the review's evidence; seven change, each in its own commit:

- diffusion_planner: builds against the MIGraphX `autoware_tensorrt_common`; the node does not run: MIGraphX fails to parse the v5.0 `diffusion_planner.onnx`, `diffusion_planner_decoder.onnx`, `diffusion_planner_turn_indicator.onnx`.
- frnet: kernels compile; `frnet_ot128`/`frnet_qt128` do not parse.
- streampetr: kernels compile, backbone and position embedding models run; the node does not run (head output `post_memory_timestamp` is a double, which the MIGraphX `autoware_tensorrt_common` cannot bind; deferral `autoware-tensorrt-common-migraphx-double-output`).
- yolox: `EfficientNMS_TRT` models such as the sample `yolox-tiny.onnx` do not run; `yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls.onnx` (yolox.launch.xml default) and `yolox_s_car_ped_tl_detector_960_960_batch_1.onnx` (both in the package's own tests) run.
- apollo: no CUDA detection of its own; uses the backend `autoware_tensorrt_common` was built with; `-DAUTOWARE_HIP=ON` and the ROCm prefix are read by `autoware_tensorrt_common` and `autoware_cuda_utils` (both have the option, checked in autoware_cuda 78e40fa), which the `--packages-up-to` command builds.
- shape_estimation (not in the review's list; same check): the README said the model runs, but `pointnet.onnx` was never run (surface `library:autoware_shape_estimation` owed). Now: the TensorRT estimator builds against the MIGraphX `autoware_tensorrt_common`; its model has not been run on MIGraphX. Download attempt from this host: `https://awf.ml.dev.web.auto/perception/models/shape_estimation/v1.0/pointnet.onnx` (and v1.1, `shape_estimation_pointnet/v1.0`) return HTTP 403.
- transfusion (not in the review's list): the model runs, but the node binds each frame's voxel count (`transfusion_trt.cpp:242-249`) and the MIGraphX `autoware_tensorrt_common` compiles a program per new input shape (its README, "Dynamic shapes"), so a running node compiles on most frames; one sentence added (review R2, surface `feature:migraphx-per-frame-input-shapes`). Read from code and the dependency's documentation; not run on a node.
- Unchanged, claims hold: tensorrt_classifier (kernels compile; the model runs through the traffic light classifier tests), traffic_light_classifier (documents only the CNN and HSV classifiers; the CNN runs), traffic_light_fine_detector (its tlr yolox models match ONNX Runtime), centerpoint and pointpainting (kernels compile, models match ONNX Runtime), calibration_status_classifier (model runs in its tests; one compile per camera resolution not mentioned, benign), simpl (model runs, test_simpl 49/49). The three stage-1 READMEs were outside this finding.

Checked on this GPU with `migraphx-driver read --onnx <model>` (MIGraphX 2.19.0.f0239c9), logs in `<job>/w/parse/`: yolox-tiny abort "Unknown operator: EfficientNMS_TRT"; frnet_ot128 and frnet_qt128 "ScatterND: incorrect update shape"; diffusion_planner "reshape: Wrong number of elements" (0), decoder the same (1), turn_indicator "DOT: inner dimensions are not compatible: {1, 256} x {272, 5}"; `diffusion_planner_encoder.onnx` parses (rc 0), so the review's "every v5.0 model fails" means every model on each of the node's paths (single step needs `diffusion_planner.onnx`, multi-step the decoder and turn indicator). yolox-sPlus-opt-pseudoV2 and yolox_s_car_ped_tl_detector parse. `onnx` 1.21.0: `simplify_pts_head_memory.onnx` output `post_memory_timestamp` DOUBLE.

### Build and tests (`ulimit -c 0`, `timeout` on every GPU run, GPU 3, gfx942 9/4/2)

- `git archive 49f57b12f` over the copied underlay (autoware_cuda 78e40fa and cuda_blackboard 2a12124, both still their `moat-port` heads by `git ls-remote`). `env/scripts/build_ws.sh <src> <job>/w/ws_h` (Release, `-DAUTOWARE_HIP=ON`, gfx942): 20 packages, rc 0, 336 s, 16 `AUTOWARE_HIP is ON, building` lines, 0 macro-redefinition warnings, 1138 warning lines (as at b2267776).
- README form (`w/readme_build.sh`, empty workspace, no option, no build type): rc 0, 340 s, 16 `cuda is/was not found, building` lines, 0 `AUTOWARE_HIP is ON`, `AUTOWARE_HIP:BOOL=OFF` cached in 16, no `USE_HIP` cache entry.
- Stage 2 (`w/test_s2.sh`: `colcon test --packages-select <14 stage-2 packages + 3 consumers> --ctest-args -R test_ --timeout 1200`, `HOME=<job>/env`): **379 results, 0 errors, 0 failures, 2 skipped** (both in test_cnn_lamp_recognizer, upstream's GTEST_SKIP), 216 s; all cached `*.mxr*` deleted first, 6 programs compiled fresh.
- Stage 1, Release workspace (`colcon test --packages-select autoware_cuda_pointcloud_preprocessor --ctest-args -R test_cuda --repeat until-fail:20`): 20 `[  PASSED  ] 20 tests` and 20 `[  PASSED  ] 8 tests`, 2/2 ctest. README-form workspace (`w/test_s1_readme.sh`): combine 8/8 in 20/20 runs, preprocessor 19/19 in 20/20 runs with the undistortion test filtered out (deferral `autoware-undistort-test-trips-stamp-assert`).
- `python3 utils/jargon.py --port autoware_universe`: clean. `utils/prose.py` on the 11 commit messages: clean; on the added README lines: clean (the full READMEs' flagged lines are upstream text, flagged identically at b2267776).

### Environment

`cp -al` (hard links) of job mi300c-20261209-180645-review2-autoware-universe-prompt's `env/`, its `w/*.sh`, and its venv's TheRock ROCm 10.2.0 SDK packages plus clang-format, cpplint and patchelf into this job's venv. The new job path is 3 characters shorter, so the 2,314 files naming the old one were rewritten into new files (breaking their links, so the source job is untouched): 754 text files by substitution, 458 binaries (ELF, `.a`) by replacing the path inside each NUL-terminated string and padding with NULs (size unchanged; repeated until no occurrence is left, for RUNPATHs naming it twice), 1,102 `.pyc` deleted; the comgr cache and 12 cached `.mxr` programs deleted; 29 symlinks relinked; `env/cache`, `logs`, `ros_home`, `etc` byte-copied, since they are written in place. Afterwards `grep -rlaF` of the old job name over `env`, `venv`, `w` finds nothing, no symlink points there, every RUNPATH under `env` and the SDK points into this job (25 distinct, all this job) or system paths, the source job's files still name the source job, and 195 dangling links as before (deb doc links, SDK test links). Re-verified: `hipconfig --version` 7.17.26434-0000000; `migraphx-driver verify --onnx dummy_network.onnx` passes on GPU 3 (MIGraphX 2.19.0.f0239c9). Disk: 34 GB free at the start; workspaces deleted at the end.

### What the review must check

- The 11 commits `b2267776..49f57b12f`: 4 CMake lines and 8 README lines, nothing else (`git diff --stat b2267776 49f57b12f`: 11 files).
- That each README sentence matches the evidence above (parse logs, model output type, surface entries), and that the unchanged sections still hold.
- That `set(USE_HIP FALSE)` sits before every read of `USE_HIP` and does not change the HIP path (16 HIP lines and the tests above).
- Squash list additions: `37c42d90f`'s Test Plan model paths omit the `v5.0/` directory the param file uses (`~/autoware_data/ml_models/diffusion_planner/v5.0/...`); the four `USE_HIP` commits' CUDA Test Plan line (`colcon build ... -DUSE_HIP=ON`) is not run here (no CUDA).

### CUDA-side files for the nvcc check (README and CMake only)

- `perception/autoware_tensorrt_classifier/CMakeLists.txt`
- `sensing/autoware_cuda_pointcloud_preprocessor/CMakeLists.txt`
- `perception/autoware_ground_segmentation_cuda/CMakeLists.txt`
- `perception/autoware_probabilistic_occupancy_grid_map/CMakeLists.txt`
- `planning/autoware_diffusion_planner/README.md`, `perception/autoware_lidar_frnet/README.md`, `perception/autoware_camera_streampetr/README.md`, `perception/autoware_tensorrt_yolox/README.md`, `perception/autoware_lidar_apollo_instance_segmentation/README.md`, `perception/autoware_shape_estimation/README.md`, `perception/autoware_lidar_transfusion/README.md` (documentation; no build effect)

On CUDA the CMake change is the one line per package; a CUDA + TensorRT configure with `USE_HIP` unset is unchanged, so the nvcc check expects identical compile and link lines to b2267776.

### Questions for Jeff (one per item, each with a recommendation)

1. **The transfusion README sentence on per-frame compiles** goes beyond the review's list and touches the open review question 1 (bucket shapes in autoware_tensorrt_common, pad in each consumer, or ship as is). Options: (a) keep it until that question is ruled and the behavior changes; (b) drop it. Recommended: (a), because it describes what the code does today and a user of the node would hit it on the first frames.
2. **The shape estimation model** (`pointnet.onnx`) is only on Autoware's artifact bucket, which returns 403 from this host, so the README now says it has not been run on MIGraphX. Options: (a) leave the caveat until someone with artifact access supplies the model for a validator run; (b) drop the package's ROCm claim entirely. Recommended: (a), because the build path is proven and the caveat is exact.

## CUDA 12.8 + TensorRT 10.8 compile check at 49f57b12 (2026-12-10, linux-gfx950)

Requested by Jeff Daily (fleet job mi355-20261210-111041-nvcc5-autoware-universe-prompt): the CUDA no-regression gate for "Porter: review 2026-12-10 fixes". Fork `moat-port` 49f57b12f535f1a3597c9380d529c21407ca487e (= `origin/moat-port`) was compared with b2267776, the head checked in "CUDA 12.8 + TensorRT 10.8 compile check at b2267776", using that section's procedure. This was compile and link only. The host has no NVIDIA GPU, so run-time behavior on CUDA is **`cuda-not-validated`**: no engine was built, no inference ran and no gtest was executed. No lock was taken, no state was changed, nothing was pushed to any fork, and no GPU was used. The reviewer job holds the work lock; this section is the only write.

**Result: pass, no CUDA regression.** The 4 packages whose CMakeLists changed configure on their CUDA/TensorRT branch at both commits and compile and link with nvcc 12.8.93 and TensorRT 10.8.0.43, rc 0, tests included. Every compile, nvcc and link command line, the warning multiset (line numbers included), every object's disassembly and relocations, and all cubin `.text` bytes are identical. A configure with a stray `-DUSE_HIP=ON` now stays on the CUDA path and produces the same build; at b2267776 the same flag broke the configure of all 4 packages.

- **Scope.** `git diff --stat b2267776 49f57b12`: 11 files, +12 -8; 11 commits. The 4 CMakeLists each gain one line, `set(USE_HIP FALSE)`, before the `if(NOT CUDA_FOUND)` HIP detection block: autoware_tensorrt_classifier, autoware_cuda_pointcloud_preprocessor, autoware_ground_segmentation_cuda, autoware_probabilistic_occupancy_grid_map. The other 7 files are the READMEs of camera_streampetr, lidar_apollo_instance_segmentation, lidar_frnet, lidar_transfusion, shape_estimation, tensorrt_yolox and diffusion_planner. No source, header or other build file changed, so the other 13 ported packages were not rebuilt. The underlay's in-repo packages are unchanged between the two commits.
- **Workspaces.** `ws_bs` = `git archive b2267776`, `ws_hd` = `git archive 49f57b12`, `ws_hu` = `git archive 49f57b12` with `-DUSE_HIP=ON`. All the names have equal length, so objects compare byte for byte after substitution. Each workspace holds the 4 packages. Built with `<job>/w-aw/scripts/build_ws4.sh` (build_ws.sh with the 4-package list) over one underlay, with the same colcon line as the b2267776 section (`--merge-install --parallel-workers 4`, `-DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_VERBOSE_MAKEFILE=ON -DPython3_EXECUTABLE=/usr/bin/python3`) and `MAKEFLAGS=-j32` (4 workers x 32 = the exported `MAX_JOBS` 128). Results: b2267776 rc 0, 4 packages, 121 s; 49f57b12 rc 0, 117 s; 49f57b12 with `-DUSE_HIP=ON` rc 0, 116 s.
- **CUDA branch, no HIP or MIGraphX message.** In all three workspaces each of the 4 packages logs `Found CUDA: /usr/local/cuda (found version "12.8")`, and the classifier also logs `Found TENSORRT: <TensorRT>/include (found version "10.8.0")`. No package log matches `TensorRT is NOT Available|CUDA NOT FOUND|cuda is not found|cuda was not found|with HIP|MIGraphX|AUTOWARE_HIP is ON|hipcub|rocm` (0 lines each). Every cache has `AUTOWARE_HIP:BOOL=OFF`. `hip`, `migraphx` and `rocm` occur 0 times in the compile commands, the link lines and the 15 FindCUDA scripts. The 4 kernel libraries carry `.nv_fatbin`: libautoware_tensorrt_classifier_gpu_preprocess, libcuda_pointcloud_preprocessor_lib, libcuda_ground_segmentation_lib, libautoware_probabilistic_occupancy_grid_map_cuda. The host has ROCm under `/opt/rocm`. It is never consulted, because each HIP block is behind `if(NOT CUDA_FOUND)`.
- **b2267776 vs 49f57b12** (`scripts/compare.py`, `elfcmp.sh` and `cubintext.py`, parameterized by workspace; output in `<job>/w-aw/cmp`):
  - nvcc command lines: the FindCUDA per-object scripts (`*.cu.o.Release.cmake`) are **identical**: 15 files, 4,710 lines (preprocessor 8, occupancy grid 5, ground segmentation 1, classifier 1).
  - Host compile and link lines: the 34 `compile_commands.json` entries and the 24 `link.txt` files are **identical**.
  - Warnings: 139 warning lines at each commit (117 compiler, 22 CMake). The multisets are **identical even with line numbers kept**: the added line comes after the `find_package(CUDA)` call that emits the CMP0146 warning, and no source changed.
  - Objects: 50 at each commit. 34 are byte-identical once the workspace name is substituted. The other 16 have **identical disassembly and relocations** (`objdump -d -r`). 15 of them are `.cu.o` that differ only in `.strtab` (plus `.nv_fatbin` in the two polar-voxel filters), and the 16th is the occupancy grid's `_intermediate_link.o`, whose sections are identical after the same masking. Those differences are nvcc's path-derived names, which hash the workspace path. No object has a `__LINE__` difference.
  - Device code: `cuobjdump -sass` (nvdisasm 12.8.90) and `-ptx`, hashes masked: **identical for 15 of 15 `.cu.o`**, sm_75/86/87/89/101/120 SASS plus compute_120 PTX, 1,543,599 SASS and 132,501 PTX lines. `cubintext.py` (raw `.text.<kernel>` bytes from `cuobjdump -xelf all`): **15 of 15 identical, 1,236 sections, 12,291,072 bytes**.
  - Install trees: 231 files at each commit, none only on one side. All 20 ELF files have **identical** NEEDED/SONAME/RUNPATH entries. With `.note.gnu.build-id` removed and the workspace name substituted, 16 are byte-identical. The other 4 are the 4 kernel libraries above, which differ by nvcc's path-derived names. The other 211 installed files hash the same.
  - Tests compiled: ctest lists the same entries at both commits (classifier 4, preprocessor 7, occupancy grid 4, ground segmentation 0). The 2 gtest executables (preprocessor `test_cuda_combine_cloud_handler`, `test_cuda_pointcloud_preprocessor`) list identical cases with `--gtest_list_tests` (28 lines), which needs no GPU. None was run.
- **Stray `-DUSE_HIP=ON`.**
  - At 49f57b12 (`ws_hu` vs `ws_hd`): every check above is identical. That covers 15 FindCUDA scripts, 34 compile commands, 24 link lines, 139 warnings including CMake's, 50 objects (34 byte-identical, 16 differing only in nvcc's path-derived names), 15/15 SASS and PTX, 1,236 `.text` sections, 20 ELF files with the same NEEDED, and 16 of them byte-identical apart from the build-id. The cache keeps `USE_HIP:UNINITIALIZED=ON`, but the new normal variable shadows it. CMake prints no "Manually-specified variables were not used" warning, because the variable is read.
  - At b2267776, as a contrast (`scripts/build_ws4c.sh ws_bu b2267776 -DUSE_HIP=ON`, colcon `--continue-on-error`): rc 1 in 5 s. The classifier fails with `HIP_ARCHITECTURES is empty for target "autoware_tensorrt_classifier_gpu_preprocess"`, `The language HIP was requested for compilation but was not enabled` and `Target ... links to: hip::host but the target was not found`. The preprocessor fails with `get_target_property() called with non-existent target "hip::hipcub"` (CMakeLists.txt:74). The occupancy grid fails with `add_library cannot create target "autoware_probabilistic_occupancy_grid_map_cuda" because another target with the same name already exists` (FindCUDA.cmake:2015). Ground segmentation depends on the preprocessor, so colcon skipped it. It was configured alone over `ws_bs` (`scripts/build_gs_stray.sh ws_gu b2267776 ws_bs`) and failed rc 1 with `get_target_property() called with non-existent target "hip::hipcub"` (CMakeLists.txt:56). So the review finding was real on CUDA, and 49f57b12 fixes it in all 4 packages.

Dependencies: one CUDA underlay `<job>/w-aw/ws_deps` (`scripts/build_deps.sh`, Release, `BUILD_TESTING=OFF`), rc 0, 22 packages, 85 s, with the same revisions as the b2267776 section. AMD-Ecosystem/autoware_cuda `moat-port` 78e40fa3 (`Found TENSORRT ... 10.8.0`; installed configs `autoware_cuda_utils_USE_HIP FALSE`, `autoware_tensorrt_common_USE_HIP FALSE`, `autoware_tensorrt_common_BACKEND tensorrt`) and AMD-Ecosystem/cuda_blackboard `moat-port` 2a121244 with osrf/negotiated eac198b5. Also autoware_core 15408eb6, managed_transform_buffer 6c9a65b5, tier4_autoware_msgs efa41293, autoware_cmake 9849ad2e, tensorrt_cmake_module c9384302, and the 6 in-repo underlay packages from `git archive b2267776` (unchanged at 49f57b12).

Environment (this job's `<job>/w-aw` only; nothing shared on the host changed; `ulimit -c 0` and `$FLEET_VENV/bin` first on PATH in every script; colcon is driven by `/usr/bin/python3` with `VIRTUAL_ENV` unset because the ROS debs need the OS Python; every other Python step used `$FLEET_VENV/bin/python -I`, including `elfcmp.sh`, which had used `/usr/bin/python3 -c`):
- Copied (`cp -a`, not moved) from the b2267776 check's job directory mi355-20261209-180653-nvcc4-autoware-universe-prompt: its scripts, the private apt cache (697 debs), the TensorRT tarball and extracted tree, the nvdisasm deb and tree, and the source clones. Its ROS tree, workspaces and comparison output were not copied. Nothing was imported or run from that directory. The scripts were rewritten to this job's path. `compare.py`, `elfcmp.sh` and `cubintext.py` now take their workspaces from `CMP_A`/`CMP_B` (and `compare.py` its labels and output directory from `CMP_LA`/`CMP_LB`/`CMP_O`). New: `build_ws4.sh`, `build_ws4c.sh`, `build_gs_stray.sh`.
- Re-verified after the copy. The tarball's sha256 is `577d6d8af538153414b9867c666b4f65852fc2eb1e7c0ea3a206e5fafbc7d49e`, the recorded value. `include/` and `targets/x86_64-linux-gnu/lib/` re-extracted from it are identical to the copied tree (`diff -r --no-dereference`), and `NvInferVersion.h` reads 10.8.0 build 43. The nvdisasm tree is identical to a fresh `dpkg-deb -x` of `cuda-nvdisasm-12-8_12.8.90-1_amd64.deb` (`cuda_12.8.r12.8`). All 9 clones are `git status` clean at the recorded revisions. The fork clone was fetched to 49f57b12.
- The relocated ROS tree was **rebuilt, not copied**, with `apt_env.sh` (the apt config regenerated; apt itself was not run), `unpack_root.sh` and `fixroot.py`: 679 unpacked, 18 skipped, and `{'ros': 207, 'usr': 173, 'ppd': 61, 'pc': 156, 'dangling': 400, 'mirrored': 4992}`, the same counts as the two earlier jobs.
- Toolchain: nvcc `/usr/local/cuda` V12.8.93, g++ 13.3.0, CMake 3.31.6 (job venv), colcon-core 0.21.3. The environment-only settings are those of the b2267776 section.
- Hygiene, checked after the builds: `grep -rlaF` of the names of the 10 other autoware job directories finds none under `scripts`, `cmp`, `cmp_stray`, the apt config, `root`, `ws_deps` or the five workspaces.
- Disk: `df -h /` showed 1.8 TB free at the start and the end; the job directory uses about 32 GB.

Not checked: anything at run time on an NVIDIA GPU (`cuda-not-validated`), the 13 ported packages whose files did not change in the delta or changed only in a README, the lint tests, and other CUDA, TensorRT or host-compiler versions.
## Review 2026-12-10, third round (reviewer, linux-gfx942 fleet job mi300c-20261210-111038-review3-autoware-universe-prompt; AMD Instinct MI300X, HIP_VISIBLE_DEVICES=3 pinned by the dispatcher; delta `b2267776...49f57b12f`, 11 commits: the fixes for the joint review's findings 1 and 2)

Requested by Jeff Daily. pr-review skill, local-branch mode on `moat-port` 49f57b12f535f1a3597c9380d529c21407ca487e. The reviewer read the delta. A child agent independently fact-checked each conclusion below (scope, `USE_HIP` placement, each README sentence against the evidence, commit-message claims, records) and found no defect in code, CMake or docs. The joint review's (c4ab1846) conclusions stand, because the delta touches only README and CMake files. **Verdict: review passed.** No findings for the porter. Nothing was pushed to the fork, and nothing was validated.

### Records corrected in place (records only; no porter action)

- surface.json `library:autoware_camera_streampetr`: "not run, read from code" replaced with the measurement below. Review R1's "Read from code and the model file; not run." is superseded by that measurement, which confirms it.
- surface.json `library:autoware_diffusion_planner_component`: "the v5.0 models fail MIGraphX 2.19 parsing" narrowed to the models on each of the node's paths, because `diffusion_planner_encoder.onnx` parses (porter's "Finding 1: README sections"). The joint review's finding 1 says "every v5.0 model fails" with the same meaning.

### Squash list additions (already-pushed messages; only the per-package PR squash can fix them; not blocking)

- `37c42d90f` Test Plan model paths omit the `v5.0/` directory that `config/diffusion_planner.param.yaml:9` uses.
- `a3ffef2a6`, `f6afa09df`, `3d712372f`, `74569523c`: the CUDA Test Plan line `colcon build --packages-select <pkg> --cmake-args -DUSE_HIP=ON` and "the build is the same as without it" were never run on a CUDA host. The evidence is the CMake-logic harness (`harness/use_hip/use_hip_logic.sh`), and no nvcc check of 49f57b12f exists. The bodies also say `USE_HIP` was unset "when CUDA is found". It was also unset with neither CUDA nor HIP found, and the classifier additionally needs the MIGraphX backend (`CMakeLists.txt:23`), so the text understates the fix. `a3ffef2a6`'s `colcon test` runs only ament_lint, because the classifier has no gtests.
- `49f57b12f`: "a running node compiles on most frames" is read from code (`transfusion_trt.cpp:242-249`, autoware_cuda 78e40fa `migraphx_common.cpp:523,1382-1413`), not observed on a running node. Its Test Plan does not exercise it, because transfusion's enabled tests are `test_detection_class_remapper` and `test_ros_utils`.

### Checked, with no finding (evidence for the next round)

- **Scope**: `git diff --stat b2267776 49f57b12f` covers 11 files, +12 -8. It adds one `set(USE_HIP FALSE)` line to each of 4 CMakeLists and changes 8 README lines (7 READMEs, apollo 2). Every title starts with `[ROCm]` and is 52-70 characters. Each body has the AI disclosure in prose, a fenced Test Plan, no trailer, and is ASCII. `utils/jargon.py --port autoware_universe`: clean. `utils/prose.py`: clean on the 11 messages and on the added README lines.
- **`USE_HIP`**: in each file the line precedes every read (classifier set :20, TRUE :30, reads :39/:69/:114; preprocessor :16, :35, :71/:138/:280; ground segmentation :12, :30, :53/:90; occupancy grid :15, :25, :32/:45/:115/:196). An unset name and FALSE give the same `if()` result, so a CUDA configure with no `USE_HIP` cache entry is unchanged. Nothing else in the repository or the underlay reads a bare `USE_HIP`; autoware_tensorrt_common's config uses `autoware_tensorrt_common_USE_HIP`. Upstream 6cea1ac CMakeLists use `set(X TRUE|FALSE)` 14 times beside ON/OFF, and these files already had `set(USE_HIP TRUE)`. `lint_cmake` passes for the classifier, preprocessor and occupancy grid; ground segmentation registers no tests.
- **HIP path unchanged, measured.** Both `git archive b2267776` and `git archive 49f57b12f` were built over the copied underlay with `env/scripts/build_ws.sh --pkgs "<4 packages> autoware_traffic_light_classifier"` (Release, `-DAUTOWARE_HIP=ON`, gfx942): rc 0, 95 s and 94 s, 5 `AUTOWARE_HIP is ON, building` lines, 0 macro-redefinition warnings. Workspace names were masked for the comparison (equal length). Compared across the 5 packages:
  - Identical: `compile_commands.json`, all 74 `link.txt`/`flags.make`, and the non-path CMake cache entries. No `USE_HIP` cache entry exists.
  - Host disassembly with relocations (`objdump -d -r`): identical in all 67 objects once the path-derived `__hip_cuid_<hash>` is masked.
  - gfx942 device code (`clang-offload-bundler --unbundle`, `llvm-objdump -d`): disassembly identical for the 10 `.cu.o` of the preprocessor, ground segmentation and classifier, and for the occupancy grid's linked `-fgpu-rdc` device code in `libautoware_probabilistic_occupancy_grid_map_cuda.so`.
- **Tests at 49f57b12f** (`w/test_h.sh`: `colcon test --packages-select <the 5> --ctest-args -R test_ --timeout 1200`, `HOME=<job>/env`, `ulimit -c 0`, `timeout 3600`, GPU 3; cached `*.mxr*` deleted first): **96 results, 0 errors, 0 failures, 2 skipped**, 40 s.
  - Preprocessor: test_cuda_combine_cloud_handler 8/8 and test_cuda_pointcloud_preprocessor 20/20.
  - traffic_light_classifier: 60 results, including test_cnn_classifier 10/10 through the classifier library, and the 2 lamp-recognizer skips (upstream's `GTEST_SKIP`).
  - Ground segmentation has no tests, and the occupancy grid's tests are commented out upstream (`CMakeLists.txt:212`). Their harnesses were not rerun, because the build comparison above shows identical objects.
- **README sentences against the evidence**:
  - diffusion_planner: the three named models fail the parse, and they are exactly the single-step and multi-step paths (`diffusion_planner_core.cpp:146-154`).
  - frnet: ot128 and qt128 are its only `sensor_model` choices, and both fail the parse.
  - yolox: `yolox-tiny.onnx` is the README sample and the `yolox_tiny.launch.xml` default. The two named models are used by `test_tensorrt_yolox_detector.cpp:212,239,271` and `test_tensorrt_yolox_node.cpp:254`, which pass (joint review).
  - apollo: its CMakeLists has no option, no `find_package(CUDA)` and no `ROCM_PATH`. autoware_cuda 78e40fa's tensorrt_common and cuda_utils read `AUTOWARE_HIP` and `ROCM_PATH`. Apollo's configure also meets `AUTOWARE_HIP` through tensorrt_common's backend-mismatch guard, which the README does not deny.
  - shape_estimation: `pointnet.onnx` was not run (HTTP 403).
  - transfusion: matches the code cited above.
  - streampetr: **measured here**. `autoware_camera_streampetr` built at 49f57b12f (`--pkgs autoware_camera_streampetr`, rc 0, 41 s). The node was run with the three models from `env/models/hf/camera_streampetr` (hard-linked into a scratch directory), the package's example model params with absolute paths and the model card's 5 classes, the package's node config, `build_only:=true`, `timeout 1500` and GPU 3 (`w/run_sp.sh`, `w/sp_params.yaml`). It compiled the three fp16 programs, logged "Warning: Could not get data type for tensor: post_memory_timestamp" after the other head bindings (all FLOAT32), and terminated with "Failed to setup pts_head TRT bindings." (rc 250, 194 s). It also printed `nvinfer: 10.0.0` (R1's stand-in log). So the README's "the node does not run on ROCm yet" and `b97e80bf4`'s "binding the head fails at node start" are measured at autoware_cuda 78e40fa.
- Not checked: anything on CUDA (no nvcc on this host; the porter's list of CUDA-side files for the nvcc check is under "CUDA-side files for the nvcc check"), and the transfusion per-frame compile on a running node (validators).

### Environment (hard links, not moved, from job mi300c-20261210-104141-fix3-autoware-universe-prompt; nothing shared on the host changed)

- **Copy.** `cp -al` of that job's `env/` and `w/*.sh`, and of its venv's TheRock ROCm 10.2.0 SDK packages plus clang-format, cpplint and patchelf, into this job.
- **Relocation.** This job's path is 3 characters longer than the source's, so binaries could not be rewritten in place. Instead, an 80-character alias `/tmp/awr3` followed by `x` padding (a symlink to this job directory, the source path's length) replaced the source path byte for byte in every file naming it. Each such file was rewritten into a new file (`w/tools/relocate.py`): 1,008 files, which breaks their links, so the source job stays untouched. 29 symlinks were relinked and 828 `.pyc` deleted. `env/cache`, `logs`, `ros_home` and `etc` were byte-copied, and 12 cached `.mxr` were deleted. The next job that copies this env replaces that 80-character alias string, not this job's path.
- **Checks after the copy.** `grep -rlaF` of the source job path over `env`, `w` and `venv` finds nothing, no symlink points there, and the source job's `env.sh` still names the source job. Re-verified: `hipconfig --version` 7.17.26434-0000000; `migraphx-driver verify --onnx dummy_network.onnx` passes on GPU 3 (MIGraphX 2.19.0.f0239c9).
- **Underlay.** autoware_cuda at 78e40fa (`git status` clean). Fork clone at `projects/autoware_universe/src`, cloned from the source job's and fetched from the fork: `moat-port` = 49f57b12f, `git status` clean.
- **Disk and cleanup.** 30 GB free at the start (`df -h /`), 28 GB at the end. All workspaces, extracted trees, scratch models and the `.mxr` programs the tests created were deleted. Build and test commands were wrapped with `utils/timeit.sh`.

### Questions for Jeff (one per item, each with a recommendation)

1. **nvcc check of 49f57b12f.** On CUDA, the delta is one `set(USE_HIP FALSE)` line in four CMakeLists plus README text. Reading the code shows that a CUDA configure with no `USE_HIP` cache entry is unchanged, and the gfx950 check at b2267776 covered everything else. Options: (a) run the usual gfx950 nvcc 12.8 + TensorRT 10.8 compile check on the four packages before validation; (b) skip it for this delta. Recommended: (a), as a short targeted run (four packages, compare compile commands and objects with b2267776), because the standing rule is a real-nvcc compile before anything is brought to you, and it costs minutes.
2. **The earlier open questions** (joint review questions 1-5 and the porter's 1-2) are unchanged by this round and still wait for a ruling. Recommended: rule joint-review question 3 (hold frnet, diffusion_planner and streampetr out of the per-package PRs) first. Its answer decides whether the three README caveats this round added ship at all, and today's streampetr run confirms that node cannot start.

## Validation 2026-12-10 (validator, linux-gfx1100 fleet job rx7900-20261210-114250-val3-autoware-universe-gfx1100-prompt; AMD Radeon Pro W7800 48GB, gfx1100, wave32, Device ID 0x7449, HIP_VISIBLE_DEVICES=1 pinned by the dispatcher; fork `moat-port` at 49f57b12f535f1a3597c9380d529c21407ca487e)

Requested by Jeff Daily: the first validation of stage 2 and of the stage 1 AUTOWARE_HIP rework on this platform (stage 1 alone was validated here at fc79489).

**Verdict: validation-failed** at 49f57b12. Everything builds (both forms), every stage 1 check reproduces the earlier rounds exactly, stage 2's tests give 379 / 0 / 0 / 2 skipped, and every GPU kernel stage the joint review listed as never run, apart from frnet's and the classifier's unused GPU preprocess, now matches a CPU model or ONNX Runtime on node data. But **three stage 2 nodes stall on their first frame in the default environment on this GPU**: `autoware_lidar_centerpoint`, `pointpainting_fusion_node` and `autoware_lidar_transfusion` run their MIGraphX inference and then never publish. With `HSA_ENABLE_INTERRUPT=0` all three run and check out exactly (below), so the shipped nodes work on gfx1100 only with an environment override nobody documents. Not root-caused (the AMD_LOG evidence points at the HIP runtime's signal handling); registered as deferral `hip-async-handler-stall-after-migraphx`. Recorded as a plain failure, not a block, because the porter can try a code-side workaround and must find out whether gfx942 shows it too: no stage 2 node had been run on any AMD GPU before this round.

### The stall (for the porter)

- **What happens.** CenterPoint, fp32 programs cached, `densification_params.num_past_frames:=0`, plain `PointCloud2` in: preprocess kernels, encoder, `scatterFeatures_kernel` and head all launch (AMD_LOG_LEVEL=3), then postprocess calls a rocPRIM `reduce<long>` on the null stream and a `hipFree`, whose completion signal never fires ("Host active wait for Signal ... for 100000 ns" is the last line). The GPU is idle (`amd-smi metric -g 1 -u`: GFX_ACTIVITY 0 %), two node threads sit in `kfd_wait_on_events`, the node ignores SIGINT/SIGTERM and needs SIGKILL. Before it, 53 lines `hsa_amd_signal_async_handler() failed to set the handler!`, all in the subscription callback's GPU work, none during construction. Same without my tensor-dump shim (preload off). TransFusion: stalls the same way after its outputs were written (dump timestamps 67 s after the callback, then 8 minutes of nothing). Pointpainting: encoder done, head `enqueueV3` entered, no output. Pointpainting uses no cuda_blackboard, so the blackboard's "compatible callback" path is not the common factor.
- **What does not stall** in the default environment, same session, programs cached: apollo instance segmentation, yolox, the traffic light fine detector, the CNN traffic light classifier, SIMPL, calibration_status_classifier (all their results below), every stage 1 node, and all of stage 2's gtests.
- **Workaround seen:** `HSA_ENABLE_INTERRUPT=0` (polled signals) in the node's environment; all three nodes then publish in 0.2-0.4 s per frame (TransFusion: per-shape compile time, below). Every node result below was taken with it unless it says "default environment".
- **Open when written:** whether gfx942 stalls too, and the cause. `ptrace` is not permitted in the fleet container, so no backtrace beyond `/proc/<pid>/task/*/wchan`.
- **Added after merging the branch:** the parallel gfx942 validation at 49f57b12 failed on the same hang (deferral `hip-legacy-stream-wait-node-hang`), and "Investigation 2026-12-10: HIP legacy-stream hang" (below) traced it to `hipSetDeviceFlags(hipDeviceScheduleBlockingSync)` in autoware_cuda's MIGraphX TrtCommon constructor, called after the node created its stream; HIP then stops putting interrupt signals on existing queues, `hsa_amd_signal_async_handler()` fails and the command never completes. That explains everything seen here on wave32: the same log line, the stall at the first null-stream wait, and why `HSA_ENABLE_INTERRUPT=0` (no interrupt waits) avoids it. So this platform's failure is the same defect, not a gfx1100 one. My deferral `hip-async-handler-stall-after-migraphx` duplicates `hip-legacy-stream-wait-node-hang`; closing one is a person's call (`deferred.py close`).

### Environment (job directory only; nothing shared on the host changed)

- No earlier autoware_universe job directory existed on this host; the autoware_cuda gfx1100 validation job rx7900-20261207-191804-val5-autoware-cuda-gfx1100-prompt did. From it, hard links (`cp -al`): the TheRock ROCm 10.2.0 SDK packages (`_rocm_sdk_*`, `rocm_sdk*`, their dist-info, `rocm_sdk_device_gfx1100`) into `$FLEET_VENV`, console scripts rewritten with this venv's shebang, 329 `.pyc` deleted; and its MIGraphX 2.19.0 prefix (AMDMIGraphX f0239c965, rocMLIR e0fd0dab, `GPU_TARGETS=gfx1100`, protobuf v30.0, abseil 20250512.0). That job's path is 4 characters shorter than this one, so binaries name it through an equal-length alias: **`/tmp/awu3` padded with `x` to 84 characters, a symlink to this job directory** (the next job that copies this env replaces that alias string). `env/scripts/relocate.py` rewrote each file naming the old path into a new file (201 text files to this path, 43 binaries to the alias; the source job untouched), and patchelf reset 12 RUNPATHs to this path. Afterwards `grep -rlaF rx7900-20261207-191804` over `env`, the SDK and both workspace installs finds nothing, and every RUNPATH under the MIGraphX prefix, the underlay and both workspaces (127 entries) points into this job. Verified: `rocm-sdk version` 10.2.0, `hipconfig --version` 7.17.26434-0000000, `rocminfo` gfx1100 (W7800 48GB), `migraphx-driver verify --onnx dummy_network.onnx --gpu` passes (`2.19.0.20250912-17-889-gf0239c965`).
- ROS 2 Jazzy and the released Autoware packages: built fresh from debs (val5 had only a small ROS source build). Private apt in `env/apt` (Ubuntu noble main/universe + updates + security, packages.ros.org noble with the dearmored ROS key, `Dir::State::status` = the host's, `APT::Sandbox::User ""`); the deb list from `rosdep resolve` (rosdep 0.27.0 in the venv) of the 118 external keys of the targets' closure (`env/scripts/collect_keys.py`) plus ros-base, ros2launch, rmw_fastrtps, colcon, numpy, cppcheck, gtest/gmock, libfmt-dev, python3-onnx: 491 debs (282 ros-jazzy) unpacked into `env/root`, none skipped, then the map loader and lanelet2 python debs (9 more) for the SIMPL probe. `env/scripts/fixroot.py` (the moat-porting recipe; now idempotent): 234 + 9 text files repathed, 77 job-only `/usr` paths, 8 CMakePackageConfigHelpers configs, 25 dangling links to host files, 3,175 host entries mirrored. `env/env.sh`: SDK and MIGraphX first, ROS from the root, `LIBRARY_PATH` and `C_INCLUDE_PATH`/`CPLUS_INCLUDE_PATH` to the root (not `CPATH`, below), Fast DDS profile with a 64 MiB SHM segment, `VIRTUAL_ENV` unset, `ulimit -c 0`.
- Underlay `env/aw_ws` (16 packages, rc 0, Release, `-DAUTOWARE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100`): **AMD-Ecosystem/autoware_cuda `moat-port` 78e40fa3** (`AUTOWARE_HIP is ON, building autoware_cuda_utils with HIP 7.17.26434`, `building autoware_tensorrt_common with MIGraphX 2.19.0`), **cuda_blackboard `moat-port` 2a121244** (`building cuda_blackboard with HIP 7.17.26434`) with negotiated eac198b5, autoware_core 15408eb6 (point_types, agnocast_wrapper, object_recognition_utils, test_utils), managed_transform_buffer 6c9a65b5 (autowarefoundation), tier4_autoware_msgs efa41293, autoware_cmake 9849ad2e, tensorrt_cmake_module c9384302. `git ls-remote` confirmed both `moat-port` heads and the fork's 49f57b12 at the start.
- Models: the 12 AutowareFoundation Hugging Face repositories at the stage 2 tags (`env/scripts/fetch_models.py`; repo shas recorded in `logs/`), linked under `env/autoware_data/ml_models`; tests and nodes run with `HOME=<job>/env`. No cached `*.mxr` existed when the stage 2 tests started: every program was compiled fresh in this job.
- `MAX_JOBS=16` (4 colcon workers x `-j4`). Every GPU run under `ulimit -c 0` and `timeout`, GPU 1.
- Environment-only settings in every build: `-DPython3_EXECUTABLE=/usr/bin/python3 -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF`. The first `-DAUTOWARE_HIP=ON` build failed in upstream's CPU `autoware_pointcloud_preprocessor` tests (`-Werror=sign-compare` inside the root's `gtest.h`), because `CPATH` makes the root include directory a non-system `-I`; with `C_INCLUDE_PATH`/`CPLUS_INCLUDE_PATH` instead it builds. Not the port.

### Builds at 49f57b12 (rc 0)

- **`-DAUTOWARE_HIP=ON`, Release**, fresh workspace from `git archive 49f57b12` (`env/scripts/build_ws.sh`): the 17 port packages, autoware_traffic_light_pipeline, autoware_euclidean_cluster, autoware_bytetrack and upstream's CPU autoware_pointcloud_preprocessor (for the stage 1 reference nodes): 29 packages with in-repo dependencies, 10 min 37 s. 16 `AUTOWARE_HIP is ON, building ...` lines (apollo prints none by design; image_projection_based_fusion prints `pointpainting`), 0 macro-redefinition warnings. All 11 HIP kernel libraries carry `.hip_fatbin` with `hip-amdgcn-amd-amdhsa--gfx1100` code objects only (`clang-offload-bundler --list`).
- **README form**, empty workspace (`env/scripts/readme_build.sh`): each of the 17 READMEs' command in turn, `colcon build --packages-up-to <pkg> --cmake-args -DCMAKE_PREFIX_PATH=<ROCm SDK>;<MIGraphX prefix> -DCMAKE_HIP_ARCHITECTURES=gfx1100` (the README's `/opt/rocm` replaced by the SDK and MIGraphX prefixes, as the READMEs say): all 17 rc 0 (preprocessor 323 s, ground segmentation 33 s, occupancy grid 92 s, classifier 8 s, yolox 122 s, traffic light classifier 51 s, fine detector 26 s, centerpoint 56 s, pointpainting 360 s, transfusion 52 s, frnet 33 s, calibration 115 s, streampetr 37 s, simpl 34 s, shape estimation 2 s, apollo 21 s, diffusion planner 90 s). 16 status lines, all `cuda is/was not found, building ...`; caches: `AUTOWARE_HIP:BOOL=OFF` (16), `CMAKE_BUILD_TYPE=` empty and `BUILD_TESTING:BOOL=ON` (24).

### Stage 1 (logs `<job>/logs/`)

- **Preprocessor gtests** (`env/scripts/test_s1.sh`): Release `-DAUTOWARE_HIP=ON` workspace, `colcon test --packages-select autoware_cuda_pointcloud_preprocessor --ctest-args -R test_cuda --repeat until-fail:20`: 20 `[  PASSED  ] 8 tests` and 20 `[  PASSED  ] 20 tests`, "100% tests passed, 0 tests failed out of 2". README workspace: test_cuda_combine_cloud_handler 8/8 in 20/20 runs, test_cuda_pointcloud_preprocessor 19/19 in 20/20 runs with `--gtest_filter=-*UndistortionLeavesXyzirctTimeStampsUntouched`; that test alone aborts (rc 134) on upstream's `undistort_kernels.cu:234` assert `twist_global_stamp_nsec > pointcloud_stamp_nsec` (deferral `autoware-undistort-test-trips-stamp-assert`, recorded, not gated). `AMD_LOG_LEVEL=3`: `Gfx Major/Minor/Stepping: 11/0/0, Device ID: 0x7449`, 26 `hipLaunchKernel`.
- **Ground segmentation vs the CPU reference** (`harness/ground_segmentation` built against the README install, `env/scripts/gs_build.sh`): `./gs_fixed 20 <seed>` for seeds 7/11/23: 60 of 60 runs with 0 mismatches, 0 missing, identical to run 0; label hashes `04516cba11e18f95`, `7cd4bb48f4483e7f`, `957f6d786c501316`, identical to every earlier round; seed 7: 150,516 ground, 4,848 non-ground, 7,832 box-filtered. Naive variant `gs_naive 3 7` on this 32-wide wavefront: 0 mismatches, hash `04516cba11e18f95` (as at fc79489 here; wave64 gives 66,910).
- **Occupancy grid** (`harness/occupancy_grid_map` out of tree against the README install, `-DCMAKE_PROJECT_INCLUDE` of `enable_language(C)` + `find_package(MPI COMPONENTS C)`, `env/scripts/ogm.sh`): test_utils, costmap_unit_tests, fusion_policy_unit_tests, test_pointcloud_based_method (GPU node) and test_ogm_geometry, `--repeat until-fail:20`: 100 of 100 passed. `test_synchronized_grid_map_fusion_node` (known upstream publish-before-discovery race on a CPU-only node, not gated): 1 of 40 single runs passed (0 of 40 here at fc79489).
- **Node probes** (`harness/node_probes`, run from a copy in `<job>/env/probes/stage1` with `ws_s1` = the README workspace; the copy's `run.sh` calls `/usr/bin/python3` because `python3` is the job venv's 3.11 here): voxel downsample 32x16x8: 4096 of 4096, max centroid error 4.77e-7; 40x25x8: 19,713 for 8,000 voxels, equal to the upstream radix `end_bit` model. Preprocessor 56,582 / 56,586 / 56,582 points (vx 0 / vx 10 / vx 0), `check_p2.py`: vx 0 an ordered subsequence of the transformed input, max error 0 m. Concatenate vs upstream's CPU node: max |GPU-CPU| 0 m stationary, 3.81e-6 m moving, late lidar shifted +0.200 m by both. Noise filter vs CPU node, seeds 3/11/29: 69,382 / 69,054 / 69,187, identical sets; outlier filter: 68,676 / 68,580 / 68,501, identical sets. Ground segmentation node, scenes 7/11/23: exact vs the CPU reference, no duplicates. Container, preprocessor first: both components load, outputs identical to the standalone runs and exact; ground segmentation first: `Failed to find class with the requested plugin name` (registered upstream issue `autoware-gs-component-preloads-preprocessor-components`), ground segmentation still exact. Projective occupancy grid: wall 99, behind and side 50, final grid 13 cells 99 / 144 cells 1 / the rest 50, the same as gfx942's table; the probe's own "free 2.25..5.25 all 1" check reports FAIL because free cells end at 4.75 m with this scene (gfx942 recorded "free cells end at 5.0 m with this scene" on both builds): a probe threshold, not a difference. Every count above equals the gfx942 rework table.
- **Noise filter SIGINT crash** (`p4x_noise_shutdown.py`, recorded, not gated; upstream bug reproduced on an H100): 0 frames: clean exit; after 3 frames: 6 of 7 runs `Segmentation fault` (exit 245), 1 hung and was killed.
- **Non-GPU tests**, README workspace, `colcon test` of the three packages with `-E test_cuda`: 183 results, 0 errors, 0 failures, 64 skipped (cppcheck 2.13 on ament_cppcheck's slow list). With `AMENT_CPPCHECK_ALLOW_SLOW_VERSIONS=1` the relocated cppcheck deb cannot find `std.cfg` (2 errors): the known environment trap, so it stays unset.

### Stage 2 tests

`colcon test --packages-select <14 stage 2 packages + traffic_light_pipeline, euclidean_cluster, bytetrack> --ctest-args -R test_ --timeout 1200`, `HOME=<job>/env`, `-DAUTOWARE_HIP=ON` workspace, no cached programs (`env/scripts/test_s2.sh`, 20 min 18 s):
- First run: 370 results, 2 errors, 2 failures, 2 skipped. The 2 failures/errors are **`test_cnn_classifier` and `test_traffic_light_recognition_node`, both killed by their 600 s test timeout while MIGraphX compiled the MobileNetV2 classifier**. Every other test passed: yolox 10 + 3 + 1 (test_tensorrt_yolox_detector 3/3), lamp recognizer 10 pass + **2 skips** (upstream's `GTEST_SKIP`, model refused at setup, as on gfx942), color 9/9, classifier 14/14, integration 2/2, utils 13/13, fine detector 6/6, centerpoint 9, pointpainting test_pointpainting 4/4 + 11, transfusion 3, calibration 5/5 (test_preprocessing, test_model_inference, test_calibration_status_classifier on sample 102, test_filters, test_ros_utils), simpl 49/49, shape estimation 37/37, euclidean cluster 27/27, diffusion planner 122/122.
- **MIGraphX compile time on gfx1100.** `migraphx-driver compile --onnx traffic_light_classifier_mobilenetv2_batch_1.onnx --gpu --fp16` alone: 14 min 16 s (README build running alongside). The node's batch-6 fp16 program (`build_only:=true`): 881 s. Run directly without ctest's limit, `test_cnn_classifier` passes 10/10 in 871 s and `test_traffic_light_recognition_node` 1/1 in 902 s, nearly all compile. With those programs cached, `colcon test` of the two packages passes in 18 s and 2.5 s, and **stage 2 totals 379 results, 0 errors, 0 failures, 2 skipped**, the same as gfx942 at b2267776. The 600 s limit is fine on gfx942 (the whole suite took 216 s there). Other compiles here: yolox seg16 fp32 about 70 s, calibration 1080x1920 fp16 33 s, TransFusion per shape 65-78 s, CenterPoint fp16 about 35 s. Recorded, not gated: the tests pass; a first run on this GPU needs a longer test timeout or a warm cache.

### Stage 2 nodes on the GPU (`env/probes/stage2`)

Method: each node runs from the `-DAUTOWARE_HIP=ON` workspace with plain ROS inputs, and an `LD_PRELOAD` shim around autoware_tensorrt_common (`env/probes/trt_dump/trt_dump.cpp`, validation tooling only) writes every bound tensor before and after each `enqueueV3` as `.npy`. Offline (job venv, onnxruntime CPU), the dumped inputs are run through CPU ONNX Runtime and compared with the dumped MIGraphX outputs, and the GPU preprocessing that produced the inputs is checked against a numpy model of the kernel. fp32 unless stated (the configs default to fp16).

| node | input | kernels / model checked | result |
|---|---|---|---|
| CenterPoint (`base`, v4.1) | synthetic scene, 71,228 points, 8 cars + 3 pedestrians, at most 30 points per 0.32 m pillar so atomic order cannot change which points a pillar keeps | **generateFeatures (preprocess) and scatterFeatures, first GPU run**; encoder; head | 33,732 pillars, all matched; 9 features within 7.8e-6 of the numpy model; scatter bit-exact (0 cells differ); encoder rel 3.0e-7; six head outputs rel <= 3.5e-4 vs ORT. Same 8 detections on 3 frames, one at each placed car. fp16: encoder rel 1.6e-3, heads <= 0.21 (rot), detections the same 8 with confidence within 0.002. A dropped pillar (33,731, not a multiple of the 4 pillars per block) exercises the early return before `__syncthreads()`: features and scatter exact, no stall. |
| pointpainting (v5.0) | same kind of scene, one camera, a CAR and a PEDESTRIAN ROI; reference = the node's own CPU-painted cloud (`debug_mode:=true`; 2,659 CAR, 752 PEDESTRIAN points) | **pointpainting generateFeatures (12 features incl. paint one-hots) and scatter, first GPU run**; encoder; head | 33,693 pillars matched; 12 features within 9.5e-6; scatter bit-exact; encoder rel 4.0e-7; heads rel <= 7.6e-5. 4 cars detected on both frames. |
| TransFusion (v2.1) | scenes of 6,676 / 6,726 / 9,931 / 14,537 voxels | model | 500 proposals per frame matched one to one with ORT (TopK order differs at 2 near-tied places on 2 frames): max \|d\| cls 6.4e-6, bbox 2.0e-4, dir 2.1e-5. **Per-frame compile observed**: every new voxel count compiled a program (65-78 s each), and two identical clouds produced different voxel counts (6,676 vs 6,726), so a running node compiles on most frames, as `49f57b12f`'s README sentence says. |
| apollo (vls-128) | synthetic 91,809 / 60,520 points | model | rel 1.9e-6 vs ORT on 3 frames; 8 clusters = the 6 cars + 2 pedestrians, every frame. Default environment. |
| yolox (seg16cls multitask, yolox.launch.xml default) | `autoware_tensorrt_yolox/test/test_image.jpg` (1280x827) and a synthetic 1920x1080 frame | **GPU letterbox preprocess** (`resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel`); model | preprocess bit-exact on both images (0 of 2,764,800 values) against a numpy model of the kernel; detections rel 8.5e-5, segmenter 1.9e-5 vs ORT. The node's 14 ROIs equal a numpy decode of ORT's output on the same input: same count, confidences to 3 decimals, corners within 1 px. Default environment. |
| traffic light fine detector (tlr yolox batch 6) | 4 drawn lights, rough ROIs | **multi-scale letterbox preprocess**; model | preprocess bit-exact over all 6 batch entries (3,115,008 values); model rel 3.4e-5; refined ROIs within 1-3 px of the drawn lights on both frames. Default environment. |
| traffic light classifier (CNN, car mobilenetv2 batch 6, fp16 default) | 8 drawn lights | model | all 8 colors correct (confidence >= 0.993); rel 3.8e-4 vs fp32 ORT. Default environment. |
| SIMPL (v0.1) | autoware_test_utils' `lanelet2_map.osm` through `autoware_lanelet2_map_loader` (Local projector), ego odometry, 3 vehicles on map ways, 12 frames | model | 2-4 predicted paths per agent every frame; rel <= 1.6e-5 vs ORT on 4 frames. Default environment. |
| calibration_status_classifier (fp16) | synthetic cloud + image + camera info + TF, manual Trigger | model (preprocess kernels: test_preprocessing above) | both Trigger calls succeed; output rel 1.4e-3 vs fp32 ORT on the node's 1x5x1080x1920 input. Default environment (needs SIGKILL at shutdown). |

Kernels the joint review listed as never run on a GPU: CenterPoint preprocess (generateFeatures) and scatter, and pointpainting's, now run and checked. **Still not run:** frnet's kernels (its models do not parse, so the node never reaches them) and autoware_tensorrt_classifier's GPU preprocess (`preprocessGpu` has no caller; the classifier preprocesses on the CPU).

**Build-only packages** (the READMEs say so), exact failure on this host with `migraphx-driver read --onnx` (MIGraphX 2.19.0, logs `<job>/logs/parse/`): frnet_ot128 and frnet_qt128 `ScatterND: incorrect update shape. Update dimensions must match indices and data.`; diffusion_planner `reshape: Wrong number of elements for reshape: reshape has 0 elements whereas the input has 1284`, decoder `... has 1 elements whereas the input has 26001`, turn indicator `DOT: inner dimensions are not compatible: {1, 256} x {272, 5}`, encoder parses (rc 0); StreamPETR's head output `post_memory_timestamp` is DOUBLE (onnx), which the MIGraphX autoware_tensorrt_common cannot bind (the node's failure was measured on gfx942 by review 3; not rerun here). `yolox-tiny.onnx` (README sample): `Unknown operator: EfficientNMS_TRT`. Shape estimation: `pointnet.onnx` still HTTP 403 from this host, not run.

### Gates

- CUDA compile: not run here (no nvcc); it passed at 49f57b12 on the gfx950 host (`## CUDA 12.8 + TensorRT 10.8 compile check at 49f57b12`).
- Documentation: every README's ROCm command builds from an empty workspace on gfx1100 (above). The READMEs do not mention `HSA_ENABLE_INTERRUPT`; whether they should depends on the porter's finding.
- `python3 utils/jargon.py --port autoware_universe`: clean. Fork clone `git status --porcelain` empty at 49f57b12. Nothing was pushed to the fork.
- New deferral: `hip-async-handler-stall-after-migraphx` (rocm-bug-report). Its summary names CenterPoint and TransFusion; pointpainting was found to stall afterwards (this section).

## Lesson for cuda-to-rocm: modelling a GPU kernel's arithmetic needs the compiler's FMA contraction

When checking a kernel's output against a numpy (or CPU) model bit for bit, mirror more than the explicit `fma()` calls: device compilers contract a multiply into a later add or subtract by default (`-ffp-contract=fast` for HIP; nvcc's `--fmad=true`), even across statements once a helper is inlined. YOLOX's letterbox kernel computes `centroid = scale * (h + 0.5f)` and later `(1 + lroundf(centroid) - centroid) / 2`; the GPU kept the product unrounded inside the fused subtract. A float-faithful model differed by 1 in 8 % of pixels on a 1280x827 image (scale 1/0.75), while a 1920x1080 image (exact scale 2.0) matched exactly and hid it. Modelling the product in double before the subtraction made both bit-exact. Test such a model with a non-power-of-two scale before trusting either verdict. (autoware_universe, gfx1100 validation at 49f57b12.)

## Lesson for moat-porting: a tensor-dump shim around the inference wrapper gives node-level evidence

To compare a ROS node's model and its GPU preprocessing with a CPU reference on the node's own data, preload a small library that defines the wrapper's exported setters and `enqueueV3` (same mangled names), records each bound tensor, and writes them as `.npy` before and after the run (`env/probes/trt_dump` in this job). Traps: (1) composable-node executables `dlopen` the component library locally, so `RTLD_NEXT` and the shim's own undefined references cannot see the real wrapper or `libamdhip64`; resolve every real function with `dlopen("<lib>.so", RTLD_LAZY | RTLD_NOLOAD)` and `dlsym`, and link the shim with `-ldl` only so preloading it into the ros2 CLI loads nothing. (2) The MIGraphX wrapper reports dynamic dimensions as -1; record shapes from `setInputShape`/`setTensor`, and dump a dynamic output's whole allocation (`hipMemGetAddressRange`), trimming it to ONNX Runtime's output size offline. (3) In the probe's `bash -c`, escape `~/` remaps, or bash expands them to `$HOME`. (4) Keep synthetic scenes under the model's voxel or pillar capacity, or the kernel's atomic order picks which pillars survive and outputs vary between identical frames.
## Noise-filter SIGINT fix test on gfx942 (2026-12-10)

Requested by Jeff Daily. Fleet job mi300c-20261210-115759-sigintfix-autoware-universe-gfx942-promp, AMD Instinct MI300X gfx942, HIP_VISIBLE_DEVICES=6 pinned by the dispatcher. Tests the candidate fix for deferral `autoware-cuda-noise-filter-sigint-crash` (cause in "NVIDIA H100 check of `autoware-cuda-noise-filter-sigint-crash`"). No lock taken, no state changed, nothing pushed to the fork; the patch was never committed anywhere.

**Result: control 8 of 30 runs crash at SIGINT shutdown (7 SIGSEGV, 1 heap-corruption abort); patched 0 of 30. GPU output equals the CPU node for all 3 seeds in all 60 runs.** One-sided Fisher exact test for 0/30 vs 8/30: p = 0.0023.

**Patch.** `noise-filter-sigint-fix.patch` from Jeff's plans directory (sha256 `949844dd745d82e2...`): adds `CubExecutor::release_temp_storage()` (resets `temp_storage_`, zeroes `current_temp_storage_bytes_`) and calls it in `~CudaPolarVoxelNoiseFilter()`, followed by `cudaStreamSynchronize(stream_)`, before `cudaMemPoolDestroy(mem_pool_)` and `cudaStreamDestroy(stream_)`. Applied with `patch -p1` to `git archive 49f57b12f` of fork `moat-port`: both hunks apply with offsets only (+2 lines in `cub_executor.hpp`, +3 in `cuda_polar_voxel_noise_filter.cu`), no context adapted. `cub_executor_` is the only pooled member declared after `mem_pool_`/`stream_` (`cuda_polar_voxel_noise_filter.hpp:245-249`; `primary_return_type_dev_` is already freed in the body).

**Builds.** `env/scripts/build_ws.sh --pkgs autoware_cuda_pointcloud_preprocessor <tree> <ws>` (Release, `-DAUTOWARE_HIP=ON`, gfx942, over the autoware_cuda 78e40fa underlay) for `w/src_ctl` (49f57b12f) and `w/src_fix` (49f57b12f + patch), workspaces `w/ws_ctl` and `w/ws_fix` (equal-length paths): rc 0, 61 s and 60 s, each `AUTOWARE_HIP is ON, building autoware_cuda_pointcloud_preprocessor with HIP 7.17.26434`. The destructor's disassembly in `libcuda_pointcloud_preprocessor_lib.so`: control calls `hipMemPoolDestroy` and `hipStreamDestroy` before the member deleter; patched calls the deleter and a third `hipStreamSynchronize` first.

**Probe.** `harness/node_probes/p45_polar.py --filter noise`, unmodified, from a copy of `harness/node_probes` (same scenes, seeds 3/11/29, same shipped parameter file, same RMW profile `rmw_fastrtps_cpp` with `fastdds_shm64.xml`). The only addition is a wrapper (`w/np/rec_p45.py`) that replaces `probelib.kill_all` with the same logic (SIGINT to every node's process group, 8 s grace, then SIGKILL) and records each node's exit status, so the SIGINT timing is the earlier runs'. Driver `w/run_loop.sh 30`: alternates control and patched, 30 each, ROS domains 47/48, `ulimit -c 0`, `timeout 300` around each probe and `timeout 300` around each node. Exit status is the node's `ros2 run` status: 245 = SIGSEGV, 250 = SIGABRT.

| Build | Clean exit (0) | SIGSEGV (245) | Abort / heap corruption (250) | Hang / killed | GPU == CPU, 3 seeds |
|---|---|---|---|---|---|
| 49f57b12f (control) | 22 | 7 (runs 12, 13, 17, 19, 23, 26, 28) | 1 (run 1, `malloc(): unsorted double linked list corrupted`) | 0 | 30/30 |
| 49f57b12f + patch | 30 | 0 | 0 | 0 | 30/30 |

- Every run kept 69,382 / 69,054 / 69,187 points (seeds 3/11/29) with 0 only-GPU and 0 only-CPU points, as in every earlier round.
- Crashing control runs exit within 0.2 s of SIGINT, clean ones within 0.4 s; nothing needed SIGKILL.
- One trial pair before the loop (both clean) is not counted.
- The CPU node (`polar_voxel_noise_filter_node`, upstream, unchanged) exited 2 once in each build (control run 11, patched run 2), with nothing in its log after `signal_handler(SIGINT/SIGTERM)`. It is not the node under test and was 2 on both builds alike.
- Control rate here is 8/30 (27 %), against 3/7 and 5/7 in the earlier ROCm runs and 28 crashes + 2 hangs of 30 on H100. The rate varies, so the comparison was interleaved run by run on one host and GPU.
- No patched run failed, so no gdb backtrace was needed. A ROCm backtrace of a control crash was not taken; the H100 backtrace stands for the cause.

**Environment.** Copied by `cp -al` from job mi300c-20261210-111038-review3-autoware-universe-prompt (val3 was still running): `env/` (`cache`, `logs`, `ros_home`, `etc` byte-copied, `cache/xdg/comgr` dropped), `w/*.sh`, `w/tools`, and that venv's TheRock ROCm 10.2.0 SDK packages into this job's venv. The review3 alias string (`/tmp/awr3` + `x` padding, 80 characters) was replaced byte for byte by a new 80-character alias `/tmp/awsg` + `x` padding, a symlink to this job directory, with `w/tools/relocate.py`: 843 files rewritten into new files, 29 symlinks relinked, 379 `.pyc` deleted; afterwards `grep -rlaF /tmp/awr3` over `env`, `w` and the SDK packages finds nothing. **The next job that copies this env replaces the `/tmp/awsg...` alias string.** The fork clone at `projects/autoware_universe/src` was cloned from review3's and fetched from the fork: `moat-port` = 49f57b12f, clean. Disk: 20 GB free at the start, 17 GB at the end with job val3 still running; the two workspaces and source trees were deleted, and the relocated `env` (mostly hard links) stays in the job directory.

### Question for Jeff

1. **Upstream report of `autoware-cuda-noise-filter-sigint-crash`.** The bug reproduces on CUDA (H100, upstream 6cea1ac) and on ROCm, and the patch removes it on gfx942 (0/30 vs 8/30) without changing output. Options: (a) draft an upstream issue plus a PR carrying this patch for autowarefoundation/autoware_universe (shared CUDA code, no `[ROCm]` prefix), bring the drafts to you, and first run the patched build on H100 with the same probe; (b) record it on the deferral only. Recommended: (a), with the H100 rerun first, because the fix is in shared code and the CUDA crash rate (28/30) is the stronger evidence for the maintainers.

## H100 test of the noise-filter SIGINT fix (2026-12-10)

Patch `noise-filter-sigint-fix.patch` (adds `CubExecutor::release_temp_storage()` and calls it, then syncs the stream, before `cudaMemPoolDestroy` in `~CudaPolarVoxelNoiseFilter()`) applied to upstream 6cea1ac, same method as the 2026-12-09 H100 check (bounded Slurm jobs 68837177, 68837342, 68837440). Patched: 0 segfaults in 150 runs (unpatched 28/30 on 2026-12-09; same-node control in job 1 with the patch reverted 10/10). GPU output equals the CPU node in every run. Remaining non-clean runs (a few `ros2 run` launchers that never reap an already-exited node, and an occasional launcher rc 2) hit the CPU node at the same rate; the zombies' exit status read from /proc was 0 in all 8 cases, so they come from the probe's launch path, not the filter. With the gfx942 result (control 8/30, patched 0/30, a9e6a216) the fix is confirmed on both vendors. Scripts and logs: laptop `agent_space/autoware-nvidia-sigint/fixtest/`.
## Validation 2026-12-10 (validator, linux-gfx942 fleet job mi300c-20261210-114246-val3-autoware-universe-gfx942-prompt; AMD Instinct MI300X gfx942, Device ID 0x74a1, HIP_VISIBLE_DEVICES=3 pinned by the dispatcher; fork `moat-port` at 49f57b12f535f1a3597c9380d529c21407ca487e)

Requested by Jeff Daily: the first validation of stage 2 and of the stage-1 AUTOWARE_HIP rework. **Verdict: validation-failed** (plain, not a content gate). Every build passes, every test suite passes, and every node whose model runs on MIGraphX gives the CPU reference's answer on the GPU. But three nodes as shipped hang forever inside a HIP wait on this ROCm 10.2 stack: `autoware_lidar_centerpoint_node` and `pointpainting_fusion_node` on their first point cloud, every time, and `autoware_lidar_transfusion` intermittently. Each one gives correct output only when `AMD_SERIALIZE_KERNEL=2` is set. A node that cannot process a point cloud as shipped is not a working port, so this goes back to the porter, as a runtime defect that needs a port-side workaround. The ROCm bug report is registered as deferral `hip-legacy-stream-wait-node-hang`. Everything else, stage 1 included, passes, and the details below are the evidence the next round can reuse. The fork clone is clean at the head. Nothing was pushed to the fork.

### For the porter: three CenterPoint-family nodes hang in a HIP wait (deferral `hip-legacy-stream-wait-node-hang`)

- **centerpoint** (base v4.1 model, synthetic 219,659-point scan): hangs on the first message in 5 of 5 runs, with all threads idle and two in `kfd_wait_on_events`. The default environment, `AMD_DIRECT_DISPATCH=0`, `GPU_MAX_HW_QUEUES=1`, `AMD_SERIALIZE_KERNEL=1` and `AMD_SERIALIZE_COPY=3` all hang. `AMD_SERIALIZE_KERNEL=2` and `=3` never hang (3 runs, 6 messages). The last logged calls are in `PostProcessCUDA::generateDetectedBoxes3D_launch` (`lib/postprocess/postprocess_kernel.cu`): `generateBoxes3D_kernel` on the node's `stream_` (a blocking stream from `cudaStreamCreate`), then `thrust::count_if(thrust::device, ...)` launching the rocprim reduce on the legacy null stream. Each null-stream launch that must wait on `stream_` logs `:1:rocvirtual.cpp:875 hsa_amd_signal_async_handler() failed to set the handler!`: 2 per message in hanging runs, 0 in serialized runs.
- **pointpainting** shares `CenterPointTRT::inference/postProcess`. It hangs in 2 of 2 runs without serialization and works with `AMD_SERIALIZE_KERNEL=2`.
- **transfusion** stalls permanently inside a HIP call in 6 of 10 attempts. All 4 runtime compiles with the shipped `voxels_num` opt 30000 stalled; the same compiles with opt 19353 or 30597 passed 4 of 4, and `migraphx-driver` compiles the 19372-voxel shape on its own in 28 s. With `AMD_LOG_LEVEL=3` and a cached program, 2 of 2 runs stalled: the trace runs the preprocess, the whole MIGraphX graph, `generateBoxes3D`, the `count_if` reduce and a `hipMemcpyWithStream`, and then `hipFree` (thrust temporary storage) enters "Host active wait for Signal" and never returns. SIGINT does not stop the stalled process.
- The same runtime signature (the async-handler error, then a wait that never completes) is autoware_cuda's open deferral `hip-async-handler-failure-hipfree-hang`, which was seen there only in a gtest sequence. Here it is reproduced in three real nodes.
- Candidate trigger, not verified: all three nodes build their `CudaBlackboardSubscriber` without a user stream, so `user_stream_` is `cudaStreamLegacy` = `hipStreamLegacy` (`(hipStream_t)1`). cuda_blackboard 2a121244's `compatibleCallback` (`cuda_blackboard_subscriber.cpp:122`; `instanceIdCallback` at :90) then calls `hipStreamWaitEvent(0x1, ready_event, 0)` once per frame. The same file (:137-140) already avoids recording an event on hipStreamLegacy because that "crashes in hipStreamWaitEvent", but it still waits on that stream. MIGraphX then runs on the node's stream, and the null-stream thrust calls and `hipFree` follow. A standalone replay of the stream/thrust/event pattern without MIGraphX or ROS (`harness/stage2_nodes/b_cp_pp/repro/repro.hip`, 5 variants, up to 1000 kernels per iteration) did not hang. So something present only in the node is also needed, probably MIGraphX program execution on `stream_`.
- Workarounds to try, none of them tried here (no fork edits): (a) in cuda_blackboard, wait on a real stream (or skip the wait) when `user_stream_` is the legacy stream; (b) in the consumers, pass a stream to the subscriber; (c) run the postprocess thrust calls on `stream_` (`thrust::cuda::par.on(stream_)`, which the compat headers map to `thrust::hip::par`), or synchronize `stream_` before them. The fix may belong in cuda_blackboard or autoware_cuda rather than in this fork. Whichever repository carries it, rerun the three node runs below without `AMD_SERIALIZE_KERNEL`.
- Not run on CUDA. Upstream's pattern (thrust on the legacy stream after work on a blocking stream) is legal in CUDA and in HIP.

### Environment (hard links, not moved, from job mi300c-20261210-111038-review3-autoware-universe-prompt; nothing shared on the host changed)

- `cp -al` of that job's `env/`, `w/*.sh` and `w/sp_params.yaml`, and of its venv's TheRock ROCm 10.2.0 SDK packages (`_rocm_sdk_core`, `_rocm_sdk_devel`, `_rocm_sdk_libraries`, `rocm_sdk*`, plus clang-format, cpplint and patchelf). `env/cache`, `logs`, `ros_home` and `etc` were byte-copied.
- The source env named the 80-character alias `/tmp/awr3x...x`. A new alias of the same length, `/tmp/awv3` padded with `x` (a symlink to this job directory), replaced it byte for byte with `w/tools/relocate.py`: 1,009 files rewritten into new files (the source job stays untouched), 29 symlinks relinked, 381 `.pyc` deleted. The three copied `w/` scripts that named the source job's real path were rewritten with sed. The copied comgr cache and old build logs were deleted.
- After the copy, `grep -rlaE` for the source alias and every earlier autoware job name over `env`, `w` and the SDK finds only `env/logs/env_report.md`, which names its own job on purpose. No symlink points at another job.
- Re-verified: `hipconfig --version` 7.17.26434-0000000; `migraphx-driver verify --onnx dummy_network.onnx` passes on GPU 3 (`MIGraphX Version: 2.19.0.f0239c9`).
- Underlay clones are `git status` clean at AMD-Ecosystem/autoware_cuda `moat-port` 78e40fa3 and cuda_blackboard `moat-port` 2a121244. Also negotiated eac198b5, autoware_core 15408eb6, managed_transform_buffer 6c9a65b5, tier4_autoware_msgs efa41293, autoware_cmake 9849ad2e and tensorrt_cmake_module c9384302. The 9 in-repo underlay packages (from 07ecd94) are unchanged at 49f57b12 (`git diff --stat` empty for each).
- onnxruntime 1.32.0 was pip-installed into `$FLEET_VENV`. Python steps used `$FLEET_VENV/bin/python -I`. colcon and rclpy used the debs' `/usr/bin/python3`, as in every earlier round.
- `MAX_JOBS` 192 respected. Every GPU run used `ulimit -c 0` and `timeout`. Builds and tests were wrapped with `utils/timeit.sh`.
- Disk: `df -h /` 26 GB free at the start, 17 GB at the lowest (other jobs on the host write too), 21 GB at the end.

### Builds (all rc 0)

- **Release `-DAUTOWARE_HIP=ON`**, empty workspace from `git archive 49f57b12` (`env/scripts/build_ws.sh <src> w/ws_h`: 17 port packages plus autoware_traffic_light_pipeline, autoware_euclidean_cluster and autoware_bytetrack, `-DCMAKE_HIP_ARCHITECTURES=gfx942 "-DCMAKE_PREFIX_PATH=<ROCm SDK>;<MIGraphX prefix>"`): 20 packages in 388 s. The log has 16 `AUTOWARE_HIP is ON, building <pkg> with HIP 7.17.26434 [and MIGraphX]` lines (image_projection_based_fusion prints `pointpainting`; apollo prints none, by design), 0 macro-redefinition warnings and 1,138 warning lines, as at b2267776. The 11 HIP kernel libraries carry `amdgcn-amd-amdhsa--gfx942` code objects only.
- **Each README's command in turn, from an empty workspace** (`w/readme_each.sh`): for each of the 17 packages, `colcon build --packages-up-to <pkg> --cmake-args "-DCMAKE_PREFIX_PATH=<ROCm SDK>;<MIGraphX prefix>" -DCMAKE_HIP_ARCHITECTURES=gfx942`, then the three consumers with the same arguments. The README writes `/opt/rocm` for the ROCm prefix; the job adds the environment-only `--packages-ignore <underlay>`, `-DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF` and `-DPython3_EXECUTABLE=/usr/bin/python3`. There is no option and no build type, and tests are on. All 18 invocations are rc 0, in 1,097 s total. The log has 16 `cuda is/was not found, building ...` lines and 0 `AUTOWARE_HIP is ON`; the caches hold `AUTOWARE_HIP:BOOL=OFF` and an empty `CMAKE_BUILD_TYPE`.

### Tests

- **Stage 2** (`w/test_s2.sh`: `colcon test --packages-select <14 stage-2 packages + 3 consumers> --ctest-args -R test_ --timeout 1200`, `HOME=<env>`, Release workspace): **379 results, 0 errors, 0 failures, 2 skipped** (both in test_cnn_lamp_recognizer, upstream's `GTEST_SKIP`), 215 s. No `*.mxr` existed anywhere under `env` beforehand, so all 6 programs compiled fresh (yolox seg16cls and tl_detector, calibration, the three traffic light classifiers, all `gfx942.fp16`). Among the results: test_tensorrt_yolox_detector 3/3, test_cnn_classifier 10/10, test_pointpainting 4/4, test_simpl 49/49, test_diffusion_planner 122/122, test_traffic_light_recognition_node 1/1.
- **Stage 1 preprocessor gtests:**
  - Release workspace (`colcon test ... --ctest-args -R test_cuda --repeat until-fail:20`): 20 `[  PASSED  ] 20 tests` and 20 `[  PASSED  ] 8 tests`, "100% tests passed".
  - README-form workspace: test_cuda_combine_cloud_handler 8/8 in 20/20 runs, and test_cuda_pointcloud_preprocessor 19/19 in 20/20 runs with `--gtest_filter=-*UndistortionLeavesXyzirctTimeStampsUntouched`. Run alone, that test aborts on upstream's `twist_global_stamp_nsec > pointcloud_stamp_nsec` assert (the build has no `NDEBUG`; deferral `autoware-undistort-test-trips-stamp-assert`, recorded, not gated).
  - `AMD_LOG_LEVEL=3`: `Gfx Major/Minor/Stepping: 9/4/2`, `Device ID: 0x74a1`.
- **Ground segmentation vs the CPU reference, wave64** (`harness/ground_segmentation`, built against the 49f57b12 Release `libcuda_ground_segmentation_lib.so`):
  - `./gs_fixed 20 <seed>` for seeds 7, 11 and 23: 60 of 60 runs give 0 mismatches, 0 missing, and are identical to run 0. Label hashes are `04516cba11e18f95`, `7cd4bb48f4483e7f` and `957f6d786c501316`, identical to every earlier round and to wave32. Seed 7: 150,516 ground, 4,848 non-ground, 7,832 box-filtered.
  - Naive wave64 variant (`gs_naive 3 7`): 66,910 mismatches, all in the 180 odd sectors, hash `53c7d5f9646c3315`, unchanged.
- **Occupancy grid** (upstream tests disabled, #7724; `harness/occupancy_grid_map` built out of tree against the 49f57b12 install, with the harness-only `-DCMAKE_PROJECT_INCLUDE` of `enable_language(C)` + `find_package(MPI COMPONENTS C)`), `ctest --repeat until-fail:20`: "100% tests passed, 0 tests failed out of 6", 570 s. The six are test_utils, costmap_unit_tests, fusion_policy_unit_tests, test_pointcloud_based_method (GPU node), test_synchronized_grid_map_fusion_node and test_ogm_geometry. The fusion-test race (recorded, not gated) did not fire in these 20 repetitions.
- **Non-GPU tests**: `colcon test` of all 20 packages in the README-form workspace with `--ctest-args -E '^test_'`: 1,070 results, 0 errors, 0 failures, 445 skipped. Every skip is cppcheck: Ubuntu's cppcheck 2.13 is on ament_cppcheck's slow list, the environment gap of every round.

### Stage 1 node references (`harness/node_probes`, `run.sh s1 <probe>` against the 49f57b12 Release install; driver `w/run_probes.sh`)

Every result equals the 47cbc73 rework record (same scenes, same counts):
- p1, voxel downsample: the 32x16x8 grid gives 4096 of 4096 voxels, max centroid error 4.77e-7. The 40x25x8 grid gives 19,713 outputs, which equals the upstream radix `end_bit` model (`cuda-voxel-downsample-radix-end-bit`; probe rc 1 by design).
- p2, preprocessor: 56,582 / 56,586 / 56,582 points (vx 0 / vx 10 / vx 0 again). No output point is inside the crop box.
- p3, concatenate vs upstream's CPU node: max |GPU - CPU| 3.81e-6 m. With the right lidar 40 ms late at vx 5, both shift it by +0.200 m.
- p4, polar noise filter vs the CPU node, seeds 3/11/29: identical sets (69,382 / 69,054 / 69,187).
- p5, polar outlier filter vs the CPU node: identical sets (68,676 / 68,580 / 68,501).
- p6, ground-segmentation node on the harness scenes (`gs_fixed dump`): EXACT vs the CPU reference for seeds 7/11/23, no duplicates.
- p7, component container: with the preprocessor loaded first, both nodes are correct and the preprocessor output is identical to p2. With ground segmentation first, the preprocessor fails to load ("Failed to find class with the requested plugin name"), the registered upstream issue `autoware-gs-component-preloads-preprocessor-components`; ground segmentation is still exact.
- p8, occupancy grid projective blind spot: 13 cells at 99, 144 at 1, the rest 50. Wall, behind-wall and side checks pass. Free cells end at 5.0 m with this scene, as recorded at 47cbc73, so the probe's stale "free to 5.25 m" assertion prints FAIL exactly as it did then.
- Noise-filter SIGINT crash (`p4x_noise_shutdown.py --frames 3`, 7 runs): exit 0 in 5, "corrupted double-linked list" (exit 250) in 1, segfault (exit 245) in 1. This is the registered upstream bug `autoware-cuda-noise-filter-sigint-crash` (reproduced on an H100), recorded, not gated.

### Stage 2 nodes end to end (scripts and full write-ups in `harness/stage2_nodes/<group>/SECTION.md`; HF AutowareFoundation models; scratch model directories, so the node runs wrote no `.mxr` under `env`)

| node (model) | reference | fp32 result | fp16 (shipped) | verdict |
|---|---|---|---|---|
| traffic_light_classifier, CNN (mobilenetv2 b6) | numpy replica of `preprocess_opt` + CPU ORT + upstream decode | 36/36 classes, max conf diff 1.8e-7 (synthetic scene + package test image) | 24/24, 2.5e-3 | PASS |
| tensorrt_yolox (seg16cls, yolox.launch.xml default) | numpy replica of the GPU letterbox kernel + CPU ORT + upstream decode/NMS, argmax rule | 14/14 detections x 6 frames, 0 px box diff, score 6.9e-7; mask 0 of 595,200 px differ | 14/14, 0 px, score 3.6e-3; 0.085% px differ (low-margin pixels) | PASS |
| tensorrt_yolox (car_ped_tl_detector b1) | same | 4/4 x 13 frames, 0 px, 2.4e-7 | | PASS |
| traffic_light_fine_detector (tlr yolox b6) | numpy multi-scale letterbox + CPU ORT + decode + detectionMatch | 27 output ROIs, all 0 px | 18 ROIs, 0 px | PASS |
| lidar_centerpoint (base v4.1) | numpy voxelization/features + CPU ORT (both models) + upstream decode, circle NMS, IoU-BEV NMS | 5/5 boxes (4 CAR, 1 TRUCK), position 4e-6 m, size 9e-6 m, yaw 1.3e-5, score 5e-6 | 5/5, 4e-4 m / 3.3e-3 m / 7.5e-4 / 4e-3 | numerics PASS (with `AMD_SERIALIZE_KERNEL=2`); **as shipped FAIL: hangs** |
| pointpainting | the above plus a numpy replica of the ROI painting; the CAR threshold is lowered to 0.27 so one car is detected only if its points are painted | 2/2 boxes including the painting-dependent CAR (absent from the unpainted reference), 3e-6 m, 2.1e-5 m, score 3.7e-6 | 2/2, at fp16 level | numerics PASS (with serialization); **as shipped FAIL: hangs** |
| lidar_transfusion | numpy voxelization + CPU ORT + upstream postprocess and class remapper | same counts and labels over 3 clouds, position 8.5e-5 m, score 6.2e-5 | 1 extra true positive and 1 CAR/TRUCK flip at the remap-area boundary; matched within 0.038 score / 0.077 m | numerics PASS; **FAIL: stalls in 6 of 10 attempts** |
| calibration_status_classifier (package sample_102) | numpy replica of the 3 GPU preprocess kernels + CPU ORT | logits within 0.007 / 0.025 (calibrated / miscalibrated), same decision, projected points equal (86,665 / 86,589) | within 0.003 / 0.032 | PASS |
| simpl_prediction (autoware_test_utils test_map, 12 frames, 5 agents) | CPU ORT on the node's own input tensors (captured with an LD_PRELOAD shim on hipMemcpyAsync) + numpy postprocess | 161/161 paths, conf 6.3e-6, waypoints 1.2e-4 m | 160/161 (the missing one has CPU score 0.1514 against threshold 0.15), conf 5.1e-3 | PASS |
| lidar_apollo_instance_segmentation (vlp-16) | numpy FeatureGenerator + CPU ORT + Python Cluster2D | 5/5 clusters x 3 frames, identical point sets, score 3e-8 | same clusters, 1.5e-4 | PASS |
| lidar_frnet (ot128, qt128) | none | `migraphx_parse_onnx: ... scatternd_op.hpp:101: compute_shape: ScatterND: incorrect update shape`, retried with dynamic lengths 1/64/256, then `Failed to initialize MIGraphX` (`migraphx_common.cpp:597`), exit -6 | | build-only (BLOCKED, per README) |
| camera_streampetr | none | all 3 programs compile, then `Warning: Could not get data type for tensor: post_memory_timestamp`, `Failed to setup pts_head TRT bindings.`, rc 250 after 199 s (DOUBLE output, deferral `autoware-tensorrt-common-migraphx-double-output`) | | build-only (BLOCKED, per README) |
| diffusion_planner (v5.0) | none | the encoder now parses; the process aborts in the MIGraphX compile: `LLVM ERROR: Failed to infer result type(s): "rock.transform"(...) {} : (tensor<64x40960xf32>) -> ( ??? )`, rc 250 after 26 s | | build-only (BLOCKED, per README) |
| shape_estimation | pointnet.onnx unavailable (403, not on Hugging Face) | not run | | not run (per README) |

Notes on the table:
- The yolox seg16cls first fp32 launch compiled its program and then published nothing for 19 minutes until the harness killed it. Its log was empty (block-buffered pipe), so the cause is unknown. Every later launch answered, including three more fresh compiles. This was not reproduced, and is recorded only.
- The diffusion planner's shipped launch file fails before the node starts with `package 'autoware_tensorrt_plugins' not found`, because that package is not built for HIP. The run used the param file with `plugins_path` pointing at a missing file. The earlier records call the failure a parse failure; at this head the encoder parses and rocMLIR aborts while compiling it. The decoder and turn indicator were not reached. The README's "do not parse" sentence is about the models on each of the node's paths, and the model the node reached first fails during compile, not parse. Whether the README wording needs adjusting is for the porter.
- transfusion: upstream's `shufflePoints_kernel` permutes over the whole `cloud_capacity` (2,000,000), so about N^2/capacity points survive. A 24,520-point cloud gives "Too few voxels (300)". The run used capacity N+1 for a deterministic voxel count. This is upstream behavior, not the port's. Per-shape compiles were observed: 37-66 s at setup, 22-30 s for each new voxel count inside the callback, and a reused count answers in under 0.1 s. With the shipped capacity the count changes every frame, as the README's ROCm note says.
- simpl: the node's lane tensors depend on lanelet iteration order (upstream CPU code), so the comparison uses the node's captured inputs. Its offline inference path matches CPU ORT to 7.9e-6 and is bit-identical over 3 runs.

### Kernel coverage (the joint review's "never run on a GPU" list)

- **Classifier preprocess (autoware_tensorrt_classifier): still never run, and unreachable.** `TrtClassifier::doInference` (`tensorrt_classifier.cpp:374-380`) preprocesses on the CPU (`preprocess_opt`). `preprocessGpu` (:265), the only caller of `resize_bilinear_letterbox_nhwc_to_nchw32_batch_gpu`, has no caller, and neither do the classifier's `crop_resize_*` and `multi_scale_resize_*` (`preprocess.cu:521,589`). The only `TrtClassifier` user is `cnn_classifier.cpp:43,68`. No classifier kernel launched (`AMD_LOG_LEVEL=3`).
- **Pointpainting preprocess: ran, and matches the reference.** The `image_projection_based_fusion::generateVoxels_random_kernel`, `generateBaseFeatures_kernel` and `generateFeatures_kernel` kernels ran, plus the shared scatter, decode and circle NMS kernels.
- **CenterPoint preprocess and scatter: ran, and match the reference.** The kernels were `generateSweepPoints_kernel`, `shufflePoints_kernel`, `generateVoxels_random_kernel`, `generateBaseFeatures_kernel`, `generateFeatures_kernel` (the `__syncthreads()` after an early return), `scatterFeatures_kernel`, `generateBoxes3D_kernel` and `circleNMS_Kernel`, plus the thrust/rocprim count_if, copy_if and sort kernels. They also launch in the hanging runs.
- **frnet: still never run.** The constructor dies in the MIGraphX parse before `PreprocessCuda`/`PostprocessCuda` exist. The only HIP calls were `hipSetDeviceFlags`, `hipGetDevice` and `hipGetDevicePropertiesR0600`.
- Also seen running: the yolox `resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel` and `argmax_gpu_kernel`, the fine detector's `multi_scale_resize_bilinear_letterbox_nhwc_to_nchw32_batch_kernel`, the calibration `undistort_image_kernel`, `project_points_kernel` and `dilate_kernel`, and the transfusion preprocess kernels and `generateBoxes3D_kernel`.

### Gates

- CUDA compile: already recorded at this head ("CUDA 12.8 + TensorRT 10.8 compile check at 49f57b12", gfx950: pass), so it was not repeated. This host has no nvcc.
- `python3 utils/jargon.py --port autoware_universe`: clean.
- Documentation: every package has its ROCm README section, and every README command builds from an empty workspace (above).
- Fork clone clean at 49f57b12 (`git status --porcelain` empty).

### Cleanup

The workspaces (`ws_h`, `ws_r`), the exported source tree, the harness builds, the node-probe outputs, the scratch model directories, the `*.mxr` programs compiled by the tests and the `/tmp/awv3...` alias were all deleted at the end. The relocated `env/` stays in the job directory, hard-linked to the review3 job's copy except for the 1,009 rewritten files. A later job copying it replaces the alias string `/tmp/awv3` + `x` padding (80 characters). The stage-2 node scripts and the four write-ups were kept in `harness/stage2_nodes/` (scripts name this job's paths; adjust `J` and the alias when reusing them).

## Investigation 2026-12-10: HIP legacy-stream hang in centerpoint, pointpainting, transfusion

Requested by Jeff Daily: root-cause the hang that failed the gfx942 validation at fork head 49f57b12 (deferral `hip-legacy-stream-wait-node-hang`). Fleet job mi300c-20261210-132309-inv-hang-autoware-universe-prompt, linux-gfx942, AMD Instinct MI300X, HIP_VISIBLE_DEVICES=3 pinned by the dispatcher. No lock taken, no project state changed, nothing pushed to any fork. All changes below were made in scratch copies under the job directory.

### Root cause

The trigger is `hipSetDeviceFlags(hipDeviceScheduleBlockingSync)` in autoware_cuda's MIGraphX TrtCommon constructor (`autoware_tensorrt_common/src/migraphx_common.cpp:577` at 78e40fa3). It mirrors upstream's `cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)` in the TensorRT TrtCommon constructor (`src/tensorrt_common.cpp:52`). The nodes create their stream before they construct TrtCommon, so the call arrives after the device already has live queues. The probe shim recorded this order in centerpoint: `hipStreamCreate` (stream_), then `hipSetDeviceFlags(4)` twice (encoder and head TrtCommon), then cuda_blackboard's two `hipStreamCreateWithFlags(1)`. transfusion has the same order (`transfusion_trt.cpp:42` creates the stream, `:139` constructs TrtCommon). pointpainting uses CenterPointTRT.

On this HIP runtime that call corrupts every queue that already exists. The source is rocm-systems 43fa692e (TheRock 9a27442c, ROCm 10.2.0, HIP 7.17.26434), read through the GitHub API:
- `ihipSetDeviceFlags` (`clr/hipamd/src/hip_device_runtime.cpp:877`) calls `device->SetActiveWait(false)` on the live device. It never returns the `hipErrorSetOnActiveProcess` that `hip_runtime_api.h` documents, and the header calls BlockingSync "a synonym for hipDeviceScheduleYield" on ROCm, which the code does not do.
- Each queue's `HwQueueTracker::Create()` (`clr/rocclr/device/rocm/rocvirtual.cpp` ~:722) made its signal ring with no interrupt, plus 5 interrupt signals in `signal_pool_irq_`, because ActiveWait was true at creation.
- `HwQueueTracker::ActiveSignal` (:816) swaps an interrupt signal into the slot when a command needs a completion callback (a batch head or callback marker, as in a null-stream launch that waits for a blocking stream). It does so only `if ((flags_.interrupt_ != use_irq) && gpu_.dev().ActiveWait())`. After the flip, ActiveWait() is false, so the slot keeps its non-interrupt signal.
- `hsa_amd_signal_async_handler` (ROCr `hsa_ext_amd.cpp`) returns `HSA_STATUS_ERROR_INVALID_SIGNAL` for a non-interrupt signal when interrupt waits are on. CLR logs `rocvirtual.cpp:875 hsa_amd_signal_async_handler() failed to set the handler!`, decrements its counter and goes on. The command is then never marked complete, so the next wait for it never returns: `hipFree` (thrust temporaries), a device sync, or MIGraphX's own allocations in transfusion's compiles.
- rocm-systems develop has the same `ActiveWait()` guard (`rocvirtual.cpp:1320`) and the same `SetActiveWait` calls (`hip_device_runtime.cpp:877-887`). That is from reading the source only; develop was not run.

It is not resource exhaustion. In the minimal reproducer at `AMD_LOG_LEVEL=5`, flags set after the streams: 2 handlers register (before the flip), then the next 2 fail and it hangs. Flags never set, or set before any queue exists: 8 register and 0 fail. In the nodes, the failures are 2 per first message (or 19 to 62 in the runs that get further), with 0 in every fixed run.

The validator's "thrust on the legacy null stream after work on a blocking stream" is the shape that needs the lost callback. cuda_blackboard's `hipStreamWaitEvent(hipStreamLegacy, ...)` is not involved (v3 below). Both shapes are legal CUDA and legal HIP.

### Evidence

Minimal reproducer (`w/repro/min.hip` in the job directory, source below), `hipcc --offload-arch=gfx942 -O2`, `timeout 20`, 10 runs per mode:

| mode | result |
|---|---|
| 0: never call hipSetDeviceFlags | 10/10 complete |
| 1: call it after a blocking stream and the null stream were used | 0/10 complete, 10/10 hang |
| 2: call it before any other HIP call | 10/10 complete |

- The validator's own `repro.hip`, plus the same call after the streams (argument 5: `repro_flags 5 20000 1 40 <0|1|2>`), gives the same 10/0/10. The validator's 5 runs without the call did not hang because that call was the missing ingredient. MIGraphX and ROS are not needed.
- Mode 1 at `AMD_LOG_LEVEL=4`: `hipSetDeviceFlags ( 4 )`, the stream_ kernel, `hipMalloc`, the null-stream `hipLaunchKernel` logs `failed to set the handler!` twice, then `hipFree` logs `Host wait on completion_signal=...` and `Host active wait for Signal ... for 100000 ns` and never returns. That is the transfusion trace from validation.
- gdb at the hang (mode 1; the binary started as gdb's child, ptrace_scope 1): thread 1 is in `std::condition_variable::wait` under `libamdhip64` from `hipFree` in `main`. Threads 2 and 3 are ROCr `Runtime::AsyncEventsLoop` in `hsaKmtWaitOnMultipleEvents_ExtCtx` (one via `Signal::WaitAnyExceptions`). That matches autoware_cuda's recorded gdb of `hip-async-handler-failure-hipfree-hang`.

Nodes at 49f57b12: Release `-DAUTOWARE_HIP=ON` workspace `ws_h` (`env/scripts/build_ws.sh --pkgs "autoware_lidar_centerpoint autoware_image_projection_based_fusion autoware_lidar_transfusion"`, rc 0) over the underlay (autoware_cuda 78e40fa3, cuda_blackboard 2a121244). The validator's harness (`harness/stage2_nodes/b_cp_pp`, `c_tf_apollo_frnet`) was used with paths adapted. centerpoint: fp32, num_past_frames 0, the 219,659-point synthetic scan, 2 messages per run, `AMD_LOG_LEVEL=1`, and "published" means 2 of 2 outputs. Each variant changes one thing. The scratch overlays (`w/var/v*`) are built by `colcon build --packages-select <pkg>` over ws_h with the same CMake arguments, and sourced after ws_h.

| centerpoint variant (single change) | runs | published | hung | handler failures per run | output |
|---|---|---|---|---|---|
| baseline (as shipped) | 10 | 0 | 10 | 2 or 53 | none |
| LD_PRELOAD shim: `hipSetDeviceFlags` is a no-op returning hipSuccess | 10 | 10 | 0 | 0 | 5/5 boxes, identical to the AMD_SERIALIZE_KERNEL=2 run |
| v1: autoware_tensorrt_common with the `hipSetDeviceFlags` line removed | 10 | 10 | 0 | 0 | 5/5 boxes, identical (20/20 outputs) |
| v3: cuda_blackboard waits on `nullptr` instead of `hipStreamLegacy` (both callbacks) | 10 | 0 | 10 | 2 or 53 | none |
| v2: centerpoint built with `-DCMAKE_HIP_FLAGS=-fgpu-default-stream=per-thread` | 10 | 9 | 1 | 62 (1 in the hung run) | WRONG: 0 objects in all 18 outputs |
| v4: postprocess thrust calls on `thrust::hip::par.on(stream)` | 10 | 10 | 0 | 54 to 58 | 5/5 boxes, identical |
| v5: LD_PRELOAD shim: `hipFree(p)` becomes `hipFreeAsync(p, nullptr)` | 10 | 0 | 10 | 2 or 53 | none |

The identical output, from the serialized compile run and every v1/shim/v4 output: CAR 0.764 (-12.00, 2.05), CAR 0.699 (10.13, 3.42), CAR 0.446 (16.14, -4.98), CAR 0.389 (5.99, -12.05), TRUCK 0.357 (-8.15, -5.97). These are the validator's reference-matched boxes.

- v2 publishes empty detections. On the per-thread stream, thrust no longer waits for `generateBoxes3D_kernel` on stream_, so it reads an unfilled buffer, and it still hung once. It is not a fix.
- v4 publishes correct boxes while 54 to 58 callbacks per run are still lost. It only avoids the waits that would expose them, so it is a mask, not a fix.
- pointpainting (`exp_pp.sh`, shipped thresholds, fp32, 2 messages): baseline 0/3 published (146 to 147 clouds sent, 2 handler failures each); v1 overlay 10/10, 0 handler failures. All 20 outputs are TRUCK 0.490 at (-8.148, -5.912), identical to the serialized run and to the validator's record.
- transfusion (`tf_run.sh` with the shipped opt-30000 ML profile, fp32, cloud_capacity 100002, clouds 0 then 1, so each frame compiles a new MIGraphX shape: 19353, then 30597 voxels): baseline 0/2 runs answered any frame (19 handler failures each, killed after 400 s). v1 overlay 4/4 runs answered both frames (4 objects after 29 s, then 5 objects after 23 to 28 s, the reference counts), 0 handler failures. The validator's "all runtime compiles with opt 30000 stall" is the same lost callback; the shape dependence was timing.

### On CUDA

Upstream is correct by CUDA semantics. The CUDA Runtime API reference for cudaSetDeviceFlags: "If the current device has been set and that device has already been initialized, the previous flags are overwritten." It returns cudaSuccess or cudaErrorInvalidValue only, so CUDA applies the call to a live context consistently. Thrust with `thrust::device` on the legacy default stream after kernels on a `cudaStreamCreate` stream is ordered by the legacy-stream implicit synchronization. cuda_blackboard's wait on `cudaStreamLegacy` is legal. Not run on NVIDIA, because the semantics are documented and the HIP reproducer has no CUDA analogue to fail.

Classification: a ROCm runtime bug (CLR: a scheduling-mode change on a live device leaves existing queues unable to register completion callbacks, silently). The port triggers it by copying upstream's call into the HIP backend. It is not a cuda_blackboard defect, not a defect in the node packages, and not an upstream latent bug.

### Recommended fix

In AMD-Ecosystem/autoware_cuda `moat-port` (no upstream PR is open; the stage is review-passed at 78e40fa3, so this is a porter round that moves head_sha): drop the `hipSetDeviceFlags(hipDeviceScheduleBlockingSync)` call from the MIGraphX TrtCommon constructor (`autoware_tensorrt_common/src/migraphx_common.cpp:575-577`). Add a one-line comment saying why: changing the schedule mode after streams exist loses HIP stream callbacks, so HIP keeps its default (active wait with yield). The CUDA backend (`tensorrt_common.cpp`) stays unchanged. This is v1 above: centerpoint 10/10, pointpainting 10/10, transfusion 4/4, with outputs equal to the serialized runs. Nothing changes in cuda_blackboard (its frozen `moat-port` is not needed) or in the autoware_universe node packages.

The cost: HIP host waits spin-yield instead of sleeping on an interrupt, so a waiting thread uses more CPU. That is the default for every other HIP program, and calling BlockingSync before any stream exists is not something a library constructor can guarantee.

Follow-up in this fork: `autoware_cuda_pointcloud_preprocessor` calls `cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)` (mapped to `hipSetDeviceFlags`) first thing in its node constructor (`cuda_pointcloud_preprocessor_node.cpp:142`). That is safe in its own process, which is how every stage-1 run so far was done. It hits this bug if the node is loaded into a component container after another GPU node has already created a stream, as in a combined Autoware perception container. Not reproduced here.

Deferral bookkeeping, for a person: `hip-legacy-stream-wait-node-hang` (autoware_universe) is misnamed, since the legacy-stream wait is not the cause. It and autoware_cuda's `hip-async-handler-failure-hipfree-hang` are one ROCm bug. autoware_cuda's gtest sequence fits too: a test that builds a TrtCommon (setting the flags) after earlier tests created streams.

### Minimal reproducer (draft for ROCm/rocm-systems, not filed)

```cpp
// hipSetDeviceFlags(hipDeviceScheduleBlockingSync) after streams exist, then a legacy null-stream
// launch that has to wait for a blocking stream, then hipFree. Hangs on ROCm 10.2 (HIP 7.17).
// usage: min [mode] [iters]   mode 0: never set the flags; 1: set them after the streams are in
// use; 2: set them before any other HIP call
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CK(x)                                                              \
  do {                                                                     \
    hipError_t e = (x);                                                    \
    if (e != hipSuccess) {                                                 \
      printf("%s failed: %s\n", #x, hipGetErrorString(e));                 \
      exit(1);                                                             \
    }                                                                      \
  } while (0)

__global__ void spin(float * a, int n, int iters)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = a[i];
  for (int k = 0; k < iters; ++k) v = v * 0.999f + 0.001f;
  a[i] = v;
}

int main(int argc, char ** argv)
{
  const int mode = argc > 1 ? atoi(argv[1]) : 1;
  const int iters = argc > 2 ? atoi(argv[2]) : 3;
  if (mode == 2) CK(hipSetDeviceFlags(hipDeviceScheduleBlockingSync));

  hipStream_t stream;
  CK(hipStreamCreate(&stream));  // blocking stream: the null stream synchronizes with it
  const int n = 1 << 22;
  float * a;
  CK(hipMalloc(&a, n * sizeof(float)));
  CK(hipMemsetAsync(a, 0, n * sizeof(float), stream));
  CK(hipMemsetAsync(a, 0, 4, nullptr));
  CK(hipDeviceSynchronize());

  if (mode == 1) CK(hipSetDeviceFlags(hipDeviceScheduleBlockingSync));

  for (int it = 0; it < iters; ++it) {
    spin<<<n / 256, 256, 0, stream>>>(a, n, 20000);
    float * tmp;
    CK(hipMalloc(&tmp, 1 << 20));
    spin<<<1, 64, 0, nullptr>>>(tmp, 64, 1);  // must wait for `stream`
    CK(hipFree(tmp));
    printf("iter %d\n", it);
    fflush(stdout);
  }
  CK(hipDeviceSynchronize());
  printf("done\n");
  return 0;
}
```

Draft issue for ROCm/rocm-systems (labels at creation: `bug`, `project: clr`; nothing similar found by `gh search issues` for "hipSetDeviceFlags hang", "hipDeviceScheduleBlockingSync hang" and "failed to set the handler" in ROCm/rocm-systems, ROCm/clr and ROCm/HIP):

Title: `[CLR] hipSetDeviceFlags(BlockingSync) after stream creation hangs hipFree`

Body:

```
### Problem Description
Calling hipSetDeviceFlags(hipDeviceScheduleBlockingSync) after a stream has been used makes later cross-stream synchronization hang. A null-stream kernel launch that has to wait for a blocking stream logs `rocvirtual.cpp:875 hsa_amd_signal_async_handler() failed to set the handler!` twice, and the next hipFree waits forever ("Host active wait for Signal", main thread in a condition variable under hipFree, both ROCr AsyncEventsLoop threads in hsaKmtWaitOnMultipleEvents). The same program completes when the flags are never set or are set before any other HIP call (10/10 each; 0/10 when set after the streams are in use). CUDA documents cudaSetDeviceFlags on an initialized device as overwriting the flags, and libraries that wrap TensorRT-style setup call it from constructors after the application created its streams, so this hangs real applications (ROS 2 Autoware lidar detection nodes ported to HIP).

Cause, from reading the source: ihipSetDeviceFlags calls device->SetActiveWait(false) on the live device. Queues created earlier hold non-interrupt signals, and HwQueueTracker::ActiveSignal swaps in an interrupt signal for a callback command only while ActiveWait() is true. So the callback goes onto a non-interrupt signal, hsa_amd_signal_async_handler returns HSA_STATUS_ERROR_INVALID_SIGNAL, the failure is only logged, and the command never completes. The header documents hipErrorSetOnActiveProcess, which is never returned, and describes BlockingSync as a synonym for Yield on ROCm, which the implementation does not do.

### Operating System
Ubuntu 24.04 (kernel 6.2.0-25)

### CPU
x86_64

### GPU
AMD Instinct MI300X (gfx942)

### ROCm Version
ROCm 10.2.0 (TheRock 9a27442c, rocm-systems 43fa692e), HIP 7.17.26434

### Steps to Reproduce
(attach the reproducer above as min.hip)

    hipcc --offload-arch=gfx942 -O2 min.hip -o min
    ./min 0 3   # completes
    ./min 2 3   # completes
    AMD_LOG_LEVEL=1 timeout 20 ./min 1 3   # two "failed to set the handler!" lines, then hangs in hipFree

### Additional Information
Expected: either apply the new scheduling mode to existing queues (CUDA's documented behavior) or keep each queue's signal handling consistent with the mode it was created in (for example, do the interrupt-signal swap regardless of the current ActiveWait()), and never silently drop a completion callback.
```

The draft was checked against the reproducer runs above. The OS line is the container's Ubuntu userspace on the host kernel shown; confirm both before filing.

### Environment and cleanup

- `cp -al` of job mi300c-20261210-114246-val3's `env/`, `w/tools` and its venv's TheRock ROCm 10.2.0 SDK, onnxruntime and patchelf packages into this job's directory and `$FLEET_VENV`. Its `w/*.sh` and `sp_params.yaml` were copied as files.
- The alias `/tmp/awv3` + `x` padding (80 characters) was replaced by `/tmp/awi4` + `x` padding with `w/tools/relocate.py` (944 files rewritten as new files, 30 symlinks relinked, 1081 `.pyc` deleted). The copied comgr cache was deleted.
- Re-verified: `hipconfig --version` 7.17.26434-0000000; `migraphx-driver verify --onnx .../dummy_network.onnx` passes on GPU 3 (MIGraphX 2.19.0.f0239c9).
- The underlay clones were not touched. Variants built from copies in `w/var` only.
- The fork source came from a depth-1 fetch of 49f57b12 from AMD-Ecosystem/autoware_universe into `w/fork`, read-only use.
- `ulimit -c 0` and `timeout` around every GPU run. `MAX_JOBS` 192.
- Disk: 19 GB free at the start, 14 GB at the lowest. At the end, the workspaces, variant builds, fork clone, compiled `.mxr` programs, logs, reproducer binaries and the `/tmp/awi4...` alias were deleted. The relocated `env/` stays in the job directory, hard-linked to the earlier jobs' copies except for the rewritten files.

### Questions for Jeff

1. Fix location: remove `hipSetDeviceFlags(hipDeviceScheduleBlockingSync)` from autoware_cuda's MIGraphX TrtCommon constructor in a porter round on autoware_cuda (head moves from 78e40fa3, then review and revalidation), and revalidate autoware_universe at its unchanged head against the new underlay. Recommendation: yes. It is the single change that removed the hang in all three nodes with exact outputs, and cuda_blackboard and the node packages need nothing.
2. The stage-1 preprocessor node's `cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)` (`cuda_pointcloud_preprocessor_node.cpp:142`): skip it on HIP in the same way in this fork, or leave it, since it runs before the node creates any stream in its own process? Recommendation: skip it on HIP in the next autoware_universe porter round, because a shared component container would hit this hang.
3. File the ROCm issue above on ROCm/rocm-systems (labels `bug`, `project: clr`) with the reproducer. Recommendation: yes, as drafted.
4. Deferrals: rule `hip-legacy-stream-wait-node-hang` (autoware_universe) and `hip-async-handler-failure-hipfree-hang` (autoware_cuda) as the same ROCm bug, amend the first one's summary (the legacy-stream wait is not the cause), and record the issue URL on both once filed. Recommendation: yes.

## Ruling 2026-12-10: reading of "each file includes" (Jeff Daily)

The 2026-12-02 ruling's item 2 is read as: every file that had a CUDA include upstream includes its package's compat header directly; files that reach CUDA names only through their own package header (as upstream does) get the compat header the same way. No direct include is added where upstream relied on a transitive one. (Joint review question 2, option a.)

## autoware_cuda PR #14 fix round 4: DOUBLE outputs (2026-12-15, porter agent, linux-gfx942 fleet job mi300c-20261215-105820-fix4-autoware-cuda-pr14-prompt)

Deferral `autoware-tensorrt-common-migraphx-double-output` (found by the 2026-12-10 joint review, finding R1) is fixed in autoware_cuda `moat-fix-14` at 650a9bd482c67c0dbcee0e6e290780fab1f31914 (Jeff Daily, Decision 12 of 2026-12-10, option a): the MIGraphX `TrtCommon` reports a DOUBLE input or output as kFLOAT, as TensorRT's ONNX parser does, and converts between the caller's float buffer and the program's double on the GPU. Evidence is in autoware_cuda's notes, "Porter fix round 4 for PR #14 (DOUBLE outputs)". For this project: StreamPETR's head now sets up through `TrtCommon` (`post_memory_timestamp` kFLOAT, equal to ONNX Runtime's doubles rounded to float); with 49f57b12's `ws_h` over the fixed underlay, the camera_streampetr node's `build_only:=true` run, which stopped at "Failed to setup pts_head TRT bindings" with 42af48a's library (rc 134), succeeds, and a 20-frame synthetic run publishes 15 DetectedObjects (5 start-up frames unsynchronized), no errors; stage 2 tests 379/0/0/2, stage 1 20 of 20, centerpoint 5 of 5 and pointpainting 3 of 3 node runs as before. The deferral is set `done`. Still open here: the README's "the node does not run on ROCm yet" for camera_streampetr and the `library:autoware_camera_streampetr` / `feature:streampetr-fp32-sigmoid-softmax` surface reasons change once this project's underlay moves to that autoware_cuda tip (and autoware_cuda's round 3+4 review and validation pass); the node's detection quality on real images is not measured.

## Porter round (fix 4): preprocessor device flags and StreamPETR (2026-12-16/17, porter agent, linux-gfx942 fleet job mi300c-20261216-165237-fix4-autoware-universe-prompt; AMD Instinct MI300X, HIP_VISIBLE_DEVICES=3 pinned by the dispatcher)

Requested by Jeff Daily: on top of 49f57b12 (`review-passed`; gfx942 and gfx1100 `validation-failed` on the hipSetDeviceFlags hang), (1) skip the stage-1 preprocessor node's `cudaSetDeviceFlags` on HIP (his ruling (a) of 2026-12-10 on the investigation's question 2), (2) make StreamPETR's README and surface say what runs now that autoware_cuda 18726d6 hands DOUBLE tensors back as float, then rebuild and rerun everything against autoware_cuda 18726d6 and cuda_blackboard 2a121244. `set-state ... porting` from `validation-failed` took the lock. Pushed `moat-port` 49f57b12..e8954bc219a4729015b9ccad4cb5ff8d7e458718 (plain push, fork pre-push hook ran), `advance-head` done (`classify 49f57b12 e8954bc2`: `class=mixed arch_independent=False inert=False`), then `delta-ported`.

### Commits (3, `[ROCm]`, titles 65/61/60, AI disclosure in prose, fenced Test Plan, `Signed-off-by: Jeff Daily <jeff.daily@amd.com>`; no amend, rebase or force)

- `7a6c7192b` `[ROCm] Skip setting device flags in the preprocessor node on ROCm`: `cuda_pointcloud_preprocessor_node.cpp:142` now sits in `#if !defined(__HIP_PLATFORM_AMD__)` (the package's existing guard form) with an `#else` comment naming rocm-systems#18141. The compat header's `cudaSetDeviceFlags` and `cudaDeviceScheduleBlockingSync` defines had no other user in the package (`git grep`), so they were dropped in the same commit (orphan cleanup). CUDA path unchanged.
- `4b40b406b` `[ROCm] Keep StreamPETR's head layer norms in FP32 on MIGraphX`: **not in Jeff's list**; found while doing item 2 (below). `pts_head_config.fp16_excluded_ops` goes from `{"sigmoid", "softmax"}` to `{"sigmoid", "softmax", "reduce_mean", "sqdiff", "rsqrt"}`, inside the existing `#ifdef AUTOWARE_TENSORRT_COMMON_MIGRAPHX`, comment extended. See question 1.
- `e8954bc21` `[ROCm] Say what was measured for the StreamPETR node on ROCm`: the README's `## AMD GPUs (ROCm)` paragraph (one line changed).

### Item 1: the preprocessor in a shared component container

New probe `harness/node_probes/p9_container_gpu_first.py`: one `rclcpp_components` container loads `autoware::lidar_centerpoint::LidarCenterPointNode` first (base v4.1 model, fp32, the `b_cp_pp` 219,659-point scan) and `CudaPointcloudPreprocessorNode` second (probe 2's parameters and crop box), then sends two clouds to each, `AMD_LOG_LEVEL=1`, 30 s wait per message. The baseline overlay `ws_base` is the 49f57b12 preprocessor built alone over the same underlay and sourced after `ws_h`.

| preprocessor | runs | centerpoint outputs | preprocessor outputs | `failed to set the handler` per run |
|---|---|---|---|---|
| 49f57b12 (calls hipSetDeviceFlags) | 3 | 0 of 2 in every run | 0 of 2 in every run | 56 |
| 7a6c7192 (call skipped on HIP) | 3 | 2 of 2, the 5 reference boxes (CAR 0.764 (-12.00, 2.05) ... TRUCK 0.357 (-8.15, -5.97)) | 2 of 2, 56,582 / 56,586 points, byte-identical to standalone probe 2 | 0 |

Standalone probe 2 on `ws_h`: 56,582 / 56,586 / 56,582, as every round since 47cbc73. So the reproduced hang is the one the investigation predicted: the preprocessor's flag change after centerpoint's stream existed hangs both nodes.

### Item 2: StreamPETR

**Node runs.** `w/sp/run_node.sh` (`ws_h`, `w/sp_params.yaml` = the package's example param file with the HF model paths, shipped fp16, the package's node config, five camera remaps; `drive.py` publishes 5 synthetic 640x480 noise-over-gradient images + CameraInfo per frame, static camera TFs, a moving map->base_link): `build_only:=true` rc 0 in 200 s, three programs compiled; run with 20 frames: 15 DetectedObjects published (the first frames are unsynchronized, as in autoware_cuda fix round 4), 0 objects (noise images reach no shipped threshold), node rc 0, 0 handler errors. The head binding log: `post_memory_timestamp, [1, 1280, 1], type = FLOAT32`.

**Node-level reference.** A scratch copy of the package (`w/spd`, harness only, never the fork) adds `sp_dump()` to `lib/network/network.cpp`: after a stream sync, every binding of a sub-network is written as `<frame>_<net>_<phase>_<tensor>.bin` plus dtype/iomode/dims, for pos_embed (after enqueue), backbone (after enqueue) and pts_head (inputs after `mem_.step_pre`, outputs after enqueue). `w/spd/cmp_ort.py` runs CPU ONNX Runtime 1.32.0 on each call's own inputs (the three HF AutowareFoundation `camera_streampetr` models, sha256 322c2f42 / 629f1482 / 49b038bd), compares every output, decodes both head outputs with a numpy copy of `generate_boxes3d_kernel`, and compares with the published DetectedObjects (`drive_cap.py` records them); `w/spd/match.py` checks published centers against the decode of the node's own tensors. Params `sp_params_fp{32,16}_003.yaml`: confidence 0.03 for every class (the synthetic scenes give max scores 0.04 to 0.19), IoU NMS off, so every thresholded box is published.

| run (20 frames, 16 inferences) | head vs CPU ORT, worst relative error over frames | published vs node-tensor decode | published vs CPU decode |
|---|---|---|---|
| fp32 | all_cls_scores 6.0e-5, all_bbox_preds 1.7e-4 (2.2e-4 in a 12-frame run), outs_dec 4.9e-5, img_feats 3.9e-6, pos_embed 1.3e-6, post_memory_timestamp 0 (kFLOAT), post_memory_* rows in place >= 1276 of 1280 (nearest row <= 2.0e-4; TopK order of near-tied scores) | 16/16 messages equal (1 mm) | counts 16/16 equal (80 to 233 objects), 2314/2314 matched both ways, centers within 8.0e-5 m, scores 2.6e-6 |
| fp16, shipped list (sigmoid, softmax) | all_cls_scores 0.72, all_bbox_preds 0.40, outs_dec 1.04 | 16/16 | 4545 to 5293 objects vs CPU 90 to 4154: broken |
| fp16, with 4b40b406 | all_cls_scores 0.11, all_bbox_preds 0.26 (frame 0 7.5e-2, later frames mostly 3e-3 to 6e-3) | 16/16 | counts within 0 to 6 (e.g. 100/106, 236/236), 2368/2448 published objects have a same-class CPU box within 0.1 m, 2384/2482 the other way |

The dump hook only syncs and copies; a shipped-library run with the same params gives the same object counts within a few per frame but not identical lists, because the node's inputs come from the wall clock (stamps, TF), as the simpl record found for its node.

**Why the fp16 head was wrong** (`w/fx`: probe = autoware_cuda round 4's `mc` TrtCommon probe plus an `FX_EXCLUDE` environment list for `fp16_excluded_ops`, fed the frame-0 pts_head inputs captured from the fp32 node run; reference CPU ORT fp32; one fresh compile per variant):

| kept in fp32 | all_cls_scores rel | proposals > 0.03 (CPU 143) | same argmax class | head run |
|---|---|---|---|---|
| (fp32 program) | 3.0e-6 | 143 | 1.000 | 17.6 ms |
| sigmoid, softmax (shipped) | 0.715 | 5400 | 0.282 | 8.7 ms |
| + reduce_mean | 0.715 | 5400 | 0.282 | 8.9 ms |
| + rsqrt | 0.715 | 5400 | 0.282 | 8.7 ms |
| + dot | 0.715 | 5400 | 0.282 | 17.8 ms |
| + topk | 0.715 | 5400 | 0.282 | 8.5 ms |
| + sin, cos, log, div, clip | 0.715 | 5400 | 0.282 | 9.1 ms |
| + reduce_mean, sqdiff | 3.5e-3 | 142 | 0.997 | 9.1 ms |
| + reduce_mean, sqdiff, rsqrt (committed) | 3.5e-3 | 142 | 0.997 | 8.8 ms |
| reduce_mean, sqdiff, rsqrt only | 3.5e-3 | 141 | 0.998 | 8.8 ms |

The head has 40 ONNX `LayerNormalization` nodes (opset 18); MIGraphX lowers each to 2 `reduce_mean`, 1 `sqdiff`, 1 `rsqrt` (80/40/40 in `migraphx-driver read`, all from layer norms), and the variance in fp16 is what fails. TensorRT parses `LayerNormalization` into `INormalizationLayer`, whose compute precision defaults to FP32 also in an fp16 engine (TensorRT API documentation; no TensorRT on this host, not run on NVIDIA), so upstream's CUDA path does not see this. The program key carries the list: the first run after the change logged `Program was compiled with a different MIGraphX, GPU, precision or model!` and recompiled; the new key reads `fp16-excluded reduce_mean rsqrt sigmoid softmax sqdiff`. Deferral `migraphx-fp16-layernorm-variance` (rocm-bug-report, MIGraphX) registered for a person's ruling.

**README** (e8954bc2): the three models run on MIGraphX; with FP16, sigmoid, softmax and layer normalization stay in FP32; on an MI300X with synthetic camera images and a 0.03 threshold the node's detections matched CPU ONNX Runtime given the same model inputs (FP32: same detections, centers within 1e-4 m; FP16: 97% (2368/2448) with a same-class detection within 0.1 m); detection quality on recorded camera data not measured.

**surface.json**: `library:autoware_camera_streampetr` and `feature:streampetr-fp32-sigmoid-softmax` moved from owed to covered with the evidence above; `component:cuda_pointcloud_preprocessor_node`, `library:autoware_lidar_centerpoint`, `library:pointpainting_lib` and `library:autoware_lidar_transfusion` gained this round's node evidence.

### Builds and tests at e8954bc2 (`ulimit -c 0`, `timeout` on every GPU run, GPU 3)

- Underlay: the copied `env/aw_ws` holds autoware_cuda 18726d6 (`diff -rq` against a fresh `moat-port` clone: identical; installed by val6's `rebuild_underlay_acu.sh`) and cuda_blackboard 2a121244 (identical to `moat-port`); `git ls-remote` of both forks: `moat-port` 18726d64 and 2a121244.
- **Release `-DAUTOWARE_HIP=ON`** (`env/scripts/build_ws.sh <git archive of the head tree> w/ws_h`; 17 port packages + autoware_traffic_light_pipeline, autoware_euclidean_cluster, autoware_bytetrack): 20 packages, rc 0, 386 s; 16 `AUTOWARE_HIP is ON` lines (as before), 0 macro-redefinition warnings, 1,138 `warning:` lines (as at 49f57b12); the 11 HIP kernel libraries carry `amdgcn-amd-amdhsa--gfx942` only. Built from the commit-1 tree; StreamPETR rebuilt in place after commit 2 (`w/rebuild_pkg.sh`); the head tree differs from the build tree only in the README (`diff -r`).
- **Stage 2** (`w/test_s2.sh`, all `*.mxr` under `env` deleted first, so 6 programs compiled fresh): **379 results, 0 errors, 0 failures, 2 skipped** (test_cnn_lamp_recognizer, upstream's `GTEST_SKIP`), 226 s, 0 handler errors. Per package: yolox 17, traffic_light_classifier 66 (2 skips), fine_detector 7, centerpoint 12, image_projection_based_fusion 19, transfusion 5, calibration 10, simpl 50, shape_estimation 38, diffusion_planner 123, traffic_light_pipeline 2, euclidean_cluster 30. (`colcon test-result --all` over the workspace says 409 because it also counts the 30 stage-1 results.)
- **Stage 1** (`w/test_s1.sh`, `--repeat until-fail:20`): 20 of 20 `[  PASSED  ] 20 tests`, 20 of 20 `[  PASSED  ] 8 tests`, 2/2 ctest.
- **lidar_centerpoint node** (`b_cp_pp/scripts/probe10.sh fix4 10`, base v4.1, fp32, 2 messages per run, `AMD_LOG_LEVEL=1`): **10 of 10 runs publish 2 of 2**, 0 handler errors; all 20 outputs within 4.8e-6 of round 3's reference (`ref_fix3_run1.json`).
- **pointpainting node** (`exp_pp.sh`, shipped thresholds, fp32, N=2, 5 runs): **5 of 5 publish 2 of 2**, each TRUCK 0.490 at (-8.148, -5.912), the investigation's and validation's result; 0 handler errors.
- **lidar_transfusion node** (`c_tf_apollo_frnet/scripts/tf_run.sh`, fp32, shipped `voxels_num` opt 30000, cloud_capacity 100002, clouds 0 then 1, so each run compiles two new shapes at run time; `.mxr` deleted before each run): **4 of 4 runs answer both clouds** (4 objects after 22.3 to 26.9 s, 5 after 22.8 to 27.1 s), 0 handler errors; against `tf_reference.py` (numpy voxelization + CPU ORT + upstream postprocess): same counts and labels in all 8 outputs, xy within 1.1e-3 m (the random shuffle offset; same-input runs are not bit-identical, as recorded).
- Not rerun this round: the README-form build (no CMake change), the non-GPU test sweep, ground segmentation and occupancy grid harnesses and the stage-1 node probes other than p2 (packages unchanged since 49f57b12 apart from the preprocessor node constructor).
- `python3 utils/jargon.py --port autoware_universe`: clean. `utils/prose.py` on the three commit messages and the added README line: clean. `moatlib.py audit-commits autoware_universe`: none of the three flagged (it lists only upstream commits). Fork clone `git status --porcelain` empty.

### Environment (hard links, not moved, from autoware_cuda job mi300c-20261216-093605-val6-autoware-cuda-gfx942-prompt; nothing shared on the host changed)

No autoware_universe job directory was left on this host, so the newest autoware_cuda validation's environment was used (the same `env/` lineage: ROS 2 Jazzy from relocated debs, MIGraphX 2.19.0.f0239c9 built for gfx942, HF models, underlay `aw_ws` already rebuilt at 18726d6). `cp -al` of `env/{autoware_data,bin,deps,models,root,scripts,srcs}`; `env/{cache,logs,ros_home,etc,aw_ws}`, `env.sh` and `w/` byte-copied; TheRock ROCm 10.2.0 SDK packages (`_rocm_sdk_*`, `rocm_sdk*`, device gfx942), onnxruntime 1.32.0 and patchelf hard-linked into `$FLEET_VENV`, their entry scripts copied and the val6 path sed-rewritten. Alias `/tmp/awv6`+x (80 characters) replaced by `/tmp/awf4`+x with `w/tools/relocate.py` over `env`, `w` and the SDK packages (859 files rewritten as new files, 31 symlinks, 1,346 `.pyc` removed); 11 colcon text files in `env/aw_ws/install` naming val6's real path sed-rewritten; copied `.mxr`/`.key`, comgr cache and build logs deleted. Checks: fixed-string grep for all 26 other job directory names over `env`, `w`, the SDK packages and `$FLEET_VENV/bin`: 0 files; every absolute RUNPATH under `env/deps env/aw_ws/install env/bin` points through this job's alias (25 entries) and no symlink points at another job. `hipconfig --version` 7.17.26434-0000000; `rocm-sdk path --root` = this job's venv `_rocm_sdk_devel`; `migraphx-driver verify --onnx dummy_network.onnx --gpu` passes (2.19.0.f0239c9). colcon, rclpy and the ROS probes use the debs' `/usr/bin/python3` via `env.sh` (as every round); MOAT tools and numpy/ONNX Runtime work use `$FLEET_VENV/bin/python`. `MAX_JOBS` 192 (8 colcon workers x `-j24`). Disk: 355 GB free at the start, 333 GB before cleanup.

### What the review must check

- The three commits `49f57b12..e8954bc2` (`git diff --stat`: 4 files): the preprocessor guard and the two dropped compat names (CUDA: the call is unchanged; the compat header is empty with CUDA); the StreamPETR `fp16_excluded_ops` list (MIGraphX-only block); the README sentence against the tables above.
- Commit 2 is outside the requested scope (question 1); its TensorRT sentence ("TensorRT's normalization layer computes in FP32 by default also in an FP16 engine") is from the API documentation, not run here.
- That the p9 container probe exercises the claimed case (centerpoint creates its stream in its constructor before the preprocessor constructor runs; baseline 56 lost callbacks).
- The surface.json moves.

### CUDA-side files for the nvcc check

- `sensing/autoware_cuda_pointcloud_preprocessor/src/cuda_pointcloud_preprocessor/cuda_pointcloud_preprocessor_node.cpp` (the call is now inside `#if !defined(__HIP_PLATFORM_AMD__)`; the CUDA compile should be unchanged)
- `sensing/autoware_cuda_pointcloud_preprocessor/include/autoware/cuda_pointcloud_preprocessor/cuda_runtime_compat.hpp` (HIP-only block; empty with CUDA)
- `perception/autoware_camera_streampetr/lib/network/network.cpp` (change inside `#ifdef AUTOWARE_TENSORRT_COMMON_MIGRAPHX`; CUDA objects should be identical)
- `perception/autoware_camera_streampetr/README.md` (documentation)

### Questions for Jeff (one per item, each with a recommendation)

1. **StreamPETR fp16 layer norms (commit 4b40b406, not in the request).** With autoware_cuda 18726d6 the node runs, and the shipped fp16 head was wrong (0.72 relative, every proposal over 0.03). Options: (a) keep the commit: StreamPETR adds the layer-norm operations to its existing MIGraphX `fp16_excluded_ops`, mirroring upstream's per-network FP32 choice; (b) revert it and instead keep `LayerNormalization` in fp32 for every model inside the MIGraphX `autoware_tensorrt_common` (an autoware_cuda fix round on PR #14, changing other models' fp16 programs, each needing revalidation); (c) revert it and document that the ROCm fp16 head is inaccurate. Recommended: (a), because it is the smallest change that makes the shipped default correct, it touches only the package that showed the defect, and the deferral `migraphx-fp16-layernorm-variance` carries the general fix to MIGraphX.
2. **Deferral `migraphx-fp16-layernorm-variance`** (new, rocm-bug-report on MIGraphX): rule `defer` or `now` (draft a ROCm/AMDMIGraphX issue with the `w/fx` reproducer: the head model, frame-0 inputs and the exclusion table). Recommended: `now`, because any transformer model run through MIGraphX fp16 meets it and TensorRT users will not expect it.

### Cleanup

Deleted at the end: workspaces `w/ws_h`, `w/ws_base`, `w/ws_spd`, the exported trees, the StreamPETR dumps and compiled programs (`w/sp_models`, `w/fx/eng-*`), the centerpoint/pointpainting/transfusion programs, the fresh fork-check clones and the `/tmp/awf4...` alias. The job keeps `env/` (hard-linked to val6's except rewritten files) and the scripts under `w/`; the new probe is committed as `harness/node_probes/p9_container_gpu_first.py`.

## Lesson for cuda-to-rocm: MIGraphX fp16 computes layer-norm variance in fp16, which TensorRT does not

For `no-hip-equivalent.md` (TensorRT -> MIGraphX), next to the `quantize_fp16` operation-list item. A TensorRT engine built with the FP16 flag still computes ONNX `LayerNormalization` in FP32 (`INormalizationLayer` compute precision defaults to FP32), so a CUDA project that ships fp16 as its default and keeps only a few named layers (sigmoid, softmax) in FP32 can be correct on TensorRT and wrong on MIGraphX. MIGraphX lowers each `LayerNormalization` to `reduce_mean`, `sqdiff`, `reduce_mean`, `rsqrt`, and `quantize_fp16` converts all of them. In a transformer detection head with 40 layer norms (StreamPETR, MIGraphX 2.19), the fp16 program's class logits were off by 0.72 of their range and every proposal passed a threshold the fp32 model passes for 3 %. Keeping `reduce_mean` and `sqdiff` (the variance) in fp32 restored it to 3.5e-3 at the same speed; keeping `rsqrt`, `dot`, `topk` or the trigonometric operations did not help. When porting a model that runs in fp16, compare one fp16 run against the fp32 model on the same inputs before trusting it, and check transformer blocks' layer norms first. (autoware_universe, porter round fix 4, linux-gfx942.)
