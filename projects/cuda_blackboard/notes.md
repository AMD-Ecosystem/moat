# cuda_blackboard notes

## Intake screen (2026-11-11, intake agent, windows-gfx1151 host)

Context: Jeff Daily ruled on 2026-11-11 that autoware_universe is taken up at full scope and that its two out-of-repo hard dependencies, autowarefoundation/autoware_cuda and this repository, become their own MOAT projects. This screen is the intake for that ruling. Upstream screened at `main` (clone with `--recurse-submodules` in `agent_space/cuda_blackboard-screen`; there are no submodules and no vendored directories).

### Licence

- `python3 utils/licenses.py check autowarefoundation/cuda_blackboard`: Apache-2.0, tier 1, cleared to contribute.
- Top-level `LICENSE` is the Apache License 2.0 text; `package.xml` says `<license>Apache 2</license>`.
- Per-file: most `src/`, `include/` and `test/` files carry no header at all (7 files carry a `Copyright 2024/2026 TIER IV, Inc.` Apache-2.0 header). Headerless files fall under the top-level LICENSE; nothing carries a different licence.
- `python3 utils/licenses.py scan-nvidia agent_space/cuda_blackboard-screen`: no NVIDIA proprietary licence text.
- Recorded with `set-license-spdx cuda_blackboard Apache-2.0`.

### Duplicate effort

- No upstream PRs, issues or branches matching `hip|rocm|amd|migraphx` (all states). README/docs grep: no AMD mention (the README says it "requires the use of NVIDIA GPUs and CUDA").
- No `AMD-Ecosystem/cuda_blackboard` or `ROCm/cuda_blackboard`. The 15 GitHub forks are TIER IV / Autoware contributors and integrators; none is an AMD port. `gh search repos` for autoware + rocm/migraphx: nothing.
- The autoware_universe screen notes an AMD Silo AI collaboration with the Autoware Foundation (2025-12-16); no code from it is visible on GitHub. Coordination is Jeff's call.

### What it is and the CUDA surface

ROS 2 package (C++17, ament_cmake_auto) implementing REP 2007 type adaptation plus REP 2009 type negotiation so GPU-resident `sensor_msgs` (PointCloud2, Image) pass between nodes in one process without a host round trip. Process-wide singletons: `CudaBlackboard<T>` (ticketed device-buffer dictionary) and `CudaMemPoolContext` (a stream-ordered memory pool). Version 0.5.0, actively maintained (last push 2026-10-27).

- No kernels, no `.cu` files, no CUDA libraries: CUDA runtime API only, through `cuda_runtime_api.h` (10 includes) and `cuda_runtime.h` (2). About 40 distinct runtime symbols: streams (`cudaStreamCreateWithFlags`, `cudaStreamNonBlocking`, `cudaStreamLegacy`, `cudaStreamGetDevice`), events (`cudaEventCreateWithFlags` with `DisableTiming`/`BlockingSync`, `cudaEventRecord`, `cudaStreamWaitEvent` with `cudaEventWaitDefault`), async copies and memset, pinned host memory, and the stream-ordered allocator (`cudaMemPoolCreate`, `cudaMemPoolSetAttribute(ReleaseThreshold)`, `cudaMallocFromPoolAsync`, `cudaFreeAsync`).
- ROCm mapping: every symbol has a direct HIP equivalent; checked in the current TheRock HIP headers: `hipStreamLegacy`, `hipEventWaitDefault`, `hipStreamGetDevice`, `hipMallocFromPoolAsync`, `hipMemPoolAttrReleaseThreshold`, `hipEventBlockingSync` are all present. Shape: Strategy A with a compat header (or shim header), since the sources are host C++ that never reach a device compiler; HIP runtime from host C++ needs only `__HIP_PLATFORM_AMD__` and `hip::host`.
- `cudaStream_t` appears in the public headers (consumers in autoware_universe pass their streams in), so the compat header must be installed with the package and consumers must see the same spelling.
- Build change: `find_package(CUDA)` (legacy FindCUDA) gates the whole library; with no CUDA it prints a warning and builds only the CPU mailbox test. The port needs a HIP branch (`find_package(hip)`) beside it, keeping the CUDA path unchanged.

### Risks

- The stream-ordered memory pool and the legacy-default-stream fallback (`cudaStreamLegacy` vs `nullptr`) are the semantics most likely to differ; HIP's pool release-threshold and legacy-stream behaviour should be checked by the GPU tests, not assumed.
- Event-based cross-stream synchronisation (`cudaStreamWaitEvent`) carries the zero-copy correctness argument; a missing wait shows up as stale data, not a crash.
- Validation needs a ROS 2 (Humble or Jazzy) environment plus `negotiated`/`negotiated_interfaces` (osrf/negotiated, pinned in `build_depends.repos`), `cv_bridge`, `rclcpp_components`. Fleet images do not carry ROS 2, so the validator needs a ROS 2 install or container on each Linux host.
- Optional Agnocast path (`ENABLE_AGNOCAST=1`, `autoware_agnocast_wrapper`) is off by default; out of scope unless the planner says otherwise.

### Build and tests

- Build: `colcon build --packages-up-to cuda_blackboard` in a ROS 2 workspace with `build_depends.repos` imported (`vcs import`).
- Tests (`colcon test`): `test_publish_mailbox` (header-only, CPU); `test_cuda_blackboard_publisher` and `test_cuda_blackboard_async_publisher` need a GPU (skip without one); `test_start_worker_thread` only with Agnocast. The two GPU gtests are the gate.

### Dependencies

- Does NOT depend on autoware_cuda: it carries its own `cuda_unique_ptr.hpp` and `cuda_error.hpp` and links only the CUDA runtime. No `set-deps` recorded.
- Non-CUDA ROS dependencies (`negotiated`, `cv_bridge`, `rclcpp`) are not MOAT projects.
- Consumer: autoware_universe depends on this project (recorded on that project, not here).

### Platform

Linux-only ROS 2 package; ROS 2 Autoware targets Ubuntu. The `windows` gate cannot reasonably be satisfied. Jeff approved a windows waiver for autoware_universe; for this project a waiver is only suggested (`suggest-waiver`), not approved.

### Recommendation

Fork. Small (about 25 source and header files, runtime API only, no kernels), Apache-2.0, no duplicate effort, and a hard dependency of the full-scope autoware_universe ruling. Expected port: compat header plus a HIP branch in CMakeLists.txt; the work is mostly in standing up ROS 2 on the validation hosts.

## Windows waiver (2026-11-11)

Jeff Daily approved the suggested `windows` waiver (Linux-only ROS 2 package), with the same ruling as autoware_universe.

## Planner (2026-11-20, planner agent, linux-gfx950 fleet job; no GPU used, nothing built)

### Decision needed from Jeff before a porter starts

**Question 1: is the optional Agnocast build variant in the validated scope?** Upstream has an off-by-default variant (`ENABLE_AGNOCAST=1`, needing the `agnocast_cie_thread_configurator` and `autoware_agnocast_wrapper` ROS packages) that routes the compatible ROS publisher and the async publisher's worker thread through Agnocast. It has no CUDA of its own, and the HIP port touches nothing in it. Its only test, `test_start_worker_thread`, is CPU-only and needs no Agnocast kernel module, only the two packages at build time. The porter's code changes are the same under either answer; only the validators' work differs.

- **Option A (recommended): covered by construction.** Validate the default build only. Record the Agnocast variant and `test_start_worker_thread` as `scoped_out` with the reason "optional, CPU-only, no HIP-specific code; not built on ROCm validators". Cheapest. The risk is that a ROCm-specific break in that variant goes unseen (unlikely, since no code there changes).
- **Option B: validate it too.** Each Linux validator also builds the Agnocast packages from source (Autoware/TIER IV repositories) and runs `test_start_worker_thread` with `ENABLE_AGNOCAST=1`. More ROS setup per host, for one CPU test.

Until this is ruled, both entries are listed in `surface.json` components but neither `covered` nor `scoped_out`, so the surface gate keeps the question open.

The project is recorded `planned`, so the selector may dispatch a porter before this is ruled. The porter's code is the same under A and B. If Jeff wants the porter to wait anyway, `moatlib.py set-hold cuda_blackboard` parks it.

No other ruling is needed: the port covers the whole package (library, installed headers, both example components, all tests). The windows gate is already waived.

### What was decided and why (details in plan.md)

- Build: pure CMake (ament_cmake_auto) with legacy `find_package(CUDA)`, so Strategy A, host-only. No `.cu` files, no kernels, no CUDA libraries: about 45 runtime-API symbols called from host C++. `set-ext-type cmake` recorded. Upstream analysed at `a4f330e5c228`.
- No `enable_language(HIP)` and no `LANGUAGE HIP`: sources stay CXX and link `hip::host`.
- The installed public headers use CUDA types and inline CUDA calls, so consumers need the mapping. Use a namespaced installed compat header (`include/cuda_blackboard/cuda_runtime_compat.hpp`), not shadow `cuda_runtime.h` headers: a shadow header in an ament-exported include directory would hijack consumers' own `cuda_runtime.h` shims.
- HIP is picked when FindCUDA fails and `find_package(hip CONFIG)` succeeds, so the documented `colcon build` works on ROCm with no flag and CUDA hosts are unchanged. Consumers get `hip` and `__HIP_PLATFORM_AMD__` through `ament_export_dependencies` / `ament_export_definitions`. A throwaway consumer package proves this.
- The `surface.py` census is empty (it scans only `.cu`/`.cuh`). The real surface is added by hand under `added_by: planner` (13 entries).

### Compat-header alias list (for this porter and the autoware_cuda / autoware_universe porters)

Each line is `#ifndef X` / `#define X Y`, using hipify's expansion so another package's compat header defines the same token sequence:

- Types: `cudaStream_t`->`hipStream_t`, `cudaEvent_t`->`hipEvent_t`, `cudaError_t`->`hipError_t`, `cudaMemPool_t`->`hipMemPool_t`, `cudaMemPoolProps`->`hipMemPoolProps`, `cudaMemcpyKind`->`hipMemcpyKind`.
- Constants: `cudaSuccess`, `cudaStreamNonBlocking`, `cudaStreamLegacy`, `cudaEventDisableTiming`, `cudaEventWaitDefault`, `cudaMemPoolAttrReleaseThreshold`, `cudaMemAllocationTypePinned`, `cudaMemLocationTypeDevice`, `cudaMemcpyHostToDevice`, `cudaMemcpyDeviceToHost`, `cudaMemcpyDeviceToDevice` -> the `hip` spelling of each.
- Streams/events: `cudaStreamCreate`, `cudaStreamCreateWithFlags`, `cudaStreamDestroy`, `cudaStreamSynchronize`, `cudaStreamGetDevice`, `cudaStreamWaitEvent`, `cudaEventCreateWithFlags`, `cudaEventRecord`, `cudaEventSynchronize`, `cudaEventDestroy` -> `hip` spelling.
- Memory: `cudaMemPoolCreate`, `cudaMemPoolDestroy`, `cudaMemPoolSetAttribute`, `cudaMallocFromPoolAsync`, `cudaFreeAsync`, `cudaFree`, `cudaMemsetAsync`, `cudaMemcpy`, `cudaMemcpyAsync` -> `hip` spelling; `cudaMallocHost`->`hipHostMalloc` and `cudaFreeHost`->`hipHostFree` (not `hipMallocHost`/`hipFreeHost`; `hipMallocHost` is deprecated in HIP 7.16).
- Errors/device: `cudaGetErrorName`, `cudaGetErrorString`, `cudaGetLastError`, `cudaGetDeviceCount` -> `hip` spelling.

All present in the HIP 7.16 headers (ROCm SDK on the mi355 host), including `hipStreamLegacy` (`((hipStream_t)1)`), `hipEventWaitDefault`, `hipStreamGetDevice`, `hipMemPoolAttrReleaseThreshold`.

### Validation notes for the validator

- The gate is `test_cuda_blackboard_publisher` (2 tests) and `test_cuda_blackboard_async_publisher` (1). A skip means no device was seen, which is a failure here. Repeat 20 times. Non-GPU set: `test_publish_mailbox` (4) plus ament lint against an upstream-tip baseline.
- Upstream gtests miss CudaImage, ROS<->CUDA adaptation, the legacy-stream subscriber and the pool threshold. plan.md (Test plan) gives the example launch, a probe in `agent_space/` and the consumer check that cover them.
- ROS 2 Jazzy: prefer RoboStack under the job directory, since apt into the shared container is a person's call per host. `negotiated` comes from `build_depends.repos`. Pass `-DCMAKE_PREFIX_PATH=$(rocm-sdk path --root)` on pip ROCm SDK hosts (it holds `lib/cmake/hip/hip-config.cmake`).
- Pool release threshold: `CudaMemPoolContext` sets `ReleaseThreshold` before the pool's first allocation, which is exactly the case of the known HIP defect `hip-vmheap-unmap-threshold-lost-or-overtrimmed` (recorded in projects/LichtFeld-Studio/deferred.json; ROCm 10.1 Linux). Expect the pool to retain nothing. It is performance, not correctness: measure it (plan.md probe b), record the numbers here, and do not work around it unless review decides to.
- Confirm the configure log took the HIP branch. A build that only produced `test_publish_mailbox` fell back to CPU-only silently.

## Porter (2026-11-20, porter agent, linux-gfx942 fleet job; AMD Instinct MI300X, HIP_VISIBLE_DEVICES=4 pinned by the dispatcher)

### Open for a person (nothing below was decided by the porter)

1. **Agnocast variant (planner Question 1) is still open.** As instructed, the default build was ported and the variant was not built. In `surface.json`, `feature:agnocast` and `test:test_start_worker_thread` are recorded under `owed` with the reason "awaiting Jeff's ruling", not `scoped_out`. The surface gate needs every component accounted for once the stage is `ported`, and `owed` keeps the question open. If Jeff rules Option A, they move to `scoped_out`; if Option B, validators build the Agnocast packages.
2. **HIP runtime bug: file it upstream?** `hipEventRecord(ev, hipStreamLegacy)` returns success, and the next `hipStreamWaitEvent` on any stream segfaults. Registered as deferred `hip-event-record-stream-legacy-wait-crash` (rocm-bug-report, component clr). Filing on ROCm/rocm-systems is upstream-visible, so it is Jeff's call. The repro is below. The port works around it in its own HIP-guarded commit (9e0fb86), which the reviewer should judge separately from the main port commit.
3. **CUDA compile gate owed.** This host has no CUDA toolkit (no nvcc, no conda). Fetching micromamba for a job-local environment (for RoboStack or a CUDA toolkit) was refused by this session's permission policy, so I did not pursue it. The CUDA path must be compiled with real nvcc (the mi355 host) at 9e0fb86 before the port is presented. By reading the code, on CUDA: the compat header is `#include <cuda_runtime.h>` only; CMake's CUDA branch differs only by the `GPU_RUNTIME_*` variables, set from `CUDA_INCLUDE_DIRS`/`CUDA_LIBRARIES`; the subscriber fix is `#else cudaStreamLegacy`. That reading is not the gate.
4. **`[[nodiscard]]` warnings (reviewer's call, left as is).** HIP declares `hipError_t` return values `[[nodiscard]]` under C++17, so upstream's deliberately unchecked calls warn on ROCm with `-Wunused-result`: 11 sites in `src/cuda_mem_pool_context.cpp` (destructor), `src/cuda_image.cpp:51-52`, `src/cuda_pointcloud2.cpp:98-99`, `src/cuda_blackboard_subscriber_node.cpp:39` and `test/cuda_test_utils.hpp:28`. None are in a public header that consumers compile, and the package does not build with `-Werror`. Silencing them would touch CUDA-path lines (`(void)` casts), so the minimal port leaves them.

### What changed on the fork (`moat-port`, base upstream `a4f330e`)

- `f6ad66d` `[ROCm] Build with HIP on AMD GPUs when CUDA is not found`: new installed `include/cuda_blackboard/cuda_runtime_compat.hpp` (the planner's alias list exactly, `#ifndef`-guarded, `cudaMallocHost`->`hipHostMalloc` and `cudaFreeHost`->`hipHostFree`). It replaces 12 include lines (11 files). CMakeLists.txt gets a `find_package(hip CONFIG QUIET PATHS $ENV{ROCM_PATH} /opt/rocm)` fallback, `GPU_RUNTIME_INCLUDE_DIRS`/`GPU_RUNTIME_LIBRARIES` (the CUDA ones on CUDA, `hip::host` on HIP), plus `cmake/cuda_blackboard-hip-extras.cmake` registered through `${PROJECT_NAME}_CONFIG_EXTRAS` on HIP only. There is also a README paragraph.
- `9e0fb86` `[ROCm] Do not record the consumer event on hipStreamLegacy`: HIP-guarded. `addConsumerDependencyToFreeStream` records on `nullptr` (HIP's legacy default stream) instead of `hipStreamLegacy`.

Departures from plan.md, with the reasons:
- **No `ament_export_dependencies(hip)` / `ament_export_definitions`.** hip-config sets `hip_LIBRARIES` to `hip::host hip::device`, and ament's export-dependencies extras append it to `cuda_blackboard_LIBRARIES`. A consumer then gets `hip::device`'s `--offload-arch=gfx942`, and g++ fails with `unrecognized command-line option '--offload-arch=gfx942'` (seen with the throwaway consumer). The extras file instead runs `find_package(hip CONFIG REQUIRED ...)` and appends only `hip::host`. That target carries the include path and `__HIP_PLATFORM_AMD__` as interface properties, so consumers using ament_cmake_auto or ament_target_dependencies get both.
- **`include_directories(SYSTEM ${CUDA_INCLUDE_DIRS})` became `${GPU_RUNTIME_INCLUDE_DIRS}`.** When FindCUDA fails, it leaves `CUDA_INCLUDE_DIRS` = `CUDA_TOOLKIT_INCLUDE-NOTFOUND`, and CMake's generate step fails with "Found relative path while evaluating include directories".
- **One source fix beyond the include swaps (R1, below).**

### Environment (job-local; nothing shared on the host was modified)

- ROCm: TheRock 10.2.0 wheels in `$FLEET_VENV`: `$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx942]==10.2.0'`, then `rocm-sdk init`. `ROCM_SDK=$($FLEET_VENV/bin/python -m rocm_sdk path --root)`, HIP 7.17.26434. gcc 13.3, CMake 3.31.6, Python 3.11.17 (job venv).
- ROS 2 Jazzy **built from source** in the job directory. There was no ROS or conda on the host, the micromamba download was refused, and apt into the shared container is not allowed.
  - `vcs import --shallow src < ros2.repos` (jazzy branch of ros2/ros2), plus `vision_opencv` (branch `rolling`, cv_bridge 4.x) and `osrf/negotiated@eac198b5`.
  - Python tooling in the job venv: `colcon-common-extensions vcstool empy==3.3.4 lark catkin_pkg pyyaml pytest flake8 pydocstyle`.
  - Missing system libraries were worked around:
    - Boost 1.83 headers and OpenCV 4.6.0 (core, imgproc, imgcodecs, highgui; no GUI or video backends) built into `<job>/deps/prefix`.
    - Fast-DDS submodules `thirdparty/asio` and `thirdparty/tinyxml2` initialised, with `-DTHIRDPARTY_Asio=FORCE -DTHIRDPARTY_TinyXML2=FORCE`.
    - `COLCON_IGNORE` in `eclipse-iceoryx` (it needs `sys/acl.h`) and `-DENABLE_SHM=OFF` for Cyclone DDS.
    - `-DTRACETOOLS_DISABLED=ON` (no lttng-ust).
    - `-DCV_BRIDGE_DISABLE_PYTHON=ON` (no boost-python).
  - Build command:
    ```
    colcon build --merge-install --packages-up-to rclcpp rclcpp_components sensor_msgs std_msgs cv_bridge negotiated negotiated_interfaces launch_ros ros2launch ros2topic ros2run ros2pkg ament_cmake_auto ament_cmake_gtest ament_lint_auto ros_environment rmw_cyclonedds_cpp rmw_implementation rclpy --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DCV_BRIDGE_DISABLE_PYTHON=ON -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DTHIRDPARTY_Asio=FORCE -DTHIRDPARTY_TinyXML2=FORCE -DENABLE_SHM=OFF -DTRACETOOLS_DISABLED=ON
    ```
  - Result: 152 packages, about 15 min. Default RMW (Fast-DDS), `ROS_LOCALHOST_ONLY=1`.
- Every colcon build needs `-DPython3_EXECUTABLE=$FLEET_VENV/bin/python`, or ament's `catkin_pkg` import fails under another Python.

### Build

```
source <ros2_jazzy>/install/setup.bash
colcon build --packages-up-to cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$ROCM_SDK;<job>/deps/prefix" -DPython3_EXECUTABLE=$FLEET_VENV/bin/python
```
rc 0. The configure log shows `-- cuda was not found, building cuda_blackboard with HIP 7.17.26434`; the "cuda was not found. the cuda_blackboard package will not be built." warning does not fire. All three libraries and both GPU tests are built (not CPU-only). The only warnings are the 11 `-Wunused-result` sites above, plus FindCUDA's CMP0146 dev warning (upstream's, also present on the upstream tip).

### Tests (all under `ulimit -c 0`, HIP_VISIBLE_DEVICES=4)

`colcon test --packages-select cuda_blackboard --event-handlers console_direct+ --ctest-args --repeat until-fail:20`, then `colcon test-result --verbose`:
- test_publish_mailbox 4/4, test_cuda_blackboard_publisher 2/2, test_cuda_blackboard_async_publisher 1/1, each 20 times: 60 `[  PASSED  ]` blocks, 0 failed, **0 skipped** ("Summary: 10 tests, 0 errors, 0 failures, 0 skipped"). This was run at the final tree (9e0fb86).
- No ament lint test is registered. package.xml has `ament_lint_auto` but no linter `test_depend`, so ctest lists only the 3 gtests, as on upstream.

Extra checks from plan.md's test plan (scripts in `agent_space/`, not committed):
1. **Example pipeline.** `ros2 launch cuda_blackboard example.launch.py image_path:=in.png` with a generated 64x48 RGB PNG. An rclpy subscriber on `/output_image` got 3/3 messages: `64x48 bgr8 step=192 bytes=9216`, byte-identical to the expected BGR of the input. The subscriber logged "Received message with resolution: 48 x 64".
2. **Probe** (`cbb_probe`, an ament package linked against the installed cuda_blackboard):
   - (c) 1 MiB PointCloud2 ROS->CUDA->ROS round trip through the constructor and both TypeAdapter directions: byte-identical.
   - (a) R1: subscriber built through the deprecated stream-less constructor (`cudaStreamLegacy`). Before 9e0fb86 the first delivered message segfaulted in `hipStreamWaitEvent` from `addConsumerDependencyToFreeStream`; gdb showed `pthread_mutex_lock(mutex=0x1d1)`, i.e. the `(hipStream_t)1` sentinel plus a member offset. After the fix: published 1003, received 1000, 0 data mismatches (each callback copies back on the null stream and compares with the seed-derived payload), and no sticky error.
   - (b) R3: default threshold reads back 1073741824 (1 GiB). Allocating 50 x 4 MiB with `make_unique` gives used 200 MiB / reserved 256 MiB while held. After freeing everything plus `hipStreamSynchronize(free_stream)` and `hipDeviceSynchronize`, reserved is **128 MiB** (the pool keeps one 128 MiB chunk, not the 1 GiB asked for). Mean `make_unique` latency: first 50 = 20.3 us, second 50 = 17.6 us. This run follows (a), which had already used the pool, so the first 50 are warm. With `CUDA_BLACKBOARD_MEM_POOL_RELEASE_THRESHOLD_MB=64` the threshold reads back 67108864, reserved after free is 0 MiB, and mean latency is 110.8 us (first 50, cold process) vs 20.3 us (second 50). This matches the known ROCm behaviour (`hip-vmheap-unmap-threshold-lost-or-overtrimmed`): performance only, with no correctness effect, and the planner said not to work around it.
   - (d) Every probe run exited 0 (no teardown crash, R4).
3. **Consumer check.** A throwaway `ament_cmake_auto` package with `-Wall -Wextra -Wpedantic -Werror` includes `cuda_blackboard/cuda_adaptation.hpp`, calls `make_unique<std::uint8_t[]>(16)` and copies it back. It builds and prints `consumer OK` (the memory reads back zeroed).
   - Runtime note: installed ROS executables carry no RUNPATH, and `libcuda_blackboard.so` NEEDs `libamdhip64.so.7`. With the pip ROCm SDK, `export LD_LIBRARY_PATH=$ROCM_SDK/lib:$LD_LIBRARY_PATH` is needed to run installed binaries (a system ROCm's `lib` is normally on the loader path). The colcon tests run from the build tree and need nothing.

### HIP hipStreamLegacy event repro (for the deferred bug report)

```cpp
#include <hip/hip_runtime_api.h>
#include <cstdio>
int main() {
  hipStream_t s; hipStreamCreateWithFlags(&s, hipStreamNonBlocking);
  hipEvent_t ev; hipEventCreateWithFlags(&ev, hipEventDisableTiming);
  printf("record: %d\n", hipEventRecord(ev, hipStreamLegacy));  // 0 (hipSuccess)
  printf("wait: %d\n", hipStreamWaitEvent(s, ev, 0));           // segfault here
  return 0;
}
```
`g++ -std=c++17 -D__HIP_PLATFORM_AMD__ -isystem $R/include repro.cpp -L$R/lib -lamdhip64`:
- Segfaults with ROCm 10.2 (HIP 7.17.26434) and 10.1 (HIP 7.16.26385) on MI300X.
- The same program recording on `nullptr` or `hipStreamPerThread` runs clean.
- With `hipStreamLegacy` as the *waiting* stream it also runs clean, as do `hipMallocAsync`/`hipMemsetAsync`/`hipFreeAsync`/`hipStreamSynchronize` on `hipStreamLegacy`.

So only an event recorded on the legacy sentinel is broken.

### Lesson for cuda-to-rocm: an event recorded on hipStreamLegacy crashes the next hipStreamWaitEvent

For `faults-memory-streams.md`. `cudaStreamLegacy` maps to `hipStreamLegacy` (`(hipStream_t)1`). In HIP 7.16 and 7.17, `hipEventRecord(ev, hipStreamLegacy)` returns success, but a later `hipStreamWaitEvent(other, ev, 0)` dereferences the sentinel and segfaults. Other APIs accept it as a stream. Code that falls back to "record on the legacy default stream" (a typical pattern for consumers that pass no stream) should record on `nullptr` under HIP instead: the HIP null stream is the blocking legacy default stream unless the code is built for per-thread default streams. Upstream tests that always pass a created stream will not reach this path.

### Lesson for cuda-to-rocm: do not export the `hip` package to plain C++ consumers

For `build-cmake-link.md`. hip-config sets `hip_LIBRARIES` to `hip::host;hip::device`. Any mechanism that forwards a dependency's `_LIBRARIES` to consumers (ament's `ament_export_dependencies(hip)`, or hand-written config files that do the same) hands them `hip::device`. Its `--offload-arch=<gfx>` compile and link flags make g++ fail with `unrecognized command-line option`. A host-only package whose installed headers call the HIP runtime should forward only `hip::host`, for example from a config-extras file that runs `find_package(hip CONFIG REQUIRED)` and appends `hip::host`. That target carries the include directory and `__HIP_PLATFORM_AMD__`.

## Review 2026-11-20 (reviewer agent, linux-gfx950 fleet job; no GPU run needed or made)

Scope: `moat-port` at 9e0fb865cd2e38dcc0db5e0e55497f40fb71f733 against upstream `a4f330e` (`git diff a4f330e...9e0fb86`, 16 files, +198/-18), reviewed with the pr-review skill. Every point below was checked again against the code (and, for the HIP defect, against the CLR source).

### Summary

The port maps the CUDA runtime calls of this host-only ROS 2 package to HIP through an installed `#ifndef`-guarded compat header, adds a `find_package(hip)` fallback to CMake that exports only `hip::host` to consumers, and works around a HIP event-record defect on the legacy stream. Verdict: **review-passed**. No code defect was found, and the CUDA path compiles with real nvcc and is unchanged from upstream (CUDA compile check below). One item has to be settled before an upstream PR, and only a person can settle it: DCO sign-off (first item under "Open for a person").

### Second commit (9e0fb86, the hipStreamLegacy event workaround), judged on its own

- **Root cause confirmed in CLR, not only by the porter's black-box repro.** In ROCm/rocm-systems `develop` (21a48eb, 2026-11-20), `projects/clr/hipamd/src/hip_event.cpp` `hipEventRecord_common` stores the raw handle with `e->SetCaptureStream(stream)`, and for `hipStreamLegacy` that is `(hipStream_t)1`. `hip_stream.cpp` `hipStreamWaitEvent_common` then reads that handle back. `hip::isValid()` returns true for `hipStreamLegacy`, so the handle is cast to `hip::Stream*`, and `eventStream->IsEventCaptured(event)` (the capture check after `hip::getStream`, and the earlier one when the waiting stream is null or legacy) dereferences address 1. That is the `mutex=0x1d1` the porter saw in gdb. `hipEventRecord_common` itself and `checkEventCaptureRestrictions` (used by query and synchronize) test for `hipStreamLegacy`; `hipStreamWaitEvent_common` does not. So only waiting on such an event is broken, which matches the repro. The defect is still present at the current develop tip. Add this to the deferred `hip-event-record-stream-legacy-wait-crash` report if it is filed.
- **The workaround is semantically right.** `hip::getStream()` (`hip_context.cpp:110`) resolves `nullptr` and `hipStreamLegacy` to the same `getNullStream()`, so recording on `nullptr` records on exactly the stream the CUDA path names. The library TU is compiled by g++ without `HIP_API_PER_THREAD_DEFAULT_STREAM`, so `hipEventRecord` (not `_spt`) gets `nullptr` = the legacy null stream whatever the consumer's own build mode is. The change is HIP-guarded, touches one function (`src/cuda_blackboard_subscriber.cpp:137-145`), and leaves the CUDA path byte-identical (confirmed by the CUDA build below). The other uses of `user_stream_` == `hipStreamLegacy` (`cudaStreamWaitEvent(user_stream_, ...)` at :90 and :122, and whatever the consumer enqueues on it) pass the sentinel as the *waiting*/*working* stream, which CLR maps to the null stream correctly. Correct as a separate commit; no change requested.
- Residual limitation (not a finding): a build of this library itself with per-thread default streams would make `nullptr` the per-thread stream, where CUDA's explicit `cudaStreamLegacy` stays legacy. Nothing in the package or its documented build does that.

### `[[nodiscard]]` warning sites (porter left them alone): agree, leave them

- Verified: HIP declares `typedef enum __HIP_NODISCARD hipError_t` with `[[nodiscard]]` under C++17 (`hip_runtime_api.h:277,289`); CUDA's `cudaError_t` is not nodiscard. The porter's count of 11 sites is right: `src/cuda_mem_pool_context.cpp:66,69,72,75,78` (destructor), `src/cuda_image.cpp:51-52` and `src/cuda_pointcloud2.cpp:98-99` (destructors), `src/cuda_blackboard_subscriber_node.cpp:39` (example node `cudaMemcpy`), `test/cuda_test_utils.hpp:28` (`cudaGetLastError()` used to clear the error).
- None is in an installed header that consumers compile: a consumer TU that instantiates `make_unique`, `make_host_unique<T[]>` and `make_host_unique<T>` builds clean with `g++ -std=c++17/-std=c++20 -Wall -Wextra -Wpedantic -Werror` against the HIP 7.16 headers, with the HIP include both `-isystem` and `-I`. The package builds without `-Werror`. The destructor calls are deliberately unchecked (they must not throw) and the `cudaGetLastError()` call exists only to reset state. Silencing them with `(void)` would edit nine CUDA-path lines that are warning-free on CUDA, which is unrelated churn in an upstream PR. The only one that hides a real error is the example node's unchecked `cudaMemcpy`, which is an upstream error-handling choice, not a port issue. Keep the minimal port as it is.

### Checks that found nothing to report

Compat-header coverage (every `cuda*` identifier in `include/`, `src/`, `test/` is mapped; `cudaEventBlockingSync` only appears in comments); `cudaMallocHost` -> `hipHostMalloc` resolves through HIP's C++ template overload (default flags) with the 2-argument CUDA call, and `hipHostMalloc` is not deprecated in HIP 7.16; event lifetime (R2): every `ready_event_` and the pool's wait event are recorded on the singleton pool stream, and the subscriber's event is waited on immediately after it is recorded; the CMake fallback cannot fire when `CUDA_FOUND`; `include_directories(SYSTEM ${GPU_RUNTIME_INCLUDE_DIRS})` with an empty list on HIP is harmless; commit titles (56 and 58 chars, `[ROCm]` on ROCm-specific commits), AI-assistance disclosure, no `Co-Authored-By`, `utils/jargon.py --port cuda_blackboard` clean; both lessons above are accurate against the CLR source and the porter's consumer evidence.

### CUDA compile check (CUDA 12.8, mi355 fleet host, at 9e0fb86)

Toolchain: CUDA 12.8 (`/usr/local/cuda`, nvcc V12.8.93, not on PATH by default), gcc 13.3, CMake 3.31.6, Ubuntu 24.04, Python 3.11.17 (job venv). No GPU is used: this is a compile check.

ROS 2 Jazzy, built from source in the job directory following the porter's recipe. This host has system Boost 1.83 and OpenCV 4.6 dev packages, so the job-local Boost/OpenCV prefix was not needed.

```
$FLEET_VENV/bin/pip install colcon-common-extensions vcstool 'empy==3.3.4' lark catkin_pkg pyyaml pytest flake8 pydocstyle numpy setuptools
curl -sSfL https://raw.githubusercontent.com/ros2/ros2/jazzy/ros2.repos -o ros2.repos
vcs import --shallow --retry 3 src < ros2.repos
git clone -b rolling --depth 1 https://github.com/ros-perception/vision_opencv src/vision_opencv   # cv_bridge 4.1.0, a56ad9a
git clone https://github.com/osrf/negotiated src/negotiated && git -C src/negotiated checkout eac198b55dcd052af5988f0f174902913c5f20e7
touch src/eclipse-iceoryx/COLCON_IGNORE
git -C src/eProsima/Fast-DDS submodule update --init --depth 1 thirdparty/asio thirdparty/tinyxml2
MAKEFLAGS=-j7 colcon build --merge-install --parallel-workers 6 --packages-up-to rclcpp rclcpp_components sensor_msgs std_msgs cv_bridge negotiated negotiated_interfaces ament_cmake_auto ament_cmake_gtest ament_lint_auto ros_environment rmw_implementation --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DCV_BRIDGE_DISABLE_PYTHON=ON -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DTHIRDPARTY_Asio=FORCE -DTHIRDPARTY_TinyXML2=FORCE -DENABLE_SHM=OFF -DTRACETOOLS_DISABLED=ON
```
Result: 138 packages, rc 0.

cuda_blackboard, built twice in separate workspaces with the same command: the fork at 9e0fb86 and, as a baseline, upstream at a4f330e:

```
export PATH=/usr/local/cuda/bin:$FLEET_VENV/bin:$PATH MAKEFLAGS=-j$MAX_JOBS
source <ros2_jazzy>/install/setup.bash
colcon build --event-handlers console_direct+ --packages-select cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DCMAKE_VERBOSE_MAKEFILE=ON
```

Result: **pass, and the CUDA path is unchanged.**
- Configure: `-- Found CUDA: /usr/local/cuda (found version "12.8")`; the HIP status line and the "cuda was not found" warning do not appear. The ROCm 10.1 SDK in the job venv was present on the host and was not picked up, because `CUDA_FOUND` short-circuits the HIP lookup. The only CMake stderr is FindCUDA's CMP0146 dev warning and the gtest_vendor `cmake_minimum_required` deprecation, both identical on the upstream baseline.
- Compile: all 17 translation units (8 library sources, 2 example components and their 2 generated `node_main` files, 3 tests, gtest, gtest_main) compiled with `-isystem /usr/local/cuda/include`, `-Wall -Wextra -Wpedantic`: **0 compiler warnings** (the baseline also has 0). Link: `libcuda_blackboard.so` and the examples and tests link against `/usr/local/cuda/lib64/libcudart_static.a`, rc 0, the same as the baseline.
- Equivalence with upstream: the installed `share/cuda_blackboard/cmake/` directory is byte-identical to the baseline (no hip extras, nothing named hip), the exported dynamic symbol list of `libcuda_blackboard.so` is identical (1973 symbols), and the NEEDED list contains no HIP library. The installed headers differ only by the include swaps and the added `cuda_runtime_compat.hpp`.
- Consumer TU on CUDA: a file that includes the installed `cuda_blackboard/cuda_unique_ptr.hpp` and instantiates `make_unique<std::uint8_t[]>`, `make_host_unique<float[]>` and `make_host_unique<double>` builds with `g++ -std=c++17` and `-std=c++20 -Wall -Wextra -Wpedantic -Werror -isystem /usr/local/cuda/include`, and as a `.cu` with `nvcc -std=c++17 -Xcompiler -Wall,-Wextra,-Werror`: rc 0 for each.

### Open for a person (added by the reviewer; the porter's items 1, 2 and 4 above are unchanged, and item 3 is now answered by the CUDA compile check)

1. **DCO sign-off is required upstream, and the port commits have none.** Upstream PRs run the DCO app as a required-looking check (`DCO` is among the check runs on PR #29's head commit, together with `semantic-pull-request` and `require-label`), and 59 `Signed-off-by` lines appear in the last 20 upstream commits. Neither f6ad66d nor 9e0fb86 carries `Signed-off-by`, so an upstream PR from this branch would fail DCO. A sign-off is the contributor's own certification, so an agent should not add one in Jeff's name. Jeff's call: sign off (re-create the two commits with `Signed-off-by: Jeff Daily <jeff.daily@amd.com>`; the trees stay identical, so recorded validation can be carried over on the same-tree path, but replacing `moat-port` history needs a forced push, which only a person may authorize), or choose another route. The repository has no `.github/dco.yml`, so DCO remediation commits are presumably not enabled (unverified). Not a code finding, so it does not hold up validation, but it blocks publication.
2. **PR title format (for whoever drafts the upstream PR).** Upstream runs `semantic-pull-request`, and its PR titles are conventional commits (`fix(cuda_blackboard_publisher): ...`, `feat(cuda_blackboard): ...`). The upstream PR title needs that form (for example `feat: support AMD GPUs through HIP on ROCm`), not the `[ROCm]` commit title. `require-label` also expects a label, which is the maintainers' to apply.
3. Agnocast variant ruling (porter item 1) and whether to file the HIP defect (porter item 2, now with the CLR root cause above) remain open. This review decides neither.

## Validation 2026-11-20 (validator agent, linux-gfx942 fleet job; AMD Instinct MI300X, HIP_VISIBLE_DEVICES=3 pinned by the dispatcher)

Result: **pass at 9e0fb865cd2e38dcc0db5e0e55497f40fb71f733** (`moat-port`), built in `projects/cuda_blackboard/src`, tree clean. The Agnocast variant was not built and its two `owed` surface entries are unchanged (still Jeff's ruling).

### Environment (job directory only; nothing shared on the host was modified)

- ROCm: TheRock 10.2.0 wheels in `$FLEET_VENV` (`$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx942]==10.2.0'`, `rocm-sdk init`), HIP 7.17.26434. No system ROCm on the host. gcc 13.3, CMake 3.31.6, Python 3.11.17.
- Boost 1.83 headers (`./b2 install --with-headers`) and OpenCV 4.6.0 (`-DBUILD_LIST=core,imgproc,imgcodecs,highgui`, no GUI/video/OpenCL/IPP backends, bundled png/jpeg/zlib/tiff/webp/openjpeg) into `<job>/deps/prefix`.
- ROS 2 Jazzy from source exactly as in the porter's section (same `vcs import`, vision_opencv `rolling` a56ad9a, negotiated eac198b, iceoryx `COLCON_IGNORE`, Fast-DDS asio/tinyxml2 submodules, the same `colcon build --merge-install --packages-up-to ...` command), with `CMAKE_PREFIX_PATH=<job>/deps/prefix`, `MAKEFLAGS=-j6 --parallel-workers 16`: 152 packages, rc 0, 3 min 26 s.
- Run environment: `source <ros2_jazzy>/install/setup.bash`, `LD_LIBRARY_PATH=$ROCM_SDK/lib:<job>/deps/prefix/lib`, `ROS_LOCALHOST_ONLY=1`; every GPU run under `ulimit -c 0`.
## Validation 2026-11-20 (validator agent, linux-gfx1100 fleet job; AMD Radeon Pro W7800 48GB, gfx1100, wave32, HIP_VISIBLE_DEVICES=2 pinned by the dispatcher)

Result: **pass at 9e0fb865cd2e38dcc0db5e0e55497f40fb71f733** (fork clone checked out at that commit, tracked tree clean). The Agnocast variant was not built and its two `surface.json` entries were left as they are (still Jeff's open question). The CUDA compile check is already recorded at this head (Review section), so it was not repeated. `utils/jargon.py --port cuda_blackboard`: clean. The README documents the ROCm build.

### Environment (all job-local; nothing shared on the host was modified)

- ROCm: TheRock 10.2.0 wheels installed into the job venv (they shadow the base env's 10.1 links): `$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx1100]==10.2.0'`, then `rocm-sdk init`. HIP 7.17.26434. `ldd` on the test binaries resolves `libamdhip64.so.7` to the job venv's 10.2 SDK. gcc 13.3, CMake 3.31.6, Python 3.11.17 (job venv).
- ROS 2 Jazzy built from source in `<job>/ros2_jazzy` with the porter's recipe: `vcs import --shallow` of ros2/ros2 `jazzy` `ros2.repos`, `vision_opencv` `rolling` (a56ad9a), `osrf/negotiated@eac198b5`, `COLCON_IGNORE` in `eclipse-iceoryx`, Fast-DDS `thirdparty/asio` and `thirdparty/tinyxml2` submodules, and the same `colcon build --merge-install --packages-up-to ...` command and `--cmake-args` as in the Porter section (`MAKEFLAGS=-j2 --parallel-workers 5`, so the total stays at MAX_JOBS=10). 152 packages, 6 min 33 s, rc 0.
- This host has the system Boost 1.83 headers but no OpenCV, so OpenCV 4.6.0 (core, imgproc, imgcodecs, highgui; no GUI, video, IPP or OpenCL) was built into `<job>/deps/prefix` and that prefix was put on `CMAKE_PREFIX_PATH`.

### Build

```
colcon build --event-handlers console_direct+ --packages-up-to cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$ROCM_SDK;<job>/deps/prefix" -DPython3_EXECUTABLE=$FLEET_VENV/bin/python
```
rc 0, 28.7 s. Configure: `-- cuda was not found, building cuda_blackboard with HIP 7.17.26434`; the "will not be built" warning does not appear. Built `libcuda_blackboard.so`, both example components, `test_publish_mailbox`, `test_cuda_blackboard_publisher`, `test_cuda_blackboard_async_publisher`. `ldd`: the library and the tests resolve `libamdhip64.so.7` from the job venv's `_rocm_sdk_devel/lib`. Warnings: only the 11 known `-Wunused-result` sites.

### Tests

```
colcon test --packages-select cuda_blackboard --event-handlers console_direct+ --ctest-args --repeat until-fail:20
colcon test-result --verbose
```
rc 0. Each of the 3 gtests 20 times: 60 `[  PASSED  ]` blocks, 0 `[  FAILED  ]`, 0 `[  SKIPPED ]`; "100% tests passed, 0 tests failed out of 3", "Summary: 10 tests, 0 errors, 0 failures, 0 skipped". Total test time 32.1 s.

On the GPU, not a fallback:
- `AMD_LOG_LEVEL=3 ./test_cuda_blackboard_publisher`: 2 tests passed; the log reports `Gfx Major/Minor/Stepping: 9/4/2, Device ID: 0x74a1` (MI300X) and real device work, all returning `hipSuccess`: 2 `hipMemPoolCreate`, 6 `hipMallocFromPoolAsync`, 6 `hipMemsetAsync`, 8 `hipMemcpyAsync`, 16 `hipEventRecord`, 10 `hipStreamWaitEvent`, 6 `hipFreeAsync` (log-line counts).
- The probe reports `count=1 name='AMD Instinct MI300X' arch=gfx942:sramecc+:xnack- pciBus=65`; `amd-smi list` puts BDF 0000:65:00.0 at GPU 3, the pinned device. `hipPointerGetAttributes` on a `CudaPointCloud2::data` gives `hipMemoryTypeDevice`.
- The package has no CPU path: the upstream tip (a4f330e) built in the same environment prints "cuda was not found. the cuda_blackboard package will not be built." and produces only `test_publish_mailbox`.

Non-GPU regression check: upstream a4f330e, same environment, `colcon test`: `test_publish_mailbox` 4/4 ("Summary: 5 tests, 0 errors, 0 failures, 0 skipped"). On the port it also passes 4/4 (20 times). No ament lint test is registered on either.

Extra checks from plan.md (throwaway packages in `agent_space/`, not committed; rewritten for this run since the porter's were container-local):
1. **Example pipeline.** `ros2 launch cuda_blackboard example.launch.py image_path:=in.png` with a generated 64x48 RGB PNG; an rclpy subscriber on `/output_image` got 3/3 messages `64x48 bgr8 step=192 bytes=9216`, each byte-identical to the expected BGR of the input. The subscriber component logged "Received message with resolution: 48 x 64".
2. **Probe** (`cbb_probe`, ament package against the installed cuda_blackboard), exit 0, `probe OK (fails=0)`:
   - (c) 1 MiB PointCloud2: constructor and both TypeAdapter directions, byte-identical.
   - (a) R1: subscriber through the deprecated stream-less constructor (`hipStreamLegacy`): published 1003, received 1000, 0 data mismatches, `hipGetLastError` = hipSuccess. (This is the path 9e0fb86 fixes.)
   - (b) R3: default threshold reads back 1073741824. 50 x 4 MiB held: used 200 MiB, reserved 256 MiB; after free + `hipStreamSynchronize(free_stream)` + `hipDeviceSynchronize`: reserved 128 MiB. Mean `make_unique` 15.4 us (first 50, warm after (a)) vs 15.2 us (second 50). With `CUDA_BLACKBOARD_MEM_POOL_RELEASE_THRESHOLD_MB=64` (cold process, pool test only): threshold reads back 67108864, reserved after free 0 MiB, mean 441.3 us (first 50) vs 17.3 us (second 50). Same picture as on the porter's run (known `hip-vmheap-unmap-threshold-lost-or-overtrimmed`, performance only).
   - (d) every probe run exited 0.
3. **Consumer check.** `cbb_consumer` (`ament_cmake_auto`, `-Wall -Wextra -Wpedantic -Werror`, includes `cuda_blackboard/cuda_adaptation.hpp`, `make_unique<std::uint8_t[]>(16)` and copy back): builds, prints `consumer OK`, rc 0.

### Other gates

- CUDA compile gate: already recorded at 9e0fb86 by the review (CUDA 12.8, mi355 host); not repeated.
- `python3 utils/jargon.py --port cuda_blackboard`: clean (needs local `main` and `moat-port` branches in the fork clone).
- Documentation: the README carries the ROCm build paragraph next to the CUDA requirement.
- `git -C projects/cuda_blackboard/src status --porcelain`: empty.
source <job>/ros2_jazzy/install/setup.bash
export ROCM_SDK=$($FLEET_VENV/bin/python -m rocm_sdk path --root) LD_LIBRARY_PATH=$ROCM_SDK/lib:<job>/deps/prefix/lib:$LD_LIBRARY_PATH ROS_LOCALHOST_ONLY=1
MAKEFLAGS=-j$MAX_JOBS colcon build --event-handlers console_direct+ --packages-select cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON "-DCMAKE_PREFIX_PATH=$ROCM_SDK;<job>/deps/prefix" -DPython3_EXECUTABLE=$FLEET_VENV/bin/python
```
rc 0, 24 s. Configure prints `-- cuda was not found, building cuda_blackboard with HIP 7.17.26434`, and the "will not be built" warning does not fire. Built: `libcuda_blackboard.so` (NEEDED `libamdhip64.so.7`), both example component libraries, `test_publish_mailbox`, `test_cuda_blackboard_publisher` and `test_cuda_blackboard_async_publisher`. The only compiler warnings are the 11 known `-Wunused-result` (`hipError_t` nodiscard) sites, plus FindCUDA's CMP0146 dev warning.

### GPU tests (`ulimit -c 0`)

```
colcon test --packages-select cuda_blackboard --event-handlers console_direct+ --ctest-args --repeat until-fail:20
colcon test-result --verbose --test-result-base build/cuda_blackboard
```
- ctest reports `100% tests passed, 0 tests failed out of 3`. Each test ran 20 times: 60 `Passed` ctest lines and 60 gtest `[  PASSED  ]` blocks (20 x 4 test_publish_mailbox, 20 x 2 test_cuda_blackboard_publisher, 20 x 1 test_cuda_blackboard_async_publisher), with **0 skipped** and 0 failed. test-result: `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`.
- **The tests ran on the GPU, not on a fallback.** The package has no CPU path for these tests: without a device, the fixture skips them, and here none was skipped. `AMD_LOG_LEVEL=3 ./test_cuda_blackboard_publisher` (2/2 PASSED) shows `Enumerated GPU agents = 1` and `Gfx Major/Minor/Stepping: 11/0/0, Device ID: 0x7449`, with 3 `hipMallocFromPoolAsync`, 3 `hipMemsetAsync`, 4 `hipMemcpyAsync` (host to device, into device pool addresses), 3 `hipFreeAsync`, 8 `hipEventRecord` and 5 `hipStreamWaitEvent`. That is 62 calls returning `hipSuccess` and no call returning an error.
- Non-GPU baseline: upstream `a4f330e` built in the same environment builds only `test_publish_mailbox`, because CUDA is not found. It passes 20/20, with 0 failures. The port passes it 20/20 too, so there is no regression. No ament lint test is registered, on the port or upstream.

### Extra checks from plan.md's test plan (scripts in `agent_space/`, not committed)

1. **Example pipeline:** `ros2 launch cuda_blackboard example.launch.py image_path:=in.png` with a generated 64x48 RGB PNG. An rclpy subscriber on `/output_image` got 3 of 3 messages, each `64x48 bgr8 step=192 bytes=9216` and byte-identical to the expected BGR of the input. The subscriber node logged `Received message with resolution: 48 x 64` 4 times, and the launch log shows no errors.
2. **Probe** (`cbb_probe`, an ament package linked against the installed cuda_blackboard, built with `-Wall -Wextra -Wpedantic -Werror`). It prints `device: count=1 name='AMD Radeon Pro W7800 48GB' arch=gfx1100 warpSize=32`.
   - (c) 1 MiB PointCloud2 ROS -> CUDA -> ROS, through both the constructor and the TypeAdapter: byte-identical both ways. `hipPointerGetAttributes` reports the payload as device memory.
   - (a) Subscriber through the deprecated stream-less constructor (`cudaStreamLegacy`, the path the 9e0fb86 workaround covers): 1004 published, 1001 received after negotiation. Each payload is 64 KiB and seed-patterned. The callback copies it back with `hipMemcpy` on the null stream and compares it: 0 mismatches, every payload a device pointer, and `hipGetLastError` = hipSuccess at the end. The same run with a created non-blocking user stream (`hipMemcpyAsync` + `hipStreamSynchronize` in the callback): 1004/1001, 0 mismatches, hipSuccess.
   - (b) Pool, cold process, default threshold: reads back 1073741824. 50 x 4 MiB held = used 200 MiB / reserved 256 MiB. After freeing everything plus a sync of `free_stream` and the device, reserved is 128 MiB. Second round: reserved 256 MiB after free. Mean `make_unique` was 247.3 us for the first 50 (cold) and 32.0 us for the second 50. With `CUDA_BLACKBOARD_MEM_POOL_RELEASE_THRESHOLD_MB=64` it reads back 67108864, reserved after free is 0 MiB in both rounds, and the means are 259.7 us and 34.9 us. In the warm run inside the full probe, the default threshold gave 256 then 128 MiB reserved after free, and 78.3 / 35.5 us. So the pool keeps one or two 128 MiB chunks rather than up to 1 GiB, the same performance-only behaviour the porter measured on gfx942 (`hip-vmheap-unmap-threshold-lost-or-overtrimmed`). Correctness is unaffected.
   - (d) Every probe run exited 0 (no teardown crash).
3. **Consumer check:** a consumer TU that includes `cuda_blackboard/cuda_adaptation.hpp`, calls `make_unique<std::uint8_t[]>(16)` and copies it back builds with `-Werror` and prints `consumer OK`. As on any ROCm install outside `/opt/rocm`, the consumer configure needs the ROCm prefix on `CMAKE_PREFIX_PATH`, because the installed hip extras run `find_package(hip CONFIG REQUIRED PATHS $ENV{ROCM_PATH} /opt/rocm)`. The README's prefix note covers that case. Exporting `ROCM_PATH` would also work.

## Ruling on the planner's Question 1 (Jeff Daily, 2026-11-23)

**A, default build only.** The optional `ENABLE_AGNOCAST` variant is scoped out because it has no GPU code. `feature:agnocast` and `test:test_start_worker_thread` moved from `owed` to `scoped_out` in surface.json. (Jeff gave the same ruling for autoware_universe's Agnocast variant.)

## Ruling on DCO sign-off (Jeff Daily, 2026-11-25)

**Option (a).** After the upstream-merge round below passes review and validation, the port is squashed at PR prep into one commit that carries `Signed-off-by: Jeff Daily <jeff.daily@amd.com>`. Its tree must be identical to the validated head, and it is carried with `squash-carry-forward`. Jeff authorizes that one forced update of `moat-port`, since no upstream PR is open. The 2026-11-25 merge job does not squash and does not force-push: it only prepares the message (draft under "Squashed commit message (draft)" below) and records. This answers the reviewer's open item 1 of 2026-11-20.

## Porter 2026-11-25: merge upstream main (linux-gfx942 fleet job; AMD Instinct MI300X in CPX mode, HIP_VISIBLE_DEVICES=8 pinned by the dispatcher)

Upstream `main` moved past the port's base `a4f330e` with five commits of 2026-11-24, up to `e4e1206e30e8f119a833ac8b8d33bc04cfd58e5f`: #33 (sync codecov.yaml), #18 (sync files), #20 (pre-commit quarterly autoupdate), #34 (cppcheck-weekly renamed to cppcheck, sync `.cppcheck_macros.cfg`), #35 (sync files).

### Fork commits (`moat-port`, plain push 9e0fb86..b76dacb, no rebase, amend or force)

- `94e27aa` `Merge upstream main into the HIP port`: `git merge --no-ff upstream/main`, **no conflicts**. Checked: `git diff upstream/main 94e27aa` is exactly `git diff a4f330e 9e0fb86` (the port delta, unchanged; diffed after removing `index` lines and hunk offsets).
- `b76dacb` `lint` (message only, per the lint rule): clang-format include re-ordering in 9 files, +8/-13, include lines only.

### Upstream changes checked against the port

- 17 upstream files changed. 16 are CI/config only (`.github/`, `.pre-commit-config*.yaml`, `.prettierignore`, `codecov.yaml`, `.cppcheck_macros.cfg`). The `.cppcheck_macros.cfg` defines only Autoware agnocast-wrapper macros for cppcheck, so nothing in it concerns HIP.
- The only source change is `include/cuda_blackboard/cuda_unique_ptr.hpp`, the file the freshness check flagged: clang-format v23 reflows the `CUDA_BLACKBOARD_CHECK_CUDA_ERROR(::cudaMallocFromPoolAsync(...))` call (layout only, same tokens). The port touches this file only at the include block (lines 23-26), so git merged both without conflict.
- **No new CUDA runtime API calls.** Upstream added no new `cuda*` identifier, so the compat header needs no new mapping.

### Pre-commit (upstream's updated `.pre-commit-config.yaml`, run locally)

- `pre-commit run --files <the 16 files the port adds or modifies>` at the merge: **clang-format (v23.1.2) failed** on the port's swapped include lines. It re-sorts `#include "cuda_blackboard/cuda_runtime_compat.hpp"` into the quoted-include group, because the port replaced the angle-bracket `<cuda_runtime*.h>` lines in place. All other hooks passed.
- **This failure was already present at 9e0fb86, so the autoupdate did not introduce it.** clang-format 19.1.5 (the pre-update hook version, pip `clang-format==19.1.5`) re-sorts the same include lines in the same 9 files. The 2026-11-20 review missed it. The hook requires the fix either way, hence the `lint` commit.
- markdownlint-cli v0.49.1 crashes under the host's node v16 (`SyntaxError: Invalid regular expression flags` on a `/v` regex). That is an environment failure, not a lint result. With node 22.11.0 (official tarball, job directory) it passes.
- At b76dacb, `pre-commit run --all-files` passes every hook (check-json/xml/yaml, markdownlint, prettier, yamllint, flake8-ros, sort-package-xml, fix-include-guard, isort, black, clang-format, cpplint). Commands: `PRE_COMMIT_HOME=<job>/precommit-cache PATH=<node22>/bin:$FLEET_VENV/bin:$PATH pre-commit run --all-files`. The optional config (markdown-link-check) was not run.

### Environment (job directory only; nothing shared on the host was modified)

- ROCm: TheRock 10.2.0 wheels installed into the job venv, shadowing the base env's 10.1 links: `$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx942]==10.2.0'`, then `rocm-sdk init`. `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`, HIP 7.17.26434 (`amdclang++` there is AMD clang 24.0.0git, but the build does not use it).
- **Compiler the build actually invokes: `/usr/bin/c++` = GNU g++ 13.3.0** (`CMAKE_CXX_COMPILER:FILEPATH=/usr/bin/c++` -> `x86_64-linux-gnu-g++-13`) for every translation unit, with `-D__HIP_PLATFORM_AMD__=1` and the SDK include dir from `hip::host`. Configure prints `HIP: Using hipcc from relative path: .../_rocm_sdk_devel/bin/hipcc`. That is hip-config locating hipcc, and hipcc is never invoked (no device code). `libcuda_blackboard.so` NEEDs `libamdhip64.so.7`, which resolves to the job venv's 10.2 SDK.
- cmake 3.31.6, Python 3.11.17 (job venv), Ubuntu 24.04.
- Boost 1.83.0 headers (`./b2 install --with-headers`) and OpenCV 4.6.0 (`-DBUILD_LIST=core,imgproc,imgcodecs,highgui`, no GTK/Qt/FFmpeg/GStreamer/V4L/OpenCL/IPP, bundled png/jpeg/zlib/tiff/webp/openjpeg) built into `<job>/deps/prefix`. This host has neither.
- ROS 2 Jazzy from source in `<job>/ros2_jazzy`, the earlier recipe (ros2/ros2 `jazzy` `ros2.repos` with `vcs import --shallow`, `osrf/negotiated@eac198b5`, `COLCON_IGNORE` in `eclipse-iceoryx`, Fast-DDS `thirdparty/asio`+`tinyxml2` submodules, same `colcon build --merge-install --packages-up-to ...` command and `--cmake-args`, `MAKEFLAGS=-j6 --parallel-workers 16`): 152 packages, rc 0.
  - **vision_opencv must be pinned to `a56ad9a`.** `rolling` has moved on (tip `b4caad4` on 2026-11-25), and its cv_bridge now uses `std::endian` (C++20) and `sensor_msgs::image_encodings::NV12`, which Jazzy's sensor_msgs lacks, so it fails to build. Use `git clone -b rolling https://github.com/ros-perception/vision_opencv && git -C vision_opencv checkout a56ad9a`, not a shallow clone of the tip.
- Run environment: `source <job>/ros2_jazzy/install/setup.bash`, `LD_LIBRARY_PATH=$ROCM_SDK/lib:<job>/deps/prefix/lib`, `ROS_LOCALHOST_ONLY=1`, `MAKEFLAGS=-j$MAX_JOBS` (96), `ulimit -c 0`.

### Build and tests at b76dacb

```
colcon build --event-handlers console_direct+ --packages-up-to cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$ROCM_SDK;<job>/deps/prefix" -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DCMAKE_VERBOSE_MAKEFILE=ON
timeout 1800 colcon test --packages-select cuda_blackboard --event-handlers console_direct+ --ctest-args --repeat until-fail:20
colcon test-result --verbose --test-result-base build/cuda_blackboard
```

- Build rc 0, 24 s. Configure prints `-- cuda was not found, building cuda_blackboard with HIP 7.17.26434`, and the "will not be built" warning does not fire. All 3 libraries and all 3 tests were built. The warnings are the same 11 known `-Wunused-result` sites (the lint commit moved some by one line: `cuda_image.cpp:50-51`, `cuda_pointcloud2.cpp:97-98`, `cuda_test_utils.hpp:29`).
- Tests rc 0: `100% tests passed, 0 tests failed out of 3`, 60 `[  PASSED  ]` blocks, 0 `[  FAILED  ]`, 0 `[  SKIPPED ]`, `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`, 30.4 s.

### Lesson for moat-porting: `utils/timeit.sh` runs its command from the MOAT root

`timeit.sh` does `cd "$(dirname "$0")/.."` before running the wrapped command. A bare `colcon build` (or any tool that writes relative to the cwd) therefore writes `build/`, `install/` and `log/` into the MOAT checkout. Wrap a script that `cd`s to its workspace first (`timeit.sh <name> compile -- bash build.sh`), or pass absolute `--build-base`/`--install-base`.

## Review 2026-11-25 (reviewer role, linux-gfx942 fleet job; delta 9e0fb865...b76dacb)

Scope: `git diff 9e0fb865...b76dacb` (merge `94e27aa` of upstream `e4e1206`, plus `lint` `b76dacb`), reviewed with the pr-review skill. This job wrote the delta, so an independent child agent reviewed it first. I re-checked each of its claims below against the code. Verdict: **review-passed**. No code defect.

Verified:
- **The merge is faithful.** `94e27aa` has parents 9e0fb86 and e4e1206, and the merge base is a4f330e. `git diff upstream/main 94e27aa` is identical to `git diff a4f330e 9e0fb86` (16 files, +198/-18), and `git diff 9e0fb86 94e27aa` is identical to `git diff a4f330e upstream/main` (17 files, +145/-61). Nothing was dropped on either side.
- **No interaction with the port.** The only upstream source change is the token-identical reflow in `cuda_unique_ptr.hpp`. No new `cuda*` identifier, and CMakeLists.txt, package.xml and cmake/ are untouched. The child preprocessed the 8 library TUs at b76dacb in HIP mode (`g++ -E -D__HIP_PLATFORM_AMD__`, ROCm 10.2 headers). The only `cuda[A-Z]*` tokens left are inside log string literals, so every runtime name is mapped. None of the 42 macro names appears in the Jazzy install headers.
- **The `lint` commit is neutral on HIP.** It changes include and blank lines only, and its message is exactly `lint`. Every file still gets the compat header before its first CUDA name (directly, or through `cuda_error.hpp:4` / `cuda_mem_pool_context.hpp:4`). In 8 of the 9 files the moved line was already a guarded re-include. The one real move is `include/cuda_blackboard/cuda_blackboard_subscriber.hpp:5`, where compat now precedes negotiated/rclcpp/std_msgs. The child compared the preprocessed HIP output of all 8 TUs at 94e27aa and b76dacb: 7 are identical. `cuda_blackboard_subscriber.cpp` differs in 6 libstdc++ attribute lines (`__attribute__((__noinline__))` -> `__attribute__(())`), because HIP's `amd_detail/host_defines.h` does `#define __noinline__` (empty) for a non-HIP-clang compiler, and that TU now parses libstdc++ after it. I confirmed the define in the ROCm 10.2 header. GCC accepts both forms, and the effect is a lost noinline hint on cold libstdc++ paths. The other 7 TUs already had exactly this at the validated head, so this is consistency, not a new behavior. A consumer header's position relative to the compat macros is unchanged, and the `#ifndef` guards behave as before.
- **Commit messages.** The merge title is 37 chars, with an AI disclosure, a fenced Test Plan, no `Co-Authored-By`, and no internal vocabulary. `python3 utils/jargon.py --port cuda_blackboard`: clean.
- **Upstream pre-commit at b76dacb.** All hooks pass (Porter 2026-11-25 above). The child's clang-format 23.1.2 `--dry-run --Werror` over every .hpp/.cpp is also clean, and it confirmed that clang-format 19.1.5 flags the same 9 files at 9e0fb86.

Not a code finding, but owed: **the CUDA compile at b76dacb.** The nvcc check is recorded only at 9e0fb86. The lint commit moves `<cuda_runtime.h>` ahead of rclcpp/libstdc++ in the installed `cuda_blackboard_subscriber.hpp` on the CUDA path. Upstream's own `cuda_error.hpp` / `cuda_mem_pool_context.hpp` already include the CUDA headers first, so it should be neutral, but that is reasoning, not evidence. This host has no CUDA toolkit, so the check is listed under "Owed after this round" for the mi355 host.

Wording nits in the squash message draft (the child's F2-F4), applied to the draft below: "a consumer's own compatibility header" narrowed to a macro-based one that maps the same names (a consumer `using cudaStream_t = hipStream_t;` would become `using hipStream_t = hipStream_t;`); "given no stream" extended to "or the legacy default stream" (`src/cuda_blackboard_subscriber.cpp:157-160` tests `nullptr || cudaStreamLegacy`); "builds exactly as before" on CUDA narrowed to "with the same configuration and libraries" (the headers now include `cuda_runtime.h` where upstream used `cuda_runtime_api.h`).

Untested residual: upstream's cppcheck-differential job (now in a `ros:jazzy` container with `--library=.cppcheck_macros.cfg`) was not run, because this host has no cppcheck. It runs on the upstream PR.

### Squashed commit message (draft, for the PR-prep squash ruled 2026-11-25)

`python3 utils/prose.py` and `python3 utils/jargon.py` on the file: clean. The title is 42 chars. Before the squash is made, the Test Plan's claims must hold at the head being squashed: gfx1100 revalidated, and the CUDA 12.8 compile recorded at that head. If the head moves again, re-check them.

````
feat: support AMD GPUs through HIP on ROCm

cuda_blackboard only builds when CUDA is found, so it cannot be used on AMD GPUs. The package has no device code: every CUDA call is a runtime API call made from host C++, and each one has a direct HIP equivalent.

When find_package(CUDA) fails, CMakeLists.txt now looks for HIP (find_package(hip CONFIG), also searching ROCM_PATH and /opt/rocm) and, if found, builds the same targets linked against hip::host. Nothing goes through a device compiler and no new option is needed, so the documented colcon build works unchanged on a ROCm host, and a host with CUDA builds with the same configuration and libraries as before. On HIP the installed package configuration adds hip::host to the exported libraries, so consumers get the HIP include path and __HIP_PLATFORM_AMD__; it does not export hip::device, whose device-compilation flags a plain C++ compiler rejects.

A new installed header, cuda_blackboard/cuda_runtime_compat.hpp, includes cuda_runtime.h on CUDA. On HIP it includes hip/hip_runtime_api.h and maps the CUDA runtime names this package uses to their HIP equivalents, each as an #ifndef-guarded macro with the same expansion as hipify, so a consumer's own macro-based compatibility header that maps the same names does not conflict with it. It lives under cuda_blackboard/ rather than shadowing cuda_runtime.h, because this package's include directory is exported to every consumer. It replaces the CUDA includes in the headers, sources and tests.

On HIP, an event recorded on hipStreamLegacy crashes the next hipStreamWaitEvent that waits on it. The subscriber records its consumer-completion event on the legacy stream when it was given no stream or the legacy default stream, so on HIP it now records on the null stream, which is HIP's legacy default stream with the same blocking semantics. The upstream tests always pass a created stream and do not reach this path.

The README notes that AMD GPUs are supported through HIP on ROCm.

This change was written with the assistance of an AI coding agent.

Test Plan:

On an AMD Instinct MI300X (gfx942) and an AMD Radeon Pro W7800 (gfx1100), with ROCm 10.2 and ROS 2 Jazzy, the configure log reports the HIP build and all tests pass 20 times in a row:

```
colcon build --packages-up-to cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=<rocm prefix>
colcon test --packages-select cuda_blackboard --event-handlers console_direct+ --ctest-args --repeat until-fail:20
colcon test-result --verbose --test-result-base build/cuda_blackboard
```

A subscriber built with the constructor that takes no stream received 1000 PointCloud2 messages in the same process with no data mismatch. With CUDA 12.8 the same colcon build takes the CUDA branch and compiles with no warnings.

Signed-off-by: Jeff Daily <jeff.daily@amd.com>
````

## Validation 2026-11-25 (validator role, linux-gfx942 fleet job, at b76dacbb7b1cade5a54933e809af2caab6cc18ba)

Result: **pass at b76dacbb7b1cade5a54933e809af2caab6cc18ba** (`moat-port`, built in `projects/cuda_blackboard/src`, tracked tree clean). This was the full recipe of the 2026-11-20 gfx942 validation, not a carry-forward.

**Device: one CPX-mode partition of an AMD Instinct MI300X, not a whole MI300X.** This host runs its MI300X GPUs in CPX accelerator partition mode (NPS1 memory). The pinned device (`HIP_VISIBLE_DEVICES=8`) reports `name='AMD Instinct MI300X' arch=gfx942:sramecc+:xnack- CUs=38 mem=24.0 GiB warpSize=64 pciBus=38` (0x26). That is a 38-CU, 24 GiB slice, and `amd-smi list` puts BDF 0000:26:00.0 at GPU 8. wave64.

Environment, build commands and compiler: as in "Porter 2026-11-25" above (TheRock ROCm 10.2.0 wheels in the job venv, HIP 7.17.26434, `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`; **the compiler invoked is `/usr/bin/c++` = g++ 13.3.0**, and hipcc/amdclang++ are not invoked; ROS 2 Jazzy, Boost 1.83 and OpenCV 4.6.0 built from source in the job directory, with vision_opencv pinned to a56ad9a). Every GPU run was under `ulimit -c 0` and `timeout`.

### Build and gate tests

- `colcon build --event-handlers console_direct+ --packages-up-to cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$ROCM_SDK;<job>/deps/prefix" -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DCMAKE_VERBOSE_MAKEFILE=ON`: rc 0, 24 s. `-- cuda was not found, building cuda_blackboard with HIP 7.17.26434`, and the "will not be built" warning does not fire. Built: `libcuda_blackboard.so` (NEEDED `libamdhip64.so.7` -> job venv 10.2 SDK), both example component libraries, and all 3 tests. Warnings: only the 11 known `-Wunused-result` sites.
- `timeout 1800 colcon test --packages-select cuda_blackboard --event-handlers console_direct+ --ctest-args --repeat until-fail:20`, then `colcon test-result --verbose --test-result-base build/cuda_blackboard`: rc 0, `100% tests passed, 0 tests failed out of 3`, 30.1 s. ctest `Passed` lines: test_publish_mailbox 20, test_cuda_blackboard_publisher 20, test_cuda_blackboard_async_publisher 20. gtest: 60 `[  PASSED  ]` blocks (20 x 4 + 20 x 2 + 20 x 1 tests), **0 `[  FAILED  ]`, 0 `[  SKIPPED ]`**. `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`.
- **Skips: none.** The GPU fixture skips only when no device is visible, and nothing was skipped. Not run, and why: no ament lint test is registered (package.xml has `ament_lint_auto` but no linter `test_depend`, the same as upstream); `test_start_worker_thread` exists only in the `ENABLE_AGNOCAST` build, which is scoped out by Jeff's 2026-11-23 ruling.
- **On the GPU, not a fallback.** `AMD_LOG_LEVEL=3 timeout 300 ./test_cuda_blackboard_publisher`: 2 tests PASSED; `Enumerated GPU agents = 1`, `Gfx Major/Minor/Stepping: 9/4/2`, `Device ID: 0x74a1`. 62 HIP calls returned `hipSuccess`, with 0 errors. Among them (counted as `Returned hipSuccess` lines): hipMemPoolCreate 1, hipMallocFromPoolAsync 3, hipMemsetAsync 3, hipMemcpyAsync 4, hipEventRecord 8, hipStreamWaitEvent 5, hipFreeAsync 3.
- **Non-GPU regression baseline.** Upstream tip `e4e1206` (a detached worktree, same environment and command) prints "cuda was not found. the cuda_blackboard package will not be built.", builds only `test_publish_mailbox`, and passes it 20/20 (`Summary: 5 tests, 0 errors, 0 failures, 0 skipped`). The port also passes it 20/20, so there is no regression.

### Extra checks from plan.md (throwaway packages in `agent_space/`, not committed, rewritten for this run)

1. **Example pipeline.** `ros2 launch cuda_blackboard example.launch.py image_path:=in.png` with a generated 64x48 RGB PNG. An rclpy subscriber on `/output_image` received 3 of 3 messages, each `64x48 bgr8 step=192 bytes=9216` and byte-identical to the BGR of the input. The subscriber logged `Received message with resolution: 48 x 64` 5 times. The launch log has no error.
2. **Probe** (`cbb_probe`, an `ament_cmake_auto` package against the installed cuda_blackboard, `-Wall -Wextra -Wpedantic -Werror -Wno-deprecated-declarations`), every run rc 0 and `probe OK (fails=0)`:
   - (c) 1 MiB PointCloud2 ROS -> CUDA -> ROS, through the constructor and both TypeAdapter directions: byte-identical. `hipPointerGetAttributes` reports device memory.
   - (a) R1, a subscriber built through the deprecated stream-less constructor (`cudaStreamLegacy`, the path 9e0fb86 fixes): published 1002, received 1000, 0 mismatches (64 KiB seed-patterned payloads, copied back with `hipMemcpy` on the null stream), 0 non-device payloads, `hipGetLastError` = hipSuccess. The library printed its own expected legacy-stream warning. With a created non-blocking user stream (`hipMemcpyAsync` + `hipStreamSynchronize` in the callback): 1002/1000, 0 mismatches, hipSuccess.
   - (b) R3 pool. In the full probe (warm), the default threshold reads back 1073741824. 50 x 4 MiB held: used 200 MiB, reserved 256 MiB. After free + `hipStreamSynchronize(free_stream)` + `hipDeviceSynchronize`: reserved 128 MiB, in both rounds. Mean `make_unique` 19.4/19.4 us, then 17.5/17.9 us. Cold process, default threshold: same reservations, mean 100.9 us (first 50) vs 18.4 us (second 50), then 17.6/18.5 us. Cold, `CUDA_BLACKBOARD_MEM_POOL_RELEASE_THRESHOLD_MB=64`: reads back 67108864, reserved after free 0 MiB in both rounds, 101.9/19.5 us then 18.3/17.9 us. This is the same picture as on 2026-11-20 (the pool keeps one 128 MiB chunk instead of up to 1 GiB, per the known `hip-vmheap-unmap-threshold-lost-or-overtrimmed`). It affects performance only.
   - (d) Every probe run exited 0 (no teardown crash, R4).
3. **Consumer check.** `cbb_consumer` (`ament_cmake_auto`, `-Wall -Wextra -Wpedantic -Werror`, includes `cuda_blackboard/cuda_adaptation.hpp`, `make_unique<std::uint8_t[]>(16)` and copy back) builds and prints `consumer OK`, rc 0. The configure got the ROCm prefix through `CMAKE_PREFIX_PATH`.

### Other gates

- `python3 utils/jargon.py --port cuda_blackboard`: clean. The README still documents the ROCm build next to the CUDA requirement.
- `git -C projects/cuda_blackboard/src status --porcelain`: empty.
- CUDA compile at b76dacb: **not run here** (no CUDA toolkit on this host). It is owed, listed below.

## Owed after this round (at b76dacbb7b1cade5a54933e809af2caab6cc18ba)

### linux-gfx1100: revalidate

The delta from its validated 9e0fb86 classifies `mixed` (`moatlib.py classify`), and the lint commit changes the include order of the subscriber TU. Run the same full recipe as the 2026-11-25 gfx942 validation above, on a wave32 device:

1. Fork clone at `b76dacb`. TheRock 10.2.0 wheels in the job venv: `$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx1100]==10.2.0'`, then `rocm-sdk init`. Record `rocm-sdk path --root`, HIP version and `CMAKE_CXX_COMPILER`.
2. ROS 2 Jazzy from source per "Porter 2026-11-25". **Pin vision_opencv to `a56ad9a`** (the `rolling` tip no longer builds against Jazzy). Build OpenCV 4.6.0 into the job prefix if the host lacks it, and Boost 1.83 headers likewise.
3. `colcon build --event-handlers console_direct+ --packages-up-to cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$ROCM_SDK;<job>/deps/prefix" -DPython3_EXECUTABLE=$FLEET_VENV/bin/python`. Confirm the `building cuda_blackboard with HIP` line.
4. `timeout 1800 colcon test --packages-select cuda_blackboard --event-handlers console_direct+ --ctest-args --repeat until-fail:20` and `colcon test-result --verbose --test-result-base build/cuda_blackboard`. Required: 3/3 tests, 60 `[  PASSED  ]`, 0 failed, 0 skipped.
5. `AMD_LOG_LEVEL=3 timeout 300 ./test_cuda_blackboard_publisher` (gfx1100 agent, hipSuccess counts).
6. Upstream `e4e1206` baseline: `test_publish_mailbox` 20/20.
7. Example pipeline, probe (a)-(d) and consumer check as above. The probe sources are not committed; rewrite them from the item list in plan.md's Test plan.
8. `jargon.py --port cuda_blackboard`, a clean fork tree, then `set-state cuda_blackboard linux-gfx1100 completed`.

### CUDA compile check (mi355 host, real nvcc)

Repeat the 2026-11-20 "CUDA compile check" recipe (Review 2026-11-20 section) at `b76dacb`, with these changes: pin vision_opencv to `a56ad9a`, and build the baseline at upstream `e4e1206` instead of `a4f330e`. Required evidence:

1. `PATH=/usr/local/cuda/bin:$FLEET_VENV/bin:$PATH colcon build --event-handlers console_direct+ --packages-select cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DCMAKE_VERBOSE_MAKEFILE=ON`, for the fork at b76dacb and for upstream e4e1206: `Found CUDA ... 12.8`, no HIP line, all TUs compiled with 0 compiler warnings, linked against `libcudart_static.a`.
2. The installed `share/cuda_blackboard/cmake/` is byte-identical to the baseline, the exported dynamic symbol list of `libcuda_blackboard.so` is identical, and NEEDED has no HIP library.
3. The consumer TU against the installed headers (`make_unique<std::uint8_t[]>`, `make_host_unique<float[]>`, `make_host_unique<double>`, plus one that includes `cuda_blackboard/cuda_blackboard_subscriber.hpp` first, since the lint commit moved `<cuda_runtime.h>` ahead of rclcpp there) with `g++ -std=c++17` and `-std=c++20 -Wall -Wextra -Wpedantic -Werror -isystem /usr/local/cuda/include`, and as a `.cu` with `nvcc -std=c++17 -Xcompiler -Wall,-Wextra,-Werror`.
4. Record it in notes.md as "CUDA compile check at b76dacb". The squash message's Test Plan sentence about CUDA 12.8 depends on it.

### Then the PR-prep squash (a person's push, per the 2026-11-25 ruling; not done by any agent job)

Once both items above pass at b76dacb with the head unchanged, build a commit with exactly the validated tree, upstream `e4e1206` as its only parent, and the draft message above (saved to a file):

```
git -C projects/cuda_blackboard/src commit-tree 'b76dacbb7b1cade5a54933e809af2caab6cc18ba^{tree}' -p e4e1206e30e8f119a833ac8b8d33bc04cfd58e5f -F <message file>
```

Check `git diff b76dacb <new sha>` is empty. Then Jeff's one authorized forced update of `moat-port` to that sha, followed by `squash-carry-forward`.
The record step after that push: `python3 utils/moatlib.py squash-carry-forward cuda_blackboard <new sha>`.

## CUDA compile check at b76dacb (2026-11-30, linux-gfx950 fleet job; real nvcc, no GPU used or pinned)

This answers the "CUDA compile check (mi355 host, real nvcc)" item under "Owed after this round". It was a compile check only: no lock taken, no stage changed, nothing written to the fork. Result: **pass. The CUDA path did not regress.** At fork `b76dacbb7b1cade5a54933e809af2caab6cc18ba`, compared with upstream `e4e1206e30e8f119a833ac8b8d33bc04cfd58e5f`, the compile and link lines are identical, there are 0 compiler warnings in each tree, the installed CMake config is byte-identical and the exported symbols are identical. Every byte difference in the objects is a source line number or a `__FILE__` length.

Toolchain: CUDA 12.8 (`/usr/local/cuda/bin/nvcc`, V12.8.93), g++ 13.3.0 (`/usr/bin/c++`), CMake 3.31.6, Ubuntu 24.04, Python 3.11.17 (job venv), colcon-core 0.21.3. Both clones were fresh in the job directory (fork at b76dacb, upstream at e4e1206), with clean tracked trees.

ROS 2 Jazzy was built from source in the job directory, following the 2026-11-20 recipe with vision_opencv pinned: `vcs import --shallow` of ros2/ros2 `jazzy` `ros2.repos`, `git clone -b rolling https://github.com/ros-perception/vision_opencv && git -C vision_opencv checkout a56ad9a`, `osrf/negotiated@eac198b5`, `COLCON_IGNORE` in `eclipse-iceoryx`, and the Fast-DDS `thirdparty/asio` and `tinyxml2` submodules. The build used the same `colcon build --merge-install --packages-up-to rclcpp rclcpp_components sensor_msgs std_msgs cv_bridge negotiated negotiated_interfaces ament_cmake_auto ament_cmake_gtest ament_lint_auto ros_environment rmw_implementation` command and `--cmake-args` as recorded there: 138 packages, rc 0, 1 min 48 s. The system Boost 1.83 and OpenCV 4.6 dev packages were used.

Build, run in each tree, in a workspace whose `src/cuda_blackboard` symlinks to that clone:

```
export PATH=/usr/local/cuda/bin:$FLEET_VENV/bin:$PATH MAKEFLAGS=-j$MAX_JOBS   # MAX_JOBS=64
source <ros2_jazzy>/install/setup.bash
colcon build --event-handlers console_direct+ --packages-select cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DCMAKE_VERBOSE_MAKEFILE=ON
```

1. **Configure and compile.** Both trees: rc 0, `-- Found CUDA: /usr/local/cuda (found version "12.8")`. The fork's build log has no `HIP` match at all (no HIP status line, no "cuda was not found" warning). The CMake warnings are the same set in both trees: FindCUDA CMP0146 (dev) and the gtest_vendor `cmake_minimum_required` deprecation. **0 compiler `warning:` lines in either tree.** The same 17 objects (8 library sources, 2 example components and their 2 generated `node_main` files, 3 tests, gtest, gtest_main) and 8 linked outputs were produced in both trees.
2. **Compile and link lines.** Every `flags.make` and `link.txt` under `build/cuda_blackboard`, with the workspace path normalized: **identical** (102 lines each, no `hip` anywhere). `libcuda_blackboard.so`, the two tests and the two nodes all link `/usr/local/cuda/lib64/libcudart_static.a`, the same as upstream. (I compared the generated files because the verbose console log interleaves parallel jobs, so line counts taken from it are unreliable.)
3. **Installed artifacts.** `share/cuda_blackboard/cmake/` is byte-identical (no hip extras file). NEEDED of `libcuda_blackboard.so` is the same 13 libraries in both trees, with no HIP or CUDA shared library. In the first pair of workspaces (`ws_upstream` and `ws_fork`, different path lengths), the exported dynamic symbol list (1973 symbols) differed only in six `cuda_check_error<char const (&)[N], int>` instantiations, with N 4 smaller in the fork. N is the length of the `__FILE__` literal, and `ws_fork` is 4 characters shorter than `ws_upstream`. The installed headers differ only by the include swaps and the added `cuda_runtime_compat.hpp`.
4. **Objects at an identical path.** Both trees were rebuilt in turn at the same workspace path (`ws_same`), so `__FILE__` agrees. **Exported symbol lists identical (1973).** 11 of 17 objects are byte-identical, and so are the two example component libraries, both nodes and `test_publish_mailbox`. The other 6 objects (`cuda_blackboard_publisher`, `cuda_image`, `cuda_message_impl_detail`, `cuda_pointcloud2` and `cuda_blackboard_subscriber` from the library, and both publisher tests), and therefore `libcuda_blackboard.so` and the two test executables, have the same instruction count as upstream. The only differences are integer immediates (checked with a script that masks `$0x..` immediates and requires every other byte of the disassembly to match): the `__LINE__` argument of `CUDA_BLACKBOARD_CHECK_CUDA_ERROR`, one or two lower where the port removed a line, and 7 higher in `cuda_blackboard_subscriber.cpp` after the 7-line `#if defined(__HIP_PLATFORM_AMD__)` block. The only non-text differences are the rcutils logging-location line numbers (`cuda_image.cpp:24` -> `:23`, `cuda_pointcloud2.cpp:67` -> `:66`, `cuda_adaptation.hpp:35` -> `:34`) in `.rodata.str1.8` and `.data.rel.local`. The CUDA branch of the subscriber fix (`legacy_stream = cudaStreamLegacy`) compiles to the same code as upstream's direct use. (Corrected 2026-12-01 by the CUDA compile check at 2fb09b1: the count is 10 byte-identical objects and 7 differing, the 7 named here; re-counted from that job's own `same_upstream`/`same_fork` trees.)
5. **Consumer package against the installed headers** (the lint commit moved `<cuda_runtime.h>` ahead of negotiated and rclcpp in `cuda_blackboard_subscriber.hpp`). `cbb_consumer` is an `ament_cmake_auto` package built in the same workspace as each tree's install (`colcon build --packages-select cbb_consumer`, `find_package(CUDA REQUIRED)`, `include_directories(SYSTEM ${CUDA_INCLUDE_DIRS})`, `-Wall -Wextra -Wpedantic -Werror`, C++17). It has two executables. `consumer_unique` includes only `cuda_blackboard/cuda_unique_ptr.hpp` and instantiates `make_unique<std::uint8_t[]>(16)`, `make_host_unique<float[]>(4)` and `make_host_unique<double>()`. `consumer_sub` includes `cuda_blackboard/cuda_blackboard_subscriber.hpp` first, then `cuda_image.hpp` and `rclcpp.hpp`, and constructs a `CudaBlackboardSubscriber<CudaImage>` through the non-deprecated `cudaStream_t` constructor. **Both trees: rc 0, 0 warnings, both executables linked.** The executables were not run, because no GPU was used in this job.
6. **The same two TUs compiled by hand**, in each tree. `consumer_unique` used `-isystem <install>/include -isystem /usr/local/cuda/include`. `consumer_sub` used the exact `CXX_DEFINES`/`CXX_INCLUDES` of the colcon consumer build (39 `-isystem` dirs, including `/usr/local/cuda/include`). The variants were `g++ -std=c++17`, `g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror`, and the file copied to `.cu` with `nvcc -std=c++17 -Xcompiler -Wall,-Wextra,-Werror`. **All 12 compiles rc 0.** The only stderr is nvcc's default-arch notice (`Support for offline compilation for architectures prior to '<compute/sm/lto>_75' will be removed`), the same in both trees. The g++ `consumer_sub` objects are byte-identical between trees. The `consumer_unique` objects differ only by the `__FILE__` path length of the installed header (`ws_upstream` vs `ws_fork`) and the header's `__LINE__` immediates. (A first attempt that passed every `install/include/*` directory as `-isystem` failed identically in both trees, because a ROS include directory shadows libc's `libc-header-start.h`. That was a harness error and was discarded.)

Not done here: the squash and its carry-forward (a person's push), and the linux-gfx1100 revalidation. Both are still owed as listed above. With this pass, the squash message's Test Plan sentence about CUDA 12.8 is backed at b76dacb.

## Validation 2026-11-30 (validator role, linux-gfx1201 fleet job; AMD Radeon AI PRO R9700, gfx1201, wave32, HIP_VISIBLE_DEVICES=3 pinned by the dispatcher)

Result: **pass at b76dacbb7b1cade5a54933e809af2caab6cc18ba** (`moat-port`, built in `projects/cuda_blackboard/src`, tracked tree clean). This was the full recipe of the 2026-11-25 gfx942 validation, not a carry-forward. Every count below matches that run line for line. The CUDA compile check at b76dacb is already recorded (2026-11-30 gfx950 section above), so it was not repeated. This host has no CUDA toolkit in any case.

**Device.** The probe reports `name='AMD Radeon AI PRO R9700' arch=gfx1201 CUs=32 mem=31.9 GiB warpSize=32 pciBus=6`. BDF 0000:06:00.0 is KFD node 4, the fourth HIP device in node order, which matches the pinned index 3. The AMD log shows `Gfx Major/Minor/Stepping: 12/0/1, Device ID: 0x7551`.

### Environment (job directory only; nothing shared on the host was modified)

- ROCm: TheRock 10.2.0 wheels in the job venv: `$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx1201]==10.2.0'`, then `rocm-sdk init`. `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`, `rocm-sdk version` 10.2.0, `hipconfig --version` 7.17.26434. There is no system ROCm (`/opt/rocm` is absent). pip printed the usual resolver complaints about the base env's 10.1 `rocm-sdk-device-*` links, which do not affect the job venv. No PyTorch is involved.
- **Compiler the build actually invokes: `/usr/bin/c++` = GNU g++ 13.3.0** (`CMAKE_CXX_COMPILER:FILEPATH=/usr/bin/c++` -> `x86_64-linux-gnu-g++-13`) for every TU, with `-D__HIP_PLATFORM_AMD__=1` from `hip::host`. Configure prints `HIP: Using hipcc from relative path: .../_rocm_sdk_devel/bin/hipcc`: that is hip-config locating hipcc, and hipcc is never invoked. `libcuda_blackboard.so` NEEDs `libamdhip64.so.7`, which resolves to the job venv's 10.2 SDK.
- cmake 3.31.6, Python 3.11.17 (job venv), Ubuntu 24.04, MAX_JOBS=8.
- Python tooling in the job venv: `colcon-common-extensions vcstool empy==3.3.4 lark catkin_pkg pyyaml pytest flake8 pydocstyle`. Note for the next job: the fleet guard accepts a `pip install` only when the command text names `$FLEET_VENV` (`$FLEET_VENV/bin/pip ...`). A path held in another shell variable is refused.
- Boost 1.83: the system headers (`libboost-dev` 1.83.0). OpenCV 4.6.0 was built into `<job>/deps/prefix` (`-DBUILD_LIST=core,imgproc,imgcodecs,highgui`, no GTK/Qt/FFmpeg/GStreamer/V4L/OpenCL/IPP, bundled png/jpeg/zlib/tiff/webp/openjpeg, Ninja).
- ROS 2 Jazzy from source in `<job>/ros2_jazzy`: ros2/ros2 `jazzy` `ros2.repos` with `vcs import --shallow`, vision_opencv `rolling` checked out at **a56ad9a**, `osrf/negotiated@eac198b5`, `COLCON_IGNORE` in `eclipse-iceoryx`, and the Fast-DDS `thirdparty/asio`+`tinyxml2` submodules. The build used the same `colcon build --merge-install --packages-up-to ...` command and `--cmake-args` as in the Porter 2026-11-20 section, with `CMAKE_PREFIX_PATH=<job>/deps/prefix` and `MAKEFLAGS=-j2 --parallel-workers 4`: 152 packages, rc 0, 5 min 44 s. OpenCV and ROS together took 407 s.
- Run environment: `source <job>/ros2_jazzy/install/setup.bash`, `LD_LIBRARY_PATH=$ROCM_SDK/lib:<job>/deps/prefix/lib`, `ROS_LOCALHOST_ONLY=1`, and `ulimit -c 0`. Every GPU run was under `timeout`.

### Build and gate tests

The workspace is outside the MOAT checkout (`<job>/cbb_ws`), and the source is passed with `--base-paths`. colcon needs `--base-paths` for `colcon test` as well as for `colcon build`. Without it, `colcon test` silently finds no package ("0 packages finished", "Summary: 0 tests") and still exits 0.

```
MAKEFLAGS=-j$MAX_JOBS colcon build --event-handlers console_direct+ --base-paths <fork clone> --packages-up-to cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$ROCM_SDK;<job>/deps/prefix" -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DCMAKE_VERBOSE_MAKEFILE=ON
timeout 1800 colcon test --base-paths <fork clone> --packages-select cuda_blackboard --event-handlers console_direct+ --ctest-args --repeat until-fail:20
colcon test-result --verbose --test-result-base build/cuda_blackboard
```

- Build: rc 0, 22.3 s. Configure prints `-- cuda was not found, building cuda_blackboard with HIP 7.17.26434`, and the "will not be built" warning does not fire. Built: `libcuda_blackboard.so`, both example component libraries and all 3 tests. Warnings: only the 11 known `-Wunused-result` sites, at the same lines as on gfx942 at b76dacb (`cuda_image.cpp:50-51`, `cuda_pointcloud2.cpp:97-98`, `cuda_mem_pool_context.cpp:66,69,72,75,78`, `cuda_blackboard_subscriber_node.cpp:39`, `test/cuda_test_utils.hpp:29`).
- Tests: rc 0, `100% tests passed, 0 tests failed out of 3`, total test time 19.6 s. ctest `Passed` lines: test_publish_mailbox 20, test_cuda_blackboard_publisher 20, test_cuda_blackboard_async_publisher 20. gtest: 60 `[  PASSED  ]` blocks (20 x 4 + 20 x 2 + 20 x 1 tests), **0 `[  FAILED  ]`, 0 `[  SKIPPED ]`**. `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`.
- Skips: none. Not run: no ament lint test is registered (the same as upstream), and `test_start_worker_thread` is only in the `ENABLE_AGNOCAST` build, which is scoped out (ruling of 2026-11-23).
- **On the GPU, not a fallback.** `AMD_LOG_LEVEL=3 timeout 300 ./test_cuda_blackboard_publisher`: rc 0, 2 tests PASSED, `Enumerated GPU agents = 1`, `Gfx Major/Minor/Stepping: 12/0/1, Device ID: 0x7551`. 62 `Returned hipSuccess` lines and 0 errors. hipMemPoolCreate 1, hipMallocFromPoolAsync 3, hipMemsetAsync 3, hipMemcpyAsync 4, hipEventRecord 8, hipStreamWaitEvent 5, hipFreeAsync 3: identical to gfx942.
- **Non-GPU regression baseline.** Upstream `e4e1206` (a detached worktree, same environment and commands) prints "cuda was not found. the cuda_blackboard package will not be built.", builds only `test_publish_mailbox`, and passes it 20/20 (`100% tests passed ... out of 1`, `Summary: 5 tests, 0 errors, 0 failures, 0 skipped`). The port also passes it 20/20: no regression.

### Extra checks from plan.md (throwaway packages in `agent_space/`, not committed, rewritten for this run)

1. **Example pipeline.** `timeout 90 ros2 launch cuda_blackboard example.launch.py image_path:=in.png` with a generated 64x48 RGB PNG. An rclpy subscriber on `/output_image` received 3 of 3 messages, each `64x48 bgr8 step=192 bytes=9216` and byte-identical to the BGR of the input. The subscriber component logged `Received message with resolution: 48 x 64` 4 times. The launch log has no error, and the launch exited 0 on SIGINT.
2. **Probe** (`cbb_probe`, an `ament_cmake_auto` package against the installed cuda_blackboard, `-Wall -Wextra -Wpedantic -Werror -Wno-deprecated-declarations`). Every run was rc 0 with `probe OK (fails=0)`.
   - (c) 1 MiB PointCloud2 ROS -> CUDA -> ROS, through the constructor and both TypeAdapter directions: byte-identical. `hipPointerGetAttributes` reports device memory.
   - (a) A subscriber built through the deprecated stream-less constructor (`cudaStreamLegacy`, the path 9e0fb86 fixes): published 1003, received 1000, 0 mismatches (64 KiB seed-patterned payloads, copied back with `hipMemcpy` on the null stream), 0 non-device payloads, and `hipGetLastError` = hipSuccess after the subscriber was destroyed and the device synchronized. The library printed its expected legacy-stream warning. With a created non-blocking user stream (`hipMemcpyAsync` + `hipStreamSynchronize` in the callback): 1003/1000, 0 mismatches, hipSuccess.
   - (b) R3 pool (two rounds per process; each round holds 50 x 4 MiB, frees them, syncs `free_stream` and the device, then allocates 50 more):
     - Warm, inside the full probe after (a): the threshold reads back 1073741824. Held: used 200 MiB, reserved 256 MiB. After free: reserved 128 MiB in both rounds. Mean `make_unique`: 85.7 / 40.5 us, then 32.4 / 32.1 us.
     - Cold process, default threshold: the same reservations (128 MiB after the first free in both rounds). Mean 255.8 us (first 50) vs 41.4 us (second 50), then 36.2 / 32.2 us.
     - Cold, `CUDA_BLACKBOARD_MEM_POOL_RELEASE_THRESHOLD_MB=64`: reads back 67108864, reserved after free 0 MiB in both rounds, 352.4 / 42.5 us then 32.7 / 32.3 us.
     - This is the same picture as on gfx942 and gfx1100: the pool keeps one 128 MiB chunk instead of up to 1 GiB (the known `hip-vmheap-unmap-threshold-lost-or-overtrimmed`). It affects performance only.
   - (d) Every probe run exited 0 (no teardown crash).
3. **Consumer check.** `cbb_consumer` (`ament_cmake_auto`, `-Wall -Wextra -Wpedantic -Werror`, includes `cuda_blackboard/cuda_adaptation.hpp`, `make_unique<std::uint8_t[]>(16)` and copies it back) builds and prints `consumer OK`, rc 0. The configure got the ROCm prefix through `CMAKE_PREFIX_PATH`.

### Other gates

- `python3 utils/jargon.py --port cuda_blackboard`: clean. The README documents the ROCm build next to the CUDA requirement (lines 6-7).
- `git -C projects/cuda_blackboard/src status --porcelain`: empty, HEAD b76dacb.
- CUDA compile at b76dacb: already passed (gfx950 job, section above); not repeated.

### For a person (not decided here)

With this pass, the wave32 gate is satisfied at b76dacb by linux-gfx1201, so the linux-gfx1100 revalidation listed under "Owed after this round" is no longer needed for coverage. It remains optional extra evidence. The draft squash message's Test Plan names "an AMD Radeon Pro W7800 (gfx1100)", which was validated at 9e0fb86, not at b76dacb. Before the squash, either revalidate gfx1100 at b76dacb or change that line to "an AMD Radeon AI PRO R9700 (gfx1201)", which is validated at this head. That choice is the person's who makes the squash.

## PR-prep squash (2026-11-30)

Jeff Daily ruled 2026-11-30 that the squash Test Plan names the R9700 (gfx1201), validated at b76dacb, in place of the W7800. Squash commit f12be44568bb5b5290da5e269e87788ecff0ab56: tree identical to b76dacb (`git diff b76dacb f12be44` empty), sole parent upstream e4e1206, author/committer/Signed-off-by Jeff Daily <jeff.daily@amd.com>; message = the draft above with that one line changed (prose and jargon clean). Jeff force-pushed `moat-port` b76dacb -> f12be44 with `--force-with-lease` (his one authorized forced update). `squash-carry-forward` carried linux-gfx942 and linux-gfx1201; linux-gfx1100 stays stale at 9e0fb86 (not needed for coverage); windows is waived. `pr-ready`: True.

## Jeff Daily's ruling of 2026-12-01: a fresh porter round on the compat header

Jeff approved the fork review page (AMD-Ecosystem/cuda_blackboard#1, at f12be44), then asked for a fresh porter round on two concerns before anything goes upstream:

1. **Why a namespaced `cuda_blackboard/cuda_runtime_compat.hpp` instead of a `cuda_runtime.h` shim?** The plan (plan.md "The compat header must reach consumers") chose the namespaced header because a shadow `cuda_runtime.h` in the ament-exported include directory "would win the include search" in consumers and hide their own fuller shims. That claim was never tested. The namespaced header costs 12 swapped include lines in upstream files (plus the `lint` reorder they caused). The sibling port autoware_cuda solved the same problem the other way: shim headers `cuda_runtime.h` / `cuda_runtime_api.h` in a HIP-only directory outside `include/` (`autoware_cuda_utils/hip/include/`), installed and exported only by the HIP branch, so the public headers keep upstream's includes and a CUDA install ships nothing new; the one real shadowing case it found (host TUs of a CUDA-enabled consumer of a HIP build) it closed with a backend check in the installed config extras (autoware_cuda notes, "Install as a dependency"). The two ports, which one consumer (autoware_universe) will include together, should not use two different schemes without a measured reason.
2. **Why is every mapping wrapped in `#ifndef`?** The stated reason is coexistence with a consumer's own macro header. But an identical macro redefinition is already legal and silent in C and C++, so the guard changes nothing in that case. It only acts when the other definition differs, and then it silently keeps whichever came first and hides the conflict. It also does not help a consumer that spells the alias as a `typedef`/`using` (`#ifndef` cannot see those). Three lines per name for no demonstrated benefit.

The porter round re-decides both with evidence. Default is the autoware_cuda scheme with plain `#define`s; depart from it only for a failure reproduced and recorded here.

## Porter 2026-12-01: compat-header round (linux-gfx942 fleet job; one CPX partition of an AMD Instinct MI300X, HIP_VISIBLE_DEVICES=8 pinned by the dispatcher)

Answers "Jeff Daily's ruling of 2026-12-01". Fork `moat-port` f12be44 -> **2fb09b1** (one new commit, plain push; no amend, rebase or force). Outcome:

1. **Namespaced header kept.** Step 1 reproduced a failure of the shim scheme in exactly the case the ruling is about: a consumer that uses autoware_cuda_utils and cuda_blackboard together. With a cuda_blackboard `cuda_runtime.h` stand-in on the include path, it hides autoware_cuda_utils's stand-in, and autoware_cuda_utils's own installed headers stop compiling. The namespaced header passes every variant tried. Per the ruling ("depart from it only for a failure reproduced and recorded here"), the switch (step 2) was not made. The prototype is described below and was never committed.
2. **`#ifndef` guards dropped** (2fb09b1, step 3): 42 plain `#define`s. The expansions match autoware_cuda's for every name both packages map. (Corrected by Review 2026-12-01: in the usual ament layout the package's include directory reaches consumers as `-isystem`, so a conflicting mapping in another system header stays silent, and the last definition wins instead of the first. A diagnostic appears only when the later definition is in a non-system file.)
3. The `hipStreamLegacy` event workaround, the CMake HIP fallback, the hip extras file and the README are unchanged (step 4). No backend check was added (see "CUDA-configured consumer" below and open item 1).

### Step 1: the plan's shadowing claim, tested

Installs, all HIP (TheRock ROCm 10.2, HIP 7.17.26434), in isolated colcon workspaces in the job directory:
- **ns**: cuda_blackboard at f12be44 (namespaced `cuda_blackboard/cuda_runtime_compat.hpp`, `#ifndef`-guarded).
- **shim**: a prototype of the autoware_cuda scheme on top of f12be44: upstream's `#include <cuda_runtime_api.h>` / `<cuda_runtime.h>` restored in all 11 files (`git checkout e4e1206 -- <file>`, so the public headers equal upstream's), `cuda_runtime_compat.hpp` removed, `hip/include/{cuda_runtime.h,cuda_runtime_api.h,cuda_blackboard_hip_compat.h}` (the same 42 mappings, plain `#define`s; each stand-in includes the mapping header, then `<hip/hip_runtime.h>` / `<hip/hip_runtime_api.h>`, exactly like autoware_cuda's), installed to `include/cuda_blackboard/hip` and exported only by the HIP branch (`install(DIRECTORY hip/include/ ...)`, `ament_export_include_directories(include/${PROJECT_NAME}/hip)`, `GPU_RUNTIME_INCLUDE_DIRS` pointing at it for the package's own build). It built with the same 11 `-Wunused-result` warnings as the port.
- **chain**: the shim prototype with each stand-in made chainable (a unique include guard, then `#include_next <cuda_runtime.h>` under `__has_include_next`, else the HIP header). This tests whether the shim scheme can be rescued; it is not autoware_cuda's scheme.
- **autoware_cuda_utils**: the autoware_cuda fork `moat-port` at 9c62b4e, `-DAUTOWARE_CUDA_USE_HIP=ON`, `autoware_cmake` 9849ad2 (`autoware_tensorrt_common` COLCON_IGNOREd in the scratch clone).

The consumer (`agent_space/consumer/shim_consumer`, not committed) is an `ament_cmake_auto` package with `-Wall -Wextra -Wpedantic -Werror`, using `ament_auto_find_build_dependencies` / `ament_auto_add_executable`. It has one source built twice: as `.cpp` by g++ 13.3, and copied to `.hip` (`enable_language(HIP)`, SDK `clang++`, `--offload-arch=gfx942`). The source includes `<cuda_runtime.h>` first and calls `cudaMalloc`/`cudaDeviceSynchronize` (names only the consumer's own stand-in maps). It then includes `cuda_adaptation.hpp`, `cuda_blackboard_subscriber.hpp`, `cuda_image.hpp`, `cuda_pointcloud2.hpp` and `cuda_unique_ptr.hpp`, and calls `cuda_blackboard::make_unique<std::uint8_t[]>(16)`, copies it back and declares a `cudaEvent_t`. With autoware_cuda_utils it also calls `autoware::cuda_utils::makeCudaStream()` and `make_unique<float[]>(4)`. The consumer's own stand-in (`hip_full`: the 53-name union of both packages' names plus two of its own, `cudaDeviceSynchronize` and `cudaMemset`, 55 names (corrected by Review 2026-12-01; `cudaMalloc` is also one of autoware_cuda_utils's); `hip_partial`: 10 of cuda_blackboard's names plus the consumer's three) is exported either through an INTERFACE target (`target_include_directories(... SYSTEM INTERFACE ...)` linked to the executables, the way autoware_cuda exports its own) or with `include_directories(SYSTEM ...)`. Which `cuda_runtime.h` each TU resolves was read from `-H` runs of the exact compile commands (`compile_commands.json`). Driver: `<job>/scripts/consumer_variant.sh`; logs `agent_space/cv/step1*.log`.

| consumer | ns (f12be44) | shim prototype | chain |
|---|---|---|---|
| 1. own full stand-in, INTERFACE target | pass | **fail**: cuda_blackboard's stand-in wins in both TUs; `cudaMalloc`, `cudaDeviceSynchronize` undeclared | pass |
| 2. own full stand-in, `include_directories` | pass | pass (consumer's wins; cuda_blackboard's mapping never included, the superset covers it) | pass |
| 3. own partial stand-in, INTERFACE target | pass | **fail** (as 1) | pass |
| 4. own partial stand-in, `include_directories` | pass | **fail**: the consumer's wins; `cudaEvent_t`, `cudaMemcpyAsync`, `cudaMemcpyHostToDevice` undeclared in `cuda_adaptation.hpp` | **fail** (as shim) |
| 5. no own stand-in, links autoware_cuda_utils | pass | **fail**: cuda_blackboard's stand-in hides autoware_cuda_utils's; `cudaHostAlloc`, `cudaHostAllocDefault`, `cudaMalloc`, `cudaStreamDefault` undeclared in `autoware/cuda_utils/cuda_unique_ptr.hpp` and `stream_unique_ptr.hpp` | pass |
| 6. own full stand-in (INTERFACE) + autoware_cuda_utils | pass | **fail** (1 and 5 together) | pass |
| 7. own full stand-in (`include_directories`) + autoware_cuda_utils | pass | pass | pass |

Every variant that built ran on the GPU, rc 0, `consumer OK`, in both TUs. The g++ `.cpp` TU and the clang `.hip` TU resolved the same headers in every variant.

**Layout caveat (Review 2026-12-01):** this table links autoware_cuda_utils with a separate `target_link_libraries` and leaves it out of package.xml. With `<depend>autoware_cuda_utils</depend>` and ament_auto (the documented way), Jazzy's `ament_target_dependencies` (`ament_target_dependencies.cmake:131-149`) puts the INTERFACE include directories of target-exporting dependencies first, as PRIVATE dirs, and only then the target-less ones such as cuda_blackboard. autoware_cuda_utils's stand-in then wins. Rerun by the review in that layout: variant 5 fails for shim (autoware_cuda_utils's stand-in breaks cuda_blackboard's headers, 33 errors) and for chain (autoware_cuda_utils's stand-in does not chain), and passes for ns and 2fb09b1. Variant 6 fails for every scheme, because autoware_cuda_utils's stand-in hides the consumer's own (`cudaDeviceSynchronize` undeclared), whatever cuda_blackboard does. So the claims below that "the chain avoids 1, 3, 5 and 6" and that "only the namespaced header passes all seven" hold for the `target_link_libraries` layout only. Variant 5 fails under the shim scheme in both layouts, in opposite directions, and passes with the namespaced header in both.

Why the order goes this way (for target-less packages and separately linked targets): cuda_blackboard exports no CMake target, so `ament_target_dependencies` (which `ament_auto_add_executable` uses) adds its exported include directories as the consumer target's own include directories. These come before the INTERFACE include directories of linked targets (the consumer's own stand-in library, `autoware_cuda_utils::autoware_cuda_utils`). So a cuda_blackboard stand-in is searched first unless the consumer uses `include_directories()`. In that case the consumer's stand-in comes first and must map every name cuda_blackboard's headers use. With the ns header, the consumer's `#include <cuda_runtime.h>` resolved to its own stand-in (variants 1-4, 6, 7) or autoware_cuda_utils's (5), and cuda_blackboard's headers got their mapping from `cuda_runtime_compat.hpp` in every case.

Conclusion: the plan's claim holds, and the more consequential case is variant 5. There, a cuda_blackboard stand-in breaks autoware_cuda_utils's own headers, or (ament_auto layout, see the caveat above) autoware_cuda_utils's stand-in breaks cuda_blackboard's. The `#include_next` chain avoids 1, 3, 5 and 6 but not 4, and it only works while every other stand-in on the path also chains. Only the namespaced header passes all seven.

### CUDA-configured consumer of the HIP build (the case autoware_cuda found)

No nvcc on this host. The CUDA 12.8 wheels (`nvidia_cuda_nvcc_cu12-12.8.93`, sha256 2d6dc36f..., and `nvidia_cuda_runtime_cu12-12.8.90`, adade8dc..., copied from the 2026-11-30 autoware_cuda job) contain the headers, cudart and ptxas but no `nvcc` driver. They were assembled into `<job>/deps/cuda-12.8` with a version-only `nvcc` stub, so `find_package(CUDA)` succeeds (`Found CUDA: <job>/deps/cuda-12.8 (found version "12.8")`) and only the configure step and the g++ TU are real. Consumer: `-DCONSUMER_CUDA=ON` (`find_package(CUDA REQUIRED)` + `include_directories(SYSTEM ${CUDA_INCLUDE_DIRS})`, then `ament_auto_find_build_dependencies()`), no stand-in of its own, `.cpp` only.
- ns: **fails to compile**. The consumer's `<cuda_runtime.h>` is CUDA's real one, and `cuda_runtime_compat.hpp` (with `__HIP_PLATFORM_AMD__` from `hip::host`) then pulls in HIP: `amd_hip_vector_types.h: error: redefinition of 'uchar1 make_uchar1(unsigned char)'` and the rest.
- shim and chain: CUDA's real headers win (its include directories come first), so cuda_blackboard's inline calls compile against the CUDA runtime. In this test the link failed only because the consumer did not link cudart (`undefined reference to cudaGetErrorName`). The review relinked the shim-scheme object with the wheel's `libcudart.so`: rc 0, and `ldd` shows `libcudart.so.12`, `libamdhip64.so.7` and `libcuda_blackboard.so` together, so the silent link is measured, not inferred.

So under the kept scheme this misconfiguration stops at compile time, if with an unhelpful message. Under the shim scheme it can link silently, which is what autoware_cuda's backend check exists to stop. Step 2 adds the check only together with the switch, so none was added. See open item 1.

### Step 3: guards dropped (2fb09b1)

`[ROCm] Map CUDA runtime names to HIP without #ifndef guards`: `include/cuda_blackboard/cuda_runtime_compat.hpp` only, +1/-86. Every `#ifndef X` / `#define X Y` / `#endif` became `#define X Y`, and the file comment now says another header that maps a name to the same HIP name can be included with it.
- **Expansions against autoware_cuda** (`autoware_cuda_utils/hip/include/cuda_runtime_hip_compat.h` at 9c62b4e): 23 names are mapped by both, and **all 23 expand identically**: `cudaError_t`, `cudaFree`, `cudaFreeAsync`, `cudaFreeHost` (-> `hipHostFree` in both), `cudaGetDeviceCount`, `cudaGetErrorName`, `cudaGetErrorString`, `cudaMallocFromPoolAsync`, `cudaMemAllocationTypePinned`, `cudaMemLocationTypeDevice`, `cudaMemPoolAttrReleaseThreshold`, `cudaMemPoolCreate`, `cudaMemPoolProps`, `cudaMemPoolSetAttribute`, `cudaMemPool_t`, `cudaMemsetAsync`, `cudaStreamCreate`, `cudaStreamCreateWithFlags`, `cudaStreamDestroy`, `cudaStreamNonBlocking`, `cudaStreamSynchronize`, `cudaStream_t`, `cudaSuccess`. No name differs, so there was nothing to fix. The 19 names only cuda_blackboard maps: the event API, `cudaMemcpy*`, `cudaMemcpyKind`, `cudaMallocHost` (-> `hipHostMalloc`), `cudaMemPoolDestroy`, `cudaGetLastError`, `cudaStreamGetDevice`, `cudaStreamLegacy`, `cudaStreamWaitEvent`.
- **hipify check** (the SDK's `hipify-perl`, which reports HIP 7.14 tables): 40 of the 42 expansions are hipify's. hipify-perl has no mapping at all for `cudaEventWaitDefault` and `cudaStreamGetDevice` ("unsupported HIP identifier"). Both HIP names exist in HIP 7.17 (`hipEventWaitDefault`, `hipStreamGetDevice`). The planner's "using hipify's expansion" therefore holds for 40, and the header comment makes no hipify claim.
- **Both mapping headers in one TU** (`agent_space/step3/both_{cbb_first,acu_first}.cpp`): includes `cuda_blackboard/cuda_runtime_compat.hpp` and autoware_cuda_utils's `cuda_runtime_hip_compat.h` in either order, then both packages' `cuda_unique_ptr.hpp`. It calls `cudaStreamCreateWithFlags`, both `make_unique<float[]>(8)`, `cudaMallocHost`/`cudaFreeHost` and `cudaStreamSynchronize`/`cudaStreamDestroy`. Compiled with `g++` and with SDK `clang++ -x hip --offload-arch=gfx942`, each at `-std=c++17` and `-std=c++20`, all with `-Wall -Wextra -Wpedantic -Werror -D__HIP_PLATFORM_AMD__=1`, linked against the 2fb09b1 `libcuda_blackboard.so`: **8/8 rc 0**, and the four binaries run rc 0 on the GPU. (`clang++ -x hip` alone does not predefine `__HIP_PLATFORM_AMD__`; CMake's `hip::host` and hipcc pass it, so the hand compiles pass it too.)
- **What the guards changed** (`agent_space/step3/conflict.cpp`, `typedef_*.cpp`, `-fsyntax-only -Werror`, g++ and clang HIP, the header's directory passed with `-I`): a TU that does `#define cudaMemcpyKind int` before including the header compiled silently with f12be44 (the guard kept `int`), and now fails with `"cudaMemcpyKind" redefined [-Werror]` / `'cudaMemcpyKind' macro redefined [-Werror,-Wmacro-redefined]`. A consumer that spells aliases as `typedef hipStream_t cudaStream_t;` / `using cudaEvent_t = hipEvent_t;`, before or after the header, compiles with both versions.
- **Library unchanged**: `g++ -E -P` of all 10 `src/*.cpp` with the build's own `CXX_DEFINES`/`CXX_INCLUDES`, f12be44 vs 2fb09b1 copied to the same path: byte-identical. The only `cuda*` tokens left after preprocessing are inside a log string literal (`cuda_blackboard_subscriber.cpp:40`).
- **Consumer matrix against the 2fb09b1 install**: variants 1-7, all pass and run (`agent_space/cv/step1_new.log`).
- `pre-commit run --all-files` (upstream config, clang-format v23.1.2, node 22.11.0, `PRE_COMMIT_HOME=<job>/precommit-cache`): every hook passes. `python3 utils/prose.py` on the commit message: clean. `python3 utils/jargon.py --port cuda_blackboard`: clean.

### Build and tests at 2fb09b1 (porter check before the push; the validator repeats this from an empty workspace)

```
source <job>/env.sh   # ros2_jazzy setup, ROCM_SDK=$(rocm-sdk path --root), LD_LIBRARY_PATH, ROS_LOCALHOST_ONLY=1, ulimit -c 0
colcon build --event-handlers console_direct+ --base-paths <fork clone> --packages-up-to cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$ROCM_SDK;<job>/deps/prefix" -DPython3_EXECUTABLE=$FLEET_VENV/bin/python
timeout 1800 colcon test --base-paths <fork clone> --packages-select cuda_blackboard --event-handlers console_direct+ --ctest-args --repeat until-fail:20
colcon test-result --verbose --test-result-base build/cuda_blackboard
```
Build rc 0, `cuda was not found, building cuda_blackboard with HIP 7.17.26434`, and the warnings are only the 11 known `-Wunused-result` sites. Tests rc 0: `100% tests passed, 0 tests failed out of 3`, 60 `[  PASSED  ]`, 0 `[  SKIPPED ]`, `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`, 30.2 s.

### Environment (job directory only; nothing shared on the host was modified)

- ROCm: `$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx942]==10.2.0'`, `rocm-sdk init`. `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`, `rocm-sdk version` 10.2.0, `hipconfig --version` 7.17.26434. No PyTorch involved.
- **Compiler the package build invokes: `/usr/bin/c++` = GNU g++ 13.3.0** for every TU (`-D__HIP_PLATFORM_AMD__=1` from `hip::host`). hipcc is located by hip-config but never invoked. The SDK's `lib/llvm/bin/clang++` (AMD clang 24.0.0git) compiled only the consumers' `.hip` TUs.
- Copied, not moved, from the 2026-11-25 job `mi300c-20261125-132424-merge-cuda-blackboard-prompt`: `ros2_jazzy/install` (152 packages, Jazzy from source, vision_opencv a56ad9a, negotiated eac198b) and `deps/prefix` (Boost 1.83 headers, OpenCV 4.6.0). 295 text files in the copies held the old job path (setup scripts, `.pc`, shebangs, `cv_bridge-extras.cmake`, `boost_headers-config.cmake`); `sed` rewrote them in the copy only, and no binary held it. Re-verified by use: the builds, the tests and every consumer above ran against the copies. The pre-commit cache was not reused (absolute paths in its environments); pre-commit rebuilt it in the job directory.
- Python tooling in the job venv: `colcon-common-extensions vcstool empy==3.3.4 lark catkin_pkg pyyaml pytest flake8 pydocstyle numpy setuptools pre-commit`.
- Device: `name='AMD Instinct MI300X' arch=gfx942:sramecc+:xnack- CUs=38 mem=24.0 GiB warpSize=64 pciBus=38 (0x26)`, BDF 0000:26:00.0 = `amd-smi` GPU 8, `ACCELERATOR_PARTITION: CPX`, `MEMORY_PARTITION: NPS1`.

### Open for Jeff (nothing below was decided here)

1. **Backend check, yes or no?** The kept namespaced header turns a CUDA-configured consumer of a HIP build into a compile error deep in HIP's vector-type header. A configure-time check in `cmake/cuda_blackboard-hip-extras.cmake` (installed only by the HIP build) would make that a clear message naming the cause, as autoware_cuda's `check_gpu_backend.cmake` does: a `FATAL_ERROR` when the consumer has `CUDA_FOUND`, `CUDAToolkit_FOUND` or the CUDA language, checked at `find_package` and deferred to the end of the directory. About 20 lines, HIP install only. Not added, because the instructions tie it to the switch. Rule whether to add it.
2. **DCO and the squash.** 2fb09b1 has no `Signed-off-by` (an agent does not sign off for you). The upstream PR therefore needs another PR-prep squash of f12be44 + 2fb09b1 into one signed commit with the updated draft message below, as on 2026-11-30: your forced update of `moat-port`, then `squash-carry-forward`. Order: review, gfx942 and gfx1201 validation and the nvcc recheck must all exist at 2fb09b1 first, or `squash-carry-forward` carries nothing. The squash also replaces 2fb09b1's body, which overstates when a conflict is reported (Review 2026-12-01, finding 1) and must not be published as written.
3. **Fork review PR AMD-Ecosystem/cuda_blackboard#1** now shows 2fb09b1. Your approval there was given at f12be44 and has to be renewed after this round.
4. **For the autoware_cuda records (not changed here).** autoware_cuda_utils's stand-in is exposed in the same way. Any package that puts another `cuda_runtime.h` stand-in ahead of it on a consumer's include path (variant 5 with the shim prototype is one example) hides its 34-name mapping from autoware_cuda_utils's own installed headers. Conversely, when autoware_cuda_utils is consumed through ament_auto or `ament_target_dependencies`, its stand-in comes first and hides a consumer's own target-exported stand-in (Review 2026-12-01, variant 6 under `<depend>` fails with cuda_blackboard at f12be44 or 2fb09b1 alike). With cuda_blackboard on the namespaced header, the two packages coexist in both layouts when the consumer has no stand-in of its own (variant 5).

### Lesson for cuda-to-rocm: a `cuda_runtime.h` stand-in exported by a library competes with every other one on the consumer's include path

For `build-headers-macros.md` (next to the compat-header advice). When a library's installed headers include `<cuda_runtime.h>` and the HIP build exports a directory holding a stand-in `cuda_runtime.h` that maps only the library's own CUDA names, the consumer's compiler opens exactly one `cuda_runtime.h`: the first in include-path order. If the consumer has its own stand-in, or uses a second library that exports one, whichever comes first must map every name that every header in the TU uses. Otherwise either the consumer's code or the other library's headers fail with undeclared `cuda*` names. Which comes first depends on how each dependency is consumed. In ROS 2 Jazzy, `ament_target_dependencies` (used by ament_auto) adds the include directories of dependencies that export CMake targets first, then those of target-less packages, and targets linked separately with `target_link_libraries` come after both. Measured with two ROS 2 packages, a g++ TU and a HIP TU: a consumer of both libraries with no stand-in of its own failed with stand-ins in both layouts (in opposite directions), and passed in both when one library instead included a namespaced header (`<pkg>/cuda_runtime_compat.hpp`) that maps its names with plain `#define`s. The namespaced header protects that library's own headers. It cannot stop another library's stand-in from hiding a consumer's own. Chaining stand-ins with `#include_next` fixes only the layouts where every stand-in that comes first chains. A namespaced header costs one include line per file that used the CUDA header, and needs no cooperation from other packages.

## Install as a dependency

autoware_universe (and any other consumer) builds against this package as source in its colcon workspace. For ROCm, clone `https://github.com/AMD-Ecosystem/cuda_blackboard` at branch `moat-port` into the workspace `src/`, together with `osrf/negotiated` at the commit pinned in `build_depends.repos`, and build with the ROCm prefix visible:

```
colcon build --packages-up-to cuda_blackboard --cmake-args -DCMAKE_PREFIX_PATH=<rocm prefix>
```

The HIP branch is taken when `find_package(CUDA)` fails and `find_package(hip CONFIG)` succeeds, or when `-DAUTOWARE_HIP=ON` asks for it (70c281a). The configure log says which: `AUTOWARE_HIP is ON, building cuda_blackboard with HIP <version>` under the option, `cuda was not found, building cuda_blackboard with HIP <version>` without it (2990b40). **A host with both toolkits builds CUDA by default and HIP with `-DAUTOWARE_HIP=ON`:**

```
colcon build --packages-up-to cuda_blackboard --cmake-args -DCMAKE_PREFIX_PATH=<rocm prefix> -DAUTOWARE_HIP=ON
```

`AUTOWARE_HIP` (default OFF) has the same semantics as autoware_cuda_utils' option (its fork spelled it `AUTOWARE_CUDA_USE_HIP` at bdd6176 and has `AUTOWARE_HIP` at `moat-port` e44f3b9, in a round not yet reviewed; until that round passes, a consumer of a bdd6176 build configured with `-DAUTOWARE_HIP=ON` gets different answers from the two packages; caveat added by Review 2026-12-02, updated by Review 2026-12-03): ON skips `find_package(CUDA)` and takes the HIP branch, and ON with no HIP found stops the configure with "AUTOWARE_HIP is ON, but HIP is not found. Add the ROCm prefix to CMAKE_PREFIX_PATH or set ROCM_PATH." OFF is the earlier behavior: CUDA first, HIP when CUDA is not found, upstream's warning and skip when neither is found. What a consumer gets from a HIP install:
- `cuda_blackboard_LIBRARIES` gains `hip::host`, from the installed `cuda_blackboard-hip-extras.cmake`. That extras file runs `find_package(hip CONFIG REQUIRED PATHS $ENV{ROCM_PATH} /opt/rocm)`, so consumers configure with the same `CMAKE_PREFIX_PATH` or `ROCM_PATH`. `hip::host` carries the HIP include directory and `-D__HIP_PLATFORM_AMD__=1`, and reaches consumers through `ament_auto_find_build_dependencies`, `ament_target_dependencies` or `target_link_libraries(${cuda_blackboard_LIBRARIES})`. `hip::device` is never exported, so g++ consumers get no `--offload-arch`. Since upstream #40 (merged on `moat-fix-39` at 4557a78) the libraries are also exported as CMake targets (`cuda_blackboard::cuda_blackboard` and the two example components, listed in `cuda_blackboard_TARGETS`); on HIP the library target's `INTERFACE_LINK_LIBRARIES` ends in `hip::host`, which the extras file defines before `ament_cmake_export_targets-extras.cmake` loads the targets (the installed `_extras` order is `cuda_blackboard-hip-extras.cmake;check_gpu_backend.cmake;ament_cmake_export_dependencies-extras.cmake;...;ament_cmake_export_targets-extras.cmake`). A consumer, ament or plain CMake, that links `cuda_blackboard::cuda_blackboard` therefore needs only the ROCm prefix on `CMAKE_PREFIX_PATH`. Building the package now needs `autoware_cmake` in the workspace or on the prefix path (upstream's new `buildtool_depend`; tested with autowarefoundation/autoware_cmake 531cde9).
- The installed headers include `cuda_blackboard/cuda_runtime_compat.hpp` in place of `<cuda_runtime_api.h>` / `<cuda_runtime.h>`. On HIP it includes `<hip/hip_runtime_api.h>` and maps the 42 CUDA runtime names this package uses with plain `#define`s (the header itself is the list; the Planner section's "Compat-header alias list" has the same names but still describes the `#ifndef` guards removed in 2fb09b1, and "hipify's expansion" there holds for 40 of the 42; expansions are identical to autoware_cuda's for the 23 names both map). The package installs **no** `cuda_runtime.h` stand-in, so a consumer's `#include <cuda_runtime.h>` still resolves to the consumer's own stand-in or autoware_cuda_utils's, and nothing of this package can hide it. A consumer header that maps one of these names to the same HIP name coexists silently in either include order. A different expansion is reported as a macro redefinition (an error under `-Werror`) only when the later definition is in a non-system file. ament passes this package's include directory as `-isystem`, so when this package's header is included after a conflicting definition (the consumer's own or another package's), or a conflicting system header comes after it, the conflict is silent and the last definition wins (narrowed by Review 2026-12-01b, measured with g++ 13.3 and clang, both orders, `-I`/`-isystem`). A `typedef`/`using` spelling of `cudaStream_t` or `cudaEvent_t` also coexists.
- Consumers compiling HIP-language TUs get `__HIP_PLATFORM_AMD__` from `hip::host` (CMake) or hipcc. A bare `clang++ -x hip` does not predefine it, and the header then takes its CUDA branch.
- **Backend check (de6abeb), on both backends.** The installed `share/cuda_blackboard/cmake/check_gpu_backend.cmake` sets `cuda_blackboard_USE_HIP` (TRUE for a HIP build, FALSE for CUDA), so consumers can key their backend off the package. It stops a consumer's configure with a `FATAL_ERROR` when the consumer is set up for the other backend. On a HIP install that means the consumer has `CUDA_FOUND` or `CUDAToolkit_FOUND`, or has enabled the CUDA language, and the message names which; without the check, such a consumer that also puts the CUDA headers on its include path sees both runtimes and fails to compile inside HIP's vector-type header. On a CUDA install it means the consumer set `AUTOWARE_HIP` or enabled HIP, and the message says to rebuild cuda_blackboard with `-DAUTOWARE_HIP=ON` or configure the consumer for CUDA (70c281a; the check reacted to `AUTOWARE_CUDA_USE_HIP` before). The check runs at `find_package` and again at the end of the consumer's directory (`cmake_language(DEFER)`, CMake 3.19 or newer; older CMake gets only the immediate check), because `autoware_package()` finds dependencies before a consumer calls `find_package(CUDA)`. The recorded backend is baked into the check, so it also holds when the package is found inside a function. Detection and timing are the same as autoware_cuda_utils' `check_gpu_backend.cmake`, so an autoware_universe consumer gets the same answer from both packages once autoware_cuda's rename of its option to `AUTOWARE_HIP` lands (bdd6176 reacted to `AUTOWARE_CUDA_USE_HIP`, e44f3b9, not yet reviewed, reacts to `AUTOWARE_HIP`; updated by Review 2026-12-03; its HIP-build message also varies its remedy with the option, this package's does not). Only one message appears, because the first `FATAL_ERROR` ends the configure; it comes from the first package whose check sees CUDA, and a package found after the consumer's `find_package(CUDA)` stops it at once, before any deferred check runs (corrected by Review 2026-12-01b). So an autoware_universe consumer of a ROCm build must skip its `find_package(CUDA)`/`find_package(CUDAToolkit)`/`enable_language(CUDA)`, for example by keying off `cuda_blackboard_USE_HIP` or `autoware_cuda_utils_USE_HIP`. On a host with both toolkits, build cuda_blackboard with `-DAUTOWARE_HIP=ON` for HIP consumers; a consumer configured with `-DAUTOWARE_HIP=ON` against the default (CUDA) build stops at configure.
- With a pip ROCm SDK, installed executables need `$ROCM_SDK/lib` on `LD_LIBRARY_PATH` (`libcuda_blackboard.so` NEEDs `libamdhip64.so.7`; ROS executables carry no RUNPATH).
- The `hipStreamLegacy` workaround is internal (`src/cuda_blackboard_subscriber.cpp`); the deprecated stream-less subscriber constructors work on HIP.

### Squashed commit message and PR body (draft for the PR-prep squash of f12be44 + 2fb09b1 + de6abeb + 70c281a + 2990b40 into one commit; replaces the earlier drafts)

`python3 utils/prose.py` and `python3 utils/jargon.py` on this text: clean (re-run after every edit). The squash's tree must equal the validated head. The Test Plan names the platforms that must be validated at that head (gfx942, gfx950 and gfx1201), its CUDA sentence needs the nvcc recheck at that head, and its both-toolkits sentence is the gfx950 evidence of Porter 2026-12-02; at 2990b40, Porter 2026-12-03 repeated the builds (default CUDA, HIP with the option) and the 20x tests with the option need the gfx950 validation at that head (corrected by Review 2026-12-03, which said they had been repeated; updated by Porter 2026-12-02 for the `AUTOWARE_HIP` option: no wording now presents the option as belonging only to other packages; Porter 2026-12-03 folded in 2990b40, the status line that says whether the option or a missing CUDA chose HIP). Show it to Jeff before the squash (ruling of 2026-12-01). Compared with 2fb09b1's body, this text says only what the measurements showed about plain macros. ament passes this package's include directory as a system directory, so a conflicting mapping in another header can go unreported. It no longer claims that dropping the guards makes conflicts visible.

````
feat: support AMD GPUs through HIP on ROCm

cuda_blackboard only builds when CUDA is found, so it cannot be used on AMD GPUs. The package has no device code: every CUDA call is a runtime API call made from host C++, and each one has a direct HIP equivalent.

When find_package(CUDA) fails, CMakeLists.txt now looks for HIP (find_package(hip CONFIG), also searching ROCM_PATH and /opt/rocm) and, if found, builds the same targets linked against hip::host. Nothing goes through a device compiler, so the documented colcon build works unchanged on a ROCm host, and a host with CUDA builds with the same compile and link lines and libraries as before. On a host with both toolkits CUDA stays the default, and the new AUTOWARE_HIP option (OFF by default) selects HIP: it skips find_package(CUDA), and configuration fails with a message saying to add the ROCm prefix to CMAKE_PREFIX_PATH or set ROCM_PATH when HIP is not found. The configure log says whether HIP was selected by the option or because CUDA was not found. On HIP the installed package configuration adds hip::host to the exported libraries, so consumers get the HIP include path and __HIP_PLATFORM_AMD__; it does not export hip::device, whose device-compilation flags a plain C++ compiler rejects.

A new installed header, cuda_blackboard/cuda_runtime_compat.hpp, includes cuda_runtime.h on CUDA. On HIP it includes hip/hip_runtime_api.h and maps the CUDA runtime names this package uses to their HIP equivalents with plain macros. Another header that maps a name to the same HIP name can be included with it. A header that maps a name differently is not always reported: compilers do not diagnose a macro redefinition inside a system header, and ament consumers get this package's include directory as a system directory. The new header replaces the CUDA includes in the headers, sources and tests. It is a namespaced header rather than a cuda_runtime.h stand-in on the include path because this package's include directory is exported to every consumer: a stand-in there would compete with a consumer's own cuda_runtime.h stand-in, or with another dependency's, and whichever came first would have to map every name used in the translation unit.

The installed package also records the backend it was built with. On both backends it carries a configuration extra, check_gpu_backend.cmake, that sets cuda_blackboard_USE_HIP (TRUE for a HIP build, FALSE for a CUDA build). It stops a consumer's configuration with a message when the consumer is set up for the other backend. For a HIP build that means CUDA_FOUND, CUDAToolkit_FOUND or the CUDA language, and the message names which. For a CUDA build it means the HIP language or AUTOWARE_HIP, and the message says to rebuild cuda_blackboard with -DAUTOWARE_HIP=ON. Without the check, a consumer that puts the CUDA headers on its include path against a HIP build fails to compile deep inside the HIP headers. The check runs when the package is found and again at the end of the consumer's directory, because packages usually look for CUDA after finding their dependencies; the deferred check needs CMake 3.19. A CUDA build otherwise compiles and links exactly as before, and its installed configuration only gains this file.

On HIP, an event recorded on hipStreamLegacy crashes the next hipStreamWaitEvent that waits on it. The subscriber records its consumer-completion event on the legacy stream when it was given no stream or the legacy default stream, so on HIP it now records on the null stream, which is HIP's legacy default stream with the same blocking semantics. The upstream tests always pass a created stream and do not reach this path.

The README notes that AMD GPUs are supported through HIP on ROCm, how to select HIP on a host with both toolkits, and what cuda_blackboard_USE_HIP means.

This change was written with the assistance of an AI coding agent.

Test Plan:

On an AMD Instinct MI300X (gfx942) and an AMD Radeon AI PRO R9700 (gfx1201), with ROCm 10.2 and ROS 2 Jazzy, the configure log reports the HIP build and all tests pass 20 times in a row:

```
colcon build --packages-up-to cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=<rocm prefix>
colcon test --packages-select cuda_blackboard --event-handlers console_direct+ --ctest-args --repeat until-fail:20
colcon test-result --verbose --test-result-base build/cuda_blackboard
```

On an AMD Instinct MI355X (gfx950) host that also has CUDA 12.8, the same first command builds with CUDA, and the build with the option takes the HIP branch and passes the same tests 20 times in a row:

```
colcon build --packages-up-to cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=<rocm prefix> -DAUTOWARE_HIP=ON
```

With -DAUTOWARE_HIP=ON and no ROCm prefix, configuration in a fresh workspace stops with the message.

A subscriber built with the constructor that takes no stream received 1000 PointCloud2 messages in the same process with no data mismatch. Consumer packages built with -Werror against the installed package build and run: one with its own cuda_runtime.h stand-in, and one that also uses another package's. A consumer that finds CUDA, before or after finding cuda_blackboard, stops at configure with the message, and so does a consumer that enables HIP or sets AUTOWARE_HIP against a CUDA build. With CUDA 12.8 the same colcon build takes the CUDA branch and compiles with no warnings.

Signed-off-by: Jeff Daily <jeff.daily@amd.com>
````

## Review 2026-12-01 (reviewer role, linux-gfx942 fleet job; delta f12be44...2fb09b1)

Scope: `git diff f12be44...2fb09b1` (one commit, `include/cuda_blackboard/cuda_runtime_compat.hpp`), plus the porter's records of the round: step-1 evidence, Install as a dependency, the squash draft and the lesson. This job wrote the delta, so the pr-review skill ran with three independent child agents that did not write it: (a) the code and commit, (b) the step-1 experiment, rerun in the porter's layout and in the `<depend>` layout, (c) the records and drafts. The reviewer re-checked each finding below: the `-isystem` silence (rerun, rc 0 with the header via `-isystem`, rc 1 via `-I`), the consumer compile command (cuda_blackboard's include directory is `-isystem`), and Jazzy's `ament_target_dependencies.cmake:131-149` ordering.

**Verdict: review-passed.** The code delta is correct. The CUDA branch is byte-identical; no conflicting definition of any of the 42 names exists in HIP 7.17, the Jazzy install or autoware_cuda_utils (the 23 shared names expand identically). The 10 library TUs and 3 of the 4 tests preprocess identically before and after (`test_start_worker_thread`, Agnocast-only, was not built). Both mapping headers build together under `-Werror` in both orders with g++ and clang HIP and run. The decision to keep the namespaced header holds, and is stronger after (b): the shim scheme fails the two-package consumer in both layouts, and the namespaced header passes it in both. All findings were in records and in the 2fb09b1 commit body, not in code. The reviewer corrected the records in place (each correction says "Review 2026-12-01").

Findings (all verified; corrections applied where a record could carry them):
1. **"A conflicting mapping is reported as a macro redefinition" is true only through `-I`.** ament passes the package's include directory as `-isystem`, and GCC and clang do not diagnose redefinitions inside system headers. So with a conflicting mapping in another system header, the last definition wins silently. Dropping the guards changes which definition wins, not whether the conflict is reported. Corrected in the porter outcome, step 3, Install as a dependency and the squash draft (the claim was removed from the draft). **The 2fb09b1 commit body carries the same overstatement.** It can only change through a history rewrite, so it must be replaced by the ruled PR-prep squash and not published as written (added to open item 2).
2. **2fb09b1's second Test Plan command cannot be reproduced as written** (`both.cpp` is not given and the second header is not named). The squash draft does not carry it; it goes away with finding 1's squash.
3. **The include-order explanation, the "chain avoids 1, 3, 5, 6" and "only ns passes all seven" claims, and open item 4 held for one consumer layout only.** With `<depend>autoware_cuda_utils</depend>` (ament_auto), target-exporting dependencies come first. Rerun: shim and chain fail variant 5, and ns/2fb09b1 pass it; variant 6 fails for every scheme because of autoware_cuda_utils's stand-in. A layout caveat was added to the step-1 table, and open item 4 was extended.
4. **The lesson overstated the ordering rule and the "all seven" result.** It was rewritten to the measured facts: the order depends on how each dependency is consumed, and a namespaced header protects only its own library's headers.
5. **Counts:** `hip_full` is the 53-name union plus two consumer names (not three; `cudaMalloc` is autoware_cuda_utils's). Corrected.
6. **The Install section pointed at the Planner alias list, which still describes the `#ifndef` guards.** The pointer now names the header and says what in that list is out of date.
7. **Open item 2 did not state the order before the squash** (review, both validations and the nvcc recheck at 2fb09b1, then the squash). Added.

Also measured by (b): the CUDA-configured consumer of the shim scheme links silently once cudart is linked (`ldd`: `libcudart.so.12`, `libamdhip64.so.7`, `libcuda_blackboard.so` together). The porter section now records that measurement in place of the inference.

## Validation 2026-12-01 (validator role, linux-gfx942 fleet job, at 2fb09b19127fdbd443256e62a508b35d165f8755)

Result: **pass at 2fb09b1** (`moat-port`, built from `projects/cuda_blackboard/src` into an empty workspace `<job>/ws_val`, tracked tree clean). This is the full recipe of the 2026-11-25 gfx942 validation, not a carry-forward. It adds the 1000-message no-stream subscriber check and the step-1 consumer from "Porter 2026-12-01" against the installed package.

**Device: one CPX-mode partition of an AMD Instinct MI300X, not a whole MI300X.** The pinned device (`HIP_VISIBLE_DEVICES=8`) reports `name='AMD Instinct MI300X' arch=gfx942:sramecc+:xnack- CUs=38 mem=24.0 GiB warpSize=64 pciBus=38` (0x26). That is a **38-CU, 24.0 GiB slice**. `amd-smi` shows BDF 0000:26:00.0 = GPU 8, `ACCELERATOR_PARTITION: CPX`, `MEMORY_PARTITION: NPS1`. wave64.

Environment: as in "Porter 2026-12-01". TheRock ROCm 10.2.0 wheels in the job venv; `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`; HIP 7.17.26434. **Compiler invoked: `/usr/bin/c++` -> `/usr/bin/x86_64-linux-gnu-g++-13`, g++ 13.3.0** (`CMAKE_CXX_COMPILER:FILEPATH=/usr/bin/c++`); hipcc and amdclang++ are not invoked by the package build. ROS 2 Jazzy, Boost and OpenCV come from the copies of the 2026-11-25 job, re-verified by this run. Every GPU run used `ulimit -c 0` and `timeout`.

### Build and gate tests (wrapped in `utils/timeit.sh`; scripts `<job>/scripts/val_build.sh`, `val_test.sh`)

```
colcon build --event-handlers console_direct+ --base-paths <fork clone> --packages-up-to cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$ROCM_SDK;<job>/deps/prefix" -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DCMAKE_VERBOSE_MAKEFILE=ON
timeout 1800 colcon test --base-paths <fork clone> --packages-select cuda_blackboard --event-handlers console_direct+ --ctest-args --repeat until-fail:20
colcon test-result --verbose --test-result-base build/cuda_blackboard
```
- Build: rc 0, 24.5 s. `-- cuda was not found, building cuda_blackboard with HIP 7.17.26434`, and the "will not be built" warning does not fire. All 3 libraries and all 3 tests were built. Warnings: only the 11 known `-Wunused-result` sites (`cuda_image.cpp:50,51`, `cuda_pointcloud2.cpp:97,98`, `cuda_mem_pool_context.cpp:66,69,72,75,78`, `cuda_blackboard_subscriber_node.cpp:39`, `test/cuda_test_utils.hpp:29`).
- Tests: rc 0, 31.2 s, `100% tests passed, 0 tests failed out of 3`. ctest `Passed`: test_publish_mailbox 20, test_cuda_blackboard_publisher 20, test_cuda_blackboard_async_publisher 20. gtest: 60 `[  PASSED  ]`, **0 `[  FAILED  ]`, 0 `[  SKIPPED ]`**. `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`.
- Not run: no ament lint test is registered (the same as upstream), and `test_start_worker_thread` exists only in the `ENABLE_AGNOCAST` build, which is scoped out (ruling of 2026-11-23).
- **On the GPU:** `AMD_LOG_LEVEL=3 timeout 300 ./test_cuda_blackboard_publisher`: rc 0, `[  PASSED  ] 2 tests.`, `Enumerated GPU agents = 1`, `Gfx Major/Minor/Stepping: 9/4/2, Device ID: 0x74a1`, 62 `Returned hipSuccess` and 0 errors (hipMemPoolCreate 1, hipMallocFromPoolAsync 3, hipMemsetAsync 3, hipMemcpyAsync 4, hipEventRecord 8, hipStreamWaitEvent 5, hipFreeAsync 3; identical to 2026-11-25).
- **Non-GPU baseline:** upstream `e4e1206` (worktree, same environment) prints "cuda was not found. the cuda_blackboard package will not be built.", builds only `test_publish_mailbox`, and passes it 20/20 (`Summary: 5 tests, 0 errors, 0 failures, 0 skipped`). The port also passes it 20/20: no regression.

### Extra checks (throwaway packages in `<job>/agent_space/`, not committed)

1. **Example pipeline.** `timeout 90 ros2 launch cuda_blackboard example.launch.py image_path:=in.png` with a generated 64x48 RGB PNG (`example/mkpng.py`). An rclpy subscriber (`example/sub.py`) received 3 of 3 messages on `/output_image`, each `64x48 bgr8 step=192 bytes=9216` and byte-identical to the BGR of the input. The subscriber component logged `Received message with resolution: 48 x 64` 7 times. On SIGINT the container logged `process has finished cleanly`, and the log has no error.
2. **Probe** (`probe_ws/src/cbb_probe`, an `ament_cmake_auto` package against the installed package, `-Wall -Wextra -Wpedantic -Werror -Wno-deprecated-declarations`, rewritten from plan.md's item list). Every run was rc 0 with `probe OK (fails=0)`:
   - (a) **No-stream subscriber, 1000 messages**: a subscriber built through the deprecated stream-less constructor (`cudaStreamLegacy`, the path of the `hipStreamLegacy` workaround). Published 1003, received 1000, 0 mismatches (64 KiB seed-patterned payloads, copied back with `hipMemcpy` on the null stream and compared byte by byte), 0 non-device payloads, `hipGetLastError` = hipSuccess after the subscriber was destroyed and the device synchronized. The library printed its expected legacy-stream warning. With a created non-blocking user stream (`hipMemcpyAsync` + `hipStreamSynchronize` in the callback): 1003/1000, 0 mismatches, hipSuccess.
   - (b) Pool. In the full probe (warm), the threshold reads back 1073741824. Holding 50 x 4 MiB: used 200 MiB, reserved 256 MiB. After free + `hipStreamSynchronize(free_stream)` + `hipDeviceSynchronize`: reserved 128 MiB, in both rounds. Mean `make_unique`: 16.6/17.0 us, then 14.8/14.9 us. Cold process, default threshold: the same reservations, 98.4 us (first 50) vs 15.5 us, then 15.2/14.6 us. Cold, `CUDA_BLACKBOARD_MEM_POOL_RELEASE_THRESHOLD_MB=64`: reads back 67108864, reserved after free 0 MiB in both rounds, 98.7/14.5 us then 15.8/21.3 us. This is the same picture as on 2026-11-25 (known `hip-vmheap-unmap-threshold-lost-or-overtrimmed`, performance only).
   - (c) 1 MiB PointCloud2 ROS -> CUDA -> ROS, through the constructor and through the TypeAdapter in both directions: byte-identical; `hipPointerGetAttributes` reports device memory.
   - (d) Every probe run exited 0 (no teardown crash).
3. **Step-1 consumer against the installed package** (`<job>/scripts/consumer_variant.sh <job>/ws_val ...`, log `agent_space/cv/val.log`): all 7 variants (own full or partial stand-in through an INTERFACE target or `include_directories`, with and without autoware_cuda_utils 9c62b4e) configure and build with `-Werror`. Both the g++ `.cpp` and the clang `.hip` executable print `consumer OK`, rc 0, in each (14 of 14). The `<depend>autoware_cuda_utils` layout from Review 2026-12-01, variant 5 (`agent_space/review_step1/cv_dep.sh`): both TUs rc 0, `consumer OK`.

### Other gates

- `python3 utils/jargon.py --port cuda_blackboard`: clean. The README still documents the ROCm build next to the CUDA requirement (lines 6-7).
- `git -C projects/cuda_blackboard/src status --porcelain`: empty, HEAD 2fb09b1.
- CUDA compile at 2fb09b1: **not run here**; this host has no CUDA toolkit (the wheels carry no nvcc driver). It is owed, see below.

## Owed after this round (at 2fb09b19127fdbd443256e62a508b35d165f8755)

### linux-gfx1201 (wave32 gate): revalidate

Done: pass at 2fb09b1, see "Validation 2026-12-01 (linux-gfx1201)" below.

gfx1201 is validated at f12be44. `moatlib.py classify cuda_blackboard f12be44 2fb09b1` gives `class=mixed arch_independent=False` (token count of `cuda_runtime_compat.hpp` differs), so a `source-class` carry-forward is refused. The library's preprocessed TUs are byte-identical, but a `binary-equiv --host-checked` carry-forward would still need the build checked on that host, so run the full recipe:
1. Fork clone at `2fb09b1`. TheRock 10.2.0 wheels in the job venv (`$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx1201]==10.2.0'`, `rocm-sdk init`). Record `rocm-sdk path --root`, the HIP version and `CMAKE_CXX_COMPILER`.
2. ROS 2 Jazzy from source per "Porter 2026-11-25", **vision_opencv pinned to `a56ad9a`**, negotiated eac198b, plus OpenCV 4.6.0 and Boost 1.83 headers in a job prefix if missing. A copy from an earlier job on that host is fine, but relocate absolute paths in the copied text files (setup scripts, `.pc`, shebangs, `cv_bridge-extras.cmake`, `boost_headers-config.cmake`) and re-verify by use.
3. The build, the 20x test set, `AMD_LOG_LEVEL=3` on `test_cuda_blackboard_publisher`, and the upstream `e4e1206` `test_publish_mailbox` baseline, exactly as in "Validation 2026-12-01" above (pass `--base-paths` to `colcon test` too). Required: 60 `[  PASSED  ]`, 0 failed, 0 skipped.
4. Example pipeline, probe (a)-(d) with the 1000-message no-stream subscriber, and the step-1 consumer matrix against the installed package. That needs autoware_cuda_utils (AMD-Ecosystem/autoware_cuda `moat-port`, `-DAUTOWARE_CUDA_USE_HIP=ON`, autoware_cmake 9849ad2, `autoware_tensorrt_common` COLCON_IGNOREd) and `-DCMAKE_HIP_ARCHITECTURES=gfx1201` for the consumer's `.hip` TU. The probe, example and consumer sources are not committed; rewrite them from this section and "Porter 2026-12-01", or copy them from this job if that is reachable.
5. `jargon.py --port cuda_blackboard`, a clean fork tree, then `set-state cuda_blackboard linux-gfx1201 completed`.

### CUDA compile check at 2fb09b1 (mi355 host, real nvcc)

Repeat "CUDA compile check at b76dacb" (2026-11-30 section) at `2fb09b1` against upstream `e4e1206`: the colcon build with CUDA 12.8 (`Found CUDA ... 12.8`, no HIP line, 0 compiler warnings, `flags.make`/`link.txt` identical to upstream, `share/cuda_blackboard/cmake/` byte-identical, exported symbols identical at the same workspace path), plus the consumer TUs against the installed headers with g++ `-std=c++17`/`-std=c++20 -Wall -Wextra -Wpedantic -Werror` and as `.cu` with `nvcc -std=c++17 -Xcompiler -Wall,-Wextra,-Werror`. The delta touches only the HIP branch of `cuda_runtime_compat.hpp` (the `#else` branch is byte-identical, Review 2026-12-01), so identical CUDA objects are expected. The squash draft's CUDA 12.8 sentence depends on this check.

Done 2026-12-01: pass, see "CUDA compile check at 2fb09b1" below.

### Then, for Jeff

Open items 1-3 of "Porter 2026-12-01": the backend-check ruling; the PR-prep squash of f12be44 + 2fb09b1 (signed, with the updated draft, only after both items above pass at 2fb09b1; it also retires 2fb09b1's overstated body); and re-approval on AMD-Ecosystem/cuda_blackboard#1.

## Validation 2026-12-01 (linux-gfx1201) (validator role, linux-gfx1201 fleet job; AMD Radeon AI PRO R9700, gfx1201, wave32, HIP_VISIBLE_DEVICES=3 pinned by the dispatcher)

Result: **pass at 2fb09b19127fdbd443256e62a508b35d165f8755** (`moat-port`, built from `projects/cuda_blackboard/src` into an empty workspace `<job>/ws_val`, tracked tree clean). This was a full revalidation, not a carry-forward, following "Owed after this round" steps 1-5. Every gate count matches the 2026-11-30 gfx1201 run and the 2026-12-01 gfx942 run line for line. The one difference is in probe (b) pool reservations, and it is run-to-run variance, not the delta (see (b)).

**Device.** Probe: `name='AMD Radeon AI PRO R9700' arch=gfx1201 CUs=32 mem=31.9 GiB warpSize=32 pci=0000:06:00.0`. This is the same card and BDF as on 2026-11-30. The AMD log shows `Gfx Major/Minor/Stepping: 12/0/1, Device ID: 0x7551`.

### Environment (job directory only; nothing shared on the host was modified)

- ROCm: `$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx1201]==10.2.0'`, then `rocm-sdk init`. `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`, `rocm-sdk version` 10.2.0, `hipconfig --version` 7.17.26434-0000000. No system ROCm. pip printed the usual resolver complaints about the base env's 10.1 `rocm-sdk-device-*` links. No PyTorch is involved.
- **Compiler the package build invokes: `/usr/bin/c++` -> `/usr/bin/x86_64-linux-gnu-g++-13`, g++ 13.3.0** (`CMAKE_CXX_COMPILER:FILEPATH=/usr/bin/c++`), for every TU (23 compile/link lines in the verbose log, 0 hipcc/clang lines), with `-D__HIP_PLATFORM_AMD__=1` from `hip::host`. hip-config locates hipcc but never invokes it. `libcuda_blackboard.so` NEEDs `libamdhip64.so.7`, which resolves to the job venv's 10.2 SDK. The SDK's `lib/llvm/bin/clang++` (AMD clang 24.0.0git) compiled only the consumer matrix's `.hip` TUs (`--offload-arch=gfx1201`).
- Copied, not moved, from the 2026-11-30 gfx1201 job (`gfx1201-20261130-095510-val-cuda-blackboard-w32-prompt`): `ros2_jazzy/install` (Jazzy from source; that job's source tree has vision_opencv at **a56ad9a** and negotiated at **eac198b**, checked with `git rev-parse`) and `deps/prefix` (OpenCV 4.6.0; Boost 1.83 is the system headers). `sed` rewrote the old job path in 293 text files in the copies, and no binary held it. Re-verified by use: the build, the tests, the launch and every probe and consumer below ran against the copies. The probe, consumer-check and example-pipeline sources were also copied from that job; the step-1 consumer matrix was rewritten (below).
- Python tooling in the job venv: `colcon-common-extensions vcstool empy==3.3.4 lark catkin_pkg pyyaml pytest flake8 pydocstyle numpy setuptools`. cmake 3.31.6, Python 3.11.17, Ubuntu 24.04, MAX_JOBS=24.
- Run environment (`<job>/scripts/env.sh`): Jazzy `setup.bash`, `ROCM_SDK=$(rocm-sdk path --root)`, `LD_LIBRARY_PATH=$ROCM_SDK/lib:<job>/deps/prefix/lib`, `ROS_LOCALHOST_ONLY=1`, and `ulimit -c 0`. Every GPU run was under `timeout`.

### Build and gate tests (wrapped in `utils/timeit.sh`; scripts `<job>/scripts/val_build.sh`, `val_test.sh`)

```
MAKEFLAGS=-j$MAX_JOBS colcon build --event-handlers console_direct+ --base-paths <fork clone> --packages-up-to cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$ROCM_SDK;<job>/deps/prefix" -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DCMAKE_VERBOSE_MAKEFILE=ON
timeout 1800 colcon test --base-paths <fork clone> --packages-select cuda_blackboard --event-handlers console_direct+ --ctest-args --repeat until-fail:20
colcon test-result --verbose --test-result-base build/cuda_blackboard
```
- Build: rc 0, 19.3 s. `-- cuda was not found, building cuda_blackboard with HIP 7.17.26434`, and the "will not be built" warning does not fire. Built: `libcuda_blackboard.so`, both example component libraries and all 3 tests. Warnings: only the 11 known `-Wunused-result` sites (`cuda_image.cpp:50,51`, `cuda_pointcloud2.cpp:97,98`, `cuda_mem_pool_context.cpp:66,69,72,75,78`, `cuda_blackboard_subscriber_node.cpp:39`, `test/cuda_test_utils.hpp:29`).
- Tests: rc 0, total test time 20.2 s, `100% tests passed, 0 tests failed out of 3`. ctest `Passed`: test_publish_mailbox 20, test_cuda_blackboard_publisher 20, test_cuda_blackboard_async_publisher 20. gtest: 60 `[  PASSED  ]`, **0 `[  FAILED  ]`, 0 `[  SKIPPED ]`**. `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`.
- Not run: no ament lint test is registered (the same as upstream), and `test_start_worker_thread` exists only in the `ENABLE_AGNOCAST` build, which is scoped out (ruling of 2026-11-23).
- **On the GPU:** `AMD_LOG_LEVEL=3 timeout 300 ./test_cuda_blackboard_publisher`: rc 0, `[  PASSED  ] 2 tests.`, `Enumerated GPU agents = 1`, `Gfx Major/Minor/Stepping: 12/0/1, Device ID: 0x7551`, 62 `Returned hipSuccess` and 0 other returns. The call counts are hipMemPoolCreate 1, hipMallocFromPoolAsync 3, hipMemsetAsync 3, hipMemcpyAsync 4, hipEventRecord 8, hipStreamWaitEvent 5, hipFreeAsync 3, identical to 2026-11-30 and to gfx942.
- **Non-GPU baseline:** upstream `e4e1206` (a detached worktree, same environment and scripts) prints "cuda was not found.  the cuda_blackboard package will not be built.", builds only `test_publish_mailbox`, and passes it 20/20 (`100% tests passed ... out of 1`, `Summary: 5 tests, 0 errors, 0 failures, 0 skipped`). The port also passes it 20/20: no regression.

### Extra checks (throwaway packages in `<job>/agent_space/`, not committed)

1. **Example pipeline.** `timeout 90 ros2 launch cuda_blackboard example.launch.py image_path:=in.png` with the generated 64x48 RGB PNG (`pipe/mkpng.py`). An rclpy subscriber (`pipe/sub.py`) received 3 of 3 messages on `/output_image`, each `64x48 bgr8 step=192 bytes=9216` and byte-identical to the BGR of the input. The subscriber component logged `Received message with resolution: 48 x 64` 7 times. On SIGINT the container logged `process has finished cleanly`, and the log has no error.
2. **Probe** (`ws/src/cbb_probe`, the 2026-11-30 source unchanged, an `ament_cmake_auto` package against the installed package, `-Wall -Wextra -Wpedantic -Werror -Wno-deprecated-declarations`). Every run was rc 0 with `probe OK (fails=0)`:
   - (a) **No-stream subscriber, 1000 messages** (deprecated stream-less constructor, `cudaStreamLegacy`): published 1003, received 1000, 0 mismatches (64 KiB seed-patterned payloads, copied back with `hipMemcpy` and compared byte by byte), 0 non-device payloads, `hipGetLastError` = hipSuccess after the subscriber was destroyed and the device synchronized. The library printed its expected legacy-stream warning. With a created non-blocking user stream: 1003/1000, 0 mismatches, hipSuccess.
   - (b) Pool. In the full probe (warm), the threshold reads back 1073741824. Holding 50 x 4 MiB: used 200 MiB, reserved 256 MiB. After free + `hipStreamSynchronize(free_stream)` + `hipDeviceSynchronize`, reserved was **256 MiB** in both rounds (128 MiB on 2026-11-30). Mean `make_unique`: 113.8/32.9 us, then 90.1/31.7 us. Cold process, default threshold: reserved after the first free 128 then 256 MiB, 242.8/102.3 us then 31.9/31.4 us. Cold, `CUDA_BLACKBOARD_MEM_POOL_RELEASE_THRESHOLD_MB=64`: reads back 67108864, reserved after free 0 MiB in both rounds, 238.5/124.6 us then 97.8/33.1 us.
     - **The 128-vs-256 MiB difference is variance, not the delta.** Cold `pool` runs repeated against this build kept 128 or 256 MiB after the first free from run to run. A second build of f12be44 (`<job>/ws_f12`, same scripts), with the same probe binary pointed at it by `LD_LIBRARY_PATH` (`ldd` confirmed), gave the same mix: 4 runs each, 2fb09b1 `256,128,256,256` and f12be44 `256,256,128,128` after the first free, and 256 after the second free in every run. Both values stay under the 1 GiB threshold. With the 64 MiB threshold the pool trims to 0 every time. This is the known `hip-vmheap-unmap-threshold-lost-or-overtrimmed` picture and affects performance only. (`utils/codeobj_diff.py ws_f12 ws_val`: 6 of 8 binaries identical. `libcuda_blackboard.so` and the subscriber example differ only in `cuda_check_error<char const(&)[N]>` instantiations whose N is the length of the `__FILE__` path. The two source paths differ in length, so this is a build-path artifact.)
   - (c) 1 MiB PointCloud2 ROS -> CUDA -> ROS, through the constructor and through the TypeAdapter in both directions: byte-identical; `hipPointerGetAttributes` reports device memory.
   - (d) Every probe run exited 0 (no teardown crash).
3. **Consumer check** (`ws/src/cbb_consumer`, the 2026-11-30 source): builds under `-Werror` and prints `consumer OK`, rc 0.
4. **Step-1 consumer matrix against the installed package.** The gfx942 sources were not reachable from this host, so they were rewritten from "Porter 2026-12-01": `<job>/agent_space/consumer` and driver `<job>/scripts/consumer_variant.sh <ws> <label> <STANDIN> <interface|incdir> <none|link|depend>`, with logs in `<job>/agent_space/cv/val.log`. The consumer is an `ament_cmake_auto` package (`-Wall -Wextra -Wpedantic -Werror`). One source is built as `.cpp` by g++ 13.3 and as `.hip` by the SDK clang++ with `--offload-arch=gfx1201` (`-DCMAKE_HIP_ARCHITECTURES=gfx1201`). The source includes `<cuda_runtime.h>` first and uses the names only its own stand-in maps (`cudaMalloc`, `cudaMemset`, `cudaDeviceSynchronize`; with autoware_cuda_utils and no own stand-in, only `cudaMalloc`). It then includes `cuda_adaptation.hpp`, `cuda_blackboard_subscriber.hpp`, `cuda_image.hpp`, `cuda_pointcloud2.hpp` and `cuda_unique_ptr.hpp`. It round-trips 16 bytes through `cuda_blackboard::make_unique<std::uint8_t[]>(16)` with `cudaMemcpy`, and creates and destroys a `cudaEvent_t`. With autoware_cuda_utils it also calls `makeCudaStream()` and `make_unique<float[]>(4)`. `hip_full` is the 53-name union of both packages' mappings (no name expands differently) plus `cudaDeviceSynchronize` and `cudaMemset`, 55 names. `hip_partial` is 10 cuda_blackboard names (not `cudaEvent_t`, `cudaMemcpyAsync` or `cudaMemcpyHostToDevice`) plus the consumer's three. autoware_cuda_utils is AMD-Ecosystem/autoware_cuda `moat-port` at **9c62b4e** (still its tip today), built `-DAUTOWARE_CUDA_USE_HIP=ON` with autoware_cmake 9849ad2 and `autoware_tensorrt_common` COLCON_IGNOREd (`cuda is not found, building autoware_cuda_utils with HIP 7.17.26434`). The `cuda_runtime.h` each TU opens first was read from `-H` runs of the exact `compile_commands.json` commands. cuda_blackboard's include directory is `-isystem`.

   | variant | build | `.cpp` / `.hip` | `cuda_runtime.h` opened (both TUs) |
   |---|---|---|---|
   | 1. own full, INTERFACE target | rc 0 | consumer OK / consumer OK | own `hip_full` |
   | 2. own full, `include_directories` | rc 0 | OK / OK | own `hip_full` |
   | 3. own partial, INTERFACE target | rc 0 | OK / OK | own `hip_partial` |
   | 4. own partial, `include_directories` | rc 0 | OK / OK | own `hip_partial` |
   | 5. none, links autoware_cuda_utils (`target_link_libraries`) | rc 0 | OK / OK | autoware_cuda_utils's |
   | 6. own full (INTERFACE) + autoware_cuda_utils (`target_link_libraries`) | rc 0 | OK / OK | own `hip_full` |
   | 7. own full (`include_directories`) + autoware_cuda_utils | rc 0 | OK / OK | own `hip_full` |
   | 5, `<depend>autoware_cuda_utils</depend>` layout (Review 2026-12-01) | rc 0 | OK / OK | autoware_cuda_utils's |

   That is 14 of 14 executables in variants 1-7, plus 2 of 2 in the `<depend>` layout, all rc 0 on the GPU. This matches the gfx942 run of 2026-12-01.

### Other gates

- `python3 utils/jargon.py --port cuda_blackboard`: clean. It needs a local `moat-port` branch in the fork clone (`git -C projects/cuda_blackboard/src branch moat-port origin/moat-port`); on a fresh detached clone it refuses with "cannot resolve main..moat-port". The README still documents the ROCm build next to the CUDA requirement (lines 6-7).
- `git -C projects/cuda_blackboard/src status --porcelain`: empty, HEAD 2fb09b1. The two temporary worktrees (e4e1206, f12be44) were removed.
- CUDA compile at 2fb09b1: **not run here**. This host has no CUDA toolkit. It is still owed on the mi355 host ("Owed after this round" above).
## CUDA compile check at 2fb09b1 (2026-12-01, linux-gfx950 fleet job; real nvcc, no GPU used or pinned)

This answers "CUDA compile check at 2fb09b1 (mi355 host, real nvcc)" under "Owed after this round (at 2fb09b1...)". It was a compile check only: no lock taken, no stage changed, nothing written to the fork. Result: **pass. The CUDA path did not regress.** At fork `2fb09b19127fdbd443256e62a508b35d165f8755` (the `moat-port` tip, `git ls-remote`), compared with upstream `e4e1206e30e8f119a833ac8b8d33bc04cfd58e5f` (still upstream `main`'s tip, and the fork's base): the compile and link lines are identical, there are 0 compiler warnings in each tree, the installed CMake config, NEEDED list and exported symbols are identical, and every object byte difference is a `__LINE__` immediate, an rcutils logging line number or a `__FILE__` path. Against f12be44 (the squash of the b76dacb tree that passed on 2026-11-30), **all 17 CUDA objects and all 8 linked outputs are byte-identical**, so the 2fb09b1 delta has no effect at all on the CUDA build.

Toolchain: CUDA 12.8 (`/usr/local/cuda/bin/nvcc`, V12.8.93, `cuda_12.8.r12.8/compiler.35583870_0`), g++ 13.3.0 (`/usr/bin/c++`), CMake 3.31.6, Ubuntu 24.04, Python 3.11.17 (job venv), colcon-core 0.21.3. Fresh clones in the job directory: the fork at 2fb09b1 (tracked tree clean) and upstream at e4e1206; f12be44 as a worktree of the fork clone. (b76dacb itself is no longer fetchable from the fork after the 2026-11-30 forced update; f12be44 has its tree.)

ROS 2 Jazzy: the source checkouts of the 2026-11-30 job on this host (`ros2.repos` jazzy via `vcs import --shallow`, vision_opencv `a56ad9a`, negotiated `eac198b`, `COLCON_IGNORE` in `eclipse-iceoryx`, the Fast-DDS `asio`/`tinyxml2` submodules) were copied into the job directory and rebuilt from scratch with the recorded command (`colcon build --merge-install --packages-up-to rclcpp rclcpp_components sensor_msgs std_msgs cv_bridge negotiated negotiated_interfaces ament_cmake_auto ament_cmake_gtest ament_lint_auto ros_environment rmw_implementation` and the same `--cmake-args`): 138 packages, rc 0, 1 min 54 s. Job venv tooling: `$FLEET_VENV/bin/pip install colcon-common-extensions vcstool 'empy==3.3.4' lark catkin_pkg pyyaml pytest flake8 pydocstyle numpy setuptools`.

Build, in each tree, in a workspace whose `src/cuda_blackboard` symlinks to that clone (workspaces `ws_fork` and `ws_upst`, equal-length names so `__FILE__` lengths agree):

```
export PATH=/usr/local/cuda/bin:$FLEET_VENV/bin:$PATH MAKEFLAGS=-j$MAX_JOBS   # MAX_JOBS=64
source <ros2_jazzy>/install/setup.bash
colcon build --event-handlers console_direct+ --packages-select cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DCMAKE_VERBOSE_MAKEFILE=ON
colcon build --event-handlers console_direct+ --packages-select cbb_consumer --cmake-args -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DCMAKE_VERBOSE_MAKEFILE=ON
```

1. **Configure and compile.** Both trees: rc 0, about 20 s, `-- Found CUDA: /usr/local/cuda (found version "12.8")`. Neither build log has any case-insensitive `hip` match. CMake warnings, the same in both: FindCUDA CMP0146 (dev, `CMakeLists.txt:5`) and the gtest_vendor `cmake_minimum_required` deprecation. **0 compiler `warning:` lines in either tree.** 17 objects in each (8 library sources, 2 example components and their 2 generated `node_main` files, 3 tests, gtest, gtest_main).
2. **Compile and link lines.** Every `flags.make` and `link.txt` under `build/cuda_blackboard`, workspace and source paths normalized: **identical** (132 lines each; the 2026-11-30 count of 102 was from a different line split), no `hip` anywhere. `libcuda_blackboard.so`, both example components and both publisher tests link `/usr/local/cuda/lib64/libcudart_static.a`, as upstream.
3. **Installed artifacts.** `share/cuda_blackboard/cmake/` byte-identical (no hip extras file). NEEDED of `libcuda_blackboard.so`: the same 13 libraries, no HIP or CUDA shared library. Exported dynamic symbols: identical, 1973. The installed file lists differ only by the added `include/cuda_blackboard/cuda_runtime_compat.hpp`, and the installed headers only by the include swaps. The compat header's CUDA branch (`#else` / `#include <cuda_runtime.h>` / `#endif`) is byte-identical between f12be44 and 2fb09b1.
4. **Objects at an identical path** (`ws_same`, rebuilt in turn for upstream, the fork and f12be44). Symbols identical (1973). Fork vs upstream: 10 of 17 objects byte-identical, and so are both example component libraries, both nodes and `test_publish_mailbox`. The other 7 (`cuda_blackboard_publisher`, `cuda_blackboard_subscriber`, `cuda_image`, `cuda_message_impl_detail`, `cuda_pointcloud2`, both publisher tests), and so `libcuda_blackboard.so` and the two test executables, have the same instruction count as upstream; a disassembly check that masks `$0x..` immediates and requires every other line to match passes for all 7 (2, 8, 5, 7, 14, 1 and 1 immediate-only differences). The only differing non-text sections are the rcutils logging-location `.data.rel.local` / `.rodata.str1.8` in `cuda_image`, `cuda_pointcloud2` and the publisher's `convert_to_ros_message`, as on 2026-11-30. **f12be44 vs 2fb09b1: 17/17 objects, all 8 linked outputs (`libcuda_blackboard.so`, 2 example libraries, 2 nodes, 3 tests) and `share/` byte-identical.**
5. **Consumer package against the installed headers.** `cbb_consumer` (the 2026-11-30 package, copied unchanged: `ament_cmake_auto`, `find_package(CUDA REQUIRED)`, `include_directories(SYSTEM ${CUDA_INCLUDE_DIRS})`, `-Wall -Wextra -Wpedantic -Werror`, C++17; `consumer_unique` instantiates `make_unique<std::uint8_t[]>(16)`, `make_host_unique<float[]>(4)`, `make_host_unique<double>()`; `consumer_sub` includes `cuda_blackboard_subscriber.hpp` first, then `cuda_image.hpp` and `rclcpp.hpp`, and builds a `CudaBlackboardSubscriber<CudaImage>` through the `cudaStream_t` constructor). **Both trees: rc 0, 0 warnings, both executables linked.** Not run (no GPU in this job).
6. **The same two TUs by hand**, in each tree: `consumer_unique` with `-isystem <ws>/install/cuda_blackboard/include -isystem /usr/local/cuda/include`; `consumer_sub` with the exact `CXX_DEFINES`/`CXX_INCLUDES` of the colcon consumer build (39 `-isystem` dirs, including `/usr/local/cuda/include`). Variants: `g++ -std=c++17`, `g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror`, and the file as `.cu` with `nvcc -std=c++17 -Xcompiler -Wall,-Wextra,-Werror`. **All 12 compiles rc 0**; the only stderr is nvcc's default-arch notice (`Support for offline compilation for architectures prior to '<compute/sm/lto>_75' will be removed`), the same in both trees. The g++ `consumer_sub` objects are byte-identical between trees, and the nvcc one has an identical disassembly and identical section contents (nvcc objects are not bit-reproducible: two nvcc compiles of the same file in the same tree also differ). The three `consumer_unique` objects differ only by the `__FILE__` path of the installed header (`ws_upst` vs `ws_fork`, in `.rodata`) and 7 `__LINE__` immediates (`cuda_unique_ptr.hpp` is 2 lines shorter in the fork; e.g. `$0x30` -> `$0x2e`).

Not done here: the linux-gfx1201 revalidation at 2fb09b1, the squash and its carry-forward, and Jeff's items under "Then, for Jeff". With this pass, the squash draft's CUDA 12.8 sentence ("With CUDA 12.8 the same colcon build takes the CUDA branch and compiles with no warnings") is backed at 2fb09b1.

## Jeff Daily's rulings of 2026-12-01 on the three follow-up items at 2fb09b1

- Backend check: add one, for consistency with autoware_cuda: an installed config extra modeled on autoware_cuda_utils' `check_gpu_backend.cmake` that records which backend this install was built for (`cuda_blackboard_USE_HIP`) and stops a consumer's configure with a clear `FATAL_ERROR` when the consumer is set up for the other backend. One more porter round, review, linux-gfx942 and linux-gfx1201 validation and the nvcc check.
- Squash: yes. After that round passes, squash f12be44 and the new commits into one signed commit with the updated draft message (shown to Jeff first), tree identical to the validated head so `squash-carry-forward` keeps the validations; Jeff runs the forced push of `moat-port`, then renews `/moat approve` on AMD-Ecosystem/cuda_blackboard#1.

## Porter 2026-12-01b: backend check (linux-gfx942 fleet job; one CPX partition of an AMD Instinct MI300X, HIP_VISIBLE_DEVICES=8 pinned by the dispatcher)

Answers the first of "Jeff Daily's rulings of 2026-12-01 on the three follow-up items at 2fb09b1". Fork `moat-port` 2fb09b1 -> **de6abeb** (one new commit, plain push; no amend, rebase or force): `[ROCm] Record the GPU backend cuda_blackboard was built with` (60 chars), +42 lines in 3 files.

### What changed

- New `cmake/check_gpu_backend.cmake.in`, modeled line for line on autoware_cuda_utils' `cmake/check_gpu_backend.cmake.in` (AMD-Ecosystem/autoware_cuda `moat-port` 34ea083, file last changed in 992d703). Same detection and timing:
  - It sets `cuda_blackboard_USE_HIP` from `@cuda_blackboard_USE_HIP@`, and the check function tests the baked `if(@cuda_blackboard_USE_HIP@)`, not the caller's variable, so the check also holds when the package is found inside a function (autoware_cuda's review finding A of 2026-11-23b).
  - HIP build: `FATAL_ERROR` when the consumer has `CUDA_FOUND`, `CUDAToolkit_FOUND` or `CUDA` in the GLOBAL `ENABLED_LANGUAGES`, and the message names which (finding B there).
  - CUDA build: `FATAL_ERROR` when the consumer has `AUTOWARE_CUDA_USE_HIP` set or `HIP` enabled.
  - It runs once at `find_package` and again via `cmake_language(DEFER CALL ...)` at the end of the calling directory.
- Departures from autoware_cuda_utils' file, each for a reason:
  - **The deferred call is guarded by `if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.19)`**, as in autoware_tensorrt_common's copy: this package declares `cmake_minimum_required(VERSION 3.14)`, and `cmake_language(DEFER)` needs 3.19 (autoware_cuda round-2 review finding 9). The immediate check runs on every version.
  - **Remedy text.** cuda_blackboard has no backend option (it builds with HIP only when FindCUDA fails), so the HIP-build message cannot say "configure with -DAUTOWARE_CUDA_USE_HIP=ON". It names what was detected and says to find and skip the `find_package(CUDA)`/`find_package(CUDAToolkit)`/`enable_language(CUDA)`, or to rebuild cuda_blackboard with CUDA. The CUDA-build message says cuda_blackboard is built with HIP where CUDA is not found.
  - No copyright header, matching this package's existing `cmake/cuda_blackboard-hip-extras.cmake`.
- `CMakeLists.txt` (+3): `set(${PROJECT_NAME}_USE_HIP FALSE)` in the CUDA branch, `TRUE` in the HIP branch, and the extra is added to `${PROJECT_NAME}_CONFIG_EXTRAS` after the branch, so **both backends install it**. ament configures a `.cmake.in` extra with `@ONLY` at `ament_package()` time (`ament_package.cmake`, `_ament_package`, Jazzy), and the variable is set before `ament_auto_package()`.
- `README.md` (+1): one sentence after the ROCm paragraph saying what `cuda_blackboard_USE_HIP` means and that a consumer set up for the other backend is stopped.

**The CUDA install gains this one file**, as autoware_cuda_utils' does. Without it, a HIP-enabled consumer of a CUDA build would not be stopped. Shown with a CUDA build on this host (below): the compile and link lines are identical to 2fb09b1, every compiled output is byte-identical, the installed headers are identical, and the only install differences are the new `share/cuda_blackboard/cmake/check_gpu_backend.cmake` (`set(cuda_blackboard_USE_HIP FALSE)`) and its name in `cuda_blackboardConfig.cmake`'s `_extras` list. The real-nvcc recheck is still owed on the mi355 host.

### Evidence (scripts in `<job>/scripts/`, consumer sources in `<job>/agent_space/`, not committed)

Environment: TheRock ROCm 10.2.0 wheels in the job venv (`$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx942]==10.2.0'`, `rocm-sdk init`). `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`, `rocm-sdk version` 10.2.0, HIP 7.17.26434. **The package build invokes `/usr/bin/c++` (g++ 13.3.0) for every TU.** hipcc is located by hip-config and never invoked. The SDK's `lib/llvm/bin/clang++` (AMD clang 24.0.0git) compiles only the consumers' `.hip` TUs. ROS 2 Jazzy install and `deps/` (OpenCV 4.6.0, Boost 1.83 headers, and the CUDA 12.8 wheel headers/cudart with a version-only `nvcc` stub in `deps/cuda-12.8`) were copied, not moved, from `mi300c-20261201-120739-fix1-cuda-blackboard-shim-prompt`, and `sed` rewrote that job's path in 801 text files under `ros2_jazzy/`, `deps/`, `agent_space/` and `scripts/` (295 of them in the ROS 2 install and `deps/`; no binary held it). They were re-verified by use: every build, test and consumer below ran against the copies. autoware_cuda_utils was built fresh at AMD-Ecosystem/autoware_cuda `moat-port` **34ea083** (its tip today; the 9c62b4e..34ea083 delta touches only autoware_tensorrt_common), with autoware_cmake 9849ad2 and `autoware_tensorrt_common` COLCON_IGNOREd: `-DAUTOWARE_CUDA_USE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx942`, `cuda is not found, building autoware_cuda_utils with HIP 7.17.26434`, installed check `set(autoware_cuda_utils_USE_HIP TRUE)`. `ulimit -c 0`, `timeout` on every GPU run.

1. **HIP build and tests** (`scripts/port_build.sh <ws>`, `scripts/ws_test.sh`, each wrapped in `utils/timeit.sh`). The build is the documented colcon command with `"-DCMAKE_PREFIX_PATH=$ROCM_SDK;<job>/deps/prefix"`: rc 0, `cuda was not found, building cuda_blackboard with HIP 7.17.26434`. Warnings: only the 11 known `-Wunused-result` sites. Installed `check_gpu_backend.cmake` reads `set(cuda_blackboard_USE_HIP TRUE)`, and `_extras` is `cuda_blackboard-hip-extras.cmake;check_gpu_backend.cmake;...`. `colcon test ... --repeat until-fail:20`: rc 0, `100% tests passed, 0 tests failed out of 3`, 60 `[  PASSED  ]`, 0 `[  FAILED  ]`, 0 `[  SKIPPED ]`, `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`, 30.2 s.
2. **HIP consumers against the installed HIP build** (`scripts/matrix.sh <ws> <label>`, the step-1 consumer of "Porter 2026-12-01", unchanged except for backend-check options that default off; log `agent_space/cv/porter.log`). Variants 1-7 (own full or partial stand-in through an INTERFACE target or `include_directories`, with and without autoware_cuda_utils linked by `target_link_libraries`), plus variant 5 in the `<depend>autoware_cuda_utils</depend>` layout: every configure rc 0, with `cuda_blackboard_USE_HIP=TRUE` visible to the consumer. Every build rc 0 under `-Werror`. Every g++ `.cpp` and clang `.hip` executable printed `consumer OK`, rc 0, on the GPU: **16 of 16**. These consumers enable the HIP language for their `.hip` TU, so the check sees a HIP consumer and lets it through. The `cuda_runtime.h` each TU opens is unchanged from 2fb09b1: the consumer's own stand-in, or autoware_cuda_utils's in variant 5.
3. **CUDA-configured consumers against the installed HIP build** (CUDA 12.8 wheel toolkit with the `nvcc` version stub, so `find_package(CUDA)`/`find_package(CUDAToolkit)` succeed for real; log `agent_space/cv/neg_hip/neg.log`). All rc 1 at configure, with the message:
   - `find_package(CUDA REQUIRED)` before `ament_auto_find_build_dependencies()`: immediate check, `check_gpu_backend.cmake:19`: "cuda_blackboard was built with HIP, but shim_consumer is configured for CUDA (CUDA_FOUND). Find the find_package(CUDA), find_package(CUDAToolkit) or enable_language(CUDA) that runs for shim_consumer or one of its dependencies and skip it when building for HIP, or rebuild cuda_blackboard with CUDA." At 2fb09b1 the same consumer failed only at compile time, inside HIP's vector-type header.
   - `find_package(CUDA)` after the dependencies: the same message from the deferred call (`CMakeLists.txt:DEFERRED` in the call stack).
   - `find_package(cuda_blackboard)` inside a function first (prints `cuda_blackboard_USE_HIP=TRUE` there), then `find_package(CUDA)` after the dependencies: deferred, same message.
   - `find_package(CUDAToolkit)` after the dependencies: deferred, "(CUDAToolkit_FOUND)".
   - With autoware_cuda_utils too (cuda_blackboard found with the dependencies, then `find_package(CUDA)`, then `find_package(autoware_cuda_utils)`): autoware_cuda_utils' immediate check stops the configure, before cuda_blackboard's deferred check runs (corrected by Review 2026-12-01b; the first wording said both stop it).
   - Not tested here: `enable_language(CUDA)` (no CUDA compiler on this host). That branch reads the same GLOBAL `ENABLED_LANGUAGES` list as the HIP-language test below. It goes to the nvcc recheck.
4. **CUDA build of the package on this host** (`ws_cudainst`: `colcon build --packages-select cuda_blackboard` with `-DCUDA_TOOLKIT_ROOT_DIR=<job>/deps/cuda-12.8` and the stub on PATH; there are no `.cu` files, so g++ does all the compiling): rc 0, `Found CUDA: <job>/deps/cuda-12.8 (found version "12.8")`, no HIP line, 0 compiler warnings, `libcuda_blackboard.so` NEEDs `libcudart.so.12` and no HIP library, and `check_gpu_backend.cmake` reads `set(cuda_blackboard_USE_HIP FALSE)`. Against 2fb09b1 built the same way:
   - All 10 `flags.make`/`link.txt` files are identical after path normalization.
   - Rebuilt in turn at one source and workspace path (`wt_same`/`ws_same`, `-DBUILD_TESTING=ON`): **all 25 compiled outputs in the build tree (17 objects, 3 shared libraries, 5 executables), the 2 gtest archives and the 5 installed copies byte-identical**, and the installed headers identical (corrected by Review 2026-12-01b: the first count, 34, also included 4 CMake compiler-detection binaries). The only `share/` differences are the new file and the `_extras` line.
   - The same same-path comparison for the HIP build: the same 25 + 2 + 5 outputs byte-identical, with the same two `share/` differences.
5. **Consumers against the CUDA build** (log `agent_space/cv/neg_cuda/neg.log`):
   - A consumer that enables HIP for its `.hip` TU after the dependencies: rc 1 from the deferred call, "cuda_blackboard was built with CUDA, but shim_consumer is configured for HIP. cuda_blackboard is built with HIP where CUDA is not found; rebuild it there, or configure shim_consumer for CUDA."
   - `enable_language(HIP)` before the dependencies: rc 1, immediate.
   - `-DAUTOWARE_CUDA_USE_HIP=ON` with no HIP TU: rc 1.
   - Found inside a function, then HIP enabled: rc 1, deferred.
   - A CUDA consumer (`find_package(CUDA)` + `include_directories(SYSTEM ${CUDA_INCLUDE_DIRS})`): **configure rc 0, compiles**, and the link fails on `cudaGetErrorName`/`cudaGetErrorString`. That is a property of the stub toolkit (shared `libcudart.so` only, so cudart is not carried into the consumer the way `libcudart_static.a` is on a real toolkit), not of the check: the same consumer against the 2fb09b1 CUDA build fails the same link the same way. The 2026-12-01 nvcc check linked this consumer with real CUDA 12.8.
6. **Lint.**
   - `pre-commit run --files CMakeLists.txt README.md cmake/check_gpu_backend.cmake.in`, then `pre-commit run --all-files` (upstream config; node 22.11.0 from the copied `tools/`; `PRE_COMMIT_HOME=<job>/precommit-cache`): every hook passes.
   - `ament_lint_cmake cmake/check_gpu_backend.cmake.in`: no problems. On `CMakeLists.txt` it reports 4 `whitespace/extra` hits, all upstream's own `if (`/`endif ()` lines 11-17, which this change does not touch. Upstream registers no lint_cmake test.
   - `python3 utils/prose.py` on the commit message: clean. `python3 utils/jargon.py --port cuda_blackboard`: clean.

`moatlib.py classify cuda_blackboard 2fb09b1 de6abeb`: `class=mixed arch_independent=False inert=False`, so gfx942 and gfx1201 both owe a revalidation at de6abeb (the compiled outputs are identical, but the classifier counts CMake tokens).

### Open for Jeff (nothing below was decided here)

1. **The CUDA-build check reacts to `AUTOWARE_CUDA_USE_HIP`,** as autoware_cuda_utils' does (the requested "same detection"). The option exists only in autoware_cuda's port, which is not upstream yet. Upstream reviewers of cuda_blackboard will see a variable their tree never defines, explained in the commit body as the option that selects HIP for the Autoware CUDA packages. If you would rather the upstream PR not mention it, the CUDA branch would test only the HIP language. That is a one-line change, but the two packages would then differ.
2. **On a host with both toolkits, cuda_blackboard always builds with CUDA** (it has no option to choose HIP, unlike autoware_cuda_utils). An Autoware consumer configured with `-DAUTOWARE_CUDA_USE_HIP=ON` there now stops at configure with the CUDA-build message, where before it would have mixed runtimes. Giving cuda_blackboard itself an `AUTOWARE_CUDA_USE_HIP`-style option is a separate scope question, and nothing here adds one.
3. The PR-prep squash (ruled) and re-approval on AMD-Ecosystem/cuda_blackboard#1 follow after review, both validations and the nvcc recheck at de6abeb. The draft below now covers f12be44 + 2fb09b1 + de6abeb.

## Review 2026-12-01b (reviewer role, linux-gfx942 fleet job; delta 2fb09b1...de6abeb)

Scope: `git diff 2fb09b1...de6abeb` (one commit: `cmake/check_gpu_backend.cmake.in`, 3 lines of `CMakeLists.txt`, 1 README line) and its message, plus this round's records: "Porter 2026-12-01b", "Install as a dependency" and the squash draft. This job wrote the delta, so the pr-review skill ran with three independent child agents that had no part in writing it. (a) Code, CMake and ament semantics, and commit hygiene. (b) The porter's behavioral claims, re-tested with its own plain-CMake consumers (`<job>/agent_space/review_b/`, harness `probe.sh`). (c) The records and the draft, checked against the code and logs. The reviewer re-checked every finding: agent (b)'s three rc-0 cases were rerun (`rv_cuda_in_func`, `rv_c_hip_pkg`, `rv_child`, all rc 0), the 34-output list was re-derived, and the `acu_late` log was re-read.

**Verdict: review-passed.** No code finding.
- The check matches autoware_cuda_utils' `check_gpu_backend.cmake.in` (992d703) line for line in detection and timing, apart from the three stated departures: the 3.19 guard (as in autoware_tensorrt_common), the remedy wording, and no license header.
- ament expands the `.cmake.in` with `@ONLY`, and the variable is set on both branches before `ament_auto_package()`. The early no-GPU `return()` comes before the append.
- `IN_LIST` is covered by the 3.14 minimum, and `list(JOIN)` needs 3.12.
- No false positive was found. hip-config sets neither `CUDA_FOUND` nor `CUDAToolkit_FOUND` and enables no language. Neither of those variables set to FALSE, `find_package(CUDA QUIET)` not found, `-DAUTOWARE_CUDA_USE_HIP=ON` on a HIP install, a find twice, a find in a subdirectory, a consumer at `cmake_minimum_required(VERSION 3.5)`, or autoware_cuda_utils found too (distinct function names) trips the check.
- Agent (b) also covered `enable_language(CUDA)` on the HIP install, with ROCm clang++ as the CUDA compiler: rc 1, "(the CUDA language)". That closes the porter's untested branch.
- Commit: title 60 characters, `[ROCm]` fits, AI disclosure in prose, no trailer, jargon clean, and the body matches the code.

Known limits, shared with autoware_cuda_utils' check (not findings: the ruling asks for the same detection, and changing only this package would make the two differ):
1. CUDA found in a child directory (`add_subdirectory`) after the parent found the HIP install: rc 0. The deferred check runs in the parent's scope.
2. `find_package(CUDA)` inside a consumer function after the HIP install was found: rc 0, because `CUDA_FOUND` exists only in the function's scope. autoware_cuda's Review 2026-11-23c recorded this as inherent. `enable_language(CUDA)` is still caught from anywhere, because the language list is GLOBAL.
3. A CUDA install together with `find_package(hip CONFIG)` and `hip::host` from plain C++: rc 0. The CUDA branch tests only `AUTOWARE_CUDA_USE_HIP` and the HIP language, not `hip_FOUND`, the same as autoware_cuda_utils. This matters only on a host with both toolkits. Adding `hip_FOUND` would have to be done in both packages (Jeff's call; see open items).

Record findings (all verified, corrected in place, each marked "Review 2026-12-01b"):
1. "Which package's message appears first depends on which package was found first" was wrong, and so was porter step 3's "both packages stop the configure". The first `FATAL_ERROR` ends the configure, and a package found after `find_package(CUDA)` fires at once (in `acu_late`, autoware_cuda_utils' immediate check ran before cuda_blackboard's deferred one).
2. "Without the check, a consumer configured for CUDA ... fails to compile" was narrowed in the draft and the Install section to a consumer that puts the CUDA headers on its include path (the measured case).
3. "34 of 34 compiled outputs" counted 4 CMake compiler-detection binaries. It is now 25 build outputs (17 objects, 3 shared libraries, 5 executables), the 2 gtest archives and the 5 installed copies, for both backends.
4. "801 text files of the copies" also counted `agent_space/` and `scripts/`. The ROS 2 install and `deps/` account for 295 of them.
5. The Install section's macro-redefinition sentence was narrowed. The rule holds for a non-system file, not only a header (re-measured by agent (c) with g++ 13.3, clang and `clang -x hip`, both orders, all `-I`/`-isystem` combinations). The common silent case is also named now: the consumer's own `-I` header defines a name first, then this package's system header redefines it.
6. The draft said a CUDA host builds "with the same configuration" (the installed configuration now gains a file); it now says "the same compile and link lines and libraries". The `AUTOWARE_CUDA_USE_HIP` description now says the option belongs to the HIP port of the Autoware CUDA packages, since no upstream Autoware package defines it yet.
7. Nothing owed at de6abeb was recorded. The validator appends "Owed after this round (at de6abeb)" below.

Not a finding (agent (a)): the Test Plan describes the consumer checks in prose rather than as commands. They are stated results, as in the earlier drafts.

## Validation 2026-12-01b (validator role, linux-gfx942 fleet job, at de6abebef415e842ae06ffe3b7aa9e4b3ee42105)

Result: **pass at de6abeb** (`moat-port`, built from `projects/cuda_blackboard/src` into an empty workspace `<job>/ws_val`, tracked tree clean). This was the full recipe of "Validation 2026-12-01", not a carry-forward, plus the backend-check consumer checks of "Porter 2026-12-01b" step 2 against the installed package.

**Device: one CPX-mode partition of an AMD Instinct MI300X, not a whole MI300X.** The pinned device (`HIP_VISIBLE_DEVICES=8`) reports `name='AMD Instinct MI300X' arch=gfx942:sramecc+:xnack- CUs=38 mem=24.0 GiB warpSize=64 pciBus=38 (0x26)`. That is a **38-CU, 24.0 GiB slice**. `amd-smi`: BDF 0000:26:00.0 = GPU 8, `ACCELERATOR_PARTITION: CPX`, `MEMORY_PARTITION: NPS1`. wave64.

Environment: as in "Porter 2026-12-01b". TheRock ROCm 10.2.0 wheels in the job venv, `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`, `rocm-sdk version` 10.2.0, HIP 7.17.26434. **Compiler invoked: `/usr/bin/c++` -> `/usr/bin/x86_64-linux-gnu-g++-13`, g++ 13.3.0** (`CMAKE_CXX_COMPILER:FILEPATH=/usr/bin/c++`). The only hipcc line in the build log is hip-config's "Using hipcc from relative path"; hipcc is never invoked. `libcuda_blackboard.so` NEEDs `libamdhip64.so.7`, which resolves to the job venv's 10.2 SDK. ROS 2 Jazzy, OpenCV/Boost and the CUDA 12.8 wheel stub are the copies described there, re-verified by this run. `ulimit -c 0` and `timeout` on every GPU run.

### Build and gate tests (wrapped in `utils/timeit.sh`; `<job>/scripts/port_build.sh <job>/ws_val`, `WS=ws_val <job>/scripts/ws_test.sh`)

- Build (the documented colcon command with `"-DCMAKE_PREFIX_PATH=$ROCM_SDK;<job>/deps/prefix"`): rc 0, `-- cuda was not found, building cuda_blackboard with HIP 7.17.26434`, and the "will not be built" warning does not fire. Built: `libcuda_blackboard.so`, both example component libraries, and all 3 tests. Warnings: only the 11 known `-Wunused-result` sites.
- Tests: `timeout 1800 colcon test --base-paths <fork clone> --packages-select cuda_blackboard --event-handlers console_direct+ --ctest-args --repeat until-fail:20`: rc 0, `100% tests passed, 0 tests failed out of 3`, 30.6 s. ctest `Passed`: test_publish_mailbox 20, test_cuda_blackboard_publisher 20, test_cuda_blackboard_async_publisher 20. gtest: 60 `[  PASSED  ]`, **0 `[  FAILED  ]`, 0 `[  SKIPPED ]`**. `colcon test-result`: `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`.
- Not run: no ament lint test is registered (as upstream), and `test_start_worker_thread` is only in the scoped-out `ENABLE_AGNOCAST` build.
- **On the GPU:** `AMD_LOG_LEVEL=3 timeout 300 ./test_cuda_blackboard_publisher`: rc 0, `[  PASSED  ] 2 tests.`, `Enumerated GPU agents = 1`, `Gfx Major/Minor/Stepping: 9/4/2`, `Device ID: 0x74a1`, 62 `Returned hipSuccess` and 0 other returns. Calls: hipMemPoolCreate 1, hipMallocFromPoolAsync 3, hipMemsetAsync 3, hipMemcpyAsync 4, hipEventRecord 8, hipStreamWaitEvent 5, hipFreeAsync 3, identical to the earlier rounds.
- **Non-GPU baseline:** upstream `e4e1206` (a detached worktree, same environment) prints "cuda was not found.  the cuda_blackboard package will not be built.", builds only `test_publish_mailbox`, and passes it 20/20 (`Summary: 5 tests, 0 errors, 0 failures, 0 skipped`). The port passes it 20/20 too: no regression.

### Extra checks (throwaway packages in `<job>/agent_space/`, not committed)

1. **Example pipeline.** `timeout 90 ros2 launch cuda_blackboard example.launch.py image_path:=in.png` with the generated 64x48 RGB PNG. The rclpy subscriber received 3 of 3 messages on `/output_image`, each `64x48 bgr8 step=192 bytes=9216` and byte-identical to the BGR of the input. The subscriber component logged `Received message with resolution: 48 x 64` 6 times. On SIGINT the container logged `process has finished cleanly`.
2. **Probe** (`<job>/scripts/val_extra.sh`; `cbb_probe` built against the ws_val install, `ldd` resolves `libcuda_blackboard.so` to `ws_val`), `probe all` rc 0, `probe OK (fails=0)`:
   - (a) **No-stream subscriber, 1000 messages** (deprecated stream-less constructor, `cudaStreamLegacy`): published 1003, received 1000, 0 mismatches, 0 non-device payloads, `hipGetLastError=hipSuccess`. The library printed its expected legacy-stream warning. Created non-blocking stream: 1003/1000, 0 mismatches, hipSuccess.
   - (b) Pool: the threshold reads back 1073741824. Holding 50 x 4 MiB: used 200 MiB, reserved 256 MiB. After free + sync: reserved 128 MiB in both rounds. Mean `make_unique` 17.8/15.4 us, then 15.4/15.4 us. This is the known `hip-vmheap-unmap-threshold-lost-or-overtrimmed` picture; it affects performance only.
   - (c) 1 MiB PointCloud2 through the constructor and the TypeAdapter in both directions: byte-identical, device memory.
   - (d) Exit 0, no teardown crash.
3. **Consumer checks against the installed package** (the step-2 set of "Porter 2026-12-01b"):
   - Step-1 matrix (`<job>/scripts/matrix.sh <job>/ws_val val`, log `agent_space/cv/val.log`). Variants 1-7 plus variant 5 in the `<depend>autoware_cuda_utils</depend>` layout, with autoware_cuda_utils at 34ea083: 8/8 configure rc 0 with `cuda_blackboard_USE_HIP=TRUE`, 8/8 builds rc 0 under `-Werror`, and **16/16 executables (g++ `.cpp` and clang `.hip`) print `consumer OK`, rc 0, on the GPU**.
   - CUDA-configured consumers against this HIP install (stub CUDA 12.8 toolkit, log dir `agent_space/cv/val_neg/`). All rc 1 at configure with "cuda_blackboard was built with HIP, but shim_consumer is configured for CUDA (...)":
     - `find_package(CUDA)` before the dependencies (immediate check, `CUDA_FOUND`);
     - `find_package(CUDA)` after the dependencies (deferred check);
     - cuda_blackboard found inside a function, then CUDA (deferred check);
     - `find_package(CUDAToolkit)` after the dependencies (`CUDAToolkit_FOUND`).
   - Against the de6abeb-tree CUDA install (`ws_cudainst`, stub toolkit):
     - A consumer with a HIP TU, `enable_language(HIP)` before the dependencies, or `-DAUTOWARE_CUDA_USE_HIP=ON`: rc 1, "cuda_blackboard was built with CUDA, but shim_consumer is configured for HIP. ...".
     - A CUDA consumer: configure rc 0, and its link fails only on cudart symbols, the same as against 2fb09b1 (a stub-toolkit artifact, Porter 2026-12-01b step 5).

### Other gates

- `python3 utils/jargon.py --port cuda_blackboard`: clean. The README documents the ROCm build next to the CUDA requirement (lines 6-8), including the new `cuda_blackboard_USE_HIP` sentence.
- `git -C projects/cuda_blackboard/src status --porcelain`: empty, HEAD de6abeb. Temporary worktrees (e4e1206, 2fb09b1) removed.
- CUDA compile with real nvcc at de6abeb: **not run here** (no CUDA toolkit; the wheels carry no nvcc driver). Owed, below.

## Owed after this round (at de6abebef415e842ae06ffe3b7aa9e4b3ee42105)

`moatlib.py classify cuda_blackboard 2fb09b1 de6abeb`: `class=mixed arch_independent=False inert=False`, so no `source-class` carry-forward. Both backends' compiled outputs are byte-identical to 2fb09b1 at one path (Porter 2026-12-01b step 4); only the installed CMake config differs.

### linux-gfx1201 (wave32 gate): revalidate at de6abeb

Done: pass at de6abeb, see "Validation 2026-12-01c (linux-gfx1201)" below.

Run the recipe of "Validation 2026-12-01 (linux-gfx1201)" at `de6abeb`, plus the backend-check consumer checks:
1. Fork clone at `de6abeb` (`git -C projects/cuda_blackboard/src branch moat-port origin/moat-port` so `jargon.py --port` resolves). TheRock 10.2.0 wheels (`$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx1201]==10.2.0'`, `rocm-sdk init`). Record `rocm-sdk path --root`, the HIP version and `CMAKE_CXX_COMPILER`.
2. ROS 2 Jazzy (vision_opencv `a56ad9a`, negotiated `eac198b`), OpenCV 4.6.0 and Boost 1.83. Copies from the 2026-12-01 gfx1201 job are fine after relocating absolute paths and re-verifying by use.
3. Empty-workspace build, the 20x test set (60 `[  PASSED  ]`, 0 failed, 0 skipped), `AMD_LOG_LEVEL=3` on `test_cuda_blackboard_publisher`, the upstream `e4e1206` `test_publish_mailbox` 20/20 baseline, and the installed `share/cuda_blackboard/cmake/check_gpu_backend.cmake` reading `set(cuda_blackboard_USE_HIP TRUE)`.
4. Example pipeline. Probe (a)-(d), with (a) at 1000 messages on the stream-less subscriber.
5. The step-1 consumer matrix (16 executables, `-DCMAKE_HIP_ARCHITECTURES=gfx1201`). It needs autoware_cuda_utils from AMD-Ecosystem/autoware_cuda `moat-port` (34ea083 or its tip), with `-DAUTOWARE_CUDA_USE_HIP=ON`, autoware_cmake 9849ad2 and `autoware_tensorrt_common` COLCON_IGNOREd.
6. The CUDA-configured consumer cases against the HIP install (`find_package(CUDA)` before and after the dependencies, find inside a function, `find_package(CUDAToolkit)`): each must stop at configure with "cuda_blackboard was built with HIP ...". They need a CUDA toolkit that `find_package(CUDA)`/`CUDAToolkit` accept. The 2026-12-01 gfx942 recipe assembles one from the `nvidia_cuda_nvcc_cu12-12.8.93` and `nvidia_cuda_runtime_cu12-12.8.90` wheels plus a version-only `nvcc` stub ("CUDA-configured consumer of the HIP build" in Porter 2026-12-01). The consumer sources are not committed; rewrite them from "Porter 2026-12-01" and "Porter 2026-12-01b" (options `CONSUMER_CUDA`, `CONSUMER_CUDA_LATE`, `CONSUMER_CUDATOOLKIT_LATE`, `CONSUMER_FIND_IN_FUNCTION`, `CONSUMER_ENABLE_HIP_EARLY`).
7. `jargon.py --port cuda_blackboard`, a clean fork tree, then `set-state cuda_blackboard linux-gfx1201 completed`.

### CUDA compile check at de6abeb (mi355 host, real nvcc)

Repeat "CUDA compile check at 2fb09b1" at `de6abeb`, against upstream `e4e1206` and against 2fb09b1:
1. The colcon build with CUDA 12.8: `Found CUDA ... 12.8`, no HIP line, 0 compiler warnings, `flags.make`/`link.txt` identical to upstream, exported symbols identical.
2. **At one path, 2fb09b1 vs de6abeb: every object, library and executable byte-identical.** The only install differences should be `share/cuda_blackboard/cmake/check_gpu_backend.cmake` (reading `set(cuda_blackboard_USE_HIP FALSE)`) and its entry in `cuda_blackboardConfig.cmake`'s `_extras`. Against upstream, `share/cuda_blackboard/cmake/` now differs by exactly these two items; the earlier rounds' "byte-identical share/" no longer holds and is expected to differ.
3. Consumer TUs against the installed headers (g++ `-std=c++17`/`-std=c++20 -Wall -Wextra -Wpedantic -Werror`, and `.cu` with `nvcc -std=c++17 -Xcompiler -Wall,-Wextra,-Werror`). `cbb_consumer` (`find_package(CUDA REQUIRED)` + `include_directories(SYSTEM ${CUDA_INCLUDE_DIRS})`) must configure with `cuda_blackboard_USE_HIP=FALSE`, build and **link** against real CUDA 12.8.
4. Backend check on the CUDA install, configure only. A consumer with `enable_language(HIP)` (or `-DAUTOWARE_CUDA_USE_HIP=ON`) stops with "cuda_blackboard was built with CUDA ...". If a HIP install is also built on that host, a consumer with `enable_language(CUDA)` (real nvcc) stops with "cuda_blackboard was built with HIP ... (the CUDA language)". Review 2026-12-01b agent (b) covered this with clang in CUDA mode only.
5. Record it as "CUDA compile check at de6abeb". The squash draft's CUDA 12.8 sentence depends on it.

Done 2026-12-01: pass, see "CUDA compile check at de6abeb" below.

### Then, for Jeff

- Open items 1-2 of "Porter 2026-12-01b": the `AUTOWARE_CUDA_USE_HIP` reference in upstream text, and the fact that a host with both toolkits always builds CUDA. Also the shared limits in Review 2026-12-01b: a `hip_FOUND` test on the CUDA branch would have to be added to both packages.
- The PR-prep squash of f12be44 + 2fb09b1 + de6abeb with the draft above (show it to Jeff first; signed; tree identical to de6abeb), only after the gfx1201 and nvcc items pass at de6abeb. Then Jeff's forced push of `moat-port`, `squash-carry-forward`, and his renewed `/moat approve` on AMD-Ecosystem/cuda_blackboard#1.

## Validation 2026-12-01c (linux-gfx1201) (validator role, linux-gfx1201 fleet job; AMD Radeon AI PRO R9700, gfx1201, wave32, HIP_VISIBLE_DEVICES=2 pinned by the dispatcher)

Result: **pass at de6abebef415e842ae06ffe3b7aa9e4b3ee42105** (`moat-port`, a fresh clone in `projects/cuda_blackboard/src` built into an empty workspace `<job>/ws_val`, tracked tree clean). This was a full revalidation, not a carry-forward, following steps 1-7 of "Owed after this round (at de6abeb)". Every gate count matches "Validation 2026-12-01 (linux-gfx1201)" at 2fb09b1 and the gfx942 run at de6abeb line for line. The new backend-check cases match the gfx942 run too.

**Device.** Probe: `name='AMD Radeon AI PRO R9700' arch=gfx1201 CUs=32 mem=31.9 GiB warpSize=32 pciBus=3` (0000:03:00.0). This is **a different R9700 from the 2fb09b1 run** (pciBus 6 there; that job was pinned to `HIP_VISIBLE_DEVICES=3`). It is the same model, arch and CU count. The AMD log shows `Gfx Major/Minor/Stepping: 12/0/1, Device ID: 0x7551`.

### Environment (job directory only; nothing shared on the host was modified)

- ROCm: `$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx1201]==10.2.0'`, then `rocm-sdk init`. `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`, `rocm-sdk version` 10.2.0, `hipconfig --version` 7.17.26434-0000000. No system ROCm, and no PyTorch is involved. pip printed the usual resolver complaints about the base env's 10.1 `rocm-sdk-device-*` links.
- **Compiler the package build invokes: `/usr/bin/c++` -> `/usr/bin/x86_64-linux-gnu-g++-13`, g++ 13.3.0** (`CMAKE_CXX_COMPILER:FILEPATH=/usr/bin/c++`). The verbose log has 23 `/usr/bin/c++` compile/link lines. Its only hipcc mention is hip-config's "Using hipcc from relative path"; hipcc is never invoked. `libcuda_blackboard.so` NEEDs `libamdhip64.so.7`, which resolves to the job venv's 10.2 SDK. The SDK's `lib/llvm/bin/clang++` compiled only the consumer matrix's `.hip` TUs (`-DCMAKE_HIP_ARCHITECTURES=gfx1201`).
- Copied, not moved, from the 2026-12-01 gfx1201 job (`gfx1201-20261201-131501-val2-cuda-blackboard-w32-prompt`): `ros2_jazzy/install`, `deps/prefix` (OpenCV 4.6.0; Boost 1.83 is the system headers), its `scripts/`, the autoware_cuda/autoware_cmake checkouts, and the throwaway sources (`agent_space/consumer`, `agent_space/pipe`, `agent_space/ws/src/{cbb_probe,cbb_consumer}`). `sed` rewrote the old job path in 296 text files of the copies, and no binary held it. The Jazzy source tree in the 2026-11-30 job on this host still has vision_opencv at **a56ad9a** and negotiated at **eac198b** (`git rev-parse`). Re-verified by use: the build, the tests, the launch and every probe and consumer below ran against the copies.
- Python tooling in the job venv: `colcon-common-extensions vcstool empy==3.3.4 lark catkin_pkg pyyaml pytest flake8 pydocstyle numpy setuptools` (colcon-core 0.21.3). cmake 3.31.6, Python 3.11.17, Ubuntu 24.04, MAX_JOBS=6.
- Run environment (`<job>/scripts/env.sh`): Jazzy `setup.bash`, `ROCM_SDK=$(rocm-sdk path --root)`, `LD_LIBRARY_PATH=$ROCM_SDK/lib:<job>/deps/prefix/lib`, `ROS_LOCALHOST_ONLY=1`, `ulimit -c 0`. Every GPU run was under `timeout`.

### Build and gate tests (wrapped in `utils/timeit.sh`; `<job>/scripts/val_build.sh`, `val_test.sh`)

```
MAKEFLAGS=-j$MAX_JOBS colcon build --event-handlers console_direct+ --base-paths <fork clone> --packages-up-to cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$ROCM_SDK;<job>/deps/prefix" -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DCMAKE_VERBOSE_MAKEFILE=ON
timeout 1800 colcon test --base-paths <fork clone> --packages-select cuda_blackboard --event-handlers console_direct+ --ctest-args --repeat until-fail:20
colcon test-result --verbose --test-result-base build/cuda_blackboard
```
- Build: rc 0, 24.6 s. `-- cuda was not found, building cuda_blackboard with HIP 7.17.26434`, and the "will not be built" warning does not fire. Built: `libcuda_blackboard.so`, both example component libraries and all 3 tests. Warnings: only the 11 known `-Wunused-result` sites (`cuda_image.cpp:50,51`, `cuda_pointcloud2.cpp:97,98`, `cuda_mem_pool_context.cpp:66,69,72,75,78`, `cuda_blackboard_subscriber_node.cpp:39`, `test/cuda_test_utils.hpp:29`).
- **Installed backend check:** `share/cuda_blackboard/cmake/check_gpu_backend.cmake` reads `set(cuda_blackboard_USE_HIP TRUE)`, and `cuda_blackboardConfig.cmake`'s `_extras` is `cuda_blackboard-hip-extras.cmake;check_gpu_backend.cmake;ament_cmake_export_dependencies-extras.cmake;...`.
- Tests: rc 0, total test time 19.95 s, `100% tests passed, 0 tests failed out of 3`. ctest `Passed`: test_publish_mailbox 20, test_cuda_blackboard_publisher 20, test_cuda_blackboard_async_publisher 20. gtest: 60 `[  PASSED  ]`, **0 `[  FAILED  ]`, 0 `[  SKIPPED ]`**. `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`.
- Not run: no ament lint test is registered (as upstream), and `test_start_worker_thread` exists only in the scoped-out `ENABLE_AGNOCAST` build (ruling of 2026-11-23).
- **On the GPU:** `AMD_LOG_LEVEL=3 timeout 300 ./test_cuda_blackboard_publisher`: rc 0, `[  PASSED  ] 2 tests.`, `Enumerated GPU agents = 1`, `Gfx Major/Minor/Stepping: 12/0/1, Device ID: 0x7551`, 62 `Returned hipSuccess` and 0 other returns. Calls: hipMemPoolCreate 1, hipMallocFromPoolAsync 3, hipMemsetAsync 3, hipMemcpyAsync 4, hipEventRecord 8, hipStreamWaitEvent 5, hipFreeAsync 3, identical to 2fb09b1 and to gfx942.
- **Non-GPU baseline:** upstream `e4e1206` (a detached worktree, same environment and scripts) prints "cuda was not found.  the cuda_blackboard package will not be built.", builds only `test_publish_mailbox`, and passes it 20/20 (`100% tests passed ... out of 1`, `Summary: 5 tests, 0 errors, 0 failures, 0 skipped`). The port also passes it 20/20: no regression.

### Extra checks (throwaway packages in `<job>/agent_space/`, not committed; `<job>/scripts/val_extra.sh <job>/ws_val`)

1. **Example pipeline.** `timeout 90 ros2 launch cuda_blackboard example.launch.py image_path:=in.png` with the generated 64x48 RGB PNG (`pipe/mkpng.py`). The rclpy subscriber (`pipe/sub.py`) received 3 of 3 messages on `/output_image`, each `64x48 bgr8 step=192 bytes=9216` and byte-identical to the BGR of the input. The subscriber component logged `Received message with resolution: 48 x 64` 3 times (the count depends on how long the launch ran before SIGINT). On SIGINT the container logged `process has finished cleanly`, launch rc 0, and the log has no error.
2. **Probe** (`cbb_probe`, the 2026-11-30 source unchanged, built against the ws_val install; `ldd` resolves `libcuda_blackboard.so` to `ws_val`). Every run was rc 0 with `probe OK (fails=0)`:
   - (a) **No-stream subscriber, 1000 messages** (deprecated stream-less constructor, `cudaStreamLegacy`): published 1003, received 1000, 0 mismatches, 0 non-device payloads, `last_error=hipSuccess`. The library printed its expected legacy-stream warning. Created non-blocking user stream: 1003/1000, 0 mismatches, hipSuccess.
   - (b) Pool. Full probe (warm): the threshold reads back 1073741824. Holding 50 x 4 MiB: used 200 MiB, reserved 256 MiB. After free + sync: reserved 256 MiB in both rounds. Mean `make_unique` 74.5/41.1 us, then 36.7/35.1 us. Cold, default threshold: reserved after free 128 MiB in both rounds, 235.5/42.8 us then 34.2/33.1 us. Cold, `CUDA_BLACKBOARD_MEM_POOL_RELEASE_THRESHOLD_MB=64`: reads back 67108864, reserved after free 0 MiB in both rounds, 233.8/42.7 us then 32.5/32.4 us. The 128-or-256 MiB mix is the run-to-run variance measured at 2fb09b1 (both stay under the 1 GiB threshold). It is the known `hip-vmheap-unmap-threshold-lost-or-overtrimmed` picture and affects performance only.
   - (c) 1 MiB PointCloud2 ROS -> CUDA -> ROS, through the constructor and the TypeAdapter in both directions: byte-identical, device memory.
   - (d) Every probe run exited 0 (no teardown crash).
3. **Consumer check** (`cbb_consumer`, the 2026-11-30 source): builds under `-Werror`, prints `consumer OK`, rc 0.
4. **Step-1 consumer matrix against the installed package** (`<job>/scripts/matrix.sh <job>/ws_val val`, driver `consumer_variant.sh`, log `agent_space/cv/val.log`). The consumer is the source of the 2fb09b1 gfx1201 run. Its CMakeLists gained the backend-check options (`CONSUMER_CUDA`, `CONSUMER_CUDA_LATE`, `CONSUMER_CUDATOOLKIT_LATE`, `CONSUMER_FIND_IN_FUNCTION`, all default off) and a `message(STATUS "cuda_blackboard_USE_HIP=...")`. autoware_cuda_utils is AMD-Ecosystem/autoware_cuda `moat-port` **34ea083** (its tip today; the 9c62b4e..34ea083 delta touches only `autoware_tensorrt_common`), built in `<job>/ws_acu` with `-DAUTOWARE_CUDA_USE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201`, autoware_cmake 9849ad2 and `autoware_tensorrt_common` COLCON_IGNOREd: `cuda is not found, building autoware_cuda_utils with HIP 7.17.26434`, and its installed check reads `set(autoware_cuda_utils_USE_HIP TRUE)`.

   | variant | configure | build | `.cpp` / `.hip` | `cuda_runtime.h` opened (both TUs) |
   |---|---|---|---|---|
   | 1. own full, INTERFACE target | `cuda_blackboard_USE_HIP=TRUE` | rc 0 | consumer OK / consumer OK | own `hip_full` |
   | 2. own full, `include_directories` | TRUE | rc 0 | OK / OK | own `hip_full` |
   | 3. own partial, INTERFACE target | TRUE | rc 0 | OK / OK | own `hip_partial` |
   | 4. own partial, `include_directories` | TRUE | rc 0 | OK / OK | own `hip_partial` |
   | 5. none, links autoware_cuda_utils | TRUE | rc 0 | OK / OK | autoware_cuda_utils's |
   | 6. own full (INTERFACE) + autoware_cuda_utils | TRUE | rc 0 | OK / OK | own `hip_full` |
   | 7. own full (`include_directories`) + autoware_cuda_utils | TRUE | rc 0 | OK / OK | own `hip_full` |
   | 5, `<depend>autoware_cuda_utils</depend>` layout | TRUE | rc 0 | OK / OK | autoware_cuda_utils's |

   That is **16 of 16 executables (g++ `.cpp` and clang `.hip`) rc 0 on the GPU**. These consumers enable the HIP language, so the check lets them through. It matches the gfx942 run at de6abeb.
5. **CUDA-configured consumers against the HIP install** (`<job>/scripts/neg_hip.sh <job>/ws_val`, log `agent_space/cv/val_neg.log`). The toolkit is `<job>/deps/cuda-12.8`, assembled from `nvidia_cuda_nvcc_cu12-12.8.93` (sha256 2d6dc36fb7cb5ac9...) and `nvidia_cuda_runtime_cu12-12.8.90` (adade8dcbd0edf42...), the same hashes as the gfx942 copies, plus a version-only `nvcc` stub. It is passed with `-DCUDA_TOOLKIT_ROOT_DIR`/`-DCUDAToolkit_ROOT`. Every case is **rc 1 at configure** (no "Generating done"), from `check_gpu_backend.cmake:19`: "cuda_blackboard was built with HIP, but shim_consumer is configured for CUDA (...). Find the find_package(CUDA), find_package(CUDAToolkit) or enable_language(CUDA) that runs for shim_consumer or one of its dependencies and skip it when building for HIP, or rebuild cuda_blackboard with CUDA."
   - `find_package(CUDA REQUIRED)` before `ament_auto_find_build_dependencies()` (`Found CUDA: <job>/deps/cuda-12.8 (found version "12.8")`): `(CUDA_FOUND)`, immediate check (call stack `CMakeLists.txt:28 (ament_auto_find_build_dependencies)`).
   - `find_package(CUDA)` after the dependencies: `(CUDA_FOUND)`, deferred (`CMakeLists.txt:DEFERRED`).
   - cuda_blackboard found inside a function first (prints `in function: cuda_blackboard_USE_HIP=TRUE`), then `find_package(CUDA)` after the dependencies: `(CUDA_FOUND)`, deferred.
   - `find_package(CUDAToolkit)` after the dependencies (`Found CUDAToolkit: <job>/deps/cuda-12.8/include (found version "12.8.93")`): `(CUDAToolkit_FOUND)`, deferred.
   - Not run here: the cases against a CUDA install of the package (the gfx942 run covered them with the stub toolkit; they go to the nvcc check). The step-6 list for this platform asks only for the HIP-install cases.

### Other gates

- `python3 utils/jargon.py --port cuda_blackboard`: clean (the fresh clone has `moat-port` checked out, so the range resolves). The README documents the ROCm build next to the CUDA requirement (lines 6-8), including the `cuda_blackboard_USE_HIP` sentence.
- `git -C projects/cuda_blackboard/src status --porcelain`: empty, HEAD de6abeb. The temporary e4e1206 worktree was removed.
- CUDA compile at de6abeb: **not run here**. This host has no CUDA toolkit and no conda (the wheels carry no nvcc driver). It is still owed on the mi355 host ("Owed after this round (at de6abeb)" above).
## CUDA compile check at de6abeb (2026-12-01, linux-gfx950 fleet job; real nvcc, no GPU used or pinned)

This answers "CUDA compile check at de6abeb (mi355 host, real nvcc)" under "Owed after this round (at de6abeb...)". It was a compile check only: no lock taken, no stage changed, nothing written to the fork. Result: **pass. The CUDA path did not regress.** At fork `de6abebef415e842ae06ffe3b7aa9e4b3ee42105` (the `moat-port` tip, `git ls-remote`), compared with upstream `e4e1206e30e8f119a833ac8b8d33bc04cfd58e5f` (still upstream's `HEAD`, and the fork's merge base) and with 2fb09b1: the compile and link lines are identical to both, there are 0 compiler warnings in each tree, NEEDED and the exported symbols are identical, and **at one path every compiled output of de6abeb is byte-identical to 2fb09b1's**. The installed tree differs from 2fb09b1 only by `share/cuda_blackboard/cmake/check_gpu_backend.cmake` (`set(cuda_blackboard_USE_HIP FALSE)`) and its entry in `cuda_blackboardConfig.cmake`'s `_extras`, as predicted. The backend check stops HIP-configured consumers of the CUDA install and, on a HIP install built on this host, CUDA-configured consumers including `enable_language(CUDA)` with real nvcc.

Toolchain: CUDA 12.8 (`/usr/local/cuda/bin/nvcc`, V12.8.93, `cuda_12.8.r12.8/compiler.35583870_0`), g++ 13.3.0 (`/usr/bin/c++`), CMake 3.31.6, Ubuntu 24.04, Python 3.11.17 (job venv), colcon-core 0.21.3. Fresh clones in the job directory: the fork at de6abeb (tracked tree clean after the run), 2fb09b1 as a worktree of it, and upstream at e4e1206.

ROS 2 Jazzy: the source checkouts of the 2026-11-30 job on this host (vision_opencv `a56ad9a`, negotiated `eac198b`, checked with `git rev-parse`; `COLCON_IGNORE` in `eclipse-iceoryx`) were copied into the job directory and rebuilt from scratch with the recorded command (`MAKEFLAGS=-j7 colcon build --merge-install --parallel-workers 6 --packages-up-to rclcpp rclcpp_components sensor_msgs std_msgs cv_bridge negotiated negotiated_interfaces ament_cmake_auto ament_cmake_gtest ament_lint_auto ros_environment rmw_implementation` and the same `--cmake-args`): 138 packages, rc 0, 1 min 57 s. Job venv tooling: `$FLEET_VENV/bin/pip install colcon-common-extensions vcstool 'empy==3.3.4' lark catkin_pkg pyyaml pytest flake8 pydocstyle numpy setuptools`.

Build, in each tree, in a workspace whose `src/cuda_blackboard` symlinks to that clone (`ws_fork`, `ws_c2fb`, `ws_upst`, equal-length names):

```
export PATH=/usr/local/cuda/bin:$FLEET_VENV/bin:$PATH MAKEFLAGS=-j$MAX_JOBS   # MAX_JOBS=64
source <ros2_jazzy>/install/setup.bash
colcon build --event-handlers console_direct+ --packages-select cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DCMAKE_VERBOSE_MAKEFILE=ON
colcon build --event-handlers console_direct+ --packages-select cbb_consumer --cmake-args -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DCMAKE_VERBOSE_MAKEFILE=ON
```

1. **Configure and compile.** All three trees: rc 0, `-- Found CUDA: /usr/local/cuda (found version "12.8")`, no case-insensitive `hip` match in any build log. CMake warnings, the same in all three: FindCUDA CMP0146 (dev, `CMakeLists.txt:5`) and the gtest_vendor `cmake_minimum_required` deprecation. **0 compiler `warning:` lines in each tree.** 17 objects in each (8 library sources, 2 example components and their 2 generated `node_main` files, 3 tests, gtest, gtest_main).
2. **Compile and link lines.** Every `flags.make` and `link.txt` under `build/cuda_blackboard` (20 files, 132 lines), workspace path normalized: **de6abeb identical to upstream and to 2fb09b1**, no `hip` anywhere. `libcuda_blackboard.so`, both example components and both publisher tests link `/usr/local/cuda/lib64/libcudart_static.a`, as upstream.
3. **Installed artifacts.** NEEDED of `libcuda_blackboard.so`: the same 13 libraries in all three trees, no HIP or CUDA shared library. Exported dynamic symbols: identical, 1973, in all three. `share/cuda_blackboard/cmake/` against upstream and against 2fb09b1: exactly the two expected differences (the new `check_gpu_backend.cmake`, and `_extras` gaining `check_gpu_backend.cmake;` in front). The installed file list against 2fb09b1 differs only by that file; against upstream also by `include/cuda_blackboard/cuda_runtime_compat.hpp`. Installed headers: identical to 2fb09b1; against upstream only the include swaps (5 files) and the added compat header.
4. **Objects at an identical path.** Each tree was exported with `git archive HEAD` to one source directory and built in turn in one workspace (`ws_same`, saved as `same_upstream`, `same_c2fb`, `same_fork`). **de6abeb vs 2fb09b1: all 29 build-tree outputs byte-identical** (17 objects, 3 shared libraries, 5 executables, 2 gtest archives, and the 2 CMake ABI-detection binaries), **and so are the 5 installed binaries** (`libcuda_blackboard.so`, both example libraries, both nodes). `diff -r` of the two installs shows only the two `share/` items. de6abeb vs upstream: symbols identical (1973); 10 of 17 objects byte-identical; the other 7 (`cuda_blackboard_publisher`, `cuda_blackboard_subscriber`, `cuda_image`, `cuda_message_impl_detail`, `cuda_pointcloud2`, both publisher tests), and so `libcuda_blackboard.so` and the two test executables, pass the disassembly check that masks `$0x..` immediates and requires every other line to match (2, 8, 5, 7, 14, 1 and 1 immediate-only differences; 36 in `libcuda_blackboard.so`, 1 in each test). The only differing non-text sections are the rcutils logging-location `.data.rel.local` / `.rodata.str1.8` in `cuda_image`, `cuda_pointcloud2` and the publisher's `convert_to_ros_message`, the same as at 2fb09b1 and b76dacb.
5. **Consumer package against the installed headers.** `cbb_consumer` (the 2026-11-30 package, copied, with one added `message(STATUS "cuda_blackboard_USE_HIP=...")` after `ament_auto_find_build_dependencies()`): configures with **`cuda_blackboard_USE_HIP=FALSE`** against de6abeb (empty against 2fb09b1 and upstream, which do not set it). **All three trees: rc 0, 0 warnings, both executables (`consumer_unique`, `consumer_sub`) linked against real CUDA 12.8** (`libcudart_static.a` on both link lines). Not run (no GPU in this job).
6. **The same two TUs by hand**, in each of the three trees: `consumer_unique` with `-isystem <ws>/install/cuda_blackboard/include -isystem /usr/local/cuda/include`; `consumer_sub` with the exact `CXX_DEFINES`/`CXX_INCLUDES` of that tree's colcon consumer build (39 `-isystem` dirs, including `/usr/local/cuda/include`). Variants: `g++ -std=c++17`, `g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror`, and the file as `.cu` with `nvcc -std=c++17 -Xcompiler -Wall,-Wextra,-Werror`. **All 18 compiles rc 0**; the only stderr is nvcc's default-arch notice (`Support for offline compilation for architectures prior to '<compute/sm/lto>_75' will be removed`), once per nvcc compile in every tree. g++ `consumer_sub` objects: byte-identical across all three trees. nvcc objects: identical disassembly and section contents de6abeb vs 2fb09b1 (nvcc objects are not bit-reproducible, as recorded at 2fb09b1). `consumer_unique` objects from the per-tree workspaces differ only in `.rodata` (the installed header's workspace path in `__FILE__`); recompiled against the same-path installs, **de6abeb and 2fb09b1 are byte-identical** (g++ `-std=c++17` and `-std=c++20`), and against upstream only the 7 known `__LINE__` immediates differ (`cuda_unique_ptr.hpp` is 2 lines shorter in the fork).
7. **Backend check on the CUDA install, configure only.** `bk_consumer` (job-local, not committed) is an `ament_cmake_auto` package with `<depend>cuda_blackboard</depend>`, `cmake_minimum_required(VERSION 3.19)`, and a `CASE` cache option, configured with plain `cmake -S ... -B ... -DCASE=<case> -DCMAKE_PREFIX_PATH="<install>;$ROCM_SDK;$AMENT_PREFIX_PATH" -DCMAKE_HIP_COMPILER=$ROCM_SDK/lib/llvm/bin/clang++ -DCMAKE_HIP_ARCHITECTURES=gfx950 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=90 -DPython3_EXECUTABLE=$FLEET_VENV/bin/python` (`<job>/cbb/bk.sh`). The HIP language came from TheRock ROCm 10.2.0 wheels installed in the job venv for this purpose (`$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx950]==10.2.0'`, `rocm-sdk init`; `rocm-sdk version` 10.2.0, HIP 7.17.26434, AMD clang 24.0.0git; `The HIP compiler identification is Clang 24.0.0`). Against the de6abeb CUDA install (`ws_fork`):
   - `plain` (no GPU language): rc 0, `cuda_blackboard_USE_HIP=FALSE`.
   - `enable_language(HIP)` before the dependencies: rc 1, immediate (`check_gpu_backend.cmake:26`): "cuda_blackboard was built with CUDA, but bk_consumer is configured for HIP. cuda_blackboard is built with HIP where CUDA is not found; rebuild it there, or configure bk_consumer for CUDA."
   - `enable_language(HIP)` after the dependencies: rc 1, the same message from the deferred call (`DEFERRED` in the call stack).
   - cuda_blackboard found inside a function first (prints `in function: cuda_blackboard_USE_HIP=FALSE`), then HIP enabled: rc 1, deferred, same message.
   - `-DAUTOWARE_CUDA_USE_HIP=ON`, no HIP language: rc 1, immediate, same message.
   - **The same five cases against the 2fb09b1 and upstream installs: all rc 0**, so the check is new in de6abeb and the non-HIP consumer is unaffected.
8. **Backend check on a HIP install built on this host.** de6abeb built for HIP in `ws_hip` with the same colcon command plus `"-DCMAKE_PREFIX_PATH=$ROCM_SDK" -DCMAKE_DISABLE_FIND_PACKAGE_CUDA=ON -DCUDA_FOUND=FALSE` (FindCUDA finds `/usr/local/cuda` by default, so it was disabled; `-DCUDA_FOUND=FALSE` stands in for what FindCUDA sets on a host without CUDA, because upstream's `if(NOT ${CUDA_FOUND} ...)` is a syntax error when the variable is undefined, a first attempt without it failed at `CMakeLists.txt:29` for that reason only): rc 0, `cuda was not found, building cuda_blackboard with HIP 7.17.26434`, only the 11 known `-Wunused-result` sites, installed `set(cuda_blackboard_USE_HIP TRUE)`, NEEDED `libamdhip64.so.7`. Consumers, configure only, with the real CUDA 12.8 toolkit:
   - `plain`: rc 0, `cuda_blackboard_USE_HIP=TRUE`.
   - `enable_language(CUDA)` before the dependencies (`The CUDA compiler identification is NVIDIA 12.8.93 with host compiler GNU 13.3.0`): rc 1, immediate (`check_gpu_backend.cmake:19`): "cuda_blackboard was built with HIP, but bk_consumer is configured for CUDA (the CUDA language). Find the find_package(CUDA), find_package(CUDAToolkit) or enable_language(CUDA) that runs for bk_consumer or one of its dependencies and skip it when building for HIP, or rebuild cuda_blackboard with CUDA."
   - `enable_language(CUDA)` after the dependencies: rc 1, deferred, "(the CUDA language)". **This closes the real-nvcc case that Review 2026-12-01b covered only with clang in CUDA mode.**
   - `find_package(CUDA REQUIRED)` before / after the dependencies (`Found CUDA: /usr/local/cuda (found version "12.8")`): rc 1, immediate / deferred, "(CUDA_FOUND)".
   - `find_package(CUDAToolkit REQUIRED)` after the dependencies (`Found CUDAToolkit: ... (found version "12.8.93")`): rc 1, deferred, "(CUDAToolkit_FOUND)".

Not done here: the linux-gfx1201 revalidation at de6abeb, the squash and its carry-forward, and Jeff's items under "Then, for Jeff". With this pass, the squash draft's CUDA 12.8 sentence ("With CUDA 12.8 the same colcon build takes the CUDA branch and compiles with no warnings.") is backed at de6abeb.

## Jeff Daily's rulings of 2026-12-02 on the backend-check questions at de6abeb

- Q1 (a): the CUDA install's check keeps reacting to the HIP-selection option, for consistency with autoware_cuda_utils. Jeff asked whether the name `AUTOWARE_CUDA_USE_HIP` is confusing and whether a name such as `AUTOWARE_HIP` was considered; the name is open (it is shared with autoware_cuda and autoware_universe, none of which is upstream yet).
- Q2 (b): cuda_blackboard gets its own HIP-selection option for a host with both toolkits (another porter round), with the same name and behavior as autoware_cuda_utils' option.
- Q3 (the shared known limits) and Q4 (the squash message) are not ruled yet; the squash waits for the Q2 round.

## Jeff Daily's ruling of 2026-12-02: the AUTOWARE_HIP strategy for the Autoware packages

Applies to autoware_cuda, cuda_blackboard and autoware_universe alike (the same text is in each project's notes). Nothing of these three is upstream yet, so this replaces earlier choices without any upstream cost.

1. **HIP is a peer backend, selected by one shared switch named `AUTOWARE_HIP`.** It replaces `AUTOWARE_CUDA_USE_HIP` everywhere (option, backend checks and their messages, README, test commands, commit bodies from now on). The behavior is unchanged: CUDA is tried first and HIP is taken when CUDA is not found, or when `-DAUTOWARE_HIP=ON` asks for it on a host with both toolkits. cuda_blackboard gains the same option (Decision 11 Q2 (b)). Each installed package still exports `<pkg>_USE_HIP`. Where a package follows upstream's per-package `option(CUDA_AVAIL ...)` / `TRT_AVAIL` pattern (15 autoware_universe CMakeLists.txt use `CUDA_AVAIL`), it sets a local `HIP_AVAIL` beside it.
2. **One mapping method everywhere: an explicit, namespaced compat header that each file includes, never a stand-in `cuda_runtime.h` / `cuda_runtime_api.h` on the include path and never a force-include.** cuda_blackboard already does this (`cuda_blackboard/cuda_runtime_compat.hpp`, measured 7/7 layouts on 2026-12-01 where an exported stand-in failed 5/7). autoware_cuda_utils replaces its exported stand-in directory with such a header. autoware_universe packages include a header explicitly in place of the force-include; whether that is each package's own header (keeping Q3 = B and one PR per package) or autoware_cuda_utils' header for packages that already depend on it is decided when that rework starts.
3. **The TensorRT stand-ins of autoware_tensorrt_common (`NvInfer.h`, `NvInferRuntime.h`, `NvOnnxParser.h`) stay for now**, documented as limited. A neutral inference interface implemented by both engines is to be raised with upstream before stage 2 of autoware_universe, not built alone.

Order: autoware_cuda first (rework of round 1's header plus the rename, folded into the pass that also fixes Review 2026-12-02's docstring finding), cuda_blackboard in parallel (option round), then autoware_universe stage 1 once autoware_cuda's header and option exist. Every round: nvcc recheck on the CUDA path before it is presented.

## Jeff Daily's ruling of 2026-12-02 on the backend checks' known limits (Decision 11 Q3 / Decision 12)

(a): the checks refuse mixing CUDA and HIP in one build, as they do now; a host with both toolkits installed is allowed (CUDA stays the default, HIP only with `-DAUTOWARE_HIP=ON`). The three known gaps (CUDA found in a child directory, `find_package(CUDA)` inside a function, a CUDA install with `find_package(hip)` + `hip::host` from plain C++) stay as documented limits in both packages; no `hip_FOUND` test is added. Refusing configure whenever both toolkits are found was considered and rejected: it would change the build for CUDA users who also have ROCm installed.

## Porter 2026-12-02: the AUTOWARE_HIP option (linux-gfx950 fleet job; AMD Instinct MI355X, HIP_VISIBLE_DEVICES=3 pinned by the dispatcher; the host has CUDA 12.8 and the ROCm wheels)

Answers Decision 11 Q2 (b) and the AUTOWARE_HIP ruling of 2026-12-02, point 1. Fork `moat-port` de6abeb -> **70c281a** (one new commit, plain push; no amend, rebase or force): `[ROCm] Add AUTOWARE_HIP to build with HIP when CUDA is also found` (65 chars), 3 files, +13/-4 (corrected by Review 2026-12-02; the first count said +16).

### What changed

- `CMakeLists.txt`: `option(AUTOWARE_HIP "Build with HIP for AMD GPUs even if CUDA is found" OFF)` (autoware_cuda_utils' option text). ON: `find_package(CUDA)` is not called and `CUDA_FOUND` is set FALSE, so the existing `if(NOT ${CUDA_FOUND})` lines take the HIP branch unchanged; when `find_package(hip ...)` then fails, `FATAL_ERROR` "AUTOWARE_HIP is ON, but HIP is not found. Add the ROCm prefix to CMAKE_PREFIX_PATH or set ROCM_PATH." OFF: `find_package(CUDA)` runs exactly as before. Setting `CUDA_FOUND` FALSE (instead of leaving it undefined, as autoware_cuda_utils does) is needed because this package tests the expanded `${CUDA_FOUND}` (upstream's style, kept): with the variable undefined, line 38 `if(NOT ${CUDA_FOUND} AND NOT hip_FOUND)` is a configure error ("Unknown arguments specified"), and lines 11 `if(NOT ${CUDA_FOUND})` and 43 `if(${CUDA_FOUND})` silently evaluate false, so `find_package(hip)` would be skipped (corrected by Review 2026-12-02, measured with `cmake -P` under policy 3.14; the first wording called every such line a syntax error). Setting it keeps every existing line as it was. The HIP status line still says "cuda was not found, building cuda_blackboard with HIP", as autoware_cuda_utils' does with its option ON (false under the option: Review 2026-12-02 finding 1, fixed in 2990b40, which prints "AUTOWARE_HIP is ON, building cuda_blackboard with HIP <version>" when the option chose HIP; see Porter 2026-12-03).
- `cmake/check_gpu_backend.cmake.in`: the CUDA-build branch tests `AUTOWARE_HIP OR "HIP" IN_LIST _languages` (was `AUTOWARE_CUDA_USE_HIP`), and its message is now "cuda_blackboard was built with CUDA, but <consumer> is configured for HIP. Rebuild cuda_blackboard with -DAUTOWARE_HIP=ON, or configure <consumer> for CUDA." (the old remedy said the package is built with HIP only where CUDA is not found). Nothing else in the check changed; the HIP-build branch and message are as in de6abeb.
- `README.md` (+1): "On a host with both CUDA and ROCm, CUDA is used by default; pass `--cmake-args -DAUTOWARE_HIP=ON` to build with HIP instead."
- autoware_cuda's fork as read today (`moat-port` bdd6176) still spells its option `AUTOWARE_CUDA_USE_HIP`; its rename to `AUTOWARE_HIP` is the parallel round. Semantics compared with its `autoware_cuda_utils/CMakeLists.txt` (ON skips `find_package(CUDA)`, ON with no HIP is a configure `FATAL_ERROR` naming `CMAKE_PREFIX_PATH`/`ROCM_PATH`, OFF tries CUDA first) and its `check_gpu_backend.cmake.in` CUDA branch (`<option> OR "HIP" IN_LIST _languages`, "Rebuild ... with -D<option>=ON, or configure ... for CUDA"): the same. Its HIP-build message also varies its remedy with the option; this package's HIP-build message was left as it was (the request: nothing else in the check changes).

### Environment (job directory only; nothing shared on the host was modified)

- TheRock ROCm 10.2.0 wheels in the job venv: `$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx950]==10.2.0'`, `rocm-sdk init`. `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`, `rocm-sdk version` 10.2.0, `hipconfig --version` 7.17.26434-0000000, AMD clang 24.0.0git. No `/opt/rocm` on this host. No PyTorch involved.
- **Compiler the package build invokes: `/usr/bin/c++` (g++ 13.3.0) on both backends.** hipcc is located by hip-config and never invoked; the SDK's `lib/llvm/bin/clang++` is used only as the consumers' HIP compiler (`-DCMAKE_HIP_COMPILER`). CUDA: `/usr/local/cuda` 12.8 (nvcc V12.8.93), found by FindCUDA by default.
- ROS 2 Jazzy: the source tree of `mi355-20261201-145303-nvcc3-cuda-blackboard-prompt` was copied (not moved) and rebuilt from scratch in `<job>/cbb/ros2_jazzy` (vision_opencv `a56ad9a`, negotiated `eac198b`, `git rev-parse`), with the recorded `--cmake-args` and the package list extended by `rclpy launch_ros ros2launch ros2cli ros2run ros2topic` for the example pipeline: `MAKEFLAGS=-j32 colcon build --merge-install --parallel-workers 16 --packages-up-to rclcpp rclcpp_components sensor_msgs std_msgs cv_bridge negotiated negotiated_interfaces ament_cmake_auto ament_cmake_gtest ament_lint_auto ros_environment rmw_implementation rclpy launch_ros ros2launch ros2cli ros2run ros2topic --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DCV_BRIDGE_DISABLE_PYTHON=ON -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DTHIRDPARTY_Asio=FORCE -DTHIRDPARTY_TinyXML2=FORCE -DENABLE_SHM=OFF -DTRACETOOLS_DISABLED=ON`: 152 packages, rc 0, 1 min 20 s. System OpenCV 4.6 and Boost 1.83. Job venv tooling: `colcon-common-extensions vcstool empy==3.3.4 lark catkin_pkg pyyaml pytest flake8 pydocstyle numpy setuptools pre-commit`. cmake 3.31.6, Python 3.11.17, Ubuntu 24.04, MAX_JOBS=128 (exported by the dispatcher).
- Scripts in `<job>/cbb/`: `env.sh` (Jazzy setup, `ROCM_SDK`, `LD_LIBRARY_PATH=$ROCM_SDK/lib`, `ulimit -c 0`), `build.sh <tree> <ws> [cmake args]` (`colcon build --packages-select cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DCMAKE_VERBOSE_MAKEFILE=ON <args>`), `bk.sh <ws> <case> [args]` (configure-only backend-check consumer `consumer/bk_consumer`, copied from the 2026-12-01 nvcc job, with `-DCMAKE_HIP_COMPILER=$ROCM_SDK/lib/llvm/bin/clang++ -DCMAKE_HIP_ARCHITECTURES=gfx950 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc`). de6abeb and upstream e4e1206 as detached worktrees of the fork clone.

### Evidence (porter builds from the working tree, then committed unchanged as 70c281a)

1. **Both toolkits, OFF** (`build.sh <fork> p_off "-DCMAKE_PREFIX_PATH=$ROCM_SDK"`): rc 0, `Found CUDA: /usr/local/cuda (found version "12.8")`, no HIP line, 0 compiler warnings, installed `set(cuda_blackboard_USE_HIP FALSE)`. de6abeb built the same way (`p_off_de6`): the same. **All 20 `flags.make`/`link.txt` files identical to de6abeb's** (42 flag and link lines; the normalized dump is 132 lines with file headers, CMake comments and blanks, corrected by Review 2026-12-02) after workspace-path normalization; no `hip` in them.
2. **Both toolkits, ON** (`... -DAUTOWARE_HIP=ON`): rc 0, `cuda was not found, building cuda_blackboard with HIP 7.17.26434` (the false line of Review 2026-12-02 finding 1; at 2990b40 this build prints `AUTOWARE_HIP is ON, building cuda_blackboard with HIP 7.17.26434`, Porter 2026-12-03), only the 11 known `-Wunused-result` sites (24 `warning:` lines; `cuda_test_utils.hpp:29` repeats per test), installed `set(cuda_blackboard_USE_HIP TRUE)`. Its 20 `flags.make`/`link.txt` files (42 flag and link lines) are **identical to de6abeb's HIP fallback build** on this host (de6abeb with `-DCMAKE_DISABLE_FIND_PACKAGE_CUDA=ON -DCUDA_FOUND=FALSE`, the 2026-12-01 nvcc job's way of hiding CUDA). Tests on the GPU: `timeout 1800 colcon test --packages-select cuda_blackboard --event-handlers console_direct+ --ctest-args --repeat until-fail:20`: rc 0, `100% tests passed, 0 tests failed out of 3`, 19.98 s, 60 `[  PASSED  ]`, 0 `[  FAILED  ]`, 0 `[  SKIPPED ]`, `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`.
3. **ON with ROCm hidden** (no ROCm prefix; there is no `/opt/rocm`): rc 1 at configure, `CMake Error at CMakeLists.txt:14 (message): AUTOWARE_HIP is ON, but HIP is not found. Add the ROCm prefix to CMAKE_PREFIX_PATH or set ROCM_PATH.`
4. **OFF fallbacks unchanged** (CUDA hidden as in 2): with the ROCm prefix, the new tree and de6abeb both take HIP (`cuda was not found, building ... with HIP 7.17.26434`, identical compile/link lines; unchanged at 2990b40, whose OFF path keeps this wording); with neither toolkit, both print upstream's "cuda was not found.  the cuda_blackboard package will not be built." and build only `test_publish_mailbox`.
5. **Backend check, CUDA install** (`p_off`, configure only, log `<job>/cbb/bk_cuda.log`): `plain` rc 0 (`cuda_blackboard_USE_HIP=FALSE`); `enable_language(HIP)` before the dependencies rc 1 immediate (`check_gpu_backend.cmake:26`), after them rc 1 deferred, cuda_blackboard found inside a function then HIP rc 1 deferred, and `-DAUTOWARE_HIP=ON` with no HIP language rc 1 immediate, every one with "cuda_blackboard was built with CUDA, but bk_consumer is configured for HIP. Rebuild cuda_blackboard with -DAUTOWARE_HIP=ON, or configure bk_consumer for CUDA." `-DAUTOWARE_CUDA_USE_HIP=ON` is now rc 0 (the old name no longer reacts). Against de6abeb's CUDA install the same cases give the old message, `-DAUTOWARE_HIP=ON` rc 0 and `-DAUTOWARE_CUDA_USE_HIP=ON` rc 1: the rename is the only change in what is detected.
6. **Backend check, HIP install** (`p_on`, built with the option on this two-toolkit host; log `<job>/cbb/bk_hip.log`): `plain` and `enable_language(HIP)` rc 0 (`cuda_blackboard_USE_HIP=TRUE`); with real CUDA 12.8, `enable_language(CUDA)` before/after (`(the CUDA language)`), `find_package(CUDA REQUIRED)` before/after (`(CUDA_FOUND)`) and `find_package(CUDAToolkit REQUIRED)` after (`(CUDAToolkit_FOUND)`): rc 1, immediate (`check_gpu_backend.cmake:19`) or deferred, with the unchanged HIP-build message.
7. **Lint.** Upstream's pre-commit (`PRE_COMMIT_HOME=<job>/cbb/precommit-cache`, node 22.11.0 downloaded into `<job>/cbb/tools` and checked against nodejs.org's SHASUMS256, because the system node is too old for markdownlint-cli): `pre-commit run --files CMakeLists.txt README.md cmake/check_gpu_backend.cmake.in` and `pre-commit run --all-files` pass, tree unchanged. `ament_lint_cmake CMakeLists.txt cmake/check_gpu_backend.cmake.in`: the same 4 upstream `if (`/`endif ()` hits as de6abeb (now lines 20-26), nothing in this change. `python3 utils/prose.py` on the commit message: clean; `python3 utils/jargon.py --port cuda_blackboard`: clean.

`moatlib.py classify cuda_blackboard de6abeb 70c281a`: `class=mixed arch_independent=False inert=False`, so every platform owes a revalidation at 70c281a.

### Records updated

- "Install as a dependency": the option, the both-toolkits build command, and the CUDA-install check's `AUTOWARE_HIP` reaction and message.
- The squash draft (now f12be44 + 2fb09b1 + de6abeb + 70c281a): the option in the HIP paragraph, `AUTOWARE_HIP` in the backend-check paragraph with no wording that makes it another package's option, the README sentence, gfx950 in the Test Plan with the `-DAUTOWARE_HIP=ON` command and the both-toolkits and missing-ROCm results. `utils/prose.py` and `utils/jargon.py` on the extracted text: clean.

## Review 2026-12-02 (reviewer role, linux-gfx950 fleet job; delta de6abeb...70c281a)

Scope: `git diff de6abeb...70c281a` (one commit: `CMakeLists.txt` +10/-1, `cmake/check_gpu_backend.cmake.in` +2/-3, `README.md` +1) and its message, plus this round's records ("Porter 2026-12-02", "Install as a dependency", the squash draft). This job wrote the delta, so the pr-review skill ran with three independent child agents that had no part in writing it. (a) Code, CMake semantics, `@ONLY` expansion, 3.14 compatibility and commit hygiene, against autoware_cuda_utils' option and check at AMD-Ecosystem/autoware_cuda `moat-port` bdd6176. (b) The behavioral claims, re-tested in its own builds (`agent_space/review_b/`: three full colcon builds, configure-only cases, its own copy of `bk_consumer`). (c) The records and the draft, checked against the code and the porter's logs in `<job>/cbb/`. The reviewer re-checked every finding below by hand.

**Verdict: changes requested** (one build-file finding).

### Build System

1. **`CMakeLists.txt:49` prints a false status line when `AUTOWARE_HIP` is ON.** `message(STATUS "cuda was not found, building cuda_blackboard with HIP ${hip_VERSION}")` was true on every path before this round (HIP was reached only when FindCUDA failed). With `-DAUTOWARE_HIP=ON` on a host with CUDA installed it now prints `-- cuda was not found, building cuda_blackboard with HIP 7.17.26434` although `find_package(CUDA)` never ran (re-checked: `<job>/cbb/p_on/build.log` has that line and no `Found CUDA`; agents (a) and (b) each reported it independently). Fix: a wording true on both paths, e.g. `message(STATUS "building cuda_blackboard with HIP ${hip_VERSION}")`, or the existing text only when `AUTOWARE_HIP` is OFF. A one-line change; the validator's and earlier records' greps for "cuda was not found, building" must follow it. autoware_cuda_utils' `CMakeLists.txt:24` (bdd6176) has the same wording ("cuda is not found, building autoware_cuda_utils with HIP") under its option, so the parallel autoware_cuda round has the same issue; that is for its own review, not a reason to keep a false line here.

### Not findings

- Behavior (agent (b), all hold): both toolkits with the option unset build CUDA with the 20 `flags.make`/`link.txt` files identical to de6abeb's; ON with the ROCm prefix builds HIP with no CUDA cache entries; ON with no prefix stops at `CMakeLists.txt:14` with the message (and configures HIP with `ROCM_PATH` set in the environment instead); OFF with CUDA hidden builds HIP, and with neither prints upstream's warning and skips. Reconfiguring one build directory OFF->ON and ON->OFF lands on the requested backend each time (the stale FindCUDA / `hip_DIR` cache entries do not decide the branch); with no `-D` the cached option keeps its last value, which is ordinary CMake behavior. Backend check: every CUDA-install and HIP-install case of the porter's table reproduced, plus `-DAUTOWARE_HIP=ON` (and with `enable_language(HIP)`) against the HIP install: rc 0.
- Code (agent (a)): `set(CUDA_FOUND FALSE)` is required (see the corrected porter wording), is a normal variable that shadows any stray cache entry, and FindCUDA caches no `CUDA_FOUND`. The installed check differs from de6abeb only in the `elseif` condition and the CUDA-build message; `${PROJECT_NAME}` stays literal under `@ONLY`. `option()` and the syntax are fine at 3.14. Commit: 65-character title, `[ROCm]` fits, ASCII, AI disclosure in prose, Test Plan fenced, no trailer, no internal names, body matches the code. The HIP-build message still ends "rebuild cuda_blackboard with CUDA" and does not vary with the option as autoware_cuda_utils' does; that is what the round asked for (nothing else in the check changes).

### Record findings (verified, corrected in place, each marked "Review 2026-12-02")

1. The Porter header's diffstat said +16/-4; it is +13/-4.
2. The reason for `set(CUDA_FOUND FALSE)` said every `if(${CUDA_FOUND})` line is a syntax error on an undefined variable. Re-measured with `cmake -P` (policy 3.14): only the compound line 38 errors ("Unknown arguments specified"); lines 11 and 43 silently evaluate false. The conclusion stands; the reason was corrected.
3. "132 compile/link lines" counted the normalized dump (file headers, CMake comments, blanks). There are 42 flag and link lines in the 20 files; the identity claims hold.
4. "Install as a dependency" said `AUTOWARE_HIP` has the same semantics as autoware_cuda_utils' option "of that name" and that a consumer gets the same answer from both checks. autoware_cuda's fork at bdd6176 still spells it `AUTOWARE_CUDA_USE_HIP`, so that holds only once its parallel rename lands; both places now say so.
5. Squash draft: "a message naming the cause" is true only for the HIP-build message (the CUDA-build one does not say whether `AUTOWARE_HIP` or the HIP language tripped it); reworded so the naming is claimed for the HIP build only. The Test Plan listed gfx950 among the platforms where the first command reports the HIP build, then said the first command builds CUDA there; gfx950 now has its own sentence (default CUDA, HIP and the 20x tests with the option). `utils/prose.py` and `utils/jargon.py` on the extracted draft: clean after the edits.

### For the next porter round

Fix finding 1 as a new commit on `moat-port` (no amend), rebuild both ways on this host, and update the greps and quoted status lines in "Porter 2026-12-02" evidence items 2 and 4 to the new wording. The squash draft does not quote the status line. Validation at the new head then owes gfx950 (this host, the full set of "Validation 2026-12-01b"), gfx942 and gfx1201, and the CUDA compile check against upstream e4e1206 and de6abeb. Nothing was validated at 70c281a.

Validation harness for the next gfx950 run, prepared by this job (throwaway, not committed; in `mi355-20261202-091137-fix3-cuda-blackboard-option-prompt/cbb/` on this host, copy it, do not move it): `env.sh`, `build.sh`, `bk.sh` and `consumer/bk_consumer` (backend-check cases), and under `val/` the example pipeline (`pipe/run.sh <ws>`), the probe and HIP consumer (`probe.sh <ws> <label>`: `probe all`, cold `pool` with the default and the 64 MiB threshold, `cbb_consumer`), and the step-1 consumer matrix (`matrix.sh <ws> <label>`; autoware_cuda_utils built in `val/ws_acu` from AMD-Ecosystem/autoware_cuda `moat-port` bdd6176 with `-DAUTOWARE_CUDA_USE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx950`, autoware_cmake 9849ad2). ROS 2 Jazzy is built in `cbb/ros2_jazzy` (with rclpy and launch). Smoke run against the 70c281a ON build (`cbb/p_on`), for the harness only, not a validation: pipeline 3/3 byte-identical; probe `probe OK (fails=0)` in every mode, (a) 1000/1000 received with 0 mismatches on both the stream-less and the non-blocking-stream subscriber, (b) threshold 1073741824, reserved after free 128 MiB (0 MiB with the 64 MiB threshold), (c) byte-identical; device `AMD Instinct MI355X arch=gfx950:sramecc+:xnack- CUs=256 mem=288.0 GiB warpSize=64 pciBus=21`; `consumer OK`; matrix 8/8 configure with `cuda_blackboard_USE_HIP=TRUE`, 16/16 executables `consumer OK`, the `cuda_runtime.h` opened per variant as in the gfx1201 table. Once autoware_cuda's rename lands, its build flag becomes `-DAUTOWARE_HIP=ON`.

## Porter 2026-12-03: the HIP status line (linux-gfx950 fleet job; AMD Instinct MI355X, HIP_VISIBLE_DEVICES=3 pinned by the dispatcher; the host has CUDA 12.8 and the ROCm wheels)

Answers Review 2026-12-02 finding 1. Fork `moat-port` 70c281a -> **2990b40** (one new commit, plain push `70c281a..2990b40`; no amend, rebase or force): `[ROCm] Say when AUTOWARE_HIP, not a missing CUDA, selects HIP` (61 chars), `CMakeLists.txt` +5/-1.

### What changed

The HIP branch's status line (was `CMakeLists.txt:49`) is now chosen by the option:

```
  if(AUTOWARE_HIP)
    message(STATUS "AUTOWARE_HIP is ON, building cuda_blackboard with HIP ${hip_VERSION}")
  else()
    message(STATUS "cuda was not found, building cuda_blackboard with HIP ${hip_VERSION}")
  endif()
```

**Wording for autoware_cuda's parallel round (so the two packages match):** under the option, `AUTOWARE_HIP is ON, building <package> with HIP ${hip_VERSION}`; with the option OFF, each package keeps its existing line (`cuda was not found, building cuda_blackboard with HIP ...` here, `cuda is not found, building autoware_cuda_utils with HIP ...` at autoware_cuda `moat-port` e44f3b9, `autoware_cuda_utils/CMakeLists.txt:24`). The "AUTOWARE_HIP is ON, ..." opening matches both packages' existing `FATAL_ERROR` ("AUTOWARE_HIP is ON, but HIP [or rocThrust] is not found. ..."). autoware_cuda's tip e44f3b9 still prints the "cuda is not found" line under its option (read today; its round holds the lock on linux-gfx942).

Every other message checked for the same mistake (each is reached only on a path where its claim is true):
- `CMakeLists.txt:14` `FATAL_ERROR` "AUTOWARE_HIP is ON, but HIP is not found. ..." : only under the option.
- `CMakeLists.txt:39` `WARNING` "cuda was not found.  the cuda_blackboard package will not be built.": reached only when `NOT CUDA_FOUND AND NOT hip_FOUND`; under the option a missing HIP stops at line 14 first, so this line is reached only with the option OFF, after `find_package(CUDA)` ran and failed. True.
- Installed `check_gpu_backend.cmake` HIP-build message ("... configured for CUDA (<cause>). ... or rebuild cuda_blackboard with CUDA."): names the cause it detected; "rebuild with CUDA" is a correct remedy whether the HIP build came from the option or a missing CUDA (on a two-toolkit host, rebuild without the option). CUDA-build message ("... configured for HIP. Rebuild cuda_blackboard with -DAUTOWARE_HIP=ON, or configure <consumer> for CUDA."): a CUDA install exists only where CUDA was found, so the option is the way to a HIP build there. Neither says "not found".
- `cmake/cuda_blackboard-hip-extras.cmake`: no message (`find_package(hip CONFIG REQUIRED ...)`).
- The README's sentences ("when CUDA is not found and HIP is ...", "On a host with both CUDA and ROCm, CUDA is used by default; pass `--cmake-args -DAUTOWARE_HIP=ON` ...") describe both paths correctly.
- Runtime messages in `src/` and `include/` (stream, instance-id, producer, copy-constructor, negotiation and publish-failure messages) and the test skip message say nothing about backend selection (list completed by Review 2026-12-03).

### Environment (job directory only; nothing shared on the host was modified)

- TheRock ROCm 10.2.0 wheels in the job venv: `$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx950]==10.2.0'` (replacing the venv's 10.1 links), `rocm-sdk init`. `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`, `rocm-sdk version` 10.2.0, `hipconfig --version` 7.17.26434-0000000, AMD clang 24.0.0git (bdc35841c97f). No `/opt/rocm`, no PyTorch.
- **Compiler the package build invokes: `/usr/bin/c++` (g++ 13.3.0) on both backends** (`Check for working CXX compiler: /usr/bin/c++`; hipcc is located by hip-config and never invoked). CUDA: `/usr/local/cuda` 12.8, found by FindCUDA by default.
- Copied (not moved) from `mi355-20261202-091137-fix3-cuda-blackboard-option-prompt/cbb/`: `env.sh`, `build.sh`, `bk.sh`, `consumer/`, `tools/` (node 22.11.0), the Jazzy source tree `ros2_jazzy/src`, and under `val/` the scripts and throwaway sources (`pipe/`, `probe.sh`, `matrix.sh`, `consumer_variant.sh`, `consumer/`, `ws/src/{cbb_probe,cbb_consumer}`, `acu_src` at bdd6176, `autoware_cmake`). Build outputs were not copied. `sed` replaced the old job path in `env.sh`, `build.sh` and `bk.sh` (the only files holding it; `grep -rl` of the old job name over the copy is now empty). `build.sh`'s summary grep also matches the new line. Jazzy rebuilt from scratch in `<job>/cbb/ros2_jazzy` with the command of Porter 2026-12-02 (vision_opencv `a56ad9a`, negotiated `eac198b`, `git rev-parse`): 152 packages, rc 0, 1 min 21 s. Job venv tooling as in Porter 2026-12-02 (colcon-core 0.21.3, pre-commit 4.7.0). cmake 3.31.6, Python 3.11.17, MAX_JOBS=128.

### Evidence (`<job>/cbb/build.sh <tree> <ws> <args>`, the colcon command of Porter 2026-12-02; 2990b40 built from the fork clone, 70c281a from a detached worktree)

| build | args after `-DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON` | rc | configure line | warnings | installed `cuda_blackboard_USE_HIP` |
|---|---|---|---|---|---|
| OFF, CUDA found | `-DCMAKE_PREFIX_PATH=$ROCM_SDK` | 0 | `Found CUDA: /usr/local/cuda (found version "12.8")`, no HIP line | 0 | FALSE |
| OFF, no CUDA | `... -DCMAKE_DISABLE_FIND_PACKAGE_CUDA=ON -DCUDA_FOUND=FALSE` | 0 | `cuda was not found, building cuda_blackboard with HIP 7.17.26434` | 24 (the 11 known sites) | TRUE |
| ON | `... -DAUTOWARE_HIP=ON` | 0 | **`AUTOWARE_HIP is ON, building cuda_blackboard with HIP 7.17.26434`**, no `Found CUDA` | 24 | TRUE |
| ON, no ROCm prefix | `-DAUTOWARE_HIP=ON` | 1 | `CMake Error at CMakeLists.txt:14`: "AUTOWARE_HIP is ON, but HIP is not found. ..." | - | - |
| OFF, neither | `-DCMAKE_DISABLE_FIND_PACKAGE_CUDA=ON -DCUDA_FOUND=FALSE` | 0 | "cuda was not found.  the cuda_blackboard package will not be built." | 0 | - |

Against 70c281a built the same way (`q_off`, `q_on`, `q_offnocuda`): the 20 `flags.make`/`link.txt` files (42 flag and link lines, workspace path normalized) are **identical in all three pairs** (no `hip` in the OFF-with-CUDA ones), the sorted `-- ` configure lines are identical for OFF-with-CUDA and OFF-no-CUDA and differ for ON only in the status line (`cuda was not found, building ...` at 70c281a), and the installed `share/` trees differ only in the workspace path of the generated setup scripts.

Lint: upstream's pre-commit (`PRE_COMMIT_HOME=<job>/cbb/precommit-cache`, fresh cache, node 22.11.0 from the copied `tools/`) `pre-commit run --files CMakeLists.txt`: rc 0, tree unchanged. `ament_lint_cmake CMakeLists.txt`: the same 4 upstream `if (`/`endif ()` hits (lines 20-26), nothing in this change. `python3 utils/prose.py` on the commit message and on the extracted squash draft: clean. `python3 utils/jargon.py` on both, and `--port cuda_blackboard`: clean.

`moatlib.py classify cuda_blackboard 70c281a 2990b40`: `class=mixed arch_independent=False inert=False` (token count differs in `CMakeLists.txt`), so every platform owes a revalidation at 2990b40.

### Records updated

- "Porter 2026-12-02": the status-line claim and evidence items 2 and 4 now say what 2990b40 prints (the 70c281a quotes stay, as what that build printed).
- "Install as a dependency": the two status lines.
- The squash draft: now f12be44 + 2fb09b1 + de6abeb + 70c281a + 2990b40; one sentence in the HIP paragraph ("The configure log says whether HIP was selected by the option or because CUDA was not found."). The Test Plan quotes no status line and is unchanged.

## Review 2026-12-03 (reviewer role, linux-gfx950 fleet job; delta 70c281a...2990b40)

Scope: `git diff 70c281a...2990b40` (one commit, `CMakeLists.txt` +5/-1) and its message, plus this round's records ("Porter 2026-12-03", the edits to "Porter 2026-12-02", "Install as a dependency" and the squash draft). This job wrote the delta, so the pr-review skill ran with three independent child agents that had no part in writing it. (a) Code, every configure path, CMake 3.14, the other messages in the package and the installed check, commit hygiene (own configure copy in `<job>/cbb/review_a/`). (b) The behavioral claims, in its own builds of `git archive` exports of 2990b40 and 70c281a (`<job>/cbb/review_b/`). (c) The records and the squash draft against the code and the porter's logs. The reviewer re-checked every finding below by hand.

**Verdict: review passed.** No finding in code or build files.

### Commit text (2990b40's message is rewritten in the PR-prep squash; recorded, not changed on the fork)

1. **The Test Plan's three commands, run in order in one workspace, do not show the third result.** `AUTOWARE_HIP` is a cached `option()`, so after the second command (`-DAUTOWARE_HIP=ON`) the third (`-DCMAKE_DISABLE_FIND_PACKAGE_CUDA=ON -DCUDA_FOUND=FALSE`) still prints `AUTOWARE_HIP is ON, building cuda_blackboard with HIP 7.17.26434` (agent (a); re-checked by the reviewer by reconfiguring a copy of `<job>/cbb/p_on` with the third command's arguments: that line, `AUTOWARE_HIP:BOOL=ON` in the cache). Each porter build was in a fresh workspace (`build.sh` recreates it), so the evidence stands; only the instruction is incomplete. Plain `colcon build` also does not echo STATUS lines to the console (they are in `log/latest_build/cuda_blackboard/stdout.log`). No squash text depends on it: the squash draft's Test Plan does not carry this command.

### Record and draft findings (verified, corrected in place, each marked "Review 2026-12-03")

1. Squash-draft preamble: it said the both-toolkits sentence (HIP with the option passes the tests 20 times) was repeated at 2990b40 by Porter 2026-12-03 and by the gfx950 validation. The porter only built, and nothing was validated at 2990b40 yet; reworded (agent (c)).
2. Squash draft, Test Plan: "With -DAUTOWARE_HIP=ON and no ROCm prefix, configuration stops with the message." holds only in a fresh workspace: in a reused one the cached `hip_DIR` still finds HIP (re-checked by the reviewer on a copy of `p_on` with `-UCMAKE_PREFIX_PATH`: the ON status line, no error). Now "configuration in a fresh workspace stops with the message". `utils/prose.py` and `utils/jargon.py` on the re-extracted draft: clean.
3. "Install as a dependency" said autoware_cuda's fork "still spells" its option `AUTOWARE_CUDA_USE_HIP` at `moat-port` bdd6176 and its check "still reacts" to it. The fork's `moat-port` is e44f3b9 (`git ls-remote`), whose `autoware_cuda_utils/CMakeLists.txt:7` is `option(AUTOWARE_HIP ...)` and whose check tests `AUTOWARE_HIP`; no `AUTOWARE_CUDA_USE_HIP` remains. That round is not reviewed yet (stage `porting`, lock on linux-gfx942). Both places now say bdd6176 and e44f3b9 apart (agent (c), re-checked by grep in `<job>/cbb/acu_tip`).
4. The Porter 2026-12-03 message audit listed only three runtime messages as if complete; the list now covers `src/` and `include/` (copy-constructor, negotiation, publish-failure messages, e.g. `cuda_blackboard_async_publisher.hpp:82`). None mentions backend selection; the conclusion stands.

### Not findings

- Agent (a): the if/else is true on all five paths (OFF+CUDA, OFF+no CUDA+HIP, ON+HIP, ON+no HIP stops at :14 first, OFF+neither); CMake 3.14 syntax; the line-39 warning, both installed-check messages, the hip extras and the README stay true under the option; the CUDA path is untouched; title 61 chars, `[ROCm]` fits, ASCII, AI disclosure in prose, no trailer, fenced Test Plan; the wording carries to autoware_cuda_utils with the package name swapped.
- Agent (b), every claim of the porter's table reproduced: OFF/CUDA, OFF/no CUDA, ON, ON without prefix (rc 1 at `CMakeLists.txt:14`; with `ROCM_PATH` set instead, rc 0 and the ON line), OFF/neither; the 20 `flags.make`/`link.txt` identical to 70c281a in all three builds; configure output differs only by the ON status line; ON `CMakeCache.txt` identical across the commits. Reconfiguring ON->OFF->ON prints a true line each time and switches the link (`libamdhip64` / `libcudart_static.a`); OFF->ON->OFF prints no backend line on the last OFF because FindCUDA reports "Found CUDA" only on a build directory's first find (pre-existing, nothing false printed). `-DCUDA_TOOLKIT_ROOT_DIR=/nonexistent` also hides CUDA (`Could NOT find CUDA`, then the "cuda was not found, building" line); removing `/usr/local/cuda` from PATH alone does not (FindCUDA's default). Side notes that predate this commit: the 11 `-Wunused-result` sites (24 lines) on HIP, upstream's `${CUDA_FOUND}` test needing a defined variable, a stale `cuda_blackboard-hip-extras.cmake` left in an install directory after HIP->CUDA (not listed in `_extras`, never loaded).
- Agent (c): every other claim in the round's records holds (diffstat, table rows against the logs, the identity claims, versions, no copied file pointing at the old job directory, autoware_cuda's line 24 at e44f3b9, the squash header's commit list, the new squash sentence).

For the validator: the copied `val/acu_src` is autoware_cuda bdd6176 (its build flag is `-DAUTOWARE_CUDA_USE_HIP=ON`), the harness recorded for this run. It is kept, because e44f3b9 is unreviewed.

## Validation 2026-12-03 (linux-gfx950) (validator role, linux-gfx950 fleet job, at 2990b404105a2886916b6095e0e3d95ff06fee24, built with `-DAUTOWARE_HIP=ON`)

Result: **pass at 2990b40** (`moat-port`, built from `projects/cuda_blackboard/src` into an empty workspace `<job>/cbb/ws_val`, tracked tree clean). Full recipe of "Validation 2026-12-01b" (gfx942 at de6abeb), not a carry-forward, on a host with both toolkits, so the package was built with the option. The backend-check consumers ran with real CUDA 12.8 (no stub toolkit needed here).

**Device.** Probe: `name='AMD Instinct MI355X' arch=gfx950:sramecc+:xnack- CUs=256 mem=288.0 GiB warpSize=64 pciBus=21 (0x15)`, `HIP_VISIBLE_DEVICES=3` pinned by the dispatcher. AMD log: `Gfx Major/Minor/Stepping: 9/5/0`, `Device ID: 0x75a3`. wave64. A whole MI355X (256 CUs), not a partition.

Environment: as in "Porter 2026-12-03" (TheRock ROCm 10.2.0 wheels in the job venv, `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`, HIP 7.17.26434; ROS 2 Jazzy rebuilt in `<job>/cbb/ros2_jazzy`; `<job>/cbb/env.sh` sets `LD_LIBRARY_PATH=$ROCM_SDK/lib`, `ROS_LOCALHOST_ONLY=1`, `ulimit -c 0`). **Compiler invoked: `/usr/bin/c++` -> `/usr/bin/x86_64-linux-gnu-g++-13`, g++ 13.3.0** (`CMAKE_CXX_COMPILER:FILEPATH=/usr/bin/c++`, 23 `/usr/bin/c++` compile/link lines in the verbose log). The only hipcc mention is hip-config's "Using hipcc from relative path"; hipcc is never invoked. `libcuda_blackboard.so` NEEDs `libamdhip64.so.7`, which resolves to the job venv's 10.2 SDK. The SDK's `lib/llvm/bin/clang++` compiled only the consumers' `.hip` TUs. Every GPU run was under `timeout`.

### Build and gate tests (wrapped in `utils/timeit.sh`; `<job>/cbb/scripts/val_build.sh`, `val_test.sh`)

```
MAKEFLAGS=-j$MAX_JOBS colcon build --event-handlers console_direct+ --base-paths <fork clone> --packages-up-to cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DCMAKE_VERBOSE_MAKEFILE=ON -DCMAKE_PREFIX_PATH=$ROCM_SDK -DAUTOWARE_HIP=ON
timeout 1800 colcon test --base-paths <fork clone> --packages-select cuda_blackboard --event-handlers console_direct+ --ctest-args --repeat until-fail:20
colcon test-result --verbose --test-result-base build/cuda_blackboard
```
- Build: rc 0, 18.2 s, `-- AUTOWARE_HIP is ON, building cuda_blackboard with HIP 7.17.26434`, no `Found CUDA`, and the "will not be built" warning does not fire. Built: `libcuda_blackboard.so`, both example component libraries and all 3 tests. Warnings: only the 11 known `-Wunused-result` sites (24 lines).
- **Installed backend check:** `set(cuda_blackboard_USE_HIP TRUE)`; `_extras` is `cuda_blackboard-hip-extras.cmake;check_gpu_backend.cmake;ament_cmake_export_dependencies-extras.cmake;...`.
- Tests: rc 0, `100% tests passed, 0 tests failed out of 3`, 19.78 s. ctest `Passed`: test_publish_mailbox 20, test_cuda_blackboard_publisher 20, test_cuda_blackboard_async_publisher 20. gtest: 60 `[  PASSED  ]`, **0 `[  FAILED  ]`, 0 `[  SKIPPED ]`**. `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`.
- Not run: no ament lint test is registered (as upstream), and `test_start_worker_thread` exists only in the scoped-out `ENABLE_AGNOCAST` build.
- **On the GPU:** `AMD_LOG_LEVEL=3 timeout 300 ./test_cuda_blackboard_publisher`: rc 0, `[  PASSED  ] 2 tests.`, `Enumerated GPU agents = 1`, 62 `Returned hipSuccess` and 0 other returns. Calls: hipMemPoolCreate 1, hipMallocFromPoolAsync 3, hipMemsetAsync 3, hipMemcpyAsync 4, hipEventRecord 8, hipStreamWaitEvent 5, hipFreeAsync 3, identical to gfx942 and gfx1201 at de6abeb.
- **Non-GPU baseline** (CUDA hidden with `-DCMAKE_DISABLE_FIND_PACKAGE_CUDA=ON -DCUDA_FOUND=FALSE`, no ROCm prefix, because this host has CUDA): upstream `e4e1206` (detached worktree) prints "cuda was not found.  the cuda_blackboard package will not be built.", builds only `test_publish_mailbox`, and passes it 20/20 (`Summary: 5 tests, 0 errors, 0 failures, 0 skipped`). The port at 2990b40 built the same way: the same output, 20/20. No regression.

### Extra checks (throwaway sources in `<job>/cbb/val/`, not committed)

1. **Example pipeline** (`val/pipe/run.sh <job>/cbb/ws_val`): `ros2 launch cuda_blackboard example.launch.py image_path:=in.png` with the generated 64x48 PNG. The rclpy subscriber received 3 of 3 messages, each `64x48 bgr8 step=192 bytes=9216`, byte-identical to the input's BGR. 3 `Received message with resolution: 48 x 64` lines, `process has finished cleanly`, launch rc 0, 0 error lines.
2. **Probe** (`val/probe.sh <job>/cbb/ws_val val`; `ldd` resolves `libcuda_blackboard.so` to `ws_val`). Every run rc 0 with `probe OK (fails=0)`:
   - (a) **Stream-less subscriber, 1000 messages** (deprecated constructor, `cudaStreamLegacy`): CudaPointCloud2 published 1001, received 1000, 0 mismatches, 0 non-device, `last_error=hipSuccess`; CudaImage the same. The library printed its expected legacy-stream warning. Created non-blocking stream: 1001/1000, 0 mismatches, hipSuccess, for both types.
   - (b) Pool: threshold reads back 1073741824. Holding 50 x 4 MiB: used 200 MiB, reserved 256 MiB; after free + sync reserved 128 MiB in both rounds (warm 20.7/19.9 us; cold 173.7/13.0 us). With `CUDA_BLACKBOARD_MEM_POOL_RELEASE_THRESHOLD_MB=64`: reads back 67108864, reserved after free 0 MiB in both rounds. The known `hip-vmheap-unmap-threshold-lost-or-overtrimmed` picture; performance only.
   - (c) 1 MiB PointCloud2 through the constructor and the TypeAdapter in both directions: byte-identical, device memory.
   - (d) Every probe run exited 0.
   - `cbb_consumer` (HIP variant): builds (`cuda_blackboard_USE_HIP=TRUE`), `consumer OK`, rc 0.
3. **Step-1 consumer matrix** (`val/matrix.sh <job>/cbb/ws_val val`, log `val/cv/val.log`). autoware_cuda_utils from AMD-Ecosystem/autoware_cuda **bdd6176** (`val/acu_src`, checked equal to `git archive bdd6176` except the `autoware_tensorrt_common/COLCON_IGNORE`), autoware_cmake 9849ad2, built in `val/ws_acu` with `-DAUTOWARE_CUDA_USE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx950`: `cuda is not found, building autoware_cuda_utils with HIP 7.17.26434`, installed `set(autoware_cuda_utils_USE_HIP TRUE)`. Variants 1-7 and 5 in the `<depend>` layout: **8/8 configure with `cuda_blackboard_USE_HIP=TRUE`, 8/8 builds rc 0, 16/16 executables (g++ `.cpp` and clang `.hip`) `consumer OK`, rc 0, on the GPU.** The `cuda_runtime.h` opened per variant matches the gfx1201 table at de6abeb (own `hip_full`/`hip_partial` for 1-4, 6, 7; autoware_cuda_utils's for 5 and 5-depend).
4. **Backend check against this HIP install** (`<job>/cbb/bk.sh ws_val <case>`, real CUDA 12.8, log `<job>/cbb/bk_val.log`). `plain`, `enable_language(HIP)` before/after the dependencies, and `-DAUTOWARE_HIP=ON`: rc 0, `cuda_blackboard_USE_HIP=TRUE`. rc 1 at configure from `check_gpu_backend.cmake:19` with "cuda_blackboard was built with HIP, but bk_consumer is configured for CUDA (...)": `enable_language(CUDA)` before (immediate) / after (deferred) `(the CUDA language)`; `find_package(CUDA REQUIRED)` before (immediate) / after (deferred) `(CUDA_FOUND)`; cuda_blackboard found inside a function (`in function: cuda_blackboard_USE_HIP=TRUE`) then `find_package(CUDA)` (deferred, `(CUDA_FOUND)`; case `find_in_function_cuda` added to this job's copy of `bk_consumer`); `find_package(CUDAToolkit REQUIRED)` after (deferred, `(CUDAToolkit_FOUND)`).
5. **Backend check against a CUDA install of 2990b40** (the OFF build `<job>/cbb/nv/ws_fork` of the CUDA compile check below): `plain` rc 0 `USE_HIP=FALSE`; `enable_language(HIP)` before (immediate) / after (deferred), cuda_blackboard found in a function then HIP (deferred), and `-DAUTOWARE_HIP=ON` with no HIP language (immediate): rc 1 from `check_gpu_backend.cmake:26`, "cuda_blackboard was built with CUDA, but bk_consumer is configured for HIP. Rebuild cuda_blackboard with -DAUTOWARE_HIP=ON, or configure bk_consumer for CUDA."; `-DAUTOWARE_CUDA_USE_HIP=ON` and `find_package(CUDA)` after the dependencies: rc 0.

### Other gates

- `python3 utils/jargon.py --port cuda_blackboard`: clean. The README documents the ROCm build next to the CUDA requirement (lines 6-9), including the option and `cuda_blackboard_USE_HIP`.
- `git -C projects/cuda_blackboard/src status --porcelain`: empty, HEAD 2990b40.

## CUDA compile check at 2990b40 (2026-12-03, linux-gfx950 fleet job; real nvcc, the OFF build on this host)

Same recipe as "CUDA compile check at de6abeb". It is a compile check only and changes no state. Result: **pass. The CUDA path did not regress.** Fork `2990b404105a2886916b6095e0e3d95ff06fee24` was compared with upstream `e4e1206e30e8f119a833ac8b8d33bc04cfd58e5f` (still upstream's `main`, and the merge base) and with de6abeb. The compile and link lines are identical to both. Each tree has 0 compiler warnings. NEEDED and the exported symbols are identical. **At one path, every compiled output of 2990b40 is byte-identical to de6abeb's.** The installed tree differs from de6abeb only in `check_gpu_backend.cmake`'s CUDA-build branch (70c281a's `AUTOWARE_HIP` condition and message).

Toolchain: `/usr/local/cuda/bin/nvcc` V12.8.93 (`cuda_12.8.r12.8/compiler.35583870_0`), g++ 13.3.0 (`/usr/bin/c++`), CMake 3.31.6, Ubuntu 24.04, Python 3.11.17 (job venv), colcon-core 0.21.3, MAX_JOBS=128. ROS 2 Jazzy: the `<job>/cbb/ros2_jazzy` build of "Porter 2026-12-03". Trees: `git archive` exports of 2990b40, de6abeb and e4e1206 from the fork clone in `<job>/cbb/nv/{fork,cde6,upst}`. Workspaces have equal-length names (`ws_fork`, `ws_cde6`, `ws_upst`). The harness `build_cbb.sh`, `linecheck.py`, `tu/consumer_{unique,sub}.{cpp,cu}` and `consumer/cbb_consumer` (CUDA variant) were copied from `mi355-20261201-145303-nvcc3-cuda-blackboard-prompt/cbb/`, with the job path replaced in `build_cbb.sh`.

```
export PATH=/usr/local/cuda/bin:$FLEET_VENV/bin:$PATH MAKEFLAGS=-j$MAX_JOBS
source <ros2_jazzy>/install/setup.bash
colcon build --event-handlers console_direct+ --packages-select cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DCMAKE_VERBOSE_MAKEFILE=ON
colcon build --event-handlers console_direct+ --packages-select cbb_consumer --cmake-args -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DCMAKE_VERBOSE_MAKEFILE=ON
```

1. **Configure and compile.** All three trees: rc 0, `-- Found CUDA: /usr/local/cuda (found version "12.8")`, no case-insensitive `hip` in any build log, **0 compiler `warning:` lines**, 17 objects each. CMake warnings, the same 4 in each tree: FindCUDA CMP0146 (at `CMakeLists.txt:9` in 2990b40 and `:5` in de6abeb/upstream, where the `find_package(CUDA)` line sits) and the gtest_vendor `cmake_minimum_required` deprecation.
2. **Compile and link lines.** All 20 `flags.make`/`link.txt` files under `build/cuda_blackboard` (132 lines including headers), workspace path normalized: **2990b40 identical to de6abeb and to upstream**, with no `hip`. 5 link lines use `libcudart_static.a`, as upstream.
3. **Installed artifacts.** NEEDED of `libcuda_blackboard.so`: the same 13 libraries in all three trees, none of them HIP or CUDA. Exported dynamic symbols: 1973, identical in all three. Installed file list: identical to de6abeb. Against upstream it adds `include/cuda_blackboard/cuda_runtime_compat.hpp` and `share/cuda_blackboard/cmake/check_gpu_backend.cmake`. `share/cuda_blackboard/cmake/` against de6abeb differs only in `check_gpu_backend.cmake` lines 25-29: `AUTOWARE_HIP` replaces `AUTOWARE_CUDA_USE_HIP`, and the remedy now reads "Rebuild cuda_blackboard with -DAUTOWARE_HIP=ON, or configure ... for CUDA.". Against upstream it adds that file, and `cuda_blackboardConfig.cmake`'s `_extras` gains it.
4. **Objects at an identical path.** Each tree was copied in turn to `same_src` and built in one workspace (`ws_same`, saved as `same_upst`, `same_cde6`, `same_fork`). **2990b40 vs de6abeb: all 31 build-tree outputs are byte-identical** (17 objects, 3 shared libraries, 5 executables, 2 gtest archives, and 4 CMake compiler-ID/ABI binaries). **So are the 5 installed binaries.** `diff -rq` of the two installs shows only `check_gpu_backend.cmake`. 2990b40 vs upstream: 21 of 31 are byte-identical. The other 10 pass the disassembly check that masks `$0x..` immediates: `cuda_blackboard_publisher` 2, `cuda_blackboard_subscriber` 8, `cuda_image` 5, `cuda_message_impl_detail` 7, `cuda_pointcloud2` 14, each publisher test object 1, `libcuda_blackboard.so` 36, each test executable 1. The only differing non-text sections are the rcutils logging-location data (plus build-id in linked files). All of this is the same as at de6abeb.
5. **Consumer package.** `cbb_consumer` (`find_package(CUDA REQUIRED)` + `include_directories(SYSTEM ${CUDA_INCLUDE_DIRS})`) configures with **`cuda_blackboard_USE_HIP=FALSE`** against 2990b40 and de6abeb (empty against upstream). **All three trees: rc 0, 0 warnings, both executables linked against real CUDA 12.8** (`libcudart_static.a` on both link lines). Not run (the check is compile-only).
6. **The same two TUs by hand**, in each tree. `consumer_unique` uses `-isystem <install>/include -isystem /usr/local/cuda/include`. `consumer_sub` uses that tree's colcon `CXX_DEFINES`/`CXX_INCLUDES` (39 `-isystem` dirs, including `/usr/local/cuda/include`). Three compilers: `g++ -std=c++17`, `g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror`, and `nvcc -std=c++17 -Xcompiler -Wall,-Wextra,-Werror` on the `.cu` copies. **All 18 compiles rc 0.** The only stderr is nvcc's default-arch notice, once per nvcc compile. g++ `consumer_sub` objects are byte-identical across all three trees. nvcc objects have identical disassembly, 2990b40 vs de6abeb. `consumer_unique`, recompiled against each tree's same-path install copied to one include directory: 2990b40 and de6abeb are byte-identical (`-std=c++17` and `-std=c++20`), and against upstream only the 7 known `__LINE__` immediates differ.
7. **Backend check, CUDA install of 2990b40 (`nv/ws_fork`), and HIP install with real nvcc:** see "Validation 2026-12-03 (linux-gfx950)" extra checks 4 and 5. Against the upstream CUDA install, `enable_language(HIP)`, `-DAUTOWARE_HIP=ON` and `-DAUTOWARE_CUDA_USE_HIP=ON` are all rc 0 (no check there). Against the de6abeb CUDA install, `enable_language(HIP)` and `-DAUTOWARE_CUDA_USE_HIP=ON` are rc 1 and `-DAUTOWARE_HIP=ON` is rc 0, so the rename is the only change in what is detected.

With this pass, the squash draft's CUDA 12.8 sentence ("With CUDA 12.8 the same colcon build takes the CUDA branch and compiles with no warnings.") is backed at 2990b40.

### HIP fallback build, de6abeb vs 2990b40 at one path (for the other platforms' revalidation)

gfx942 and gfx1201 have no CUDA, so they take the OFF fallback. That build was made here for both trees, at one path (`<job>/cbb/hws`, saved as `hsame_cde6` and `hsame_fork`), with `"-DCMAKE_PREFIX_PATH=$ROCM_SDK" -DCMAKE_DISABLE_FIND_PACKAGE_CUDA=ON -DCUDA_FOUND=FALSE`. Both print `cuda was not found, building cuda_blackboard with HIP 7.17.26434` and install `USE_HIP TRUE`. **All 27 build outputs are byte-identical** (objects, the 3 shared libraries, executables, tests and gtest archives). `diff -rq` of the installs shows only `check_gpu_backend.cmake`, whose difference is in its CUDA-build branch, which a HIP install never takes. The package has no device code, and g++ compiles every file, so the HIP outputs do not depend on the GPU target.

## Owed after this round (at 2990b404105a2886916b6095e0e3d95ff06fee24)

`moatlib.py classify cuda_blackboard de6abeb 2990b40` is `mixed` (70c281a and 2990b40 both touch `CMakeLists.txt`), so no `source-class` carry-forward is possible. linux-gfx950: **completed at 2990b40** (above). linux-gfx1100 (wave32; validated at 9e0fb86): the selector offers it `revalidate` at 2990b40 too; a gfx1100 completion at 2990b40 would also satisfy the wave32 gate, in place of gfx1201.

- **linux-gfx942 (wave64; validated at de6abeb)**: revalidate at 2990b40, or carry forward. Done 2026-12-04: full run, pass at 2990b40, see "Validation 2026-12-04 (linux-gfx942)" below. The wave64 gate is already satisfied at 2990b40 by linux-gfx950. gfx942 shows `revalidate`, and a platform that is behind blocks nothing as long as it is not failed. Its own options:
  - The full recipe of "Validation 2026-12-01b": no option, CUDA absent. The status line to grep is `cuda was not found, building cuda_blackboard with HIP` (unchanged on that path).
  - `moatlib.py carry-forward cuda_blackboard linux-gfx942 2990b40 binary-equiv --host-checked "<reason>"`, citing the same-path HIP fallback comparison above (27/27 identical; only the check file's CUDA branch differs). Choosing carry-forward over a run is that host's validator's call, or Jeff's. This job did not write another platform's record.
- **linux-gfx1201 (wave32 gate; validated at de6abeb)**: the same two options. The wave32 gate is **not** satisfied at 2990b40 until gfx1201 (or gfx1100) completes there, so this item blocks `pr-ready`. For a full run, use the recipe of "Validation 2026-12-01c (linux-gfx1201)", where autoware_cuda_utils is built with `-DAUTOWARE_CUDA_USE_HIP=ON` at bdd6176/34ea083, or with `-DAUTOWARE_HIP=ON` from e44f3b9 once that round has passed review.
- **CUDA compile check at 2990b40**: done (above).
- **Then, for Jeff**:
  - The PR-prep squash of f12be44 + 2fb09b1 + de6abeb + 70c281a + 2990b40 with the draft above (signed; the tree must be identical to 2990b40). Show it to him first. Next, Jeff's forced push of `moat-port`, `squash-carry-forward`, and his renewed `/moat approve` on AMD-Ecosystem/cuda_blackboard#1.
  - Decision 11 Q4 (the squash message) is still unruled.
  - autoware_cuda's message fix should use the wording recorded in "Porter 2026-12-03": `AUTOWARE_HIP is ON, building autoware_cuda_utils with HIP ${hip_VERSION}` under the option, with its existing line otherwise.

## Validation 2026-12-03 (linux-gfx1201) (validator role, linux-gfx1201 fleet job; AMD Radeon AI PRO R9700, gfx1201, wave32, HIP_VISIBLE_DEVICES=3 pinned by the dispatcher)

Result: **pass at 2990b404105a2886916b6095e0e3d95ff06fee24** (`moat-port`, a fresh clone in `projects/cuda_blackboard/src` built into an empty workspace `<job>/ws_val`, tracked tree clean). A full revalidation, not a carry-forward, with the recipe of "Validation 2026-12-01c (linux-gfx1201)" at de6abeb. The package was built with the option OFF, the default path on this host, which has no CUDA. Every gate count matches that run line for line. The package was also built once with `-DAUTOWARE_HIP=ON` to show the new status line, and its tests passed there too. GPU work ran one process (pair) at a time; nothing stalled (ROCm/rocm-systems#17484 was not hit).

**Device.** Probe: `name='AMD Radeon AI PRO R9700' arch=gfx1201 CUs=32 mem=31.9 GiB warpSize=32 pciBus=6`. That is the card of the 2fb09b1 run, not the pciBus 3 card of the de6abeb run. The AMD log shows `Gfx Major/Minor/Stepping: 12/0/1, Device ID: 0x7551`, and `Enumerated GPU agents = 1`.

### Environment (job directory only; nothing shared on the host was modified)

- ROCm: `$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx1201]==10.2.0'` (this replaced the venv's 10.1 links), then `rocm-sdk init`. `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`, `rocm-sdk version` 10.2.0, `hipconfig --version` 7.17.26434-0000000. No `/opt/rocm`, no `ROCM_PATH`, no PyTorch. pip printed the usual resolver complaints about the base env's 10.1 `rocm-sdk-device-*` links.
- **Compiler the package build invokes: `/usr/bin/c++` -> `/usr/bin/x86_64-linux-gnu-g++-13`, g++ 13.3.0** (`CMAKE_CXX_COMPILER:FILEPATH=/usr/bin/c++`). The verbose log has 25 distinct `/usr/bin/c++` compile/link outputs, the same set as de6abeb's log. The line-start count is 22 here and was 23 there; the difference comes from interleaved console output. The only hipcc mention is hip-config's "Using hipcc from relative path"; hipcc is never invoked. `libcuda_blackboard.so` NEEDs `libamdhip64.so.7`, which resolves to the job venv's 10.2 SDK. The SDK's `lib/llvm/bin/clang++` (`CMAKE_HIP_COMPILER`) compiled only the consumer matrix's `.hip` TUs.
- Copied, not moved, from the 2026-12-01c gfx1201 job (`gfx1201-20261201-145237-val3-cuda-blackboard-w32-prompt`): `ros2_jazzy/install`, `deps/` (`prefix` with OpenCV 4.6.0, and the `cuda-12.8` toolkit assembled from wheels for the negative cases), `scripts/`, `acu_src/` (autoware_cuda 34ea083 with `autoware_tensorrt_common/COLCON_IGNORE`, autoware_cmake 9849ad2), and the throwaway sources (`agent_space/consumer`, `agent_space/pipe`, `agent_space/ws/src/{cbb_probe,cbb_consumer}`). `sed` rewrote the old job path in 299 text files of the copies. No binary held it, and a grep of the copies for the old path now finds nothing. Build outputs (`ws_acu`, the probe workspace) were rebuilt here. Re-verified by use: the build, the tests, the launch, every probe and the consumers below ran against the copies. `val_build.sh` gained `"${@:3}"` so extra cmake arguments can be passed.
- Job venv tooling: `colcon-common-extensions vcstool empy==3.3.4 lark catkin_pkg pyyaml pytest flake8 pydocstyle numpy setuptools` (colcon-core 0.21.3). cmake 3.31.6, Python 3.11.17, Ubuntu 24.04, MAX_JOBS=24. Run environment `<job>/scripts/env.sh` as before (`LD_LIBRARY_PATH=$ROCM_SDK/lib:<job>/deps/prefix/lib`, `ROS_LOCALHOST_ONLY=1`, `ulimit -c 0`). Every GPU run was under `timeout`.

### Build and gate tests (wrapped in `utils/timeit.sh`; `<job>/scripts/val_build.sh`, `val_test.sh`)

```
MAKEFLAGS=-j$MAX_JOBS colcon build --event-handlers console_direct+ --base-paths <fork clone> --packages-up-to cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$ROCM_SDK;<job>/deps/prefix" -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DCMAKE_VERBOSE_MAKEFILE=ON
timeout 1800 colcon test --base-paths <fork clone> --packages-select cuda_blackboard --event-handlers console_direct+ --ctest-args --repeat until-fail:20
colcon test-result --verbose --test-result-base build/cuda_blackboard
```
- Build (OFF): rc 0, 19.4 s. `-- cuda was not found, building cuda_blackboard with HIP 7.17.26434`, and the "will not be built" warning does not fire. Built: `libcuda_blackboard.so`, both example component libraries and all 3 tests. The set of build outputs is identical to de6abeb's `ws_val` on this host. Warnings: only the 11 known `-Wunused-result` sites (24 `warning:` lines).
- **Installed backend check:** `set(cuda_blackboard_USE_HIP TRUE)`. `_extras` is `cuda_blackboard-hip-extras.cmake;check_gpu_backend.cmake;ament_cmake_export_dependencies-extras.cmake;...`.
- Tests: rc 0, total test time 19.71 s, `100% tests passed, 0 tests failed out of 3`. ctest `Passed`: test_publish_mailbox 20, test_cuda_blackboard_publisher 20, test_cuda_blackboard_async_publisher 20. gtest: 60 `[  PASSED  ]`, **0 `[  FAILED  ]`, 0 `[  SKIPPED ]`**. `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`.
- Not run: no ament lint test is registered (as upstream), and `test_start_worker_thread` exists only in the scoped-out `ENABLE_AGNOCAST` build.
- **On the GPU:** `AMD_LOG_LEVEL=3 timeout 300 ./test_cuda_blackboard_publisher`: rc 0, `[  PASSED  ] 2 tests.`, 62 `Returned hipSuccess` and 0 other returns. Calls: hipMemPoolCreate 1, hipMallocFromPoolAsync 3, hipMemsetAsync 3, hipMemcpyAsync 4, hipEventRecord 8, hipStreamWaitEvent 5, hipFreeAsync 3. These are identical to de6abeb on gfx1201 and gfx942, and to 2990b40 on gfx950.
- **Non-GPU baseline:** upstream `e4e1206` (still upstream `main`; a detached worktree, same environment and scripts, since removed) prints "cuda was not found.  the cuda_blackboard package will not be built.", builds only `test_publish_mailbox`, and passes it 20/20 (`100% tests passed ... out of 1`, `Summary: 5 tests, 0 errors, 0 failures, 0 skipped`). The port passes it 20/20 too: no regression.

### The option ON (fresh workspace `<job>/ws_on`, `val_build.sh <fork clone> <job>/ws_on -DAUTOWARE_HIP=ON`)

- rc 0, 19.5 s, **`-- AUTOWARE_HIP is ON, building cuda_blackboard with HIP 7.17.26434`**, `AUTOWARE_HIP:BOOL=ON` in the cache, and no "Could NOT find CUDA" (FindCUDA is not called). Warnings: the same 24 lines. Installed `set(cuda_blackboard_USE_HIP TRUE)`.
- Compared with the OFF build (`ws_val`), after normalizing the workspace path: the 20 `flags.make`/`link.txt` files are identical. The sorted `-- ` configure lines differ only in the status line and the OFF build's `Could NOT find CUDA (missing: ...)`.
- Tests on the GPU, same command: rc 0, `100% tests passed, 0 tests failed out of 3`, 19.32 s, 60 `[  PASSED  ]`, 0 `[  FAILED  ]`, 0 `[  SKIPPED ]`, `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`.
- With the option ON and no ROCm prefix (a fresh workspace, no `ROCM_PATH`, no `/opt/rocm`): rc 1, `CMake Error at CMakeLists.txt:14 (message): AUTOWARE_HIP is ON, but HIP is not found.  Add the ROCm prefix to CMAKE_PREFIX_PATH or set ROCM_PATH.`

### Same-path HIP fallback build, de6abeb vs 2990b40 (reproduces the gfx950 job's comparison on this host)

`git archive` of each commit was extracted to `<job>/hsrc` and built with `val_build.sh` into `<job>/hws`, one after the other (saved as `hsame_de6abeb` and `hsame_2990b40`). Both print `cuda was not found, building cuda_blackboard with HIP 7.17.26434`. **All 27 build outputs are byte-identical** (objects, the 3 shared libraries, executables, tests and gtest archives). `diff -rq` of the installs shows only `check_gpu_backend.cmake`.

### Extra checks (throwaway packages in `<job>/agent_space/`, not committed; `<job>/scripts/val_extra.sh <job>/ws_val`)

1. **Example pipeline.** `timeout 90 ros2 launch cuda_blackboard example.launch.py image_path:=in.png` with the generated 64x48 RGB PNG. The rclpy subscriber received 3 of 3 messages, each `64x48 bgr8 step=192 bytes=9216` and byte-identical to the input's BGR. There were 3 `Received message with resolution: 48 x 64` lines. On SIGINT the log shows `process has finished cleanly`, launch rc 0, and no error lines.
2. **Probe** (`cbb_probe`, built against the ws_val install; `ldd` resolves `libcuda_blackboard.so` to `ws_val`). Every run was rc 0 with `probe OK (fails=0)`:
   - (a) **Stream-less subscriber, 1000 messages** (deprecated constructor, `cudaStreamLegacy`): published 1003, received 1000, 0 mismatches, 0 non-device, `last_error=hipSuccess`. The library printed its expected legacy-stream warning. Non-blocking user stream: 1003/1000, 0 mismatches, hipSuccess.
   - (b) Pool. Full probe (warm): the threshold reads back 1073741824. Holding 50 x 4 MiB: used 200 MiB, reserved 256 MiB. After free + sync: reserved 256 MiB in both rounds (66.2/38.9 us, then 36.5/34.6 us). Cold, default threshold: reserved after free 128 MiB, then 256 MiB (237.3/39.0 us, then 35.0/31.1 us). Cold, `CUDA_BLACKBOARD_MEM_POOL_RELEASE_THRESHOLD_MB=64`: reads back 67108864, reserved after free 0 MiB in both rounds (232.2/40.1 us, then 61.6/32.2 us). The 128-or-256 MiB mix is the run-to-run variance already recorded, the known `hip-vmheap-unmap-threshold-lost-or-overtrimmed` picture, and it affects performance only.
   - (c) 1 MiB PointCloud2 ROS -> CUDA -> ROS: byte-identical, device memory.
   - (d) Every probe run exited 0.
3. **Consumer check** (`cbb_consumer`): builds under `-Werror`, prints `consumer OK`, rc 0.
4. **Step-1 consumer matrix against the installed package** (`<job>/scripts/matrix.sh <job>/ws_val val`, log `agent_space/cv/val.log`). autoware_cuda_utils is AMD-Ecosystem/autoware_cuda **34ea083**, the harness recorded at de6abeb. Its fork tip is now fafc0a1, but that round is still in review, so the 34ea083 harness was kept. It was built in `<job>/ws_acu` with `-DAUTOWARE_CUDA_USE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201` and printed `cuda is not found, building autoware_cuda_utils with HIP 7.17.26434`. Its installed check reads `set(autoware_cuda_utils_USE_HIP TRUE)`.

   | variant | configure | build | `.cpp` / `.hip` | `cuda_runtime.h` opened (both TUs) |
   |---|---|---|---|---|
   | 1. own full, INTERFACE target | `cuda_blackboard_USE_HIP=TRUE` | rc 0 | consumer OK / consumer OK | own `hip_full` |
   | 2. own full, `include_directories` | TRUE | rc 0 | OK / OK | own `hip_full` |
   | 3. own partial, INTERFACE target | TRUE | rc 0 | OK / OK | own `hip_partial` |
   | 4. own partial, `include_directories` | TRUE | rc 0 | OK / OK | own `hip_partial` |
   | 5. none, links autoware_cuda_utils | TRUE | rc 0 | OK / OK | autoware_cuda_utils's |
   | 6. own full (INTERFACE) + autoware_cuda_utils | TRUE | rc 0 | OK / OK | own `hip_full` |
   | 7. own full (`include_directories`) + autoware_cuda_utils | TRUE | rc 0 | OK / OK | own `hip_full` |
   | 5, `<depend>autoware_cuda_utils</depend>` layout | TRUE | rc 0 | OK / OK | autoware_cuda_utils's |

   That is **16 of 16 executables (g++ `.cpp` and clang `.hip`) rc 0 on the GPU**, identical to the de6abeb table.
5. **CUDA-configured consumers against the HIP install** (`<job>/scripts/neg_hip.sh <job>/ws_val`, log `agent_space/cv/val_neg.log`, toolkit `<job>/deps/cuda-12.8` as before). Every case is **rc 1 at configure** (no "Generating done"), from `check_gpu_backend.cmake:19` with "cuda_blackboard was built with HIP, but shim_consumer is configured for CUDA (...). ... or rebuild cuda_blackboard with CUDA.":
   - `find_package(CUDA REQUIRED)` before `ament_auto_find_build_dependencies()` (`Found CUDA: <job>/deps/cuda-12.8 (found version "12.8")`): `(CUDA_FOUND)`, immediate (`CMakeLists.txt:28 (ament_auto_find_build_dependencies)`).
   - `find_package(CUDA)` after the dependencies: `(CUDA_FOUND)`, deferred (`CMakeLists.txt:DEFERRED`).
   - cuda_blackboard found inside a function first (`in function: cuda_blackboard_USE_HIP=TRUE`), then `find_package(CUDA)`: `(CUDA_FOUND)`, deferred.
   - `find_package(CUDAToolkit)` after the dependencies (`found version "12.8.93"`): `(CUDAToolkit_FOUND)`, deferred.

### Other gates

- `python3 utils/jargon.py --port cuda_blackboard`: clean. The fresh clone needed `git fetch origin main:main` first so that the `main..moat-port` range resolves. The README documents the ROCm build next to the CUDA requirement (lines 6-9), including the option and `cuda_blackboard_USE_HIP`.
- `git -C projects/cuda_blackboard/src status --porcelain`: empty, HEAD 2990b40. The temporary e4e1206 worktree was removed. Nothing was pushed to the fork.
- CUDA compile at 2990b40: not run here (no CUDA toolkit on this host). It is already recorded as passed: "CUDA compile check at 2990b40" (linux-gfx950).

With this pass the wave32 gate is satisfied at 2990b40. What is left for Jeff is unchanged from "Owed after this round (at 2990b40)": the PR-prep squash and its approval steps, and Decision 11 Q4. linux-gfx942 still shows `revalidate`, which blocks nothing.

## Validation 2026-12-04 (linux-gfx942) (validator role, linux-gfx942 fleet job, at 2990b404105a2886916b6095e0e3d95ff06fee24)

Result: **pass at 2990b40** (`moat-port`, a fresh clone in `projects/cuda_blackboard/src` built into an empty workspace `<job>/ws_val`, tracked tree clean). This is a full revalidation, not a carry-forward. It repeats the recipe of "Validation 2026-12-01b" (gfx942 at de6abeb) line by line. The package was built with the option OFF, the default path on this host, which has no CUDA toolkit. Every gate count matches that run. The package was also built once in a fresh workspace with `-DAUTOWARE_HIP=ON` to show the new status line, and its tests passed there too. Nothing was pushed to the fork.

**Device: one CPX-mode partition of an AMD Instinct MI300X, not a whole MI300X.** The pinned device (`HIP_VISIBLE_DEVICES=8`, set by the dispatcher) reports `name='AMD Instinct MI300X' arch=gfx942:sramecc+:xnack- CUs=38 mem=24.0 GiB warpSize=64 pciBus=38 (0x26)`. That is a **38-CU, 24.0 GiB slice**, the same partition as the de6abeb run. `amd-smi`: GPU 8 = BDF 0000:26:00.0, `ACCELERATOR_PARTITION: CPX`, `MEMORY_PARTITION: NPS1`. AMD log: `Gfx Major/Minor/Stepping: 9/4/2`, `Device ID: 0x74a1`, `Enumerated GPU agents = 1`. wave64.

### Environment (job directory only; nothing shared on the host was modified)

- ROCm: `$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx942]==10.2.0'` (this replaced the venv's 10.1 links), then `rocm-sdk init`. `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`, `rocm-sdk version` 10.2.0, `hipconfig --version` 7.17.26434-0000000, AMD clang 24.0.0git (bdc35841c97f). No `/opt/rocm`, no `ROCM_PATH`, no PyTorch. pip printed the usual resolver complaints about the base env's 10.1 `rocm-sdk-device-*` links.
- **Compiler the package build invokes: `/usr/bin/c++` -> `/usr/bin/x86_64-linux-gnu-g++-13`, g++ 13.3.0** (`CMAKE_CXX_COMPILER:FILEPATH=/usr/bin/c++`, 23 `/usr/bin/c++` compile/link lines in the verbose log, as at de6abeb). The only hipcc mention is hip-config's "Using hipcc from relative path"; hipcc is never invoked. `libcuda_blackboard.so` NEEDs `libamdhip64.so.7`, which resolves to the job venv's 10.2 SDK. The SDK's `lib/llvm/bin/clang++` compiled only `devinfo` and the consumer matrix's `.hip` TUs.
- Copied, not moved, from `mi300c-20261201-140644-fix2-cuda-blackboard-backend-check-promp` (the job of "Porter 2026-12-01b" and "Validation 2026-12-01b"): `ros2_jazzy/install` (ROS 2 Jazzy, with rclpy and launch), `deps/` (`prefix` with OpenCV 4.6.0 and Boost 1.83 headers; `cuda-12.8` assembled from `nvidia_cuda_nvcc_cu12-12.8.93` (sha256 2d6dc36fb7cb5ac9...) and `nvidia_cuda_runtime_cu12-12.8.90` (adade8dcbd0edf42...) with the version-only `nvcc` stub), `scripts/`, `env.sh`, and the throwaway sources in `agent_space/` (`consumer/shim_consumer`, `review_step1/{cv_dep.sh,consumer_dep}`, `example`, `probe_ws/src/cbb_probe`, `devinfo.cpp`, autoware_cuda **34ea083** with `autoware_tensorrt_common/COLCON_IGNORE`, autoware_cmake 9849ad2, both clean at those commits otherwise). `sed` rewrote the old job path in 305 text files. No binary held it, and a grep of the copies for `mi300c-20261201` now finds nothing. Build outputs (`ws_acu`, the probe workspace, `devinfo`) were rebuilt here. Re-verified by use: every build, test, launch, probe and consumer below ran against the copies. New scripts in `<job>/scripts/`: `up_baseline.sh` (upstream baseline), `on_build.sh` (option ON), `pipe.sh` (example pipeline, with a random `ROS_DOMAIN_ID`), `neg_hip.sh` and `neg_cuda.sh` (the backend-check consumers).
- Job venv tooling: `colcon-common-extensions vcstool empy==3.3.4 lark catkin_pkg pyyaml pytest flake8 pydocstyle numpy setuptools` (colcon-core 0.21.3). cmake 3.31.6, Python 3.11.17, Ubuntu 24.04, MAX_JOBS=192 (exported by the dispatcher). Run environment `<job>/env.sh` (`PATH=$FLEET_VENV/bin:...`, Jazzy setup, `LD_LIBRARY_PATH=$ROCM_SDK/lib:<job>/deps/prefix/lib`, `ROS_LOCALHOST_ONLY=1`, `ulimit -c 0`). Every GPU run was under `timeout`.

### Build and gate tests (wrapped in `utils/timeit.sh`; `<job>/scripts/port_build.sh <job>/ws_val`, `WS=ws_val <job>/scripts/ws_test.sh`)

```
MAKEFLAGS=-j$MAX_JOBS colcon build --event-handlers console_direct+ --base-paths <fork clone> --packages-up-to cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$ROCM_SDK;<job>/deps/prefix" -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DCMAKE_VERBOSE_MAKEFILE=ON
timeout 1800 colcon test --base-paths <fork clone> --packages-select cuda_blackboard --event-handlers console_direct+ --ctest-args --repeat until-fail:20
colcon test-result --verbose --test-result-base build/cuda_blackboard
```
- Build (OFF): rc 0, 24.0 s. `-- Could NOT find CUDA (missing: ...)`, then `-- cuda was not found, building cuda_blackboard with HIP 7.17.26434`, and the "will not be built" warning does not fire. Built: `libcuda_blackboard.so`, both example component libraries and all 3 tests. The installed file list is identical to de6abeb's `ws_val` on this host, and of the installed `share/cuda_blackboard/cmake/` files only `check_gpu_backend.cmake` differs (its CUDA-build branch, 70c281a). Warnings: only the 11 known `-Wunused-result` sites (24 `warning:` lines; `cuda_test_utils.hpp:29` repeats per test).
- **Installed backend check:** `set(cuda_blackboard_USE_HIP TRUE)`. `_extras` is `cuda_blackboard-hip-extras.cmake;check_gpu_backend.cmake;ament_cmake_export_dependencies-extras.cmake;...`.
- Tests: rc 0, `100% tests passed, 0 tests failed out of 3`, total test time 30.65 s. ctest `Passed`: test_publish_mailbox 20, test_cuda_blackboard_publisher 20, test_cuda_blackboard_async_publisher 20. gtest: 60 `[  PASSED  ]`, **0 `[  FAILED  ]`, 0 `[  SKIPPED ]`**. `colcon test-result`: `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`.
- Not run: no ament lint test is registered (as upstream), and `test_start_worker_thread` exists only in the scoped-out `ENABLE_AGNOCAST` build.
- **On the GPU:** `AMD_LOG_LEVEL=3 timeout 300 ./test_cuda_blackboard_publisher`: rc 0, `[  PASSED  ] 2 tests.`, 62 `Returned hipSuccess` and 0 other returns. Calls: hipMemPoolCreate 1, hipMallocFromPoolAsync 3, hipMemsetAsync 3, hipMemcpyAsync 4, hipEventRecord 8, hipStreamWaitEvent 5, hipFreeAsync 3. Identical to de6abeb on this host, and to 2990b40 on gfx950 and gfx1201.
- **Non-GPU baseline:** upstream `e4e1206` (still upstream `main`, checked with `git ls-remote`; a detached worktree built and tested with the same command in `<job>/ws_up`, worktree since removed) prints "cuda was not found.  the cuda_blackboard package will not be built.", builds only `test_publish_mailbox`, and passes it 20/20 (`100% tests passed ... out of 1`, `Summary: 5 tests, 0 errors, 0 failures, 0 skipped`). The port passes it 20/20 too: no regression.

### The option ON (fresh workspace `<job>/ws_on`, `<job>/scripts/on_build.sh <job>/ws_on`: the same command plus `-DAUTOWARE_HIP=ON`)

- rc 0, 23.9 s, **`-- AUTOWARE_HIP is ON, building cuda_blackboard with HIP 7.17.26434`**, `AUTOWARE_HIP:BOOL=ON` in the cache, and no "Could NOT find CUDA" (FindCUDA is not called). Warnings: the same 24 lines. Installed `set(cuda_blackboard_USE_HIP TRUE)`.
- Compared with the OFF build (`ws_val`), after normalizing the workspace path: the 20 `flags.make`/`link.txt` files are identical. The sorted `-- ` configure lines differ only in the status line, the OFF build's `Could NOT find CUDA (missing: ...)`, and the "Configuring done" time.
- Tests on the GPU, same command: rc 0, `100% tests passed, 0 tests failed out of 3`, 30.24 s, 60 `[  PASSED  ]`, 0 `[  FAILED  ]`, 0 `[  SKIPPED ]`, `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`.
- With the option ON and no ROCm prefix (fresh workspace `ws_on_noprefix`, no `ROCM_PATH`, no `/opt/rocm`): rc 1, `CMake Error at CMakeLists.txt:14 (message): AUTOWARE_HIP is ON, but HIP is not found.  Add the ROCm prefix to CMAKE_PREFIX_PATH or set ROCM_PATH.`

### Extra checks (throwaway packages in `<job>/agent_space/`, not committed)

1. **Example pipeline** (`<job>/scripts/pipe.sh <job>/ws_val`). `timeout 90 ros2 launch cuda_blackboard example.launch.py image_path:=in.png` with the generated 64x48 RGB PNG. The rclpy subscriber received 3 of 3 messages on `/output_image`, each `64x48 bgr8 step=192 bytes=9216` and byte-identical to the input's BGR. The subscriber component logged `Received message with resolution: 48 x 64` 4 times. On SIGINT the log shows `process has finished cleanly`, launch rc 0, no error lines.
2. **Probe** (`<job>/scripts/val_extra.sh`; `cbb_probe` built against the ws_val install, `ldd` resolves `libcuda_blackboard.so` to `ws_val` and `libamdhip64.so.7` to the job venv's SDK). `probe all` rc 0, `probe OK (fails=0)`:
   - (a) **Stream-less subscriber, 1000 messages** (deprecated constructor, `cudaStreamLegacy`): published 1003, received 1000, 0 mismatches, 0 non-device, `hipGetLastError=hipSuccess`. The library printed its expected legacy-stream warning. Created non-blocking stream: 1003/1000, 0 mismatches, hipSuccess.
   - (b) Pool: the threshold reads back 1073741824. Holding 50 x 4 MiB: used 200 MiB, reserved 256 MiB. After free + sync: reserved 128 MiB in both rounds. Mean `make_unique` 17.7/15.3 us, then 15.3/15.4 us. The same as at de6abeb: the known `hip-vmheap-unmap-threshold-lost-or-overtrimmed` picture, performance only.
   - (c) 1 MiB PointCloud2 through the constructor and the TypeAdapter ROS -> CUDA -> ROS: byte-identical, device memory.
   - (d) Exit 0, no teardown crash.
3. **Step-1 consumer matrix against the installed package** (`<job>/scripts/matrix.sh <job>/ws_val val`, log `agent_space/cv/val.log`). autoware_cuda_utils is AMD-Ecosystem/autoware_cuda **34ea083**, the harness recorded at de6abeb (that fork's later rounds are not this package's harness), built in `<job>/ws_acu` with `colcon build --packages-up-to autoware_cuda_utils autoware_lint_common --cmake-args -DCMAKE_BUILD_TYPE=Release -DAUTOWARE_CUDA_USE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx942 -DCMAKE_PREFIX_PATH=$ROCM_SDK`: `cuda is not found, building autoware_cuda_utils with HIP 7.17.26434`, installed `set(autoware_cuda_utils_USE_HIP TRUE)`. Variants 1-7 plus variant 5 in the `<depend>autoware_cuda_utils</depend>` layout: **8/8 configure rc 0 with `cuda_blackboard_USE_HIP=TRUE`, 8/8 builds rc 0 under `-Werror`, and 16/16 executables (g++ `.cpp` and clang `.hip`) print `consumer OK`, rc 0, on the GPU.** The `cuda_runtime.h` opened per variant is the same as at de6abeb: own `hip_full` for 1, 2, 6, 7; own `hip_partial` for 3, 4; autoware_cuda_utils's for 5 and 5-depend; every TU also reaches `cuda_blackboard/cuda_runtime_compat.hpp`.
4. **CUDA-configured consumers against this HIP install** (`<job>/scripts/neg_hip.sh <job>/ws_val`, log `agent_space/cv/val_neg.log`; stub toolkit `<job>/deps/cuda-12.8` passed with `-DCUDA_TOOLKIT_ROOT_DIR`/`-DCUDAToolkit_ROOT`). Every case is **rc 1 at configure** (no "Generating done"), from `check_gpu_backend.cmake:19` with "cuda_blackboard was built with HIP, but shim_consumer is configured for CUDA (...). ... or rebuild cuda_blackboard with CUDA.":
   - `find_package(CUDA REQUIRED)` before `ament_auto_find_build_dependencies()` (`Found CUDA: <job>/deps/cuda-12.8 (found version "12.8")`): `(CUDA_FOUND)`, immediate (call stack `CMakeLists.txt:34 (ament_auto_find_build_dependencies)`);
   - `find_package(CUDA)` after the dependencies: `(CUDA_FOUND)`, deferred (`CMakeLists.txt:DEFERRED`);
   - cuda_blackboard found inside a function first (`in function: cuda_blackboard_USE_HIP=TRUE`), then `find_package(CUDA)`: `(CUDA_FOUND)`, deferred;
   - `find_package(CUDAToolkit)` after the dependencies (`Found CUDAToolkit: <job>/deps/cuda-12.8/include (found version "12.8.93")`): `(CUDAToolkit_FOUND)`, deferred.
5. **HIP-configured consumers against a CUDA install of 2990b40** (`<job>/ws_cudainst`: `colcon build --packages-select cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release -DCUDA_TOOLKIT_ROOT_DIR=<job>/deps/cuda-12.8 -DCMAKE_PREFIX_PATH=<job>/deps/prefix -DBUILD_TESTING=OFF` with the stub on PATH: rc 0, `Found CUDA: <job>/deps/cuda-12.8 (found version "12.8")`, no `hip` anywhere in the log, 0 compiler warnings, `libcuda_blackboard.so` NEEDs `libcudart.so.12`, `set(cuda_blackboard_USE_HIP FALSE)`). `<job>/scripts/neg_cuda.sh <job>/ws_cudainst`, log `agent_space/cv/val_neg_cuda.log`:
   - `enable_language(HIP)` before the dependencies (immediate), a `.hip` TU after them (deferred), and `-DAUTOWARE_HIP=ON` with no HIP language (immediate): rc 1 at configure from `check_gpu_backend.cmake:26`, "cuda_blackboard was built with CUDA, but shim_consumer is configured for HIP.  Rebuild cuda_blackboard with -DAUTOWARE_HIP=ON, or configure shim_consumer for CUDA."
   - `-DAUTOWARE_CUDA_USE_HIP=ON`: configure rc 0 (`USE_HIP=FALSE`); the old name no longer reacts, as 70c281a intends. Its build then fails on the consumer's own `#include <cuda_runtime.h>` with no CUDA include path, which is the consumer's configuration, not the package.
   - A CUDA consumer (`find_package(CUDA REQUIRED)`): configure rc 0 with `cuda_blackboard_USE_HIP=FALSE`, compiles, and its link fails only on cudart symbols (`cudaGetErrorString`, `cudaMemcpyAsync@libcudart.so.12`, ...), the same stub-toolkit artifact as at de6abeb and 2fb09b1 (Porter 2026-12-01b step 5). The real CUDA 12.8 link is recorded in "CUDA compile check at 2990b40".

### Other gates

- `python3 utils/jargon.py --port cuda_blackboard`: clean (after `git fetch origin main:main` in the fresh clone). The README documents the ROCm build next to the CUDA requirement (lines 6-9), including the option and `cuda_blackboard_USE_HIP`.
- `git -C projects/cuda_blackboard/src status --porcelain`: empty, HEAD 2990b40. The e4e1206 worktree was removed. Nothing was pushed to the fork.
- CUDA compile at 2990b40: not run here (no CUDA toolkit on this host). Already recorded as passed: "CUDA compile check at 2990b40" (linux-gfx950).

With this pass every Linux platform that validated de6abeb (gfx942, gfx950, gfx1201) has a full run at 2990b40, so the PR-prep squash Test Plan's gfx942 sentence (the tests pass 20 times) holds at the head itself. linux-gfx1100 is still at 9e0fb86 and gates nothing. What is left for Jeff is unchanged from "Owed after this round (at 2990b40)": the PR-prep squash and its approval steps, and Decision 11 Q4.

## PR-prep squash at 2990b40 (2026-12-03, Jeff Daily's session)

Jeff Daily approved the squash message (Decision 11 Q4) on 2026-12-03 exactly as drafted in "Squashed commit message and PR body (draft for the PR-prep squash of f12be44 + 2fb09b1 + de6abeb + 70c281a + 2990b40 ...)". Before the squash, linux-gfx942 was revalidated at 2990b40 ("Validation 2026-12-04 (linux-gfx942)") so the Test Plan's gfx942 sentence holds at the head itself. Squash commit 2a121244557e06bf2a5de13c9a11af024ba4dfec: tree identical to 2990b40 (`git diff 2990b40 2a12124` empty), sole parent upstream e4e1206, author/committer/Signed-off-by Jeff Daily, message = the approved draft (`utils/prose.py` and `utils/jargon.py` clean). Jeff force-pushed `moat-port` 2990b40 -> 2a12124 with `--force-with-lease`. `squash-carry-forward` carried linux-gfx950, linux-gfx942 and linux-gfx1201; linux-gfx1100 stays stale at 9e0fb86 (not needed for coverage); windows is waived. Next: Jeff renews `/moat approve` on AMD-Ecosystem/cuda_blackboard#1.

## Validation 2026-12-07 (linux-gfx1100) (validator role, linux-gfx1100 fleet job; AMD Radeon Pro W7800 48GB, gfx1100, wave32, HIP_VISIBLE_DEVICES=1 pinned by the dispatcher)

Result: **pass at 2a121244557e06bf2a5de13c9a11af024ba4dfec** (`moat-port`, the published head of autowarefoundation/cuda_blackboard#39). A fresh clone in `projects/cuda_blackboard/src` was built into an empty workspace `<job>/cbb/ws_val`, and the tracked tree is clean. This is a full run, not a carry-forward. It follows the recipe of "Validation 2026-11-20 (linux-gfx1100)" at 9e0fb86: the build, the 3 tests 20 times each, the AMD-log GPU check, the upstream non-GPU baseline, the example pipeline, the probe (a)-(d) and the consumer check. It adds the `-DAUTOWARE_HIP=ON` build of "Validation 2026-12-03 (linux-gfx1201)" because the option now exists. Every count matches the 9e0fb86 run on this host and the 2990b40/2a12124 runs on gfx942, gfx950 and gfx1201. Nothing was pushed to the fork. The orient-installed pre-push freeze hook is in the clone.

**Device.** Probe: `name='AMD Radeon Pro W7800 48GB' arch=gfx1100 pciBus=0x46 warpSize=32`. AMD log: `Gfx Major/Minor/Stepping: 11/0/0`, `Device ID: 0x7449`, `Enumerated GPU agents = 1`. HIP's own enumeration with the pin removed is 0=43:00.0, 1=46:00.0, 2=23:00.0, 3=26:00.0, so HIP device 1 is BDF 0000:46:00.0. `amd-smi list` numbers the same card GPU 3; its order differs from HIP's.

### Environment (job directory only; nothing shared on the host was modified)

- ROCm: `$FLEET_VENV/bin/pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx1100]==10.2.0'` (this replaced the venv's 10.1 links), then `rocm-sdk init`. `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`, `rocm-sdk version` 10.2.0, `hipconfig --version` 7.17.26434-0000000. No `/opt/rocm`, no `ROCM_PATH`, no CUDA toolkit on this host. pip printed the usual resolver complaints about the base env's 10.1 `rocm-sdk-device-*` links.
- **Compiler the package build invokes: `/usr/bin/c++` -> `/usr/bin/x86_64-linux-gnu-g++-13`, g++ 13.3.0** (`CMAKE_CXX_COMPILER:FILEPATH=/usr/bin/c++`; 23 `/usr/bin/c++` compile/link lines in the verbose log, as on gfx942 and gfx950). The only hipcc mention is hip-config's "Using hipcc from relative path"; hipcc is never invoked. `libcuda_blackboard.so` NEEDs `libamdhip64.so.7`, which resolves to the job venv's 10.2 SDK.
- Copied, not moved, from this host's 2026-11-20 gfx1100 job (`rx7900-20261120-140705-val-cuda-blackboard-w32`): `ros2_jazzy/install` (ROS 2 Jazzy built with the porter's recipe), `deps/prefix` (OpenCV 4.6.0), and the throwaway sources `example/` (mkpng.py, sub.py) and `probe_ws/src/cbb_probe` (probe.cpp, consumer.cpp). `sed` rewrote the old job path in 294 text files. No binary held it, and a grep of the copies for the old job id finds nothing. The probe workspace was rebuilt here. Re-verified by use: every build, test, launch and probe below ran against the copies. The old `run.sh` ended with a host-wide `pkill -f component_container`. That was replaced: the launch now runs under `setsid` and only its own process group is signalled, with a random `ROS_DOMAIN_ID`.
- Job venv tooling: `colcon-common-extensions vcstool empy==3.3.4 lark catkin_pkg pyyaml pytest numpy setuptools` (colcon-core 0.21.3). cmake 3.31.6, Python 3.11.17 (job venv, first on PATH), Ubuntu 24.04, MAX_JOBS=32. Run environment `<job>/cbb/env.sh` (`PATH=$FLEET_VENV/bin:...`, Jazzy setup, `LD_LIBRARY_PATH=$ROCM_SDK/lib:<job>/cbb/deps/prefix/lib`, `ROS_LOCALHOST_ONLY=1`, `ulimit -c 0`). Every GPU run was under `timeout`.

### Build and gate tests (wrapped in `utils/timeit.sh`; `<job>/cbb/build.sh <src> <ws>`, `<job>/cbb/test.sh <src> <ws>`)

```
MAKEFLAGS=-j$MAX_JOBS colcon build --event-handlers console_direct+ --base-paths <fork clone> --packages-up-to cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$ROCM_SDK;<job>/cbb/deps/prefix" -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DCMAKE_VERBOSE_MAKEFILE=ON
timeout 1800 colcon test --base-paths <fork clone> --packages-select cuda_blackboard --event-handlers console_direct+ --ctest-args --repeat until-fail:20
colcon test-result --verbose --test-result-base build/cuda_blackboard
```
- Build (option OFF, the default on this host): rc 0, 24.1 s. `-- Could NOT find CUDA (missing: ...)`, then `-- cuda was not found, building cuda_blackboard with HIP 7.17.26434`, and the "will not be built" warning does not fire. Built: `libcuda_blackboard.so`, both example component libraries, `test_publish_mailbox`, `test_cuda_blackboard_publisher` and `test_cuda_blackboard_async_publisher`. Warnings: only the 11 known `-Wunused-result` (`hipError_t` nodiscard) sites, 24 `warning:` lines in all, because each site is printed twice and `cuda_test_utils.hpp:29` repeats per test.
- **Installed backend check:** `set(cuda_blackboard_USE_HIP TRUE)`. `_extras` is `cuda_blackboard-hip-extras.cmake;check_gpu_backend.cmake;ament_cmake_export_dependencies-extras.cmake;...`.
- Tests: rc 0, `100% tests passed, 0 tests failed out of 3`, total test time 19.16 s. ctest `Passed`: test_publish_mailbox 20, test_cuda_blackboard_publisher 20, test_cuda_blackboard_async_publisher 20. gtest: 60 `[  PASSED  ]` (20 x 4, 20 x 2, 20 x 1 test cases), **0 `[  FAILED  ]`, 0 `[  SKIPPED ]`**. `colcon test-result`: `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`.
- Not run, and why: no ament lint test is registered, as upstream. `test_start_worker_thread` exists only in the scoped-out `ENABLE_AGNOCAST` build. No test was skipped at run time: the fixture skips only when no device is present, and the skip count is 0.
- **On the GPU:** `AMD_LOG_LEVEL=3 timeout 300 ./test_cuda_blackboard_publisher`: rc 0, `[  PASSED  ] 2 tests.`, 62 `Returned hipSuccess` and 0 other returns. Calls: hipMemPoolCreate 1, hipMallocFromPoolAsync 3, hipMemsetAsync 3, hipMemcpyAsync 4, hipEventRecord 8, hipStreamWaitEvent 5, hipFreeAsync 3. Identical to the 9e0fb86 run on this host and to gfx942, gfx950 and gfx1201 at 2990b40.
- **Non-GPU baseline:** upstream `e4e1206`, which is still upstream `main` (`git ls-remote`). A `git archive` export was built and tested with the same scripts in `<job>/cbb/ws_up`. It prints "cuda was not found.  the cuda_blackboard package will not be built.", builds only `test_publish_mailbox`, and passes it 20/20 (`100% tests passed, 0 tests failed out of 1`, `Summary: 5 tests, 0 errors, 0 failures, 0 skipped`). The port passes it 20/20 too, so there is no regression.

### The option ON (fresh workspace `<job>/cbb/ws_on`, `build.sh <fork clone> <job>/cbb/ws_on -DAUTOWARE_HIP=ON`)

- rc 0, 24.2 s, **`-- AUTOWARE_HIP is ON, building cuda_blackboard with HIP 7.17.26434`**, `AUTOWARE_HIP:BOOL=ON` in the cache, and no "Could NOT find CUDA". Warnings: the same 24 lines. Installed `set(cuda_blackboard_USE_HIP TRUE)`. The 20 `flags.make`/`link.txt` files are identical to the OFF build's after normalizing the workspace path.
- Tests on the GPU, same command: rc 0, `100% tests passed, 0 tests failed out of 3`, 17.30 s, 60 `[  PASSED  ]`, 0 `[  FAILED  ]`, 0 `[  SKIPPED ]`, `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`.
- Option ON with no ROCm prefix (fresh workspace, no `ROCM_PATH`, no `/opt/rocm`): rc 1, `CMake Error at CMakeLists.txt:14 (message): AUTOWARE_HIP is ON, but HIP is not found.  Add the ROCm prefix to CMAKE_PREFIX_PATH or set ROCM_PATH.`

### Extra checks (throwaway sources in `<job>/cbb/val/`, not committed; `<job>/cbb/extra.sh <job>/cbb/ws_val`, wrapped in `utils/timeit.sh`)

1. **Consumer check:** `cbb_consumer` (`ament_cmake_auto`, `-Wall -Wextra -Wpedantic -Werror`, includes `cuda_blackboard/cuda_adaptation.hpp`, `make_unique<std::uint8_t[]>(16)`, copied back and checked zero) builds against the ws_val install with `CMAKE_PREFIX_PATH` including the ROCm prefix, prints `consumer OK`, rc 0.
2. **Probe** (`cbb_probe`, same package and flags; `ldd` resolves `libcuda_blackboard.so` to `ws_val` and `libamdhip64.so.7` to the job venv's SDK). `probe all` rc 0 (`probe rc=0`):
   - (c) 1 MiB PointCloud2 through the constructor and the TypeAdapter ROS -> CUDA -> ROS: byte-identical both ways, device memory.
   - (a) **Stream-less subscriber, 1000 messages** (deprecated constructor, `cudaStreamLegacy`), 64 KiB seed-patterned payloads checked in the callback: published 1004, received 1001, 0 mismatches, 0 non-device pointers, `last_error=hipSuccess`. The library printed its expected legacy-stream warning. Created non-blocking stream: 1004/1001, 0 mismatches, 0 non-device, hipSuccess. These are the same counts as at 9e0fb86 on this host.
   - (b) Pool. Warm, inside `probe all`: the threshold reads back 1073741824. Holding 50 x 4 MiB: used 200 MiB, reserved 256 MiB. After free + sync: reserved 128 MiB in both rounds (mean `make_unique` 66.3 / 63.5 us). Cold, default threshold: reserved after free 128 MiB in both rounds (284.9 / 63.3 us). Cold, `CUDA_BLACKBOARD_MEM_POOL_RELEASE_THRESHOLD_MB=64`: reads back 67108864, reserved after free 0 MiB in both rounds (258.2 / 90.2 us). This is the known `hip-vmheap-unmap-threshold-lost-or-overtrimmed` picture. It affects performance only, and correctness is unaffected.
   - (d) Every probe run exited 0, with no teardown crash.
3. **Example pipeline:** `timeout 90 ros2 launch cuda_blackboard example.launch.py image_path:=in.png` with the generated 64x48 RGB PNG. The rclpy subscriber on `/output_image` received 3 of 3 messages, each `64x48 bgr8 step=192 bytes=9216` and byte-identical to the input's BGR. 3 `Received message with resolution: 48 x 64` lines. On SIGINT the log shows `process has finished cleanly`, launch rc 0, and no error lines.

Not repeated here: the step-1 consumer matrix against autoware_cuda_utils, and the backend-check negative cases with a CUDA toolkit. They were not part of the 9e0fb86 gfx1100 recipe. Their harness (autoware_cuda 34ea083 build, the stub CUDA toolkit) is not on this host. They exercise CMake logic and host-compiled code that do not depend on the GPU target. All of them passed at 2990b40 on gfx1201, gfx942 and gfx950, and 2990b40 has the same tree as 2a12124 ("PR-prep squash at 2990b40").

### Other gates

- CUDA compile check: not run here (this host has no CUDA toolkit). It is recorded as passed at 2990b40 ("CUDA compile check at 2990b40", real nvcc 12.8), whose tree is identical to 2a12124.
- `python3 utils/jargon.py --port cuda_blackboard`: clean (after `git fetch origin main:main` in the fresh clone). The README documents the ROCm build next to the CUDA requirement (lines 6-9), including the option, the prefix note and `cuda_blackboard_USE_HIP`.
- `git -C projects/cuda_blackboard/src status --porcelain`: empty, HEAD 2a12124. Nothing was pushed to the fork.

With this pass, linux-gfx1100 also has evidence at the published head, alongside gfx942, gfx950 and gfx1201.

## Porter 2026-12-17: merge upstream main for PR #39 (linux-gfx90a fleet job; one GCD of an AMD Instinct MI250X, HIP_VISIBLE_DEVICES=1 pinned by this job)

Why: https://github.com/autowarefoundation/cuda_blackboard/pull/39 (published head 2a12124) no longer merged into upstream main 414c8ef. Upstream added #41 (dcaa931, CI only: `.github/workflows/semantic-pull-request.yaml`) and #40 (414c8ef, "export the CMake targets of the libraries": `find_package(autoware_cmake REQUIRED)`, `ament_export_dependencies(Threads)` and `autoware_ament_auto_package(EXPORT_LIBRARY_TARGETS)` in CMakeLists.txt, `<buildtool_depend>autoware_cmake</buildtool_depend>` in package.xml). A test merge conflicted in CMakeLists.txt.

Fix round: `moatlib.py fix-branch cuda_blackboard` -> `moat-fix-39`, base 2a12124. One new commit, pushed as a new branch (plain push, `moat-port` untouched):

- **4557a78** `Merge upstream main: export the CMake targets of the libraries` (62 chars, no `[ROCm]`: the merge adds no HIP line). Parents 2a12124 and 414c8ef. Conflict at the top of CMakeLists.txt only: upstream put `find_package(autoware_cmake REQUIRED)` next to the `find_package(CUDA)` that the port wraps in the backend selection. Resolution: `find_package(autoware_cmake REQUIRED)` right after `find_package(ament_cmake_auto REQUIRED)`, backend selection unchanged. The tail (`ament_export_dependencies(Threads)` + `autoware_ament_auto_package(EXPORT_LIBRARY_TARGETS)`) and package.xml merged cleanly. `git diff 2a12124 4557a78` = upstream's e4e1206..414c8ef delta exactly (3 files, +6/-2). Signed-off-by Jeff Daily (upstream DCO, per the 2026-11-25 ruling), "Authored with Claude.", fenced Test Plan.
- No HIP-specific change was needed (checked, not assumed): the library target links `${GPU_RUNTIME_LIBRARIES}` = `hip::host` with the plain signature, so the exported `cuda_blackboard::cuda_blackboard` carries `hip::host` in `INTERFACE_LINK_LIBRARIES`; the installed config runs `cuda_blackboard-hip-extras.cmake` (`find_package(hip CONFIG REQUIRED ...)`) first in `_extras`, before `ament_cmake_export_targets-extras.cmake` includes `cuda_blackboardTargetsExport.cmake`, so `hip::host` exists when the targets load. hip-config itself finds Threads for `hip::amdhip64`. Upstream's comment "${CUDA_LIBRARIES} holds Threads::Threads" stays true (the CUDA branch sets `GPU_RUNTIME_LIBRARIES` from it) and the extra `Threads` export is harmless on HIP.
- Checks: `git merge-base --is-ancestor 2a12124 4557a78` and `... upstream/main 4557a78` both true. `python3 utils/jargon.py --port cuda_blackboard`: clean. `moatlib.py classify cuda_blackboard 2a12124 4557a78`: `class=mixed arch_independent=False inert=False` (CMakeLists.txt token count, package.xml unknown type), so no platform carries forward.

**Fork mirror not moved.** The fork's `main` is e4e1206 and `git merge-base --is-ancestor origin/main upstream/main` is true, so it is a fast-forward to 414c8ef. The plain push `git push origin 414c8ef:refs/heads/main` was refused by this job's permission policy (the session classifier, not git or the fork hook). Not attempted another way. For Jeff, from a fork clone with the upstream remote: `git push origin 414c8ef:refs/heads/main`.

### Environment (job directory only; nothing shared on the host was modified)

- ROCm: `$FLEET_VENV/bin/python -m pip ... 'rocm[devel,device-gfx90a]==10.2.0'` from `https://stable.repo.amd.com/rocm/whl-next/` (replacing the venv's 10.1 links; pip printed the usual resolver complaints about the base env's 10.1 `rocm-sdk-device-*`), `rocm-sdk init`. `rocm-sdk path --root` = `$FLEET_VENV/lib/python3.11/site-packages/_rocm_sdk_devel`, HIP 7.17.26434. No `/opt/rocm`, no CUDA toolkit on this host. Compiler for the package: `/usr/bin/c++` (g++ 13.3.0). cmake 3.31.6, Python 3.11.17, Ubuntu 24.04.
- ROS 2 Jazzy built from source in `<job>/cbb/ros2_jazzy` (no ROS on this host, and none from earlier jobs to copy): `vcs import --shallow` of ros2/ros2 `jazzy` `ros2.repos`, `vision_opencv` **pinned to a56ad9a** (its `rolling` tip now needs C++20 `std::endian` and newer `sensor_msgs` encodings and fails to build against Jazzy), `osrf/negotiated` eac198b5, Fast-DDS `thirdparty/asio`+`tinyxml2` submodules, `COLCON_IGNORE` in `eclipse-iceoryx`; system OpenCV 4.6 and Boost 1.83. `MAKEFLAGS=-j32 colcon build --merge-install --parallel-workers 16 --packages-up-to rclcpp rclcpp_components sensor_msgs std_msgs cv_bridge negotiated negotiated_interfaces ament_cmake_auto ament_cmake_gtest ament_lint_auto ros_environment rmw_implementation rclpy launch_ros ros2launch ros2cli ros2run ros2topic ros2pkg --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DCV_BRIDGE_DISABLE_PYTHON=ON -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DTHIRDPARTY_Asio=FORCE -DTHIRDPARTY_TinyXML2=FORCE -DENABLE_SHM=OFF -DTRACETOOLS_DISABLED=ON`: 152 packages, rc 0.
- autoware_cmake: autowarefoundation/autoware_cmake **531cde9** (main today), built into `<job>/cbb/ws_deps` with `-DBUILD_TESTING=OFF`.
- CUDA 12.8 wheel toolkit with a version-only `nvcc` stub in `<job>/cbb/deps/cuda-12.8`, assembled from `nvidia_cuda_nvcc_cu12-12.8.93` (sha256 2d6dc36f...) and `nvidia_cuda_runtime_cu12-12.8.90` (adade8dc...), the same hashes as the gfx942 jobs: headers and `libcudart.so.12` real, nothing compiled by nvcc (the package has no `.cu`).
- Scripts in `<job>/cbb/`: `env.sh` (venv PATH, `ROCM_SDK`, Jazzy + ws_deps setup, `LD_LIBRARY_PATH=$ROCM_SDK/lib`, `ROS_LOCALHOST_ONLY=1`, `HIP_VISIBLE_DEVICES=1`, `ulimit -c 0`), `build.sh <tree> <ws> [cmake args]` (`colcon build --base-paths <tree> --packages-select cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DPython3_EXECUTABLE=$FLEET_VENV/bin/python <args>`), `test.sh <tree> <ws>` (`timeout 1800 colcon test ... --ctest-args --repeat until-fail:20`), `consumer.sh <ws> <label> [cmake args]`.
- GPU pin: no pin was set by the dispatcher. The sibling HEonGPU job on this host pinned GPU 3; this job's first porter test run went to GPU 3 before that was noticed (it passed), and everything after uses GPU 1, which had no process on it.

### Evidence (merge tree, built before the commit and committed unchanged as 4557a78)

| build (`build.sh <tree> <ws> ...`) | rc | configure line | `warning:` lines | result |
|---|---|---|---|---|
| HIP fallback, `-DCMAKE_PREFIX_PATH=$ROCM_SDK` (`ws_m`) | 0 | `cuda was not found, building cuda_blackboard with HIP 7.17.26434` | 24 (the 11 known `-Wunused-result` sites) | installed `cuda_blackboardTargetsExport.cmake`: `cuda_blackboard::cuda_blackboard` `INTERFACE_LINK_LIBRARIES` = the ROS dependency targets + `hip::host`; `_extras` order as above |
| same, `--symlink-install`, `-DBUILD_TESTING=OFF` (`ws_msym`) | 0 | same | 20 | |
| option ON, `-DAUTOWARE_HIP=ON` (`ws_mon`) | 0 | `AUTOWARE_HIP is ON, building cuda_blackboard with HIP 7.17.26434` | 24 | |
| CUDA, `-DCUDA_TOOLKIT_ROOT_DIR=<job>/cbb/deps/cuda-12.8`, stub on PATH (`wc_m`) | 0 | `Found CUDA: .../cuda-12.8 (found version "12.8")` | 0 | |
| upstream 414c8ef (`git archive`), same CUDA args (`wc_up414`) | 0 | same | 0 | |
| published 2a12124 (`git archive`), same CUDA args (`wc_pub`) | 0 | same | 0 | |

- **Tests** (`test.sh` on `ws_m`, on GPU 3, see the pin note; repeated on GPU 1 by the validation below): rc 0, `100% tests passed, 0 tests failed out of 3`, 27.14 s, 60 `[  PASSED  ]`, 0 FAILED, 0 SKIPPED, `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`.
- **CUDA path unchanged except upstream's change:** the 20 `flags.make`/`link.txt` files of `wc_m` are identical to `wc_up414`'s AND to `wc_pub`'s (workspace and source paths normalized; no `hip` in them). Installed `cuda_blackboardTargetsExport.cmake` and `ament_cmake_export_dependencies-extras.cmake` identical to upstream 414c8ef's; `cuda_blackboardConfig.cmake` differs only by the port's `check_gpu_backend.cmake` in `_extras`.
- **Consumer test** (`<job>/cbb/consumer/`, throwaway, not committed). `cbb_export_consumer`: an `ament_cmake_auto` package with `autoware_package()`, `-Wall -Wextra -Wpedantic -Werror`, three executables from one `main.cpp` (includes `cuda_blackboard/cuda_adaptation.hpp` and `cuda_unique_ptr.hpp`, `make_unique<std::uint8_t[]>(16)`, `cudaMemcpy` back, checks zero, prints `consumer OK`): `consumer_auto` (`ament_auto_add_executable`), `consumer_targets` (`target_link_libraries(... ${cuda_blackboard_TARGETS})`), `consumer_classic` (`${cuda_blackboard_INCLUDE_DIRS}`/`${cuda_blackboard_LIBRARIES}`). `plain_consumer`: a plain CMake project, `find_package(cuda_blackboard REQUIRED)` + `target_link_libraries(plain_consumer PRIVATE cuda_blackboard::cuda_blackboard)`, same flags. Option `CONSUMER_CUDA` adds `find_package(CUDA REQUIRED)` + `include_directories(SYSTEM ${CUDA_INCLUDE_DIRS})`; `CONSUMER_NO_SYSTEM_FROM_IMPORTED` sets `CMAKE_NO_SYSTEM_FROM_IMPORTED ON`.
  - HIP installs `ws_m`, `ws_msym`, `ws_mon`, consumers given only `-DCMAKE_PREFIX_PATH=$ROCM_SDK`: configure rc 0 with `cuda_blackboard_USE_HIP=TRUE`, all 4 executables build under `-Werror` and print `consumer OK`, rc 0, on the GPU, for each install. With `CMAKE_NO_SYSTEM_FROM_IMPORTED ON` (`ws_m`): the same.
  - CUDA installs `wc_m` and `wc_up414`, consumers with `-DCUDA_TOOLKIT_ROOT_DIR=<stub> -DCONSUMER_CUDA=ON`: **the same outcome for the port and upstream**: `consumer_auto`, `consumer_targets` and `plain_consumer` configure, compile and link (the exported target carries `.../cuda-12.8/lib64/libcudart.so`), then stop at run time with `cudaErrorInsufficientDriver (35)` from `cuda_mem_pool_context.cpp#L38` (no NVIDIA driver here: the call reached the CUDA runtime); `consumer_classic` fails to link on both (the classic variables carry no cudart with the stub's shared-only runtime, the artifact recorded at de6abeb). Port configure prints `cuda_blackboard_USE_HIP=FALSE`, upstream leaves it empty. The real-nvcc build and link belong to the CUDA compile check (owed below).

## Review 2026-12-17 (reviewer role, linux-gfx90a fleet job; fix-round delta 2a12124...4557a78)

Scope: `git diff 2a12124 4557a78` (the merge of upstream 414c8ef: `CMakeLists.txt`, `package.xml`, `.github/workflows/semantic-pull-request.yaml`), the merged CMakeLists.txt and the installed config around it, the merge commit message, and this round's records ("Porter 2026-12-17", the "Install as a dependency" edit). This job wrote the delta, so the pr-review skill ran with two independent child agents that had no part in writing it: (a) code, CMake semantics of `autoware_ament_auto_package(EXPORT_LIBRARY_TARGETS)` against the HIP build, CUDA-path parity and commit hygiene; (b) the behavioral claims, re-tested in its own builds of `git archive` exports of 4557a78 and 414c8ef (`<job>/cbb/review_b/`). The reviewer re-checked the central claim by hand: the +/- lines of `git diff 2a12124 4557a78` equal those of `git diff e4e1206 414c8ef` exactly.

**Verdict: review passed, no findings.**

Fault-class sweep: the delta has no source, header or device code (CMake, package manifest, one CI workflow), so wavefront width, memory/stream lifetime, textures, numerics and library gaps have nothing to apply to; wave32 and wave64 build the same host-only library. The "clean auto-merge covers only the CUDA half" trap (cuda-to-rocm upstream-sync.md) was checked for upstream's new export: the exported `cuda_blackboard::cuda_blackboard` carries `hip::host` on HIP, `cuda_blackboard-hip-extras.cmake` runs first in the installed `_extras` (before `ament_cmake_export_targets-extras.cmake`), the macro's build-only-dependency `FATAL_ERROR` cannot fire (hip is not in package.xml), the include-directory rewrite gives `${_IMPORT_PREFIX}/include` on both backends, and the symlink install works.

Re-tested by (b), all confirmed: HIP build rc 0 with the fallback status line and 24 `-Wunused-result` warnings; GPU tests (HIP_VISIBLE_DEVICES=1) 3 x 20, 60 PASSED, 0 FAILED/SKIPPED; ament consumer (3 link styles) and plain CMake `find_package` consumer, `-Werror`, `consumer OK` on the GPU with only the ROCm prefix; additionally a plain consumer with only `ROCM_PATH=$ROCM_SDK` in the environment: `consumer OK`; option ON builds with "AUTOWARE_HIP is ON, ..."; CUDA (stub) build of 4557a78 vs 414c8ef: 20 `flags.make`/`link.txt` identical and installed targets files identical.

Not findings:
- A consumer of the HIP install given no ROCm location at all stops at configure in `cuda_blackboard-hip-extras.cmake:3` with CMake's generic "Could not find a package configuration file provided by "hip"" (call stack names `cuda_blackboardConfig.cmake`). That behavior is from 2a12124 (already reviewed and documented in the README's prefix sentence), not this delta.
- The CUDA install's extra `check_gpu_backend.cmake` is the port's intended backend check from 2a12124.
- `ament_export_dependencies(Threads)` and its comment are upstream's; redundant but harmless on HIP (hip-config finds Threads itself).
- Commit 4557a78: 62-character title, no `[ROCm]` (no added line names HIP), ASCII, "Authored with Claude.", fenced Test Plan, Signed-off-by Jeff Daily, no trailer, `jargon.py --port` clean; its factual claims hold against the installs.

## Validation 2026-12-17 (linux-gfx90a) (validator role, linux-gfx90a fleet job; one GCD of an AMD Instinct MI250X, gfx90a, wave64, HIP_VISIBLE_DEVICES=1 pinned by this job)

Result: **pass at 4557a78b7fc71106a4d98b20b50da095009dd5c7** (`moat-fix-39`), the first gfx90a validation of this port. The fork clone `projects/cuda_blackboard/src` at 4557a78 (tracked tree clean) was built into an empty workspace `<job>/cbb/ws_val`. This is a full run of the gfx1100 recipe of "Validation 2026-12-07 (linux-gfx1100)": the build, the 3 tests 20 times each, the AMD-log GPU check, the upstream non-GPU baseline, the option ON, the consumer check, the probe (a)-(d) and the example pipeline. Probe, consumer and pipeline sources were rewritten in `<job>/cbb/{probe,consumer,example}/` because no earlier harness was on this host (throwaway, not committed). Environment as in "Porter 2026-12-17". Every GPU run used `ulimit -c 0` and `timeout`, one GPU process at a time, and `amd-smi process -g 1` showed no other process first.

**Device.** Probe: `AMD Instinct MI250X / MI250 arch=gfx90a:sramecc+:xnack- warpSize=64 pciBus=44`. AMD log: `Gfx Major/Minor/Stepping: 9/0/10, Device ID: 0x740c`, `Enumerated GPU agents = 1`.

### Build and gate tests (wrapped in `utils/timeit.sh`; `<job>/cbb/build.sh <src> <ws> "-DCMAKE_PREFIX_PATH=$ROCM_SDK" -DCMAKE_VERBOSE_MAKEFILE=ON`, `<job>/cbb/test.sh <src> <ws>`)

- Build (option OFF, no CUDA on this host): rc 0, `-- cuda was not found, building cuda_blackboard with HIP 7.17.26434`, no "will not be built" warning. Warnings: the 11 known `-Wunused-result` sites, 24 `warning:` lines. Compiler `CMAKE_CXX_COMPILER:FILEPATH=/usr/bin/c++` (g++ 13.3.0), 26 `/usr/bin/c++` lines in the verbose log. The one hipcc mention is hip-config's "Using hipcc from relative path". `libcuda_blackboard.so` NEEDs `libamdhip64.so.7` (the job venv's 10.2 SDK). Installed `set(cuda_blackboard_USE_HIP TRUE)`, and `cuda_blackboardTargetsExport.cmake` exports `cuda_blackboard::cuda_blackboard` with `hip::host`.
- Tests: `timeout 1800 colcon test --base-paths <src> --packages-select cuda_blackboard --event-handlers console_direct+ --ctest-args --repeat until-fail:20`: rc 0, `100% tests passed, 0 tests failed out of 3`, 21.25 s. Each test passed 20 times. gtest: 60 `[  PASSED  ]`, **0 `[  FAILED  ]`, 0 `[  SKIPPED ]`**. `colcon test-result`: `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`.
- **On the GPU:** `AMD_LOG_LEVEL=3 timeout 300 ./test_cuda_blackboard_publisher`: rc 0, `[  PASSED  ] 2 tests.`, 62 `Returned hipSuccess` and 0 other returns. Calls: hipMemPoolCreate 1, hipMallocFromPoolAsync 3, hipMemsetAsync 3, hipMemcpyAsync 4, hipEventRecord 8, hipStreamWaitEvent 5, hipFreeAsync 3. These are the same as on gfx942, gfx950, gfx1201 and gfx1100.
- **Non-GPU baseline:** upstream main 414c8ef (`git archive`, `<job>/cbb/ws_up`, same scripts). It prints "cuda was not found.  the cuda_blackboard package will not be built.", builds only `test_publish_mailbox`, and passes it 20/20 (`Summary: 5 tests, 0 errors, 0 failures, 0 skipped`). The port passes it 20/20 too, so there is no regression.

### The option ON

- `-DAUTOWARE_HIP=ON` (fresh `<job>/cbb/ws_on`): rc 0, `-- AUTOWARE_HIP is ON, building cuda_blackboard with HIP 7.17.26434`, 24 warning lines. Tests rc 0, 3/3, 60 PASSED, 0 FAILED/SKIPPED, `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`.
- ON with no ROCm prefix (fresh workspace): rc 1, `CMake Error at CMakeLists.txt:15 (message): AUTOWARE_HIP is ON, but HIP is not found.  Add the ROCm prefix to CMAKE_PREFIX_PATH or set ROCM_PATH.` (line 15 now, since the merge added a line above it.)

### Extra checks (throwaway sources in `<job>/cbb/`, not committed)

1. **Consumer check** (`consumer.sh <job>/cbb/ws_val val "-DCMAKE_PREFIX_PATH=$ROCM_SDK"`): `cbb_export_consumer` (`consumer_auto`, `consumer_targets`, `consumer_classic`, built with `-Werror`) and the plain-CMake `find_package` consumer all configure with `cuda_blackboard_USE_HIP=TRUE`, build, and print `consumer OK`, rc 0 (4/4).
2. **Probe** (`cbb_probe`, `-Wall -Wextra -Werror`, linked against the ws_val install; `ldd` resolves `libcuda_blackboard.so` to ws_val and `libamdhip64.so.7` to the job venv's SDK). `probe all` rc 0 (`probe OK (fails=0)`):
   - (c) 1 MiB PointCloud2 through the constructor, and through the TypeAdapter ROS -> CUDA -> ROS: byte-identical, device memory.
   - (a) **Stream-less subscriber** (deprecated constructor, `cudaStreamLegacy`), 1000 messages with 64 KiB seed-patterned payloads checked in the callback: published 1004, received 1001, 0 mismatches, 0 non-device pointers, `last_error=hipSuccess`. The library printed its expected legacy-stream warning. Created non-blocking stream: 1004/1001, 0 mismatches, 0 non-device, hipSuccess. These are the same counts as gfx1100.
   - (b) Pool. Warm, inside `probe all`: the threshold reads back 1073741824. Holding 50 x 4 MiB: used 200 MiB, reserved 256 MiB. After free + sync: reserved 128 MiB in both rounds (mean `make_unique` 22.6 / 19.8 us). Cold, default threshold: 128 MiB in both rounds (187.0 / 19.9 us). Cold, `CUDA_BLACKBOARD_MEM_POOL_RELEASE_THRESHOLD_MB=64`: reads back 67108864, reserved after free 0 MiB in both rounds (165.8 / 21.2 us). This is the known `hip-vmheap-unmap-threshold-lost-or-overtrimmed` picture. It affects performance only, not correctness.
   - (d) Every probe run exited 0, with no teardown crash.
3. **Example pipeline** (`<job>/cbb/example/run.sh <job>/cbb/ws_val`): `ros2 launch cuda_blackboard example.launch.py image_path:=in.png` under `setsid timeout 90` with a random `ROS_DOMAIN_ID`, using a generated 64x48 RGB PNG. The rclpy subscriber on `/output_image` received 3 of 3 messages, each `64x48 bgr8 step=192 bytes=9216` and byte-identical to the input's BGR. The log has 4 `Received message with resolution` lines. After SIGINT to its own process group: `process has finished cleanly`, launch rc 0.

### Other gates

- `python3 utils/jargon.py --port cuda_blackboard`: clean. The README documents the ROCm build next to the CUDA requirement (unchanged by the merge).
- `git -C projects/cuda_blackboard/src status --porcelain`: empty, HEAD 4557a78.
- CUDA compile check: not run here (no CUDA toolkit; the porter's stub-toolkit configure is not the gate). Owed, see below.

## Owed after this round (at 4557a78b7fc71106a4d98b20b50da095009dd5c7)

`moatlib.py classify cuda_blackboard 2a12124 4557a78` is `mixed`, and `carry-forward ... linux-gfx942 ... source-class` was refused ("the source classifier calls ... `mixed`"). So no platform was carried forward, and every earlier platform reads `revalidate`. `fix-ready`: False.

- **linux-gfx1100 (wave32 gate): full revalidation at 4557a78.** This is the separate job that waits for this review-passed record. The recipe is "Validation 2026-12-07 (linux-gfx1100)". The build also needs autoware_cmake now: autowarefoundation/autoware_cmake 531cde9 in the workspace or on the prefix path. Add the consumer check of "Porter 2026-12-17" (ament consumer with 3 link styles, plus the plain `find_package` consumer linking `cuda_blackboard::cuda_blackboard`).
- **CUDA compile check at 4557a78 (mi355 host, real nvcc 12.8):** also a separate job. Compare against upstream 414c8ef built the same way. It must link a CUDA consumer through `cuda_blackboard::cuda_blackboard` and through the classic variables with the real toolkit, because the stub here has no `libcudart_static.a`.
- **windows:** gate waived (Jeff Daily, 2026-11-11). Nothing owed.
- linux-gfx942, linux-gfx950 and linux-gfx1201 read `revalidate`. They gate nothing once gfx90a (wave64) and gfx1100 (wave32) pass at 4557a78. They are extra evidence if a host is free.
- **Fork mirror:** fork `main` is still e4e1206. Fast-forwarding it to 414c8ef was refused by this job's permission policy (see "Porter 2026-12-17"). For Jeff: `git push origin 414c8ef:refs/heads/main` from a fork clone.

## Fix review PR draft (moat-fix-39 -> moat-port; for Jeff, not opened)

No maintainer has commented on or reviewed autowarefoundation/cuda_blackboard#39 (read-only `gh pr view`: 0 comments, 0 reviews, `mergeable: CONFLICTING`). This round answers no maintainer, so the draft has no `## Upstream reply` section. The PR head moves when the merge lands, and the branch then merges cleanly.

Title:

```
Merge upstream main into the HIP port (resolves the #39 conflict)
```

Body:

```
## Why

autowarefoundation/cuda_blackboard#39 (published head 2a12124) no longer merged into upstream main 414c8ef. Upstream added #40 (export the CMake targets of the libraries: autoware_cmake, `autoware_ament_auto_package(EXPORT_LIBRARY_TARGETS)`, `ament_export_dependencies(Threads)`) and #41 (CI only). A test merge conflicted at the top of CMakeLists.txt. No maintainer comment asked for this; the PR showed as conflicting.

## Commits

- 4557a78 Merge upstream main: export the CMake targets of the libraries. It is a merge commit (parents 2a12124 and 414c8ef), not a rebase. The conflict resolution puts `find_package(autoware_cmake REQUIRED)` right after `find_package(ament_cmake_auto REQUIRED)` and leaves the backend selection unchanged. The diff against 2a12124 is exactly upstream's e4e1206..414c8ef delta (3 files, +6/-2). No HIP-specific change was needed: on HIP the exported `cuda_blackboard::cuda_blackboard` carries `hip::host`, and the installed `cuda_blackboard-hip-extras.cmake` runs `find_package(hip)` before the exported targets load.

Compare: https://github.com/AMD-Ecosystem/cuda_blackboard/compare/2a121244557e06bf2a5de13c9a11af024ba4dfec...4557a78b7fc71106a4d98b20b50da095009dd5c7

## Validated at 4557a78

- gfx90a (AMD Instinct MI250X, wave64, ROCm 10.2, ROS 2 Jazzy, autoware_cmake 531cde9), full run:
  - The build passes, and so do the 3 tests 20 times each (60 passed, 0 failed, 0 skipped). The AMD log shows 62 hipSuccess and nothing else.
  - The option ON build passes, and so do its tests.
  - The upstream non-GPU baseline passes.
  - The consumers built with -Werror pass: an ament consumer linking through ament_auto, `${cuda_blackboard_TARGETS}` and the classic variables, and a plain CMake project doing `find_package(cuda_blackboard)` and linking `cuda_blackboard::cuda_blackboard`. They also pass against a `--symlink-install` build and an `AUTOWARE_HIP=ON` build.
  - The probe passes: 1000 messages through the stream-less and the stream subscribers, the pool, and the PointCloud2 round trip.
  - The example pipeline passes, 3 of 3 images byte-identical.
- CUDA configuration (CUDA 12.8 headers and runtime with a version-only nvcc, gfx90a host): the compile/link flags of all 20 targets and the installed `cuda_blackboardTargetsExport.cmake` are identical to upstream 414c8ef's. CUDA consumers configure, compile and link the same way against the port and against upstream.
- Independent review of the delta: no findings.

## Still owed before merge

- gfx1100 (wave32) full GPU run at 4557a78 (queued job).
- Real nvcc 12.8 compile and consumer link at 4557a78 on the mi355 host (queued job).
- Windows: gate waived. gfx942, gfx950 and gfx1201 are not needed for the gates.

## Not in this PR

The fork's `main` mirror is still at e4e1206. It fast-forwards to 414c8ef with `git push origin 414c8ef:refs/heads/main`.
```

## Lesson for moat-porting: pin vision_opencv when building ROS 2 Jazzy from source on a fleet host

The fleet's from-source ROS 2 Jazzy recipe (Fleet hosts, the ROS 2 entries) clones `ros-perception/vision_opencv` at `rolling` for cv_bridge 4.x. As of 2026-12-17 that tip no longer builds against Jazzy: `cv_bridge` fails with `'std::endian' has not been declared` (C++20) and `'NV12' is not a member of 'enc'` (a newer `sensor_msgs` encoding), and `negotiated`, `rclcpp_components` and `rclpy` abort with it. Check out `a56ad9a` (the commit the 2026-12 cuda_blackboard jobs used), and the 152-package build passes (43.6 s incremental after the first attempt). Seen on linux-gfx90a; the failure is host-independent.

## CUDA compile check 2026-12-17 (nvcc 12.8): cuda_blackboard moat-fix-39 4557a78b7fc71106a4d98b20b50da095009dd5c7

This answers "CUDA compile check at 4557a78 (mi355 host, real nvcc 12.8)" under "Owed after this round (at 4557a78...)". It was a compile-and-link check on a linux-gfx950 fleet job with no NVIDIA GPU. No GPU was used, no lock was taken, no state was changed, and nothing was pushed to the fork. The job waited for the fix round first. It polled every 5 minutes from 06:24Z: `review-passed` at 2a12124 until 06:49Z, `porting` at 06:54Z, `reviewing` at 4557a78 at 07:07Z, and `review-passed` with `reviewed_sha` = `head_sha` = 4557a78 at 07:12Z.

Result: **pass. The CUDA path did not regress.** Three trees were compared: fork `4557a78` (the `moat-fix-39` tip, `git ls-remote`), upstream main `414c8ef8c6d11d1750fc5f7bed3367e64c0bf54a` (upstream `HEAD`, `git ls-remote`), and the published head 2a12124. All three compile and link with real nvcc 12.8 with 0 compiler warnings. The compile and link lines of 4557a78 are identical to both. **At one path, every compiled output of 4557a78 is byte-identical to 2a12124's**, so the merge changed no object code. Against upstream 414c8ef, the only code differences are `__LINE__` immediates passed to `CUDA_BLACKBOARD_CHECK_CUDA_ERROR` and `GTEST_SKIP`. The installed CMake export files (`cuda_blackboardTargetsExport*.cmake`, the dependency extras with `Threads`) are identical to upstream's.

Toolchain: `/usr/local/cuda/bin/nvcc` V12.8.93 (`cuda_12.8.r12.8/compiler.35583870_0`), g++ 13.3.0 (`/usr/bin/c++`), CMake 3.31.6, Ubuntu 24.04, Python 3.11.17 (job venv), colcon-core 0.21.4. `nvdisasm` (needed by `cuobjdump -sass`; `/usr/local/cuda` has none) is the CUDA 12.8 V12.8.90 binary, copied into `<job>/cbb/deps/bin`. ROS 2 Jazzy: the source checkouts of the 2026-12-03 job on this host (vision_opencv a56ad9a, negotiated eac198b, `COLCON_IGNORE` in `eclipse-iceoryx`) were copied into `<job>/cbb/ros2_jazzy` and rebuilt from scratch with `MAKEFLAGS=-j32 colcon build --merge-install --parallel-workers 16 --packages-up-to rclcpp rclcpp_components sensor_msgs std_msgs cv_bridge negotiated negotiated_interfaces ament_cmake_auto ament_cmake_gtest ament_lint_auto ros_environment rmw_implementation --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DCV_BRIDGE_DISABLE_PYTHON=ON -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DTHIRDPARTY_Asio=FORCE -DTHIRDPARTY_TinyXML2=FORCE -DENABLE_SHM=OFF -DTRACETOOLS_DISABLED=ON`: 138 packages, rc 0. autoware_cmake (now a hard build dependency through upstream #40): autowarefoundation/autoware_cmake tag **1.5.0 (3c72d31)**, the version upstream's commit message names, built into `<job>/cbb/aw_ws` with `colcon build --merge-install --cmake-args -DBUILD_TESTING=OFF`. (The gfx90a porter used 531cde9, autoware_cmake main.) Trees: `git archive` exports from a fork clone with the upstream remote, in `<job>/cbb/nv/{fork,upst,prev}`. Workspaces have equal-length names (`ws_fork`, `ws_upst`, `ws_prev`).

```
export PATH=/usr/local/cuda/bin:$FLEET_VENV/bin:$PATH MAKEFLAGS=-j$MAX_JOBS   # MAX_JOBS=32
source <ros2_jazzy>/install/setup.bash; source <autoware_cmake ws>/install/setup.bash
colcon build --event-handlers console_direct+ --packages-select cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DCMAKE_VERBOSE_MAKEFILE=ON
```

1. **Configure and compile.** All three trees: rc 0, `-- Found CUDA: /usr/local/cuda (found version "12.8")`, **0 compiler `warning:` lines**, 17 objects each, no `hip` in any compile or link line. CMake warnings, the same 2 in each tree: FindCUDA CMP0146 (at `CMakeLists.txt:10` in 4557a78, `:9` in 2a12124 and `:6` in 414c8ef, wherever the `find_package(CUDA)` line sits) and the gtest_vendor `cmake_minimum_required` deprecation.
2. **Compile and link lines.** All 20 `flags.make`/`link.txt` files under `build/cuda_blackboard` (132 lines), with the workspace path normalized: **4557a78 is identical to 414c8ef and to 2a12124.** The same 5 link lines use `libcudart_static.a`, as upstream.
3. **sm_80 and sm_90.** The package has no `.cu` file and builds through FindCUDA with g++ only, so no build output carries device code (no `.nv_fatbin` section in any of the 29 outputs). Each of 4557a78 and 414c8ef was rebuilt with `-DCMAKE_CUDA_ARCHITECTURES=80 "-DCUDA_NVCC_FLAGS=-gencode;arch=compute_80,code=sm_80"` and with the `90` equivalent: rc 0, 0 warnings, and the 20 compile/link files are identical to the default build, so the arch settings do not reach this package. Device code was compiled by hand instead (item 7).
4. **Installed artifacts.** NEEDED of `libcuda_blackboard.so`: the same 13 libraries in all three trees, none of them CUDA or HIP. Exported dynamic symbols: 1973, identical in all three. Against upstream 414c8ef, the installed file list adds only `include/cuda_blackboard/cuda_runtime_compat.hpp` and `share/cuda_blackboard/cmake/check_gpu_backend.cmake`. `diff -r` of `share/cuda_blackboard/cmake` against upstream finds only that file and `_extras` gaining `check_gpu_backend.cmake;` at the front. **`cuda_blackboardTargetsExport.cmake`, `-release.cmake`, `ament_cmake_export_targets-extras.cmake` and `ament_cmake_export_dependencies-extras.cmake` (with `Threads`) are identical to upstream's.** Against 2a12124, the only additions are upstream's three export files and `Threads` in the dependency list.
5. **Objects at one path.** Each tree was exported in turn to `nv/same_src` and built in `nv/ws_same` (saved as `same_fork`, `same_upst`, `same_prev`). **4557a78 vs 2a12124: all 29 build-tree outputs are byte-identical** (17 objects, 3 shared libraries, 5 executables, 2 gtest archives and the 2 CMake ABI binaries). **So are the 5 installed binaries** (`libcuda_blackboard.so`, both example libraries, both nodes).
6. **4557a78 vs upstream 414c8ef, per function.** 19 of 29 outputs are byte-identical. For the other 10, `objdump -d -C` was split by function, with call and branch targets reduced to symbol names (`<job>/cbb/nv/funcdiff.py`). **No function differs except in immediates, and every differing immediate is a source line number.**
   - `cuda_blackboard_publisher.cpp.o`: 334 of 336 functions identical. `publish_compatible<CudaPointCloud2>` 87->86 and `TypeAdapter<CudaImage>::convert_to_ros_message` 37->36 are the two `cudaMemcpyAsync` checks in `cuda_adaptation.hpp` (one line shorter in the fork).
   - `cuda_blackboard_subscriber.cpp.o`: 1037 of 1039 identical. `addConsumerDependencyToFreeStream` for `CudaImage` and `CudaPointCloud2` have 141/142/143/145 -> 148/149/150/152, the event-record checks in `src/cuda_blackboard_subscriber.cpp`, which sit 7 lines lower after the port's `cudaStreamLegacy` handling above them.
   - `cuda_image.cpp.o` (3 functions), `cuda_pointcloud2.cpp.o` (5) and `cuda_message_impl_detail.cpp.o` (1): 48/50 -> 46/48 are the `cudaFreeAsync`/`cudaFree` checks in `cuda_unique_ptr.hpp`. 19->18, 20->19, 53->52 and the `copyDataToDevice` values are the include-swap shift of one or two lines in those files.
   - Both publisher test objects: `CudaDeviceTest::SetUp()` 56->57, the `GTEST_SKIP()` line in `test/cuda_test_utils.hpp`.
   - `libcuda_blackboard.so`: 3508 of 3520 functions identical; the 12 others are the ones above. Each test executable: 1 function (`SetUp`).
   - Non-text sections that differ: the rcutils logging-location data (`.data.rel.local`, `.rodata.str1.8`) in `cuda_image`, `cuda_pointcloud2` and the publisher's `convert_to_ros_message`, plus `.note.gnu.build-id` in linked files. This is the same set as at 2990b40 and de6abeb.
7. **Device code with real nvcc, sm_80 and sm_90.** Three TUs were compiled with `nvcc -std=c++17 -O2 -gencode arch=compute_<sm>,code=sm_<sm> -Xcompiler -Wall,-Wextra,-Werror` and the colcon consumer's `CXX_DEFINES`/`CXX_INCLUDES` (39 `-isystem` dirs). Each tree's same-path install headers were copied in turn to one include directory. The TUs: `consumer_unique.cu`, `consumer_sub.cu` (the 2026-11-30 TUs), and a new `consumer_kernel.cu`, which includes `cuda_adaptation.hpp`, `cuda_blackboard_publisher.hpp`, `cuda_blackboard_subscriber.hpp`, `cuda_image.hpp`, `cuda_pointcloud2.hpp` and `cuda_unique_ptr.hpp`, defines a `__global__ fill` kernel, and launches it on a `cuda_blackboard::make_unique<std::uint8_t[]>(256)` buffer.
   - **All 18 compiles (3 trees x 3 TUs x 2 arches): rc 0, empty stderr.** `consumer_kernel` and `consumer_unique` were then linked with nvcc against each tree's `libcuda_blackboard.so` (with `--allow-shlib-undefined`, because the ROS libraries were not on the line): 12 of 12 rc 0.
   - SASS (`cuobjdump -sass`, split per function, addresses and encodings dropped): `_Z4fillPhih` has 24 instructions at sm_80 and 32 at sm_90. **It is identical across the three trees at both arches, in the object and in the linked binary.** The other two TUs contain no kernel.
   - Host code of the nvcc objects: 4557a78 vs 2a12124 is identical in every function at both arches. Against 414c8ef, only `__LINE__` immediates differ, from the same `cuda_unique_ptr.hpp`/`cuda_adaptation.hpp` lines as above (`main` 68/75 -> 66/73, `~unique_ptr` 48/50 -> 46/48, and `HostDeleter` 103 -> 101 in `consumer_unique`). `consumer_sub` is identical in all 16 functions.
8. **CUDA consumers with the real toolkit** (`<job>/cbb/nv/consumer/`, throwaway, not committed). All are built with `-Wall -Wextra -Wpedantic -Werror` and `find_package(CUDA REQUIRED)` plus `include_directories(SYSTEM ${CUDA_INCLUDE_DIRS})` for the headers. None was run, because there is no GPU.
   - `cbb_consumer` (ament_auto, and links `${CUDA_LIBRARIES}` itself): rc 0, 0 warnings, against all three trees. It prints `cuda_blackboard_USE_HIP=FALSE` against 4557a78 and 2a12124; the value is empty against 414c8ef.
   - `cbb_tconsumer` (`${cuda_blackboard_TARGETS}` plus `${CUDA_LIBRARIES}`): rc 0, 0 warnings, against all three trees. `cuda_blackboard_TARGETS` = `cuda_blackboard::cuda_blackboard;cuda_blackboard::cuda_blackboard_publisher_example;cuda_blackboard::cuda_blackboard_subscriber_example` against 4557a78 and 414c8ef, and it is empty against 2a12124.
   - `cbb_lconsumer`, which **does not link `${CUDA_LIBRARIES}`** (the case the porter's stub could not settle); its `main` calls `make_unique` and `cudaMemcpy`. **`consumer_auto` (ament_auto) and `consumer_targets` (`target_link_libraries(... ${cuda_blackboard_TARGETS})`) compile and link against 4557a78 and against 414c8ef, and both link lines carry `/usr/local/cuda/lib64/libcudart_static.a` through the exported target.** `consumer_classic` (`${cuda_blackboard_INCLUDE_DIRS}`/`${cuda_blackboard_LIBRARIES}` only) **fails to link the same way against 4557a78, 414c8ef and 2a12124**, with `undefined reference to cudaFreeAsync`, `cudaFree`, `cudaGetErrorName` and `cudaGetErrorString`. That failure is upstream's own: the classic variables never carried cudart, and `libcuda_blackboard.so` links cudart statically and does not re-export it. Against 2a12124, `consumer_auto` fails the same way, because the targets did not exist before upstream #40.
   - `plain_consumer`, a plain CMake project with `find_package(cuda_blackboard REQUIRED)` and `target_link_libraries(plain_consumer PRIVATE cuda_blackboard::cuda_blackboard)`: rc 0, 0 warnings, against 4557a78 and 414c8ef, linking `libcudart_static.a`. Against 2a12124, `CMake Error at CMakeLists.txt:9 (target_link_libraries)` (no such target), as expected.

nvcc rejected nothing, so no fix is suggested. Not done here: the linux-gfx1100 revalidation at 4557a78, the fork `main` mirror fast-forward (still e4e1206; the item for Jeff in "Owed after this round" is unchanged), and the fix review PR.
## Validation 2026-12-17 (linux-gfx1100) (validator role, linux-gfx1100 fleet job; AMD Radeon Pro W7800 48GB, gfx1100, wave32; HIP_VISIBLE_DEVICES=1 pinned by this job)

Result: **pass at 4557a78b7fc71106a4d98b20b50da095009dd5c7** (`moat-fix-39`, the fix round merging upstream 414c8ef into the published 2a12124; reviewed at this head in "Review 2026-12-17"). A fresh clone in `projects/cuda_blackboard/src` checked out at 4557a78 was built into an empty workspace `<job>/cbb/ws_val`, and the tracked tree is clean. This is a full run, not a carry-forward (`classify` 2a12124..4557a78 is `mixed`). It repeats the recipe of "Validation 2026-12-07 (linux-gfx1100)" at 2a12124 and adds two checks for what the merge brought in. Every count matches the 2a12124 run on this host. The merge added no test: upstream #40 and #41 change only CMakeLists.txt, package.xml and a CI workflow, so the test set is the same 3 tests. Nothing was pushed to the fork.

**Device.** Probe: `name='AMD Radeon Pro W7800 48GB' arch=gfx1100 pciBus=0x46 warpSize=32`. AMD log: `Gfx Major/Minor/Stepping: 11/0/0`, `Device ID: 0x7449`, `Enumerated GPU agents = 1`. No pin came from the dispatcher. Processes in this container held HIP devices 0, 2 and 3 (another job), and `amd-smi` showed the BDF 46:00.0 card (amd-smi GPU 3, HIP device 1) at 1% activity, so this job pinned HIP device 1. GPU work ran one process at a time.

### Environment (job directory only; nothing shared on the host was modified)

- ROCm: `$FLEET_VENV/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple 'rocm[devel,device-gfx1100]==10.2.0'` (this replaced the venv's 10.1 links; pip printed the usual resolver complaints about the base env's 10.1 `rocm-sdk-device-*`), then `rocm-sdk init`. `rocm-sdk version` 10.2.0, HIP 7.17.26434. No `/opt/rocm`, no `ROCM_PATH`, no CUDA toolkit on this host. Compiler for the package: `/usr/bin/c++` (g++ 13.3.0; 23 `/usr/bin/c++` lines in the verbose log, as at 2a12124). `libcuda_blackboard.so` NEEDs `libamdhip64.so.7`, which resolves to the job venv's 10.2 SDK.
- Copied, not moved, from this host's 2026-12-07 gfx1100 job (`rx7900-20261207-123445-val6-cuda-blackboard-gfx1100-prompt`): `ros2_jazzy/install`, `deps/prefix` (OpenCV 4.6.0), the throwaway sources `val/example` and `val/probe_ws/src`, and `env.sh`, `build.sh`, `test.sh`, `extra.sh`. `sed` rewrote the old job path in 297 text files, and a grep of the copies for the old job id finds nothing.
- **New build dependency from the merge:** `autoware_cmake` (upstream #40 adds `find_package(autoware_cmake REQUIRED)` and the `buildtool_depend`). autowarefoundation/autoware_cmake **531cde9** (main today, the commit the porter used) was cloned into `<job>/cbb/ext` and built from source with the package (`autoware_lint_common` and `autoware_cmake`); `build.sh` and `test.sh` now add `${CBB_EXT}` to `--base-paths`, with `CBB_EXT=<job>/cbb/ext`. Building it alone without `-DPython3_EXECUTABLE=$FLEET_VENV/bin/python` fails with `No module named 'catkin_pkg'` (the system Python is picked); the scripts pass it.
- Job venv tooling: `colcon-common-extensions vcstool empy==3.3.4 lark catkin_pkg pyyaml pytest numpy setuptools` (colcon-core 0.21.4). cmake 3.31.6, Python 3.11.17, Ubuntu 24.04, MAX_JOBS=6. Every GPU run was under `timeout` and `ulimit -c 0`.

### Build and gate tests (wrapped in `utils/timeit.sh`)

```
MAKEFLAGS=-j$MAX_JOBS colcon build --event-handlers console_direct+ --base-paths <fork clone> <job>/cbb/ext --packages-up-to cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$ROCM_SDK;<job>/cbb/deps/prefix" -DPython3_EXECUTABLE=$FLEET_VENV/bin/python -DCMAKE_VERBOSE_MAKEFILE=ON
timeout 1800 colcon test --base-paths <fork clone> <job>/cbb/ext --packages-select cuda_blackboard --event-handlers console_direct+ --ctest-args --repeat until-fail:20
colcon test-result --verbose --test-result-base build/cuda_blackboard
```
- Build (option OFF, the default on this host): rc 0, 3 packages, cuda_blackboard 34.0 s. `-- cuda was not found, building cuda_blackboard with HIP 7.17.26434`; the "will not be built" warning does not fire. Built: `libcuda_blackboard.so`, both example component libraries and the 3 tests. Warnings: only the 11 known `-Wunused-result` sites, 24 `warning:` lines, as at 2a12124. The CMP0146 FindCUDA dev warning appears exactly as in this job's own 2a12124 build (4 lines in each log).
- **Installed package:** `set(cuda_blackboard_USE_HIP TRUE)`. `_extras` is `cuda_blackboard-hip-extras.cmake;check_gpu_backend.cmake;ament_cmake_export_dependencies-extras.cmake;ament_cmake_export_include_directories-extras.cmake;ament_cmake_export_libraries-extras.cmake;ament_cmake_export_targets-extras.cmake`, so `find_package(hip)` runs before the new targets file loads. New in the install: `cuda_blackboardTargetsExport.cmake` (+ `-release`); `cuda_blackboard::cuda_blackboard` has `INTERFACE_LINK_LIBRARIES` ending in `hip::host`. Exported dependencies now start with `Threads`.
- Tests: rc 0, `100% tests passed, 0 tests failed out of 3`, total test time 21.82 s. ctest `Passed`: test_publish_mailbox 20, test_cuda_blackboard_publisher 20, test_cuda_blackboard_async_publisher 20. gtest: 60 `[  PASSED  ]`, **0 `[  FAILED  ]`, 0 `[  SKIPPED ]`**. `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`. As before, no ament lint test is registered and `test_start_worker_thread` exists only in the scoped-out `ENABLE_AGNOCAST` build.
- **On the GPU:** `AMD_LOG_LEVEL=3 timeout 300 ./test_cuda_blackboard_publisher`: rc 0, `[  PASSED  ] 2 tests.`, 62 `Returned hipSuccess` and 0 other returns. Calls: hipMemPoolCreate 1, hipMallocFromPoolAsync 3, hipMemsetAsync 3, hipMemcpyAsync 4, hipEventRecord 8, hipStreamWaitEvent 5, hipFreeAsync 3. Identical to 2a12124 on this host and to every earlier platform.
- **Non-GPU baseline:** upstream **414c8ef** (upstream `main` today, `git ls-remote`), a `git archive` export built and tested with the same scripts in `<job>/cbb/ws_up`. It prints "cuda was not found.  the cuda_blackboard package will not be built.", builds only `test_publish_mailbox`, and passes it 20/20 (`100% tests passed, 0 tests failed out of 1`, `Summary: 5 tests, 0 errors, 0 failures, 0 skipped`). The port passes it 20/20 too: no regression.
- **Against 2a12124 on this host:** this job also built 2a12124 (a clone at `<job>/cbb/old_src`, `ws_old`) before the fix round landed. The 10 `flags.make` and their `link.txt` files are identical to 4557a78's after normalizing workspace and source paths. The binaries differ byte-wise (different source and workspace paths; not compared further, since the GPU run above is full). The install differs by the new targets export files and the dependency/config extras.

### The option ON (fresh workspace `<job>/cbb/ws_on`, `build.sh <fork clone> <job>/cbb/ws_on -DAUTOWARE_HIP=ON`)

- rc 0, `-- AUTOWARE_HIP is ON, building cuda_blackboard with HIP 7.17.26434`, 24 `warning:` lines, installed `set(cuda_blackboard_USE_HIP TRUE)`. The `flags.make`/`link.txt` files are identical to the OFF build's after normalizing the workspace path.
- Tests on the GPU, same command: rc 0, `100% tests passed, 0 tests failed out of 3`, 17.14 s, 60 `[  PASSED  ]`, 0 `[  FAILED  ]`, 0 `[  SKIPPED ]`, `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`.
- Option ON with no ROCm prefix (fresh workspace, no `ROCM_PATH`, no `/opt/rocm`): rc 1, `CMake Error at CMakeLists.txt:15 (message): AUTOWARE_HIP is ON, but HIP is not found.  Add the ROCm prefix to CMAKE_PREFIX_PATH or set ROCM_PATH.` (line 15 now, one below 2a12124's, because of the merged `find_package(autoware_cmake REQUIRED)`).

### Extra checks (throwaway sources in `<job>/cbb/val/`, not committed; wrapped in `utils/timeit.sh`)

1. **Consumer check** (`extra.sh <job>/cbb/ws_val`): `cbb_consumer` (`ament_cmake_auto`, `-Werror`) builds against the ws_val install, prints `consumer OK`, rc 0. `ldd` resolves `libcuda_blackboard.so` to `ws_val` and `libamdhip64.so.7` to the job venv's SDK.
2. **New: exported-target consumer** (`<job>/cbb/tgt.sh`, a plain CMake project, not ament): `find_package(cuda_blackboard REQUIRED)` and only `target_link_libraries(tgt_consumer PRIVATE cuda_blackboard::cuda_blackboard)`, `-Wall -Wextra -Wpedantic -Werror`, the consumer source of check 1, `CMAKE_PREFIX_PATH` = ROCm prefix + OpenCV prefix and the ws_val setup sourced. Configure prints `cuda_blackboard_USE_HIP=TRUE`, the compile line carries `-D__HIP_PLATFORM_AMD__=1` from `hip::host`, compiler `/usr/bin/c++`; it runs on the GPU and prints `consumer OK`, rc 0.
3. **Probe** (`cbb_probe all`, rc 0):
   - (c) 1 MiB PointCloud2 ROS -> CUDA -> ROS through the constructor and the TypeAdapter: byte-identical both ways, device memory.
   - (a) **Stream-less subscriber, 1000 messages** (deprecated constructor, `cudaStreamLegacy`): published 1004, received 1001, 0 mismatches, 0 non-device pointers, `last_error=hipSuccess`, with the expected legacy-stream warning. Created non-blocking stream: 1004/1001, 0 mismatches, 0 non-device, hipSuccess. Same counts as at 2a12124 and 9e0fb86 on this host.
   - (b) Pool. Warm, inside `probe all`: threshold reads back 1073741824; holding 50 x 4 MiB: used 200 MiB, reserved 256 MiB; after free + sync: reserved 256 MiB, then 128 MiB. Cold, default threshold: 128 MiB after free in both rounds. Cold, `CUDA_BLACKBOARD_MEM_POOL_RELEASE_THRESHOLD_MB=64`: reads back 67108864, 0 MiB after free in both rounds. The known `hip-vmheap-unmap-threshold-lost-or-overtrimmed` picture; performance only. The mean `make_unique` times (167 to 2765 us) are several times the 2026-12-07 figures because the host was at load average 65-78 on 64 cores during this run; they carry no correctness meaning.
   - (d) Every probe run exited 0.
4. **Example pipeline.** First attempt inside `extra.sh`: the subscriber script got 1 of 3 messages (byte-identical) and exited 1, because under that host load the component container took about 20 s to start and the first publish came about 53 s after launch, past `sub.py`'s fixed 60 s window (the launch log shows 12 publishes and 10 `Received message` lines from the in-process subscriber, no error). Rerun with the window widened to 240 s (`<job>/cbb/example_long.sh`, `sub_long.py`, launch timeout 300): the rclpy subscriber on `/output_image` received 3 of 3, each `64x48 bgr8 step=192 bytes=9216` and byte-identical to the input's BGR; 3 `Received message with resolution: 48 x 64` lines; on SIGINT `process has finished cleanly`, launch rc 0, no error lines.

Not repeated here, as on 2026-12-07: the step-1 consumer matrix against autoware_cuda_utils and the CUDA-configured negative cases (their harness is not on this host). The merge's CUDA-side consumers and the CUDA flags parity were checked by the porter and reviewer on 2026-12-17.

### Other gates

- CUDA compile check: not run here (no CUDA toolkit on this host). It is recorded as passed at 4557a78 by another job while this run was in progress ("CUDA compile check 2026-12-17 (nvcc 12.8)").
- `python3 utils/jargon.py --port cuda_blackboard`: clean. The README still documents the ROCm build next to the CUDA requirement (lines 6-9); the merge did not touch it.
- `git -C projects/cuda_blackboard/src status --porcelain`: empty, HEAD 4557a78. Nothing was pushed to the fork.

## Validation 2026-12-23 (linux-gfx950) (validator role, linux-gfx950 fleet job; AMD Instinct MI355X, gfx950, wave64; HIP_VISIBLE_DEVICES=1 pinned by the dispatcher)

Result: **pass at 4557a78b7fc71106a4d98b20b50da095009dd5c7** (`moat-port`, the head published in autowarefoundation/cuda_blackboard#39). Built from `projects/cuda_blackboard/src` at that commit into the empty workspace `<job>/cbb/ws_val` with `-DAUTOWARE_HIP=ON`, because this host has both toolkits. Nothing was pushed to the fork and nothing was posted upstream.

**Why a full run and not a carry-forward.** `moatlib.py classify cuda_blackboard 2a12124 4557a78`: `class=mixed arch_independent=False inert=False` (CMakeLists.txt token count, package.xml unknown type). The delta (3 files, +6/-2) is upstream's #40 and #41. #40 changes what the package installs (exported CMake targets, `Threads`, the autoware_cmake dependency), which a comparison of device code and symbols does not see, so `binary-equiv` was not claimed.

**`GPU_PINNED_MIN_XFER_SIZE=100000` was exported for every GPU process** (set in `<job>/cbb/scripts/env.sh`): this host's amdgpu driver (6.19.14.31400100, kernel 6.8.0-101) has the KFD SVM copy race described in claude-shared `plans/rocm-mi300x-host-copy-partial-write.md`, and the variable keeps pageable copies on the runtime's staging buffer. These results therefore say nothing about the default pinned-copy path on this host. Every GPU run was under `ulimit -c 0` and `timeout`.

**Device.** Probe: `name='AMD Instinct MI355X' pciBus=5 arch=gfx950:sramecc+:xnack- warpSize=64`. AMD log: `Gfx Major/Minor/Stepping: 9/5/0`, `Device ID: 0x75a3`, `Enumerated GPU agents = 1`. No other process was on GPU 1 before the run, and none was left after it.

### Environment (job directory only; nothing shared on the host was modified)

- ROCm: the image's TheRock 10.2.0 SDK, used read-only (`/opt/python-3.11-venv/lib/python3.11/site-packages/_rocm_sdk_devel`, HIP 7.17.26434). `libcuda_blackboard.so` resolves `libamdhip64.so.7` there. Package compiler: g++ 13.3.0. CUDA 12.8 at `/usr/local/cuda`.
- **ROS 2 Jazzy came from the ROS debs this time, not a source build as on 2026-12-03:** 1020 cached debs of the 2026-12-22 autoware_cuda gfx950 job on this host were unpacked into `<job>/cbb/root` and relocated with that job's `fixroot.py` (4 Ubuntu ROCm runtime debs skipped). rclcpp 28.1.24, cv_bridge 4.1.0, OpenCV 4.6.0, system Python 3.12.3. Built from source with the package: autoware_cmake 9849ad2, negotiated eac198b.
- The 2026-12-03 harness was no longer on this host. The probe, consumers, pipeline runner and backend-check project were rewritten from these notes in `<job>/cbb/val/` (throwaway, not committed).
## Validation 2026-12-23 (linux-gfx942) (validator role, linux-gfx942 fleet job; AMD Instinct MI300X, gfx942, wave64, HIP_VISIBLE_DEVICES=2 pinned by the dispatcher)

Result: **pass at 4557a78b7fc71106a4d98b20b50da095009dd5c7**, the published head of PR #39 (`origin/moat-port` is the same commit). This is a full run, not a carry-forward: `moatlib.py classify cuda_blackboard 2a12124 4557a78` is `class=mixed arch_independent=False inert=False` ("CMakeLists.txt: mixed (token count differs); package.xml: unknown file type"), and the merge changes the installed CMake config (new exported targets), so the validation was repeated on the GPU. A fresh clone in `projects/cuda_blackboard/src`, detached at 4557a78, was built into an empty workspace `<job>/cbb/ws_val`. Nothing was pushed to the fork and nothing was posted upstream.

**Every GPU process ran with `GPU_PINNED_MIN_XFER_SIZE=100000`** (exported in the job's `env.sh`; the probe prints it back). This host's amdgpu driver (6.16.13, kernel 6.8.0-134) has a KFD SVM race that can leave part of a pageable host buffer unwritten in copies over 64 KiB (claude-shared plan `rocm-mi300x-host-copy-partial-write.md`). The variable sends pageable copies through the runtime's staging buffer. So this run says nothing about cuda_blackboard's pageable copies over 64 KiB with default settings on an affected driver. That exposure belongs to the driver, not the port.

**Device: a whole MI300X** (SPX), not the 38-CU CPX partition of the 2026-12-04 run. Probe: `name='AMD Instinct MI300X' arch=gfx942:sramecc+:xnack- CUs=304 mem=192.0GiB warpSize=64 pciBus=0x46`. AMD log: `Gfx Major/Minor/Stepping: 9/4/2, Device ID: 0x74a1`, `Enumerated GPU agents = 1`. All GPU runs used `ulimit -c 0` and `timeout`. Independent checks ran at the same time on the one GPU, each with its own `ROS_DOMAIN_ID`, so the timings below are not comparable with earlier runs.

### Environment (job directory only; nothing shared on the host was modified)

- ROCm: the image's TheRock 10.2.0 SDK, read only (`/opt/python-3.11-venv/lib/python3.11/site-packages/_rocm_sdk_devel`, HIP 7.17.26434). No `/opt/rocm`, no `ROCM_PATH`, no CUDA toolkit. Package compiler `/usr/bin/c++`, g++ 13.3.0; cmake 3.31.6; `libcuda_blackboard.so` NEEDs `libamdhip64.so.7`.
- ROS 2 Jazzy: **relocated debs this time, not the from-source build of 2026-12-04.** `env/rootau` (Jazzy, OpenCV 4.6.0, cv_bridge, rclpy, colcon) was copied from this host's job `mi300b-20261222-130431-val9-autoware-cuda-gfx942-prompt`; the old job path was rewritten in text files and symlinks, and a grep of the copy (binaries included) finds none left. Python is `/usr/bin/python3` with the debs' packages.
- `negotiated` eac198b (copied from the same job) and autowarefoundation/autoware_cmake **531cde9** (main today) in `<job>/cbb/ext`, built with the package.
- Scripts in `<job>/cbb/scripts/`: `env.sh`, `build.sh`, `build2.sh` (the package alone on ws_val's dependencies), `test.sh`, `consumers.sh`, `probe.sh`, `example.sh`, `acu.sh`, `one.sh`, `rerun.sh`. Probe, consumer and example sources were rewritten for this run (`<job>/cbb/val/`, not committed).

### Build and gate tests (wrapped in `utils/timeit.sh`)

```
MAKEFLAGS=-j40 colcon build --event-handlers console_direct+ --base-paths <fork clone> <job>/cbb/ext --packages-up-to cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DPython3_EXECUTABLE=/usr/bin/python3 -DCMAKE_VERBOSE_MAKEFILE=ON -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DCMAKE_PREFIX_PATH=$ROCM_SDK -DAUTOWARE_HIP=ON
timeout 1800 colcon test --base-paths <fork clone> <job>/cbb/ext --packages-select cuda_blackboard --event-handlers console_direct+ --ctest-args --repeat until-fail:20
colcon test-result --verbose --test-result-base build/cuda_blackboard
```
- Build: rc 0, cuda_blackboard 20.5 s, `-- AUTOWARE_HIP is ON, building cuda_blackboard with HIP 7.17.26434`, no `Found CUDA`. Warnings: the 11 known `-Wunused-result` sites (24 lines). The log's other 6 lines are 3 sites in the negotiated dependency, which the upstream baseline build shows too.
- Tests: rc 0, `100% tests passed, 0 tests failed out of 3`, 21.61 s. Each of the 3 tests passed 20 times. gtest: 60 `[  PASSED  ]`, **0 `[  FAILED  ]`, 0 `[  SKIPPED ]`**. `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`.
- **On the GPU:** `AMD_LOG_LEVEL=3 timeout 300 ./test_cuda_blackboard_publisher`: rc 0, `[  PASSED  ] 2 tests.`, 62 `Returned hipSuccess` and 0 other returns. hipMemPoolCreate 1, hipMallocFromPoolAsync 3, hipMemsetAsync 3, hipMemcpyAsync 4, hipEventRecord 8, hipStreamWaitEvent 5, hipFreeAsync 3: the same as at 2990b40 here and on every other platform.
- **HIP fallback, option OFF** (CUDA hidden with `-DCMAKE_DISABLE_FIND_PACKAGE_CUDA=ON -DCUDA_FOUND=FALSE`): rc 0, `cuda was not found, building cuda_blackboard with HIP 7.17.26434`. Tests: 3/3, 60 PASSED, 0 FAILED/SKIPPED, 22.65 s. Its 20 `flags.make`/`link.txt` files are identical to the option ON build's, workspace path normalized.
- **Option ON, no ROCm prefix:** rc 1, `CMake Error at CMakeLists.txt:15 (message): AUTOWARE_HIP is ON, but HIP is not found. ...`
- **Non-GPU baseline:** upstream 414c8ef (`git archive`), CUDA hidden, no ROCm prefix: "cuda was not found.  the cuda_blackboard package will not be built.", only `test_publish_mailbox`, 20/20 (`Summary: 5 tests, 0 errors, 0 failures, 0 skipped`). The port passes it 20/20 too: no regression.

### Extra checks

The probe runs, the pipeline, the AMD log run and the consumers ran as concurrent processes on GPU 1, each with its own `ROS_DOMAIN_ID`. The pool times below are therefore only indicative.

1. **Consumers of the merged target export.** `-Werror`, against both the ON and the OFF install: an ament consumer linking through ament_auto, `${cuda_blackboard_TARGETS}` and the classic variables, and a plain CMake project linking `cuda_blackboard::cuda_blackboard`. All configure with `cuda_blackboard_USE_HIP=TRUE`, 8 of 8 executables print `consumer OK`, rc 0. The installed target carries `hip::host`, and `cuda_blackboard-hip-extras.cmake` is first in `_extras`.
2. **Probe** (`-Wall -Wextra -Werror`, links the exported target), every run `probe OK (fails=0)`, rc 0:
   - Pub/sub, 1000 messages of 64 KiB with a per-message pattern checked in the callback. CudaPointCloud2 and CudaImage, each through the deprecated stream-less constructor and through a created non-blocking stream: all 4 runs published 1001, received 1000, 0 mismatches, 0 non-device pointers, `last_error=hipSuccess`.
   - 1 MiB round trip: PointCloud2 through the constructor and both TypeAdapter directions, Image through its adapter to ROS: byte-identical, device memory.
   - Pool: threshold reads back 1073741824; holding 50 x 4 MiB, used 200 MiB, reserved 256 MiB; after free 128 MiB in both rounds (352.0 / 15.9 us mean `make_unique`). With `CUDA_BLACKBOARD_MEM_POOL_RELEASE_THRESHOLD_MB=64`: reads back 67108864, 0 MiB after free in both rounds (270.0 / 14.7 us). The known `hip-vmheap-unmap-threshold-lost-or-overtrimmed` picture, performance only.
3. **Example pipeline:** 3 of 3 messages on `/output_image`, `64x48 bgr8 step=192 bytes=9216`, byte-identical to the input's BGR; `process has finished cleanly`, launch rc 0.
4. **Step-1 consumer matrix, the first run since cuda_blackboard exports a CMake target.** "Porter 2026-12-01" explains the include order by cuda_blackboard being target-less, which the merge ended, so this was worth repeating. autoware_cuda_utils from AMD-Ecosystem/autoware_cuda **33e27ec**, built `-DAUTOWARE_HIP=ON` for gfx950. Variants 1-7, plus 5 and 6 in the `<depend>` layout: **9/9 build under `-Werror`, 18/18 executables (g++ `.cpp` and clang `.hip`) `consumer OK`, rc 0, on the GPU.** The `cuda_runtime.h` opened (`-H`) is the consumer's own in 1-4, 6, 6-depend and 7, and none in 5 and 5-depend. Variant 6 in the `<depend>` layout failed for every scheme on 2026-12-01 because of autoware_cuda_utils's own `cuda_runtime.h` stand-in; 33e27ec has a namespaced header instead, and it passes.
5. **Backend check, real CUDA 12.8, configure only (17 cases, all as expected).** HIP install: plain, `enable_language(HIP)` before, after and with cuda_blackboard found in a function, and `-DAUTOWARE_HIP=ON`: rc 0. `enable_language(CUDA)` before/after, `find_package(CUDA)` before/after/in-function, `find_package(CUDAToolkit)` after: rc 1 from `check_gpu_backend.cmake:19` naming the cause. CUDA install of 4557a78 (`ws_cu`, option OFF: `Found CUDA ... "12.8"`, 0 warnings in the package, no `hip` in its flags): plain and `find_package(CUDA)` after: rc 0, `USE_HIP=FALSE`. The three `enable_language(HIP)` cases and `-DAUTOWARE_HIP=ON`: rc 1 from line 26.

### Other gates

- CUDA compile check: already recorded as passed at 4557a78 ("CUDA compile check 2026-12-17 (nvcc 12.8)"), not repeated.
- `python3 utils/jargon.py --port cuda_blackboard`: clean. The README documents the ROCm build (lines 6-9).
- `git -C projects/cuda_blackboard/src status --porcelain`: empty, HEAD 4557a78.
- Still at `revalidate` for 4557a78: linux-gfx942 and linux-gfx1201. Both gates are satisfied without them.
colcon build --event-handlers console_direct+ --base-paths <fork clone> <job>/cbb/ext --packages-up-to cuda_blackboard --cmake-args -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$ROCM_SDK -DPython3_EXECUTABLE=/usr/bin/python3 -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DCMAKE_VERBOSE_MAKEFILE=ON -DBUILD_TESTING=ON
timeout 1800 colcon test --base-paths <fork clone> <job>/cbb/ext --packages-select cuda_blackboard --event-handlers console_direct+ --ctest-args --repeat until-fail:20
colcon test-result --verbose --test-result-base build/cuda_blackboard
```
- Build (option OFF): rc 0, cuda_blackboard 32.4 s, `-- cuda was not found, building cuda_blackboard with HIP 7.17.26434`. Warnings from the package: the 11 known `-Wunused-result` sites, 24 `warning:` lines (6 more in the log are `negotiated`'s own `-Wrange-loop-construct`).
- Installed: `set(cuda_blackboard_USE_HIP TRUE)`; `_extras` starts with `cuda_blackboard-hip-extras.cmake;check_gpu_backend.cmake` and ends with `ament_cmake_export_targets-extras.cmake`; `cuda_blackboard::cuda_blackboard` carries `hip::host` in `INTERFACE_LINK_LIBRARIES`.
- Tests: rc 0, `100% tests passed, 0 tests failed out of 3`, 44.21 s. ctest `Passed`: test_publish_mailbox 20, test_cuda_blackboard_publisher 20, test_cuda_blackboard_async_publisher 20. gtest: 60 `[  PASSED  ]`, **0 `[  FAILED  ]`, 0 `[  SKIPPED ]`**. `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`.
- **On the GPU:** `AMD_LOG_LEVEL=3 timeout 300 ./test_cuda_blackboard_publisher`: rc 0, `[  PASSED  ] 2 tests.`, 62 `Returned hipSuccess`, 0 other returns. hipMemPoolCreate 1, hipMallocFromPoolAsync 3, hipMemsetAsync 3, hipMemcpyAsync 4, hipEventRecord 8, hipStreamWaitEvent 5, hipFreeAsync 3: identical to every earlier platform and to 2026-12-04 here.
- **Non-GPU baseline:** upstream 414c8ef (`git archive`, same scripts): the package "will not be built" without CUDA, only `test_publish_mailbox` is built, 20/20 (`Summary: 5 tests, 0 errors, 0 failures, 0 skipped`). The port passes it 20/20 too: no regression.
- **Option ON** (`-DAUTOWARE_HIP=ON`, fresh `ws_on`): rc 0, `-- AUTOWARE_HIP is ON, building cuda_blackboard with HIP 7.17.26434`, 24 warning lines. Tests rc 0, 3/3, 36.17 s, 60 PASSED, 0 FAILED, 0 SKIPPED, `Summary: 10 tests, 0 errors, 0 failures, 0 skipped`.
- Option ON without a ROCm prefix: rc 1, `CMake Error at CMakeLists.txt:15 (message): AUTOWARE_HIP is ON, but HIP is not found.  Add the ROCm prefix to CMAKE_PREFIX_PATH or set ROCM_PATH.`

### Extra checks

1. **Example pipeline:** `ros2 launch cuda_blackboard example.launch.py` with a generated 64x48 PNG: the rclpy subscriber got 3 of 3, each `64x48 bgr8 step=192 bytes=9216` and byte-identical to the input's BGR. SIGINT: `process has finished cleanly`, launch rc 0.
2. **Consumers** (`-Wall -Wextra -Wpedantic -Werror`): ament `consumer_auto`, `consumer_targets` (`${cuda_blackboard_TARGETS}`), `consumer_classic`, and a plain CMake project linking only `cuda_blackboard::cuda_blackboard`: `cuda_blackboard_USE_HIP=TRUE`, 4/4 print `consumer OK`, rc 0.
3. **Probe**, each part its own process, all exit 0:
   - (a) 1000 messages of 64 KiB, seed-checked in the callback. Stream-less (legacy) subscriber: published 1001, received 1000, 0 mismatches, 0 non-device, `hipSuccess`. Created non-blocking stream: the same.
   - (b) Pool. Default threshold reads back 1073741824; holding 50 x 4 MiB: used 200 MiB, reserved 256 MiB; after free and sync: reserved 128 MiB in both rounds, warm and cold. With `CUDA_BLACKBOARD_MEM_POOL_RELEASE_THRESHOLD_MB=64`: reads back 67108864, 0 MiB after free. The known `hip-vmheap-unmap-threshold-lost-or-overtrimmed` picture, performance only.
   - (c) 1 MiB PointCloud2 through the constructor and through the TypeAdapter: byte-identical, device memory.
4. **Consumer matrix** (last run at 2990b40; repeated because the new exported target can change a consumer's include order). autoware_cuda_utils is AMD-Ecosystem/autoware_cuda `moat-port` 139e197, `-DAUTOWARE_HIP=ON`. It no longer ships a `cuda_runtime.h` stand-in, so the old variant 5 (its stand-in, none of the consumer's own) no longer exists. Consumers with their own `cuda_runtime.h`: full or partial, through an INTERFACE target or `include_directories` (variants 1-4); full with autoware_cuda_utils linked (6, 7); full and partial through an INTERFACE target with `<depend>autoware_cuda_utils</depend>`. **8/8 configure and build, 16/16 executables (g++ `.cpp` and clang `.hip`) print `consumer OK`, rc 0, on the GPU.** Which `cuda_runtime.h` each TU opened was not traced this time.
5. **CUDA-configured consumers against this HIP install** (CUDA 12.8 wheels with a version-only `nvcc` stub, same wheel hashes as before): `find_package(CUDA)` before the dependencies (immediate), after them (deferred), after a find inside a function (deferred), and `find_package(CUDAToolkit)` after them (deferred): all rc 1 at configure from `check_gpu_backend.cmake:19`, "cuda_blackboard was built with HIP, but shim_consumer is configured for CUDA (...)".
6. **Consumers against a CUDA-configured install of 4557a78** (same stub; 0 warnings, NEEDs `libcudart.so.12`, `USE_HIP FALSE`): `enable_language(HIP)` before (immediate) and after (deferred) the dependencies, and `-DAUTOWARE_HIP=ON` (immediate): rc 1 at configure from `check_gpu_backend.cmake:26`. A CUDA consumer configures, compiles and now also **links** (at 2990b40 its link failed on cudart symbols; the target exported since #40 carries cudart). It exits 1 at its first `cudaMalloc`, as expected with no NVIDIA driver.

Harness faults met and fixed, none in the port. The first `ws_on` and upstream test runs did not execute the GPU tests (`colcon test` could not find the dependencies built in another workspace, then `libnegotiated.so` was not on the loader path). `colcon test` returned 0 in the second case although 2 tests had errored, so read the ctest summary, not the exit code. The first run of check 6 resolved the HIP install through a chained `setup.bash`. The counts above are from the corrected runs.

### Other gates

- CUDA compile check: not run here; recorded as passed at 4557a78 ("CUDA compile check 2026-12-17 (nvcc 12.8)").
- `python3 utils/jargon.py --port cuda_blackboard`: clean. README lines 6-9 document the ROCm build.
- `git -C projects/cuda_blackboard/src status --porcelain`: empty, HEAD 4557a78.
- PR #39 (read-only query, 2026-12-23): open, head 4557a78, `MERGEABLE`, `BLOCKED` with `REVIEW_REQUIRED`. Upstream main is now 3763450: two commits past 414c8ef (#43 workflows, #44 version 0.6.0 and changelog), no source change and no conflict.

## Lesson for moat-porting: copy a relocated ROS 2 deb root from an earlier job instead of rebuilding ROS

A ROS 2 root made of unpacked debs (the "ROS 2 without root" recipe) moves between jobs on one host in seconds: `cp -a` the root, rewrite the old job path in text files (`grep -rIl | xargs sed -i`) and in absolute symlinks, then grep the copy, binaries included, for the old job id. The 2.8 GB Jazzy root from an autoware_cuda job replaced a 152-package source build for cuda_blackboard on linux-gfx942. Two traps when a package's dependencies live in another colcon workspace: source each dependency's `share/<pkg>/package.bash` for `colcon test` too, not only for the build, and use an overlay's `local_setup.bash`, because its `setup.bash` chains back to the workspace it was built on and can silently select that workspace's copy of the package under test.
