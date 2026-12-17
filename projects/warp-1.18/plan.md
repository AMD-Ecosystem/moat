# warp-1.18 plan

## Project

- Name: `warp-1.18` (release line of NVIDIA Warp 1.18), depending on `warp-1.17` (released `v1.17.0-amd0` at `01543347`).
- Upstream: https://github.com/NVIDIA/warp, branch `release-1.18` at `f2eaed82d8d0` ("Prepare Warp 1.18.0 for release"), which is upstream's tag `v1.18.0` (`git ls-remote --tags`). `VERSION.md`, `warp/config.py` and `warp/native/version.h` say **1.18.0**, CHANGELOG `[1.18.0] - 2026-10-05`. Branch tip, tag and version agree, so the port branch name `release/1.18.0.amd0` and the first tag `v1.18.0-amd0` need no ruling.
- Fork: https://github.com/AMD-Ecosystem/warp. Pristine mirror `release-1.18` (review base, written only by `mirror-branch`); port branch `release/1.18.0.amd0`, today an exact copy of `release-1.18`.
- Delivery: `fork-release`, tag format `v{version}-amd{rev}`, release title "Warp 1.18.0 for AMD GPUs", wheel version `1.18.0+rocm<X.Y>.amd<rev>` stamped at build time. Sign-off is an in-fork review PR `release/1.18.0.amd0` -> `release-1.18`, never merged; its body lists every release file in backticks with its sha256 on one line.
- License: Apache-2.0 (evidence `LICENSE.md` at `f2eaed82`). `utils/licenses.py scan-nvidia warp-1.18` on the fork clone: the same 4 license-notice files as 1.14 to 1.17 (`README.md`, `licenses/cuda-LICENSE.txt`, `licenses/libmathdx-LICENSE.txt`, `licenses/nanovdb-LICENSE.txt`), no proprietary source. The ROCm wheel drops the CUDA and libmathdx notices as before.
- Fork clone and Git LFS: LFS's `pre-push` moved to `.git/hooks/pre-push.lfs-original`, then `protect-fork warp-1.18` installed the fork guard (1.14 recipe). 1.18's only `.gitattributes` change is that `CHANGELOG.md merge=union` is gone.
- Sources: read in `projects/warp-1.18/src` (fork clone; local `release-1.17`, `release-1.18`, `release/1.17.0.amd0`, `release/1.18.0.amd0`) and a scratch trial clone (`agent_space/trial-warp118`, push URL `DISABLED`, never pushed). `git diff release-1.17 release-1.18`: 434 files, +43,038/-11,773; outside tests, examples, docs and Markdown: 176 files, +20,598/-7,785; `warp/native`: 51 files, +3,660/-1,255. HIP facts were checked against the ROCm 10.2.0 SDK on this host (`rocm-sdk-devel` 10.2.0, HIP 7.17.26434, AMD clang 24.0.0git `bdc35841`), by reading headers and by compile-only probes. Nothing was run on a GPU.

## Binding rulings and what 1.17 is to this line

The 1.17 port is the model. Every ruling recorded in `projects/warp-1.14/` to `projects/warp-1.17/` (plan, notes) binds this line unless 1.18 makes it inapplicable. The list in warp-1.17's plan ("Binding rulings and what 1.16 is to this line") carries whole: versioning, profiler no-ops, the two graph workarounds (no free node for a free during a Warp capture; `AutoFreeOnLaunch` for APIC graphs), the HIP skips F4 and F5, conditional graph nodes and Clang-CUDA JIT refused on HIP, no HIP branch in the optional CMake build, clusters unsupported, the allocation cache and its capture rules, matrix-core `tile_matmul`, HIP-first architecture gates, and the release procedure. Added by 1.17:

- **Register options** (1.17 Q1 (a)): `cuda_max_registers` and `enable_cuda_smem_spilling` have no effect on AMD GPUs, one docstring sentence each.
- **Kernel properties** (1.17 Q2 (a)): through `hipFuncGetAttribute`, with the AMD meaning documented.
- **Windows ARM64 scoped out** (1.17 Q3 (a)). 1.18 adds an experimental Windows ARM64 CUDA source build (CUDA 13.4+). The reason for the ruling is unchanged, ROCm has no Windows ARM64 release, so it is carried and not asked again.
- **DFA jump threading off for every hipRTC compile** (2026-12-10, confirmed for every compiler 2026-12-15; llvm/llvm-project#232399, fixed by llvm#237917, in no released ROCm yet). Keep `-mllvm -enable-dfa-jump-thread=false` and its comment. Revisit only when a ROCm release carries the fix.
- **Windows end-of-capture synchronize** (ROCm/rocm-systems#18659, `17dcc9e6` and `01543347`): carries by merge; keep it until a ROCm release fixes the issue.
- **Upstream `tools/llvm` `test_package`**: a run is owed when `tools/llvm` changes. `git diff release-1.17 release-1.18 -- tools/llvm` is empty, so 1.17's run stands and none is repeated.

Design rules carried as rules: every `cu*_f` wrapper in the HIP section of `cuda_util.cpp` passes its result through `hip_driver_result()`; no Python path keys behavior on the int `Device.arch` of a HIP device; every new boolean `__CUDA_ARCH__` gate in device code gets the HIP predicate, and a branch that calls a CUDA-only intrinsic gets a HIP form; `config.py` conflicts are resolved line by line, never one side for the whole file.

## Existing AMD support

Unchanged: `AMD-Ecosystem/warp` is AMD's own fork and authoritative; this line's base is the 1.17 port (https://github.com/AMD-Ecosystem/warp/releases/tag/v1.17.0-amd0). NVIDIA takes no AMD support and links no platform forks, so the release line is the vehicle; no upstream PR. Port versus rewrite as before: upstream's no-libmathdx GPU paths plus the port's matrix-core `tile_matmul`; no AMD-native rewrite is planned in this line.

## Build classification

Unchanged: `python-build-nvrtc`, recorded with `set-ext-type`. Evidence: `build_lib.py` -> `warp/_src/build_dll.py` (nvcc or hipcc per backend), `warp/native/warp.cu` (NVRTC/hipRTC compile), `pyproject.toml`, `setup.py` (packages prebuilt binaries). 1.18 adds two host sources to the library (`cpu_block_runtime.cpp`, `cpu_fiber.cpp`) and the `WP_BUILD_DLL` define. The optional CMake build stays CUDA/CPU only; `CMakeLists.txt` changed on both sides and merged cleanly, so re-check the configure-time stop on a ROCm-only host.

## Port strategy

Unchanged: compat header `hip_compat.h` plus shim headers under `warp/native/hip/`, the HIP backend in the Python build driver and in the runtime compiler, per-site guards only where semantics differ. The 1.17 port arrives by merge (next section) and the 1.18 delta is ported on top.

## How the 1.17 port is carried onto 1.18

As 1.17 carried 1.16: two merges, no rebase, no cherry-pick. On `release/1.18.0.amd0`:

1. `git merge -s ours release-1.17`, message saying upstream's `release-1.17` is superseded by `release-1.18`. The tree stays byte-identical to `release-1.18` (trial: `git diff --stat release-1.18 HEAD` empty).
2. `git merge release/1.17.0.amd0` at the released head `01543347`. With step 1 the merge base is `release-1.17` (`f4c57f26`), so git applies exactly the 1.17 port delta (248 commits, 19 first-parent; 145 files, +7,850/-709).

**Step 1 loses nothing.** The two upstream branches fork at `8f96a5b4`. `release-1.17` has 23 commits not on `release-1.18`; `git log --cherry-mark --left-only release-1.17...release-1.18` marks 13 as `=` (the same patch is on 1.18). The other 10:

| commit | content | where it is on 1.18 |
|---|---|---|
| `01994bcd`, `e48cc44c`, `253f8dc3`, `45cb49f9`, `5544b05d` | version strings 1.17.0rc1 to 1.17.0 (`01994bcd` also three version mentions in `installation.rst`) | superseded by 1.18.0 |
| `5a1681af`, `17ffb528`, `f4c57f26` | 1.17 changelog | `11fd9995` ("Sync v1.17 release changes"); the `[1.17.0]` sections of both branches are identical |
| `84d70f85` | public API docstrings (GH-1498) | `11fd9995`; the added and removed lines of all six files are identical |
| `5dde47d8` | `.gitlab-ci.yml` runner routing | `2835cc75`, identical added and removed lines |

Without step 1 the trial produced **37** conflicting files; with it, **19**.

Merge commits are visible fork history: titles at most 72 characters (`[ROCm] Merge the 1.17 HIP port into 1.18` for step 2), a body listing each conflicted file and its resolution, the AI-assistance disclosure, a Test Plan. `jargon.py --port warp-1.18` will scan upstream's and earlier lines' commits too; upstream wording flagged there is upstream's (record it), our own messages must be clean.

### Trial merge result (with step 1): 19 conflicting files

All 19 are content conflicts (`UU`), no delete/modify. No version string conflicts, and `_amd_revision` stays 0.

| File (conflict regions) | Nature | Resolution |
|---|---|---|
| `docs/user_guide/installation.rst` (1) | 1.18 rewrote the install section around the `cuda-requirements` label; the port's AMD paragraph sits at the same place | keep both; change the AMD example, which still names the `v1.16.1-amd0` file, to the `v1.18.0-amd0` release file |
| `setup.py` (1) | 1.18 refuses a Windows wheel without `warp.dll`, `warp.lib`, `warp-clang.dll`, `warp-clang.lib`; port packages the `.rocm` marker inside the loop above | port's marker block inside the loop, then 1.18's check after it; only `warp.dll` has a marker, the `.lib` files need none |
| `warp/config.py` (1) | 1.18 drops the `verbose`/`quiet` deprecation helpers; port imports `re` | keep `import re as _re`. The neighboring port setting `enable_hip_alloc_cache` merged cleanly beside 1.18's `WARP_ENABLE_MEMPOOLS_AT_INIT` |
| `warp/examples/cpp/02_apic_visualization/CMakeLists.txt` (2) | 1.18 links `Warp::runtime` (SHARED IMPORTED, carries the include directory, `warp.lib` on Windows); port made the CUDA libraries conditional and the status line generic | 1.18's targets and messages; keep `if(NOT WARP_USE_HIP)` around the CUDA libraries and the `WARP_GPU_LANGUAGE` architecture message; drop the port's copy of the removed include block |
| `warp/native/crt.h` (1) | 1.18 moved `WP_API` to the new `api.h`; port's `WP_API` had a HIP term | take 1.18's removal, keep the port's `!defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)`; the HIP term moves to `api.h` (A.1) |
| `warp/native/sort.cu` (1) | includes | keep both; then B.1 |
| `warp/native/sparse.cu` (2) | 1.18 uses the new lane-mask macros where the port has HIP branches | take 1.18's text with the macros of C.1; the port's HIP branches go away |
| `warp/native/texture.h` (6) | 1.18's CUDA mixed-width workaround against the port's `WP_TEXTURE_OBJECT` and software-sampler branches | see C.3 |
| `warp/native/tile.h` (4) | CPU block execution branches against the port's HIP predicates and raw shared storage | 1.18's structure; HIP device code takes every GPU branch (C.2); `WP_TILE_SHARED_VAR`/`ARRAY` stay for `extract`, `tile_from_thread` and `print()` |
| `warp/native/tile_fft.h` (1) | same | 1.18's CPU split, the port's predicate |
| `warp/native/tile_radix_sort.h` (14) | 1.18 named its 32-lane bitonic groups and made the radix sort follow `WP_TILE_WARP_SIZE`; port passes `WP_TILE_SYNC_MASK` and sorts in 32-lane groups | see C.1; the cleanly merged lines around these regions are wrong on wave64 |
| `warp/native/tile_reduce.h` (34) | 1.18 introduced `wp_tile_lane_mask_bits_t` and raw `__shared__` storage, the same two changes the port had made under its own names | 1.18's names and its raw storage (it compiles under Clang, so `WP_TILE_SHARED_ARRAY`/`VAR` leave this file); keep the port's `WP_TILE_WARP_THREADS`, `block_sum {}` and full-mask comparison (C.1) |
| `warp/native/tile_scan.h` (2) | mask names | C.1 |
| `warp/tests/cuda/test_capture_mode.py` (1) | docstring against the port's `hipFree` lookup | port's code, 1.18's docstring |
| `warp/tests/geometry/test_mesh_query_aabb.py` (1) | 1.18 comment against the port's dense tiled query test | keep both |
| `warp/tests/test_atomic_cas.py` (1) | 1.18 drops pre-Volta GPUs with `d.arch >= 70`; port has its own tests and device getter | port's tests and `get_test_devices_with_independent_thread_scheduling()`, with 1.18's pre-Volta condition folded into that getter for CUDA devices |
| `warp/tests/test_map.py` (1) | imports | keep both |
| `warp/tests/test_utils.py` (1) | test registration | all of them; 1.18 gives `test_segmented_sort_pairs_empty` its own function, so drop the port's old registration line and keep `_large_segments` |
| `warp/tests/tile/test_tile_reduce.py` (1) | 1.18 renamed the test the port guards for 64 KiB devices | 1.18's name, the port's `skip_if_shared_memory_exceeded`, with the byte count re-derived for the new sizes |

### Files that merged cleanly and are wrong, or need a second look

64 files changed on both sides and merged cleanly. Read so far, these are broken by the merge although git reports nothing:

- `warp/_src/build.py:114`: the port's HIP branch passes `warp.config.verbose or ...`; 1.18 removed `warp.config.verbose`, so **every HIP kernel compile raises `AttributeError`**. Use `warp.config.log_level <= LOG_DEBUG` as 1.18 does (`runtime:nvrtc-to-hiprtc`).
- `warp/native/tile_radix_sort.h`: `warp_id = thread_id / WP_TILE_WARP_SIZE` and the `lane_id == WP_TILE_WARP_SIZE - 1` lines come from 1.18 unopposed, while the callers keep the port's row count in groups of 32. **On wave64 the tile radix sort then reads shared rows nobody wrote** (C.1).
- `warp/_src/build_dll.py`: 1.18 adds `WP_BUILD_DLL` to the C++, nvcc and Clang flags; the port's `hip_opts` list does not get it (A.1).
- `warp/_src/codegen.py:7302`: emits the port's `tile_mask_t`, a name this plan retires.

The other cleanly merged files the porter must re-read: `.github/workflows/{ci,sphinx}.yml`, `CMakeLists.txt`, `build_lib.py`, `docs/api_reference/warp_config.rst`, `docs/user_guide/configuration.rst`, `docs/user_guide/execution_and_performance/{memory_management,profiling}.rst`, `tools/pre-commit-hooks/check_version_consistency.py`, `warp/_src/{context,deterministic,dlpack,texture,types,utils}.py`, `warp/examples/core/example_spin_lock.py`, `warp/examples/cpp/02_apic_visualization/main.cu`, `warp/examples/cpp/README.md`, `warp/native/{apic.cu,apic_internal.h,builtin.h,bvh.h,deterministic.h,tile_bvh.h,tile_cholesky.h,tile_matmul.h,tile_mesh.h,tile_solve.h,volume_builder.h,warp.cpp,warp.cu,warp.h}`, and the tests `cuda/{test_clang_cuda,test_cluster_dim,test_mempool,test_streams,test_texture,test_unified_memory}.py`, `deterministic/test_deterministic_scatter.py`, `fem/test_fem_integrate.py`, `geometry/test_bvh.py`, `test_{allocator,array,diagnostics,examples,fabricarray,fast_math,fixedarray,grad,graph,logger,module_parallel_load,sparse,version}.py`, `tile/test_tile_{matmul,matmul_strides,oob,shared_memory,view}.py`, `unittest_suites.py`, `unittest_utils.py`. Checked in the trial and fine: `apic.cu` keeps `AutoFreeOnLaunch` on HIP; `context.py` leaves `toolkit_version` as `None` on HIP, so 1.18's new toolkit and architecture checks do not fire; `block_dim()` in `builtin.h` keeps the HIP predicate.

## What upstream changed in 1.17.0..1.18.0 that needs porter work

Line numbers are on `release-1.18` unless stated. Each item names its `surface.json` id.

### A. Host runtime and build

1. **`api.h` and `WP_BUILD_DLL`** (`packaging:native-api-header`, `build_path:build_lib-hip-linux`, `build_path:build_lib-hip-windows`, `runtime:device-compile-predicate`; GH-1888). `WP_API` moves to the new `api.h`: empty when `__CUDA_ARCH__` is defined, `dllexport` on Windows with `WP_BUILD_DLL`, otherwise `dllimport`. Two changes: the empty branch gets `|| defined(__HIP_DEVICE_COMPILE__)` as the port had in `crt.h`, and `hip_opts` in `build_dll.py` gets `-DWP_BUILD_DLL`. A probe for a Windows host showed that without the define Clang only warns (`redeclared without 'dllimport' attribute`), so the mistake would not stop the build.
2. **HIP compile call** (`runtime:nvrtc-to-hiprtc`): `warp.config.verbose`, above.
3. **Windows import libraries** (`packaging:wheel-windows`, `executable:windows_import_library_smoke`, `test:windows_import_library_smoke`, `example:02_apic_visualization`, `example:03_apic_visualization_cpu`). The wheel ships `warp.lib` and `warp-clang.lib` (`/IMPLIB` in the link step, which the HIP build shares). Build 1.18's smoke project against the ROCm build, and the examples with `WARP_USE_HIP=ON`. The wheel's path-string check covers the `.lib` members too.
4. **Per-block-size kernel symbols** (`feature:module-variant-symbols`; GH-1934): `ModuleExec` keeps its own kernel hashes and names. Shared Python; proof `test_module_variants.py`, which also exercises the port's occupancy clamp and kernel properties per variant.
5. **`WARP_ENABLE_MEMPOOLS_AT_INIT`** (`feature:mempools`): with `0`, Warp allocates without pools while the port's allocation cache setting stays on. Check that the two compose: banner, `is_mempool_enabled`, an allocation loop, `test_mempool.py` and `test_hip_alloc_cache.py` with the variable set to `0`.
6. **Launch extents** (`feature:launch-extent-validation`; GH-1815): the 2^31 limit now covers every extent `wp.tid()` represents, and `launch_bounds_t::shape` is `uint32_t`. Re-check against the port's HIP grid cap (grid times block within 2^32-1) and the launches of 2^31+1 without `wp.tid()` (`test_launch.py`, `test_template_launch_bounds.py`, `test_large.py`).
7. **CPU block execution** (`feature:cpu-blocks`, `test:cpu-blocks`; GH-1638): experimental, off by default, host code only (Linux assembly fibers, Win32 fibers). No HIP work, but the ROCm build must not change it: the two new sources compile with ROCm's clang-cl on Windows, `test_core_library_binary.py` re-checks the TLS size, and the CPU block tests run with the ROCm library.

### B. Ahead-of-time library kernels (`warp.so` / `warp.dll`)

1. **Segmented sort offsets** (`feature:segment-offset-validation`, `feature:cub-to-hipcub`; GH-1870). `make_validated_segment_offsets()` (`sort.cu:486`) returns two iterators of different types, `ValidatedSegmentOffset<true>` and `<false>`. CUB takes two iterator types; hipCUB 10.2's `DeviceSegmentedRadixSort::SortPairs` has one `OffsetIteratorT` for both, so **`sort.cu` does not compile** ("no matching function for call to 'SortPairs'", confirmed by a probe). The same probe compiles when one functor type selects begin or end by a member, so do that on HIP. Proof: `test_utils.py`'s invalid-range cases, `_large_segments`, and the capture cases, on wave64 and wave32, cache on and off.
2. **Scans report failure** (`library:warp-native-aot`; GH-1894): `scan_device` returns `bool`. Both libraries' stubs and the APIC replay follow. No HIP change; the earlier lines' rule about sticky errors matters more now, because a stale HIP error would turn into a Python exception.
3. **Sparse topology** (`feature:sparse`, `feature:apic-bsr-topology`; GH-1792, GH-1801): the native functions lose their host `nnz` and event arguments, and the device BSR-from-triplets build is recorded for APIC and replayed during graph reconstruction, where its scratch allocations become graph allocations. On HIP that replay runs under the two graph workarounds (no free node, `AutoFreeOnLaunch`). Proof: 1.18's four `test_save_load_bsr_*_cuda` cases in `test_apic.py`, each graph launched at least three times, and `test_sparse.py`, on wave64 and wave32.
4. **APIC format 16** (`feature:apic`): unsigned extents and overflow checks, shared code. Load a `.wrp` written by the 1.17 wheel (format 15) once.
5. **NanoVDB** (`feature:nanovdb-volume`, `test:volume-validation`): a `Vec4d` grid builder is a new device instantiation; validation is host code. `test_volume.py` (+440), `test_volume_validation.py`.

### C. Device code

1. **Lane-mask macros** (`device:tile-wavefront-width`). 1.18 defines, at the top of `tile.h`, `WP_TILE_WARP_SIZE`, `wp_tile_lane_mask_bits_t` and `WP_TILE_LANE_MASK_{ALL,POPC,FFS,BELOW}`, and uses them where the port had `tile_mask_t`, `WP_TILE_FULL_MASK` and `tile_ffs`. Adopt upstream's names and give them HIP values there, so the port's copies and most of its `tile_reduce.h` diff disappear and later lines merge better:
   - HIP values: size 64 under `__GFX9__`, otherwise 32; `ALL` is `~0ull` or `0xFFFFFFFFull`; `POPC` is `__popcll`; `FFS` is `__ffsll`. HIP's `__shfl_*_sync` and `__ballot_sync` refuse a mask that is not 64-bit (`amd_warp_sync_functions.h:287-310`, a `static_assert`).
   - **Key the block on every HIP compile, not only the device pass.** Clang checks device function bodies in the host pass too, so a 32-bit mask there fails with "error generated when compiling for host" (probe). `__HIP_PLATFORM_AMD__` covers both passes, as the port's `sparse.cu` does today.
   - Keep the port's `WP_TILE_SYNC_MASK` as the argument of the warp functions (`__activemask()` on HIP, `WP_TILE_LANE_MASK_ALL` elsewhere): HIP's debug check wants exactly the executing lanes, and a 32-thread block fills half a wave64 wavefront. `ALL` stays the value `warp_reduce` compares with.
   - `WP_TILE_BITONIC_GROUP_MASK` (`tile_radix_sort.h:27`, 32-bit) becomes `WP_TILE_SYNC_MASK` on HIP; its group size of 32 is right on both widths because every stride is at most 16.
   - **Tile radix sort**: keep the port's 32-lane groups (`WP_TILE_RADIX_SORT_GROUP_SIZE`) for `warp_id`, `lane_id`, every "last lane" test (lines 698 to 830) and the callers' row count (lines 961, 996), and the port's group-relative ballot scan. 1.18's version follows the warp size, which on wave64 gives wrong rows with the port's callers and, if the callers were changed too, never reaches lane 63 in a 32-thread block.
   - `codegen.py`'s generated struct `warp_shuffle_down` takes `wp_tile_lane_mask_bits_t`. (Reversed in Phase 2 by `da0e84b2`: with `int`, as upstream has it, the byte-wise template is chosen on both backends; notes, porting session 3.)
   Proof: `tile/*` in release and debug mode on gfx942, gfx950, gfx1100, with 1.18's new sort sizes and `test_tile_reduce_*_single_warp` (32-thread blocks) on wave64.
2. **New `__CUDA_ARCH__` gates** (`runtime:device-compile-predicate`). Runtime-compiled kernels define `__CUDA_ARCH__`, but the library's `.cu` files and the source-include C++ example do not, and there a gate without a HIP term selects 1.18's new CPU-fiber branch. In the trial tree these lack one: `api.h:10`, `builtin.h:27` (inline attributes) and `:672` (`floordiv`), `crt.h:21`, `tile.h` (the CPU runtime include, `WP_TILE_THREAD_IDX`, `init`, `check`, `alloc`, `print`, and the four `tile_stack` functions), `tile_cholesky.h` (scratch release), `tile_fft.h`, `tile_reduce.h` (`adj_tile_sum`, `adj_tile_dot`), `tile_solve.h` (scratch and release), `texture.h`. List them with `grep -nE '^\s*#\s*(if|elif|ifdef|ifndef).*__CUDA_ARCH__' -r warp/native | grep -v HIP` and compare with the port's 1.17 list, where each remaining hit is deliberate. Keep the exact `#define` lines in `builtin.h`: `test_func_inline.py` checks them as text. Proof: the library build, and the `01_source_include` example, which compiles generated source with hipcc.
3. **Textures** (`feature:device-textures`, `feature:texture-int32-rejection`, `test:texture`, `test:texture-compiler`).
   - The mixed-width workaround (GH-1920) adds `sample_base_*` members under `#if defined(__CUDA_ARCH__)`. Under hipRTC they would be compiled and fail: the handle is an integer where HIP takes a pointer, and on gfx942 `tex1D` is unavailable (probe). Restrict the block and its use to non-HIP compiles and keep the port's `WP_TEXTURE_OBJECT` forms.
   - `texture_assert_sampleable()` (`texture.h:956`) calls `__trap()`, which no ROCm 10.2 HIP header declares. `texture.h` is in every kernel, so **every hipRTC compile fails until it has the HIP form** (`__builtin_trap()` behind the HIP predicate, as `slice_assert_step_nonzero` has).
   - Its `printf` is now in every kernel that samples a texture. The port found in an earlier line that `printf` expands to much code on AMD GPUs; compare code size and sampling time with the 1.17 wheel and keep the check out of line on HIP if it costs.
   - Sampling a 32-bit integer texture now traps on GPUs. Follow upstream on HIP, on the hardware and the software sampler. `test_texture_uint32_storage_round_trip` reads `cuda_array`, which devices without texture hardware refuse, so that part needs the port's existing hardware guard.
   - HIP always produces a code object, so `test_texture_compiler.py`'s PTX configurations compile the same thing as its CUBIN ones; they must pass, not skip.
4. **`@wp.func(inline=)`** (`feature:func-inline-hint`, `test:func-inline`; GH-1849): plain Clang attributes under hipRTC. `inline=False` makes a real call, which the port has not shipped in release-mode kernels so far: run it with tiles and shared memory inside the called function. The two tests that compile PTX for `sm_80` cannot run on an AMD GPU; they skip with the reason the port already uses ("Compiling for an AMD GPU requires the target device"), and the same two facts are checked once with `llvm-objdump` on the `.hsaco`.
5. **BVH and mesh queries** (`feature:bvh-mesh-hashgrid`, `feature:external-build-options`; GH-1840, GH-1843, GH-1864): a flat loop replaces the re-pushed leaf node, loads go through `__ldg` (a plain load in HIP), and the stack index is flattened over a multidimensional block. The gates already carry the HIP term. The port's GH-2181 stack fix in `tile_bvh.h` and `tile_mesh.h` is still needed (upstream fixed it in 1.20) and merged cleanly, because 1.18 changed only the CPU halves. Compare query timings with the 1.17 wheel; the loop that DFA jump threading used to break has a new shape.
6. **Cholesky and matmul adjoint barriers** (`feature:libmathdx-replacement`): `scalar_cholesky_impl` gains a barrier per column (`tile_cholesky.h:96`) and `adj_tile_matmul_acc` one before its scaling loop. Upstream adds them for CPU fibers; on CUDA they run only without libmathdx, on HIP always. The Cholesky one also orders a read before thread 0 overwrites the same element in the in-place case, so keep both and record the cost (tile Cholesky benchmark against the 1.17 wheel).
7. **Component atomics and deterministic backward** (`feature:composite-slot-atomics`, `feature:deterministic-mode`; GH-1451): new templates over existing atomics, and slot scatters with two changed macros in `deterministic.h`. `test_composite_component_adjoint.py`, `test_deterministic_backward.py` (+513).
8. **cuBLASDx alignment, NVRTC `-Ofast-compile` change, CUDA 13.4 defaults**: CUDA only; `wp_cuda_compile_dot`'s new arguments reach the stub used without libmathdx.

### D. New Python modules

`warp.geometry` (`feature:geometry-module`, `test:geometry-module`): Delaunay edge flipping, sparse marching cubes, swept volumes, isosurfaces. All are Warp kernels plus sorts, scans and hash grids, with no native code. `delaunay_edge_flip` runs a parallel independent set, so its races are checked on every width; its captured cases need conditional nodes and skip on HIP by the 1.14 ruling. `warp.jax_experimental`, `config.verbose`, `config.quiet` and `HashGridQueryH/D` are gone (grep the port's tests and docs for them).

### E. Tests and workflows

New files: `cuda/test_texture_compiler.py`, `geometry/{test_delaunay,test_sparse_marching_cubes,test_swept_volume,test_volume_validation}.py`, `test_{cpu_block_codegen,cpu_block_dim,func_inline,module_variants,render_opengl}.py`, `tile/{test_tile_block_dim_mismatch,test_tile_construction,test_tile_print}.py`, and auxiliary modules. Removed: `tile/test_tile_mathdx.py` (its cases moved). Heavily changed: `test_composite_component_adjoint.py`, `test_apic.py` (+715), `interop/test_jax.py`, `tile/test_tile_matmul.py` (+676), `tile/test_tile.py`, `deterministic/test_deterministic_backward.py`, `tile/test_tile_reduce.py` (+473), `geometry/test_volume.py`, `test_builtins_resolution.py`, `test_utils.py` (+331). Every skip, shrink or tolerance change is re-derived: the upstream 1.18 test runs unchanged first. The NVRTC log case in `test_tile_reduce.py` skips by itself on HIP, where `get_cuda_supported_archs()` is empty (`wp_nvrtc_supported_arch_count()` returns 0).

Workflows (`packaging:release-tag-workflows`): in the trial tree the only `tags:` trigger is `draft-release.yml`, guarded to `NVIDIA/warp`; no push filter matches `release/1.18.0.amd0`. Re-verify at the head.

## Validation plan

The 1.17 bar. Every run is of one fork commit, recorded with its sha. Gates: `wave64`, `wave32`, `windows`, all required, none waived. Linux wave64 and wave32 first; Windows gfx1151 last, only after both Linux gates pass at the same head and when the laptop's GPU is free.

| Platform | Role | Must show |
|---|---|---|
| linux-gfx942 (MI300X, 64 KiB) | wave64 | full suite; two-GPU session (warp-1.17's file list); every tile file in release and debug mode; sorts in capture and BSR topology with the allocation cache on and off; the software texture sampler |
| linux-gfx950 (MI355X, 160 KiB) | wave64 | release build, full suite from the installed wheel, debug-mode tiles |
| linux-gfx90a (MI250) | wave64, extra | full suite when a host is free; hardware 1D/2D textures |
| linux-gfx1100 (W7800) | wave32 | full suite from the wheel, hardware textures, two-GPU session |
| linux-gfx1201 (RX 9070 XT, 16 GiB) | wave32 | full suite at `--maxjobs 4`, two-GPU session, GL interop under GLX |
| windows-gfx1151 (APU) | windows, wave32 | build from the documented command, wheel with the import libraries, suite within the APU's limits, `windows_import_library_smoke`, the C++ examples; last |
| gfx1250 (shared host, down for maintenance since 2026-12-17) | extra evidence | one run at the final head, default and strict mode (Q1) |
| NVIDIA V100 (Slurm) | CUDA no-regression | the fork's own CUDA 12.9 build with libmathdx: every tile test plus each test file this line adds or changes in shared code, bounded `srun` |
| mi355 host, nvcc 12.8 | CUDA compile | `python build_lib.py --cuda-path /usr/local/cuda --no-use-libmathdx` at every head touching native or build files, plus `cuda_pp.sh` against `release-1.18`; once at the final head also with CUDA 13.4, 1.18's new default toolkit |

Fix rounds before review: the touched files on gfx942 (64 KiB) and one wave32 device, and any added or changed test on the V100 with libmathdx.

Wheel gate: each gate platform validates by installing the exact wheel file that will be uploaded (sha256 recorded), from outside the tree, with a fresh kernel cache. A head move after wheel validation means rebuilding and revalidating; a published wheel is never replaced.

Content gates at every round: `jargon.py --port warp-1.18`, `prose.py` on bodies, `audit-commits`, integrity (`git -C projects/warp-1.18/src status --porcelain`), no `v*` tag can trigger a workflow. Move `owed` surface entries to `covered` with evidence as each phase lands, before the review PR.

### For validators (carried from warp-1.17; read before running the suite)

- **Known intermittents under suite load; rerun each alone (3 times) before calling a failure:** `TestUtils.test_radix_sort_pairs_*bit_range*` (gfx942, also gfx1201); the ROCm/rocm-systems#16355 pool-off copies `TestAsync.test_copy_*_DstPoolOff_*` (gfx942, gfx950); `TestArray.test_array_runtime_zero_step_cuda_*` (its subprocess has a 120 s limit); `TestDevices.test_devices_can_access_self_cuda_1` (two GPUs); `test_tape_copy_adjoint_stream_cuda_0` (seen once, gfx1250). 1.18 changes the segmented sort, not the radix sort behind the first one.
- **linux-gfx942:** the tile command with both GPUs visible stalls (copy engine); run it with `HSA_ENABLE_SDMA=0` or one GPU at a time, and stop any run whose log has not grown for two minutes. The released 1.16.1 wheel does the same.
- **linux-gfx1201:** 16 GiB cards, `--maxjobs 4`; rerun any out-of-memory failure alone.
- Debug mode with two GPUs visible can hang in module load (deferral `hip-debug-module-load-hang-multi-gpu`): one GPU for debug runs.
- Force `check_p2p()` (`warp._src.utils.check_p2p = lambda: True`) for two-GPU sessions on hosts without IOMMU entries in sysfs.
- Install `usd-core`, or 27 mesh query tests skip; 1.18's geometry examples need it too, and one fem example needs `nlopt`.
- One full suite at a time per installed package: `test_module_aot.py` writes into the package directory.
- The test runner stops after one hour. `ulimit -c 0`; pin devices; confirm that no worker survives a stopped run.
- New in 1.18: `test_texture_sample_rejects_32bit_int` traps the GPU on purpose, six times, in subprocesses with a 120 s limit. Expect its `Warp CUDA error` lines.
- gfx1250, default mode: the translator fails on `s_set_pc_i64` (deferral `rocm-gfx1250-a0-translator-failures`). 1.18's `inline=False` functions and any O0 kernel keep real calls, so more kernels may hit it; strict mode is the check.
- Windows laptop: read new tests for repeat loops and large allocations first; hold `test_large.py`, `test_examples.py`, `test_fill_large*` and `test_copy_large_stride*` for separate runs.

Before any failure is called a new ROCm defect, compare it with the deferrals and notes of warp-1.14 to 1.17.

## Risk list

1. **The tile radix sort on wave64** after a merge that looks resolved (C.1). It compiles and returns wrong order; only `test_tile_sort.py` on a wave64 device shows it.
2. **A missed HIP term in a new gate** (C.2): the library or the source-include example silently takes the CPU-fiber branch.
3. **Nothing compiles at first**: `warp.config.verbose`, `__trap`, the texture helpers, the 32-bit masks and the segmented-sort iterators each stop the build or every kernel. They hide everything behind them, so Phase 0 fixes all five before judging any test.
4. **APIC replay of BSR topology** under the graph relaunch workarounds (B.3).
5. **Real function calls in release-mode kernels** (C.4) with shared memory, and on gfx1250's translator.
6. **Performance**: the Cholesky barrier, the texture check's `printf`, the new BVH loop.
7. **Windows**: `warp.lib` packaging, fibers compiled by clang-cl, and the per-ROCm-minor `hiprtc` DLL binding as before.
8. **CUDA regressions in shared headers**: `tile.h`, `tile_reduce.h` and `tile_radix_sort.h` conflict in 52 regions; the preprocessed-unit comparison must show no CUDA difference that is not intended.

## File-by-file change list

By merge: the 19 conflicts above and the 64 re-read files. By new commits after the merge, small and separate:

| File | Change |
|---|---|
| `warp/native/api.h`, `crt.h`, `builtin.h`, `tile.h`, `tile_cholesky.h`, `tile_fft.h`, `tile_reduce.h`, `tile_solve.h` | HIP predicates (A.1, C.2) |
| `warp/native/tile.h`, `tile_reduce.h`, `tile_radix_sort.h`, `tile_scan.h`, `sparse.cu`, `warp/_src/codegen.py` | lane-mask macros with HIP values (C.1) |
| `warp/native/sort.cu` | one offset functor type on HIP (B.1) |
| `warp/native/texture.h` | mixed-width block CUDA-only, HIP trap (C.3) |
| `warp/_src/build.py`, `warp/_src/build_dll.py` | log level, `-DWP_BUILD_DLL` (A.1, A.2) |
| `warp/tests/` | HIP skips for the two PTX cases, the `cuda_array` guard, the 64 KiB guard |
| `docs/user_guide/installation.rst`, `warp/examples/cpp/README.md` | release file name, import libraries on Windows |

## Phase order

Each phase ends with a buildable tree, commits on `release/1.18.0.amd0` and the listed evidence. The nvcc compile check runs at the end of every phase that touches native or build files.

**Phase 0: carry and first build.** The two merges with the resolutions above (check `git diff release-1.18 HEAD` is empty after step 1); then A.1, A.2, B.1, C.1, C.2 and C.3's compile fixes. Proof on gfx942: `build_lib.py` succeeds; banner `Warp 1.18.0+rocm10.2.amd0` and `ROCm 10.2`; `test_version.py`, `test_devices.py`, `test_codegen.py`, `test_launch.py`, `test_tile_sort.py`, `test_tile_reduce.py`; a regression baseline against the 1.17 release wheel on the same GPU; the CPU-only suite equal to pristine `release-1.18`'s; a development wheel and its METADATA; nvcc build and `cuda_pp.sh`.

**Phase 1: runtime and library delta (wave64).** Sections A and B. Proof: `test_utils.py`, `test_sparse.py`, `test_apic*.py`, `test_graph.py`, `test_mempool.py`, `test_hip_alloc_cache.py`, `test_module_variants.py`, `test_template_launch_bounds.py`, `test_volume*.py`, cache on and off.

**Phase 2: device code and new modules (wave64, then one wave32 device).** Sections C and D. Proof: `tile/*` in release and debug mode, `geometry/*`, `cuda/test_texture*.py`, `test_func_inline.py`, `deterministic/*`, `test_composite_component_adjoint.py`, the C++ examples, the three performance comparisons.

**Phase 3: wave32 and the full set.** Full suites on gfx1100 and gfx1201, two-GPU sessions, GL interop, the V100 run. Closes the wave32 gate.

**Phase 4: Windows gfx1151.** Build, wheel with import libraries, smoke project, suite, examples.

**Phase 5: review** at the resulting head, fixes, and the revalidation they need.

**Phase 6: wheels and release.** Linux (manylinux_2_28, `--no-rocm-rpath`, RUNPATH `$ORIGIN` only, 26 targets) and Windows (22 targets, built in a neutral directory) wheels for ROCm 10.2 from the final head, following warp-1.17's "Release wheel (Linux)" and "Release wheel (Windows)"; the wheel gate; the versioning proof; release notes from 1.17's (1.18's features and their HIP status: `warp.geometry`, `inline=`, component atomics, APIC BSR capture, 32-bit integer textures rejected, import libraries on Windows); the review PR body with each file's sha256.

## Build commands

As 1.17 (TheRock wheels `rocm[devel]==10.2.*` in the job venv, root from `rocm-sdk path --root`):
```
python build_lib.py --rocm-path "$(rocm-sdk path --root)" --hip-arch gfx942 --no-rocm-rpath   # one target, development
python build_lib.py --rocm-path "$(rocm-sdk path --root)" --no-rocm-rpath                     # release: every ROCm 10.2 target, compressed
python build_lib.py --hip-arch gfx1151                                                        # Windows, ROCm auto-detected
python -m build --wheel -C--build-option=-Plinux-x86_64     # -> warp_lang-1.18.0+rocm10.2.amd0-py3-none-manylinux_2_28_x86_64.whl
python -m build --wheel -C--build-option=-Pwindows-x86_64   # -> warp_lang-1.18.0+rocm10.2.amd0-py3-none-win_amd64.whl
```
CUDA no-regression (mi355 host, nvcc 12.8): `python build_lib.py --cuda-path /usr/local/cuda --no-use-libmathdx -j 32` from a worktree at the head, plus `cuda_pp.sh release-1.18 <head>` (warp-1.14 notes, session 19 scripts).

Tests: `python -m warp.tests -s autodetect` from the installed wheel; single files with `-p <file>` or `python -m unittest warp.tests.<module>`; the CPU regression set with GPUs hidden (`HIP_VISIBLE_DEVICES=` empty) compared with a pristine `release-1.18` CPU build.

## Open questions for jeff

One question. It gates the release only, so the stage moves to `planned` and Phases 0 to 5 can start without an answer.

Q1. **Does the gfx1250 hold apply to 1.18's release, now that the host is down?** The Linux wheel ships two MI450 targets, `gfx1250` and `gfx1250-strict`. Releases 1.14 to 1.17 each waited for one run at the final commit on the shared MI450 host, in default and strict mode; each of those rulings covered its own release. The host went down for maintenance on 2026-12-17 and we have no return date. 1.17's run was the cleanest so far: four full suites finished, strict mode passed everything except the PyTorch example (the torch wheel has no strict code), and default mode failed three tests on a known ROCm translator defect. 1.18 rewrites the shared tile headers and adds functions that stay real calls, which that translator handles worst, so a 1.18 run could show something new.

- (a) The same hold: the release waits for the run. If the host is still down when everything else is finished, I bring the choice back to you then, with the results in hand.
- (b) No hold: release when all gates pass, with both gfx1250 targets built but not run on hardware. The run is done when the host returns, and a defect it finds is fixed in a patch release, because a published wheel is never replaced.
- (c) Leave the two gfx1250 targets out of the 1.18 wheel. MI450 users then stay on 1.17.

Recommendation: (a). Several phases come before the release, so waiting costs nothing today, and we have not yet shipped these targets without running them.

Planned without a question, because an earlier ruling or upstream settles it: Windows ARM64 stays out, conditional-node cases of the new modules skip, 32-bit integer textures are rejected as upstream does, `inline=` works as on CUDA, CPU blocks stay upstream's, and `tools/llvm` needs no new run.
