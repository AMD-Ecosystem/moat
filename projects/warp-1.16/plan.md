# warp-1.16 plan

## Project

- Name: `warp-1.16` (release line of NVIDIA Warp 1.16), depending on `warp-1.15`.
- Upstream: https://github.com/NVIDIA/warp, branch `release-1.16` at `d331b0a61e74` ("Prepare Warp 1.16.1 release (GH-1829)", 2026-08-22). `VERSION.md` there is **1.16.1**, CHANGELOG `[1.16.1] - 2026-08-24`; upstream's tag `v1.16.0` is `86ec8b78` (three commits earlier: `54f6d5ec` README badges, `40f11028` lazy APIC imports, `d331b0a6` version strings, the GH-1829 graph-capture memory fix in `context.py` and its test). No `v1.16.1` tag exists upstream at this writing. See Q1.
- Fork: https://github.com/AMD-Ecosystem/warp. Pristine mirror `release-1.16` (review base, written only by `mirror-branch`); port branch `release/1.16.1.amd0`, today an exact copy of `release-1.16` at `d331b0a6`.
- Delivery: `fork-release`, tag format `v{version}-amd{rev}` (jeff, 2026-12-04). `{version}` and `{rev}` come from the port branch name, so the first tag is `v1.16.1-amd0` (Q1 ruled (a)); the tag carries no ROCm version. Sign-off is an in-fork review PR `release/1.16.1.amd0` -> `release-1.16`, never merged; its body lists every release file in backticks with its sha256 on one line (`upstream.py --release-assets` requires it).
- Licence: Apache-2.0 (tier 1, recorded by jeff's ruling). `utils/licenses.py scan-nvidia warp-1.16` on the fork clone (2026-12-04): the same 4 files as 1.14 and 1.15, all licence notices, no proprietary source (`README.md` libmathdx paragraph, `licenses/cuda-LICENSE.txt`, `licenses/libmathdx-LICENSE.txt`, `licenses/nanovdb-LICENSE.txt`). The ROCm wheel drops the CUDA and libmathdx notices as before (`setup.py` is unchanged upstream between 1.15 and 1.16).
- Fork clone and Git LFS: this host has `git-lfs` 3.7.1, so the clone carried LFS's `pre-push`; moved aside to `pre-push.lfs-original`, then `protect-fork warp-1.16` installed the fork guard (1.14 recipe). 1.16 adds no LFS-tracked file and leaves `.gitattributes` unchanged.
- Sources: read in `projects/warp-1.16/src` (fork clone, local `release-1.15`, `release-1.16`, `release/1.15.0.amd0` at `2f71adb7` = tag `v1.15.0+rocm10.2.0`, `release/1.16.1.amd0`) and a scratch trial clone (`agent_space/trial-warp116`, push URL invalid, never pushed). `git diff release-1.15 release-1.16`: 353 files, +32,282/-12,915; native, build and library Python (tests, examples, docs excluded): 149 files, +12,564/-7,401. HIP facts were checked against the ROCm 10.2 SDK headers (HIP 7.17) on this host.

## Binding rulings and what 1.15 is to this line

The 1.15 port is the model, and every ruling recorded in `projects/warp-1.14/` and `projects/warp-1.15/` (plan, notes) binds this line unless 1.16 makes it inapplicable. In short:

- Development-line rulings (2026-11-10 take-up, 2026-11-11 base, `projects/warp/notes.md`): walk forward, each release builds on the previous release's port plus the upstream delta; full HIP on wave64, wave32 and Windows gfx1151; release wheels on Linux and Windows are part of the port; NVIDIA-only GPU libraries get ROCm equivalents; the documented build command must just work; no silent scope cuts; every skip, shrunk size or loosened tolerance is re-derived against the new base.
- 1.14 rulings (plan Q1-Q8 and notes): non-power-of-two GPU `tile_fft` deferred; HIP-first numeric `__CUDA_ARCH__` gates with `__CUDA_ARCH__` defined to `1` under hipRTC; matrix-core `tile_matmul`; conditional graph nodes unsupported on HIP; cuBQL HIP backports; backend auto-detection; Clang-CUDA JIT refused on HIP; safe atomic forms; software texture sampler; `toolkit_version`/`driver_version` `None` on HIP with `rocm_version`/`hip_version`; `fast_math` flags; contraction candidate G; GL interop; release-tag workflow guards; the release goal (wheels validated as the artifacts that ship).
- 1.15 rulings: Q1 carry by two merges; Q2 clusters unsupported on HIP by capability (deferred `warp-hip-gfx1250-thread-block-clusters`); Q3 mipmaps (hardware where images exist, software sampler elsewhere, Windows fallback); Q4 no HIP branch in the optional CMake build (deferred `warp-hip-cmake-build`); Q5 rocPRIM radix comparator fix carried in Warp's HIP build; Q6 gfx1250 hold before release; Q7 float keys with a bit range via the unsigned encoding; the HIP allocation cache (rulings 2026-11-30 to 2026-12-01: native cache in `warp.cu`, backend B, capture rules 1-6, `wp.config.enable_hip_alloc_cache` plus `WARP_ENABLE_HIP_ALLOC_CACHE`, total-memory release threshold).
- jeff's 2026-12-04 ruling for this line (notes, Intake): no new Warp release just because a new ROCm comes out. A release tag changes only when the source changes. When a new ROCm minor ships, each live line is validated at its released commit on that ROCm; a pass adds that ROCm's wheels to the existing release once jeff approves the files (names and sha256); a needed source fix is a real patch release (`v1.16.0-amd1`). warp-1.14 and warp-1.15 (tags `+rocm10.2.0`) are left alone for now; this line establishes the procedure.

Design rules carried as rules, not only as fixes: every `cu*_f` wrapper in the HIP section of `cuda_util.cpp` passes its HIP result through `hip_driver_result()` (no sticky last error left for the next hipCUB/rocPRIM call); no Python path keys behaviour on the int `Device.arch` of a HIP device; every new boolean `#ifdef __CUDA_ARCH__` in device code gets `|| defined(__HIP_DEVICE_COMPILE__)` where the AOT hipcc build reaches it.

## Existing AMD support

Unchanged from 1.15: `AMD-Ecosystem/warp` is AMD's own fork and authoritative; this line's base is the MOAT 1.15 port (`release/1.15.0.amd0`, released as `v1.15.0+rocm10.2.0`). AMD's 1.13 branch and `amd-integration-halo` stay reference material only (2026-11-11 base ruling). NVIDIA takes no AMD support and links no platform forks, so the release line itself is the vehicle; no upstream PR. Port versus rewrite as in 1.14/1.15: correctness-first on upstream's no-libmathdx GPU paths, plus the matrix-core `tile_matmul` path 1.14 added; no AMD-native rewrite is planned in this line.

## Build classification

Unchanged: `python-build-nvrtc` (custom Python build driver `build_lib.py` -> `warp/_src/build_dll.py`, runtime-compiled kernels through NVRTC/hipRTC, dynamically loaded driver API). `ext_type` is already recorded as `python-build-nvrtc`. Evidence: `build_lib.py:493-540` (source lists; 1.16 adds `native/volume_builder.cpp`), `warp/_src/build_dll.py` (nvcc or hipcc per backend), `warp/native/warp.cu` (NVRTC/hipRTC compile), `pyproject.toml` (`version = { file = ["VERSION.md"] }`, `setup.py` packages prebuilt binaries).

The optional CMake build (`CMakeLists.txt`) gains only `volume_builder.cpp` in 1.16; it stays CUDA/CPU only and the 1.15 Q4 (b) configure-time stop on ROCm-only hosts carries by merge. New upstream `tools/llvm/` (a Conan recipe that builds the LLVM/Clang SDK `warp-clang` links for the CPU JIT, with a `test_package` CMake smoke test and the `workflow_dispatch`-only `build-llvm-sdk.yml`) is not part of `build_lib.py` and has no GPU code; see Q7.

## Port strategy

Unchanged (compat header `hip_compat.h` plus shim headers under `warp/native/hip/`, HIP backend in the Python build driver and in the runtime compiler, per-site guards only where semantics differ). The 1.15 port arrives by merge (next section) and the 1.16 delta is ported on top with the same design.

## How the 1.15 port is carried onto 1.16

As 1.15 carried 1.14 (1.15 Q1 ruling (a)): two merges, no rebase, no cherry-pick. On `release/1.16.1.amd0`:

1. `git merge -s ours release-1.15`, message saying upstream's `release-1.15` is superseded by `release-1.16`. The tree stays byte-identical to `release-1.16` (trial: `git diff release-1.16 HEAD` empty); it only records `release-1.15` as an ancestor.
2. `git merge release/1.15.0.amd0` at the released head `2f71adb7`. With step 1 the merge base is `release-1.15` (`ffa038b1`), so git applies exactly the 1.15 port delta (`release-1.15..release/1.15.0.amd0`: 174 commits, 55 first-parent, which include the 1.14 port and its merges; 140 files, +7,386/-672) and nothing else.

Why step 1 is safe: `release-1.15` and `release-1.16` fork at `5bf4bafe`. `release-1.15` has 27 commits not on `release-1.16`; `git log --cherry-mark --left-only release-1.15...release-1.16` marks 17 as `=`. The other 10 are version strings and changelog edits (`70b79127`, `cd54c3c6`, `f560dfd9`, `d14eeabd`, `22b1958c`, `ffa038b1`, `9c214072`, `8c7a5f69`) and two whose equivalents are on 1.16 under other ids with different patches (`d3e3e883` "Remove USD body transform update" = `d76f3fa1`; `09378f90` "Deprecate legacy Marching Cubes state" = `ced43005`). None carries code 1.16 lacks. Without step 1 the trial produced 27 conflicting files; with it, 9.

Later 1.15 commits (a 1.15 patch release or sync round, which per the 2026-12-04 ruling happens only for a source fix) arrive as further `git merge release/1.15.0.amd0`; if 1.15 absorbs a newer upstream `release-1.15` tip, first repeat step 1 for that tip after checking with `--cherry-mark` that 1.16 already has its non-version commits (a fix 1.16 lacks is a question for jeff).

Merge commits are upstream-visible fork history: titles at most 72 characters (`[ROCm] Merge the 1.15 HIP port into 1.16` for step 2), a body listing each conflicted file and its resolution, the AI-assistance disclosure, a Test Plan. `jargon.py --port warp-1.16` scans `release-1.16..release/1.16.1.amd0`, which after step 1 includes upstream's 27 `release-1.15` commits and, through the 1.15 merge, the 1.14 ones; upstream wording flagged there is upstream's (record it), our own messages must be clean.

### Trial merge result (with step 1): 9 conflicting files

| File | Nature | Resolution |
|---|---|---|
| `VERSION.md`, `warp/config.py`, `warp/native/version.h` | version string: 1.16 `1.16.1` vs port `1.15.0+rocm10.2.0` | upstream's string, no ROCm label (versioning section; the exact string per Q1) |
| `warp/native/nanovdb/GridHandle.h`, `NodeManager.h`, `util/cuda/Util.h` | delete/modify: 1.16 deleted these (with 12 other NanoVDB headers: `tools/cuda/PointsToGrid.cuh`, `cuda/DeviceBuffer.h`, ...; `ed6cd7e2` replaced NanoVDB's CUDA builder with Warp's own capturable builder), the port had widened `#if defined(__CUDACC__)` to `|| defined(__HIP__)` | take the deletion; confirm nothing 1.16 keeps includes them (the port's edits to `NanoVDB.h`, `PNanoVDB.h`, `math/Math.h` merged cleanly and stay) |
| `warp/tests/cuda/test_cluster_dim.py` | 1.16 turned comments into docstrings in two tests; the port replaced `device.arch >= 90` with `device.is_cluster_launch_supported` and added an sm_80/sm_90 NVRTC skip | 1.16's docstrings with the port's capability test and skip |
| `warp/tests/cuda/test_streams.py` | adjacent registrations: 1.16 `test_stream_is_blocking`; port `test_readback_during_capture`, `test_legacy_stream_wait_during_capture` | keep all three |
| `warp/tests/test_graph.py` | 1.16 docstring for `test_graph_fill_drives_capture_while`; the port's conditional-graph skip | docstring plus the port's skip |

Files both sides changed that merged cleanly and must be re-read for semantic drift (a port skip or filter written against a 1.15 test that 1.16 rewrote): `aot/test_module_aot.py`, `cuda/test_texture.py`, `fem/test_fem_integrate.py`, `test_allocator.py`, `test_array.py`, `test_atomic_cas.py`, `test_fixedarray.py`, `test_grad.py`, `test_logger.py`, `test_snippet.py`, `test_utils.py`, `tile/test_tile_matmul.py`, `tile/test_tile_reduce.py`, `tile/test_tile_shared_memory.py`, `tile/test_tile_view.py`, `unittest_suites.py`, `unittest_utils.py`. 1.16 split `tile/test_tile_load.py` (-556 lines) into `test_tile_load_{assign,extract,indexed,vectorized}.py`; any port skip on a moved test must move with it. Native files both changed and merged cleanly: `warp.cu`, `cuda_util.cpp/.h`, `sort.cu`, `sparse.cu`, `tile.h`, `tile_solve.h`, `bvh.h`, `crt.h`, `apic_internal.h`; each is re-read (section below).

## ROCm-independent versioning (new in this line)

Goal (jeff, 2026-12-04): no ROCm version in the source or the tag; the wheel says which ROCm it was built for. Today (1.15) the source carries `1.15.0+rocm10.2.0` in `VERSION.md`, `warp/config.py:138` and `warp/native/version.h`, and `setup.py`'s `get_rocm_requirement()` refuses a build whose `.rocm` marker names a ROCm other than the one in `VERSION.md`.

Planned change (porter, Phase 0):
1. `VERSION.md`, `warp/config.py` (`version`), `warp/native/version.h` (`WP_VERSION_STRING`) carry upstream's string unchanged (the merge resolution above). `wp_init`'s fatal version check (`context.py:5768, 7572`) compares those, so it is untouched.
2. `setup.py`: `get_rocm_requirement(marker)` keeps reading the ROCm `major.minor` from the build's `.rocm` marker (written by `build_dll.py:1065-1075` from `<rocm>/.info/version`), drops the `VERSION.md` comparison, and refuses instead when `VERSION.md` already carries a local label (a stale source would otherwise give `1.16.0+rocm10.2+rocm10.2`). It returns both the requirement `rocm>=X.Y,<X.(Y+1)` and the local label. `BinaryDistribution.parse_config_files` (where 1.15 already appends the requirement and drops the NVIDIA classifiers) sets `self.metadata.version` to `<VERSION.md>+rocm<X.Y>` (exact shape and the patch revision per Q2), so the wheel file name and `Requires-Dist` both come from the marker. A CUDA or CPU wheel (no marker) keeps upstream's version exactly.
3. Runtime reporting: `runtime.rocm_version` already comes from the marker (`context.py:5758-5763`) and the banner already prints `ROCm X.Y, HIP runtime A.B`; the loader's install hint already pins `rocm==X.Y.*` from the marker (`context.py:8008-8010`). What `wp.config.version` / `warp.__version__` say is Q3.
4. Docs: the port's install paragraph in `docs/user_guide/installation.rst` names the tag `v1.16.0-amd0`, says each wheel's local label names its ROCm, and that later ROCm minors add wheels to the same release.
5. Tests: `test_version.py` passes unchanged against the unlabelled source; add a small `setup.py`-level check (or a test under `warp/tests` that runs `get_rocm_requirement` on a temporary marker) for: marker `10.2` -> label `+rocm10.2` and `rocm>=10.2,<10.3`; marker `10.10` -> `rocm>=10.10,<10.11`; missing version line -> clear error; labelled `VERSION.md` -> clear error.
6. Per-ROCm builds: the Linux `warp.so` imports only `libamdhip64.so.7` and `libhiprtc.so.7`, but the Windows `warp.dll` imports `hiprtc0717.dll` by name (ROCm 10.2's HIP 7.17), so each ROCm minor needs its own Windows build, and in practice its own Linux build too (the `rocm` pin and the label come from the build). Two wheels of one release differ only in the label (`...+rocm10.2-...whl`, `...+rocm10.3-...whl`); PEP 440 orders `rocm10.3` above `rocm10.2`.

Proof (Phase 6): `unzip -p <wheel> '*/METADATA' | grep -E '^(Version|Requires-Dist: rocm)'` shows the label and the pin; `python -c "import warp; warp.init()"` from the installed wheel prints the banner with `ROCm 10.2`; `git grep -n rocm10 -- VERSION.md warp/config.py warp/native/version.h` is empty at the head.

How a later ROCm minor is recorded against an already-released commit (validation at the released sha on the new ROCm, approval of the added files) is a procedure question for jeff and the tooling, Q5.

## What upstream changed in 1.15..1.16 that needs porter work

Line numbers are on `release-1.16`. Each item names its `surface.json` id.

### A. Host runtime (`warp.cu`, `cuda_util.cpp`, `context.py`)

1. **CUDA profiler control** (`feature:cuda-profiler-control`, new `test_cuda_profiler.py`). `wp.cuda_profiler_start/stop()` and `wp.ScopedCudaProfiler` call `wp_cuda_profiler_start/stop` (`warp.cu`), which call new driver-style wrappers `cuProfilerStart_f`/`cuProfilerStop_f` (`cuda_util.cpp`, resolved through `get_driver_entry_point`). HIP 7.17 declares `hipProfilerStart()`/`hipProfilerStop()` (`hip_runtime_api.h:7941, 7949`), marked deprecated in favour of rocTX. Handling is Q4. Whatever is chosen, the HIP wrappers go through `hip_driver_result()`.
2. **`wp_cuda_stream_is_blocking`** (`feature:streams-events`): `cudaStreamGetFlags` / `cudaStreamNonBlocking` -> `hipStreamGetFlags` / `hipStreamNonBlocking`. The 1.15 port already has a static helper doing the same at `warp.cu:523` (used by its capture-event workaround); keep both or have the helper call the export, no behaviour change.
3. **Graph allocations freed during conditional-body capture** (`feature:graph-capture`, `feature:mempools`): `wp_free_device_async` now also requires `capture_id == get_capture_id(stream)` before adding a free node, and `wp_cuda_graph_end_capture` defers the free of graph allocations whose user reference is gone. The trigger (conditional body capture) cannot happen on HIP, but both functions are where the 1.15 HIP allocation cache routes cached blocks; re-read the merged functions so a cached block never reaches `deferred_free`/`hipFreeAsync` and a captured allocation never reaches the cache (capture rules 1-6), and run `test_hip_alloc_cache.py`, `test_mempool.py`, `test_graph.py`.
4. **Backward shared-memory accounting** (`runtime:nvrtc-to-hiprtc`, `test:64k-shared-memory`): `context.py` now records `get_total_required_shared_backward()` instead of forward x 2 (`_cuda_kernel_backward_smem_bytes`). Re-check the port's 64 KiB capability helpers (`shared_memory_fits`, `skip_if_shared_memory_exceeded` in `unittest_utils.py`) and the five over-64-KiB tile skips against the new numbers on a real 64 KiB device; re-derive each skip, do not carry it.
5. **APIC** (`feature:apic`): `apic.cpp` +735, `apic.cu` +123, new `apic_internal.h`/`apic_types.h` fields, utility-algorithm capture (`array_sum`, `array_inner`, new `test_apic_utility_algorithms.py`), live CPU capture of `HashGrid.build`/`Bvh.refit`/`Bvh.rebuild`. `apic.cu`'s new calls are runtime API already mapped (`cudaMemcpy`); conditional replay stays refused on HIP. `test_apic.py` grows by about 1,200 lines.
6. **JAX FFI** (`feature:python-device-plumbing`, `test:interop`): CPU dispatch and `block_dim` for `jax_kernel`/`jax_callable` (`jax/ffi.py` +342). Run `test_jax.py` where a ROCm JAX is installed, as 1.15 did; no HIP-specific code expected.
7. Windows: `build.py` adds the long-path prefix to custom kernel-cache paths (`_add_long_path_prefix`); `build_dll.py` adds `ntdll.lib` to the CUDA static link only. Re-check the HIP Windows link against the strict undefined-symbol check and run the kernel-cache tests on gfx1151.

### B. Ahead-of-time library kernels (`warp.so`)

1. **Capturable NanoVDB rebuild** (`feature:nanovdb-volume`, `feature:cub-to-hipcub`, `test:geometry-bvh-volume`): `volume_builder.cu` rewritten (+1,475/-) and `volume_builder.cpp` new (added to `build_lib.py`); NanoVDB's CUDA `PointsToGrid` removed. Device code uses `atomicOr` on `unsigned long long`, `atomicMin/Max` on `int`, `atomicAdd(uint32)` (safe forms), raw `<<<>>>` launches of 1-D grids (`rebuild_num_blocks`), and hipCUB `DeviceRadixSort::SortKeys` on `uint64_t` over bits 0..64 (full width, not the rocPRIM end-bit defect), `DeviceRunLengthEncode::Encode`, `DeviceScan::ExclusiveSum` including `uint32_t` in / `uint64_t` out. The rebuild is meant to be graph-capturable: its temporaries come from `temp_buffer.h` inside a capture, where the HIP allocation cache bypasses to `hipMallocAsync` (capture rule 1), and rocPRIM synchronizes only in debug mode. Check: compiles under hipcc for every target; `test_volume_write.py` (+1,239 lines) and `test_volume.py`, including their capture cases, on wave64 and wave32; raw launches checked for HIP's 2^32-1 threads-per-dimension limit at the largest test sizes, with the launch result checked (stale-error rule).
2. **`volume_builder.h`** (`runtime:device-compile-predicate`): `rebuild_find_lowest_on`/`rebuild_find_highest_on` (`:245-275`) use `__ffsll`/`__clzll` under `#if defined(__CUDA_ARCH__)`, a bit loop otherwise. The hipcc device pass defines no `__CUDA_ARCH__`, so it takes the loop: correct, slower. Widen to `|| defined(__HIP_DEVICE_COMPILE__)` (port rule); HIP has both intrinsics.
3. **Grouped hash grids** (`feature:bvh-mesh-hashgrid`): `hashgrid.cu` new `compute_point_keys` with groups and `extract_cells_from_keys`; plain 1-D kernels and the existing sort. `test_hash_grid.py` (+533), `test_grouped_bvh.py`.
4. **`sort.cu`** (`feature:radix-sort-bit-range`): new `radix_sort_reserve_u64` with a bit range; the 1.15 Q5 comparator specializations cover `uint64_t` keys; confirm the reserve sizing matches the sort it serves.
5. **`reduce.cu`/`reduce.cpp`** (+68/+76): APIC hooks for `array_sum`/`array_inner`; no new device intrinsics.
6. **`sparse.cu`**: APIC transpose capture span change only (`apic_capture_bsr_transpose_device`), no device change.
7. `bvh.cpp` (+31), `volume.cpp` (+670, host side of rebuildable volumes), `hashgrid.cpp`, `clang.cpp` (+223, CPU JIT): CPU code, rebuild only. `mathdx.cpp`: CUDA only (`WP_ENABLE_MATHDX=0` on HIP).

### C. Device code in runtime-compiled kernels

1. **`tile.h`** (`device:tile-wavefront-width`, `feature:tile-slicing-strided-matmul`): NumPy-style tile slicing, negative-index checks, `tile_slice_indexed` and its adjoint (atomic adds through `tile_adj_atomic_add_value`, safe forms), `tile_assign` restaged through registers. No new warp intrinsics or masks (`grep -nE '__shfl|__ballot|0xFFFFFFFF' warp/native/tile.h` shows only the port's existing sites). `test_tile_view.py` (+853), the four new `test_tile_load_*.py`, `test_tile_load.py`.
2. **`tile_solve.h`**: the adjoint of `tile_lower_solve` is now implemented with a static `__shared__ T W[n * nrhs]` under `#if defined(__CUDA_ARCH__)` (true under hipRTC's sentinel) and the scalar back-substitution when `WP_ENABLE_MATHDX == 0` (always on HIP). Shared scratch grows with `n * nrhs`; `test_tile_solve.py` (+284) and `test_tile_solve_no_mathdx.py` (+217 lines, the path HIP takes) on a 64 KiB device and on both wave widths.
3. **Strided `tile_matmul` operands** (`feature:matrix-core-tile-matmul`): `build_lto_dot` gains `lda/ldb/ldc` (cuBLASDx LTO only, `warp.cu` `wp_cuda_compile_dot`), so on CUDA a strided tile view goes to libmathdx with explicit leading dimensions. On HIP there is no LTO; the port's MFMA/WMMA path (`tile_matmul_mma.h`) and the scalar path take operands through their tile layouts. New `test_tile_matmul_strides.py` (167 lines) proves whether the port's matrix-core path honours non-dense layouts; if it assumes dense operands, it must fall back to the scalar path for a strided layout (decided by the layout type at compile time).
4. **`crt.h`**: declares `exp2f`, `exp2`, `ldexpf`, `ldexp` for the CPU/NVRTC path; check hipRTC kernels that use them compile (the port's `crt.h` HIP block) with `test_math.py`.
5. **`codegen.py`** (+1,101): instancing, references, grad debug, struct changes; no new arch gates or emitted intrinsics found. Covered by `test_codegen.py` (+417), `test_codegen_instancing.py`, `test_ref.py`, `test_grad_debug.py`.

Headers upstream did not change: `tile_reduce.h`, `tile_radix_sort.h`, `tile_scan.h`, `tile_matmul.h`, `tile_cholesky.h`, `tile_fft.h`, `tile_bvh.h`, `tile_mesh.h`, `deterministic.h`, `texture.h`, `mesh.h`, `builtin.h`, `cuda_crt.h`. No new numeric `__CUDA_ARCH__` gate, cooperative groups, inline PTX, `__nv_*` or 16-bit atomic in 1.16's native code.

### D. libmathdx, NVRTC and build

`deps/libmathdx-deps.packman.xml` adds a comment only; HIP keeps `WP_ENABLE_MATHDX=0`. `build_lib.py`: `volume_builder.cpp` added, packman `PM_PYTHON_EXT` default order (no HIP effect). `pyproject.toml`: usd-core markers, ruff and coverage settings, testpypi index removed (no HIP effect). `.github/workflows`: `ci.yml` grows by 256 lines (new jobs including tag-conditioned steps) and `build-llvm-sdk.yml` is new and `workflow_dispatch`-only; the port's release-tag guards carry by merge and the porter re-verifies every workflow on `release-1.16` (`packaging:release-tag-workflows`; proof `grep -n -A3 "tags:" .github/workflows/*.yml` plus a read of `ci.yml`'s new `startsWith(github.ref, 'refs/tags/')` conditions).

### E. Tests

New files: `test_cuda_profiler.py`, `test_apic_utility_algorithms.py`, `tile/test_tile_load_{assign,extract,indexed,vectorized}.py`, `tile/test_tile_matmul_strides.py`, `deterministic/aux_test_deterministic_cache_mode_switch.py`, `interop/aux_test_jax_cpu_ffi.py`. Heavily changed: `tile/test_tile_solve_no_mathdx.py` (+217), `geometry/test_volume_write.py` (+1,239), `test_apic.py`, `interop/test_jax.py`, `tile/test_tile_view.py`, `geometry/test_hash_grid.py`, `test_codegen.py`, `test_grad_debug.py`, `tile/test_tile_solve.py`, `fem/test_fem_multi_env.py`, `fem/test_fem_geometry.py`, `test_conditional.py`, `cuda/test_conditional_captures.py` (conditional cases skip on HIP by the 1.14 ruling), `test_large.py` (respect the APU's memory on Windows).

Every skip, shrink or tolerance change in this line is re-derived: the upstream 1.16 test runs unchanged first, and only a measured, explained failure justifies a change.

## Validation plan

The 1.15 bar, unchanged. Every run is of one fork commit, recorded with its sha. Gates (`config/arches.toml`): `wave64`, `wave32`, `windows`, all required, none waived.

| Platform | Role | Must show |
|---|---|---|
| linux-gfx950 (MI355X, 160 KiB LDS) | wave64 | release build and wheel, full default suite from the installed wheel, tile tests in debug mode |
| linux-gfx942 (MI300X, 64 KiB) | wave64, the 64 KiB device | full suite; two-GPU session (multigpu, peer, ipc, mempool, capture on ordinal 1, `test_hip_alloc_cache.py`); every tile file incl. `test_tile_matmul*.py` and `test_tile_solve*.py` |
| linux-gfx90a (MI250X, 64 KiB) | wave64 | full suite; texture hardware 1D/2D with software 3D |
| linux-gfx1100 (W7800, wave32) | wave32 | full suite from the wheel; WMMA with the strided-matmul tests |
| linux-gfx1201 (R9700, wave32) | wave32 | full suite; GL interop under GLX |
| windows-gfx1151 (APU, wave32) | windows, wave32 | Windows build from the documented command, Windows wheel, full suite within the APU's limits; last, after both Linux gates pass at the same head |
| NVIDIA V100 (Slurm) | CUDA no-regression with libmathdx | every test file this line adds or changes, against the fork's CUDA build with libmathdx (or upstream's `warp-lang==1.16.x` wheel with the fork's test file copied over), bounded `srun` |
| mi355 host nvcc 12.8 | CUDA compile | `python build_lib.py --cuda-path /usr/local/cuda --no-use-libmathdx` at every head touching native or build files, plus the preprocessed-unit comparison (`cuda_pp.sh`) against `release-1.16` |
| gfx1250 (shared mi450 host, when free) | extra evidence | one run at the final head, strict mode included (whether 1.16's release waits for it is Q6) |
| gfx908 (MI100, Slurm) | extra evidence, not a gate | bounded `srun`: tile tests and the full suite |

Fix rounds: before review, the touched files on gfx950, the tile tests on a real 64 KiB device, the same on one wave32 device, and any added or changed test on the V100 with libmathdx (1.14 and 1.15 each shipped a regression only one of those showed).

Wheel gate: each gate platform validates by installing the exact wheel file that will be uploaded (sha256 recorded), from outside the tree, with a fresh kernel cache; the wheels are built from the final approved commit; a head move after wheel validation means rebuilding and revalidating; a published wheel is never replaced.

Content gates at every round: `jargon.py --port warp-1.16`, `prose.py` on bodies, `audit-commits`, integrity (`git -C projects/warp-1.16/src status --porcelain`), no `v*` tag can trigger a workflow, and the release notes draft updated.

Known environment failures carried from 1.15 (not evidence about the port): `test_async` pool-off copy failures under load on gfx942/gfx950 (ROCm/rocm-systems#16355; rerun alone, record both); the debug-mode two-GPU module-load hang (deferred `hip-debug-module-load-hang-multi-gpu`); first-launch failures on the Windows APU.

## Risk list

1. **A clean merge that is semantically wrong**: `wp_free_device_async` and `wp_cuda_graph_end_capture` changed where the HIP allocation cache routes blocks (A.3); backward shared-memory accounting changed under the port's 64 KiB helpers (A.4); 1.16's split of `test_tile_load.py` can strand a port skip.
2. **The capturable volume rebuild on HIP** (B.1): new hipCUB surfaces (heterogeneous `ExclusiveSum`, `RunLengthEncode` on `uint64_t` keys) used inside graph capture with temporaries from `hipMallocAsync`, which HIP refuses while a blocking stream is captured (deferred `hip-mallocasync-refused-during-blocking-stream-capture`).
3. **Strided `tile_matmul` operands on the matrix-core path** (C.3): a dense-layout assumption in `tile_matmul_mma.h` would give wrong results only for the new strided views.
4. **Shared-memory growth** in the `tile_lower_solve` adjoint (C.2) on 64 KiB devices.
5. **Versioning**: `setuptools` must take the stamped version for the wheel name and metadata alike, the CUDA/CPU wheel must keep upstream's version, and the runtime's reported version must not break the native version check (Q2, Q3).
6. **Windows per-ROCm builds**: `hiprtc0717.dll` binds the Windows wheel to ROCm 10.2's HIP; a later ROCm minor needs a fresh Windows build and wheel.
7. **Profiler API on HIP** (A.1): `hipProfilerStart` is deprecated and may not delimit a `rocprofv3` capture.

## Phase order

Each phase ends with a buildable tree, commits on `release/1.16.1.amd0` and the listed evidence. Linux wave64 first, then wave32, then Windows. The nvcc compile check runs at the end of every phase that touches native or build files.

**Phase 0: carry and versioning.** `git merge -s ours release-1.15` (check `git diff release-1.16 HEAD` is empty), `git merge release/1.15.0.amd0` at `2f71adb7` with the resolutions above, then the versioning change (VERSION/config/version.h unlabelled, `setup.py` stamping from the marker, docs line, the `get_rocm_requirement` checks). Proof on gfx950 or gfx942: `python build_lib.py --rocm-path "$(rocm-sdk path --root)" --hip-arch <gfx>` succeeds; `wp.init()` banner shows `Warp 1.16.x` (per Q3) and `ROCm 10.2`; `test_version.py`, `test_devices.py`, `test_codegen.py`, `test_launch.py`; a 1.15-pattern regression baseline against the 1.15 release wheel on the same GPU; CPU-only suite equal to pristine `release-1.16`'s; a development wheel built and its METADATA checked; nvcc build and `cuda_pp.sh`.

**Phase 1: the 1.16 runtime delta (wave64).** Profiler per Q4, `wp_cuda_stream_is_blocking`, the capture/free changes against the allocation cache, backward shared-memory accounting, APIC, Windows-neutral host changes. Proof: `test_cuda_profiler.py`, `test_streams.py`, `test_graph.py`, `test_hip_alloc_cache.py`, `test_mempool.py`, `test_apic.py`, `test_apic_utility_algorithms.py`, `test_kernel_cache.py`, the tile shared-memory tests on gfx942.

**Phase 2: AOT delta (wave64).** `volume_builder.cu/.cpp` under hipcc and in capture, `volume_builder.h` predicate, grouped hash grids, `sort.cu` reserve. Proof: `geometry/*` (`test_volume_write.py`, `test_volume.py`, `test_hash_grid.py`, `test_grouped_bvh.py`), `fem/*` (nanogrid rebuild), `test_utils.py`, `deterministic/*`.

**Phase 3: device-header delta (wave64, then wave32).** Tile slicing, `tile_slice_indexed`, `tile_lower_solve` adjoint, strided matmul on the matrix-core path, `crt.h`. Proof: `tile/*` incl. the new files, on gfx942 (64 KiB), gfx950, gfx1100.

**Phase 4: wave32 and the full set.** Everything on gfx1100 and gfx1201; tile tests on both widths; the 64 KiB runs. Closes the wave32 gate.

**Phase 5: Windows gfx1151.** Windows build from the documented command, kernel-cache long-path tests, Windows wheel and suite.

**Phase 6: wheels and release.** Linux (manylinux_2_28, built with `--no-rocm-rpath`; RUNPATH `$ORIGIN` only) and Windows wheels for ROCm 10.2 from the final head, the wheel gate on every platform, versioning proof (METADATA version and `rocm` pin, banner, no ROCm label in the three source files), release notes from 1.15's draft (version, the 1.16 features and their HIP status: profiler, capturable volume rebuild, grouped hash grids, tile slicing, strided matmul, JAX CPU FFI), the review PR body listing each release file with its sha256.

## Build commands

As 1.15 (TheRock wheels `rocm[devel]==10.2.*` in the job venv, root from `rocm-sdk path --root`):
```
python build_lib.py --rocm-path "$(rocm-sdk path --root)" --hip-arch gfx942      # one target, development
python build_lib.py --rocm-path "$(rocm-sdk path --root)" --no-rocm-rpath        # release: every ROCm 10.2 target, compressed
python build_lib.py --hip-arch gfx1151                                           # Windows, ROCm auto-detected
python -m build --wheel -C--build-option=-Plinux-x86_64     # -> warp_lang-<VERSION.md>+rocm10.2[...]-py3-none-manylinux_2_28_x86_64.whl
python -m build --wheel -C--build-option=-Pwindows-x86_64   # -> warp_lang-<VERSION.md>+rocm10.2[...]-py3-none-win_amd64.whl
```
The Linux release build passes `--no-rocm-rpath` (F2, linux-gfx1201 check, 2026-12-08): without it `warp.so` gets RUNPATH `$ORIGIN:<build venv>/site-packages/_rocm_sdk_devel/lib`, so the build machine's path ships in the wheel; the published 1.15 wheel's `warp.so` has RUNPATH `$ORIGIN` only, and the wheel finds the HIP runtime through the `rocm` packages it requires. The option only changes the Linux link (`warp/_src/build_dll.py`); the Windows command needs nothing. The Linux wheel check includes `readelf -d warp/bin/warp.so`: RUNPATH `$ORIGIN` only, and no build path in the library.
CUDA no-regression (mi355 host, nvcc 12.8): `python build_lib.py --cuda-path /usr/local/cuda --no-use-libmathdx -j 32` from a worktree at the head, plus `cuda_pp.sh release-1.16 <head>` (warp-1.14 notes, session 19 scripts).

Tests: `python -m warp.tests -s autodetect` (default suite) from the installed wheel; single files with `python -m warp.tests -k <name>` or `python -m unittest warp.tests.<module>`; the CPU regression set with GPUs hidden (`HIP_VISIBLE_DEVICES=` empty) compared with a pristine `release-1.16` CPU build.

## Open questions for jeff

Seven questions. None blocks the start of Phase 0's merge; Q1 to Q3 must be answered before Phase 0's versioning commit, Q4 before Phase 1's profiler work, Q5 and Q6 before the release, Q7 before the surface is closed. The stage moves to `planned` because the merge and the 1.16 delta can start now.

Q1. **Upstream's `release-1.16` is already 1.16.1.** The fork's `release-1.16` and `release/1.16.1.amd0` were mirrored at `d331b0a6`, where `VERSION.md`, `config.py` and `version.h` say `1.16.1` (CHANGELOG `[1.16.1] - 2026-08-24`, GH-1829 fix), while the port branch name, and so the first tag, says `1.16.0` (`v1.16.0-amd0`). Upstream has a `v1.16.0` tag (`86ec8b78`) but no `v1.16.1` tag. Options: (a) keep the content at 1.16.1 and rename the port branch to `release/1.16.1.amd0` (`set-fork-branch ... --by jeffdaily`; the branch is still an exact upstream copy, so creating the new name at `d331b0a6` and deleting the old one loses nothing), first tag `v1.16.1-amd0`; (b) keep the branch name and tag `v1.16.0-amd0` while the source says 1.16.1 (tag and wheel version disagree); (c) port 1.16.0: move the port branch and the mirror back to `86ec8b78` (a forced rewrite of two fork branches, a person's act), and take 1.16.1 later as a sync round tagged `v1.16.1-amd0`. Recommendation: (a). It ships the newest upstream fix, keeps tag, branch, `VERSION.md` and wheel version in agreement, and needs no forced push; the record's `fork_branch` and the scaffold note change with it.

Q2. **Wheel version shape and where a source patch revision lives.** The tag carries the port revision (`-amd{rev}`); the wheel must carry the ROCm and must also change when a source patch release ships (a published wheel is never replaced). Options: (a) `<VERSION.md>+rocm<X.Y>` at revision 0 and `<VERSION.md>+rocm<X.Y>.r<rev>` from revision 1 (`1.16.1+rocm10.2`, then `1.16.1+rocm10.2.r1`), the revision an integer constant in the port's `setup.py` that a patch release bumps; (b) always `<VERSION.md>+rocm<X.Y>.<rev>` (`1.16.1+rocm10.2.0`, the shape of the 1.14 and 1.15 wheels, but it reads like ROCm 10.2.0), same constant; (c) `<VERSION.md>+rocm<X.Y>` with the revision read from the git tag at build time (no constant, but an sdist or a tagless checkout cannot know it). Recommendation: (a): revision 0 matches the brief's `+rocm<X.Y>` exactly, PEP 440 orders `rocm10.2` < `rocm10.2.r1` < `rocm10.3`, and the revision is source, as the 2026-12-04 ruling says a patch release is.

Q3. **What `wp.config.version` and the banner report.** The wheel's metadata will say `1.16.1+rocm10.2`; the source says `1.16.1`. Options: (a) `wp.config.version` and `warp.__version__` stay upstream's string; the banner reads `Warp 1.16.1 initialized:` with `ROCm 10.2, HIP runtime 7.17` on the next line (as today); `importlib.metadata.version("warp-lang")` alone carries the label; nothing at runtime changes; (b) at import, `warp/config.py` appends `+rocm<X.Y>` read from the `.rocm` marker next to the library (when present), so `wp.config.version`, `warp.__version__`, the banner's first line and the wheel metadata agree for an installed wheel and a source build alike; the native version check compares the part before `+`; the kernel cache directory (keyed on `wp.config.version`) then separates ROCm minors, whose hipRTC output differs; (c) `setup.py`'s `build_py` stamps the label into the wheel's copy of `config.py` only (source build reports `1.16.1`, wheel reports `1.16.1+rocm10.2`), native check compares the base. Recommendation: (b): one answer everywhere a user looks, derived from the same marker the wheel's pin comes from, plus a per-ROCm kernel cache; the cost is a small change in `config.py` and in `_verify_library_version`/`wp_init`'s comparison.

Q4. **CUDA profiler control on HIP** (`wp.cuda_profiler_start/stop`, `ScopedCudaProfiler`, new in 1.16). Options: (a) `hipProfilerStart`/`hipProfilerStop` (present in HIP 7.17, marked deprecated in favour of rocTX), through `hip_driver_result()`; the porter checks with `rocprofv3` whether a capture range is honoured and records the result; (b) rocTX `roctxProfilerResume`/`roctxProfilerPause`, loaded dynamically from the ROCm SDK's rocTX library, which `rocprofv3 --selected-regions` honours; (c) unsupported on HIP: the calls raise a clear error (or no-op with a warning) and the test skips by capability. Recommendation: (a) if `rocprofv3` honours it, otherwise (b), brought back to jeff with the measurement only if (b) needs more than loading one library.

Q5. **Recording a new ROCm minor against a released commit.** The 2026-12-04 ruling validates each live line at its released commit on the new ROCm and adds that ROCm's wheels to the existing release. MOAT's records keep one validation per platform per commit, with no field for the ROCm it ran on, and `upstream.py --release-assets` attaches only the files named in the approved review PR body. Options: (a) a tooling change on the trunk before the first such round (per-platform validation keyed by commit and ROCm minor; an approval vehicle for added files, e.g. a follow-up in-fork PR or a comment on the closed review PR); (b) record such rounds in notes plus a person-run upload until it is needed often; (c) decide when the first new ROCm minor ships. Recommendation: (c) for this line's planning, with (a) as the expected answer then; this line's own first release is ROCm 10.2 only, so nothing in Phases 0-6 depends on it.

Q6. **Does the gfx1250 hold apply to 1.16's release?** 1.14 and 1.15 each waited for one gfx1250 run at the final head, strict mode included (1.15 Q6 (a)). 1.16's wheels list the same targets including `gfx1250` and `gfx1250-strict`. Options: (a) the same hold; (b) release with gfx1250 named "built, not validated on hardware" if the shared host is not free then; (c) decide near release. Recommendation: (a), for the same reason as before (the target ships in the wheel).

Q7. **Upstream's new LLVM SDK tooling** (`tools/llvm/`, Conan recipe and `test_package` smoke test for the LLVM/Clang SDK `warp-clang` links; `build-llvm-sdk.yml`, `workflow_dispatch` only). It is CPU-only, not invoked by `build_lib.py`, and the ROCm build uses the same prebuilt LLVM packages upstream's build does. Options: (a) out of scope for the port: no HIP work, recorded as scoped out with this reason; (b) build and run its `test_package` once on a ROCm host as evidence that nothing in the port disturbs it. Recommendation: (a). **Ruled (b) by jeff 2026-12-07**: build and run `test_package` once on a ROCm Linux host at the port head (Phase 4), recorded in notes.

Other items need no ruling and are planned above: the `volume_builder.h` predicate widening, the matrix-core fallback for non-dense layouts if the strided tests show it is needed, and re-deriving the 64 KiB skips under the new backward shared-memory accounting.
